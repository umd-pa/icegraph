# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

import random
import math
from bisect import bisect_right
from functools import cached_property
from itertools import chain, islice
from queue import SimpleQueue
from threading import Thread
from typing import TYPE_CHECKING
from collections.abc import Callable, Iterator
from collections import deque
from concurrent.futures import Future

from torch.utils.data import IterableDataset, get_worker_info
import torch
import numpy as np

from icegraph.common.data import DataRole, GraphBatch
from icegraph.common.record import RecordBlock
from icegraph.typing.common import ArrayI

if TYPE_CHECKING:
    from icegraph.engine.services import ServiceManager

__all__ = ["GraphDataset"]


# a chunk is keys[start:end]
Chunk = tuple[int, int]


class _ReadThread:
    """Reads chunks in the background, one after another."""

    def __init__(self, read: Callable[[Chunk], RecordBlock]) -> None:
        self._read = read
        self._queue: SimpleQueue[tuple[Chunk, Future[RecordBlock]]] = SimpleQueue()

        # a daemon, so that reads still in the queue do not delay the end of a run
        Thread(target=self._run, name="loader-read", daemon=True).start()

    def submit(self, chunk: Chunk) -> Future[RecordBlock]:
        future: Future[RecordBlock] = Future()
        self._queue.put((chunk, future))
        return future

    def _run(self) -> None:
        while True:
            self._read_next()

    def _read_next(self) -> None:
        """Wait for the next chunk in the queue, then read it."""
        chunk, future = self._queue.get()

        # false if the read was canceled while it was in the queue
        if future.set_running_or_notify_cancel():
            try:
                future.set_result(self._read(chunk))
            except BaseException as error:
                # raised again where the chunk is opened
                future.set_exception(error)


class _OpenChunk:
    """A chunk in memory that batches are drawn from."""

    def __init__(self, block: RecordBlock, order: ArrayI) -> None:
        self.block = block

        # undrawn row keys in order
        self.order = order

    def draw(self, count: int) -> RecordBlock:
        rows = self.order[:count]
        self.order = self.order[count:]
        return self.block.take(rows)


class GraphDataset(IterableDataset[GraphBatch]):
    """Iterable, DDP-safe dataset that mixes many chunks at once.

    Every worker owns a random share of the chunks which stays the same for the whole run, and
    goes through it in a new order each epoch. A background thread reads each chunk,
    each batch is drawn at random from all chunks that are open.
    """

    def __init__(
        self,
        keys: ArrayI, *,
        services: ServiceManager,
        chunk_size: int,
        buffer_size: int,
        batch_size: int,
        shuffle_chunks: bool,
        max_chunks_per_epoch: int,
        num_workers: int,
        persistent_workers: bool,
        exclude_roles: list[DataRole] | None = None,
        exhaustive: bool = False
    ) -> None:
        # keys stay in ascending order
        self.keys = keys
        self._services = services
        self._chunk_size = chunk_size
        self._buffer_size = buffer_size
        self._batch_size = batch_size
        self._shuffle_chunks = shuffle_chunks and not exhaustive
        self._max_chunks_per_epoch = -1 if exhaustive else max_chunks_per_epoch
        self._exclude_roles = frozenset(exclude_roles) if exclude_roles is not None else frozenset()
        self._exhaustive = exhaustive

        # without workers, the main process does the loading
        self._workers = max(1, num_workers)

        # only workers that stay alive read ahead for the next epoch
        self._persistent = persistent_workers and num_workers > 0

        # filled inside each worker, and kept between epochs
        self._reader: _ReadThread | None = None
        self._reads: dict[Chunk, Future[RecordBlock]] = {}  # chunks queued for reading, until they are opened
        self._kept: dict[Chunk, RecordBlock] = {}           # chunks that stay in memory

        # epoch needs to be updated for each worker
        # so epoch has to be a scalar tensor with shared memory
        self._epoch = torch.zeros(1, dtype=torch.long).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        """Sets epoch, visible to all workers."""
        self._epoch[0] = epoch

    ### SEEDING

    @staticmethod
    def _seed(*parts: int) -> int:
        # merge parts into a single int. FNV-1a is deterministic across processes.
        # see https://en.wikipedia.org/wiki/Fowler-Noll-Vo_hash_function
        prime = 0x100000001B3

        # cuts a number down to 64 bits
        mask = 0xFFFFFFFFFFFFFFFF

        h = 0xCBF29CE484222325
        for p in parts:
            h = h ^ (int(p) & mask)
            h = (h * prime) & mask
        return h

    ### SHARDING

    def _chunks(self) -> list[Chunk]:
        """Cut the keys into chunks of up to ``chunk_size``."""
        records = self._services.require("record", required_by=type(self))

        # where each shard starts in the keys
        edges = np.searchsorted(self.keys, records.shard_offsets).tolist()

        chunks: list[Chunk] = []
        start = 0
        while start < len(self.keys):
            end = min(start + self._chunk_size, len(self.keys))

            # the last shard edge at or before the end of this chunk
            edge_index = bisect_right(edges, end) - 1
            edge = edges[edge_index]

            # end between two shards if possible, otherwise two chunks would read from the same shard
            if edge > start:
                end = edge

            chunks.append((start, end))
            start = end

        return chunks

    @cached_property
    def _shares(self) -> list[list[Chunk]]:
        """
        The chunks each worker owns.

        The first worker of every rank comes first, then the second of every rank, and so on,
        so that every rank gets about the same.
        """
        state = self._services.require("state", required_by=type(self))

        chunks = self._chunks()
        if self._shuffle_chunks:
            seed = self._seed(state.seed)
            random.Random(seed).shuffle(chunks)

        # a rank with an exhaustive loader reads everything by itself
        world = 1 if self._exhaustive else state.world
        shares: list[list[Chunk]] = [[] for _ in range(self._workers * world)]

        # with little data, some workers get no chunks, so that each of the others has enough for a batch
        workers = self._workers
        if not self._exhaustive:
            sample_count = len(self.keys)

            # number of samples required to distribute to each worker to yield at least one batch
            min_samples_per_worker = self._batch_size + self._chunk_size

            # max number of workers that can be fed the min number of samples given the data
            cap_workers = sample_count // (world * min_samples_per_worker)

            # new worker count, set floor to at least one worker
            # any inability to create a batch from the data will be flagged later
            workers = max(1, min(workers, cap_workers))

        # how many samples each worker has so far
        sizes = [0] * (workers * world)

        # the next chunk goes to the worker with the fewest samples
        for start, end in chunks:
            fewest = min(sizes)
            slot = sizes.index(fewest)

            shares[slot].append((start, end))
            sizes[slot] += end - start

        return shares

    @staticmethod
    def _share_size(share: list[Chunk]) -> int:
        """How many samples a share holds."""
        return sum(end - start for start, end in share)

    def _order(self, slot: int, epoch: int, batch_count: int) -> list[Chunk]:
        """The chunks one worker goes through in an epoch."""
        state = self._services.require("state", required_by=type(self))

        order = list(self._shares[slot])
        if self._shuffle_chunks:
            seed = self._seed(state.seed, epoch, slot)
            random.Random(seed).shuffle(order)

        # without a limit, take every chunk
        if self._max_chunks_per_epoch == -1:
            return order

        # with a limit, take only as many chunks as the batches need
        needed_samples = batch_count * self._batch_size

        taken: list[Chunk] = []
        taken_samples = 0
        for start, end in order:
            if taken_samples >= needed_samples:
                break

            taken.append((start, end))
            taken_samples += end - start

        return taken

    def _batch_counts(self, epoch: int) -> list[int]:
        """How many batches each worker of this rank makes in an epoch."""
        sizes = [self._share_size(share) for share in self._shares]

        # every sample is served so the last batch of each worker may be short
        if self._exhaustive:
            return [math.ceil(size / self._batch_size) for size in sizes]

        state = self._services.require("state", required_by=type(self))

        # how many whole batches each worker can make
        max_batches = [size // self._batch_size for size in sizes]

        # the same numbers, one list per rank
        # the workers of a rank are world places apart, see _shares
        max_batches_by_rank = [max_batches[rank::state.world] for rank in range(state.world)]

        # how many batches each rank can make
        rank_totals = [sum(rank_batches) for rank_batches in max_batches_by_rank]

        # unequal per-rank counts cause deadlocks
        batches_per_rank = min(rank_totals)

        # the limit is for all ranks together and counts full chunks
        if self._max_chunks_per_epoch != -1:
            max_samples = self._max_chunks_per_epoch * self._chunk_size

            # one training step takes a batch on every rank
            samples_per_step = self._batch_size * state.world
            max_steps = max_samples // samples_per_step

            batches_per_rank = min(batches_per_rank, max_steps)

        # quick check, rare but very shitty to debug if not caught
        if batches_per_rank == 0:
            raise RuntimeError(
                f"Cannot make a single batch of {self._batch_size} from {len(self.keys)} events "
                f"on {state.world} ranks with {self._workers} workers each. Use a smaller batch_size, "
                f"fewer workers or more chunks per epoch."
            )

        # how many batches each worker of this rank can make
        local_max_batches = max_batches_by_rank[state.rank]

        # start where the last epoch left off
        wid = (epoch * batches_per_rank) % self._workers

        # workers take turns until all batches are given out
        counts = [0] * self._workers
        remaining = batches_per_rank
        while remaining > 0:
            if counts[wid] < local_max_batches[wid]:
                counts[wid] += 1
                remaining -= 1

            # after the last worker, the first one is next
            wid = (wid + 1) % self._workers

        return counts

    ### SAMPLE BUILDING

    def assemble_batch(
            self,
            block: RecordBlock,
            exclude_roles: frozenset[DataRole] = frozenset(),
    ) -> GraphBatch:
        """Assemble one batch from a columnar block of records."""
        decode = self._services.require("decode", required_by=type(self))

        features, node_counts = decode.load_features(block, excluded=DataRole.FEATURES in exclude_roles)

        # per graph node offsets drive the batch vector
        ptr = np.zeros(block.height + 1, dtype=np.int64)
        np.cumsum(node_counts, out=ptr[1:])

        batch = np.repeat(np.arange(block.height, dtype=np.int64), node_counts)

        return GraphBatch(
            features=features,
            targets=decode.load_targets(block, excluded=DataRole.TARGETS in exclude_roles),
            auxiliary=decode.load_auxiliary(block, excluded=DataRole.AUXILIARY in exclude_roles),
            weights=decode.load_weights(block, excluded=DataRole.WEIGHTS in exclude_roles),
            sizes=tuple(node_counts.tolist()),
            batch=torch.from_numpy(batch),
            ptr=torch.from_numpy(ptr)
        )

    def __iter__(self) -> Iterator[GraphBatch]:
        records = self._services.require("record", required_by=type(self))
        decode = self._services.require("decode", required_by=type(self))
        state = self._services.require("state", required_by=type(self))

        worker = get_worker_info()
        wid = worker.id if worker is not None else 0

        # which share belongs to this worker, see _shares for order
        if self._exhaustive:
            slot = wid
        else:
            slot = wid * state.world + state.rank

        epoch = int(self._epoch[0])
        batch_count = self._batch_counts(epoch)[wid]

        # include rank and worker so disjoint shares decorrelate
        # include epoch so mixing changes each epoch, an exhaustive loader makes the same batches every time
        mixing_epoch = 0 if self._exhaustive else epoch
        seed = self._seed(state.seed, mixing_epoch, state.rank, wid)
        rng = np.random.default_rng(seed)

        if self._reader is None:
            # only read what the non-excluded roles will actually decode
            columns = decode.required_keys(excluded_roles=self._exclude_roles)

            # the thread never ends, so it cant hold on to the dataset or anything in it
            keys = self.keys

            def read(chunk: Chunk) -> RecordBlock:
                start, end = chunk
                return records.read(keys[start:end], columns)

            self._reader = _ReadThread(read)
        reader = self._reader

        # chunks of this epoch that are not open yet
        waiting = deque(self._order(slot, epoch, batch_count))

        # chunks of the next epoch, to be read ahead
        following: list[Chunk] = []
        if self._persistent:
            next_batch_count = self._batch_counts(epoch + 1)[wid]
            following = self._order(slot, epoch + 1, next_batch_count)

        # a buffer of one chunk turns mixing off
        mix = self._buffer_size > 1

        # a quarter of the buffer is for chunks that are read but not open yet
        spare = max(1, self._buffer_size // 4)

        # how many chunks can be open at the same time
        least_open = min(2, self._buffer_size)
        most_open = max(least_open, self._buffer_size - spare)

        opened: list[_OpenChunk] = []

        def read_ahead() -> None:
            """Queue the chunks that are needed next (as many as the buffer has room for)."""
            # first the chunks of this epoch, then those of the next one
            upcoming = chain(waiting, following)

            # how many chunks the buffer has room for
            room = most_open + spare - len(opened)
            needed = list(islice(upcoming, room))

            # drop reads that are not needed anymore, for example after a pass was stopped early
            outdated = self._reads.keys() - set(needed)
            for chunk in outdated:
                future = self._reads.pop(chunk)
                future.cancel()

            for chunk in needed:
                if chunk not in self._reads and chunk not in self._kept:
                    assert reader is not None
                    self._reads[chunk] = reader.submit(chunk)

        def open_next() -> None:
            """Open the next chunk, waiting for it if it is not read yet."""
            chunk = waiting.popleft()

            if chunk in self._kept:
                block = self._kept[chunk]
            else:
                future = self._reads.pop(chunk)
                block = future.result()

            # the order in which the samples of this chunk are drawn
            if mix:
                order = rng.permutation(block.height)
            else:
                order = np.arange(block.height)

            opened.append(_OpenChunk(block, order))

        # start with two chunks, so that the first batch comes quickly
        open_at_start = 2

        # if more are already in memory or queued, start with those too
        if not self._exhaustive:
            available = self._reads

            # chunks are opened in order, so count up to the first one that is missing
            ready_count = 0
            for next_chunk in waiting:
                if next_chunk not in available:
                    break
                ready_count += 1

            # queued chunks may not be read yet, so start with only a few of them
            ready_count = min(ready_count, spare)

            open_at_start = max(open_at_start, ready_count)

        read_ahead()

        for batch_index in range(batch_count):
            # open two more chunks for every chunk worth of samples served
            served_samples = batch_index * self._batch_size
            more_chunks = 2 * served_samples // self._chunk_size
            target_open = min(most_open, open_at_start + more_chunks)

            parts: list[RecordBlock] = []
            need = self._batch_size

            while need > 0 and (opened or waiting):
                while waiting and len(opened) < target_open:
                    open_next()

                # how many samples each open chunk has left
                left = np.array([len(chunk.order) for chunk in opened])

                # how many samples to draw from each open chunk
                if waiting:
                    # about the same from every chunk, otherwise many open chunks would soon be nearly empty
                    equal_chance = np.full(len(opened), 1 / len(opened))
                    counts = rng.multinomial(need, equal_chance)

                    # no chunk can give more samples than it has left
                    counts = np.minimum(counts, left)
                else:
                    # every sample that is left is equally likely
                    total_left = int(left.sum())
                    draw_count = min(need, total_left)
                    counts = rng.multivariate_hypergeometric(left, draw_count)

                for chunk, count in zip(opened, counts.tolist()):
                    if count > 0:
                        parts.append(chunk.draw(count))
                        need -= count

                # drop the chunks that are used up
                opened = [chunk for chunk in opened if len(chunk.order) > 0]
                read_ahead()

            block = RecordBlock.concat(parts)
            yield self.assemble_batch(block, self._exclude_roles)

        # this epoch is done, so the whole buffer can go to the next one
        opened.clear()
        waiting.clear()
        read_ahead()

    def __len__(self) -> int:
        epoch = int(self._epoch[0])
        return sum(self._batch_counts(epoch))
