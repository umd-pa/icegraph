# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any
from typing_extensions import override
from pathlib import Path
from contextlib import nullcontext
import dataclasses
import time
from functools import lru_cache, cached_property

# torch imports
import torch
from torch import Tensor
from torch_geometric.seed import seed_everything

# data container
from icegraph.common.data import Split, DataRole, GraphBatch
from icegraph.common.tensors import SegmentedTensor
from icegraph.common.engine import ComponentKind

from ..engine.components.model import Model
from ..engine import Engine

# callbacks
from .callbacks import context

# config
from .config import TrainerConfig

__all__ = ["Trainer"]


# module logger
import logging
logger = logging.getLogger(__name__)


class Trainer(Engine[TrainerConfig]):
    """Engine responsible for managing the training, validation, and testing lifecycle of a PyTorch model."""

    def __init__(self, config: TrainerConfig) -> None:
        """Initialize the Trainer."""
        logger.debug("initializing %s", type(self).__name__)
        super().__init__(config)

        # stash outdir and derive logdir
        self.outdir: Path = Path(self.config.outdir)

        if self.config.run:
            self.outdir /= "named-runs"
            self.outdir /= self.config.run

        # make sure dir exists
        self.outdir.mkdir(parents=True, exist_ok=True)

        self.logdir: Path = self.outdir / "logs"
        self.plotdir: Path = self.outdir / "plots"

        # global access to current epoch
        self.current_epoch: int = 0

        # global access to current split
        self.split: Split = Split.TRAIN  # first split is always train

    @classmethod
    @override
    def from_config(cls, config: dict[str, Any]) -> Trainer:
        return cls(config=TrainerConfig(**config))

    # training algo

    @cached_property
    def _amp(self) -> bool:
        """Whether the model forward runs under bfloat16 autocast."""
        model_supports_amp = self.model.supports_amp() if isinstance(self.model, Model) else self.model.module.supports_amp()
        if not self.config.amp or not model_supports_amp:
            return False

        if self.state.device.type != "cuda":
            logger.warning("amp only applies on cuda, training on %s runs in float32", self.state.device)
            return False

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("amp runs the model in bfloat16, which this GPU does not support.")

        logger.info("amp enabled, model forward runs in bfloat16")
        return True

    @staticmethod
    def _set_seed(seed: int) -> None:
        """
        Configure seeds and deterministic flags for full reproducibility.

        Args:
            seed (int): Seed for torch, NumPy, and Python random.
        """
        # seed everything
        seed_everything(seed)

        # ensure deterministic setup
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _process_batch(self, batch: GraphBatch, split: Split) -> Tensor:
        # call on batch begin hook
        ctx = context.BatchBeginContext(engine=self, batch=batch)
        self.callbacks.fire("on_batch_begin", ctx)

        # set ignored target values to NaN while they are still in target units
        # the regression loss, metrics and plots leave NaN targets out
        batch = dataclasses.replace(batch, targets=self.task_layout.drop_ignored(batch.targets))

        # build connectivity from the raw features
        # the bijector rescales columns independently, which
        # would distort the space the neighbor search runs in
        batch = self.edges(batch)

        # transform and normalize the features, and the targets whose task asks for it, on accelerator
        batch = self.bijector(batch)

        # forward pass
        with torch.autocast(self.state.device.type, dtype=torch.bfloat16, enabled=self._amp):
            out: SegmentedTensor = self.model(batch)

        # autocast leaves the output in bfloat16, everything downstream runs in float32
        if self._amp:
            out = out.to(dtype=torch.float32)

        # compute batch loss
        # sum of losses for each head, computed by each task
        loss = self.task_layout.loss(out, batch.mapped_targets, batch.weights)

        # run backward pass if in training
        if split == Split.TRAIN:
            # dont want to accumulate gradients
            self.optimizer.zero_grad()

            # run backward pass
            loss.backward()

            # step the optimizer to update weights
            self.optimizer.step()

            # let the scheduler set the learning rate for the next batch
            if self.scheduler is not None:
                self.scheduler.step_batch()

        # update metrics
        self.metrics.update(out.detach(), batch.mapped_targets.detach(), split)  # use out and targets which are normalized

        # map the predictions of normalized targets back to target units
        out = self.bijector.normalize(out, DataRole.TARGETS, inverse=True)
        out = self.bijector.transform(out, DataRole.TARGETS, inverse=True)

        # detach each tensor from autograd
        out = out.detach()
        batch = batch.detach()

        # call on batch end hook
        ctx = context.BatchEndContext(engine=self, batch=batch, out=out, loss=loss.detach())
        self.callbacks.fire("on_batch_end", ctx)

        return loss.detach()

    def _run_split(self, split: Split) -> Tensor:
        """Run one epoch for a given split"""
        logger.info("starting split: %s, epoch=%d", split.value, self.current_epoch + 1)
        start_time = time.perf_counter()

        # declare global split
        self.split = split

        # retrieve the dataloader for current split
        dataloader = self.get_dataloader(split)

        # reset metrics for new epoch
        self.metrics.reset(split)

        # measures this splits batch throughput
        throughput = self.status.throughput(split.value)

        # loss accumulator
        loss_accumulator = torch.tensor(0, dtype=torch.float32, device=self.state.device)
        batch_count = len(dataloader)

        # dtype map for batch casting
        # features can be stored as float64, but the model weights are float32
        # all targets share one tensor, so it is float32
        # classification tasks read their class index out of the float column
        dtype_map = {
            DataRole.FEATURES: torch.float32,
            DataRole.TARGETS: torch.float32
        }

        # we want no grad on eval epochs
        ctx: torch.no_grad | nullcontext[None] = torch.no_grad() if split in Split.eval() else nullcontext()

        # ensure model is in correct mode
        if split in Split.eval():
            _ = self.model.eval()
        else:
            _ = self.model.train()

        with ctx:
            # iterate over each batch
            for batch in throughput.iterate(dataloader):
                # engine responsible for batch dtype cast and move
                batch = batch.to(self.state.device, non_blocking=True)
                if dtype_map:
                    batch = batch.to_dtype(dtype_map)

                # process batch and accumulate loss
                with throughput.step(batch):
                    loss_accumulator += self._process_batch(batch, split)

            # update metric summaries
            self.metrics.update_summaries(split)

        # accumulated epoch loss
        # only one sync per epoch
        epoch_loss = (loss_accumulator / batch_count if batch_count > 0 else torch.tensor(float("nan"))).cpu()

        # time the execution
        elapsed = time.perf_counter() - start_time

        # log complete split with loss and elapsed time
        logger.info("completed split: loss=%.5g, elapsed=%.5g", float(epoch_loss.item()), elapsed)

        return epoch_loss

    @lru_cache(maxsize=None)
    def _get_loader_spec(self, split: Split):  # allow to infer type
        # this needs to me memoized, each spec is both the initial build spec
        # and the key to access the built dataloader later
        keys = self.decode.get_keys(split)
        exclude_roles = [DataRole.AUXILIARY] if split not in Split.eval() else None

        # eval splits should score the same complete set every epoch
        exhaustive = split in Split.eval()

        return self.data.loader_spec.make(keys, exclude_roles=exclude_roles, exhaustive=exhaustive)

    def get_dataloader(self, split: Split):  # allow to infer type
        return self.data.dataloader(self._get_loader_spec(split))

    def _splits(self) -> list[Split]:
        """Splits this rank runs, evaluation only runs on the main rank."""
        if not self.state.is_main_process():
            return [Split.TRAIN]

        return [Split.TRAIN, Split.VAL, Split.TEST] if self.config.val_interval > 0 else [Split.TRAIN, Split.TEST]

    @override
    def _setup(self) -> None:
        self._setup_services()

        self.state      = self.services.require("state",    required_by=type(self))
        self.decode     = self.services.require("decode",   required_by=type(self))
        self.record     = self.services.require("record",   required_by=type(self))
        self.metrics    = self.services.require("metrics",  required_by=type(self))
        self.data       = self.services.require("data",     required_by=type(self))
        self.tasks      = self.services.require("tasks",    required_by=type(self))

        # how the model output is split between the targets, and the task that trains each one
        self.task_layout = self.tasks.get_task_layout()

        # seed before any component initializes its weights, the seed comes from the state service
        self._set_seed(self.state.seed + self.state.rank)

        self._setup_components()

        self.model          = self.components.require(ComponentKind.MODEL,          required_by=type(self))
        self.optimizer      = self.components.require(ComponentKind.OPTIMIZER,      required_by=type(self))
        self.bijector       = self.components.require(ComponentKind.BIJECTOR,       required_by=type(self))
        self.edges          = self.components.require(ComponentKind.EDGES,          required_by=type(self))

        # optional, the learning rate stays constant without a scheduler
        self.scheduler = (
            self.components.require(ComponentKind.SCHEDULER, required_by=type(self))
            if ComponentKind.SCHEDULER in self.components else None
        )

        # build each splits loader now, which also sets up the decoders it reads with
        splits = self._splits()
        with self.status.task("Building dataloaders", total=len(splits)) as task:
            for split in splits:
                task.update(detail=split.value)
                self.get_dataloader(split)
                task.advance()

    def _run_training_epoch(self) -> None:
        """Run a single training epoch."""
        ctx = context.TrainBeginContext(engine=self)
        self.callbacks.fire("on_train_begin", ctx)

        # run split
        loss = self._run_split(Split.TRAIN)

        ctx = context.TrainEndContext(engine=self, loss=loss)
        self.callbacks.fire("on_train_end", ctx)

    def _run_validation_epoch(self) -> float:
        """Run a single validation epoch and return the loss."""
        ctx = context.ValidationBeginContext(engine=self)
        self.callbacks.fire("on_validation_begin", ctx)

        # run split
        loss = self._run_split(Split.VAL)

        ctx = context.ValidationEndContext(engine=self, loss=loss)
        self.callbacks.fire("on_validation_end", ctx)

        return loss.item()  # already on the cpu

    def _run_test_epoch(self) -> None:
        """Run a single test epoch."""
        ctx = context.TestBeginContext(engine=self)
        self.callbacks.fire("on_test_begin", ctx)

        # run split
        loss = self._run_split(Split.TEST)

        ctx = context.TestEndContext(engine=self, loss=loss)
        self.callbacks.fire("on_test_end", ctx)

    @override
    def execute(self) -> None:
        """
        Method for executing the full pipeline: training, validation at set intervals, final testing, and teardown.
        """
        self.setup()

        logger.info("executing training loop")

        # fire on_execute callback hook
        ctx = context.ExecuteContext(engine=self)
        self.callbacks.fire("on_execute", ctx)

        # iterate over epochs
        # self.current_epoch is always set before any usage, so not checking via hasattr is fine here
        for self.current_epoch in range(self.config.max_epochs):
            ctx = context.EpochBeginContext(engine=self)
            self.callbacks.fire("on_epoch_begin", ctx)

            # set sampler epoch
            self.data.set_epoch(self.current_epoch)

            # train on all ranks
            self._run_training_epoch()

            val_loss: float | None = None

            # validate only on main rank
            if (
                self.state.is_main_process()
                and self.config.val_interval > 0
                and (self.current_epoch + 1) % self.config.val_interval == 0
            ):
                val_loss = self._run_validation_epoch()

            # test only once at end, on main rank
            if (
                self.state.is_main_process()
                and (self.current_epoch + 1) == self.config.max_epochs
            ):
                self._run_test_epoch()

            ctx = context.EpochEndContext(engine=self)
            self.callbacks.fire("on_epoch_end", ctx)

            # only the main rank has the validation loss
            # every rank needs it, otherwise their learning rates could differ
            if self.scheduler is not None:
                self.scheduler.step_epoch(self.state.broadcast(val_loss))
                logger.info("learning rate is now %.5g", self.optimizer.torch_optimizer.param_groups[0]["lr"])

            self.state.barrier()  # keep ranks in lockstep (no-op if not DDP)

    @override
    def close(self) -> None:
        try:
            ctx = context.TeardownContext(engine=self)
            self.callbacks.fire("on_teardown", ctx)
        finally:
            super().close()
