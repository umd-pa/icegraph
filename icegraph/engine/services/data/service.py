# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any, ClassVar
import multiprocessing as mp
from functools import partial, cached_property

import torch

from icegraph.common.mapping import MemoMap

from ..service import Service

from .config import DataConfig
from .loader import GraphDataLoader
from .dataset import GraphDataset
from .spec import LoaderSpec

import logging
logger = logging.getLogger(__name__)

__all__ = ["DataService"]


class DataService(Service[DataConfig]):
    """
    A container class for managing access to training, validation, and test dataloaders.
    """
    name: ClassVar[str] = "data"
    version: ClassVar[int] = 1
    deps: ClassVar[tuple[str, ...]] = ("state", "record", "decode")

    def build(self) -> None:
        return

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> DataConfig:
        return DataConfig(**config)

    def __getstate__(self) -> dict[str, Any]:
        # spawn workers pickle the whole service manager, built loaders hold
        # live iterators under persistent_workers
        # and must never ride along
        state = self.__dict__.copy()
        state.pop("_dls", None)
        return state

    @property
    def loader_spec(self) -> type[LoaderSpec]:
        return LoaderSpec

    @cached_property
    def _dls(self) -> MemoMap[LoaderSpec, GraphDataLoader]:
        return MemoMap(self._build_dataloader)

    def dataloader(self, spec: LoaderSpec) -> GraphDataLoader:
        return self._dls[spec]

    def _build_dataloader(self, spec: LoaderSpec) -> GraphDataLoader:
        # build what decoding needs before the dataset is pickled into the workers
        decode = self._ctx.services.require("decode", required_by=type(self))
        decode.setup_decoders(spec.exclude_roles)

        # get new specs for each
        ds_spec = self._new_dataset()
        dl_spec = self._new_dataloader()

        # construct dataset from assembly spec
        dataset = ds_spec(keys=spec.keys, exclude_roles=spec.exclude_roles, exhaustive=spec.exhaustive)

        # build dataloader from dataset
        dataloader = dl_spec(dataset=dataset)

        logger.info("built loader for %d events", len(spec.keys))
        return dataloader

    def set_epoch(self, epoch: int) -> None:
        # required for correct shuffling
        for loader in self._dls.values():
            loader.set_epoch(epoch)

    def close(self) -> None:
        # stop workers and free data that loaders keep in memory
        vars(self).pop("_dls", None)

    def _new_dataloader(self) -> partial[GraphDataLoader]:
        """Build a new dataloader spec."""
        kwargs: dict[str, Any] = {
            "num_workers":  self.config.num_workers
        }

        # if num workers is greater than 0 (multiprocessing)
        if self.config.num_workers > 0:
            kwargs.update(
                prefetch_factor=self.config.prefetch_factor,
                multiprocessing_context=mp.get_context(self.config.mp_context),
                persistent_workers=self.config.persistent_workers,
                pin_memory=torch.cuda.is_available()
            )

        return partial(GraphDataLoader, **kwargs)

    def _new_dataset(self) -> partial[GraphDataset]:
        return partial(
            GraphDataset,
            chunk_size=self.config.chunk_size,
            buffer_size=self.config.buffer_size,
            batch_size=self.config.batch_size,
            shuffle_chunks=self.config.shuffle_chunks,
            max_chunks_per_epoch=self.config.max_chunks_per_epoch,
            num_workers=self.config.num_workers,
            persistent_workers=self.config.persistent_workers,
            services=self._ctx.services
        )

