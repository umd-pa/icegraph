# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import TypeVar, final
from abc import abstractmethod, ABC
import dataclasses

import numpy as np
import torch
from torch import Tensor

from icegraph.statistics import StatisticService
from icegraph.common.data import ColumnarRole, DataRole, Split
from icegraph.common.tensors import SegmentedTensor

from ..component import Component

__all__ = ["Normalizer"]


C = TypeVar("C")


class Normalizer(Component[C], ABC):

    def _internal_build_after_user(self) -> None:
        super()._internal_build_after_user()

        # the target columns that get normalized, and the model output columns that predict them
        # both are resolved from the decode service on first use, or loaded from a checkpoint
        self.register_dynamic_buffer("_norm_target_index", None)
        self.register_dynamic_buffer("_norm_out_index", None)

    def norm_columns(self, *, inverse: bool) -> Tensor:
        """
        Columns of a target tensor that this normalizer maps.

        Only targets whose task asks for normalization are mapped. The forward pass
        maps target columns. The inverse pass maps model output, so it uses the
        output columns that predict those targets.
        """
        name = "_norm_out_index" if inverse else "_norm_target_index"

        index = self.load_buffer(name, allow_none=True)

        # if not built, build both
        if index is None:
            tasks = self._ctx.services.require("tasks", required_by=type(self))
            normalized = tasks.get_task_layout().normalized()

            self.register_buffer("_norm_target_index", normalized.target_index.to(self.device))
            self.register_buffer("_norm_out_index", normalized.out_index.to(self.device))

            index = self.load_buffer(name)

        return index

    def mapped_stats(self, role: ColumnarRole) -> StatisticService:
        """
        Training statistics of the columns this normalizer maps for a role.

        For targets, these are only the columns of targets whose task asks for normalization.
        """
        decoder = self._ctx.services.require("decode", required_by=type(self))

        # only want training stats, we don't care about val or test
        stats = decoder.get_stats(Split.TRAIN, role)

        if role != DataRole.TARGETS:
            return stats

        # keep only the normalized target columns
        # filter a copy, since the decoder caches its statistics
        tasks = self._ctx.services.require("tasks", required_by=type(self))
        mask = np.zeros(stats.num_columns(), dtype=bool)
        mask[tasks.get_task_layout().normalized().target_index.numpy()] = True

        return stats.copy().filter_to(mask)

    @final
    @torch.no_grad()
    def forward(self, t: SegmentedTensor, /, role: ColumnarRole, *, inverse: bool = False) -> SegmentedTensor:
        """Forward pass through the normalizer."""
        data = t.data

        # for targets, only the columns of targets whose task asks for normalization are mapped
        index: Tensor | None = None
        if role == DataRole.TARGETS:
            index = self.norm_columns(inverse=inverse)

            # skip if no target is normalized
            if index.numel() == 0:
                return t

            data = data.index_select(1, index)

        out = self.normalize(data, role, inverse=inverse)

        # internal validation
        if out.shape != data.shape:
            raise ValueError(
                f"Normalizer is a value map only, tensors cannot be reshaped. "
                f"Expected shape {data.shape}, got {out.shape}"
            )

        # only check in debug mode, since this forces a sync
        if self._ctx.debug:
            produced = ~torch.isfinite(out)

            # if the output is NaN due to a NaN target, not an error
            if role == DataRole.TARGETS:
                produced &= torch.isfinite(data)

            if produced.any():
                raise ValueError(
                    f"Normalizer produced non-finite values (inf/nan); "
                    f"check domain of inputs to the {type(self).__name__} mapping "
                    f"(e.g. log of non-positive values)."
                )

        # put the mapped target columns back in place
        if index is not None:
            out = t.data.index_copy(1, index, out)

        return dataclasses.replace(t, data=out)

    @abstractmethod
    def normalize(self, data: Tensor, /, role: ColumnarRole, *, inverse: bool) -> Tensor:
        ...
