# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import TypeVar, final
from abc import abstractmethod, ABC
from functools import lru_cache
import dataclasses

import torch
from torch import Tensor

from icegraph.common.tensors import SegmentedTensor, SegmentLayout
from icegraph.common.data import ColumnarRole, DataRole
from icegraph.common.engine import ComponentKind

from ..component import Component

from .types import TransformerSpec

__all__ = ["Transformer"]


C = TypeVar("C")


class Transformer(Component[C], ABC):

    def norm_columns(self, *, inverse: bool) -> Tensor:
        """
        Columns of a target tensor that this transformer maps.

        These are the same columns the normalizer maps, so this pulls from the normalizer.
        """
        normalizer = self._ctx.components.require(ComponentKind.NORMALIZER, required_by=type(self))
        return normalizer.norm_columns(inverse=inverse)  # type: ignore

    def mapped_layout(self, role: ColumnarRole) -> SegmentLayout:
        """
        Names and widths of the columns this transformer maps for a role.

        For targets, these are only the targets whose task asks for normalization.
        """
        decoder = self._ctx.services.require("decode", required_by=type(self))

        if role == DataRole.TARGETS:
            tasks = self._ctx.services.require("tasks", required_by=type(self))
            return tasks.get_task_layout().normalized().target_layout

        return decoder.get_segment_layout(role, torch.device("cpu"))

    @final
    @torch.no_grad()
    def forward(self, t: SegmentedTensor, /, role: ColumnarRole, *, inverse: bool = False) -> SegmentedTensor:
        """Forward pass through the transformer."""
        data = t.data

        # for targets, only the columns of targets whose task asks for normalization are mapped
        # a target that is not normalized is not transformed either
        index: Tensor | None = None
        if role == DataRole.TARGETS:
            index = self.norm_columns(inverse=inverse)

            # skip if no target is normalized
            if index.numel() == 0:
                return t

            data = data.index_select(1, index)

        out = self.transform(data, role, inverse=inverse)

        # internal validation
        if out.shape != data.shape:
            raise ValueError(
                f"Transformer is a value map only, tensors cannot be reshaped. "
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
                    f"Transformer produced non-finite values (inf/nan); "
                    f"check domain of inputs to the {type(self).__name__} mapping "
                    f"(e.g. log of non-positive values)."
                )

        # put the mapped target columns back in place
        if index is not None:
            out = t.data.index_copy(1, index, out)

        return dataclasses.replace(t, data=out)

    @abstractmethod
    def transform(self, data: Tensor, /, role: ColumnarRole, *, inverse: bool) -> Tensor:
        ...

    @lru_cache(maxsize=None)
    def spec_list(self, role: ColumnarRole) -> list[TransformerSpec]:
        return self._build_spec_list(role)

    @abstractmethod
    def _build_spec_list(self, role: ColumnarRole) -> list[TransformerSpec]:
        ...
