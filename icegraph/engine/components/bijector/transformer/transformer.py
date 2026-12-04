# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any, ClassVar
from functools import lru_cache
import dataclasses

import torch
from torch import Tensor

from icegraph.common.transforms import Space
from icegraph.common.tensors import SegmentedTensor, SegmentLayout
from icegraph.common.data import ColumnarRole, DataRole

from ...component import Component

from .config import TransformerConfig
from .factory import TransformerModuleFactory
from .module import TransformerModule
from .types import TransformerSpec, TransformerContext

__all__ = ["Transformer"]


class Transformer(Component[TransformerConfig]):
    """
    Maps each column into a value space, such as log space.

    The bijector always builds this part. It is not a plugin, so it cannot be swapped out.
    """
    # every component needs a name and version, but nothing selects this one by name
    name: ClassVar[str] = "standard"
    version: ClassVar[int] = 1

    # the bijector attaches this with a transformer context
    _ctx: TransformerContext  # pyright: ignore[reportIncompatibleVariableOverride]

    def build(self) -> None:
        # for each non-linear space, create empty buffer for mapping and log_base
        for role in DataRole.columnar():
            # each role needs a log_base buffer
            self.register_dynamic_buffer(f"_log_base_{role.name}", None)

            # each role needs a mapping for each nonlinear space
            for space in Space.non_linear():
                self.register_dynamic_buffer(f"_mapping_{role.name}_{space.name}", None)

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> TransformerConfig:
        return TransformerConfig(**config)

    def norm_columns(self, *, inverse: bool) -> Tensor:
        """
        Columns of a target tensor that this transformer maps.

        The bijector chooses these, and the normalizer maps the same columns.
        """
        return self._ctx.norm_columns(inverse=inverse)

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

    @lru_cache(maxsize=None)
    def spec_list(self, role: ColumnarRole) -> list[TransformerSpec]:
        # layout of the columns this transformer maps, for init time construction
        segment_layout = self.mapped_layout(role)

        # pull offsets and name from segment layout
        names = segment_layout.names
        offsets = segment_layout.offsets

        # build spec list for role
        specs: list[TransformerSpec] = []
        for logic_index, name in enumerate(names):
            # default to linear (base 10 here is meaningless for linear, just keeping it as 10 for convention)
            spec = TransformerSpec(Space.LINEAR, 10)

            # load column config if available
            if (config := self.config.transforms.get(name)) is not None:
                spec = TransformerSpec(Space(config.space), config.base)

            # append the spec for each sub column
            for _ in range(offsets[logic_index], offsets[logic_index + 1]):
                # immutable, so can append same instance repeatedly
                specs.append(spec)

        return specs

    @lru_cache(maxsize=None)
    def transformer_module(self, space: Space) -> TransformerModule:
        return TransformerModuleFactory.create(space.value)

    def log_base(self, role: ColumnarRole) -> Tensor:
        buffer_name = f"_log_base_{role.name}"

        # load buffer
        log_base = self.load_buffer(buffer_name, allow_none=True)

        # if not built, build
        if log_base is None:
            # build the full log-of-base list for the role
            base = torch.tensor(
                [spec.base for spec in self.spec_list(role)],
                dtype=torch.float32,
                device=self.device
            )

            # take natural log of each base
            log_base = torch.log(base)

            # register the buffer
            self.register_buffer(buffer_name, log_base)

        return log_base

    def mapping(self, role: ColumnarRole, space: Space) -> Tensor:
        buffer_name = f"_mapping_{role.name}_{space.name}"

        # load buffer
        mapping = self.load_buffer(buffer_name, allow_none=True)

        # if not built, build
        if mapping is None:
            # build the col mapping
            mapping = torch.tensor(
                [col for col, spec in enumerate(self.spec_list(role)) if spec.space == space],
                dtype=torch.long,
                device=self.device
            )

            # register the buffer
            self.register_buffer(buffer_name, mapping)

        return mapping

    def transform(self, data: Tensor, /, role: ColumnarRole, *, inverse: bool) -> Tensor:
        out = data.clone()

        # load log_base buffer
        log_base = self.log_base(role)

        for space in Space.non_linear():
            # load buffer
            mapping = self.mapping(role, space)

            # skip space for empty cols
            if mapping.numel() == 0:
                continue

            # filter log_base to cols
            log_base_selection = log_base.index_select(dim=0, index=mapping)

            # filter out to cols
            selection = out.index_select(dim=-1, index=mapping)

            # run vectorized transform
            module = self.transformer_module(space)
            selection = module.forward(
                selection, log_base=log_base_selection, inverse=inverse
            )

            # copy changes back to out tensor
            out.index_copy_(dim=-1, index=mapping, source=selection)

        return out
