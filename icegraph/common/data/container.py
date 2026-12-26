# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Self, Callable, Mapping

from jaxtyping import Int, Float
import torch

from icegraph.common.data import DataRole

from ..tensors import SegmentedTensor

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["GraphBatch"]


@dataclass(frozen=True, eq=False)
class GraphBatch:
    """Batched graphs, assembled columnar by the decode service."""
    # raw features (jagged, store flattened, in the vast majority of cases each segment is unity)
    features:       SegmentedTensor

    # raw truth (both jagged, but stored flattened)
    targets:        SegmentedTensor
    auxiliary:      SegmentedTensor

    # weights
    weights:        Tensor

    # nodes in each graph, plain ints so no syncs
    sizes:          tuple[int, ...]

    # batch vector and per-graph node offsets
    batch:          Tensor
    ptr:            Tensor

    # the components fill in the fields below, they are not set on a batch that comes from the loader

    # set by the edge builder
    edge_index:         Tensor = field(init=False, repr=False)              # [2, E]
    edge_attr:          Tensor = field(init=False, repr=False)              # [E, ATTR]

    # set by the bijector, these are the transformed and normalized features and targets
    # inference has no targets, so mapped_targets is not set for it
    mapped_features:    SegmentedTensor = field(init=False, repr=False)
    mapped_targets:     SegmentedTensor = field(init=False, repr=False)

    @property
    def num_graphs(self) -> int:
        """Graphs in the batch, from the offsets' shape so nothing waits on the device."""
        return self.ptr.numel() - 1

    @property
    def num_nodes(self) -> int:
        """Nodes across every graph in the batch, from the batch vector's shape."""
        return self.batch.numel()

    def add(self, **values: Tensor | SegmentedTensor) -> Self:
        """
        Return a new batch that also has the given fields set. Both batches share the same tensors.

        A field can only be set once, so a component cannot replace a value that is already on the batch.
        """
        names = {f.name for f in fields(self)}
        batch = copy.copy(self)

        for name, value in values.items():
            if name not in names:
                raise TypeError(f"{type(self).__name__} has no field '{name}'.")

            if name in vars(batch):
                raise ValueError(f"{type(self).__name__}: the field '{name}' is already set.")

            # skip frozen check, this batch is new and nothing else uses it yet
            object.__setattr__(batch, name, value)

        return batch

    def apply(self, fn: Callable[[Tensor | SegmentedTensor], Tensor | SegmentedTensor], /) -> Self:
        """Apply a function to all tensors and segmented tensors in the batch"""
        for f in fields(self):
            # skip fields that no component has set yet
            if f.name not in vars(self):
                continue

            tensor: Tensor | SegmentedTensor | tuple[int, ...] = getattr(self, f.name)

            # plain numbers stay as they are
            if isinstance(tensor, tuple):
                continue

            # apply fn to tensor
            mutated = fn(tensor)

            # ensure mutation does not modify type
            if type(tensor) is not type(mutated):
                raise TypeError(
                    f"{type(self).__name__}.apply: fn must not modify type, expected {type(tensor)}, got {type(mutated)}."
                )

            # skip frozen check, reassign each
            object.__setattr__(self, f.name, mutated)

        return self

    def detach(self) -> Self:
        """Detach all tensors in the batch."""
        return self.apply(lambda t: t.detach())

    def pin_memory(self) -> Self:
        """Run pin_memory() on all tensors in the batch."""
        return self.apply(lambda t: t.pin_memory())

    def to(
        self,
        device: torch.device | str | int | None = None, *,
        non_blocking: bool = False,
    ) -> Self:
        """Move all tensors in the batch to device. Use to_dtype() for data type casts."""
        return self.apply(lambda t: t.to(device, non_blocking=non_blocking))

    def to_dtype(
        self,
        mapping: Mapping[DataRole, torch.dtype]
    ) -> Self:
        """Cast any role to a new data type via a mapping."""
        # only need to remap what was passed
        for role, dtype in mapping.items():
            tensor: Tensor | SegmentedTensor = getattr(self, role.value)

            # skip frozen check, cast each tensor
            object.__setattr__(self, role.value, tensor.to(dtype=dtype))

        return self
