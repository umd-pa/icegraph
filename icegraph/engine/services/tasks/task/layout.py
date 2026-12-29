# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from typing import Any

import torch
from torch import Tensor

from icegraph.common.engine import TaskKind
from icegraph.common.tensors import SegmentedTensor, SegmentLayout

from .task import Task

__all__ = ["TaskHead", "TaskSubLayout", "TaskLayout"]


@dataclass(frozen=True)
class TaskHead:
    """A single task head."""
    name:           str
    task:           Task[Any]

    # columns [start, stop) of the model output that belong to this target
    start:          int
    stop:           int

    # columns [target_start, target_stop) of the target tensor that hold this target
    target_start:   int
    target_stop:    int

    def slice(self, out: Tensor) -> Tensor:
        """Extracts this targets output values from the model output tensor."""
        return self.task.slice(out, self.start, self.stop)

    def loss(self, out: Tensor, targets: Tensor, weights: Tensor) -> Tensor:
        """Loss for this target, given the full model output and the full target tensor."""
        return self.task.weighted_loss(self.slice(out), targets[:, self.target_start:self.target_stop], weights)


@dataclass(frozen=True)
class TaskSubLayout:
    """A sublayout containing a subset of task heads."""
    # positions of the chosen targets in the full layout
    positions:      tuple[int, ...]

    # columns of the chosen targets in the model output and in the target tensor
    out_index:      Tensor
    target_index:   Tensor

    # layouts of the selected output columns and of the selected target columns
    out_layout:     SegmentLayout
    target_layout:  SegmentLayout

    def to(self, device: torch.device) -> TaskSubLayout:
        return dataclasses.replace(
            self,
            out_index=self.out_index.to(device),
            target_index=self.target_index.to(device),
            out_layout=self.out_layout.to(device),
            target_layout=self.target_layout.to(device),
        )

    def select(self, out: SegmentedTensor, target: SegmentedTensor) -> tuple[SegmentedTensor, SegmentedTensor]:
        """Keep only the chosen targets, in both the model output and the target tensor."""
        return (
            SegmentedTensor(out.data.index_select(1, self.out_index), self.out_layout),
            SegmentedTensor(target.data.index_select(1, self.target_index), self.target_layout),
        )


@dataclass(frozen=True)
class TaskLayout:
    """The layout of tasks used to parse and process the output tensor."""
    heads: tuple[TaskHead, ...]

    @cached_property
    def names(self) -> list[str]:
        return [head.name for head in self.heads]

    @cached_property
    def out_offsets(self) -> Tensor:
        """Where each target starts in the model output. Returns a CPU tensor."""
        return torch.tensor([0, *(head.stop for head in self.heads)], dtype=torch.long)

    def drop_ignored(self, targets: SegmentedTensor) -> SegmentedTensor:
        """Return the targets with ignored values set to NaN. Each task decides which values it ignores."""
        columns = [head.task.drop_ignored(targets.data[:, head.target_start:head.target_stop]) for head in self.heads]
        return SegmentedTensor(torch.cat(columns, dim=1), targets.layout)

    def loss(self, out: SegmentedTensor, targets: SegmentedTensor, weights: Tensor) -> Tensor:
        """Sum of the losses of all targets."""
        return torch.stack([head.loss(out.data, targets.data, weights) for head in self.heads]).sum()

    def of_kind(self, kind: TaskKind) -> TaskSubLayout:
        """The targets filtered to the given kind."""
        return self._subset([i for i, head in enumerate(self.heads) if head.task.kind == kind])

    def normalized(self) -> TaskSubLayout:
        """The targets filtered to those that require normalization."""
        return self._subset([i for i, head in enumerate(self.heads) if head.task.norm_targets])

    def _subset(self, positions: list[int]) -> TaskSubLayout:
        heads = [self.heads[i] for i in positions]
        names = [head.name for head in heads]

        out_index = [c for head in heads for c in range(head.start, head.stop)]
        target_index = [c for head in heads for c in range(head.target_start, head.target_stop)]

        out_widths = [head.stop - head.start for head in heads]
        target_widths = [head.target_stop - head.target_start for head in heads]

        return TaskSubLayout(
            positions=tuple(positions),
            out_index=torch.tensor(out_index, dtype=torch.long),
            target_index=torch.tensor(target_index, dtype=torch.long),
            out_layout=SegmentLayout.build(names, _offsets(out_widths)),
            target_layout=SegmentLayout.build(names, _offsets(target_widths)),
        )


def _offsets(widths: list[int]) -> Tensor:
    """Turn a list of widths into offsets that start at 0."""
    return torch.tensor([0, *accumulate(widths)], dtype=torch.long)
