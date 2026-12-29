# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor
import torch.nn.functional as F

from icegraph.common.engine import TaskKind
from icegraph.common.tensors import DualResidentTensor

from ...task import Task

from .config import ClassificationConfig

__all__ = ["Classification"]


class Classification(Task[ClassificationConfig]):
    """
    Classification on one target column.

    The target column contains a class index. The target gets one output column per
    class, and the task trains those columns with a cross-entropy loss.
    """
    name: ClassVar[str] = "classification"
    version: ClassVar[int] = 1

    kind: ClassVar[TaskKind | None] = TaskKind.CLASSIFICATION

    _weight: DualResidentTensor | None

    def build(self) -> None:
        # the class weights are kept on CPU and copied to the accelerator once, on first use
        weight = self.config.weight
        self._weight = None if weight is None else DualResidentTensor(torch.tensor(weight, dtype=torch.float32))

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> ClassificationConfig:
        return ClassificationConfig(**config)

    def width(self) -> int:
        # one column for each class index
        return max(self._ctx.decode.get_classlist(self._ctx.target)) + 1

    def error(self, out: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        # the target column is float even for indices, cross-entropy needs it as an integer
        # nan targets are assigned the ignored index so cross-entropy leaves them out too
        labels = target.squeeze(-1).nan_to_num(self.config.ignore_index).long()

        # omit nan targets and ignored indices
        keep = labels != self.config.ignore_index

        class_weights = None if self._weight is None else self._weight.on(out.device)

        error = F.cross_entropy(
            out, labels,
            weight=class_weights,
            reduction="none",
            ignore_index=self.config.ignore_index,
            label_smoothing=self.config.label_smoothing,
        )

        # each event counts as much as its class weight
        if class_weights is not None:
            keep = keep * class_weights[labels * keep]

        # return both as columns
        return error.reshape(-1, 1), keep.reshape(-1, 1)
