# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor
import torch.nn.functional as F

from icegraph.common.engine import TaskKind

from ...task import Task

from .config import RegressionConfig

__all__ = ["Regression"]


class Regression(Task[RegressionConfig]):
    """
    Regression on one target.

    The target gets one output column per target column, and each output column
    predicts the value of its target column. The loss is the mean squared error
    (``mse``) or the mean absolute error (``l1``).
    """
    name: ClassVar[str] = "regression"
    version: ClassVar[int] = 1

    kind: ClassVar[TaskKind | None] = TaskKind.REGRESSION

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> RegressionConfig:
        return RegressionConfig(**config)

    def width(self) -> int:
        # one output column per target column
        return self._ctx.target_width

    @property
    def norm_targets(self) -> bool:
        return self.config.norm_targets

    def loss(self, out: Tensor, target: Tensor, weights: Tensor) -> Tensor:
        if not self.config.ignore_nan:
            loss_fn = F.mse_loss if self.config.loss == "mse" else F.l1_loss
            return loss_fn(out, target, reduction=self.config.reduction)

        # Leave out NaN targets by setting their error to zero. Picking out the kept
        # entries with a boolean mask would force a GPU sync, so it is not used here.
        keep = ~target.isnan()
        diff = torch.where(keep, out - target, 0.0)
        error = diff.square() if self.config.loss == "mse" else diff.abs()

        total = error.sum()
        if self.config.reduction == "sum":
            return total

        # mean over the kept entries
        # a batch with no target values for this target adds nothing, rather than NaN
        return total / keep.sum().clamp(min=1)
