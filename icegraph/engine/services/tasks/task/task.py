# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from abc import abstractmethod, ABC
from typing import ClassVar, TypeVar

from torch import Tensor

from icegraph.common.plugins import Plugin
from icegraph.common.engine import TaskKind

from .config import BaseTaskConfig
from .types import TaskContext, WeightMode

__all__ = ["Task"]


C = TypeVar("C", bound=BaseTaskConfig)


class Task(Plugin[C, TaskContext], ABC):
    """
    Training strategy for one target.

    The user selects one task for each target in config. The task determines how many
    model output columns the target gets, how that part of the output is sliced
    out, and how the loss for it is computed. One model can mix tasks, for example
    regression on one target and classification on another.
    """

    # task type (classification or regression)
    # None means none of the built-in metrics or plots can read it
    kind: ClassVar[TaskKind | None] = None

    def build(self) -> None:
        return

    @abstractmethod
    def width(self) -> int:
        """Number of model output columns this target needs."""
        ...

    @property
    def norm_targets(self) -> bool:
        """
        Whether this target is transformed and normalized the same way as the features.
        A task that returns True must give the target exactly one output column for
        each target column.
        """
        return False

    def drop_ignored(self, target: Tensor) -> Tensor:
        """
        Return the target with ignored values set to NaN. ``error`` must leave those NaN values out.
        The default ignores nothing.

        ``target`` is still in target units, it has not been transformed or normalized yet.
        """
        return target

    def slice(self, out: Tensor, start: int, stop: int) -> Tensor:
        """Return this target's part of the model output, from the column range [start, stop)."""
        return out[:, start:stop]

    def weighted_loss(self, out: Tensor, target: Tensor, weights: Tensor) -> Tensor:
        """
        Loss for this target, reduced to a scalar.

        ``weights`` has one weight per sample, or is empty if the dataset has no weights.
        """
        # compute per-sample error
        error, kept = self.error(out, target)

        # weight the error and reduce
        if self.config.sample_weights is not None:
            weights = self._sample_weights(weights, self.config.sample_weights).reshape(-1, 1)
            total = (error * weights).sum()

            if self.config.reduction == "mean":
                # the clamp is for a batch where every weight is zero
                total = total / (kept * weights).sum().clamp(min=1e-300)

            return total.to(out.dtype)

        total = error.sum()
        if self.config.reduction == "sum":
            return total

        # mean over the kept entries
        # a batch with no target values for this target adds nothing rather than NaN
        return total / kept.sum().clamp(min=1e-30)

    def _sample_weights(self, weights: Tensor, mode: WeightMode) -> Tensor:
        """How much each sample counts in the loss."""
        if weights.numel() == 0:
            raise ValueError(
                f"{type(self).__name__}: sample_weights is set for target '{self._ctx.target}', "
                f"but the dataset has no weights."
            )

        # needs to be upcast to float64 because 1 / weight can be too large for float32
        weights = weights.double()

        if mode == "direct":
            return weights

        # sample with a weight of zero is left out
        return (1 / weights).masked_fill(weights == 0, 0.0)

    @abstractmethod
    def error(self, out: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        """
        Error for this target, and how much each entry counts in the mean.

        Both are 2D, with one row per sample. Any entries that are left out, such as NaN targets,
        must have an error of 0 and count 0 (or False).

        ``out``, ``target`` must be filtered to this specific task values, this is generally handled by the TaskHead.
        """
        ...
