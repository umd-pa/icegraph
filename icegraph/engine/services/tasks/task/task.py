# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from abc import abstractmethod, ABC
from typing import ClassVar, TypeVar

from torch import Tensor

from icegraph.common.plugins import Plugin
from icegraph.common.engine import TaskKind

from .types import TaskContext

__all__ = ["Task"]


C = TypeVar("C")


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
        Return the target with ignored values set to NaN. ``loss`` must skip those NaN values.
        The default ignores nothing.

        ``target`` is still in target units, it has not been transformed or normalized yet.
        """
        return target

    def slice(self, out: Tensor, start: int, stop: int) -> Tensor:
        """Return this target's part of the model output, from the column range [start, stop)."""
        return out[:, start:stop]

    @abstractmethod
    def loss(self, out: Tensor, target: Tensor, weights: Tensor) -> Tensor:
        """
        Loss for this target, reduced to a scalar.

        ``out``, ``target`` must be filtered to this specific task values, this is generally handled by the TaskHead.
        """
        ...
