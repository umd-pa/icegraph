# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import TypeVar
from abc import ABC

from ..component import Component

__all__ = ["Scheduler"]


C = TypeVar("C")


class Scheduler(Component[C], ABC):
    """Changes the learning rate during training."""

    def step_batch(self) -> None:
        """Called after every training batch (after weight update)."""
        return

    def step_epoch(self, val_loss: float | None) -> None:
        """Called at the end of every epoch. ``val_loss`` is None if validation did not run."""
        return
