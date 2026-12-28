# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import ClassVar, Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau as _ReduceLROnPlateau

from icegraph.common.engine import ComponentKind
from icegraph.engine.components.scheduler import Scheduler

from .config import Config

__all__ = ["ReduceLROnPlateau"]


class ReduceLROnPlateau(Scheduler[Config]):
    name: ClassVar[str] = "plateau"
    version: ClassVar[int] = 1

    _sched: _ReduceLROnPlateau | None

    def build(self) -> None:
        self._sched = None

    def on_attach(self) -> None:
        optimizer = self._ctx.components.require(ComponentKind.OPTIMIZER, required_by=type(self))
        self._sched = self._build_scheduler(optimizer.torch_optimizer)

    def _build_scheduler(self, optimizer: Optimizer) -> _ReduceLROnPlateau:
        return _ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.config.factor,
            patience=self.config.patience,
            threshold=self.config.threshold,
            threshold_mode=self.config.threshold_mode,
            cooldown=self.config.cooldown,
            min_lr=self.config.min_lr,
            eps=self.config.eps
        )

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> Config:
        return Config(**config)

    def step_epoch(self, val_loss: float | None) -> None:
        if self._sched is None:
            raise RuntimeError("Scheduler not built")

        # nothing to compare if validation did not run this epoch
        if val_loss is not None:
            self._sched.step(val_loss)
