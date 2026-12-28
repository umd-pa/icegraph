# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import ClassVar, Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR as _CosineAnnealingLR

from icegraph.common.engine import ComponentKind
from icegraph.engine.components.scheduler import Scheduler

from .config import Config

__all__ = ["CosineAnnealingLR"]


class CosineAnnealingLR(Scheduler[Config]):
    name: ClassVar[str] = "cosine"
    version: ClassVar[int] = 1

    _sched: _CosineAnnealingLR | None

    def build(self) -> None:
        self._sched = None

    def on_attach(self) -> None:
        optimizer = self._ctx.components.require(ComponentKind.OPTIMIZER, required_by=type(self))
        self._sched = self._build_scheduler(optimizer.torch_optimizer)

    def _build_scheduler(self, optimizer: Optimizer) -> _CosineAnnealingLR:
        return _CosineAnnealingLR(
            optimizer,
            T_max=self.config.T_max,
            eta_min=self.config.eta_min
        )

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> Config:
        return Config(**config)

    def step_epoch(self, val_loss: float | None) -> None:
        if self._sched is None:
            raise RuntimeError("Scheduler not built")
        self._sched.step()
