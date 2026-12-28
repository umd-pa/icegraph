# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from typing import Any

# local package
from icegraph.engine.components.factory import ComponentFactoryBase

# local subpackage
from .scheduler import Scheduler

# implementations
from .variants import CosineAnnealingLR, StepLR, ReduceLROnPlateau

__all__ = ["SchedulerFactory"]


class SchedulerFactory(ComponentFactoryBase[Scheduler[Any]]):
    pass


# register each internal module
for module in [CosineAnnealingLR, StepLR, ReduceLROnPlateau]:
    SchedulerFactory.register(module)
