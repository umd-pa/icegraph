# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any

# local package
from icegraph.common.factory import PluginFactory

# local subpackage
from .task import Task

# implementations
from . import variants

__all__ = ["TaskFactory"]


class TaskFactory(PluginFactory[Task[Any]]):
    pass


# register each internal module
for name in variants.__all__:
    TaskFactory.register(getattr(variants, name))
