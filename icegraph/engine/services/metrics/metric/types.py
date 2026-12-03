# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from icegraph.common.plugins import PluginContext

if TYPE_CHECKING:
    from icegraph.engine.services.decode.tasks import TaskLayout

__all__ = ["MetricContext"]


@dataclass(frozen=True)
class MetricContext(PluginContext):
    # how the model output is split between the targets, and the task that trains each one
    task_layout: TaskLayout
