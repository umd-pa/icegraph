# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import dataclass

from icegraph.common.plugins import PluginContext

if TYPE_CHECKING:
    from ..services import ServiceManager
    from ..status import Status

    from .manager import ComponentManager

__all__ = ["ComponentContext"]


@dataclass(frozen=True)
class ComponentContext(PluginContext):
    services: ServiceManager
    status: Status
    components: ComponentManager
    debug: bool
