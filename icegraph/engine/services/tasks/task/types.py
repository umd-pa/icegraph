# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias

from icegraph.common.plugins import PluginContext

if TYPE_CHECKING:
    from ...decode import DecodeService

__all__ = ["TaskContext", "ReductionType", "WeightMode"]


ReductionType: TypeAlias = Literal["mean", "sum"]

# weight each sample by its weight or inverse weight
WeightMode: TypeAlias = Literal["direct", "inverse"]


@dataclass(frozen=True)
class TaskContext(PluginContext):
    # name of the target column this task trains on
    target:         str

    # number of stored columns under this target name
    target_width:   int

    # the decode service, used to read dataset details such as class lists
    decode:         DecodeService
