# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from pydantic import BaseModel

from .types import ReductionType, WeightMode

__all__ = ["BaseTaskConfig"]


class BaseTaskConfig(BaseModel):
    reduction:      ReductionType       = "mean"
    sample_weights: WeightMode | None   = None  # None counts every sample the same
