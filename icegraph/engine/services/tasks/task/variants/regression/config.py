# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ...types import ReductionType

__all__ = ["RegressionConfig"]


class IgnoreConfig(BaseModel):
    tolerance:      float                       = 1.0e-6
    values:         list[float]                 = Field(default_factory=list)
    ranges:         list[tuple[float, float]]   = Field(default_factory=list)

class RegressionConfig(BaseModel):
    norm_targets:   bool                        = True  # transform and normalize the target the same way as the features
    loss:           Literal["mse", "l1"]        = "mse"
    reduction:      ReductionType               = "mean"
    ignore:         IgnoreConfig                = Field(default_factory=IgnoreConfig)
