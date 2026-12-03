# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from ...types import ReductionType

__all__ = ["RegressionConfig"]


class RegressionConfig(BaseModel):
    norm_targets:   bool                    = True  # transform and normalize the target the same way as the features
    loss:           Literal["mse", "l1"]    = "mse"
    reduction:      ReductionType           = "mean"
    ignore_nan:     bool                    = False  # leave out NaN targets
