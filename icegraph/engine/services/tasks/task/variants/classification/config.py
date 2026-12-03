# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from pydantic import BaseModel, Field

from ...types import ReductionType

__all__ = ["ClassificationConfig"]


class ClassificationConfig(BaseModel):
    reduction:          ReductionType       = "mean"
    weight:             list[float] | None  = None  # one weight per class
    ignore_index:       int                 = -100
    label_smoothing:    float               = Field(default=0.0, ge=0.0, le=1.0)
