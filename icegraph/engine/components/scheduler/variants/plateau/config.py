# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["Config"]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    factor:         float                   = Field(0.1, gt=0., lt=1.)
    patience:       int                     = 10
    threshold:      float                   = 1e-4
    threshold_mode: Literal["rel", "abs"]   = "rel"
    cooldown:       int                     = 0
    min_lr:         float                   = 0.0
    eps:            float                   = 1e-8
