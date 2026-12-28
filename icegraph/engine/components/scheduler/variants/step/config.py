# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["Config"]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_size:  int     = Field(ge=1)
    gamma:      float   = 0.1
