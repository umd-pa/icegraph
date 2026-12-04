# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from pydantic import BaseModel

from ..config import ComponentConfig

__all__ = ["BijectorConfig"]


class BijectorConfig(BaseModel):
    # each part is selected by name, the same way a component is
    transformer:    ComponentConfig
    normalizer:     ComponentConfig
