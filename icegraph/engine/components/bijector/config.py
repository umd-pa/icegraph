# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from pydantic import BaseModel

from ..config import ComponentConfig

from .transformer import SpaceSelection

__all__ = ["BijectorConfig"]


class BijectorConfig(BaseModel):
    # the value space of each column, by column name
    # this component passes them to its transformer
    transforms:     dict[str, SpaceSelection]

    # the normalizer is selected by name, the same way a component is
    normalizer:     ComponentConfig
