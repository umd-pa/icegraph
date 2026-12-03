# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

__all__ = ["DecodeConfig", "KeyMapConfig"]


class KeyMapConfig(BaseModel):
    truth:      str = "truth"  # both targets and auxiliary are derived from truth
    features:   str = "features"

    # the weights role reads whatever the weight decoder needs, which for simulation
    # is the per-event generation data rather than a weight, hence the default
    weights:    str = "generation"


class DecodeConfig(BaseModel):
    attrs:      PluginConfig
    records:    PluginConfig

    features:   list[str] = Field(default_factory=list)

    # each target column name maps to its task plugin
    targets:    dict[str, PluginConfig] = Field(default_factory=dict)

    auxiliary:  list[str] = Field(default_factory=list)

    # if the user has different names in data
    keymap:     KeyMapConfig = Field(default_factory=KeyMapConfig)


class PluginConfig(BaseModel):
    name:   str
    kwargs: dict[str, Any]
