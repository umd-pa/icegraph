# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

__all__ = ["TaskConfig"]


class TaskConfig(BaseModel):
    # each target column name maps to its task plugin
    targets: dict[str, TaskSelection] = Field(default_factory=dict)


class TaskSelection(BaseModel):
    name: str
    kwargs: dict[str, Any]  # this can vary by task so not enforced here
