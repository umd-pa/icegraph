# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Callable
from dataclasses import dataclass

from torch import Tensor

from icegraph.common.transforms import Space

from ...types import ComponentContext

__all__ = ["TransformerSpec", "TransformerContext"]


@dataclass(frozen=True)
class TransformerSpec:
    space:  Space
    base:   int


@dataclass(frozen=True)
class TransformerContext(ComponentContext):
    # the bijector's norm_columns, which returns the target columns to map
    norm_columns:   Callable[..., Tensor]
