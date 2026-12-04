# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Callable
from dataclasses import dataclass

from torch import Tensor

from icegraph.common.data import ColumnarRole

from ...types import ComponentContext
from ..transformer.types import TransformerSpec

__all__ = ["NormalizerContext"]


@dataclass(frozen=True)
class NormalizerContext(ComponentContext):
    # the bijector's norm_columns, which returns the target columns to map
    norm_columns:   Callable[..., Tensor]

    # the transformer's spec_list, which returns the value space and log base of each column
    specs:          Callable[[ColumnarRole], list[TransformerSpec]]
