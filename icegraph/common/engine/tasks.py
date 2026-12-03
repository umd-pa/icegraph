# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from enum import StrEnum

__all__ = ["TaskKind"]


class TaskKind(StrEnum):
    # the output holds one score per class, and the target holds one class index
    CLASSIFICATION  = "classification"

    # the output holds one predicted value per target column
    REGRESSION      = "regression"
