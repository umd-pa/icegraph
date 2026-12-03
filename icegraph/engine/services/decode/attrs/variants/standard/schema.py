# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, StrictInt

from icegraph.common.record import Array, ScalarList

__all__ = ["ColumnMetadata", "GlobalColumns", "SplitMap", "Stats", "LocalColumns", "ColumnUnique"]


class ColumnMetadata(BaseModel):
    """Required data for each stored column."""

    # one entry per source column packed into the stored one
    names:  ScalarList[str]
    dtypes: ScalarList[str]

    # where each source column starts in the packed width, L + 1 of them
    offset: Array


class GlobalColumns(BaseModel):
    columns: dict[str, ColumnMetadata]


class SplitMap(BaseModel):
    splitmap: Array


class Stats(BaseModel):
    stats: dict[str, dict[str, Any]]


class LocalColumns(BaseModel):
    """Per-column metadata stored in each shard, keyed by column name."""
    columns: dict[str, dict[str, Any]]


class ColumnUnique(BaseModel):
    """The distinct values of one column in one shard, written by the 'unique' processor."""
    unique: ScalarList[StrictInt]
