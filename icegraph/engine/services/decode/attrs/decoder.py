# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

import time
from abc import abstractmethod, ABC
from typing import TypeVar, Iterator, Callable, final

import numpy as np

from icegraph.common.plugins import Plugin
from icegraph.statistics import StatisticService
from icegraph.typing.common import ArrayI
from icegraph.common.record import GlobalAttributes, Attributes

from .types import AttributeDecoderContext

import logging
logger = logging.getLogger(__name__)

__all__ = ["AttributeDecoder"]


C = TypeVar("C")


class AttributeDecoder(Plugin[C, AttributeDecoderContext], ABC):
    """Provides methods for decoding dataset attributes."""

    @final
    def extract_columns(self, role: str) -> list[str]:
        start = time.perf_counter()
        columns = self._extract_columns(
            role,
            attrs=self._ctx.attrs,
            global_attrs=self._ctx.global_attrs
        )

        if columns is None:
            return []

        cls = type(self).__name__

        if not isinstance(columns, list):
            raise TypeError(
                f"{cls}._extract_columns() must return a list[str], "
                f"got {type(columns).__name__}."
            )
        for i, item in enumerate(columns):
            if not isinstance(item, str):
                raise TypeError(
                    f"{cls}._extract_columns() must return a list[str]; "
                    f"element [{i}] is {type(item).__name__}."
                )

        logger.debug(f"[DecodeService] Extracted column data for role '{role}' in {time.perf_counter() - start} s.")
        return columns

    @abstractmethod
    def _extract_columns(
            self, role: str, *,
            attrs: Callable[[], Iterator[Attributes]], global_attrs: GlobalAttributes
    ) -> list[str] | None:
        ...

    @final
    def extract_dtypes(self, role: str) -> list[str]:
        """Dtype each column of a role was written with, empty if unrecorded."""
        start = time.perf_counter()
        dtypes = self._extract_dtypes(
            role,
            attrs=self._ctx.attrs,
            global_attrs=self._ctx.global_attrs
        )

        if dtypes is None:
            return []

        cls = type(self).__name__

        if not isinstance(dtypes, list):
            raise TypeError(
                f"{cls}._extract_dtypes() must return a list[str], "
                f"got {type(dtypes).__name__}."
            )
        for i, item in enumerate(dtypes):
            if not isinstance(item, str):
                raise TypeError(
                    f"{cls}._extract_dtypes() must return a list[str]; "
                    f"element [{i}] is {type(item).__name__}."
                )
            try:
                np.dtype(item)
            except TypeError as e:
                raise ValueError(
                    f"{cls}._extract_dtypes() element [{i}] is not a dtype: {item!r}."
                ) from e

        # ensure one dtype per column
        num_columns = len(self.extract_columns(role))
        if len(dtypes) != num_columns:
            raise ValueError(
                f"{cls}._extract_dtypes() must return one dtype per column; role {role} "
                f"has {num_columns} column(s), got {len(dtypes)} dtype(s)."
            )

        logger.debug(f"[DecodeService] Extracted dtypes for role '{role}' in {time.perf_counter() - start} s.")
        return dtypes

    @abstractmethod
    def _extract_dtypes(
            self, role: str, *,
            attrs: Callable[[], Iterator[Attributes]], global_attrs: GlobalAttributes
    ) -> list[str] | None:
        ...

    @final
    def extract_offsets(self, role: str) -> ArrayI:
        start = time.perf_counter()
        offsets = self._extract_offsets(
            role,
            attrs=self._ctx.attrs,
            global_attrs=self._ctx.global_attrs
        )

        if offsets is None:
            return np.zeros(1).astype(np.int64)

        cls = type(self).__name__

        if not isinstance(offsets, np.ndarray):
            raise TypeError(
                f"{cls}._extract_offsets() must return an ndarray, "
                f"got {type(offsets).__name__}."
            )

        if not np.issubdtype(offsets.dtype, np.integer):
            raise TypeError(
                f"{cls}._extract_offsets() must return an integer ndarray, "
                f"got dtype {offsets.dtype}."
            )

        if offsets.ndim != 1:
            raise ValueError(
                f"{cls}._extract_offsets() must return a 1D ndarray, "
                f"got {offsets.ndim}D with shape {offsets.shape}."
            )

        # cross-check length against the columns for this role: n columns -> n+1 offsets
        num_columns = len(self.extract_columns(role))
        expected = num_columns + 1
        if offsets.size != expected:
            raise ValueError(
                f"{cls}._extract_offsets() must return L+1 offsets for L columns; "
                f"role {role} has {num_columns} column(s), expected {expected} "
                f"offsets, got {offsets.size}."
            )

        if offsets[0] != 0:
            raise ValueError(
                f"{cls}._extract_offsets() must start at 0, "
                f"got {offsets[0]}."
            )

        diffs = np.diff(offsets)
        if not np.all(diffs > 0):
            bad = int(np.argmin(diffs))
            raise ValueError(
                f"{cls}._extract_offsets() must be strictly increasing; "
                f"offsets[{bad}]={offsets[bad]} >= offsets[{bad + 1}]={offsets[bad + 1]}."
            )

        logger.debug(f"[DecodeService] Extracted offset data for role '{role}' in {time.perf_counter() - start} s.")
        return offsets

    @abstractmethod
    def _extract_offsets(
            self, role: str, *,
            attrs: Callable[[], Iterator[Attributes]], global_attrs: GlobalAttributes
    ) -> ArrayI | None:
        ...

    @final
    def extract_keys(self, split: int) -> ArrayI:
        start = time.perf_counter()
        keys = self._extract_keys(
            split,
            attrs=self._ctx.attrs,
            global_attrs=self._ctx.global_attrs
        )

        cls = type(self).__name__

        if not isinstance(keys, np.ndarray):
            raise TypeError(
                f"{cls}._extract_keys() must return a numpy ndarray, "
                f"got {type(keys).__name__}."
            )

        if not np.issubdtype(keys.dtype, np.integer):
            raise TypeError(
                f"{cls}._extract_keys() must return an integer array, "
                f"got dtype {keys.dtype.str}."
            )

        logger.debug(f"[DecodeService] Extracted keys for split '{split}' in {time.perf_counter() - start} s.")
        return keys

    @abstractmethod
    def _extract_keys(
            self, split: int, *,
            attrs: Callable[[], Iterator[Attributes]], global_attrs: GlobalAttributes
    ) -> ArrayI | None:
        ...

    @final
    def extract_stats(self, key: tuple[int, str]) -> StatisticService:
        start = time.perf_counter()
        split, role = key
        stats = self._extract_stats(
            split, role,
            attrs=self._ctx.attrs,
            global_attrs=self._ctx.global_attrs
        )

        cls = type(self).__name__

        if not isinstance(stats, StatisticService):
            raise TypeError(
                f"{cls}._extract_stats() must return a StatisticService instance, got {type(stats).__name__}"
            )

        logger.debug(f"[DecodeService] Extracted statistics for role '{role}', split '{split}' in {time.perf_counter() - start} s.")
        return stats

    @abstractmethod
    def _extract_stats(
            self, split: int, role: str, *,
            attrs: Callable[[], Iterator[Attributes]], global_attrs: GlobalAttributes
    ) -> StatisticService:
        ...

    @final
    def extract_classlist(self, column: str) -> list[int]:
        """Every class index recorded for a column across the whole dataset."""
        start = time.perf_counter()
        classlist = self._extract_classlist(
            column,
            attrs=self._ctx.attrs,
            global_attrs=self._ctx.global_attrs
        )

        cls = type(self).__name__

        if not isinstance(classlist, list):
            raise TypeError(
                f"{cls}._extract_classlist() must return a list[int], "
                f"got {type(classlist).__name__}."
            )
        for i, item in enumerate(classlist):
            if not isinstance(item, int) or isinstance(item, bool):
                raise TypeError(
                    f"{cls}._extract_classlist() must return a list[int]; "
                    f"element [{i}] is {type(item).__name__}."
                )

        if not classlist:
            raise ValueError(
                f"{cls}._extract_classlist() must return at least one class; "
                f"column '{column}' has none."
            )

        logger.debug(f"[DecodeService] Extracted class list for column '{column}' in {time.perf_counter() - start} s.")
        return classlist

    @abstractmethod
    def _extract_classlist(
            self, column: str, *,
            attrs: Callable[[], Iterator[Attributes]], global_attrs: GlobalAttributes
    ) -> list[int]:
        ...
