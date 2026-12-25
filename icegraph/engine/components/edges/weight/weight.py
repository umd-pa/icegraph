# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import TypeVar, final
from abc import abstractmethod, ABC

from torch import Tensor
from torch.nn import Module

from icegraph.common.plugins import Plugin
from icegraph.common.data import GraphBatch

from .types import EdgeWeightContext

__all__ = ["EdgeWeight"]


C = TypeVar("C")


class EdgeWeight(Plugin[C, EdgeWeightContext], Module, ABC):
    """Computes edge attributes for an edge index that an edge builder already made.

    An edge builder can hold any number of these. Each one runs on the same edge
    index, and the builder concatenates their outputs along dim 1 in config order.
    """

    def build(self) -> None:
        return

    @abstractmethod
    def width(self) -> int:
        """
        Number of edge attribute columns this weight produces.

        This must not depend on how many input columns the weight gets. It is called on every
        batch, so return a plain number and never read a GPU tensor here (to avoid syncs).
        """
        ...

    @final
    def forward(self, batch: GraphBatch) -> Tensor:
        """Forward pass through the edge weight."""
        edge_attr = self.build_attr(batch)

        # internal validation
        expected = (batch.edge_index.shape[1], self.width())
        if edge_attr.shape != expected:
            raise ValueError(
                f"Edge weight '{self.name}' returned edge attributes of shape {tuple(edge_attr.shape)}, "
                f"expected shape {expected}."
            )

        return edge_attr

    @abstractmethod
    def build_attr(self, batch: GraphBatch) -> Tensor:
        ...
