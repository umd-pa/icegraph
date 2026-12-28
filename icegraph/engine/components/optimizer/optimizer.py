# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import TypeVar
from abc import abstractmethod, ABC

import torch

from ..component import Component

__all__ = ["Optimizer"]


C = TypeVar("C")


class Optimizer(Component[C], ABC):

    @abstractmethod
    def step(self) -> None:
        ...

    @abstractmethod
    def zero_grad(self, set_to_none: bool = True) -> None:
        ...

    @property
    def torch_optimizer(self) -> torch.optim.Optimizer:
        """The underlying torch optimizer. Only needed when used with a scheduler."""
        raise NotImplementedError(f"{type(self).__name__} must implement 'torch_optimizer' to be used with a scheduler.")
