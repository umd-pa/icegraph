# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from torch import Tensor
from torch.nn import Module, Linear
import torch.nn.functional as F

__all__ = ["SwiGLU"]


class SwiGLU(Module):
    def __init__(self, d_model: int, hidden_dim: int | None = None, bias: bool = True):
        super().__init__()

        # default hidden dims are 8 * d_model / 3, so it matches in parameter size with standard MLP
        hidden_dim = hidden_dim or int(8 * d_model / 3)

        # this can give a weird number however, so I round to the nearest multiple of 64 for hardware efficiency
        hidden_dim = 64 * ((hidden_dim + 63) // 64)

        # input and output linear layers
        self.w12 = Linear(d_model, 2 * hidden_dim, bias=bias)
        self.w3 = Linear(hidden_dim, d_model, bias=bias)

    def forward(self, x: Tensor):
        # decompress to compute gate and value
        gate, value = self.w12(x).chunk(2, dim=-1)

        # apply silu and recompress
        return self.w3(F.silu(gate) * value)
