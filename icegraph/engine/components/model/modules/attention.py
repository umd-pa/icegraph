# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import Module, Linear
import torch.nn.functional as F

__all__ = ["SelfAttention"]


class SelfAttention(Module):
    """Multi-head self-attention."""

    def __init__(self, d_model: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.dropout = dropout

        # one layer makes the queries, keys and values together
        self.qkv = Linear(d_model, 3 * d_model)
        self.out = Linear(d_model, d_model)

    def forward(self, x: Tensor, sizes: tuple[int, ...]) -> Tensor:
        # M: DOMs in the whole batch
        # D: token size
        M, D = x.shape

        # this reshaping step can be done in one line using q, k, v = (...).permute(2, 0, 3, 1, 4)
        # but that is completely unreadable and has negligible performance benefits
        # so i have decided to take the more verbose route that is actually maintainable

        # split the output of linear input layer (with dim(-1) = 3*d_model) into three chunks,
        # assigning even slices of expanded features to each chunk, then unbind along dim 2
        # this yields 3 equal-shape matrices (q, k, v)
        q, k, v = self.qkv(x).view(1, M, 3, self.heads, D // self.heads).unbind(2)

        # [1, M, heads, D // heads] -> [1, heads, M, D // heads], so attention runs between DOMs
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # scaled_dot_product_attention does not turn dropout off in eval mode by itself
        dropout = self.dropout if self.training else 0.

        # each DOM only attends to the DOMs of its own event, so attention runs once per event
        # sizes holds the number of DOMs in each event, so nothing has to be padded
        # all the reshaping is done once for the whole batch, so each event only costs one call
        x = torch.cat([
            F.scaled_dot_product_attention(q_i, k_i, v_i, dropout_p=dropout)
            for q_i, k_i, v_i in zip(q.split(sizes, dim=2), k.split(sizes, dim=2), v.split(sizes, dim=2))
        ], dim=2)

        # invert transposition and join the heads back together
        # [1, heads, M, D // heads] -> [M, D]
        return self.out(x.transpose(1, 2).reshape(M, D))
