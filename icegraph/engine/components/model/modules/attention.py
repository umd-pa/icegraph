# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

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

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        # B: batch size
        # N: token count
        # D: token size
        B, N, D = x.shape

        # this reshaping step can be done in one line using q, k, v = (...).permute(2, 0, 3, 1, 4)
        # but that is completely unreadable and has negligible performance benefits
        # so i have decided to take the more verbose route that is actually maintainable

        # split the output of linear input layer (with dim(-1) = 3*d_model) into three chunks,
        # assigning even slices of expanded features to each chunk, then unbind along dim 2
        # this yields 3 equal-shape matrices (q, k, v)
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).unbind(2)

        # [B, N, heads, D // heads] -> [B, heads, N, D // heads], so attention runs between DOMs
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        x = F.scaled_dot_product_attention(
            q, k, v,
            # use the same mask for every head and every query
            attn_mask=mask[:, None, None, :],
            # this function does not turn dropout off in eval mode by itself
            dropout_p=self.dropout if self.training else 0.
        )

        # invert transposition and join the heads back together
        # [B, heads, N, D // heads] -> [B, N, D]
        return self.out(x.transpose(1, 2).reshape(B, N, D))
