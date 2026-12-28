# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from torch import Tensor
from torch.nn import Module, LayerNorm, Linear, Dropout
from torch_geometric.nn import GINEConv

from .swiglu import SwiGLU
from .attention import SelfAttention

__all__ = ["TransformerLayer", "GINEConvLayer"]


class TransformerLayer(Module):
    """One transformer layer: attention, then SwiGLU. Residual connections for each."""

    def __init__(self, d_model: int, heads: int, dropout: float, hidden_dim: int | None = None, bias: bool = True) -> None:
        super().__init__()
        self.attention_norm = LayerNorm(d_model)
        self.attention = SelfAttention(d_model, heads, 0.)
        self.mlp_norm = LayerNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim, bias)
        self.drop = Dropout(dropout)

    def forward(self, x: Tensor, sizes: tuple[int, ...], ptr: Tensor) -> Tensor:
        x = x + self.drop(self.attention(self.attention_norm(x), sizes, ptr))
        return x + self.drop(self.mlp(self.mlp_norm(x)))


class GINEConvLayer(Module):

    def __init__(self, d_model: int, train_eps: bool, eps: float, edge_channels: int, hidden_dim: int | None = None, bias: bool = True) -> None:
        super().__init__()
        self.conv_norm = LayerNorm(d_model)
        self.conv = GINEConv(
            Linear(d_model, d_model),
            aggr="mean",
            train_eps=train_eps,
            eps=eps,
            edge_dim=edge_channels
        )
        self.mlp_norm = LayerNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim, bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        x = x + self.conv(self.conv_norm(x), edge_index, edge_attr)
        return x + self.mlp(self.mlp_norm(x))
