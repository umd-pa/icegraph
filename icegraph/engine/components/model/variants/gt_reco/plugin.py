# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

import logging
from typing import Any, ClassVar

from torch import Tensor
from torch.nn import Module, Sequential, Linear, GELU, ModuleList, LayerNorm
from torch_geometric.nn import global_mean_pool

from icegraph.common.data import GraphBatch
from icegraph.engine.components.model import Model

from ...modules import GINEConvLayer, TransformerLayer

from .config import GTRecoConfig

__all__ = ["GTReco"]

logger = logging.getLogger(__name__)


class GTReco(Model[GTRecoConfig]):
    """Graph transformer for I3 event reconstructions."""

    name: ClassVar[str] = "gt-reco"
    version: ClassVar[int] = 1

    embedding:      Module
    graph_encoder:  ModuleList
    transformer:    ModuleList
    out_norm:       Module
    out:            Module

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> GTRecoConfig:
        return GTRecoConfig(**config)

    def on_attach(self) -> None:
        # initial projection and feature embedding
        self.embedding = Sequential(
            Linear(self.in_channels, self.config.d_model * 4),
            GELU(),
            Linear(self.config.d_model * 4, self.config.d_model)
        )

        # build graph encoder using GINE
        self.graph_encoder = ModuleList([
            GINEConvLayer(
                d_model=self.config.d_model,
                train_eps=self.config.gine_encoder.train_eps,
                eps=self.config.gine_encoder.eps,
                edge_channels=self.edge_channels,
                hidden_dim=self.config.gine_encoder.hidden_dim,
                bias=self.config.gine_encoder.bias
            ) for _ in range(self.config.gine_encoder.layers)
        ])

        # build the core transformer
        self.transformer = ModuleList([
            TransformerLayer(
                d_model=self.config.d_model,
                heads=self.config.transformer.heads,
                dropout=self.config.transformer.dropout,
                hidden_dim=self.config.transformer.hidden_dim,
                bias=self.config.transformer.bias
            ) for _ in range(self.config.transformer.layers)
        ])

        # final norm
        self.out_norm = LayerNorm(self.config.d_model)

        # final projection layer
        self.out = Linear(self.config.d_model, self.out_channels)

    def supports_amp(self) -> bool:
        # override to true to opt in to AMP
        return True

    def forward_pass(self, batch: GraphBatch) -> Tensor:
        # we dont care about segments here
        data = batch.mapped_features.data

        # feature embeddings
        data = self.embedding(data)

        # each DOM mixes with its nearest neighbors via a GINE encoder
        for ge_layer in self.graph_encoder:
            data = ge_layer(data, batch.edge_index, batch.edge_attr)

        # each DOM mixes with every DOM in its event in the transformer trunk
        # ptr holds the row where each event starts, varlen_attn needs it in int32
        ptr = batch.ptr.int()
        for xf_layer in self.transformer:
            data = xf_layer(data, batch.sizes, ptr)

        # final layer norm
        data = self.out_norm(data)

        # mean pool over the DOMs of each event
        # [M, D] -> [B, D]
        data = global_mean_pool(data.float(), batch.batch, size=batch.num_graphs)

        return self.out(data)
