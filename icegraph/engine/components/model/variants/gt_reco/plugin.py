# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch
from torch import Tensor
from torch.nn import Module, Sequential, Linear, GELU, ModuleList, LayerNorm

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

    @staticmethod
    def _pad(data: Tensor, batch: Tensor, mask: Tensor) -> Tensor:
        """Give each event its own row: [M, D] -> [B, N, D]. Empty slots are zero."""
        B, N = mask.shape

        # row in data where each event starts
        counts = mask.sum(dim=1)
        start = counts.cumsum(dim=0) - counts

        # where each DOM goes in the padded tensor
        position = torch.arange(data.size(0), device=data.device) - start[batch]
        slot = batch * N + position
        return data.new_zeros(B * N, data.size(1)).index_copy(0, slot, data).view(B, N, -1)

    def forward_pass(self, batch: GraphBatch) -> Tensor:
        # we dont care about segments here
        data = batch.mapped_features.data

        # feature embeddings
        data = self.embedding(data)

        # each DOM mixes with its nearest neighbors via a GINE encoder
        for ge_layer in self.graph_encoder:
            data = ge_layer(data, batch.edge_index, batch.edge_attr)

        # each DOM mixes with every DOM in its event in the transformer trunk
        # first pad since xfmr requires same size for all on batch
        data = self._pad(data, batch.batch, batch.mask)

        # run through each transformer layer
        for xf_layer in self.transformer:
            data = xf_layer(data, batch.mask)

        # final layer norm
        data = self.out_norm(data)

        # mean pool over the real DOMs only
        # [B, N, D] -> [B, D]
        real = batch.mask.unsqueeze(-1)
        data = (data.float() * real).sum(dim=1) / real.sum(dim=1).clamp(min=1)

        return self.out(data)
