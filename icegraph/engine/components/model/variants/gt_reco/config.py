# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

__all__ = ["GTRecoConfig"]


class GINEEncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layers: int = 2
    train_eps: bool = False
    eps: float = 0.

    # hidden width of the SwiGLU in each layer, leave unset to use 8/3 of d_model
    hidden_dim: int | None = None

    # whether the linear layers in the SwiGLU have a bias
    bias: bool = True


class TransformerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layers: int = 6
    heads: int = 12

    # applied to the attention weights, only during training
    dropout: float = 0.

    # hidden width of the SwiGLU in each layer, leave unset to use 8/3 of d_model
    hidden_dim: int | None = None

    # whether the linear layers in the SwiGLU have a bias
    bias: bool = True


class GTRecoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    d_model: int = 768
    gine_encoder: GINEEncoderConfig
    transformer: TransformerConfig

    @model_validator(mode="after")
    def validate_heads(self) -> Self:
        # each head gets an equal share of d_model
        if self.d_model % self.transformer.heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by transformer.heads ({self.transformer.heads}).")

        return self

