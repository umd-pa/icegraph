# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any, ClassVar

from torch import Tensor

from icegraph.common.data import ColumnarRole, DataRole, GraphBatch
from icegraph.common.tensors import SegmentedTensor

from ..component import Component

from .config import BijectorConfig
from .transformer import Transformer, TransformerConfig, TransformerContext
from .normalizer import Normalizer, NormalizerFactory, NormalizerContext

__all__ = ["Bijector"]


class Bijector(Component[BijectorConfig]):
    """
    Reversible value maps for feature and target tensors.

    It has two parts. The transformer maps each column into a value space, such as
    log space. The normalizer shifts and scales each column. Both parts map the same
    target columns, and this component chooses them.

    The transformer is built in, and its options are set in this component's config.
    The normalizer is a plugin.
    """
    name: ClassVar[str] = "standard"
    version: ClassVar[int] = 1

    # built by build()
    _transformer:   Transformer
    _normalizer:    Normalizer[Any]

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> BijectorConfig:
        return BijectorConfig(**config)

    def build(self) -> None:
        # the target columns that get mapped, and the model output columns that predict them
        # both are resolved from the task service on first use, or loaded from a checkpoint
        self.register_dynamic_buffer("_norm_target_index", None)
        self.register_dynamic_buffer("_norm_out_index", None)

        # build each part here, so its buffers are saved and loaded with this component
        # the transformer is always the same class, built from the transforms in this config
        # the normalizer is looked up by name
        self._transformer = Transformer(TransformerConfig(transforms=self.config.transforms))
        self._normalizer = NormalizerFactory.create(self.config.normalizer.name, **self.config.normalizer.kwargs)

    def on_attach(self) -> None:
        # attach each part, both read the target columns to map from this component
        self._transformer.attach(
            TransformerContext(
                services=self._ctx.services,
                status=self._ctx.status,
                components=self._ctx.components,
                debug=self._ctx.debug,
                norm_columns=self.norm_columns
            )
        )

        # the normalizer also reads the value space of each column from the transformer
        self._normalizer.attach(
            NormalizerContext(
                services=self._ctx.services,
                status=self._ctx.status,
                components=self._ctx.components,
                debug=self._ctx.debug,
                norm_columns=self.norm_columns,
                specs=self._transformer.spec_list
            )
        )

    def norm_columns(self, *, inverse: bool) -> Tensor:
        """
        Columns of a target tensor that the bijector maps.

        Only targets whose task asks for normalization are mapped. The forward pass
        maps target columns. The inverse pass maps model output, so it uses the
        output columns that predict those targets.
        """
        name = "_norm_out_index" if inverse else "_norm_target_index"

        index = self.load_buffer(name, allow_none=True)

        # if not built, build both
        if index is None:
            tasks = self._ctx.services.require("tasks", required_by=type(self))
            normalized = tasks.get_task_layout().normalized()

            self.register_buffer("_norm_target_index", normalized.target_index.to(self.device))
            self.register_buffer("_norm_out_index", normalized.out_index.to(self.device))

            index = self.load_buffer(name)

        return index

    def forward(self, batch: GraphBatch) -> GraphBatch:
        """Return the batch with its mapped features and targets set. Raw values remain on the batch."""
        features = self.normalize(self.transform(batch.features, DataRole.FEATURES), DataRole.FEATURES)
        batch = batch.add(mapped_features=features)

        # inference batches have no targets
        if len(batch.targets) == 0:
            return batch

        targets = self.normalize(self.transform(batch.targets, DataRole.TARGETS), DataRole.TARGETS)
        return batch.add(mapped_targets=targets)

    def transform(self, t: SegmentedTensor, /, role: ColumnarRole, *, inverse: bool = False) -> SegmentedTensor:
        """Map each column into its value space. With ``inverse``, map it back."""
        return self._transformer(t, role, inverse=inverse)

    def normalize(self, t: SegmentedTensor, /, role: ColumnarRole, *, inverse: bool = False) -> SegmentedTensor:
        """Shift and scale each column. With ``inverse``, undo it."""
        return self._normalizer(t, role, inverse=inverse)
