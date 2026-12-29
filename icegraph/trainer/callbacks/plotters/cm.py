# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar
from typing_extensions import override
from collections.abc import Mapping

import torch
from torch import Tensor

# local package
from icegraph.renderer import Histogram2D, Labels
from icegraph.common.engine import TaskKind
from icegraph.common.histogram import Histogram

# local subpackage
from ..base import CHistogramReducer, AxisLayout

if TYPE_CHECKING:
    from icegraph.trainer import Trainer
    from icegraph.common.data import GraphBatch

__all__ = ["CMPlotter"]

# module logger
import logging
logger = logging.getLogger(__name__)


class CMPlotter(CHistogramReducer):
    ndim: ClassVar[int] = 2
    kind: ClassVar[TaskKind | None] = TaskKind.CLASSIFICATION

    @override
    def project(self, batch: GraphBatch, out: Tensor, label: str) -> Tensor:
        target = batch.targets.block([label])  # this head's target

        # stack data by axis
        return torch.cat((target, out.argmax(dim=-1, keepdim=True)), dim=1)

    def bin_count_override(self) -> tuple[int, ...] | None:
        return (2,)

    @override
    def reduce(self, counts: Mapping[int, Tensor], label: str) -> dict[str, Tensor]:
        return {"Data": counts[0]}  # single group

    @override
    def emit(self, trainer: Trainer, artifacts: dict[str, Histogram], label: str) -> None:
        epoch = trainer.current_epoch

        # building a 2d histogram
        plot = Histogram2D()

        # add overlays
        plot.add_module(Labels())

        # update title
        title = f"<b>Confusion Matrix</b>: {label} [Epoch {trainer.current_epoch + 1} - {trainer.split.value.upper()}]"
        plot.set_title(title)

        # update axis labels
        ylabel = r"$\mathrm{Predicted}\;\mathrm{%s}$" % label.replace("_", r"\_")
        xlabel = r"$\mathrm{Target}\;\mathrm{%s}$" % label.replace("_", r"\_")

        plot.set_xlabel(xlabel)
        plot.set_ylabel(ylabel)

        # set count label
        plot.set_zlabel(self.get_count_label(label))

        # plot
        path = trainer.plotdir / "confusion_matrix" / f"{label}.CM.{trainer.split.value}.{epoch + 1}.html"
        plot.plot(artifacts, path, log_count=self.axis_layout[label].log_count)
        logger.info(f"new CM plot saved: %s", str(path))
