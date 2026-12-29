# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import TYPE_CHECKING

# local package
from icegraph.common.data import Split

from ..callback import TrainerCallback

# local subpackage
from .service import TensorBoardService

if TYPE_CHECKING:
    from .. import context
    from icegraph.engine.services.metrics import MetricValue

__all__ = ["TensorBoardCallback"]

# module logger
import logging
logger = logging.getLogger(__name__)


class TensorBoardCallback(TrainerCallback):
    """Logs the loss, learning rate and metrics to TensorBoard, and shows the newest plots in it."""

    def __init__(self, port: int = 6006) -> None:
        super().__init__()

        self._port: int = port
        self._service: TensorBoardService | None = None

    def on_execute(self, ctx: context.ExecuteContext) -> None:
        # every rank has this callback, but only the main one logs and runs the server
        if not ctx.engine.state.is_main_process():
            return

        # build and launch tensorboard service
        self._service = TensorBoardService(ctx.engine.logdir, port=self._port)
        self._service.launch()

    def _log(self, ctx: context.TrainEndContext | context.ValidationEndContext | context.TestEndContext) -> None:
        if self._service is None:
            return

        engine = ctx.engine
        split = engine.split
        step = engine.current_epoch + 1
        writer = self._service.writer(split)

        # already on the cpu
        writer.add_scalar("loss", ctx.loss.item(), step)

        # without a scheduler the learning rate never changes, so no need to record it
        if split == Split.TRAIN and engine.scheduler is not None:
            writer.add_scalar("learning_rate", engine.optimizer.torch_optimizer.param_groups[0]["lr"], step)

        for metric in engine.metrics.compute(split):
            # there is one entry per target, in the same order as the target names
            for target, values in zip(engine.task_layout.names, metric.value):
                if values is None:
                    continue

                tag = f"{metric.repr}/{target}"

                if values.numel() == 1:
                    writer.add_scalar(tag, values.item(), step)
                else:
                    for i, v in enumerate(values):
                        writer.add_scalar(f"{tag}/{i}", v.item(), step)

        # save now, otherwise the charts can be up to two minutes behind
        writer.flush()

        self._service.warn_if_stopped()

    on_train_end = on_validation_end = on_test_end = _log

    def on_teardown(self, ctx: context.TeardownContext) -> None:
        if self._service is not None:
            self._service.close()
