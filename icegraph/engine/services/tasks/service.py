# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from functools import lru_cache
from typing import Any, ClassVar

from icegraph.common.data import DataRole

from ..service import Service

from .config import TaskConfig
from .task import TaskFactory, TaskContext, TaskLayout, TaskHead

__all__ = ["TaskService"]


class TaskService(Service[TaskConfig]):
    name: ClassVar[str] = "tasks"
    version: ClassVar[int] = 1
    deps: ClassVar[tuple[str, ...]] = ("decode",)

    def build(self) -> None:
        return

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> TaskConfig:
        return TaskConfig(**config)

    # The layout is cached on the method, not stored on the service. Its tasks may
    # hold accelerator tensors, and the service is pickled into loader workers.
    @lru_cache(maxsize=None)
    def get_task_layout(self) -> TaskLayout:
        """Build the task for each target and lay the targets out in the model output."""
        if not self.config.targets:
            raise ValueError(
                f"{type(self).__name__}: no targets are configured."
            )

        # the decode service knows which target columns are loaded and how wide each one is
        decode = self._ctx.services.require("decode", required_by=type(self))

        names = decode.get_columns(DataRole.TARGETS)
        target_offsets: list[int] = decode.get_offsets(DataRole.TARGETS).tolist()

        # decode loads the targets and this service trains them, so both must list the same targets
        missing = [name for name in names if name not in self.config.targets]
        unknown = [name for name in self.config.targets if name not in names]
        if missing or unknown:
            raise ValueError(
                f"{type(self).__name__}: services.tasks.targets must list the same targets as "
                f"services.decode.targets. No task for: {missing}. Not loaded by decode: {unknown}."
            )

        heads: list[TaskHead] = []
        start = 0
        for index, name in enumerate(names):
            target_start, target_stop = target_offsets[index], target_offsets[index + 1]

            # build and attach the task the user selected for this target
            selection = self.config.targets[name]
            task = TaskFactory.create(selection.name, **selection.kwargs)
            task.attach(
                TaskContext(
                    target=name,
                    target_width=target_stop - target_start,
                    decode=decode
                )
            )

            # the target takes the next block of output columns, as many as its task needs
            stop = start + task.width()
            heads.append(
                TaskHead(
                    name=name,
                    task=task,
                    start=start,
                    stop=stop,
                    target_start=target_start,
                    target_stop=target_stop
                )
            )
            start = stop

        return TaskLayout(heads=tuple(heads))
