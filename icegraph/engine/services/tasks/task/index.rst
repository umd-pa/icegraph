Task
====

A **task** decides how one target is trained. Each target named under
``services.tasks.targets`` selects its own task plugin, so one model can train
different targets in different ways, for example regression on one target and
classification on another.

Usage
-----

Each entry of ``services.tasks.targets`` maps a target column name to the task
that trains it.

.. code-block:: yaml

   services:
     tasks:
       targets:
         prominence:
           name: regression
           kwargs: {}
         bundle_multiplicity:
           name: classification
           kwargs: {}

How it works
------------

The :doc:`task service <../index>` builds one task per target, in the order of the
target columns, and asks each task how many model output columns its target needs.
It lays the targets out one after another in the model output and records the result
in a ``TaskLayout``. Each entry of the layout (a ``TaskHead``) holds the target
name, its task, the column range ``[start, stop)`` of its part of the model output,
and the column range of its part of the target tensor. The
:doc:`model <../../../components/model/index>` sizes its output from the layout.

Targets are always loaded as ``float32``. A classification task reads its class
index out of the float column.

Variants
--------

* :doc:`Classification <variants/classification/index>`: one output column per class,
  trained with cross-entropy.
* :doc:`Regression <variants/regression/index>`: one output column per target column,
  trained with a mean squared or mean absolute error.

Registering a new task
----------------------

A task is a subclass of ``Task`` that declares a ``name`` and ``version`` and
implements the methods below. Register it with ``TaskFactory``. Its context gives
the target name (``target``), the number of stored columns under that name
(``target_width``), and the decode service (``decode``) for anything else it needs
from the dataset, such as statistics or class lists.

A task only computes sample-wise error. ``Task`` weights them and computes the loss.
``width(self) -> int``
   The number of model output columns the target needs.
``error(self, out, target) -> tuple[Tensor, Tensor]``
   The errors, and how much each one counts in the mean. Both are 2D, with one row per
   event. Any entries that are left out must have an error of 0 and count 0 (or ``False``).
   ``out`` is the tensor returned by ``slice``, and ``target`` holds the target's columns.
``slice(self, out, start, stop) -> Tensor``
   Optional. Cut the target's part out of the model output, given its column range.
   Defaults to ``out[:, start:stop]``.
``drop_ignored(self, target) -> Tensor``
   Optional. Return the target with ignored values set to NaN. ``error`` must leave
   those NaN values out. ``target`` is not transformed or normalized yet. Defaults to
   ignoring nothing.
``norm_targets``
   Optional property. Return ``True`` to transform and normalize the target like the
   features. A task that does this must give the target exactly one output column
   for each target column. Defaults to ``False``.
``kind``
   Optional class attribute. The ``TaskKind`` that tells metrics and plotters how to
   read the target's output. Defaults to ``None``, which means none of the built-in
   metrics or plotters read it.

.. code-block:: python

   from typing import Any, ClassVar

   from torch import Tensor

   from icegraph.engine.services.tasks.task import Task, TaskFactory

   from .config import MyTaskConfig  # must be a subclass of BaseTaskConfig

   class MyTask(Task[MyTaskConfig]):
       name: ClassVar[str] = "my-task"
       version: ClassVar[int] = 1

       @classmethod
       def validate_config(cls, config: dict[str, Any]) -> MyTaskConfig:
           return MyTaskConfig(**config)

       def width(self) -> int:
           ...  # number of output columns, e.g. one per bin

       def error(self, out: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
           ...

   TaskFactory.register(MyTask)

.. toctree::
   :hidden:

   variants/classification/index
   variants/regression/index
