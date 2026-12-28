Scheduler
=========

The **scheduler** is the :doc:`component <../index>` that changes the learning rate
during training. It is optional. Without a scheduler, the learning rate stays at the
value set on the :doc:`optimizer <../optimizer/index>`.

Usage
-----

The scheduler occupies the ``components.scheduler`` slot.

.. code-block:: yaml

   components:
     scheduler:
       name: cosine
       kwargs:
         T_max: 40

Variants
--------

* :doc:`Cosine <variants/cosine/index>`: the learning rate falls smoothly over a set
  number of epochs.
* :doc:`Step <variants/step/index>`: the learning rate is multiplied by a factor every
  few epochs.
* :doc:`Plateau <variants/plateau/index>`: the learning rate is lowered when the
  validation loss stops improving.

Registering a new scheduler
---------------------------

A scheduler is a subclass of ``Scheduler`` that declares a ``name`` and ``version``,
validates its configuration, and overrides one or more of the following methods:

``build(self) -> None``
   One-time setup. Runs before the optimizer is initialized.
``step_batch(self) -> None``
   Called after every training batch.
``step_epoch(self, val_loss) -> None``
   Called at the end of every epoch. ``val_loss`` is ``None`` if validation did not run
   in that epoch.

The learning rate is the ``lr`` entry in each parameter group of the torch optimizer,
which is available in ``on_attach``. This example multiplies it by a factor after every
epoch.

.. code-block:: python

   from typing import Any, ClassVar

   from icegraph.common.engine import ComponentKind
   from icegraph.engine.components.scheduler import Scheduler, SchedulerFactory

   from .config import MySchedulerConfig

   class MyScheduler(Scheduler[MySchedulerConfig]):
       name: ClassVar[str] = "my-scheduler"
       version: ClassVar[int] = 1

       @classmethod
       def validate_config(cls, config: dict[str, Any]) -> MySchedulerConfig:
           return MySchedulerConfig(**config)

       def build(self) -> None:
           ...  # one-time setup before the optimizer is available

       def on_attach(self) -> None:
           optimizer = self._ctx.components.require(ComponentKind.OPTIMIZER, required_by=type(self))
           self._groups = optimizer.torch_optimizer.param_groups

       def step_epoch(self, val_loss: float | None) -> None:
           for group in self._groups:
               group["lr"] *= self.config.factor

   SchedulerFactory.register(MyScheduler)

.. code-block:: yaml

   components:
     scheduler:
       name: my-scheduler
       kwargs:
         factor: 0.9

.. toctree::
   :hidden:

   variants/cosine/index
   variants/step/index
   variants/plateau/index
