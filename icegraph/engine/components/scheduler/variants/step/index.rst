Step
====

:doc:`Scheduler <../../index>` variant using torch's ``StepLR``. The learning rate is
multiplied by ``gamma`` every ``step_size`` epochs.

Configuration
-------------

Selected as ``name: step``.

.. list-table::
   :header-rows: 1
   :widths: 19 63 7 11

   * - Option
     - Description
     - Type
     - Default
   * - ``step_size``
     - Number of epochs between learning rate updates.
     - int
     - required
   * - ``gamma``
     - Factor the learning rate is multiplied by.
     - float
     - ``0.1``

.. code-block:: yaml

   components:
     scheduler:
       name: step
       kwargs:
         step_size: 10
         gamma: 0.5
