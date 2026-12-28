Plateau
=======

:doc:`Scheduler <../../index>` variant using torch's ``ReduceLROnPlateau``. The learning
rate is multiplied by ``factor`` when the validation loss stops improving.

The trainer's ``val_interval`` must be above 0, otherwise the learning rate never
changes. Only epochs where validation ran are counted, so ``patience`` and ``cooldown``
are numbers of validation runs.

Configuration
-------------

Selected as ``name: plateau``.

.. list-table::
   :header-rows: 1
   :widths: 19 63 7 11

   * - Option
     - Description
     - Type
     - Default
   * - ``factor``
     - Factor the learning rate is multiplied by. Must be above 0 and below 1.
     - float
     - ``0.1``
   * - ``patience``
     - Number of validation runs in a row without improvement that are allowed. The
       learning rate is lowered on the next one.
     - int
     - ``10``
   * - ``threshold``
     - How much lower than the best loss a new loss must be to count as an improvement.
     - float
     - ``1e-4``
   * - ``threshold_mode``
     - ``rel`` reads ``threshold`` as a fraction of the best loss, ``abs`` as a
       difference in loss.
     - str
     - ``rel``
   * - ``cooldown``
     - Number of validation runs to wait after lowering the learning rate before counting
       again.
     - int
     - ``0``
   * - ``min_lr``
     - Lowest learning rate.
     - float
     - ``0.0``
   * - ``eps``
     - A change of the learning rate smaller than this is skipped.
     - float
     - ``1e-8``

.. code-block:: yaml

   components:
     scheduler:
       name: plateau
       kwargs:
         factor: 0.5
         patience: 3
