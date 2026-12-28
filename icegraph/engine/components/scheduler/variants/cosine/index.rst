Cosine
======

:doc:`Scheduler <../../index>` variant using torch's ``CosineAnnealingLR``. The learning
rate falls from the optimizer's ``lr`` to ``eta_min`` over ``T_max`` epochs, following
half a cosine wave.

Configuration
-------------

Selected as ``name: cosine``.

.. list-table::
   :header-rows: 1
   :widths: 19 63 7 11

   * - Option
     - Description
     - Type
     - Default
   * - ``T_max``
     - Number of epochs until the learning rate reaches ``eta_min``. Set it to the
       trainer's ``max_epochs``, because the learning rate rises again after that.
     - int
     - required
   * - ``eta_min``
     - Lowest learning rate.
     - float
     - ``0.0``

.. code-block:: yaml

   components:
     scheduler:
       name: cosine
       kwargs:
         T_max: 40
