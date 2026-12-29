Classification
==============

:doc:`Task <../../index>` variant for classification. The target column holds a
class index. The target gets one output column per class, read as class scores
(logits), and is trained with a cross-entropy loss. The target is never normalized.

The classes are found from the dataset. The task reads the distinct values that the
``unique`` processor recorded for the column in each file, and gives the target one
output column for each class index from ``0`` up to the largest one.

Metrics and plotters of the classification kind read this target.

Configuration
-------------

Selected as ``name: classification``.

.. list-table::
   :header-rows: 1
   :widths: 19 62 9 10

   * - Option
     - Description
     - Type
     - Default
   * - ``reduction``
     - How the per-event losses are reduced, ``mean`` or ``sum``.
     - str
     - ``mean``
   * - ``sample_weights``
     - Weight each event by its weight (``direct``) or by ``1 / weight`` (``inverse``),
       see :doc:`tasks <../../../index>`.
     - str
     - ``null``
   * - ``weight``
     - One weight per class, to rebalance the classes in the loss.
     - list[float]
     - ``null``
   * - ``ignore_index``
     - A class index that adds nothing to the loss. NaN targets add nothing either.
     - int
     - ``-100``
   * - ``label_smoothing``
     - Amount of label smoothing, between ``0`` and ``1``.
     - float
     - ``0.0``

.. code-block:: yaml

   services:
     tasks:
       targets:
         bundle_multiplicity:
           name: classification
           kwargs: {}
