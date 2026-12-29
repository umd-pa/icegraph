Regression
==========

:doc:`Task <../../index>` variant for regression. The target gets one output column
per target column, and each output column predicts the value of its target column.

Metrics and plotters of the regression kind read this target.

Configuration
-------------

Selected as ``name: regression``.

.. list-table::
   :header-rows: 1
   :widths: 19 62 9 10

   * - Option
     - Description
     - Type
     - Default
   * - ``norm_targets``
     - Transform and normalize the target the same way as the features, predict in
       that space, and map predictions back to target units.
     - bool
     - ``true``
   * - ``loss``
     - The loss, ``mse`` (mean squared error) or ``l1`` (mean absolute error).
     - str
     - ``mse``
   * - ``reduction``
     - How the per-entry errors are reduced, ``mean`` or ``sum``.
     - str
     - ``mean``
   * - ``sample_weights``
     - Weight each event by its weight (``direct``) or by ``1 / weight`` (``inverse``),
       see :doc:`tasks <../../../index>`.
     - str
     - ``null``
   * - ``ignore``
     - Target values to leave out, as single ``values`` or as ``ranges``.
     - mapping
     - ``{}``

With ``norm_targets`` on, the loss and metrics are computed on the normalized
target. NaN targets are always left out of the loss, metrics and plots. Use ``ignore``
to leave out other values too (only affects this head, other heads still see their
values).

Write the ignored values in target units, as they are stored in the dataset. The
normalizer still counts them in its statistics.

.. code-block:: yaml

   services:
     tasks:
       targets:
         prominence:
           name: regression
           kwargs:
             norm_targets: true
             ignore:
               values: [ 1 ]             # matched to within the tolerance
               tolerance: 1.0e-6         # the default
               ranges: [ [ 0, 0.05 ] ]   # both ends are included
