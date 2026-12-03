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
   * - ``ignore_nan``
     - Leave out NaN targets, which are the samples this target has no value for.
     - bool
     - ``false``

With ``norm_targets`` on, the loss and metrics are computed on the normalized
target. Use ``ignore_nan`` to drop targets that have no value (only affects this
head, other heads still see their values).

.. code-block:: yaml

   services:
     decode:
       targets:
         prominence:
           name: regression
           kwargs:
             norm_targets: true
             ignore_nan: true
