Transformer
===========

The **transformer** is the built-in part of the :doc:`bijector <../index>` that applies a
per-feature value-space transform before normalization, compressing the dynamic range of
features that span many orders of magnitude (for example mapping a charge into log
space). Like the :doc:`normalizer <../normalizer/index>` it is a pure, invertible
value map: it changes values without changing tensor shape, and it transforms
targets only when the task requests it. A NaN target passes through as NaN.

Supported spaces:

* ``linear``: identity (no transform).
* ``log``: logarithm in the configured base. Inputs must be positive.
* ``asinh``: inverse hyperbolic sine, scaled by the log of the base. Defined for
  all real inputs, so it tolerates zeros and negatives where ``log`` cannot.

Usage
-----

The bijector holds the transformer's options, so they sit directly under
``components.bijector.kwargs``. Each entry in ``transforms`` selects the space and
log base of one column by name.

.. code-block:: yaml

   components:
     bijector:
       name: standard
       kwargs:
         transforms:
           charge: { space: log, base: 10 }
           time:   { space: asinh, base: 10 }

How it Works
------------

The transformer assigns each feature column a transform space and applies the
corresponding mapping, vectorized across columns. Columns with no explicit configuration
are left in linear space (untouched). The transform composes with the normalizer:
the transformer reshapes the value distribution, then the normalizer scales it.

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 20 45 25 10

   * - Option
     - Description
     - Type
     - Default
   * - ``transforms``
     - Mapping of column name (feature or target) to a space selection.
     - dict[str, SpaceSelection]
     - required

Each ``SpaceSelection`` has:

.. list-table::
   :header-rows: 1
   :widths: 15 45 30 10

   * - Option
     - Description
     - Type
     - Default
   * - ``space``
     - The value space to map the column into.
     - ``linear`` | ``log`` | ``asinh``
     - required
   * - ``base``
     - Log base for ``log`` and ``asinh``. Must be positive and not equal to 1.
     - int
     - ``10``
