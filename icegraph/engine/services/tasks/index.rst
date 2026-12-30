Tasks
=====

The **task service** decides how each target is trained. It holds one
:doc:`task <task/index>` per target and lays the targets out in the model output.
The model, the bijector, the metrics, and the trainer's loss all read this layout.

Usage
-----

Configured under ``services.tasks``. Each entry of ``targets`` maps a target column
name to the task that trains it. The names must match ``services.decode.targets``.

.. code-block:: yaml

   services:
     decode:
       targets: [ prominence, bundle_multiplicity ]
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

This service depends on the :doc:`decode service <../decode/index>`, which loads the
target columns. It builds one task per target, in the order decode loads them, and
lays the targets out one after another in the model output. The result is a
``TaskLayout``, described on the :doc:`task <task/index>` page. Each task can read
dataset details, such as class lists, from decode.

The target names here and in ``services.decode.targets`` must match. If decode loads
a target with no task, or a task names a target that decode does not load, the run
stops with an error.

Inference does not use this service. A trained model stores what it needs from the
layout in its checkpoint.

Weighting the loss
------------------

A target can weight its loss with the event weights computed by the
:doc:` decoder <../decode/records/index>` (GraphBatch.weights). Set ``sample_weights`` in the target's ``kwargs``:

- ``direct`` multiplies the loss of each event by its weight.
- ``inverse`` multiplies it by ``1 / weight``. Events with a weight of zero are left out.
- ``null`` (the default) weights every event equally.

.. code-block:: yaml

   services:
     tasks:
       targets:
         prominence:
           name: regression
           kwargs:
             sample_weights: inverse

With ``reduction: mean`` the result is divided by the total weight of the batch, so only
the relative sizes of the weights matter. With ``reduction: sum`` it is not divided.

If the dataset has no weights, such as real data, the run stops with an error. Metrics
and plots are not weighted (for now).

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 18 60 12 10

   * - Option
     - Description
     - Type
     - Default
   * - ``targets``
     - Maps each target column name to its task selection, a ``name`` / ``kwargs`` pair.
     - mapping
     - ``{}``

Sub-slots
---------

.. toctree::
   :maxdepth: 2

   task/index
