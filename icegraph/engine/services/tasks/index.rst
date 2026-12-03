Tasks
=====

The **task service** decides how each target is trained. It holds one
:doc:`task <task/index>` per target and lays the targets out in the model output.
The model, the normalizer, the transformer, the metrics, and the trainer's loss all
read this layout.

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
           kwargs: { ignore_nan: true }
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
