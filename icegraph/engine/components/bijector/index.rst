Bijector
========

The **bijector** is the :doc:`component <../index>` that maps feature and target
values before they reach the model. Every map it applies can be undone, so model
predictions can be mapped back to target units. It has two parts:

* the :doc:`transformer <transformer/index>` maps each column into a value space,
  such as log space. It is built in.
* the :doc:`normalizer <normalizer/index>` shifts and scales each column, using
  training statistics. It is a plugin, selected by name.

Usage
-----

Configured under ``components.bijector``. The bijector itself is selected as
``name: standard``. The transformer's options sit directly in its ``kwargs``, and
the normalizer is selected by name.

.. code-block:: yaml

   components:
     bijector:
       name: standard
       kwargs:
         transforms:
           energy: { space: log, base: 10 }
         normalizer:
           name: zscore
           kwargs: {}

How it works
------------

The trainer calls the bijector with the batch. The bijector runs ``transform`` and then
``normalize`` on the features and on the targets, and returns the batch with
``mapped_features`` and ``mapped_targets`` set. ``features`` and ``targets`` keep their
raw values. An inference batch has no targets, so ``mapped_targets`` is not set in that caxe.

After the model, the trainer calls ``bijector.normalize`` and
then ``bijector.transform`` with ``inverse=True``, which maps the predictions back
to target units.

Every feature column goes through both parts. A target column goes through them only
when its :doc:`task <../../services/tasks/task/index>` asks for normalization. The
bijector works out these target columns, and the model output columns that predict
them, once. It saves them in its checkpoint, so inference maps the same columns.

The normalizer computes its statistics in each column's value space, which it reads
from the transformer.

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
     - Value space of each column, passed to the :doc:`transformer <transformer/index>`.
     - dict[str, SpaceSelection]
     - required
   * - ``normalizer``
     - Normalizer plugin selection (``name`` / ``kwargs``).
     - mapping
     - required

Parts
-----

.. toctree::
   :maxdepth: 2

   transformer/index
   normalizer/index
