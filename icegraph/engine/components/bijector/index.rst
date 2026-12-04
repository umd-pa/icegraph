Bijector
========

The **bijector** is the :doc:`component <../index>` that maps feature and target
values before they reach the model. Every map it applies can be undone, so model
predictions can be mapped back to target units. It has two parts:

* the :doc:`transformer <transformer/index>` maps each column into a value space,
  such as log space
* the :doc:`normalizer <normalizer/index>` shifts and scales each column, using
  training statistics

Usage
-----

Configured under ``components.bijector``. The bijector itself is selected as
``name: standard``, and each part is a selectable plugin.

.. code-block:: yaml

   components:
     bijector:
       name: standard
       kwargs:
         transformer:
           name: standard
           kwargs:
             transforms:
               energy: { space: log, base: 10 }
         normalizer:
           name: zscore
           kwargs: {}

How it works
------------

The trainer calls ``bijector.transform`` and then ``bijector.normalize`` on the
features and on the targets. After the model, it calls ``bijector.normalize`` and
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
   :widths: 18 60 12 10

   * - Option
     - Description
     - Type
     - Default
   * - ``transformer``
     - Transformer plugin selection (``name`` / ``kwargs``).
     - mapping
     - required
   * - ``normalizer``
     - Normalizer plugin selection (``name`` / ``kwargs``).
     - mapping
     - required

Sub-slots
---------

.. toctree::
   :maxdepth: 2

   transformer/index
   normalizer/index
