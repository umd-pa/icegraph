Normalizer
==========

The **normalizer** is the part of the :doc:`bijector <../index>` that rescales feature and
target tensors into a numerically conditioned range before they reach the model,
keeping input columns on comparable scales so optimization is well behaved. It alters
tensor values without changing their
shape, and it is invertible, so model predictions can be mapped back into the
original units. A target is normalized only when its :doc:`task
<../../../services/tasks/task/index>` requests it: the regression task does unless
``norm_targets`` is turned off, and the classification task never does. The other
target columns, and the model output columns of their targets, are left unchanged.
A NaN target passes through as NaN.

Usage
-----

Selected under ``components.bijector.kwargs.normalizer``.

.. code-block:: yaml

   components:
     bijector:
       name: standard
       kwargs:
         normalizer:
           name: zscore
           kwargs: {}

How it Works
------------

A normalizer derives its parameters from data rather than from fixed settings. It
reads training-split statistics from the dataset computed during processing.
The resolved parameters are stored as buffers
on the component, so they are written into the checkpoint and reused unchanged at
inference, guaranteeing that the same transform is applied during training and deployment.
The :doc:`bijector <../index>` works out which target columns are normalized, and
which model output columns predict them. It does this once and keeps the result, so a
model reloaded from a checkpoint behaves the same without its original configuration.

Subclasses
----------

.. toctree::
   :maxdepth: 2

   variants/affine/index

Variants
--------

The normalizer slot has no variants registered directly on the base;
every selectable normalizer is provided by one of the subclasses above.

Registering a new normalizer
----------------------------

A normalizer is a subclass of ``Normalizer`` that declares a ``name`` and
``version``, validates its configuration, and implements the transform. The base
class drives both the forward and inverse passes through a single required method:

``normalize(self, data, /, role, *, inverse) -> Tensor``
   Map the values of ``data`` for the given column ``role`` and return a tensor of
   the **same shape**. When ``inverse`` is ``True``, undo the mapping. For targets,
   ``data`` holds only the normalized target columns, and ``mapped_stats(role)``
   gives the training statistics of exactly those columns.

.. code-block:: python

   from typing import Any, ClassVar

   from torch import Tensor
   from pydantic import BaseModel

   from icegraph.common.data import ColumnarRole
   from icegraph.engine.components.bijector.normalizer import Normalizer, NormalizerFactory

   class Config(BaseModel):
       ...  # declare and validate any options the normalizer accepts

   class MyNormalizer(Normalizer[Config]):
       name: ClassVar[str] = "my-normalizer"
       version: ClassVar[int] = 1

       @classmethod
       def validate_config(cls, config: dict[str, Any]) -> Config:
           return Config(**config)

       def build(self) -> None:
           ...  # one-time setup, e.g. registering buffers

       def normalize(self, data: Tensor, /, role: ColumnarRole, *, inverse: bool) -> Tensor:
           ...  # return the mapped values, with the same shape as data

   NormalizerFactory.register(MyNormalizer)

.. code-block:: yaml

   components:
     bijector:
       name: standard
       kwargs:
         normalizer:
           name: my-normalizer
           kwargs: {}
