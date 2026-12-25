Model
=====

The **model** is the :doc:`component <../index>` that maps an input graph to a
prediction. It is the graph neural network at the center of a run: it consumes the
per-node feature tensor together with the graph connectivity and produces a
graph-level output.

Usage
-----

The model occupies the ``components.model`` slot.

.. code-block:: yaml

   components:
     model:
       name: gcn
       kwargs:
         hidden_layers: 4
         hidden_channels: 256

How it Works
------------

A model receives a node feature tensor, an edge index, optional edge attributes,
and a batch assignment vector, and returns one row of outputs per graph. The
number of input channels is resolved from the :doc:`decode service
<../../services/decode/index>`. The number of output channels comes from the
:doc:`task service <../../services/tasks/index>`, where each target's :doc:`task
<../../services/tasks/task/index>` sets how many columns that target needs. The number of
edge attribute columns (if edges are used) comes from the :doc:`edge builder <../edges/index>`. The
same architecture will automatically adapt to different feature sets and tasks. The base class
validates the output width and wraps the result, variants supply only the
forward computation.

Variants
--------

* :doc:`GCN <variants/gcn/index>`: graph convolutional network over the supplied
  edge weights.

Registering a new model
-----------------------

A model is a subclass of ``Model`` that declares a ``name`` and ``version``
and implements the forward computation:

``forward_pass(self, t, /, edge_index, edge_attr, batch, num_graphs) -> Tensor``
   Compute the graph-level output from the node features ``t`` and the graph
   structure, returning a tensor of shape ``[num_graphs, out_channels]``. The base
   exposes ``self.in_channels``, ``self.out_channels`` and ``self.edge_channels`` for
   sizing layers and validates the returned width. ``self.edge_channels`` is the number of
   columns in ``batch.edge_attr``. Reading it stops the run if no edge weights are listed, so
   only use it in a model that needs edge attributes.

.. code-block:: python

   from typing import Any, ClassVar

   from torch import Tensor

   from icegraph.common.tensors import SegmentedTensor
   from icegraph.engine.components.model import Model, ModelFactory

   from .config import MyModelConfig

   class MyModel(Model[MyModelConfig]):
       name: ClassVar[str] = "my-model"
       version: ClassVar[int] = 1

       @classmethod
       def validate_config(cls, config: dict[str, Any]) -> MyModelConfig:
           return MyModelConfig(**config)

       def on_attach(self) -> None:
           ...  # build layers using self.in_channels and self.out_channels

       def forward_pass(
           self, t: SegmentedTensor, /, edge_index: Tensor, edge_attr: Tensor,
           batch: Tensor | None, num_graphs: int | None
       ) -> Tensor:
           ...  # return shape [num_graphs, out_channels]

   ModelFactory.register(MyModel)

.. toctree::
   :hidden:

   variants/gcn/index
