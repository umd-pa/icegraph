Components
==========

**Components** are the configurable building blocks of the model that an engine
assembles for a run. They are selected under the ``components`` section of the
engine configuration, one per kind:

* **model**, the GNN itself
* **bijector**, which maps feature and target values in ways that can be undone: a
  per-feature value transform, such as a logarithmic mapping, and a normalization
  into a conditioned range
* **edges**, which builds graph connectivity on the accelerator from node feature
  columns
* **optimizer**, the optimization algorithm that updates model weights
* **scheduler**, which changes the learning rate during training. This one is optional

A component is the composition of two objects: it is a PyTorch ``Module`` and an
IceGraph :doc:`plugin <../../common/plugins/index>` at once. From the module it
inherits parameters, buffers, device placement, and checkpoint serialization;
from the plugin it inherits the identity, configuration, and lifecycle model.

A component tracks the device it currently occupies.

.. toctree::
   :maxdepth: 2
   :caption: Component Categories

   model/index
   bijector/index
   edges/index
   optimizer/index
   scheduler/index
