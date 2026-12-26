GTReco
======

:doc:`Model <../../index>` variant for IceCube event reconstruction. It is a graph network
made of :doc:`GINE <../gine/index>` layers, followed by a transformer. The graph network
mixes each DOM with its neighbors in the graph. The transformer then mixes each DOM with
every other DOM in its event.

GTReco needs at least one :doc:`edge weight <../../../edges/weight/index>`, and stops at
startup if none are listed.

How it works
------------

Every DOM is represented by a vector of ``d_model`` values, which the model updates step by step:

#. **Embedding.** A two layer MLP turns the features of each DOM into its vector. The
   hidden layer is ``4 * d_model`` wide (standard width).
#. **GINE layers.** Embedded features are encoded through a GINE convolution. See
   [Strategies for Pre-training Graph Neural Networks](https://zitniklab.hms.harvard.edu/publications/papers/pretrain-iclr2020.pdf)
#. **Padding.** The transformer needs the same number of DOMs in every event of a batch.
   Smaller events are filled with empty slots until they match the largest one.
   ``batch.mask`` marks the slots that hold a real DOM.
#. **Transformer layers.** For each DOM, a layer computes attention across all DOMs. Empty slots are ignored.
#. **Output.** After a final LayerNorm, the vectors of the real DOMs are averaged into one
   vector per event. A linear layer projects it to the output width.

Every GINE and transformer layer are followed by a SwiGLU,
which is a gated MLP that works on each DOM separately. Both the core layer and SwiGLU includes a LayerNorm
on the input. Both include residual connections.

Configuration
-------------

Selected as ``name: gt-reco``.

.. list-table::
   :header-rows: 1
   :widths: 25 50 10 15

   * - Option
     - Description
     - Type
     - Default
   * - ``d_model``
     - Number of values in the vector of each DOM. Must be divisible by ``transformer.heads``.
     - int
     - ``768``
   * - ``gine_encoder``
     - Options of the GINE layers. Use ``{}`` to keep all defaults.
     - mapping
     - required
   * - ``transformer``
     - Options of the transformer layers. Use ``{}`` to keep all defaults.
     - mapping
     - required

``gine_encoder`` has:

.. list-table::
   :header-rows: 1
   :widths: 25 50 10 15

   * - Option
     - Description
     - Type
     - Default
   * - ``layers``
     - Number of GINE encoding layers.
     - int
     - ``2``
   * - ``train_eps``
     - Learn ``eps`` in each layer instead of keeping it fixed.
     - bool
     - ``false``
   * - ``eps``
     - Extra weight of the DOM's own vector. This is only the starting value if
       ``train_eps`` is on.
     - float
     - ``0``
   * - ``hidden_dim``
     - Hidden width of the SwiGLU, rounded up to a multiple of 64. If not specified, uses 8/3 of
       ``d_model``.
     - int
     - ``null``
   * - ``bias``
     - Whether the linear layers in the SwiGLU have a bias.
     - bool
     - ``true``

``transformer`` has:

.. list-table::
   :header-rows: 1
   :widths: 25 50 10 15

   * - Option
     - Description
     - Type
     - Default
   * - ``layers``
     - Number of transformer layers.
     - int
     - ``6``
   * - ``heads``
     - Number of attention heads. Each head computes its own weighted average, with
       ``d_model / heads`` values per DOM.
     - int
     - ``12``
   * - ``dropout``
     - Fraction of the attention weights set to zero at random. Only applies in training.
     - float
     - ``0``
   * - ``hidden_dim``
     - Hidden width of the SwiGLU, rounded up to a multiple of 64. ``null`` uses 8/3 of
       ``d_model``.
     - int
     - ``null``
   * - ``bias``
     - Whether the linear layers in the SwiGLU have a bias.
     - bool
     - ``true``

.. code-block:: yaml

   components:
     model:
       name: gt-reco
       kwargs:
         d_model: 768
         gine_encoder:
           layers: 2
         transformer:
           layers: 6
           heads: 12
