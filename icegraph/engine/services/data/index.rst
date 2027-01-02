Data
====

The **data service** provides the data loaders that feed the training,
validation, and test loops. It turns the dataset into shuffled, batched
graphs delivered to the model, and centralizes the knobs that govern
batching, shuffling, and worker parallelism.

Usage
-----

Configured under ``services.data``.

.. code-block:: yaml

   services:
     data:
       batch_size: 2048
       buffer_size: 128
       chunk_size: 1024
       num_workers: 8
       prefetch_factor: 8
       mp_context: spawn
       persistent_workers: true

How it works
------------

Every worker process owns a share of the samples, this share stays the same for the whole run. For
training the share is random as well as the sample order each epoch.
A background thread in the worker reads the share in contiguous chunks, every batch
is drawn at random from all chunks the worker has open. The first batch only needs a few
chunks per worker, and more are opened as the epoch goes on.

If a worker's share of data fits in its buffer (``buffer_size`` times ``chunk_size`` samples), it
stays in memory and is read only once. Otherwise the worker reads ahead while it serves
batches, also across the end of an epoch.

The validation and test loaders serve every sample, in the same batches every time.

The service builds and caches one loader per requested split. Each has its own workers
and buffers.

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 22 50 18 10

   * - Option
     - Description
     - Type
     - Default
   * - ``batch_size``
     - Number of samples per batch.
     - int
     - required
   * - ``chunk_size``
     - Maximum number of samples read as one contiguous block. Chunks end at the end of a
       shard where possible, so they can be smaller.
     - int
     - required
   * - ``buffer_size``
     - Number of chunks each worker has room for in memory. Aim for >10 if memory allows. ``1`` turns mixing off.
     - int
     - required
   * - ``shuffle_chunks``
     - Whether each worker gets random chunks, in a new order every epoch.
     - bool
     - ``true``
   * - ``max_chunks_per_epoch``
     - Maximum number of samples per epoch, for all workers and ranks together, given in full
       chunks of ``chunk_size`` samples. Chunk order is reshuffled each
       epoch, so nearly the full dataset is still covered after roughly
       :math:`E \approx \frac{C}{K}\left(\ln C + \gamma\right)` epochs, where
       :math:`C = \lfloor N / S \rfloor` is the total count of full chunks for :math:`N`
       samples of ``chunk_size`` :math:`S`, :math:`K` is ``max_chunks_per_epoch``,
       and :math:`\gamma \approx 0.577`. Requires
       ``shuffle_chunks``, without it the same subset is selected every epoch.
       Pass ``-1`` to use every chunk each epoch.
     - int
     - ``-1``
   * - ``num_workers``
     - Number of worker processes loading data.
     - int
     - required
   * - ``prefetch_factor``
     - Number of batches each worker prefetches.
     - int
     - required
   * - ``mp_context``
     - Multiprocessing start method, 'fork' is not supported.
     - ``spawn`` | ``forkserver``
     - required
   * - ``persistent_workers``
     - Keep worker processes alive between epochs. Highly recommended for performance.
     - bool
     - required
