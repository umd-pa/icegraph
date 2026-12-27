Pipeline
========

The **pipeline** is the data-processing subsystem. It converts raw source
files into an ML-ready graph dataset.

A pipeline is a stage-based process. It wires these stages in sequence:

* an **extractor**, which reads source files and emits envelopes containing extracted data,
* the **collector**, which packs the envelopes of whole files into larger blocks, each
  becoming one shard,
* a series of **processors**, each applying one transformation to the data (for
  example pivots, selecting or renaming columns, computing
  weights, etc), and
* a **writer**, which persists the finished dataset.

All stages run in one process, one shard at a time. To process a dataset in parallel, start
the same script several times, each time with a different ``job`` number. Each job takes its own
share of the input files, and all jobs can write to one directory. See
:doc:`Usage <../usage>` for how to start the jobs on HTCondor and SLURM.

A pipeline is assembled from a configuration that names one extractor, an ordered
list of processors, and one writer, and optionally configures the collector. Each stage is a
swappable :doc:`plugin <../common/plugins/index>` except for the collector.

.. code-block:: yaml

   extractor:
     name: i3
     kwargs: { ... }
   collector: { ... }
   processors:
     - name: select
       kwargs: { ... }
     - name: knn
       kwargs: { ... }
       ...
   writer:
     name: lmdb
     kwargs: { ... }

.. toctree::
   :maxdepth: 2
   :caption: Stages

   extractor/index
   collector/index
   processor/index
   writer/index
