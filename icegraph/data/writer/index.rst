Writer
======

The **writer** is the final stage of the :doc:`pipeline <../index>`. A pipeline
has exactly one writer.

Usage
-----

Configured under the top-level ``writer`` key. The output directory is handled by the
pipeline.

.. code-block:: yaml

   writer:
     name: zarr
     kwargs:
       prefix: corsika

Each :doc:`collected <../collector/index>` block is written as one shard, named as:
``{prefix}.shard.{index}{suffix}``, or ``shard.{index}{suffix}``
without a prefix, where ``index`` is zero padded to six digits (``corsika.shard.000012.zarr``).
``index`` is the shard number given by the collector. Two jobs never use the same number, so all
jobs of a run can write to one directory without a ``prefix``. Some numbers are skipped.

Running a job again with the same files, configuration and number of jobs replaces its own shards.
If any of these changed, use an empty output directory, or shards left by the earlier run are mixed
in with the new ones. Job 0 warns when the output directory is not empty. Runs over different
sources must each set a different ``prefix`` to write to one directory.

A job that is stopped while writing can leave a ``.tmp`` file or directory behind. It is never read
and can be deleted once no job is running.

Every writer takes:

.. list-table::
   :header-rows: 1
   :widths: 14 62 12 12

   * - Option
     - Description
     - Type
     - Default
   * - ``prefix``
     - Prefix of every shard name.
     - str
     - ``null``

Variants
--------

* :doc:`Zarr <variants/zarr/index>`: writes each shard as a Zarr group.
* :doc:`LMDB <variants/lmdb/index>`: writes each shard as an LMDB database.

Registering a new writer
------------------------

A writer is a subclass of ``Writer`` that declares a ``name`` and ``version`` and
implements the per-envelope write. Register it with ``WriterFactory``.

.. code-block:: python

   from typing import Any, ClassVar

   from icegraph.data.writer import Writer, WriterFactory
   from icegraph.data.envelope import Envelope

   from .config import MyWriterConfig  # a subclass of WriterConfig

   class MyWriter(Writer[MyWriterConfig]):
       name: ClassVar[str] = "my-writer"
       version: ClassVar[int] = 1

       @classmethod
       def validate_config(cls, config: dict[str, Any]) -> MyWriterConfig:
           return MyWriterConfig(**config)

       def build(self) -> None:
           ...

       def _process(self, item: Envelope) -> Envelope | None:
           ...  # persist the envelope

   WriterFactory.register(MyWriter)

.. toctree::
   :hidden:

   variants/zarr/index
   variants/lmdb/index
