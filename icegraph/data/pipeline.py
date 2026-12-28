# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Self, Any, Iterable, Iterator
from pathlib import Path
import tempfile
import time

import yaml

from icegraph.common.files import SourceType, Source

from .config import Config
from .types import StageContext

from .extractor import Extractor, ExtractorFactory
from .collector import Collector, CollectorConfig
from .processor import Processor, ProcessorFactory
from .writer import Writer, WriterFactory

import logging
logger = logging.getLogger(__name__)

__all__ = ["Pipeline"]


class Pipeline:
    """
    Data processing pipeline. Runs every stage in this one process, one shard at a time.

    To process a source in parallel, start the pipeline ``jobs`` times, each time with its own ``job`` number from
    0 to ``jobs - 1``. Each job takes its own share of the files and does not need the other jobs.
    Use as a context manager to guarantee finalization.
    """

    def __init__(
            self,
            source: Source | SourceType,
            outdir: str | Path,
            extractor: Extractor[Any],
            processors: list[Processor[Any]],
            writer: Writer[Any],
            collector: Collector,
            *,
            job: int = 0,
            jobs: int = 1
    ) -> None:
        if not 0 <= job < jobs:
            raise ValueError(f"job must be from 0 to {jobs - 1} for {jobs} jobs, got {job}.")

        source = Source(source)

        # cache outdir to pass to writers
        self._outdir = Path(outdir)

        # every stage, in the order the data passes through them
        self._stages = [extractor, collector, *processors, writer]

        self._job = job
        self._jobs = jobs

        # sorted so that every job sees the files in the same order
        files: list[Path] = sorted(source.resolve(getattr(extractor, "file_ext"), recursive=True))

        # prevent double reads
        if len({path.resolve() for path in files}) != len(files):
            raise ValueError("The source includes at least one file more than once.")

        # this jobs share of the files
        start = len(files) * job // jobs
        stop = len(files) * (job + 1) // jobs
        self._files = files[start:stop]

        self._first_shard = start

        logger.info("job %d of %d: %d of %d files, writing to %s", job, jobs, len(self._files), len(files), self._outdir)

        self._scratch: tempfile.TemporaryDirectory = tempfile.TemporaryDirectory(prefix="icegraph_")

    @classmethod
    def from_yaml(
            cls, source: Source | SourceType, outdir: str | Path, config_path: str | Path, *, job: int = 0, jobs: int = 1
    ) -> Self:
        with Path(config_path).open("r") as f:
            config = Config(**yaml.safe_load(f))

        stage_config = config.extractor
        extractor = ExtractorFactory.create(stage_config.name, **stage_config.kwargs)

        collector = Collector(config.collector)

        processors = []
        for stage_config in config.processors:
            processors.append(ProcessorFactory.create(stage_config.name, **stage_config.kwargs))

        stage_config = config.writer
        writer = WriterFactory.create(stage_config.name, **stage_config.kwargs)

        return cls(source, outdir, extractor, processors, writer, collector, job=job, jobs=jobs)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    ### EXECUTOR

    def _read(self) -> Iterator[Path]:
        """This jobs files. Logs each one before it is read, so if reading fails, the last file logged is the cause."""
        for i, path in enumerate(self._files, start=1):
            logger.info("file %d/%d: %s", i, len(self._files), path)
            yield path

    def execute(self) -> dict[str, float]:
        """
        Run files through every stage. Blocks until completion or failure.
        Returns averaged metrics recorded over the run.
        """
        # shards of an earlier run may be overwritten or mixed in
        # only job 0 checks, otherwise nearly every job would warn about the shards of the others
        if self._job == 0 and self._outdir.is_dir() and any(self._outdir.iterdir()):
            logger.warning(f"output directory {self._outdir} is not empty, files there may be overwritten")

        # chain the stages, each one reads what the one before it yields
        items: Iterable[Any] = self._read()
        for index, stage in enumerate(self._stages):
            stage.attach(
                StageContext(
                    src=items,
                    scratch=Path(self._scratch.name),
                    index=index,
                    total=len(self._stages),
                    outdir=self._outdir,
                    first_shard=self._first_shard
                )
            )
            items = stage.execute()

        begin = time.monotonic()
        files = shards = events = 0
        metrics: dict[str, float] = {}

        # asking the writer for a shard pulls it through every stage
        for item in items:
            # each shard holds every file collected into it
            count = len(item.get_local_attr("sources"))

            files += count
            shards += 1
            events += item.main.height

            # running mean of each metric
            for key, value in item.metrics.items():
                metrics[key] = metrics.get(key, 0.0) + (value - metrics.get(key, 0.0)) / shards

            logger.info("wrote shard %d: %d files, %d events", item.shard, count, item.main.height)

            # data is persisted, drop the scratch arrow files so scratch space stays bounded
            item.quiver.close()

        logger.info(
            "job %d of %d finished in %.0fs: %d shards, %d events, %d files written, %d dropped",
            self._job, self._jobs, time.monotonic() - begin, shards, events, files, len(self._files) - files
        )
        if metrics:
            logger.info("average time per shard: %s", ", ".join(f"{key} {ms / 1000:.2f}s" for key, ms in metrics.items()))

        return metrics

    def close(self) -> None:
        """Close every stage and clean temporary resources."""
        for stage in self._stages:
            stage.close()

        self._scratch.cleanup()
