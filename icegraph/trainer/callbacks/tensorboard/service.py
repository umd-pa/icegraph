# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
import os
import subprocess
import sys
import atexit
from contextlib import suppress

from icegraph.common.data import Split
from icegraph.utils import is_port_available

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

__all__ = ["TensorBoardService"]

# module logger
import logging
logger = logging.getLogger(__name__)


class TensorBoardService:
    """
    A utility class for managing a TensorBoard instance and writing logs.
    """

    def __init__(self, log_dir: str | Path, *, port: int = 6006):
        # do not move these imports to the top of the file
        # every data loader worker imports this file, so each one would load tensorboard and print its messages
        from tensorboard import compat

        # tensorboard loads tensorflow if it is installed, and tensorflow prints a lot, this turns that off
        compat.notf = True  # type: ignore

        from torch.utils.tensorboard import SummaryWriter

        self.log_dir = Path(log_dir)

        # each split logs to its own folder, so train, val and test are separate lines in the same chart
        # purge_step=0 hides the points an earlier run left in the same folder
        self._writers = {
            split: SummaryWriter(log_dir=str(self.log_dir / split.value), purge_step=0) for split in Split.all()
        }

        # the server prints to this file aince printing to the terminal would break the console dashboard
        self._server_log = self.log_dir / "tensorboard.log"

        # cache port
        self._port = port

        self._process: subprocess.Popen | None = None

        # register atexit shutdown
        atexit.register(self.close)

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()

    def writer(self, split: Split) -> SummaryWriter:
        """
        Get the SummaryWriter for a split.

        Returns:
            SummaryWriter: The PyTorch TensorBoard SummaryWriter.
        """
        return self._writers[split]

    def launch(self) -> None:
        """
        Launch a TensorBoard instance. If the port is taken, log a warning and continue training
        """
        if not is_port_available(self._port):
            logger.warning(
                "port %d is already in use, TensorBoard was not started. Metrics are still saved to %s",
                self._port, self.log_dir
            )
            return

        with open(self._server_log, "w") as log:
            self._process = subprocess.Popen([
                sys.executable, "-P", str(Path(__file__).with_name("plots_tab.py")),
                "--logdir", str(self.log_dir),
                "--port", str(self._port),
                "--parent", str(os.getpid())
            ], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

        logger.info(
            f"%s started with PID=%d at http://localhost:%d",
            type(self).__name__, self._process.pid, self._port
        )

    def warn_if_stopped(self) -> None:
        """Log a warning once if the server stopped on its own."""
        if self._process is None or self._process.poll() is None:
            return

        self._process = None
        logger.warning(
            "TensorBoard has stopped, see %s for the reason. Metrics are still saved to %s",
            self._server_log, self.log_dir
        )

    def close(self) -> None:
        """Shut down any active TensorBoardService instance if running."""
        with suppress(Exception):
            for writer in self._writers.values():
                writer.close()

        proc = self._process
        self._process = None  # clear early to avoid double-shutdown races
        if proc is None:
            return

        pid = proc.pid

        # if already exited, just clear
        if proc.poll() is not None:
            self._process = None
            logger.debug(
                "%s already exited (PID=%d)", type(self).__name__, pid
            )
            return

        try:
            proc.terminate()
            proc.wait(timeout=3)
            logger.info(
                "%s terminated (PID=%d, port=%d)", type(self).__name__, pid, self._port
            )
        except subprocess.TimeoutExpired:
            with suppress(Exception):
                proc.kill()
            with suppress(Exception):
                proc.wait(timeout=3)
            logger.warning(
                "%s killed after timeout (PID=%d, port=%d)", type(self).__name__, pid, self._port
            )
        except Exception:
            logger.exception(
                "failed to shutdown %s (PID=%d, port=%d)",type(self).__name__, pid, self._port
            )