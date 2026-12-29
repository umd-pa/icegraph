# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

# THIS WAS MADE BY CLAUDE
# it works and doesn't touch anything sensitive so im keeping it as is

from __future__ import annotations

from typing import Any
from pathlib import Path
from threading import Thread
import argparse
import json
import logging
import os
import re
import signal
import sys
import time

from tensorboard import default, program
from tensorboard.plugins import base_plugin
from werkzeug import Request, Response

__all__ = ["PlotsTab"]


# plotters save <name>.<epoch>.html, the tab skips any other file
_PLOT_FILE = re.compile(r"(?P<name>.+)\.(?P<epoch>\d+)\.html")

# the page inside the tab, it looks for new plots every 30 seconds
_PAGE = """
export async function render() {
  document.body.style.cssText = 'margin: 16px; font: 14px Roboto, sans-serif; background: #fff';

  const note = document.createElement('p');
  note.textContent = 'No plots saved yet.';
  document.body.append(note);

  const rows = {};   // one row per plotter
  const boxes = {};  // one box per plot

  function show(plot) {
    note.remove();

    if (!rows[plot.plotter]) {
      const title = document.createElement('h2');
      title.textContent = plot.plotter.replaceAll('_', ' ');

      const row = document.createElement('div');
      row.style.cssText = 'display: flex; flex-wrap: wrap; gap: 16px';

      document.body.append(title, row);
      rows[plot.plotter] = row;
    }

    const key = plot.plotter + '/' + plot.name;
    if (!boxes[key]) {
      boxes[key] = document.createElement('div');
      rows[plot.plotter].append(boxes[key]);
    }

    // the save time is part of the address, so the browser never shows an old copy
    const address = './plot?path=' + encodeURIComponent(plot.path) + '&saved=' + plot.saved;

    // loading a plot again resets its zoom, so skip plots that did not change
    if (boxes[key].address === address) return;
    boxes[key].address = address;

    const caption = document.createElement('div');
    caption.textContent = plot.path + ', saved ' + new Date(plot.saved * 1000).toLocaleString();

    const frame = document.createElement('iframe');
    frame.loading = 'lazy';
    frame.style.cssText = 'width: 780px; height: 830px; border: 1px solid #ddd';
    frame.src = address;

    boxes[key].replaceChildren(caption, frame);
  }

  async function refresh() {
    try {
      const plots = await fetch('./newest', {cache: 'no-store'});
      (await plots.json()).forEach(show);
    } finally {
      setTimeout(refresh, 30000);
    }
  }

  await refresh();
}
"""

# safari looks for the page in /data, other browsers in /data/plugin/icegraph_plots
# this path exists in both places
_PAGE_PATH = "/plugin/icegraph_plots/page.js"


class PlotsTab(base_plugin.TBPlugin):
    """TensorBoard tab that shows the newest plot from every plotter."""

    plugin_name = "icegraph_plots"

    def __init__(self, context: base_plugin.TBContext) -> None:
        # the trainer puts the logs and plots folders next to each other
        self._logdir = Path(context.logdir).expanduser().absolute()
        self._plotdir = self._logdir.parent / "plots"

    def is_active(self) -> bool:
        return True

    def frontend_metadata(self) -> base_plugin.FrontendMetadata:
        return base_plugin.FrontendMetadata(es_module_path=_PAGE_PATH, tab_name="Plots")

    def get_plugin_apps(self) -> dict[str, Any]:
        return {
            "/page.js": self._send_page,
            _PAGE_PATH: self._send_page,
            "/newest": self._send_newest,
            "/plot": self._send_plot
        }

    @Request.application
    def _send_page(self, request: Request) -> Response:
        return Response(_PAGE, content_type="application/javascript")

    @Request.application
    def _send_newest(self, request: Request) -> Response:
        """List the newest plot for each plotter, target and split."""
        # the name of a log file contains the time its run started
        logs = self._logdir.glob("*/events.out.tfevents.*")
        started = max((int(log.name.split(".")[3]) for log in logs), default=0)

        newest: dict[tuple[str, str], dict[str, Any]] = {}

        for path in self._plotdir.glob("*/*.html"):
            match, saved = _PLOT_FILE.fullmatch(path.name), path.stat().st_mtime

            # skip other files, and plots from an earlier run in the same folder
            if match is None or saved < started:
                continue

            plotter, name, epoch = path.parent.name, match["name"], int(match["epoch"])

            if (plotter, name) not in newest or epoch > newest[plotter, name]["epoch"]:
                newest[plotter, name] = {
                    "plotter": plotter, "name": name, "epoch": epoch, "path": f"{plotter}/{path.name}", "saved": saved
                }

        return Response(json.dumps([newest[key] for key in sorted(newest)]), content_type="application/json")

    @Request.application
    def _send_plot(self, request: Request) -> Response:
        path = self._plotdir / request.args.get("path", "")

        # never send any other file
        if path not in self._plotdir.glob("*/*.html"):
            return Response("not found", 404)

        return Response(path.read_bytes(), content_type="text/html")


def _stop_with(parent: int) -> None:
    """Stop this server once the process that started it is gone."""
    while os.getppid() == parent:
        time.sleep(1)

    os.kill(os.getpid(), signal.SIGTERM)


def main() -> None:
    # --parent is the process id of the training run, every other option goes to tensorboard
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--parent", type=int)
    args, options = parser.parse_known_args()

    # tensorboard logs a warning every time a plot is opened, only log errors
    logging.getLogger("tensorboard").setLevel(logging.ERROR)

    board = program.TensorBoard(plugins=default.get_plugins() + [PlotsTab])

    # tensorboard only keeps 1000 points per curve by default, keep them all
    # its fast loader is experimental and not available on every machine, so always use the normal one
    board.configure([sys.argv[0], "--samples_per_plugin=scalars=1000000", "--load_fast=false", *options])

    # a killed training run cannot stop its server, so the server watches the run
    if args.parent is not None:
        Thread(target=_stop_with, args=(args.parent,), daemon=True).start()

    sys.exit(board.main())


if __name__ == "__main__":
    main()
