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
const STYLE = `
  html { overflow-y: scroll }  /* always show the scrollbar, so the page does not change width */
  body { margin: 24px; color: #333; background: #f5f5f5; font: 14px Roboto, system-ui, sans-serif }
  h2 { margin: 0 0 12px; font-size: 18px; font-weight: 500; text-transform: capitalize }
  main, .row { display: flex; flex-wrap: wrap; gap: 20px }
  main { margin: 0 auto }

  .card {
    width: calc(1px * var(--card)); overflow: hidden;
    background: #fff; border-radius: 4px; box-shadow: 0 0 0 1px #ddd;
  }
  .bar {
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    height: 42px; padding: 0 12px; border-bottom: 1px solid #eee;
  }
  label { flex: none }
  select { margin-left: 6px; font: inherit }

  /* a plot has a fixed size, so it is scaled to the width of its card */
  .plot { position: relative; aspect-ratio: 1 }
  .plot :not(:last-child) { opacity: 0.4 }  /* fade the old plot while the new one is loading */
  iframe {
    --width: 776; --height: 776;  /* the usual size, the real one is set when the plot is loaded */
    position: absolute; border: 0; width: calc(1px * var(--width)); height: calc(1px * var(--height));
    transform: scale(calc(var(--card) / var(--width))); transform-origin: 0 0;
  }
`;

function add(parent, tag, className = '', text = '') {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  parent.append(element);
  return element;
}

export async function render() {
  add(document.head, 'style', '', STYLE);

  const note = add(document.body, 'p', '', 'No plots saved yet.');
  const main = add(document.body, 'main');

  const rows = {};   // one row per plotter
  const cards = {};  // one card per plot

  // show two plots next to each other, as large as possible without being taller than the window
  function fit() {
    const gap = 20, space = document.body.clientWidth, half = (space - gap) / 2;

    // a narrow window only has room for one plot
    // the titles and margins around a plot need 125 pixels of the height
    const card = Math.floor(Math.min(half < 450 ? space : half, Math.max(innerHeight - 125, 450), 1000));
    const columns = Math.floor((space + gap) / (card + gap));

    main.style.cssText = `--card: ${card}; width: ${columns * (card + gap) - gap}px`;
  }

  function addCard(plotter, name) {
    if (!rows[plotter]) {
      const section = add(main, 'section');
      add(section, 'h2', '', plotter.replaceAll('_', ' '));
      rows[plotter] = add(section, 'div', 'row');
    }

    const box = add(rows[plotter], 'div', 'card');
    const bar = add(box, 'div', 'bar');

    // the title of the row already shows the name of the plotter, so leave it out here
    const parts = name.split('.').filter(part => part.toLowerCase() !== plotter.toLowerCase());
    add(bar, 'span', '', parts.join(' · '));

    const select = add(add(bar, 'label', '', 'Epoch'), 'select');
    const card = {box, select, plot: add(box, 'div', 'plot')};
    select.onchange = () => show(card);
    return card;
  }

  function update({plotter, name, epochs}, position) {
    const card = cards[plotter + '/' + name] ??= addCard(plotter, name);
    const {box, select} = card;

    // keep the plots in alphabetical order, even if one is added later
    box.style.order = rows[plotter].parentNode.style.order = position;

    // if no new plot was saved, only check that the selected one is loaded
    if (card.epochs?.[0].saved === epochs[0].saved) return show(card);
    card.epochs = epochs;

    // stay on an older epoch if one is selected, otherwise go to the newest
    // the newest epoch is first in the list, and the browser selects the first one by default
    const older = select.selectedIndex > 0 ? Number(select.value) : null;
    select.replaceChildren(...epochs.map(({epoch}, i) =>
      new Option(i ? epoch : epoch + ' (latest)', epoch, false, epoch === older)
    ));

    show(card);
  }

  function show(card) {
    const {path, saved} = card.epochs[card.select.selectedIndex];

    // the save time is part of the address, so the browser never shows an old copy
    const address = './plot?path=' + encodeURIComponent(path) + '&saved=' + saved;

    // loading a plot again resets its zoom, so skip a plot that is already loaded
    // if the server could not be reached, the page is still empty, so try again
    const page = card.plot.lastChild?.contentDocument;
    if (card.address === address && page && page.URL !== 'about:blank') return;
    card.address = address;
    card.box.title = path + ', saved ' + new Date(saved * 1000).toLocaleString();

    // the old plot stays until the new one is loaded, so the card does not go blank
    // a plot that has not loaded yet is removed now
    if (!card.loaded) card.plot.lastChild?.remove();
    card.loaded = false;

    const frame = document.createElement('iframe');
    frame.loading = 'lazy';
    frame.scrolling = 'no';
    frame.src = address;

    frame.onload = () => {
      frame.previousSibling?.remove();
      card.loaded = true;

      // give the card the shape of the plot
      const {scrollWidth, scrollHeight} = frame.contentDocument.scrollingElement;
      frame.style.cssText = `--width: ${scrollWidth}; --height: ${scrollHeight}`;
      card.plot.style.aspectRatio = `${scrollWidth} / ${scrollHeight}`;
    };

    card.plot.append(frame);
  }

  async function refresh() {
    try {
      const plots = await (await fetch('./list', {cache: 'no-store'})).json();
      if (plots.length) note.remove();
      plots.forEach(update);
    } finally {
      setTimeout(refresh, 30000);
    }
  }

  fit();
  addEventListener('resize', fit);

  await refresh();
}
"""

# safari looks for the page in /data, other browsers in /data/plugin/icegraph_plots
# this path exists in both places
_PAGE_PATH = "/plugin/icegraph_plots/page.js"


class PlotsTab(base_plugin.TBPlugin):
    """TensorBoard tab that shows the plots from every plotter, with a dropdown to select the epoch."""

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
            "/list": self._send_list,
            "/plot": self._send_plot
        }

    @Request.application
    def _send_page(self, request: Request) -> Response:
        return Response(_PAGE, content_type="application/javascript")

    @Request.application
    def _send_list(self, request: Request) -> Response:
        """List the plots for each plotter, target and split, with the newest epoch first."""
        # the name of a log file contains the time its run started
        logs = self._logdir.glob("*/events.out.tfevents.*")
        started = max((int(log.name.split(".")[3]) for log in logs), default=0)

        plots: dict[tuple[str, str], list[dict[str, Any]]] = {}

        for path in self._plotdir.glob("*/*.html"):
            match, saved = _PLOT_FILE.fullmatch(path.name), path.stat().st_mtime

            # skip other files, and plots from an earlier run in the same folder
            if match is None or saved < started:
                continue

            plotter, name, epoch = path.parent.name, match["name"], int(match["epoch"])

            plots.setdefault((plotter, name), []).append(
                {"epoch": epoch, "path": f"{plotter}/{path.name}", "saved": saved}
            )

        return Response(json.dumps([
            {"plotter": plotter, "name": name, "epochs": sorted(epochs, key=lambda e: e["epoch"], reverse=True)}
            for (plotter, name), epochs in sorted(plots.items(), key=lambda plot: [part.lower() for part in plot[0]])
        ]), content_type="application/json")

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
