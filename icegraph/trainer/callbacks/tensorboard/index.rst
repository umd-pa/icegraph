TensorBoard
===========

:doc:`Trainer callback <../index>` that logs the loss, learning rate and metrics to
TensorBoard and serves them, so a run can be monitored in the browser as it
progresses. It also shows the newest plots. Logs are written to ``logs`` under the
run's output directory. With several GPUs, only the main process logs.

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 15 60 15 10

   * - Option
     - Description
     - Type
     - Default
   * - ``port``
     - Port the TensorBoard server is served on. If the port is taken, training
       continues without the server and the logs are still written.
     - int
     - ``6006``

.. code-block:: python

   trainer.register_callback(CallbackSpec(callback=TensorBoardCallback, kwargs={"port": 6006}))

Charts
------

Training is logged every epoch, validation every ``val_interval`` epochs, and test once
at the end. They are separate lines in the same chart.

* ``loss``: mean loss over the batches of the epoch.
* ``learning_rate``: only logged with a :doc:`scheduler
  <../../../engine/components/scheduler/index>`.
* ``<metric>/<target>``: every metric selected in the :doc:`metrics service
  <../../../engine/services/metrics/index>`, for example ``mae/energy``. A metric with
  several values per target gets one chart per value, for example
  ``per_class_recall/pid/0``.

A new run in the same output directory replaces the old curves and plots in
TensorBoard. The old plot files stay in the ``plots`` folder.

Plots tab
---------

The **Plots** tab shows the newest plot from every registered :doc:`plotter
<../plotters/index>`, one per target and split. It looks for new plots every 30 seconds.
The plots load Plotly from the web, so the browser needs internet access.

A custom plotter shows up in the tab if it saves its plots as
``plots/<plotter>/<name>.<split>.<epoch>.html`` under the run's output directory.

Opening a finished run
----------------------

The server stops when the run ends. To open the run again:

.. code-block:: bash

   python -m icegraph.trainer.callbacks.tensorboard.plots_tab \
       --logdir /path/to/output/logs --port 6006

The other ``tensorboard`` options work here too. The normal ``tensorboard`` command
shows the charts, but not the plots.
