# Copyright © 2023-2024 Apple Inc.
import logging
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from pfl.callback.base import TrainingProcessCallback
from pfl.internal.ops.selector import get_default_framework_module as get_ops
from pfl.metrics import Histogram, Metrics
from pfl.model.base import ModelType

logger = logging.getLogger(name=__name__)


class WandbCallback(TrainingProcessCallback):
    """
    Callback for reporting metrics to Weights&Biases dashboard for comparing
    different PFL runs.
    This callback has basic support for logging metrics. If you seek more
    advanced features from the Wandb API, you should make your own callback.

    See https://wandb.ai/ and https://docs.wandb.ai/ for more information on
    Weights&Biases.

    :param wandb_project_id:
        The name of the project where you're sending the new run. If the
        project is not specified, the run is put in an "Uncategorized" project.
    :param wandb_experiment_name:
        A short display name for this run. Generates a random two-word name
        by default.
    :param wandb_config:
         Optional dictionary (or argparse) of parameters (e.g. hyperparameter
         choices) that are used to tag this run in the Wandb dashboard.
    :param wandb_histogram_names:
        Names of aggregate histograms to include even when they are skipped
        by scalar loggers. For example, to log a histogram produced by
        ``SummaryMetrics``, pass ``[f"{metric_name} | histogram"]``.
        Other histograms follow the metric's serialization setting. Adjacent
        bins are combined when necessary to fit the W&B limit of 512 bins.
    :param wandb_kwargs:
        Additional keyword args other than ``project``, ``name`` and ``config``
        that you can input to ``wandb.init``, see
        https://docs.wandb.ai/ref/python/init for reference.
    """

    def __init__(self,
                 wandb_project_id: str,
                 wandb_experiment_name: Optional[str] = None,
                 wandb_config=None,
                 *,
                 wandb_histogram_names: Sequence[str] = (),
                 **wandb_kwargs):
        self._histogram_names = set(wandb_histogram_names)
        self._wandb_kwargs = {
            'project': wandb_project_id,
            'name': wandb_experiment_name,
            'config': wandb_config
        }
        self._wandb_kwargs.update(wandb_kwargs)

    @property
    def wandb(self):
        # Not necessarily installed by default.
        import wandb
        return wandb

    def on_train_begin(self, *, model: ModelType) -> Metrics:
        if get_ops().distributed.global_rank == 0:
            self.wandb.init(**self._wandb_kwargs)
        return Metrics()

    def after_central_iteration(
            self, aggregate_metrics: Metrics, model: ModelType, *,
            central_iteration: int) -> Tuple[bool, Metrics]:
        """
        Submits metrics of this central iteration to Wandb experiment.
        """
        if get_ops().distributed.global_rank == 0:
            # Wandb package already uses a multithreaded solution
            # to submit log requests to server, such that this
            # call will not be blocking until server responds.
            scalars = Metrics()
            data: Dict[str, Any] = {}
            for name, value in aggregate_metrics:
                if not isinstance(value, Histogram):
                    scalars[name] = value
                    continue
                key = str(name)
                if (getattr(name, 'ignore_serialization', False)
                        and key not in self._histogram_names):
                    continue
                counts, bins = value.bin_counts, value.bins
                if len(counts) > 512:
                    # Merge adjacent bins without reconstructing user values.
                    edges = np.linspace(0, len(counts), 513, dtype=int)
                    counts = np.add.reduceat(counts, edges[:-1])
                    bins = bins[edges]
                data[key[0].upper() +
                     key[1:]] = self.wandb.Histogram(np_histogram=(counts,
                                                                   bins))
            data.update(scalars.to_simple_dict())
            self.wandb.log(data, step=central_iteration)
        return False, Metrics()

    def on_train_end(self, *, model: ModelType) -> None:
        if get_ops().distributed.global_rank == 0:
            self.wandb.finish()
