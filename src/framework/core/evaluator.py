"""Evaluation loop for computing loss and metrics."""

from __future__ import annotations

import torch
from torch import nn

from framework.contracts.task import Task
from framework.contracts.types import Batch, MetricResults
from framework.core.device import move_batch_to_device
from framework.metrics.collection import MetricCollection


class Evaluator:
    """Evaluates a model on a dataset."""

    def __init__(
        self,
        model: nn.Module,
        task: Task,
        metrics: MetricCollection,
        device: torch.device,
        amp_enabled: bool = False,
    ) -> None:
        self.model = model
        self.task = task
        self.metrics = metrics
        self.device = device
        self.amp_enabled = amp_enabled

    @torch.no_grad()
    def evaluate(self, data_loader: Any) -> tuple[float, MetricResults]:
        """Evaluate on a data loader. Returns (avg_loss, metrics)."""
        self.model.eval()
        self.metrics.reset()
        total_loss = 0.0
        num_batches = 0

        for batch in data_loader:
            batch = move_batch_to_device(batch, self.device)
            with torch.autocast(
                device_type=str(self.device).split(":")[0],
                enabled=self.amp_enabled,
            ):
                outputs = self.model(batch)
                loss = self.task.compute_loss(outputs, batch)

            preds = self.task.postprocess_outputs(outputs)
            targets = self.task.extract_targets(batch)
            self.metrics.update(preds, targets)

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        metrics = self.metrics.compute()
        metrics["loss"] = avg_loss
        return avg_loss, metrics
