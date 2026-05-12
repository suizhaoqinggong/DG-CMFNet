"""Main training loop with checkpointing, early stopping, and logging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.amp import autocast

from framework.contracts.task import Task
from framework.contracts.types import Batch, MetricResults
from framework.core.checkpoint import CheckpointManager
from framework.core.device import build_grad_scaler, move_batch_to_device, resolve_device
from framework.core.evaluator import Evaluator
from framework.core.seed import set_global_seed
from framework.logging.structured_logger import ExperimentLogger, NullExperimentLogger
from framework.metrics.collection import MetricCollection


@dataclass(frozen=True)
class TrainerSettings:
    """Training hyperparameters."""

    epochs: int = 100
    patience: int = 10
    device: str = "auto"
    amp: bool = False
    grad_clip_norm: float | None = None
    seed: int = 42
    lr_scheduler: bool = False
    lr_scheduler_factor: float = 0.5
    lr_scheduler_patience: int = 10


class Trainer:
    """Main training runner."""

    def __init__(
        self,
        model: nn.Module,
        task: Task,
        optimizer: torch.optim.Optimizer,
        train_loader: Any,
        val_loader: Any,
        test_loader: Any,
        train_metrics: MetricCollection,
        val_metrics: MetricCollection,
        test_metrics: MetricCollection,
        settings: TrainerSettings,
        checkpoint_manager: CheckpointManager,
        logger: ExperimentLogger | None = None,
        run_dir: Path | None = None,
    ) -> None:
        self.model = model
        self.task = task
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.train_metrics = train_metrics
        self.val_metrics = val_metrics
        self.test_metrics = test_metrics
        self.settings = settings
        self.checkpoint_manager = checkpoint_manager
        self.logger = logger or NullExperimentLogger()
        self.run_dir = run_dir or Path(".")

        self.device = resolve_device(settings.device)
        self.model.to(self.device)
        self.scaler = build_grad_scaler(settings.amp)

        self._scheduler = None
        if settings.lr_scheduler:
            monitor_key = checkpoint_manager.monitor
            mode = checkpoint_manager.mode
            self._scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=mode,
                factor=settings.lr_scheduler_factor,
                patience=settings.lr_scheduler_patience,
            )

        self._best_val_metrics: MetricResults = {}
        self._start_epoch = 1

    def _run_epoch(self, epoch: int) -> dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        self.train_metrics.reset()
        total_loss = 0.0
        num_batches = 0
        try:
            total_batches = len(self.train_loader)
        except TypeError:
            total_batches = None

        for batch_idx, batch in enumerate(self.train_loader, start=1):
            batch = move_batch_to_device(batch, self.device)
            self.optimizer.zero_grad()

            device_type = str(self.device).split(":")[0]
            with autocast(device_type=device_type, enabled=self.settings.amp):
                outputs = self.model(batch)
                loss = self.task.compute_loss(outputs, batch)

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if self.settings.grad_clip_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.settings.grad_clip_norm,
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.settings.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.settings.grad_clip_norm,
                    )
                self.optimizer.step()

            preds = self.task.postprocess_outputs(outputs)
            targets = self.task.extract_targets(batch)
            self.train_metrics.update(preds, targets)

            batch_loss = loss.item()
            total_loss += batch_loss
            num_batches += 1
            total_batches_display = total_batches if total_batches is not None else "?"
            print(
                f"Epoch {epoch}/{self.settings.epochs} | "
                f"train_batch {batch_idx}/{total_batches_display} | "
                f"batch_loss={batch_loss:.4f}",
                flush=True,
            )

        avg_loss = total_loss / max(num_batches, 1)
        metrics = self.train_metrics.compute()
        metrics["loss"] = avg_loss
        return metrics

    def train(self) -> MetricResults:
        """Run full training with validation and early stopping."""
        set_global_seed(self.settings.seed)

        evaluator = Evaluator(
            self.model,
            self.task,
            self.val_metrics,
            self.device,
            self.settings.amp,
        )

        epochs_no_improve = 0
        best_monitor_value = None

        metrics_log_path = self.run_dir / "metrics.jsonl"

        for epoch in range(self._start_epoch, self.settings.epochs + 1):
            train_metrics = self._run_epoch(epoch)
            val_loss, val_metrics = evaluator.evaluate(self.val_loader)

            # Log metrics
            self.logger.log_metrics({f"train/{k}": v for k, v in train_metrics.items()}, epoch)
            self.logger.log_metrics({f"val/{k}": v for k, v in val_metrics.items()}, epoch)

            # Console output
            print(
                f"Epoch {epoch}/{self.settings.epochs} | "
                f"train_loss={train_metrics['loss']:.4f} | "
                f"val_loss={val_loss:.4f}"
            )

            # JSONL log
            with open(metrics_log_path, "a") as f:
                json.dump({"epoch": epoch, "train": train_metrics, "val": val_metrics}, f)
                f.write("\n")

            # Checkpointing
            monitor_key = self.checkpoint_manager.monitor
            monitor_value = val_metrics.get(monitor_key)
            if monitor_value is None and monitor_key.startswith("val_"):
                monitor_value = val_metrics.get(monitor_key[4:])
            if monitor_value is not None:
                is_best = self.checkpoint_manager.is_improved(monitor_value)
                if is_best:
                    epochs_no_improve = 0
                    best_monitor_value = monitor_value
                    self._best_val_metrics = val_metrics
                else:
                    epochs_no_improve += 1
            else:
                is_best = False
                epochs_no_improve += 1

            self.checkpoint_manager.save(
                self.model.state_dict(),
                epoch=epoch,
                metrics=val_metrics,
                is_best=is_best,
            )

            if self._scheduler is not None and monitor_value is not None:
                self._scheduler.step(monitor_value)

            # Early stopping
            if epochs_no_improve >= self.settings.patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {self.settings.patience} epochs)")
                break

        print(f"Training complete. Best val metric: {best_monitor_value}")
        return self._best_val_metrics

    def validate(self, checkpoint_path: str | None = None) -> MetricResults:
        """Run validation."""
        if checkpoint_path is not None:
            payload = self.checkpoint_manager.load(checkpoint_path)
            self.model.load_state_dict(payload["state_dict"])
        evaluator = Evaluator(
            self.model,
            self.task,
            self.val_metrics,
            self.device,
            self.settings.amp,
        )
        _, metrics = evaluator.evaluate(self.val_loader)
        print(f"Validation metrics: {metrics}")
        return metrics

    def test(self, checkpoint_path: str | None = None) -> MetricResults:
        """Run test evaluation."""
        if checkpoint_path is not None:
            payload = self.checkpoint_manager.load(checkpoint_path)
            self.model.load_state_dict(payload["state_dict"])
        evaluator = Evaluator(
            self.model,
            self.task,
            self.test_metrics,
            self.device,
            self.settings.amp,
        )
        _, metrics = evaluator.evaluate(self.test_loader)
        print(f"Test metrics: {metrics}")
        return metrics

    def fit(self) -> MetricResults:
        """Train then test with the best checkpoint."""
        self.train()
        return self.test(checkpoint_path=self.checkpoint_manager.best_path)
