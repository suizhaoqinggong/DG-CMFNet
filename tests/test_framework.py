"""Integration tests for the framework template."""

import pytest
import torch

from framework.contracts.types import Batch
from framework.core.trainer import Trainer, TrainerSettings
from framework.core.checkpoint import CheckpointManager
from framework.logging.structured_logger import NullExperimentLogger
from framework.metrics.collection import MetricCollection
from framework.registry.defaults import create_default_registries
from framework.registry.factories import (
    build_component_bundle,
    load_merged_experiment_config,
)
from data_adapters.dummy_adapter import DummyDataAdapter
from models.simple_net import SimpleNet
from tasks.classification import ClassificationTask


def test_registry_creation():
    """Test that default registries are created and populated."""
    registries = create_default_registries()
    assert "simple_net" in registries.models
    assert "classification" in registries.tasks
    assert "dummy" in registries.data_adapters
    assert "accuracy" in registries.metrics


def test_model_forward():
    """Test SimpleNet forward pass."""
    model = SimpleNet(num_classes=5, input_dim=128)
    batch = Batch(
        signal=torch.randn(4, 128),
        label=torch.randint(0, 2, (4, 5)).float(),
        id=["s1", "s2", "s3", "s4"],
        meta=[{}, {}, {}, {}],
    )
    outputs = model(batch)
    assert outputs.shape == (4, 5)


def test_data_adapter():
    """Test DummyDataAdapter produces valid data."""
    adapter = DummyDataAdapter(num_samples=100, num_classes=3, input_dim=64)
    adapter.prepare()
    train_ds, val_ds, test_ds = adapter.get_splits()
    assert len(train_ds) > 0
    assert len(val_ds) > 0
    assert len(test_ds) > 0

    sample = train_ds[0]
    assert sample["signal"].shape == (64,)
    assert sample["label"].shape == (3,)

    batch = adapter.collate_fn([train_ds[0], train_ds[1]])
    assert batch["signal"].shape == (2, 64)
    assert batch["label"].shape == (2, 3)


def test_classification_task():
    """Test ClassificationTask computes loss correctly."""
    task = ClassificationTask(num_classes=5, loss="bce")
    logits = torch.randn(4, 5)
    labels = torch.randint(0, 2, (4, 5)).float()
    batch = Batch(
        signal=torch.randn(4, 128),
        label=labels,
        id=["s1", "s2", "s3", "s4"],
        meta=[{}, {}, {}, {}],
    )
    loss = task.compute_loss(logits, batch)
    assert loss.item() >= 0
    assert task.infer_problem_type() == "multilabel"


def test_focal_loss():
    """Test FocalLoss runs without errors."""
    from framework.losses.focal import FocalLoss

    loss_fn = FocalLoss(gamma=2.0)
    logits = torch.randn(4, 5)
    targets = torch.randint(0, 2, (4, 5)).float()
    loss = loss_fn(logits, targets)
    assert loss.item() >= 0


def test_metric_collection():
    """Test metric collection computes and resets."""
    from framework.metrics.accuracy import AccuracyMetric

    metric = AccuracyMetric(threshold=0.5)
    preds = torch.tensor([[0.8, 0.2], [0.3, 0.7]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    metric.update(preds, targets)
    results = metric.compute()
    assert "accuracy" in results
    assert results["accuracy"] == 1.0

    metric.reset()
    results = metric.compute()
    assert results["accuracy"] == 0.0


def test_checkpoint_manager(tmp_path):
    """Test checkpoint save and load."""
    ckpt_dir = tmp_path / "checkpoints"
    manager = CheckpointManager(ckpt_dir, monitor="loss", mode="min")

    state = {"weight": torch.tensor([1.0])}
    metrics = {"loss": 0.5}
    manager.save(state, epoch=1, metrics=metrics, is_best=True)

    assert (ckpt_dir / "last.pt").exists()
    assert (ckpt_dir / "best.pt").exists()

    payload = manager.load()
    assert payload["epoch"] == 1
    assert payload["metrics"]["loss"] == 0.5


def test_trainer_runs_one_epoch(tmp_path):
    """Test that Trainer can run for one epoch without crashing."""
    model = SimpleNet(num_classes=3, input_dim=64)
    task = ClassificationTask(num_classes=3, loss="bce")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    adapter = DummyDataAdapter(num_samples=32, num_classes=3, input_dim=64)
    adapter.prepare()
    train_ds, val_ds, test_ds = adapter.get_splits()

    from torch.utils.data import DataLoader

    train_loader = DataLoader(train_ds, batch_size=8, collate_fn=adapter.collate_fn)
    val_loader = DataLoader(val_ds, batch_size=8, collate_fn=adapter.collate_fn)
    test_loader = DataLoader(test_ds, batch_size=8, collate_fn=adapter.collate_fn)

    from framework.metrics.accuracy import AccuracyMetric

    metrics = [AccuracyMetric(threshold=0.5)]
    train_mc = MetricCollection(metrics)
    val_mc = MetricCollection([AccuracyMetric(threshold=0.5)])
    test_mc = MetricCollection([AccuracyMetric(threshold=0.5)])

    settings = TrainerSettings(epochs=1, patience=5, device="cpu")
    ckpt = CheckpointManager(tmp_path / "ckpt", monitor="loss", mode="min")

    trainer = Trainer(
        model=model,
        task=task,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_metrics=train_mc,
        val_metrics=val_mc,
        test_metrics=test_mc,
        settings=settings,
        checkpoint_manager=ckpt,
        logger=NullExperimentLogger(),
        run_dir=tmp_path,
    )

    metrics = trainer.train()
    assert "accuracy_accuracy" in metrics  # prefixed by collection


def test_trainer_prints_training_batch_progress(tmp_path, capsys):
    """Training prints progress for each batch inside an epoch."""
    model = SimpleNet(num_classes=3, input_dim=64)
    task = ClassificationTask(num_classes=3, loss="bce")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    adapter = DummyDataAdapter(
        num_samples=8,
        num_classes=3,
        input_dim=64,
        val_ratio=0.0,
        test_ratio=0.0,
    )
    adapter.prepare()
    train_ds, val_ds, test_ds = adapter.get_splits()

    from torch.utils.data import DataLoader

    train_loader = DataLoader(train_ds, batch_size=4, collate_fn=adapter.collate_fn)
    val_loader = DataLoader(val_ds, batch_size=4, collate_fn=adapter.collate_fn)
    test_loader = DataLoader(test_ds, batch_size=4, collate_fn=adapter.collate_fn)

    trainer = Trainer(
        model=model,
        task=task,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_metrics=MetricCollection([]),
        val_metrics=MetricCollection([]),
        test_metrics=MetricCollection([]),
        settings=TrainerSettings(epochs=1, patience=5, device="cpu"),
        checkpoint_manager=CheckpointManager(tmp_path / "ckpt", monitor="loss", mode="min"),
        logger=NullExperimentLogger(),
        run_dir=tmp_path,
    )

    trainer.train()

    output = capsys.readouterr().out
    assert "Epoch 1/1 | train_batch 1/2 | batch_loss=" in output
    assert "Epoch 1/1 | train_batch 2/2 | batch_loss=" in output


def test_config_loading():
    """Test loading merged config."""
    import tempfile
    from pathlib import Path

    exp_toml = Path(tempfile.gettempdir()) / "test_exp.toml"
    model_toml = Path(tempfile.gettempdir()) / "test_model.toml"

    exp_toml.write_text("""
[experiment]
name = "test"
class_names = ["A", "B"]

[data]
adapter = "dummy"
batch_size = 16
""")
    model_toml.write_text("""
[model]
name = "simple_net"
input_dim = 64
""")

    config = load_merged_experiment_config(exp_toml, model_toml)
    assert config["experiment"]["name"] == "test"
    assert config["model"]["name"] == "simple_net"
    assert config["data"]["batch_size"] == 16
    assert config["model"]["input_dim"] == 64

    exp_toml.unlink()
    model_toml.unlink()


def test_dataloader_performance_options_are_configurable():
    """DataLoader throughput options from config are applied."""
    config = {
        "experiment": {
            "name": "test",
            "class_names": ["A", "B"],
        },
        "data": {
            "adapter": "dummy",
            "num_samples": 16,
            "input_dim": 8,
            "batch_size": 4,
            "num_workers": 2,
            "pin_memory": True,
            "drop_last": True,
            "persistent_workers": True,
            "prefetch_factor": 4,
        },
        "model": {
            "name": "simple_net",
            "input_dim": 8,
        },
        "task": {
            "name": "classification",
        },
        "metrics": {
            "params": {
                "accuracy": {},
            },
        },
    }

    bundle = build_component_bundle(config, create_default_registries())

    assert bundle.train_loader.pin_memory is True
    assert bundle.train_loader.drop_last is True
    assert bundle.train_loader.persistent_workers is True
    assert bundle.train_loader.prefetch_factor == 4
    assert bundle.val_loader.pin_memory is True
    assert bundle.val_loader.drop_last is False
    assert bundle.val_loader.persistent_workers is True
    assert bundle.test_loader.prefetch_factor == 4


def test_segmentation_overlap_metrics_do_not_sync_during_update(monkeypatch):
    """Dice/IoU update should avoid CPU copies and scalar syncs in the batch loop."""
    from framework.metrics.dice import DiceMetric
    from framework.metrics.iou import IoUMetric

    def fail_cpu(self):
        raise AssertionError("metric update should not force tensors to CPU")

    def fail_item(self):
        raise AssertionError("metric update should not call Tensor.item()")

    monkeypatch.setattr(torch.Tensor, "cpu", fail_cpu)
    monkeypatch.setattr(torch.Tensor, "item", fail_item)

    preds = torch.randn(1, 4, 2, 2, 2)
    targets = torch.randint(0, 4, (1, 2, 2, 2))

    dice = DiceMetric(num_classes=4)
    iou = IoUMetric(num_classes=4)

    dice.update(preds, targets)
    iou.update(preds, targets)
