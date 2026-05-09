"""CLI entry point for the training framework."""

from __future__ import annotations

import argparse
from pathlib import Path

from framework.core.checkpoint import CheckpointManager
from framework.core.run_layout import (
    RunLayout,
    resolve_run_layout,
    snapshot_config,
)
from framework.core.seed import set_global_seed
from framework.core.trainer import Trainer, TrainerSettings
from framework.logging.tensorboard_logger import TensorBoardLogger
from framework.registry.defaults import RegistryBundle
from framework.registry.factories import (
    build_component_bundle,
    create_default_registries,
    load_merged_experiment_config,
    require_list,
    require_string,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="framework",
        description="Deep Learning Training Framework",
    )
    parser.add_argument(
        "command",
        choices=["train", "validate", "test", "fit"],
        help="Command to run",
    )
    parser.add_argument(
        "--configs",
        required=True,
        help="Path to experiment config TOML",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to model config TOML",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to checkpoint (for validate/test)",
    )
    return parser.parse_args()


def build_trainer(
    config: dict,
    registries: RegistryBundle,
) -> tuple[Trainer, RunLayout]:
    """Build trainer and run layout from config."""
    # Build component bundle
    bundle = build_component_bundle(config, registries)

    # Experiment metadata
    exp_section = config.get("experiment", {})
    experiment_name = require_string(exp_section, "name", "[experiment]")
    model_section = config.get("model", {})
    model_name = require_string(model_section, "name", "[model]")
    class_names = require_list(exp_section, "class_names", "[experiment]")

    # Run layout
    root_dir = config.get("output", {}).get("root_dir", "runs")
    layout = resolve_run_layout(
        experiment_name=experiment_name,
        model_name=model_name,
        root_dir=root_dir,
    )

    # Snapshot config
    snapshot_config(config, layout.run_dir)

    # Trainer settings
    trainer_section = config.get("trainer", {})
    settings = TrainerSettings(
        epochs=int(trainer_section.get("epochs", 100)),
        patience=int(trainer_section.get("patience", 10)),
        device=trainer_section.get("device", "auto"),
        amp=bool(trainer_section.get("amp", False)),
        grad_clip_norm=float(v) if (v := trainer_section.get("grad_clip_norm")) is not None else None,
        seed=int(exp_section.get("seed", 42)),
        lr_scheduler=bool(trainer_section.get("lr_scheduler", False)),
        lr_scheduler_factor=float(trainer_section.get("lr_scheduler_factor", 0.5)),
        lr_scheduler_patience=int(trainer_section.get("lr_scheduler_patience", 10)),
    )

    # Checkpoint manager
    checkpoint_section = config.get("checkpoint", {})
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=layout.checkpoint_dir,
        monitor=checkpoint_section.get("monitor", "val_loss"),
        mode=checkpoint_section.get("mode", "min"),
    )

    # Logger
    logger = TensorBoardLogger(str(layout.log_dir))
    logger.start_run(
        run_name=f"{experiment_name}_{model_name}",
        config=config,
    )

    trainer = Trainer(
        model=bundle.model,
        task=bundle.task,
        optimizer=bundle.optimizer,
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        test_loader=bundle.test_loader,
        train_metrics=bundle.train_metrics,
        val_metrics=bundle.val_metrics,
        test_metrics=bundle.test_metrics,
        settings=settings,
        checkpoint_manager=checkpoint_manager,
        logger=logger,
        run_dir=layout.run_dir,
    )

    return trainer, layout


def main() -> int:
    args = parse_args()

    # Load merged config
    config = load_merged_experiment_config(args.configs, args.model)

    # Create registries
    registries = create_default_registries()

    # Build trainer
    trainer, layout = build_trainer(config, registries)

    # Execute command
    if args.command == "train":
        trainer.train()
    elif args.command == "validate":
        trainer.validate(checkpoint_path=args.checkpoint)
    elif args.command == "test":
        trainer.test(checkpoint_path=args.checkpoint)
    elif args.command == "fit":
        trainer.fit()
    else:
        raise ValueError(f"Unknown command: {args.command}")

    trainer.logger.end_run()
    print(f"\nRun outputs saved to: {layout.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
