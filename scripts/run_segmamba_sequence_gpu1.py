"""Run SegMamba and SegMamba-V2 sequentially on cuda:1."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import tomli
import tomli_w

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = (
    Path("configs/model.segmamba.toml"),
    Path("configs/model.segmamba_v2.toml"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/experiment.brats2020.toml",
        help="Base experiment config used by both runs.",
    )
    parser.add_argument(
        "--gpu",
        default="1",
        help="PyTorch CUDA device index used directly by the trainer (default: 1).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override [trainer].epochs for both runs.")
    parser.add_argument("--patience", type=int, default=None, help="Override [trainer].patience for both runs.")
    parser.add_argument("--snapshot-root", default="runs", help="Root directory for frozen configs and logs.")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned commands without training.")
    return parser.parse_args()


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        return tomli.load(file)


def write_toml(config: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        tomli_w.dump(config, file)


def training_command(experiment_path: Path, model_path: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "framework.cli.main",
        "train",
        "--configs",
        str(experiment_path),
        "--model",
        str(model_path),
    ]


def run_training(command: list[str], *, device: str, log_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print("\n" + "=" * 80)
    print(f"Trainer device: {device}")
    print("Running:", " ".join(command))
    print(f"Log: {log_path}")
    print("=" * 80)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
            log_file.flush()

        return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(f"Training failed with exit code {return_code}; see {log_path}")


def main() -> int:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    experiment_source = Path(args.config)
    missing = [path for path in (experiment_source, *DEFAULT_MODELS) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing configuration file(s): " + ", ".join(str(path) for path in missing))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sequence_dir = Path(args.snapshot_root) / f"segmamba_sequence_gpu{args.gpu}_{timestamp}"
    config_dir = sequence_dir / "configs"
    log_dir = sequence_dir / "logs"
    frozen_experiment = config_dir / experiment_source.name
    frozen_models = tuple(
        config_dir / f"{index:02d}_{model_source.name}"
        for index, model_source in enumerate(DEFAULT_MODELS, start=1)
    )

    commands = tuple(training_command(frozen_experiment, model_path) for model_path in frozen_models)
    if args.dry_run:
        print(f"Trainer device: cuda:{args.gpu}")
        print(f"Frozen configs would be written to: {config_dir}")
        for index, (model_source, command) in enumerate(zip(DEFAULT_MODELS, commands), start=1):
            print(f"{index}. {model_source}: {' '.join(command)}")
        return 0

    experiment = load_toml(experiment_source)
    trainer = dict(experiment.get("trainer", {}))
    trainer["device"] = f"cuda:{args.gpu}"
    if args.epochs is not None:
        trainer["epochs"] = args.epochs
    if args.patience is not None:
        trainer["patience"] = args.patience
    experiment["trainer"] = trainer

    config_dir.mkdir(parents=True, exist_ok=False)
    write_toml(experiment, frozen_experiment)
    for model_source, frozen_model in zip(DEFAULT_MODELS, frozen_models):
        shutil.copy2(model_source, frozen_model)

    print(f"Frozen configs written to: {config_dir}")
    for model_source, command in zip(DEFAULT_MODELS, commands):
        run_training(
            command,
            device=f"cuda:{args.gpu}",
            log_path=log_dir / f"{model_source.stem}.log",
        )

    print(f"\nBoth SegMamba training runs completed. Sequence artifacts: {sequence_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
