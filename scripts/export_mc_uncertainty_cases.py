#!/usr/bin/env python3
"""Export selected BraTS cases with MC-dropout uncertainty for multiple runs.

The standard full-volume validator walks an entire split.  This utility keeps
the same inference implementation and uncertainty definitions, but accepts an
explicit list of case IDs so qualitative comparison figures can be reproduced
without evaluating every preceding validation case.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for import_dir in (SRC_DIR, SCRIPTS_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from framework.core.device import resolve_device
from framework.registry.defaults import create_default_registries
from framework.registry.factories import build_component_bundle, load_toml
from validate_full_volume import (
    compute_region_metrics,
    count_active_mc_dropout_modules,
    load_preprocessed_case,
    mc_dropout_predict,
    set_dropout_probability,
)


def parse_method(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError("method must use LABEL=RUN_DIR")
    label, run_dir = spec.split("=", maxsplit=1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError("method label must not be empty")
    return label, Path(run_dir).expanduser().resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export selected full-volume MC-dropout predictions and uncertainty maps.",
    )
    parser.add_argument(
        "--method",
        action="append",
        type=parse_method,
        required=True,
        metavar="LABEL=RUN_DIR",
        help="Method label and run directory. Repeat for each model.",
    )
    parser.add_argument("--case", action="append", required=True, help="BraTS case ID. Repeat as needed.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--window-size", nargs=3, type=int, default=[128, 128, 128])
    parser.add_argument("--window-batch-size", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--mc-seed", type=int, default=37)
    parser.add_argument(
        "--mc-dropout-p",
        type=float,
        default=None,
        help="Optional inference-time override. By default use the trained dropout probability.",
    )
    return parser.parse_args()


def prediction_error_map(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    error = np.zeros_like(target, dtype=np.uint8)
    error[(pred > 0) & (target == 0)] = 1
    error[(pred == 0) & (target > 0)] = 2
    error[(pred > 0) & (target > 0) & (pred != target)] = 3
    return error


def uncertainty_error_summary(
    uncertainty: np.ndarray,
    error_map: np.ndarray,
    brain_mask: np.ndarray,
) -> dict[str, float]:
    error_mask = (error_map > 0) & brain_mask
    correct_mask = (error_map == 0) & brain_mask

    def mean_or_nan(mask: np.ndarray) -> float:
        return float(uncertainty[mask].mean()) if np.any(mask) else float("nan")

    error_mean = mean_or_nan(error_mask)
    correct_mean = mean_or_nan(correct_mask)
    ratio = error_mean / correct_mean if np.isfinite(correct_mean) and correct_mean > 0 else float("nan")
    return {
        "error_mean": error_mean,
        "correct_mean": correct_mean,
        "error_to_correct_ratio": float(ratio),
    }


def as_numpy(array: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def save_case_input(
    output_dir: Path,
    case_id: str,
    volume: torch.Tensor,
    target: torch.Tensor | np.ndarray,
    spacing: tuple[float, float, float],
) -> None:
    case_dir = output_dir / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    path = case_dir / f"{case_id}.npz"
    flair = volume[3].detach().cpu().numpy().astype(np.float32)
    target_array = as_numpy(target).astype(np.uint8)
    brain_mask = np.any(np.abs(volume.detach().cpu().numpy()) > 1e-8, axis=0)

    if path.exists():
        with np.load(path) as saved:
            saved_target = saved["target"]
        if saved_target.shape != target_array.shape or not np.array_equal(saved_target, target_array):
            raise ValueError(f"Case input mismatch across methods: {case_id}")
        return

    np.savez_compressed(
        path,
        flair=flair,
        target=target_array,
        brain_mask=brain_mask.astype(np.uint8),
        spacing_dhw=np.asarray(spacing, dtype=np.float32),
    )


def main() -> int:
    args = parse_args()
    if args.mc_samples <= 1:
        raise ValueError("--mc-samples must be greater than 1 for uncertainty decomposition")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    manifest: dict[str, Any] = {
        "definitions": {
            "aleatoric_uncertainty": "mean categorical entropy across MC-dropout predictions",
            "epistemic_uncertainty": "mean class-probability variance across MC-dropout predictions",
            "error_map": {"0": "correct", "1": "false positive", "2": "false negative", "3": "misclassification"},
        },
        "mc_samples": int(args.mc_samples),
        "mc_seed": int(args.mc_seed),
        "mc_dropout_p_override": args.mc_dropout_p,
        "window_size": list(args.window_size),
        "window_batch_size": int(args.window_batch_size),
        "overlap": float(args.overlap),
        "amp": bool(args.amp),
        "device": str(device),
        "cases": list(args.case),
        "methods": [],
    }

    for method_label, run_dir in args.method:
        print(f"Loading {method_label}: {run_dir}", flush=True)
        config = load_toml(run_dir / "experiment.snapshot.toml")
        bundle = build_component_bundle(config, create_default_registries())
        checkpoint_path = run_dir / "checkpoints" / "best.pt"
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        bundle.model.load_state_dict(payload["state_dict"])
        if args.mc_dropout_p is not None:
            set_dropout_probability(bundle.model, float(args.mc_dropout_p))
        active_dropout_modules = count_active_mc_dropout_modules(bundle.model)
        if active_dropout_modules == 0:
            raise RuntimeError(f"{method_label} has no active stochastic modules")
        bundle.model.to(device)

        data_cfg = config.get("data", {})
        preprocessed_dir = Path(data_cfg.get("preprocessed_dir") or data_cfg["root_dir"])
        data_format = str(data_cfg.get("data_format", "npz")).lower()
        num_classes = int(config.get("model", {}).get("num_classes", len(config["experiment"]["class_names"])))
        method_dir = output_dir / "methods" / method_label
        method_dir.mkdir(parents=True, exist_ok=True)
        method_record: dict[str, Any] = {
            "label": method_label,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": payload.get("epoch"),
            "active_dropout_modules": active_dropout_modules,
            "cases": [],
        }

        for case_index, case_id in enumerate(args.case, start=1):
            print(f"[{method_label} {case_index}/{len(args.case)}] {case_id}", flush=True)
            volume, target, spacing = load_preprocessed_case(preprocessed_dir, case_id, data_format=data_format)
            save_case_input(output_dir, case_id, volume, target, spacing)
            result = mc_dropout_predict(
                bundle.model,
                volume,
                device=device,
                num_classes=num_classes,
                window_size=tuple(args.window_size),
                overlap=float(args.overlap),
                amp=bool(args.amp),
                mc_samples=int(args.mc_samples),
                mc_seed=int(args.mc_seed),
                window_batch_size=int(args.window_batch_size),
            )

            pred = result.pred.detach().cpu().numpy().astype(np.uint8)
            target_array = as_numpy(target).astype(np.uint8)
            error_map = prediction_error_map(pred, target_array)
            aleatoric = result.aleatoric_uncertainty.detach().cpu().numpy().astype(np.float32)
            epistemic = result.epistemic_uncertainty.detach().cpu().numpy().astype(np.float32)
            brain_mask = np.any(np.abs(volume.detach().cpu().numpy()) > 1e-8, axis=0)
            metrics = compute_region_metrics(result.pred, target, spacing=spacing)
            case_record = {
                "case_id": case_id,
                "metrics": metrics,
                "aleatoric": uncertainty_error_summary(aleatoric, error_map, brain_mask),
                "epistemic": uncertainty_error_summary(epistemic, error_map, brain_mask),
                "error_voxels": int(np.count_nonzero(error_map)),
            }
            np.savez_compressed(
                method_dir / f"{case_id}.npz",
                pred=pred,
                error_map=error_map,
                aleatoric_uncertainty=aleatoric,
                epistemic_uncertainty=epistemic,
            )
            method_record["cases"].append(case_record)
            print(
                f"  mean_dice={metrics['mean_dice']:.4f} "
                f"u_ale_error/correct={case_record['aleatoric']['error_to_correct_ratio']:.2f} "
                f"u_epi_error/correct={case_record['epistemic']['error_to_correct_ratio']:.2f}",
                flush=True,
            )

        manifest["methods"].append(method_record)
        bundle.model.to("cpu")
        del bundle, payload
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=True))
    print(f"Saved MC comparison inputs to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
