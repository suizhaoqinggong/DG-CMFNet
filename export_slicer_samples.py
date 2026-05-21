#!/usr/bin/env python3
"""Export selected DG-CMFNet BraTS cases as NIfTI files for 3D Slicer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/home/cjh/DG-CMFNet")
    parser.add_argument("--run-dir", default="runs/brats-segmentation_dgcmfnet_20260518_162448")
    parser.add_argument("--output-dir", default="slicer_samples")
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--mc-samples", type=int, default=5)
    parser.add_argument("--mc-seed", type=int, default=37)
    parser.add_argument("--window-batch-size", type=int, default=4)
    parser.add_argument("--case", action="append", required=True)
    return parser.parse_args()


def save_nifti(path: Path, array_dhw: np.ndarray, spacing_dhw: tuple[float, float, float]) -> None:
    """Save a [D, H, W] array as NIfTI [H, W, D] for easier axial viewing."""
    array_hwd = np.transpose(array_dhw, (1, 2, 0))
    affine = np.diag([spacing_dhw[1], spacing_dhw[2], spacing_dhw[0], 1.0]).astype(np.float32)
    img = nib.Nifti1Image(array_hwd, affine)
    nib.save(img, str(path))


def write_color_tables(output_dir: Path) -> None:
    (output_dir / "brats_labels.ctbl").write_text(
        "\n".join(
            [
                "# Slicer color table for BraTS labels",
                "0 Background 0 0 0 0",
                "1 NCR_NET 255 0 0 255",
                "2 Edema 102 255 0 255",
                "3 Enhancing 255 255 0 255",
                "",
            ]
        )
    )
    (output_dir / "error_map.ctbl").write_text(
        "\n".join(
            [
                "# Slicer color table for prediction error labels",
                "0 Correct 0 0 0 0",
                "1 False_Positive 0 255 255 255",
                "2 False_Negative 255 0 255 255",
                "3 Misclassification 245 235 215 255",
                "",
            ]
        )
    )


def main() -> int:
    args = parse_args()
    repo = Path(args.repo).resolve()
    run_dir = (repo / args.run_dir).resolve()
    output_dir = (repo / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_color_tables(output_dir)

    sys.path.insert(0, str(repo / "src"))
    sys.path.insert(0, str(repo / "scripts"))

    from framework.core.device import resolve_device
    from framework.registry.defaults import create_default_registries
    from framework.registry.factories import build_component_bundle, load_toml
    from validate_full_volume import (
        compute_region_metrics,
        load_preprocessed_case,
        mc_dropout_predict,
        set_dropout_probability,
    )

    config = load_toml(run_dir / "experiment.snapshot.toml")
    bundle = build_component_bundle(config, create_default_registries())
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    bundle.model.load_state_dict(payload["state_dict"])

    # Keep MC dropout active even if the checkpoint has low dropout probabilities.
    set_dropout_probability(bundle.model, 0.1)

    device = resolve_device(args.device)
    bundle.model.to(device)
    data_cfg = config["data"]
    preprocessed_dir = Path(data_cfg.get("preprocessed_dir") or data_cfg["root_dir"])
    num_classes = int(config.get("model", {}).get("num_classes", len(config["experiment"]["class_names"])))
    window_size = tuple(int(v) for v in config.get("data", {}).get("crop_size", [128, 128, 128]))

    exported: list[dict[str, object]] = []
    for case_id in args.case:
        print(f"Exporting {case_id}", flush=True)
        case_out = output_dir / case_id
        case_out.mkdir(parents=True, exist_ok=True)

        npz_path = preprocessed_dir / f"{case_id}.npz"
        with np.load(npz_path) as data:
            flair = data["flair"].astype(np.float32)
            gt = data["seg"].astype(np.uint8)
            spacing_raw = data["target_spacing"].astype(np.float32) if "target_spacing" in data else np.ones(3, dtype=np.float32)

        spacing_dhw = (float(spacing_raw[0]), float(spacing_raw[1]), float(spacing_raw[2]))
        volume, target_model_order, spacing_model_order = load_preprocessed_case(preprocessed_dir, case_id)
        mc = mc_dropout_predict(
            bundle.model,
            volume,
            device=device,
            num_classes=num_classes,
            window_size=window_size,
            overlap=0.5,
            amp=False,
            mc_samples=args.mc_samples,
            mc_seed=args.mc_seed,
            window_batch_size=args.window_batch_size,
        )

        pred = np.transpose(mc.pred.detach().cpu().numpy().astype(np.uint8), (1, 2, 0))
        entropy = np.transpose(mc.predictive_entropy.detach().cpu().numpy().astype(np.float32), (1, 2, 0))
        variance = np.transpose(mc.probability_variance.detach().cpu().numpy().astype(np.float32), (1, 2, 0))

        error = np.zeros_like(gt, dtype=np.uint8)
        fp = (pred > 0) & (gt == 0)
        fn = (pred == 0) & (gt > 0)
        mis = (pred > 0) & (gt > 0) & (pred != gt)
        error[fp] = 1
        error[fn] = 2
        error[mis] = 3

        save_nifti(case_out / "flair.nii.gz", flair, spacing_dhw)
        save_nifti(case_out / "gt.nii.gz", gt, spacing_dhw)
        save_nifti(case_out / "dgcmfnet_pred.nii.gz", pred, spacing_dhw)
        save_nifti(case_out / "error_map.nii.gz", error, spacing_dhw)
        save_nifti(case_out / "predictive_entropy.nii.gz", entropy, spacing_dhw)
        save_nifti(case_out / "mc_probability_variance.nii.gz", variance, spacing_dhw)

        metrics = compute_region_metrics(mc.pred, target_model_order, spacing=spacing_model_order)
        metadata = {
            "case_id": case_id,
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": payload.get("epoch"),
            "mc_samples": args.mc_samples,
            "mc_seed": args.mc_seed,
            "dropout_p_override": 0.1,
            "spacing_dhw": spacing_dhw,
            "shape_dhw": list(gt.shape),
            "metrics": metrics,
            "files": [
                "flair.nii.gz",
                "gt.nii.gz",
                "dgcmfnet_pred.nii.gz",
                "error_map.nii.gz",
                "predictive_entropy.nii.gz",
                "mc_probability_variance.nii.gz",
            ],
        }
        (case_out / "metadata.json").write_text(json.dumps(metadata, indent=2))
        exported.append(metadata)

    (output_dir / "README.md").write_text(
        "\n".join(
            [
                "# DG-CMFNet Slicer samples",
                "",
                "Load `flair.nii.gz` as the base volume, then overlay `gt.nii.gz`, `dgcmfnet_pred.nii.gz`, or `error_map.nii.gz` as label maps.",
                "",
                "BraTS label ids: 1=NCR/NET, 2=Edema, 3=Enhancing.",
                "Error map ids: 1=False Positive, 2=False Negative, 3=Misclassification.",
                "",
                "`predictive_entropy.nii.gz` is total predictive uncertainty. `mc_probability_variance.nii.gz` is an MC-dropout variability proxy, not a strict aleatoric/epistemic decomposition.",
                "",
                f"Exported cases: {', '.join(args.case)}",
                f"MC samples: {args.mc_samples}; MC seed: {args.mc_seed}; dropout p override: 0.1",
                "",
            ]
        )
    )
    print(json.dumps({"output_dir": str(output_dir), "cases": [m["case_id"] for m in exported]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
