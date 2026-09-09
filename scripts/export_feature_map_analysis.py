#!/usr/bin/env python3
"""Export comparable penultimate decoder feature maps for manuscript analysis.

The script captures the input of ``model.decoder.out_conv``, i.e. the final
decoder representation immediately before the 1x1x1 classification layer in
baseline_V2 and DG-CMFNet V2.  A forward *pre*-hook is used so frequency
guidance applied after the last upsampling block is included.
The captured tensor has shape [B, C, D, H, W].  Two deterministic summaries
are exported.  The first is channel-wise root-mean-square feature energy

    A(v) = sqrt(mean_c(F_c(v)^2)).

The second is a foreground class-activation margin obtained with the learned
weights of the final 1x1x1 classifier:

    M(v) = max_{c in foreground} z_c(v) - z_background(v).

This is a 3D class activation map (CAM): it uses the penultimate features and
the trained classifier, does not select a visually convenient feature channel,
and does not use the ground truth to generate the heatmap.  Ground truth is
used only for retrospective localization metrics.  Display normalization is
reserved for the companion plotting script.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from framework.core.device import move_batch_to_device, resolve_device  # noqa: E402
from framework.registry.defaults import create_default_registries  # noqa: E402
from framework.registry.factories import build_component_bundle, load_toml  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Short method label used in output files")
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run containing snapshot and best checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--case", action="append", dest="cases", help="Case volume to save; metrics cover all cases")
    parser.add_argument(
        "--selected-only",
        action="store_true",
        help="Run inference only for the requested --case values instead of the full validation split",
    )
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args()


def to_zyx(array: np.ndarray) -> np.ndarray:
    """Return the adapter tensor in axial slice-first order ``[Z, X, Y]``.

    BraTS NIfTI arrays are loaded as ``[X, Y, Z]`` and the adapter permutes
    them to ``[Z, X, Y]`` before batching.  No additional transpose is needed
    for an axial image plate.
    """
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D array, got {array.shape}")
    return np.ascontiguousarray(array)


def rank_auc(scores: np.ndarray, target: np.ndarray) -> float:
    """Compute binary ROC-AUC with midranks, without an sklearn dependency."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    target = np.asarray(target, dtype=bool).ravel()
    positive = int(target.sum())
    negative = int((~target).sum())
    if positive == 0 or negative == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_target = target[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    ends = np.r_[starts[1:], scores.size]
    positive_counts = np.add.reduceat(sorted_target.astype(np.int64), starts)
    midranks = 0.5 * ((starts + 1) + ends)
    positive_rank_sum = float(np.sum(midranks * positive_counts))
    return float((positive_rank_sum - positive * (positive + 1) / 2) / (positive * negative))


def region_dice(target: np.ndarray, prediction: np.ndarray) -> float:
    target = target > 0
    prediction = prediction > 0
    denominator = int(target.sum()) + int(prediction.sum())
    if denominator == 0:
        return float("nan")
    return float(2 * np.logical_and(target, prediction).sum() / denominator)


def top_volume_localization_dice(scores: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """Dice for the top-k CAM voxels, where k equals the target tumor volume."""
    target_values = np.asarray(target[mask], dtype=bool)
    score_values = np.asarray(scores[mask], dtype=np.float32)
    k = int(target_values.sum())
    if k == 0 or k > score_values.size:
        return float("nan")
    selected = np.argpartition(score_values, -k)[-k:]
    prediction = np.zeros(score_values.size, dtype=bool)
    prediction[selected] = True
    return float(2.0 * np.logical_and(prediction, target_values).sum() / (prediction.sum() + k))


def select_batch(batch: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "signal": batch["signal"][index : index + 1],
        "label": batch["label"][index : index + 1],
        "id": [batch["id"][index]],
        "meta": [batch["meta"][index]],
    }


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    method_dir = output_dir / args.label
    cases_dir = method_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    requested_cases = set(args.cases or [])
    if args.selected_only and not requested_cases:
        raise ValueError("--selected-only requires at least one --case")

    config = load_toml(run_dir / "experiment.snapshot.toml")
    bundle = build_component_bundle(config, create_default_registries())
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    bundle.model.load_state_dict(payload["state_dict"])
    device = resolve_device(args.device)
    bundle.model.to(device).eval()

    decoder = getattr(bundle.model, "decoder", None)
    feature_layer_name = next(
        (name for name in ("out_conv", "final_conv") if isinstance(getattr(decoder, name, None), torch.nn.Module)),
        None,
    )
    feature_layer = getattr(decoder, feature_layer_name, None) if feature_layer_name else None
    if not isinstance(feature_layer, torch.nn.Module):
        raise AttributeError("Expected a hookable decoder classification layer named out_conv or final_conv")

    captured: list[torch.Tensor] = []

    def capture_feature(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
            raise RuntimeError("Expected model.decoder.out_conv to receive one feature tensor")
        captured.append(inputs[0].detach())

    hook = feature_layer.register_forward_pre_hook(capture_feature)
    rows: list[dict[str, Any]] = []
    saved_cases: set[str] = set()
    try:
        with torch.inference_mode():
            for batch in bundle.val_loader:
                for batch_index, case_id_raw in enumerate(batch["id"]):
                    case_id = str(case_id_raw)
                    if args.selected_only and case_id not in requested_cases:
                        continue
                    sample = move_batch_to_device(select_batch(batch, batch_index), device)
                    captured.clear()
                    with torch.autocast(device_type=device.type, enabled=bool(args.amp)):
                        logits = bundle.model(sample)
                    if len(captured) != 1:
                        raise RuntimeError(f"Expected one feature capture for {case_id}, got {len(captured)}")

                    feature = captured[0].float()
                    activation = torch.sqrt(torch.mean(feature.square(), dim=1).clamp_min(1e-12))[0]
                    prediction = torch.argmax(logits, dim=1)[0]
                    signal = sample["signal"][0]
                    target = sample["label"][0]

                    feature_rms_np = activation.cpu().numpy().astype(np.float32)
                    logits_np = logits[0].float().cpu().numpy().astype(np.float32)
                    foreground_cam_np = np.max(logits_np[1:], axis=0) - logits_np[0]
                    foreground_evidence_np = 1.0 / (1.0 + np.exp(-np.clip(foreground_cam_np, -30.0, 30.0)))
                    prediction_np = prediction.cpu().numpy().astype(np.uint8)
                    target_np = target.cpu().numpy().astype(np.uint8)
                    signal_np = signal.cpu().numpy().astype(np.float32)
                    brain_mask = np.any(np.abs(signal_np) > 1e-6, axis=0)
                    tumor_mask = target_np > 0
                    non_tumor_brain = np.logical_and(brain_mask, ~tumor_mask)
                    tumor_mean = float(np.mean(foreground_evidence_np[tumor_mask]))
                    background_mean = float(np.mean(foreground_evidence_np[non_tumor_brain]))
                    contrast_ratio = tumor_mean / max(background_mean, 1e-12)
                    auc = rank_auc(foreground_cam_np[brain_mask], tumor_mask[brain_mask])
                    localization_dice = top_volume_localization_dice(
                        foreground_cam_np,
                        tumor_mask,
                        brain_mask,
                    )
                    dice_wt = region_dice(target_np, prediction_np)

                    rows.append(
                        {
                            "case_id": case_id,
                            "method": args.label,
                            "cam_auc_wt": auc,
                            "cam_top_volume_dice_wt": localization_dice,
                            "tumor_to_nontumor_cam_evidence_ratio": contrast_ratio,
                            "wt_dice": dice_wt,
                            "tumor_voxels": int(tumor_mask.sum()),
                            "brain_voxels": int(brain_mask.sum()),
                        }
                    )

                    if case_id in requested_cases:
                        np.savez_compressed(
                            cases_dir / f"{case_id}.npz",
                            flair=to_zyx(signal_np[3]),
                            target=to_zyx(target_np),
                            prediction=to_zyx(prediction_np),
                            brain_mask=to_zyx(brain_mask.astype(np.uint8)),
                            feature_rms=to_zyx(feature_rms_np),
                            foreground_cam=to_zyx(foreground_cam_np.astype(np.float32)),
                            foreground_evidence=to_zyx(foreground_evidence_np.astype(np.float32)),
                            feature_channels=np.int32(feature.shape[1]),
                        )
                        saved_cases.add(case_id)
                    print(
                        f"{args.label:10s} {case_id}: AUC={auc:.4f} "
                        f"contrast={contrast_ratio:.3f} WT-Dice={dice_wt:.4f}",
                        flush=True,
                    )
    finally:
        hook.remove()

    missing = requested_cases - saved_cases
    if missing:
        raise RuntimeError(f"Requested cases not found in validation split: {sorted(missing)}")

    metrics_path = method_dir / "feature_focus_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "method": args.label,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_metrics": payload.get("metrics"),
        "feature_layer": f"input to model.decoder.{feature_layer_name}",
        "feature_energy_definition": "sqrt(mean_c(F_c(v)^2))",
        "foreground_cam_definition": "max_{c=1..3}(z_c(v)) - z_background(v)",
        "feature_tensor_order": "B,C,Z,X,Y",
        "display_volume_order": "Z,X,Y",
        "saved_cases": sorted(saved_cases),
        "evaluated_cases": len(rows),
        "amp": bool(args.amp),
    }
    (method_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=True), encoding="utf-8")
    print(f"Saved {len(rows)} case metrics and {len(saved_cases)} feature volumes to {method_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
