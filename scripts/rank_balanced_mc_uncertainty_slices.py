#!/usr/bin/env python3
"""Rank slices where Ours improves segmentation and uncertainty localization."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.stats import rankdata

REGION_CLASSES = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}


def region_dice(prediction: np.ndarray, target: np.ndarray, classes: tuple[int, ...]) -> float:
    pred_mask = np.isin(prediction, classes)
    target_mask = np.isin(target, classes)
    denominator = int(pred_mask.sum() + target_mask.sum())
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred_mask, target_mask).sum() / denominator)


def uncertainty_display_roi(arrays: dict[str, np.ndarray], method_labels: tuple[str, str]) -> np.ndarray:
    foreground_union = arrays["target"] > 0
    for method_label in method_labels:
        foreground_union |= arrays[f"{method_label}__pred"] > 0
    return binary_dilation(foreground_union, iterations=5)


def uncertainty_localization_metrics(
    uncertainty: np.ndarray,
    error_map: np.ndarray,
    roi: np.ndarray,
) -> tuple[float, float]:
    error_mask = (error_map > 0) & roi
    correct_mask = (error_map == 0) & roi
    error_mean = float(uncertainty[error_mask].mean()) if np.any(error_mask) else float("nan")
    correct_mean = float(uncertainty[correct_mask].mean()) if np.any(correct_mask) else float("nan")
    ratio = error_mean / correct_mean if np.isfinite(correct_mean) and correct_mean > 0 else float("nan")
    labels = error_mask[roi]
    scores = uncertainty[roi].astype(np.float64)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        auc = float("nan")
    else:
        ranks = rankdata(scores, method="average")
        auc = float((ranks[labels].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))
    return float(ratio), auc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank strictly balanced Baseline-vs-Ours slices.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--ours-label", default="ours")
    parser.add_argument("--min-gt-voxels", type=int, default=150)
    parser.add_argument("--top", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    with np.load(input_dir / "cases" / f"{args.case}.npz") as loaded:
        target = loaded["target"].astype(np.uint8)
    method_volumes: dict[str, dict[str, np.ndarray]] = {}
    for method in (args.baseline_label, args.ours_label):
        with np.load(input_dir / "methods" / method / f"{args.case}.npz") as loaded:
            method_volumes[method] = {key: loaded[key] for key in loaded.files}

    rows: list[dict[str, float | int | bool]] = []
    for z_index in range(target.shape[1]):
        gt = target[:, z_index, :]
        gt_voxels = int(np.count_nonzero(gt))
        if gt_voxels < int(args.min_gt_voxels):
            continue
        arrays: dict[str, np.ndarray] = {"target": gt}
        for method in (args.baseline_label, args.ours_label):
            volumes = method_volumes[method]
            arrays[f"{method}__pred"] = volumes["pred"][:, z_index, :].astype(np.uint8)
            arrays[f"{method}__error_map"] = volumes["error_map"][:, z_index, :].astype(np.uint8)
            for uncertainty_key in ("aleatoric_uncertainty", "epistemic_uncertainty"):
                arrays[f"{method}__{uncertainty_key}"] = volumes[uncertainty_key][:, z_index, :]
        roi = uncertainty_display_roi(arrays, (args.baseline_label, args.ours_label))

        dice_values: dict[str, dict[str, float]] = {}
        uncertainty_values: dict[str, dict[str, tuple[float, float]]] = {}
        error_counts: dict[str, int] = {}
        for method in (args.baseline_label, args.ours_label):
            prediction = arrays[f"{method}__pred"]
            dice_values[method] = {
                region: region_dice(prediction, gt, classes)
                for region, classes in REGION_CLASSES.items()
            }
            error_map = arrays[f"{method}__error_map"]
            error_counts[method] = int(np.count_nonzero(error_map))
            uncertainty_values[method] = {
                key: uncertainty_localization_metrics(arrays[f"{method}__{key}"], error_map, roi)
                for key in ("aleatoric_uncertainty", "epistemic_uncertainty")
            }

        region_gains = {
            region: dice_values[args.ours_label][region] - dice_values[args.baseline_label][region]
            for region in REGION_CLASSES
        }
        uncertainty_gains = {
            key: (
                uncertainty_values[args.ours_label][key][0] - uncertainty_values[args.baseline_label][key][0],
                uncertainty_values[args.ours_label][key][1] - uncertainty_values[args.baseline_label][key][1],
            )
            for key in ("aleatoric_uncertainty", "epistemic_uncertainty")
        }
        balanced = (
            min(region_gains.values()) > 0
            and error_counts[args.ours_label] < error_counts[args.baseline_label]
            and all(ratio_gain > 0 and auc_gain > 0 for ratio_gain, auc_gain in uncertainty_gains.values())
        )
        mean_baseline = float(np.mean(list(dice_values[args.baseline_label].values())))
        mean_ours = float(np.mean(list(dice_values[args.ours_label].values())))
        rows.append(
            {
                "z": z_index,
                "gt": gt_voxels,
                "balanced": balanced,
                "mean_b": mean_baseline,
                "mean_o": mean_ours,
                "mean_gain": mean_ours - mean_baseline,
                "min_region_gain": min(region_gains.values()),
                "errors_b": error_counts[args.baseline_label],
                "errors_o": error_counts[args.ours_label],
                "wt_gain": region_gains["WT"],
                "tc_gain": region_gains["TC"],
                "et_gain": region_gains["ET"],
                "ale_ratio_gain": uncertainty_gains["aleatoric_uncertainty"][0],
                "ale_auc_gain": uncertainty_gains["aleatoric_uncertainty"][1],
                "epi_ratio_gain": uncertainty_gains["epistemic_uncertainty"][0],
                "epi_auc_gain": uncertainty_gains["epistemic_uncertainty"][1],
            }
        )

    rows = [row for row in rows if bool(row["balanced"])]
    rows.sort(
        key=lambda row: (
            float(row["mean_o"]),
            float(row["mean_gain"]),
            float(row["min_region_gain"]),
            int(row["errors_b"]) - int(row["errors_o"]),
        ),
        reverse=True,
    )
    print(
        "rank,z,gt_voxels,baseline_mean_dice,ours_mean_dice,delta_mean_dice,"
        "dWT,dTC,dET,baseline_errors,ours_errors,dAleRatio,dAleAUC,dEpiRatio,dEpiAUC"
    )
    for rank, row in enumerate(rows[: int(args.top)], start=1):
        print(
            f"{rank},{row['z']},{row['gt']},{row['mean_b']:.6f},{row['mean_o']:.6f},"
            f"{row['mean_gain']:+.6f},{row['wt_gain']:+.6f},{row['tc_gain']:+.6f},"
            f"{row['et_gain']:+.6f},{row['errors_b']},{row['errors_o']},"
            f"{row['ale_ratio_gain']:+.6f},{row['ale_auc_gain']:+.6f},"
            f"{row['epi_ratio_gain']:+.6f},{row['epi_auc_gain']:+.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
