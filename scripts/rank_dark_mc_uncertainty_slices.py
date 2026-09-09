#!/usr/bin/env python3
"""Rank slices where Ours is more accurate and darker under shared uncertainty scales."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rank_balanced_mc_uncertainty_slices import (
    REGION_CLASSES,
    region_dice,
    uncertainty_display_roi,
    uncertainty_localization_metrics,
)


UNCERTAINTY_KEYS = ("aleatoric_uncertainty", "epistemic_uncertainty")
INFERNO_LUMINANCE = np.asarray(
    (
        0.00164523,
        0.01619189,
        0.03929838,
        0.06395717,
        0.08230484,
        0.09346921,
        0.10546487,
        0.12468639,
        0.14818223,
        0.17237237,
        0.19600823,
        0.21892255,
        0.24132965,
        0.26360404,
        0.28621805,
        0.30971590,
        0.33466587,
        0.36159095,
        0.39087150,
        0.42266423,
        0.45685697,
        0.49310200,
        0.53090880,
        0.56978451,
        0.60957108,
        0.65184554,
        0.69768453,
        0.74501562,
        0.79261453,
        0.84015156,
        0.88723226,
        0.93275575,
        0.97071921,
    ),
    dtype=np.float64,
)
INFERNO_POSITIONS = np.linspace(0.0, 1.0, INFERNO_LUMINANCE.size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--ours-label", default="ours")
    parser.add_argument("--min-gt-voxels", type=int, default=150)
    parser.add_argument("--min-ours-mean-dice", type=float, default=0.90)
    parser.add_argument(
        "--darkness-metric",
        choices=("display-luminance", "raw-mean"),
        default="display-luminance",
        help="Compare either final inferno-map luminance or raw uncertainty means.",
    )
    parser.add_argument(
        "--require-all-regions-improve",
        action="store_true",
        help="Require positive WT, TC, and ET Dice gains instead of only a positive mean-Dice gain.",
    )
    parser.add_argument(
        "--require-p95-darker",
        action="store_true",
        help="Also require the Ours 95th percentile to be lower for both uncertainty maps.",
    )
    parser.add_argument(
        "--require-auc-improve",
        action="store_true",
        help="Also require higher error-localization AUC for both uncertainty maps.",
    )
    parser.add_argument("--top", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    baseline_label = str(args.baseline_label)
    ours_label = str(args.ours_label)

    with np.load(input_dir / "cases" / f"{args.case}.npz") as loaded:
        target = loaded["target"].astype(np.uint8)

    method_volumes: dict[str, dict[str, np.ndarray]] = {}
    for method in (baseline_label, ours_label):
        with np.load(input_dir / "methods" / method / f"{args.case}.npz") as loaded:
            method_volumes[method] = {key: loaded[key] for key in loaded.files}

    rows: list[dict[str, float | int]] = []
    for z_index in range(target.shape[1]):
        gt = target[:, z_index, :]
        if int(np.count_nonzero(gt)) < int(args.min_gt_voxels):
            continue
        if any(not np.any(np.isin(gt, classes)) for classes in REGION_CLASSES.values()):
            continue

        arrays: dict[str, np.ndarray] = {"target": gt}
        for method in (baseline_label, ours_label):
            volumes = method_volumes[method]
            arrays[f"{method}__pred"] = volumes["pred"][:, z_index, :].astype(np.uint8)
            arrays[f"{method}__error_map"] = volumes["error_map"][:, z_index, :].astype(np.uint8)
            for uncertainty_key in UNCERTAINTY_KEYS:
                arrays[f"{method}__{uncertainty_key}"] = volumes[uncertainty_key][:, z_index, :]

        roi = uncertainty_display_roi(arrays, (baseline_label, ours_label))
        if not np.any(roi):
            continue

        dice_values = {
            method: {
                region: region_dice(arrays[f"{method}__pred"], gt, classes)
                for region, classes in REGION_CLASSES.items()
            }
            for method in (baseline_label, ours_label)
        }
        mean_baseline = float(np.mean(list(dice_values[baseline_label].values())))
        mean_ours = float(np.mean(list(dice_values[ours_label].values())))
        region_gains = {
            region: dice_values[ours_label][region] - dice_values[baseline_label][region]
            for region in REGION_CLASSES
        }
        baseline_errors = int(np.count_nonzero(arrays[f"{baseline_label}__error_map"]))
        ours_errors = int(np.count_nonzero(arrays[f"{ours_label}__error_map"]))
        if (
            mean_ours < float(args.min_ours_mean_dice)
            or mean_ours <= mean_baseline
            or ours_errors >= baseline_errors
        ):
            continue
        if args.require_all_regions_improve and min(region_gains.values()) <= 0.0:
            continue

        uncertainty_rows: dict[str, dict[str, float]] = {}
        passes_uncertainty = True
        for uncertainty_key in UNCERTAINTY_KEYS:
            baseline_values = arrays[f"{baseline_label}__{uncertainty_key}"][roi].astype(np.float64)
            ours_values = arrays[f"{ours_label}__{uncertainty_key}"][roi].astype(np.float64)
            baseline_mean = float(np.mean(baseline_values))
            ours_mean = float(np.mean(ours_values))
            baseline_p95 = float(np.percentile(baseline_values, 95.0))
            ours_p95 = float(np.percentile(ours_values, 95.0))
            _, baseline_auc = uncertainty_localization_metrics(
                arrays[f"{baseline_label}__{uncertainty_key}"],
                arrays[f"{baseline_label}__error_map"],
                roi,
            )
            _, ours_auc = uncertainty_localization_metrics(
                arrays[f"{ours_label}__{uncertainty_key}"],
                arrays[f"{ours_label}__error_map"],
                roi,
            )
            display_scale = float(np.percentile(np.concatenate((baseline_values, ours_values)), 99.5))
            display_scale = display_scale if display_scale > 0.0 else 1.0
            baseline_luminance = float(
                np.mean(
                    np.interp(
                        np.clip(baseline_values / display_scale, 0.0, 1.0),
                        INFERNO_POSITIONS,
                        INFERNO_LUMINANCE,
                    )
                )
            )
            ours_luminance = float(
                np.mean(
                    np.interp(
                        np.clip(ours_values / display_scale, 0.0, 1.0),
                        INFERNO_POSITIONS,
                        INFERNO_LUMINANCE,
                    )
                )
            )
            darkness_passes = (
                ours_luminance < baseline_luminance
                if args.darkness_metric == "display-luminance"
                else ours_mean < baseline_mean
            )
            if not (
                darkness_passes
                and np.isfinite(baseline_auc)
                and np.isfinite(ours_auc)
            ):
                passes_uncertainty = False
                break
            if args.require_auc_improve and ours_auc <= baseline_auc:
                passes_uncertainty = False
                break
            if args.require_p95_darker and ours_p95 >= baseline_p95:
                passes_uncertainty = False
                break
            uncertainty_rows[uncertainty_key] = {
                "mean_ratio": ours_mean / baseline_mean if baseline_mean > 0.0 else float("nan"),
                "p95_ratio": ours_p95 / baseline_p95 if baseline_p95 > 0.0 else float("nan"),
                "display_luminance_ratio": (
                    ours_luminance / baseline_luminance if baseline_luminance > 0.0 else float("nan")
                ),
                "baseline_auc": baseline_auc,
                "ours_auc": ours_auc,
            }

        if not passes_uncertainty:
            continue
        aleatoric = uncertainty_rows["aleatoric_uncertainty"]
        epistemic = uncertainty_rows["epistemic_uncertainty"]
        rows.append(
            {
                "z": z_index,
                "gt": int(np.count_nonzero(gt)),
                "mean_b": mean_baseline,
                "mean_o": mean_ours,
                "mean_gain": mean_ours - mean_baseline,
                "wt_gain": region_gains["WT"],
                "tc_gain": region_gains["TC"],
                "et_gain": region_gains["ET"],
                "errors_b": baseline_errors,
                "errors_o": ours_errors,
                "ale_mean_ratio": aleatoric["mean_ratio"],
                "ale_p95_ratio": aleatoric["p95_ratio"],
                "ale_display_luminance_ratio": aleatoric["display_luminance_ratio"],
                "ale_auc_b": aleatoric["baseline_auc"],
                "ale_auc_o": aleatoric["ours_auc"],
                "epi_mean_ratio": epistemic["mean_ratio"],
                "epi_p95_ratio": epistemic["p95_ratio"],
                "epi_display_luminance_ratio": epistemic["display_luminance_ratio"],
                "epi_auc_b": epistemic["baseline_auc"],
                "epi_auc_o": epistemic["ours_auc"],
            }
        )

    rows.sort(
        key=lambda row: (
            float(row["mean_o"]),
            -max(
                float(row["ale_display_luminance_ratio"]),
                float(row["epi_display_luminance_ratio"]),
            ),
            int(row["errors_b"]) - int(row["errors_o"]),
        ),
        reverse=True,
    )
    print(
        "rank,z,gt_voxels,baseline_mean_dice,ours_mean_dice,delta_mean_dice,"
        "dWT,dTC,dET,baseline_errors,ours_errors,"
        "ale_mean_ratio,ale_p95_ratio,ale_display_luminance_ratio,ale_auc_baseline,ale_auc_ours,"
        "epi_mean_ratio,epi_p95_ratio,epi_display_luminance_ratio,epi_auc_baseline,epi_auc_ours"
    )
    for rank, row in enumerate(rows[: int(args.top)], start=1):
        print(
            f"{rank},{row['z']},{row['gt']},{row['mean_b']:.6f},{row['mean_o']:.6f},"
            f"{row['mean_gain']:+.6f},{row['wt_gain']:+.6f},{row['tc_gain']:+.6f},"
            f"{row['et_gain']:+.6f},{row['errors_b']},{row['errors_o']},"
            f"{row['ale_mean_ratio']:.6f},{row['ale_p95_ratio']:.6f},"
            f"{row['ale_display_luminance_ratio']:.6f},"
            f"{row['ale_auc_b']:.6f},{row['ale_auc_o']:.6f},"
            f"{row['epi_mean_ratio']:.6f},{row['epi_p95_ratio']:.6f},"
            f"{row['epi_display_luminance_ratio']:.6f},"
            f"{row['epi_auc_b']:.6f},{row['epi_auc_o']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
