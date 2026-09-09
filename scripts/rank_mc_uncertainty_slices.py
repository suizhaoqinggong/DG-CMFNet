#!/usr/bin/env python3
"""Rank axial slices for qualitative Baseline-vs-Ours comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

REGIONS = {
    "WT": (1, 2, 3),
    "TC": (1, 3),
    "ET": (3,),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank axial slices by segmentation improvement.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--ours-label", default="ours")
    parser.add_argument("--min-gt-voxels", type=int, default=100)
    parser.add_argument("--top", type=int, default=15)
    return parser.parse_args()


def dice(labels_a: np.ndarray, labels_b: np.ndarray, classes: tuple[int, ...]) -> float:
    mask_a = np.isin(labels_a, classes)
    mask_b = np.isin(labels_b, classes)
    denominator = int(mask_a.sum() + mask_b.sum())
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(mask_a, mask_b).sum() / denominator)


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    with np.load(input_dir / "cases" / f"{args.case}.npz") as case_data:
        target = case_data["target"].astype(np.uint8)
    with np.load(input_dir / "methods" / args.baseline_label / f"{args.case}.npz") as baseline_data:
        baseline = baseline_data["pred"].astype(np.uint8)
    with np.load(input_dir / "methods" / args.ours_label / f"{args.case}.npz") as ours_data:
        ours = ours_data["pred"].astype(np.uint8)

    if target.shape != baseline.shape or target.shape != ours.shape:
        raise ValueError("Target and prediction shapes differ")

    rows: list[dict[str, float | int]] = []
    # Framework model order is [W, D, H]; axial z is dimension 1.
    for axial_index in range(target.shape[1]):
        gt_slice = target[:, axial_index, :]
        gt_voxels = int(np.count_nonzero(gt_slice))
        if gt_voxels < int(args.min_gt_voxels):
            continue
        baseline_slice = baseline[:, axial_index, :]
        ours_slice = ours[:, axial_index, :]
        baseline_dice = np.mean([dice(baseline_slice, gt_slice, classes) for classes in REGIONS.values()])
        ours_dice = np.mean([dice(ours_slice, gt_slice, classes) for classes in REGIONS.values()])
        baseline_errors = int(np.count_nonzero(baseline_slice != gt_slice))
        ours_errors = int(np.count_nonzero(ours_slice != gt_slice))
        rows.append(
            {
                "z": axial_index,
                "gt_voxels": gt_voxels,
                "baseline_dice": float(baseline_dice),
                "ours_dice": float(ours_dice),
                "delta_dice": float(ours_dice - baseline_dice),
                "baseline_errors": baseline_errors,
                "ours_errors": ours_errors,
                "error_reduction": baseline_errors - ours_errors,
            }
        )

    rows.sort(key=lambda row: (float(row["delta_dice"]), int(row["error_reduction"])), reverse=True)
    print("rank,z,gt_voxels,baseline_dice,ours_dice,delta_dice,baseline_errors,ours_errors,error_reduction")
    for rank, row in enumerate(rows[: int(args.top)], start=1):
        print(
            f"{rank},{row['z']},{row['gt_voxels']},"
            f"{float(row['baseline_dice']):.6f},{float(row['ours_dice']):.6f},"
            f"{float(row['delta_dice']):+.6f},{row['baseline_errors']},{row['ours_errors']},"
            f"{row['error_reduction']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
