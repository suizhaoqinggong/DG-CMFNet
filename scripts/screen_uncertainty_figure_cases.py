#!/usr/bin/env python3
"""Screen per-case results for defensible uncertainty-figure candidates."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


REGIONS = ("wt", "tc", "et")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-csv", type=Path, required=True)
    parser.add_argument("--ours-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--min-ours-mean-dice",
        type=float,
        default=0.88,
        help="Threshold used only for the near-GT display-candidate flag.",
    )
    return parser.parse_args()


def load_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.expanduser().resolve().open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {row["case_id"]: row for row in rows}


def as_float(row: dict[str, str], field: str) -> float:
    return float(row[field])


def screen_cases(
    baseline_rows: dict[str, dict[str, str]],
    ours_rows: dict[str, dict[str, str]],
    min_ours_mean_dice: float,
) -> list[dict[str, Any]]:
    baseline_cases = set(baseline_rows)
    ours_cases = set(ours_rows)
    if baseline_cases != ours_cases:
        missing_from_ours = sorted(baseline_cases - ours_cases)
        missing_from_baseline = sorted(ours_cases - baseline_cases)
        raise ValueError(
            f"Case mismatch: missing from Ours={missing_from_ours}, missing from Baseline={missing_from_baseline}"
        )

    screened: list[dict[str, Any]] = []
    for case_id in sorted(baseline_cases):
        baseline = baseline_rows[case_id]
        ours = ours_rows[case_id]
        dice_gains = {
            region: as_float(ours, f"{region}_dice") - as_float(baseline, f"{region}_dice")
            for region in REGIONS
        }
        mean_dice_gain = as_float(ours, "mean_dice") - as_float(baseline, "mean_dice")
        mean_hd95_reduction = as_float(baseline, "mean_hd95") - as_float(ours, "mean_hd95")
        all_region_dice_improve = min(dice_gains.values()) > 0.0
        mean_hd95_improves = mean_hd95_reduction > 0.0
        strict_volume_candidate = all_region_dice_improve and mean_hd95_improves
        near_gt_candidate = strict_volume_candidate and as_float(ours, "mean_dice") >= min_ours_mean_dice
        screened.append(
            {
                "case_id": case_id,
                "baseline_mean_dice": as_float(baseline, "mean_dice"),
                "ours_mean_dice": as_float(ours, "mean_dice"),
                "mean_dice_gain": mean_dice_gain,
                "baseline_mean_hd95": as_float(baseline, "mean_hd95"),
                "ours_mean_hd95": as_float(ours, "mean_hd95"),
                "mean_hd95_reduction": mean_hd95_reduction,
                "wt_dice_gain": dice_gains["wt"],
                "tc_dice_gain": dice_gains["tc"],
                "et_dice_gain": dice_gains["et"],
                "all_region_dice_improve": all_region_dice_improve,
                "mean_hd95_improves": mean_hd95_improves,
                "strict_volume_candidate": strict_volume_candidate,
                "near_gt_candidate": near_gt_candidate,
            }
        )

    screened.sort(
        key=lambda row: (
            bool(row["strict_volume_candidate"]),
            bool(row["near_gt_candidate"]),
            float(row["mean_dice_gain"]),
            float(row["mean_hd95_reduction"]),
        ),
        reverse=True,
    )
    for rank, row in enumerate(screened, start=1):
        row["screen_rank"] = rank
    return screened


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "screen_rank",
        "case_id",
        "baseline_mean_dice",
        "ours_mean_dice",
        "mean_dice_gain",
        "baseline_mean_hd95",
        "ours_mean_hd95",
        "mean_hd95_reduction",
        "wt_dice_gain",
        "tc_dice_gain",
        "et_dice_gain",
        "all_region_dice_improve",
        "mean_hd95_improves",
        "strict_volume_candidate",
        "near_gt_candidate",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    rows = screen_cases(
        load_rows(args.baseline_csv),
        load_rows(args.ours_csv),
        float(args.min_ours_mean_dice),
    )
    write_rows(args.output, rows)
    strict_count = sum(bool(row["strict_volume_candidate"]) for row in rows)
    near_gt_count = sum(bool(row["near_gt_candidate"]) for row in rows)
    print(f"{args.output.expanduser().resolve()} ({len(rows)} cases; strict={strict_count}; near_gt={near_gt_count})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
