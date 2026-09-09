#!/usr/bin/env python3
"""Rank axial slices for a Baseline-versus-Ours LayerCAM pyramid figure."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--ours", default="ours")
    parser.add_argument("--min-tumor-area", type=int, default=300)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--top", type=int, default=50)
    return parser.parse_args()


def top_volume_dice(scores: np.ndarray, target: np.ndarray, brain: np.ndarray) -> float:
    score_values = np.asarray(scores[brain], dtype=np.float32)
    target_values = np.asarray(target[brain], dtype=bool)
    k = int(target_values.sum())
    if k == 0 or k > score_values.size or not np.any(score_values > 0):
        return 0.0
    selected = np.argpartition(score_values, -k)[-k:]
    overlap = int(target_values[selected].sum())
    return float(overlap / k)


def main() -> int:
    args = parse_args()
    root = args.input_dir.expanduser().resolve()
    baseline_cases = root / args.baseline / "cases"
    ours_cases = root / args.ours / "cases"
    rows: list[dict[str, object]] = []

    for baseline_path in sorted(baseline_cases.glob("*.npz")):
        ours_path = ours_cases / baseline_path.name
        if not ours_path.exists():
            continue
        with np.load(baseline_path) as baseline, np.load(ours_path) as ours:
            target = baseline["target"] > 0
            brain = baseline["brain_mask"] > 0
            baseline_cams = baseline["layercam"].astype(np.float32)
            ours_cams = ours["layercam"].astype(np.float32)
            layer_names = [str(value) for value in baseline["layer_names"]]
            if layer_names != [str(value) for value in ours["layer_names"]]:
                raise RuntimeError(f"Layer mismatch for {baseline_path.stem}")

            tumor_areas = target.reshape(target.shape[0], -1).sum(axis=1)
            for z_index in np.flatnonzero(tumor_areas >= args.min_tumor_area):
                gt_slice = target[z_index]
                brain_slice = brain[z_index]
                baseline_dice = [
                    top_volume_dice(cam[z_index], gt_slice, brain_slice) for cam in baseline_cams
                ]
                ours_dice = [top_volume_dice(cam[z_index], gt_slice, brain_slice) for cam in ours_cams]
                ours_steps = np.diff(ours_dice)
                layer_gains = np.asarray(ours_dice) - np.asarray(baseline_dice)
                final_gain = float(layer_gains[-1])
                ours_progress = float(ours_dice[-1] - ours_dice[0])
                advantage_layers = int(np.sum(layer_gains > 0.005))
                nondecreasing_steps = int(np.sum(ours_steps >= -0.005))
                strict_steps = int(np.sum(ours_steps > 0.01))
                score = (
                    final_gain
                    + 0.35 * ours_progress
                    + 0.012 * advantage_layers
                    + 0.008 * nondecreasing_steps
                    + 0.006 * strict_steps
                )
                row: dict[str, object] = {
                    "case_id": baseline_path.stem,
                    "z_index": int(z_index),
                    "tumor_area": int(tumor_areas[z_index]),
                    "rank_score": score,
                    "final_gain": final_gain,
                    "ours_progress": ours_progress,
                    "advantage_layers": advantage_layers,
                    "nondecreasing_steps": nondecreasing_steps,
                    "strict_steps": strict_steps,
                }
                for layer_name, baseline_value, ours_value in zip(
                    layer_names, baseline_dice, ours_dice
                ):
                    row[f"baseline_{layer_name}"] = baseline_value
                    row[f"ours_{layer_name}"] = ours_value
                    row[f"gain_{layer_name}"] = ours_value - baseline_value
                rows.append(row)

    rows.sort(key=lambda row: float(row["rank_score"]), reverse=True)
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    for row in rows[: args.top]:
        layer_text = " | ".join(
            f"{name} {float(row[f'baseline_{name}']):.3f}->{float(row[f'ours_{name}']):.3f}"
            for name in ("D5", "D4", "D3", "D2", "D1")
        )
        print(
            f"{row['case_id']} z={int(row['z_index']):3d} area={int(row['tumor_area']):4d} "
            f"score={float(row['rank_score']):+.3f} final={float(row['final_gain']):+.3f} "
            f"progress={float(row['ours_progress']):+.3f} adv={int(row['advantage_layers'])}/5 "
            f"steps={int(row['nondecreasing_steps'])}/4 | {layer_text}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
