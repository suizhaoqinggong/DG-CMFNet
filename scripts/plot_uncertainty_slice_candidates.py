#!/usr/bin/env python3
"""Render a diagnostic contact sheet for MC-uncertainty slice selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from plot_segmentation_uncertainty_comparison import (
    crop_bounds,
    error_rgb,
    label_overlay,
    normalize_flair,
    orient,
    style_image_axis,
)
from rank_mc_uncertainty_slices import REGIONS, dice


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot candidate axial slices for visual selection.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--ours-label", default="ours")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    manifest = json.loads((input_dir / "slices_manifest.json").read_text())
    records = manifest["slices"]
    if not records:
        raise ValueError("No candidate slices found")

    figure, axes = plt.subplots(
        len(records),
        6,
        figsize=(8.8, 1.43 * len(records)),
        facecolor="white",
        gridspec_kw={"left": 0.105, "right": 0.985, "bottom": 0.035, "top": 0.95, "wspace": 0.025, "hspace": 0.07},
        squeeze=False,
    )
    titles = ("FLAIR", "Ground truth", "Baseline", "Ours", "Baseline error", "Ours error")

    for row, record in enumerate(records):
        with np.load(input_dir / record["file"]) as loaded:
            arrays = {key: loaded[key] for key in loaded.files}
        brain_mask = arrays["brain_mask"].astype(bool)
        crop = crop_bounds(brain_mask)
        flair = normalize_flair(arrays["flair"], brain_mask)
        target = arrays["target"].astype(np.uint8)
        baseline = arrays[f"{args.baseline_label}__pred"].astype(np.uint8)
        ours = arrays[f"{args.ours_label}__pred"].astype(np.uint8)
        baseline_error = arrays[f"{args.baseline_label}__error_map"].astype(np.uint8)
        ours_error = arrays[f"{args.ours_label}__error_map"].astype(np.uint8)

        images = (
            (orient(flair[crop]), {"cmap": "gray", "vmin": 0.0, "vmax": 1.0}),
            (orient(label_overlay(flair, target)[crop]), {}),
            (orient(label_overlay(flair, baseline)[crop]), {}),
            (orient(label_overlay(flair, ours)[crop]), {}),
            (orient(error_rgb(baseline_error)[crop]), {}),
            (orient(error_rgb(ours_error)[crop]), {}),
        )
        for column, (image, kwargs) in enumerate(images):
            axis = axes[row, column]
            style_image_axis(axis)
            axis.imshow(image, interpolation="nearest", **kwargs)
            if row == 0:
                axis.set_title(titles[column], fontsize=7.2, pad=3.0, fontweight="bold" if column in (2, 3) else "normal")
        for spine in axes[row, 3].spines.values():
            spine.set_visible(True)
            spine.set_color("#111111")
            spine.set_linewidth(0.8)

        baseline_dice = float(np.mean([dice(baseline, target, classes) for classes in REGIONS.values()]))
        ours_dice = float(np.mean([dice(ours, target, classes) for classes in REGIONS.values()]))
        baseline_errors = int(np.count_nonzero(baseline_error))
        ours_errors = int(np.count_nonzero(ours_error))
        axes[row, 0].text(
            -0.10,
            0.5,
            f"z={int(record['axial_index'])}\nDice {baseline_dice:.3f} → {ours_dice:.3f}\nErrors {baseline_errors} → {ours_errors}",
            transform=axes[row, 0].transAxes,
            ha="right",
            va="center",
            fontsize=6.2,
            linespacing=1.35,
            color="#111111",
            clip_on=False,
        )

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, facecolor="white")
    plt.close(figure)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
