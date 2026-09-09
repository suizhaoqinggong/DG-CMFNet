#!/usr/bin/env python3
"""Create a publication-ready baseline-versus-DG-CMFNet feature-map figure."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FixedLocator, ScalarFormatter
from scipy.stats import wilcoxon

METHOD_COLORS = {"baseline": "#6E7781", "ours": "#B23A48"}
SEGMENTATION_CMAP = ListedColormap(["#00000000", "#D64B4B", "#54A96B", "#F2C14E"])


def parse_case_slice(value: str) -> tuple[str, int]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("case slice must be CASE_ID=Z_INDEX")
    case_id, index = value.rsplit("=", maxsplit=1)
    return case_id, int(index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--baseline-performance-csv", type=Path, required=True)
    parser.add_argument("--ours-performance-csv", type=Path, required=True)
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--ours-label", default="ours")
    parser.add_argument("--case-slice", action="append", type=parse_case_slice, required=True)
    return parser.parse_args()


def read_cam_rows(path: Path) -> dict[str, dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            row["case_id"]: {
                "cam_auc_wt": float(row["cam_auc_wt"]),
                "cam_top_volume_dice_wt": float(row["cam_top_volume_dice_wt"]),
                "tumor_to_nontumor_cam_evidence_ratio": float(row["tumor_to_nontumor_cam_evidence_ratio"]),
            }
            for row in csv.DictReader(handle)
        }


def read_performance_rows(path: Path) -> dict[str, dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"case_id", "mean_dice", "mean_hd95"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain {sorted(required)}")
    return {
        row["case_id"]: {
            "mean_dice": float(row["mean_dice"]),
            "mean_hd95": float(row["mean_hd95"]),
        }
        for row in rows
    }


def orient(array: np.ndarray) -> np.ndarray:
    return np.flipud(array)


def display_normalize(activation: np.ndarray, brain: np.ndarray) -> np.ndarray:
    values = activation[brain]
    low, high = np.percentile(values, [1.0, 99.0])
    return np.clip((activation - low) / max(high - low, 1e-8), 0.0, 1.0)


def crop_box(target: np.ndarray, margin: int = 12) -> tuple[slice, slice]:
    points = np.argwhere(target > 0)
    if not points.size:
        return slice(0, target.shape[0]), slice(0, target.shape[1])
    y0, x0 = points.min(axis=0)
    y1, x1 = points.max(axis=0) + 1
    side = max(y1 - y0, x1 - x0) + 2 * margin
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0 = max(0, cy - side // 2)
    x0 = max(0, cx - side // 2)
    y1 = min(target.shape[0], y0 + side)
    x1 = min(target.shape[1], x0 + side)
    y0 = max(0, y1 - side)
    x0 = max(0, x1 - side)
    return slice(y0, y1), slice(x0, x1)


def show_image(ax: plt.Axes, image: np.ndarray, *, cmap: str | ListedColormap = "gray", vmin=0, vmax=1) -> None:
    ax.imshow(orient(image), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_axis_off()


def overlay(ax: plt.Axes, flair: np.ndarray, activation: np.ndarray, alpha: float = 0.62) -> None:
    show_image(ax, flair, cmap="gray", vmin=0, vmax=1)
    oriented_activation = orient(activation)
    heat = np.ma.masked_where(oriented_activation < 0.08, oriented_activation)
    ax.imshow(heat, cmap="magma", vmin=0, vmax=1, alpha=alpha, interpolation="bilinear")


def segmentation_overlay(ax: plt.Axes, flair: np.ndarray, target: np.ndarray) -> None:
    show_image(ax, flair, cmap="gray", vmin=0, vmax=1)
    oriented_target = orient(target)
    labels = np.ma.masked_where(oriented_target == 0, oriented_target)
    ax.imshow(labels, cmap=SEGMENTATION_CMAP, vmin=0, vmax=3, alpha=0.82, interpolation="nearest")


def normalize_mri(image: np.ndarray, brain: np.ndarray) -> np.ndarray:
    values = image[brain]
    low, high = np.percentile(values, [1, 99])
    return np.clip((image - low) / max(high - low, 1e-8), 0, 1)


def paired_boxplot(
    ax: plt.Axes,
    baseline: np.ndarray,
    ours: np.ndarray,
    ylabel: str,
    colors: tuple[str, str],
    *,
    log_scale: bool = False,
) -> float:
    rng = np.random.default_rng(37)
    for left, right in zip(baseline, ours):
        ax.plot([0, 1], [left, right], color="#BBC1C7", linewidth=0.35, alpha=0.28, zorder=1)
    for x, values, color in zip((0, 1), (baseline, ours), colors):
        jitter = rng.normal(0, 0.035, size=len(values))
        ax.scatter(np.full_like(values, x) + jitter, values, s=4.5, color=color, alpha=0.34, linewidth=0, zorder=2)
    boxes = ax.boxplot(
        [baseline, ours],
        positions=[0, 1],
        widths=0.36,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "linewidth": 1.0},
        whiskerprops={"color": "#50555A", "linewidth": 0.7},
        capprops={"color": "#50555A", "linewidth": 0.7},
    )
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.22)
        patch.set_edgecolor(color)
        patch.set_linewidth(0.9)
    result = wilcoxon(baseline, ours, alternative="two-sided", method="auto")
    ax.set_xticks([0, 1], ["Baseline\n(w/o all)", "DG-CMFNet"])
    ax.set_ylabel(ylabel)
    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 40]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_ylim(0.9, 45)
    ax.grid(axis="y", color="#D9DDE1", linewidth=0.45, alpha=0.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    p_text = "$p<0.001$" if result.pvalue < 0.001 else f"$p={result.pvalue:.3f}$"
    ax.text(0.5, 0.98, p_text, transform=ax.transAxes, ha="center", va="top", fontsize=6.2)
    return float(result.pvalue)


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_prefix = args.output_prefix.expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    baseline_dir = input_dir / args.baseline_label
    ours_dir = input_dir / args.ours_label

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.7,
        }
    )

    n_cases = len(args.case_slice)
    fig = plt.figure(figsize=(183 / 25.4, (41 * n_cases + 47) / 25.4), constrained_layout=False)
    grid = fig.add_gridspec(
        n_cases + 1,
        6,
        height_ratios=[1.0] * n_cases + [0.82],
        hspace=0.15,
        wspace=0.035,
        left=0.025,
        right=0.985,
        top=0.935,
        bottom=0.10,
    )

    column_titles = [
        "FLAIR",
        "Ground truth",
        "Baseline CAM",
        "Baseline overlay",
        "DG-CMFNet CAM",
        "DG-CMFNet overlay",
    ]
    for row, (case_id, z_index) in enumerate(args.case_slice):
        with np.load(baseline_dir / "cases" / f"{case_id}.npz") as base_data, np.load(
            ours_dir / "cases" / f"{case_id}.npz"
        ) as ours_data:
            flair_volume = base_data["flair"]
            target_volume = base_data["target"]
            brain_volume = base_data["brain_mask"].astype(bool)
            baseline_volume = base_data["foreground_cam"]
            ours_volume = ours_data["foreground_cam"]
            if not 0 <= z_index < flair_volume.shape[0]:
                raise IndexError(f"{case_id}: z={z_index} outside [0, {flair_volume.shape[0]})")
            crop = crop_box(target_volume[z_index])
            flair = normalize_mri(flair_volume[z_index][crop], brain_volume[z_index][crop])
            target = target_volume[z_index][crop]
            brain = brain_volume[z_index][crop]
            baseline_activation = display_normalize(baseline_volume[z_index][crop], brain)
            ours_activation = display_normalize(ours_volume[z_index][crop], brain)

        axes = [fig.add_subplot(grid[row, column]) for column in range(6)]
        show_image(axes[0], flair)
        segmentation_overlay(axes[1], flair, target)
        show_image(axes[2], baseline_activation, cmap="magma")
        overlay(axes[3], flair, baseline_activation)
        show_image(axes[4], ours_activation, cmap="magma")
        overlay(axes[5], flair, ours_activation)
        axes[0].text(
            -0.08,
            0.5,
            f"Case {row + 1}\n$z={z_index}$",
            transform=axes[0].transAxes,
            ha="right",
            va="center",
            fontsize=6.2,
        )
        if row == 0:
            for ax, title in zip(axes, column_titles):
                ax.set_title(title, fontsize=6.6, pad=2.5)
            axes[0].text(
                -0.34,
                1.18,
                "a",
                transform=axes[0].transAxes,
                fontsize=8,
                fontweight="bold",
                va="top",
            )

    baseline_cam_rows = read_cam_rows(baseline_dir / "feature_focus_metrics.csv")
    ours_cam_rows = read_cam_rows(ours_dir / "feature_focus_metrics.csv")
    baseline_rows = read_performance_rows(args.baseline_performance_csv.expanduser().resolve())
    ours_rows = read_performance_rows(args.ours_performance_csv.expanduser().resolve())
    common_cases = sorted(set(baseline_rows) & set(ours_rows))
    if set(common_cases) != set(baseline_rows) or set(common_cases) != set(ours_rows):
        raise RuntimeError("Baseline and DG-CMFNet performance tables are not exactly paired")
    if set(common_cases) != set(baseline_cam_rows) or set(common_cases) != set(ours_cam_rows):
        raise RuntimeError("Performance and CAM tables do not contain the same cases")
    if len(common_cases) != 74:
        raise RuntimeError(f"Expected 74 paired BraTS 2020 validation cases, found {len(common_cases)}")

    base_dsc = 100.0 * np.asarray([baseline_rows[case]["mean_dice"] for case in common_cases])
    ours_dsc = 100.0 * np.asarray([ours_rows[case]["mean_dice"] for case in common_cases])
    base_hd95 = np.asarray([baseline_rows[case]["mean_hd95"] for case in common_cases])
    ours_hd95 = np.asarray([ours_rows[case]["mean_hd95"] for case in common_cases])

    expected_means = (85.4554, 86.8291, 4.774533, 2.990468)
    observed_means = (base_dsc.mean(), ours_dsc.mean(), base_hd95.mean(), ours_hd95.mean())
    if not np.allclose(observed_means, expected_means, atol=5e-4):
        raise RuntimeError(
            "Performance sources do not reproduce the manuscript values: "
            f"observed={observed_means}, expected={expected_means}"
        )

    quantitative_grid = grid[-1, :].subgridspec(1, 2, wspace=0.24)
    dsc_ax = fig.add_subplot(quantitative_grid[0, 0])
    hd95_ax = fig.add_subplot(quantitative_grid[0, 1])
    p_dsc = paired_boxplot(
        dsc_ax,
        base_dsc,
        ours_dsc,
        "Mean DSC (%)",
        (METHOD_COLORS["baseline"], METHOD_COLORS["ours"]),
    )
    p_hd95 = paired_boxplot(
        hd95_ax,
        base_hd95,
        ours_hd95,
        "Mean HD (mm)",
        (METHOD_COLORS["baseline"], METHOD_COLORS["ours"]),
        log_scale=True,
    )
    dsc_ax.set_ylim(54, 98)
    for ax, panel_label in ((dsc_ax, "b"), (hd95_ax, "c")):
        ax.yaxis.labelpad = 2.5
        ax.text(
            -0.11,
            1.04,
            panel_label,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
            ha="left",
        )
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    source_rows: list[dict[str, Any]] = []
    for case_id in common_cases:
        source_rows.append(
            {
                "case_id": case_id,
                "baseline_mean_dsc_percent": 100.0 * baseline_rows[case_id]["mean_dice"],
                "ours_mean_dsc_percent": 100.0 * ours_rows[case_id]["mean_dice"],
                "baseline_mean_hd95_mm": baseline_rows[case_id]["mean_hd95"],
                "ours_mean_hd95_mm": ours_rows[case_id]["mean_hd95"],
            }
        )
    source_path = output_prefix.with_name(output_prefix.name + "_source_data.csv")
    with source_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)
    qa = {
        "feature_layer": "input to model.decoder.out_conv (before final 1x1x1 classifier)",
        "aggregation": "foreground CAM margin from penultimate features and final classifier",
        "display_normalization": "independent 1st-99th percentile within brain mask",
        "display_interpolation": "nearest for feature plate; bilinear for MRI overlay",
        "quantification": "case-level mean DSC and mean HD across WT, TC, and ET",
        "n_cases": len(common_cases),
        "means": {
            "baseline_mean_dsc_percent": float(base_dsc.mean()),
            "ours_mean_dsc_percent": float(ours_dsc.mean()),
            "baseline_mean_hd95_mm": float(base_hd95.mean()),
            "ours_mean_hd95_mm": float(ours_hd95.mean()),
        },
        "wilcoxon_two_sided_p_mean_dsc": p_dsc,
        "wilcoxon_two_sided_p_mean_hd95": p_hd95,
        "case_slices": dict(args.case_slice),
    }
    output_prefix.with_name(output_prefix.name + "_qa.json").write_text(
        json.dumps(qa, indent=2), encoding="utf-8"
    )
    print(output_prefix.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
