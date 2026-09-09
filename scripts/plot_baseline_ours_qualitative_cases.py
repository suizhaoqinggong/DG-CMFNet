#!/usr/bin/env python3
"""Screen and plot slices where DG-CMFNet clearly improves over its baseline."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

REGIONS: dict[str, tuple[int, ...]] = {
    "WT": (1, 2, 3),
    "TC": (1, 3),
    "ET": (3,),
}
SEGMENTATION_CMAP = ListedColormap(["#00000000", "#E31A1C", "#18C33E", "#FFD91A"])
SEGMENTATION_LEGEND = (
    Patch(facecolor="#18C33E", edgecolor="#222222", linewidth=0.35, label="Edema"),
    Patch(facecolor="#FFD91A", edgecolor="#222222", linewidth=0.35, label="Enhancing tumor"),
    Patch(facecolor="#E31A1C", edgecolor="#222222", linewidth=0.35, label="Necrotic/non-enhancing tumor"),
)


@dataclass(frozen=True)
class SliceCandidate:
    case_id: str
    z_index: int
    baseline: dict[str, float]
    ours: dict[str, float]
    gains: dict[str, float]
    baseline_errors: int
    ours_errors: int
    gt_voxels: int
    score: float

    @property
    def baseline_mean(self) -> float:
        return float(np.mean(list(self.baseline.values())))

    @property
    def ours_mean(self) -> float:
        return float(np.mean(list(self.ours.values())))

    @property
    def mean_gain(self) -> float:
        return self.ours_mean - self.baseline_mean


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--baseline-label", default="baseline_wo_all")
    parser.add_argument("--ours-label", default="dgcmfnet_ablation")
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--top-cases", type=int, default=4)
    parser.add_argument("--slice-axis", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--min-gt-voxels", type=int, default=180)
    parser.add_argument("--min-tc-voxels", type=int, default=30)
    parser.add_argument("--min-et-voxels", type=int, default=15)
    parser.add_argument("--min-ours-mean-dice", type=float, default=0.70)
    parser.add_argument("--overlay-alpha", type=float, default=0.82)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def dice(labels: np.ndarray, target: np.ndarray, classes: tuple[int, ...]) -> float:
    prediction_mask = np.isin(labels, classes)
    target_mask = np.isin(target, classes)
    denominator = int(prediction_mask.sum() + target_mask.sum())
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(prediction_mask, target_mask).sum() / denominator)


def region_dice(labels: np.ndarray, target: np.ndarray) -> dict[str, float]:
    return {name: dice(labels, target, classes) for name, classes in REGIONS.items()}


def take_slice(volume: np.ndarray, index: int, axis: int) -> np.ndarray:
    return np.take(volume, index, axis=axis)


def load_case(input_root: Path, method: str, case_id: str) -> dict[str, np.ndarray]:
    path = input_root / "source_predictions" / method / f"{case_id}.npz"
    with np.load(path) as loaded:
        return {key: loaded[key] for key in ("flair", "gt", "prediction")}


def slice_score(
    mean_gain: float,
    min_gain: float,
    baseline_errors: int,
    ours_errors: int,
    ours_mean: float,
    gt_voxels: int,
) -> float:
    error_reduction = (baseline_errors - ours_errors) / max(baseline_errors, 1)
    size_bonus = min(gt_voxels / 2500.0, 1.0)
    return float(mean_gain + 0.35 * min_gain + 0.20 * error_reduction + 0.05 * ours_mean + 0.01 * size_bonus)


def screen_case(
    case_id: str,
    baseline: dict[str, np.ndarray],
    ours: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> tuple[SliceCandidate, list[SliceCandidate]]:
    if not np.array_equal(baseline["gt"], ours["gt"]):
        raise ValueError(f"Ground-truth mismatch for {case_id}")
    target_volume = baseline["gt"].astype(np.uint8)
    candidates: list[SliceCandidate] = []
    for z_index in range(target_volume.shape[int(args.slice_axis)]):
        target = take_slice(target_volume, z_index, int(args.slice_axis))
        gt_voxels = int(np.count_nonzero(target))
        if gt_voxels < int(args.min_gt_voxels):
            continue
        if int(np.isin(target, REGIONS["TC"]).sum()) < int(args.min_tc_voxels):
            continue
        if int(np.isin(target, REGIONS["ET"]).sum()) < int(args.min_et_voxels):
            continue

        baseline_prediction = take_slice(
            baseline["prediction"], z_index, int(args.slice_axis)
        ).astype(np.uint8)
        ours_prediction = take_slice(ours["prediction"], z_index, int(args.slice_axis)).astype(np.uint8)
        baseline_dice = region_dice(baseline_prediction, target)
        ours_dice = region_dice(ours_prediction, target)
        gains = {name: ours_dice[name] - baseline_dice[name] for name in REGIONS}
        baseline_errors = int(np.count_nonzero(baseline_prediction != target))
        ours_errors = int(np.count_nonzero(ours_prediction != target))
        baseline_mean = float(np.mean(list(baseline_dice.values())))
        ours_mean = float(np.mean(list(ours_dice.values())))
        if min(gains.values()) <= 0.0 or ours_errors >= baseline_errors:
            continue
        if ours_mean < float(args.min_ours_mean_dice):
            continue
        score = slice_score(
            ours_mean - baseline_mean,
            min(gains.values()),
            baseline_errors,
            ours_errors,
            ours_mean,
            gt_voxels,
        )
        candidates.append(
            SliceCandidate(
                case_id=case_id,
                z_index=z_index,
                baseline=baseline_dice,
                ours=ours_dice,
                gains=gains,
                baseline_errors=baseline_errors,
                ours_errors=ours_errors,
                gt_voxels=gt_voxels,
                score=score,
            )
        )
    if not candidates:
        raise RuntimeError(f"No strict slice candidate found for {case_id}")
    candidates.sort(
        key=lambda row: (
            row.score,
            row.mean_gain,
            min(row.gains.values()),
            row.baseline_errors - row.ours_errors,
        ),
        reverse=True,
    )
    return candidates[0], candidates


def brain_crop(flair: np.ndarray, margin: int = 5) -> tuple[slice, slice]:
    brain = np.abs(flair) > 1e-8
    points = np.argwhere(brain)
    if points.size == 0:
        return slice(None), slice(None)
    y0, x0 = points.min(axis=0)
    y1, x1 = points.max(axis=0) + 1
    y0, x0 = max(0, y0 - margin), max(0, x0 - margin)
    y1, x1 = min(flair.shape[0], y1 + margin), min(flair.shape[1], x1 + margin)
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = max(0, cy - side // 2), max(0, cx - side // 2)
    y1, x1 = min(flair.shape[0], y0 + side), min(flair.shape[1], x0 + side)
    y0, x0 = max(0, y1 - side), max(0, x1 - side)
    return slice(y0, y1), slice(x0, x1)


def normalize_flair(flair: np.ndarray) -> np.ndarray:
    brain = np.abs(flair) > 1e-8
    values = flair[brain]
    if values.size == 0:
        return np.zeros_like(flair, dtype=np.float32)
    low, high = np.percentile(values, [1.0, 99.0])
    normalized = np.clip((flair - low) / max(float(high - low), 1e-8), 0.0, 1.0)
    normalized[~brain] = 0.0
    return normalized.astype(np.float32)


def orient(array: np.ndarray) -> np.ndarray:
    return np.flipud(array)


def draw_overlay(
    ax: plt.Axes,
    flair: np.ndarray,
    labels: np.ndarray | None,
    ground_truth: np.ndarray | None,
    alpha: float,
) -> None:
    ax.imshow(orient(flair), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    if labels is not None:
        oriented_labels = orient(labels)
        masked = np.ma.masked_where(oriented_labels == 0, oriented_labels)
        ax.imshow(masked, cmap=SEGMENTATION_CMAP, vmin=0, vmax=3, alpha=alpha, interpolation="nearest")
    if ground_truth is not None:
        outline = orient(ground_truth > 0).astype(np.uint8)
        ax.contour(outline, levels=[0.5], colors=["#111111"], linewidths=1.05)
        ax.contour(outline, levels=[0.5], colors=["#FFFFFF"], linewidths=0.48)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#222222")
        spine.set_linewidth(0.45)


def metric_text(values: dict[str, float]) -> str:
    return "  ".join(f"{name} {100.0 * values[name]:.1f}" for name in REGIONS)


def candidate_to_row(candidate: SliceCandidate) -> dict[str, object]:
    return {
        "case_id": candidate.case_id,
        "z_index": candidate.z_index,
        "gt_voxels": candidate.gt_voxels,
        "baseline_wt_dice": candidate.baseline["WT"],
        "baseline_tc_dice": candidate.baseline["TC"],
        "baseline_et_dice": candidate.baseline["ET"],
        "baseline_mean_dice": candidate.baseline_mean,
        "ours_wt_dice": candidate.ours["WT"],
        "ours_tc_dice": candidate.ours["TC"],
        "ours_et_dice": candidate.ours["ET"],
        "ours_mean_dice": candidate.ours_mean,
        "delta_wt_dice": candidate.gains["WT"],
        "delta_tc_dice": candidate.gains["TC"],
        "delta_et_dice": candidate.gains["ET"],
        "delta_mean_dice": candidate.mean_gain,
        "baseline_error_pixels": candidate.baseline_errors,
        "ours_error_pixels": candidate.ours_errors,
        "error_pixel_reduction": candidate.baseline_errors - candidate.ours_errors,
        "selection_score": candidate.score,
    }


def main() -> int:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    baseline_dir = input_root / "source_predictions" / args.baseline_label
    ours_dir = input_root / "source_predictions" / args.ours_label
    if args.cases:
        case_ids = list(dict.fromkeys(args.cases))
    else:
        baseline_cases = {path.stem for path in baseline_dir.glob("*.npz")}
        ours_cases = {path.stem for path in ours_dir.glob("*.npz")}
        case_ids = sorted(baseline_cases & ours_cases)
    if not case_ids:
        raise ValueError("No matching Baseline/Ours cases were found")

    all_rows: list[SliceCandidate] = []
    selected_per_case: list[SliceCandidate] = []
    data_cache: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    skipped: dict[str, str] = {}
    for case_id in case_ids:
        baseline = load_case(input_root, args.baseline_label, case_id)
        ours = load_case(input_root, args.ours_label, case_id)
        data_cache[case_id] = (baseline, ours)
        try:
            selected, candidates = screen_case(case_id, baseline, ours, args)
        except RuntimeError as error:
            skipped[case_id] = str(error)
            continue
        selected_per_case.append(selected)
        all_rows.extend(candidates)

    selected_per_case.sort(key=lambda row: (row.score, row.mean_gain), reverse=True)
    selected = selected_per_case[: int(args.top_cases)]
    if not selected:
        raise RuntimeError("No strict candidates survived screening")

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    width_mm = 183.0
    panel_mm = 34.5
    top_mm = 18.0
    bottom_mm = 6.0
    height_mm = top_mm + bottom_mm + panel_mm * len(selected)
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    grid = fig.add_gridspec(
        len(selected),
        4,
        left=0.075,
        right=0.995,
        bottom=0.035,
        top=0.91,
        wspace=0.035,
        hspace=0.13,
    )
    column_titles = ("FLAIR", "Ground truth", "Baseline", "DG-CMFNet")

    for row_index, candidate in enumerate(selected):
        baseline, ours = data_cache[candidate.case_id]
        z_index = candidate.z_index
        flair_raw = take_slice(baseline["flair"], z_index, int(args.slice_axis))
        target = take_slice(baseline["gt"], z_index, int(args.slice_axis)).astype(np.uint8)
        baseline_prediction = take_slice(
            baseline["prediction"], z_index, int(args.slice_axis)
        ).astype(np.uint8)
        ours_prediction = take_slice(ours["prediction"], z_index, int(args.slice_axis)).astype(np.uint8)
        crop = brain_crop(flair_raw)
        flair = normalize_flair(flair_raw[crop])
        target = target[crop]
        baseline_prediction = baseline_prediction[crop]
        ours_prediction = ours_prediction[crop]

        axes = [fig.add_subplot(grid[row_index, column]) for column in range(4)]
        draw_overlay(axes[0], flair, None, None, float(args.overlay_alpha))
        draw_overlay(axes[1], flair, target, None, float(args.overlay_alpha))
        draw_overlay(axes[2], flair, baseline_prediction, target, float(args.overlay_alpha))
        draw_overlay(axes[3], flair, ours_prediction, target, float(args.overlay_alpha))
        if row_index == 0:
            for ax, title in zip(axes, column_titles):
                ax.set_title(title, fontsize=7.0, fontweight="bold", pad=3)

        short_case = candidate.case_id.replace("BraTS20_Training_", "")
        axes[0].text(
            -0.07,
            0.5,
            f"Case {short_case}\nslice={z_index}",
            transform=axes[0].transAxes,
            ha="right",
            va="center",
            fontsize=6.3,
            linespacing=1.15,
        )
        for ax, values in ((axes[2], candidate.baseline), (axes[3], candidate.ours)):
            ax.text(
                0.5,
                0.018,
                metric_text(values),
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=5.1,
                color="white",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "black", "edgecolor": "none", "alpha": 0.68},
            )
        axes[3].text(
            0.975,
            0.975,
            f"Δmean +{100.0 * candidate.mean_gain:.1f}",
            transform=axes[3].transAxes,
            ha="right",
            va="top",
            fontsize=5.6,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#17823B", "edgecolor": "none", "alpha": 0.92},
        )

    fig.legend(
        handles=SEGMENTATION_LEGEND,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.992),
        ncol=3,
        frameon=False,
        fontsize=6.4,
        handlelength=1.0,
        columnspacing=1.4,
    )
    fig.text(
        0.995,
        0.012,
        "White contours: ground-truth whole-tumor boundary; values: slice-level Dice (%)",
        ha="right",
        va="bottom",
        fontsize=5.5,
        color="#444444",
    )

    output_prefix = args.output_prefix.expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(
        output_prefix.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    ranked_rows = sorted(all_rows, key=lambda row: (row.score, row.mean_gain), reverse=True)
    csv_path = output_prefix.with_name(f"{output_prefix.name}_source_data.csv")
    fieldnames = list(candidate_to_row(ranked_rows[0]).keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(candidate_to_row(row) for row in ranked_rows)

    qa = {
        "core_conclusion": "DG-CMFNet reduces foreground-region segmentation errors relative to the w/o-all baseline.",
        "archetype": "image plate + quantification",
        "backend": "Python/matplotlib",
        "selection": {
            "case_pool": case_ids,
            "strict_rules": {
                "all_region_slice_dice_gains": "> 0",
                "ours_error_pixels": "< baseline_error_pixels",
                "minimum_gt_voxels": int(args.min_gt_voxels),
                "minimum_tc_voxels": int(args.min_tc_voxels),
                "minimum_et_voxels": int(args.min_et_voxels),
                "minimum_ours_mean_slice_dice": float(args.min_ours_mean_dice),
            },
            "selected": [candidate_to_row(row) for row in selected],
            "skipped_cases": skipped,
            "slice_axis": int(args.slice_axis),
        },
        "display": {
            "flair_normalization": "shared within each row: 1st-99th percentile inside the brain mask",
            "overlay_alpha": float(args.overlay_alpha),
            "same_crop_across_all_four_panels": True,
            "ground_truth_contour_used_for_display_only": True,
            "label_mapping": {"1": "NCR/NET", "2": "edema", "3": "enhancing tumor"},
        },
        "exports": ["SVG", "PDF", "TIFF 600 dpi", "PNG 300 dpi"],
    }
    output_prefix.with_name(f"{output_prefix.name}_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(f"Selected {len(selected)} cases from {len(case_ids)} candidates")
    for candidate in selected:
        print(
            f"{candidate.case_id} z={candidate.z_index}: "
            f"mean {candidate.baseline_mean:.4f}->{candidate.ours_mean:.4f} "
            f"(delta={candidate.mean_gain:+.4f}); errors {candidate.baseline_errors}->{candidate.ours_errors}"
        )
    print(output_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
