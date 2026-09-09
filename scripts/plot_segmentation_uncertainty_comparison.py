#!/usr/bin/env python3
"""Assemble a publication-ready Baseline-vs-Ours uncertainty image plate."""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.stats import rankdata


LABEL_COLORS = {
    1: np.asarray([0.95, 0.08, 0.06], dtype=np.float32),
    2: np.asarray([0.16, 0.92, 0.12], dtype=np.float32),
    3: np.asarray([1.00, 0.88, 0.04], dtype=np.float32),
}
ERROR_COLORS = {
    1: np.asarray([0.00, 0.88, 0.90], dtype=np.float32),
    2: np.asarray([0.94, 0.00, 0.86], dtype=np.float32),
    3: np.asarray([0.94, 0.89, 0.80], dtype=np.float32),
}
UNCERTAINTY_KEYS = ("aleatoric_uncertainty", "epistemic_uncertainty")
REGION_CLASSES = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
FIGURE_BACKGROUND = "#FFFFFF"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot selected segmentation and MC uncertainty slices.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--ours-label", default="ours")
    parser.add_argument("--stem", default="brats2020_segmentation_uncertainty_comparison")
    parser.add_argument("--uncertainty-percentile", type=float, default=99.5)
    parser.add_argument(
        "--hide-metrics",
        action="store_true",
        help="Hide Dice, error-count, and error-localization AUC badges from the image panels.",
    )
    return parser.parse_args()


def orient(array: np.ndarray) -> np.ndarray:
    """Display axial arrays in the same radiological orientation across panels."""
    return np.rot90(array)


def crop_bounds(brain_mask: np.ndarray, margin: int = 7) -> tuple[slice, slice]:
    ys, xs = np.where(brain_mask)
    if ys.size == 0:
        return slice(0, brain_mask.shape[0]), slice(0, brain_mask.shape[1])
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(brain_mask.shape[0], int(ys.max()) + margin + 1)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(brain_mask.shape[1], int(xs.max()) + margin + 1)
    height, width = y1 - y0, x1 - x0
    if height < width:
        extra = width - height
        y0 = max(0, y0 - extra // 2)
        y1 = min(brain_mask.shape[0], y1 + extra - extra // 2)
    elif width < height:
        extra = height - width
        x0 = max(0, x0 - extra // 2)
        x1 = min(brain_mask.shape[1], x1 + extra - extra // 2)
    return slice(y0, y1), slice(x0, x1)


def normalize_flair(flair: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    values = flair[brain_mask]
    if values.size == 0:
        return np.zeros_like(flair, dtype=np.float32)
    low, high = np.percentile(values, [1.0, 99.5])
    if high <= low:
        high = low + 1.0
    normalized = np.clip((flair - low) / (high - low), 0.0, 1.0).astype(np.float32)
    normalized[~brain_mask] = 0.0
    return normalized


def label_overlay(flair_gray: np.ndarray, labels: np.ndarray, alpha: float = 0.78) -> np.ndarray:
    rgb = np.repeat(flair_gray[..., None], 3, axis=2)
    for label, color in LABEL_COLORS.items():
        mask = labels == label
        rgb[mask] = (1.0 - alpha) * rgb[mask] + alpha * color
    return np.clip(rgb, 0.0, 1.0)


def error_rgb(error_map: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*error_map.shape, 3), dtype=np.float32)
    for label, color in ERROR_COLORS.items():
        rgb[error_map == label] = color
    return rgb


def load_inputs(input_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((input_dir / "slices_manifest.json").read_text())
    records: list[dict[str, Any]] = []
    for slice_record in manifest["slices"]:
        with np.load(input_dir / slice_record["file"]) as data:
            arrays = {key: data[key] for key in data.files}
        records.append({**slice_record, "arrays": arrays})
    return manifest, records


def uncertainty_display_roi(arrays: dict[str, np.ndarray], method_labels: tuple[str, str]) -> np.ndarray:
    foreground_union = arrays["target"] > 0
    for method_label in method_labels:
        foreground_union |= arrays[f"{method_label}__pred"] > 0
    return binary_dilation(foreground_union, iterations=5)


def region_dice(prediction: np.ndarray, target: np.ndarray, classes: tuple[int, ...]) -> float:
    pred_mask = np.isin(prediction, classes)
    target_mask = np.isin(target, classes)
    denominator = int(pred_mask.sum() + target_mask.sum())
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred_mask, target_mask).sum() / denominator)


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


def uncertainty_scales(
    records: list[dict[str, Any]],
    method_labels: tuple[str, str],
    percentile: float,
) -> dict[str, float]:
    scales: dict[str, float] = {}
    for uncertainty_key in UNCERTAINTY_KEYS:
        values: list[np.ndarray] = []
        for record in records:
            arrays = record["arrays"]
            display_roi = uncertainty_display_roi(arrays, method_labels)
            for method_label in method_labels:
                values.append(arrays[f"{method_label}__{uncertainty_key}"][display_roi])
        combined = np.concatenate([value for value in values if value.size])
        scale = float(np.percentile(combined, percentile)) if combined.size else 1.0
        scales[uncertainty_key] = scale if scale > 0 else 1.0
    return scales


def display_mean_luminance(uncertainty: np.ndarray, roi: np.ndarray, scale: float) -> float:
    normalized = np.clip(uncertainty[roi].astype(np.float64) / scale, 0.0, 1.0)
    rgb = mpl.colormaps["inferno"](normalized)[:, :3]
    weights = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float64)
    return float(np.mean(rgb @ weights))


def method_metadata(source_manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(method["label"]): method for method in source_manifest["methods"]}


def case_metrics(source_manifest: dict[str, Any], method_label: str, case_id: str) -> dict[str, Any]:
    methods = method_metadata(source_manifest)
    for case in methods[method_label]["cases"]:
        if case["case_id"] == case_id:
            return case
    raise KeyError(f"Missing metrics for {method_label}/{case_id}")


def style_image_axis(axis: plt.Axes) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_facecolor("black")
    for spine in axis.spines.values():
        spine.set_visible(False)


def metric_badge(axis: plt.Axes, text: str) -> None:
    axis.text(
        0.035,
        0.04,
        text,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.2,
        color="white",
        bbox={"boxstyle": "square,pad=0.18", "facecolor": "black", "edgecolor": "none", "alpha": 0.72},
    )


def build_figure(
    records: list[dict[str, Any]],
    baseline_label: str,
    ours_label: str,
    scales: dict[str, float],
    show_metrics: bool = True,
) -> plt.Figure:
    single_case = len(records) == 1
    figure = plt.figure(figsize=(7.2, 3.2 if single_case else 5.35), facecolor=FIGURE_BACKGROUND)
    outer = figure.add_gridspec(
        len(records),
        1,
        left=0.105,
        right=0.875,
        bottom=0.19 if single_case else 0.125,
        top=0.89 if single_case else 0.935,
        hspace=0.255,
    )
    uncertainty_cmap = mpl.colormaps["inferno"].copy()
    uncertainty_cmap.set_bad("black")

    for case_index, record in enumerate(records):
        arrays = record["arrays"]
        brain_mask = arrays["brain_mask"].astype(bool)
        display_roi = uncertainty_display_roi(arrays, (baseline_label, ours_label))
        crop = crop_bounds(brain_mask)
        flair = normalize_flair(arrays["flair"], brain_mask)
        inner = outer[case_index, 0].subgridspec(2, 5, hspace=0.04, wspace=0.028)
        axes = [[figure.add_subplot(inner[row, col]) for col in range(5)] for row in range(2)]
        for row in axes:
            for axis in row:
                style_image_axis(axis)

        axes[0][0].imshow(orient(flair[crop]), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[1][0].imshow(
            orient(label_overlay(flair, arrays["target"])[crop]),
            interpolation="nearest",
        )

        for row_index, method_label in enumerate((baseline_label, ours_label)):
            prediction = arrays[f"{method_label}__pred"].astype(np.uint8)
            target = arrays["target"].astype(np.uint8)
            mean_slice_dice = float(
                np.mean([region_dice(prediction, target, classes) for classes in REGION_CLASSES.values()])
            )
            error_map = arrays[f"{method_label}__error_map"].astype(np.uint8)
            axes[row_index][1].imshow(
                orient(label_overlay(flair, prediction)[crop]),
                interpolation="nearest",
            )
            axes[row_index][2].imshow(
                orient(error_rgb(error_map)[crop]),
                interpolation="nearest",
            )
            if show_metrics:
                metric_badge(axes[row_index][1], f"Dice {mean_slice_dice:.3f}")
                metric_badge(axes[row_index][2], f"Errors {int(np.count_nonzero(error_map))}")
            for column, uncertainty_key in zip((3, 4), UNCERTAINTY_KEYS):
                normalized = np.clip(
                    arrays[f"{method_label}__{uncertainty_key}"] / scales[uncertainty_key],
                    0.0,
                    1.0,
                )
                masked = np.ma.masked_where(~display_roi, normalized)
                axes[row_index][column].imshow(
                    orient(masked[crop]),
                    cmap=uncertainty_cmap,
                    vmin=0.0,
                    vmax=1.0,
                    interpolation="nearest",
                )
                _, auc = uncertainty_localization_metrics(
                    arrays[f"{method_label}__{uncertainty_key}"],
                    error_map,
                    display_roi,
                )
                if show_metrics:
                    metric_badge(axes[row_index][column], f"Error AUC {auc:.3f}")

        column_titles = ("FLAIR", "Baseline", "Error map", "Aleatoric", "Epistemic")
        for axis, title in zip(axes[0], column_titles):
            axis.set_title(title, fontsize=6.7, pad=2.5, fontweight="bold" if title == "Baseline" else "normal")
        axes[1][0].text(
            0.5,
            -0.075,
            "Ground truth",
            transform=axes[1][0].transAxes,
            ha="center",
            va="top",
            fontsize=6.1,
        )
        axes[1][1].text(
            0.5,
            -0.075,
            "Ours",
            transform=axes[1][1].transAxes,
            ha="center",
            va="top",
            fontsize=6.1,
            fontweight="bold",
            color="#111111",
        )
        for axis in axes[1][1:]:
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color("#111111")
                spine.set_linewidth(0.7)

        case_short = str(record["case_id"]).rsplit("_", maxsplit=1)[-1]
        title = f"Case {case_short}, z={int(record['axial_index'])}"
        axes[0][0].text(
            -0.18,
            1.17,
            chr(ord("a") + case_index),
            transform=axes[0][0].transAxes,
            ha="left",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#111111",
            clip_on=False,
        )
        axes[0][2].text(
            0.5,
            1.17,
            title,
            transform=axes[0][2].transAxes,
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color="#111111",
            clip_on=False,
        )

    legend_handles = [
        Patch(facecolor=LABEL_COLORS[1], edgecolor="none", label="NCR/NET"),
        Patch(facecolor=LABEL_COLORS[3], edgecolor="none", label="Enhancing tumor"),
        Patch(facecolor=LABEL_COLORS[2], edgecolor="none", label="Edema"),
        Patch(facecolor=ERROR_COLORS[1], edgecolor="none", label="False positive"),
        Patch(facecolor=ERROR_COLORS[2], edgecolor="none", label="False negative"),
        Patch(facecolor=ERROR_COLORS[3], edgecolor="#999999", linewidth=0.3, label="Misclassification"),
    ]
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.49, 0.012),
        ncol=6,
        frameon=False,
        fontsize=6.1,
        handlelength=1.4,
        handleheight=0.85,
        columnspacing=1.0,
    )

    colorbar_axis = figure.add_axes([0.925, 0.30 if single_case else 0.285, 0.012, 0.45 if single_case else 0.44])
    colorbar = mpl.colorbar.ColorbarBase(colorbar_axis, cmap=uncertainty_cmap, norm=mpl.colors.Normalize(0, 1))
    colorbar.set_ticks([0, 1])
    colorbar.set_ticklabels(["Low", "High"])
    colorbar.ax.tick_params(labelsize=5.5, length=1.5, width=0.5)
    colorbar.set_label("Normalized uncertainty", fontsize=5.8, labelpad=2.0)
    colorbar.ax.yaxis.set_label_position("left")
    return figure


def write_source_data(
    path: Path,
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
    method_labels: tuple[str, str],
    scales: dict[str, float],
    percentile: float,
) -> None:
    source_manifest = manifest["source"]
    fieldnames = [
        "case_id",
        "axial_index_zero_based",
        "method",
        "WT_dice_full_volume",
        "TC_dice_full_volume",
        "ET_dice_full_volume",
        "mean_dice_full_volume",
        "mean_hd95_full_volume",
        "error_voxels_full_volume",
        "aleatoric_error_to_correct_ratio",
        "epistemic_error_to_correct_ratio",
        "WT_dice_displayed_slice",
        "TC_dice_displayed_slice",
        "ET_dice_displayed_slice",
        "mean_dice_displayed_slice",
        "error_voxels_displayed_slice",
        "aleatoric_error_to_correct_ratio_displayed_slice",
        "aleatoric_error_auc_displayed_slice",
        "aleatoric_display_mean_luminance",
        "epistemic_error_to_correct_ratio_displayed_slice",
        "epistemic_error_auc_displayed_slice",
        "epistemic_display_mean_luminance",
        "aleatoric_display_percentile",
        "aleatoric_display_vmax",
        "epistemic_display_percentile",
        "epistemic_display_vmax",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            arrays = record["arrays"]
            target = arrays["target"].astype(np.uint8)
            display_roi = uncertainty_display_roi(arrays, method_labels)
            for method_label in method_labels:
                metrics = case_metrics(source_manifest, method_label, str(record["case_id"]))
                prediction = arrays[f"{method_label}__pred"].astype(np.uint8)
                slice_dice = {
                    region: region_dice(prediction, target, classes)
                    for region, classes in REGION_CLASSES.items()
                }
                error_map = arrays[f"{method_label}__error_map"].astype(np.uint8)
                aleatoric_ratio, aleatoric_auc = uncertainty_localization_metrics(
                    arrays[f"{method_label}__aleatoric_uncertainty"], error_map, display_roi
                )
                epistemic_ratio, epistemic_auc = uncertainty_localization_metrics(
                    arrays[f"{method_label}__epistemic_uncertainty"], error_map, display_roi
                )
                writer.writerow(
                    {
                        "case_id": record["case_id"],
                        "axial_index_zero_based": record["axial_index"],
                        "method": method_label,
                        "WT_dice_full_volume": metrics["metrics"]["wt_dice"],
                        "TC_dice_full_volume": metrics["metrics"]["tc_dice"],
                        "ET_dice_full_volume": metrics["metrics"]["et_dice"],
                        "mean_dice_full_volume": metrics["metrics"]["mean_dice"],
                        "mean_hd95_full_volume": metrics["metrics"]["mean_hd95"],
                        "error_voxels_full_volume": metrics["error_voxels"],
                        "aleatoric_error_to_correct_ratio": metrics["aleatoric"]["error_to_correct_ratio"],
                        "epistemic_error_to_correct_ratio": metrics["epistemic"]["error_to_correct_ratio"],
                        "WT_dice_displayed_slice": slice_dice["WT"],
                        "TC_dice_displayed_slice": slice_dice["TC"],
                        "ET_dice_displayed_slice": slice_dice["ET"],
                        "mean_dice_displayed_slice": float(np.mean(list(slice_dice.values()))),
                        "error_voxels_displayed_slice": int(np.count_nonzero(error_map)),
                        "aleatoric_error_to_correct_ratio_displayed_slice": aleatoric_ratio,
                        "aleatoric_error_auc_displayed_slice": aleatoric_auc,
                        "aleatoric_display_mean_luminance": display_mean_luminance(
                            arrays[f"{method_label}__aleatoric_uncertainty"],
                            display_roi,
                            scales["aleatoric_uncertainty"],
                        ),
                        "epistemic_error_to_correct_ratio_displayed_slice": epistemic_ratio,
                        "epistemic_error_auc_displayed_slice": epistemic_auc,
                        "epistemic_display_mean_luminance": display_mean_luminance(
                            arrays[f"{method_label}__epistemic_uncertainty"],
                            display_roi,
                            scales["epistemic_uncertainty"],
                        ),
                        "aleatoric_display_percentile": percentile,
                        "aleatoric_display_vmax": scales["aleatoric_uncertainty"],
                        "epistemic_display_percentile": percentile,
                        "epistemic_display_vmax": scales["epistemic_uncertainty"],
                    }
                )


def write_readme(
    path: Path,
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
    scales: dict[str, float],
    percentile: float,
    stem: str,
    show_metrics: bool = True,
) -> None:
    source = manifest["source"]
    cases = ", ".join(f"{record['case_id']} (z={record['axial_index']})" for record in records)
    path.write_text(
        "\n".join(
            [
                "# Segmentation and uncertainty comparison",
                "",
                "## Figure contract",
                "",
                "- Core conclusion: Ours reduces segmentation error relative to the w/o-all baseline, while its MC uncertainty more accurately localizes the remaining error voxels.",
                (
                    "- Archetype: image plate plus quantitative annotations."
                    if show_metrics
                    else "- Archetype: qualitative image plate; numerical metrics are retained only in the source-data CSV."
                ),
                "- Backend: Python/matplotlib.",
                f"- Final size: 7.2 × {3.2 if len(records) == 1 else 5.35} inches (double-column width).",
                f"- Displayed cases: {cases}.",
                "- Blocks: Case 1 on top; Case 2 below.",
                "- Rows: baseline on top; Ours on bottom.",
                "- Columns: FLAIR/ground truth, segmentation, categorical error, aleatoric uncertainty, and epistemic uncertainty.",
                "",
                "## Inference contract",
                "",
                f"- MC samples: {source['mc_samples']}; seed: {source['mc_seed']}; trained dropout probability retained (no inference override).",
                f"- Sliding window: {source['window_size']} voxels; overlap: {source['overlap']}; AMP: {source['amp']}.",
                "- Aleatoric uncertainty: mean categorical entropy across MC-dropout predictions.",
                "- Epistemic uncertainty: mean class-probability variance across MC-dropout predictions.",
                "",
                "## Image-integrity record",
                "",
                "- Within each case, all panels use the same axial slice, brain crop, FLAIR normalization, orientation, and label colors.",
                "- FLAIR intensity is clipped at the 1st and 99.5th percentiles of nonzero slice voxels.",
                "- Segmentation masks and error voxels are not smoothed, edited, removed, or selectively enhanced.",
                "- Uncertainty display is restricted to a shared case-level ROI: a 5-pixel dilation of the union of GT, baseline prediction, and Ours prediction; the underlying uncertainty arrays remain unchanged.",
                f"- Within that ROI, each uncertainty type is clipped at its shared {percentile:g}th percentile across both methods and displayed cases, then mapped to [0, 1].",
                f"- Aleatoric display maximum: {scales['aleatoric_uncertainty']:.8g}.",
                f"- Epistemic display maximum: {scales['epistemic_uncertainty']:.8g}.",
                "",
                "## Reviewer-risk note",
                "",
                "The displayed cases are outcome-guided qualitative examples and are not a random sample. Both cases were selected to require improvement in displayed-slice WT/TC/ET Dice, fewer error voxels, and higher error-localization AUC for both uncertainty maps; all selection metrics are reported in the source-data CSV. The manuscript should pair this plate with the full-cohort metrics, disclose the case-selection criterion, and avoid interpreting display-normalized colors as calibrated probabilities.",
                "",
                "## Export bundle",
                "",
                f"- `{stem}.png`: 300-dpi preview.",
                f"- `{stem}.tiff`: 600-dpi submission raster.",
                f"- `{stem}.pdf` and `{stem}.svg`: editable text and layout.",
                f"- `{stem}_source_data.csv`: full-volume and displayed-slice metrics, uncertainty localization metrics, and display scales.",
                "",
            ]
        )
    )


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest, records = load_inputs(input_dir)
    available_methods = set(manifest["method_labels"])
    for label in (args.baseline_label, args.ours_label):
        if label not in available_methods:
            raise KeyError(f"Method '{label}' not found; available methods: {sorted(available_methods)}")
    if not records:
        raise ValueError("No slice records found")

    method_labels = (args.baseline_label, args.ours_label)
    scales = uncertainty_scales(records, method_labels, float(args.uncertainty_percentile))
    figure = build_figure(
        records,
        args.baseline_label,
        args.ours_label,
        scales,
        show_metrics=not args.hide_metrics,
    )
    stem_path = output_dir / args.stem
    figure.savefig(f"{stem_path}.png", dpi=300, facecolor=FIGURE_BACKGROUND)
    figure.savefig(f"{stem_path}.pdf", facecolor=FIGURE_BACKGROUND)
    figure.savefig(f"{stem_path}.svg", facecolor=FIGURE_BACKGROUND)
    figure.savefig(
        f"{stem_path}.tiff",
        dpi=600,
        facecolor=FIGURE_BACKGROUND,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(figure)
    tiff_path = Path(f"{stem_path}.tiff")
    with Image.open(tiff_path) as rgba_image:
        if rgba_image.mode == "RGBA":
            rgb_image = Image.new("RGB", rgba_image.size, FIGURE_BACKGROUND)
            rgb_image.paste(rgba_image, mask=rgba_image.getchannel("A"))
            rgb_image.save(tiff_path, dpi=(600, 600), compression="tiff_lzw")
    write_source_data(
        output_dir / f"{args.stem}_source_data.csv",
        manifest,
        records,
        method_labels,
        scales,
        float(args.uncertainty_percentile),
    )
    write_readme(
        output_dir / "README.md",
        manifest,
        records,
        scales,
        float(args.uncertainty_percentile),
        args.stem,
        show_metrics=not args.hide_metrics,
    )
    print(stem_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
