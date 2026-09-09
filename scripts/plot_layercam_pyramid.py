#!/usr/bin/env python3
"""Plot Baseline-versus-Ours decoder LayerCAM pyramids for selected slices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

SEGMENTATION_CMAP = ListedColormap(["#00000000", "#E31A1C", "#18C33E", "#FFD91A"])
SEGMENTATION_LEGEND = (
    Patch(facecolor="#18C33E", edgecolor="black", linewidth=0.35, label="Edema"),
    Patch(facecolor="#FFD91A", edgecolor="black", linewidth=0.35, label="Enhancing tumor"),
    Patch(
        facecolor="#E31A1C",
        edgecolor="black",
        linewidth=0.35,
        label="Necrotic & non-enhancing tumor",
    ),
)


def parse_method(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("method must be DISPLAY_LABEL=DIRECTORY_NAME")
    label, directory = value.split("=", maxsplit=1)
    return label.strip(), directory.strip()


def parse_case_slice(value: str) -> tuple[str, int]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("case slice must be CASE_ID=Z_INDEX")
    case_id, z_index = value.rsplit("=", maxsplit=1)
    return case_id.strip(), int(z_index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--method", action="append", type=parse_method, required=True)
    parser.add_argument("--case-slice", action="append", type=parse_case_slice, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--cmap", default="magma")
    parser.add_argument("--overlay-alpha", type=float, default=0.82)
    parser.add_argument("--show-localization-dice", action="store_true")
    return parser.parse_args()


def robust_normalize(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    finite = values[np.logical_and(mask, np.isfinite(values))]
    if finite.size == 0 or not np.any(finite > 0):
        return np.zeros_like(values, dtype=np.float32)
    low, high = np.percentile(finite, [1.0, 99.0])
    if high <= low:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def top_volume_dice(scores: np.ndarray, target: np.ndarray, brain: np.ndarray) -> float:
    score_values = np.asarray(scores[brain], dtype=np.float32)
    target_values = np.asarray(target[brain], dtype=bool)
    k = int(target_values.sum())
    if k == 0 or k > score_values.size or not np.any(score_values > 0):
        return 0.0
    selected = np.argpartition(score_values, -k)[-k:]
    return float(target_values[selected].sum() / k)


def brain_crop(mask: np.ndarray, margin: int = 4) -> tuple[slice, slice]:
    points = np.argwhere(mask)
    if points.size == 0:
        return slice(None), slice(None)
    y0, x0 = points.min(axis=0)
    y1, x1 = points.max(axis=0) + 1
    y0, x0 = max(0, y0 - margin), max(0, x0 - margin)
    y1, x1 = min(mask.shape[0], y1 + margin), min(mask.shape[1], x1 + margin)
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = max(0, cy - side // 2), max(0, cx - side // 2)
    y1, x1 = min(mask.shape[0], y0 + side), min(mask.shape[1], x0 + side)
    y0, x0 = max(0, y1 - side), max(0, x1 - side)
    return slice(y0, y1), slice(x0, x1)


def normalize_flair(flair: np.ndarray, brain: np.ndarray) -> np.ndarray:
    finite = flair[np.logical_and(brain, np.isfinite(flair))]
    low, high = np.percentile(finite, [1.0, 99.0])
    display = np.clip((flair - low) / max(high - low, 1e-8), 0.0, 1.0)
    display[~brain] = 0.0
    return display


def orient(image: np.ndarray) -> np.ndarray:
    return np.flipud(image)


def main() -> int:
    args = parse_args()
    if not 0.0 < args.overlay_alpha <= 1.0:
        raise ValueError("--overlay-alpha must be in (0, 1]")
    input_dir = args.input_dir.expanduser().resolve()
    output_prefix = args.output_prefix.expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    methods = args.method
    n_cases = len(args.case_slice)
    n_rows = n_cases * len(methods)

    first_case, first_z = args.case_slice[0]
    first_path = input_dir / "selected_slices" / methods[0][1] / f"{first_case}_z{first_z}.npz"
    with np.load(first_path) as first_data:
        layer_names = [str(value) for value in first_data["layer_names"]]
    titles = ["FLAIR", "GT", *layer_names]
    n_columns = len(titles)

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
    panel_width_mm = 22.2
    height_mm = 19.0 + n_rows * panel_width_mm
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    grid = fig.add_gridspec(
        n_rows,
        n_columns + 1,
        width_ratios=[1.0] * n_columns + [0.045],
        left=0.07,
        right=0.955,
        bottom=0.035,
        top=0.91,
        wspace=0.035,
        hspace=0.075,
    )

    image_handle = None
    qa_cases: list[dict[str, object]] = []
    for case_index, (case_id, z_index) in enumerate(args.case_slice):
        reference_path = input_dir / "selected_slices" / methods[0][1] / f"{case_id}_z{z_index}.npz"
        with np.load(reference_path) as reference:
            flair = reference["flair"].astype(np.float32)
            target = reference["target"].astype(np.uint8)
            brain = reference["brain_mask"].astype(bool)
        crop = brain_crop(brain)
        flair = flair[crop]
        target = target[crop]
        brain = brain[crop]
        flair_display = normalize_flair(flair, brain)
        case_qa: dict[str, object] = {"case_id": case_id, "z_index": z_index, "methods": {}}

        for method_index, (method_label, method_dir) in enumerate(methods):
            row = case_index * len(methods) + method_index
            case_path = input_dir / "selected_slices" / method_dir / f"{case_id}_z{z_index}.npz"
            with np.load(case_path) as data:
                names = [str(value) for value in data["layer_names"]]
                if names != layer_names:
                    raise RuntimeError(f"Layer mismatch in {case_path}")
                layercam = data["layercam"].astype(np.float32)[:, crop[0], crop[1]]

            axes = [fig.add_subplot(grid[row, column]) for column in range(n_columns)]
            axes[0].imshow(orient(flair_display), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[1].imshow(orient(flair_display), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            labels = np.ma.masked_where(orient(target) == 0, orient(target))
            axes[1].imshow(
                labels,
                cmap=SEGMENTATION_CMAP,
                vmin=0,
                vmax=3,
                alpha=0.88,
                interpolation="nearest",
            )

            localization: dict[str, float] = {}
            for layer_index, (layer_name, cam) in enumerate(zip(layer_names, layercam)):
                normalized = robust_normalize(cam, brain)
                alpha = np.where(normalized > 0.04, args.overlay_alpha * normalized**0.55, 0.0)
                ax = axes[layer_index + 2]
                ax.imshow(orient(flair_display), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                image_handle = ax.imshow(
                    orient(normalized),
                    cmap=args.cmap,
                    vmin=0,
                    vmax=1,
                    alpha=orient(alpha),
                    interpolation="bilinear",
                )
                oriented_target = orient(target > 0)
                ax.contour(oriented_target, levels=[0.5], colors="black", linewidths=1.15)
                ax.contour(oriented_target, levels=[0.5], colors="white", linewidths=0.55)
                dice = top_volume_dice(cam, target > 0, brain)
                localization[layer_name] = dice
                if args.show_localization_dice:
                    ax.text(
                        0.035,
                        0.045,
                        f"L-Dice {dice:.2f}",
                        transform=ax.transAxes,
                        color="white",
                        fontsize=5.1,
                        ha="left",
                        va="bottom",
                        bbox={"boxstyle": "round,pad=0.12", "facecolor": "black", "alpha": 0.58, "linewidth": 0},
                    )

            for column, ax in enumerate(axes):
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("#111111")
                    spine.set_linewidth(0.5)
                if row == 0:
                    stage_shape = ""
                    if column >= 2:
                        scale = 2 ** (len(layer_names) - (column - 2) - 1)
                        stage_shape = f"\n(1/{scale})" if scale > 1 else "\n(full res.)"
                    ax.set_title(titles[column] + stage_shape, fontsize=6.6, fontweight="bold", pad=2.5)

            axes[0].text(
                -0.075,
                0.5,
                method_label,
                transform=axes[0].transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontsize=6.5,
                fontweight="bold" if method_label.lower() == "ours" else "normal",
            )
            if method_index == 0:
                axes[0].text(
                    0.035,
                    0.965,
                    f"Case {case_index + 1}",
                    transform=axes[0].transAxes,
                    ha="left",
                    va="top",
                    color="white",
                    fontsize=5.8,
                    fontweight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.16",
                        "facecolor": "black",
                        "alpha": 0.62,
                        "linewidth": 0,
                    },
                )
            case_qa["methods"][method_label] = localization  # type: ignore[index]
        qa_cases.append(case_qa)

    if image_handle is None:
        raise RuntimeError("No LayerCAM was drawn")
    colorbar_axis = fig.add_subplot(grid[:, -1])
    colorbar = fig.colorbar(image_handle, cax=colorbar_axis)
    colorbar.set_ticks(np.linspace(0, 1, 6))
    colorbar.set_label("Normalized LayerCAM", fontsize=6.3, labelpad=3)
    colorbar.ax.tick_params(labelsize=5.7, width=0.45, length=2)
    colorbar.outline.set_linewidth(0.5)
    fig.legend(
        handles=SEGMENTATION_LEGEND,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.985),
        ncol=3,
        frameon=False,
        fontsize=6.4,
        handlelength=0.9,
        columnspacing=1.4,
    )

    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    qa = {
        "layercam_definition": "ReLU(sum_c(ReLU(dy/dA_c) * A_c))",
        "target_definition": "mean predicted WT probability inside input-derived brain mask",
        "ground_truth_used_for_layercam": False,
        "ground_truth_usage": "retrospective localization Dice and display contour only",
        "normalization": "independent 1st-99th percentile within brain per panel",
        "overlay_alpha": args.overlay_alpha,
        "colormap": args.cmap,
        "layer_names": layer_names,
        "cases": qa_cases,
    }
    output_prefix.with_name(output_prefix.name + "_qa.json").write_text(
        json.dumps(qa, indent=2), encoding="utf-8"
    )
    print(output_prefix.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
