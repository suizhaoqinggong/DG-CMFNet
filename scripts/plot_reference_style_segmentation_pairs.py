#!/usr/bin/env python3
"""Draw compact black-canvas BraTS segmentation plates in a reference-image style."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

SEGMENTATION_CMAP = ListedColormap(["#00000000", "#E31A1C", "#18C33E", "#FFD91A"])


def parse_case_slice(value: str) -> tuple[str, int]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("case must use CASE_ID=SLICE_INDEX")
    case_id, index = value.rsplit("=", maxsplit=1)
    return case_id.strip(), int(index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--baseline-label", default="baseline_wo_all")
    parser.add_argument("--ours-label", default="dgcmfnet_ablation")
    parser.add_argument("--case-slice", action="append", type=parse_case_slice, required=True)
    parser.add_argument("--slice-axis", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--overlay-alpha", type=float, default=0.84)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", default="brats2020_reference_style")
    return parser.parse_args()


def load_method_case(input_root: Path, method: str, case_id: str) -> dict[str, np.ndarray]:
    path = input_root / "source_predictions" / method / f"{case_id}.npz"
    with np.load(path) as loaded:
        return {key: loaded[key] for key in ("flair", "gt", "prediction")}


def take_slice(volume: np.ndarray, index: int, axis: int) -> np.ndarray:
    return np.take(volume, index, axis=axis)


def square_brain_crop(flair: np.ndarray, margin: int = 4) -> tuple[slice, slice]:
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
    display = np.clip((flair - low) / max(float(high - low), 1e-8), 0.0, 1.0)
    display[~brain] = 0.0
    return display.astype(np.float32)


def orient(array: np.ndarray) -> np.ndarray:
    return np.flipud(array)


def draw_panel(
    ax: plt.Axes,
    flair: np.ndarray,
    labels: np.ndarray | None = None,
    ground_truth: np.ndarray | None = None,
    *,
    alpha: float,
) -> None:
    ax.set_facecolor("black")
    ax.imshow(orient(flair), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    if labels is not None:
        oriented_labels = orient(labels)
        masked = np.ma.masked_where(oriented_labels == 0, oriented_labels)
        ax.imshow(masked, cmap=SEGMENTATION_CMAP, vmin=0, vmax=3, alpha=alpha, interpolation="nearest")
    if ground_truth is not None:
        outline = orient(ground_truth > 0).astype(np.uint8)
        ax.contour(outline, levels=[0.5], colors=["#111111"], linewidths=1.0)
        ax.contour(outline, levels=[0.5], colors=["#FFFFFF"], linewidths=0.45)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_bundle(fig: plt.Figure, prefix: Path) -> None:
    fig.savefig(prefix.with_suffix(".png"), dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0)
    fig.savefig(prefix.with_suffix(".svg"), facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0)
    fig.savefig(prefix.with_suffix(".pdf"), facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0)
    fig.savefig(
        prefix.with_suffix(".tiff"),
        dpi=600,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> int:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    rows: list[dict[str, object]] = []
    for case_id, slice_index in args.case_slice:
        baseline = load_method_case(input_root, args.baseline_label, case_id)
        ours = load_method_case(input_root, args.ours_label, case_id)
        if not np.array_equal(baseline["gt"], ours["gt"]):
            raise ValueError(f"Ground-truth mismatch for {case_id}")
        flair_raw = take_slice(baseline["flair"], slice_index, int(args.slice_axis))
        crop = square_brain_crop(flair_raw)
        rows.append(
            {
                "case_id": case_id,
                "slice_index": slice_index,
                "flair": normalize_flair(flair_raw[crop]),
                "gt": take_slice(baseline["gt"], slice_index, int(args.slice_axis))[crop].astype(np.uint8),
                "baseline": take_slice(
                    baseline["prediction"], slice_index, int(args.slice_axis)
                )[crop].astype(np.uint8),
                "ours": take_slice(ours["prediction"], slice_index, int(args.slice_axis))[crop].astype(np.uint8),
            }
        )

    n_rows = len(rows)

    # Exact reference-style plate: each row is FLAIR | DG-CMFNet overlay.
    reference_fig, reference_axes = plt.subplots(
        n_rows,
        2,
        figsize=(4.8, 2.0 * n_rows),
        facecolor="black",
        squeeze=False,
        gridspec_kw={"wspace": 0.10, "hspace": 0.12},
    )
    reference_fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    for row_index, row in enumerate(rows):
        draw_panel(reference_axes[row_index, 0], row["flair"], alpha=float(args.overlay_alpha))
        draw_panel(
            reference_axes[row_index, 1],
            row["flair"],
            row["ours"],
            alpha=float(args.overlay_alpha),
        )
    reference_prefix = output_dir / f"{args.stem}_ours_pairs"
    save_bundle(reference_fig, reference_prefix)
    plt.close(reference_fig)

    # Evidence-preserving companion: FLAIR | Baseline | DG-CMFNet with shared GT contours.
    comparison_fig, comparison_axes = plt.subplots(
        n_rows,
        3,
        figsize=(7.2, 2.0 * n_rows + 0.25),
        facecolor="black",
        squeeze=False,
        gridspec_kw={"wspace": 0.055, "hspace": 0.11},
    )
    comparison_fig.subplots_adjust(left=0, right=1, bottom=0, top=0.93)
    for row_index, row in enumerate(rows):
        draw_panel(comparison_axes[row_index, 0], row["flair"], alpha=float(args.overlay_alpha))
        draw_panel(
            comparison_axes[row_index, 1],
            row["flair"],
            row["baseline"],
            row["gt"],
            alpha=float(args.overlay_alpha),
        )
        draw_panel(
            comparison_axes[row_index, 2],
            row["flair"],
            row["ours"],
            row["gt"],
            alpha=float(args.overlay_alpha),
        )
        if row_index == 0:
            for ax, title in zip(comparison_axes[row_index], ("FLAIR", "Baseline", "DG-CMFNet")):
                ax.set_title(title, color="white", fontsize=7, fontweight="bold", pad=3)
    comparison_prefix = output_dir / f"{args.stem}_comparison"
    save_bundle(comparison_fig, comparison_prefix)
    plt.close(comparison_fig)

    qa = {
        "core_conclusion": "DG-CMFNet predictions more closely follow the ground-truth tumor extent than the baseline.",
        "archetype": "black-canvas image plate",
        "backend": "Python/matplotlib",
        "cases": [
            {"case_id": str(row["case_id"]), "slice_index": int(row["slice_index"])} for row in rows
        ],
        "slice_axis": int(args.slice_axis),
        "display": {
            "flair_normalization": "1st-99th percentile inside the brain; identical within each row",
            "same_crop_across_methods": True,
            "overlay_alpha": float(args.overlay_alpha),
            "comparison_white_contour": "ground-truth whole-tumor boundary",
            "reference_plate_columns": ["FLAIR", "DG-CMFNet prediction"],
            "comparison_plate_columns": ["FLAIR", "Baseline prediction", "DG-CMFNet prediction"],
        },
        "exports": ["PNG 300 dpi", "TIFF 600 dpi LZW", "SVG", "PDF"],
    }
    (output_dir / f"{args.stem}_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(reference_prefix)
    print(comparison_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
