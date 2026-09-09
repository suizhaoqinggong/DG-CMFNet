#!/usr/bin/env python3
"""Plot a Fig. 8-style axial feature-response comparison grid.

Inputs are the ``.npz`` case volumes written by
``scripts/export_feature_map_analysis.py``.  Every method is shown for the
same case, axial slice, crop, colour map, and normalization range.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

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
    if not label.strip() or not directory.strip():
        raise argparse.ArgumentTypeError("method label and directory must be non-empty")
    return label.strip(), directory.strip()


def parse_case_slice(value: str) -> tuple[str, int | None]:
    if "=" not in value:
        return value.strip(), None
    case_id, index = value.rsplit("=", maxsplit=1)
    index = index.strip().lower()
    return case_id.strip(), None if index == "auto" else int(index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--method",
        action="append",
        type=parse_method,
        required=True,
        help="Repeat as DISPLAY_LABEL=DIRECTORY_NAME, e.g. 'Baseline=baseline'",
    )
    parser.add_argument(
        "--case-slice",
        action="append",
        type=parse_case_slice,
        required=True,
        help="Repeat as CASE_ID=Z_INDEX; use CASE_ID=auto to select maximum tumor area",
    )
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument(
        "--map-key",
        choices=("foreground_cam", "foreground_evidence", "feature_rms"),
        default="foreground_cam",
    )
    parser.add_argument(
        "--normalization",
        choices=("shared", "independent"),
        default="shared",
        help="Shared is recommended for honest between-method intensity comparison",
    )
    parser.add_argument(
        "--cmap",
        default="magma",
        help="Use 'jet' to match the reference figure; 'magma' is the publication-safe default",
    )
    parser.add_argument(
        "--legacy-transposed",
        action="store_true",
        help="Undo the axis transpose used by exports created before 2026-08-14",
    )
    parser.add_argument(
        "--positive-only",
        action="store_true",
        help="Apply ReLU to the response map so only positive foreground evidence is displayed",
    )
    parser.add_argument(
        "--mask-outside-brain",
        action="store_true",
        help="Set response values outside the brain mask to zero",
    )
    parser.add_argument(
        "--titles-position",
        choices=("top", "bottom"),
        default="top",
        help="Place column labels above or below the image grid",
    )
    parser.add_argument(
        "--hide-row-labels",
        "--hide-row-numbers",
        dest="hide_row_labels",
        action="store_true",
        help="Hide the lowercase panel labels shown at the left of each row",
    )
    parser.add_argument(
        "--compact-reference-layout",
        action="store_true",
        help="Use a compact multi-row aspect ratio similar to the reference ablation figure",
    )
    parser.add_argument("--crop-to-brain", action="store_true")
    return parser.parse_args()


def restore_volume_order(array: np.ndarray, legacy_transposed: bool) -> np.ndarray:
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got {array.shape}")
    if legacy_transposed:
        return np.transpose(array, (2, 0, 1))
    return array


def robust_limits(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(finite, [1.0, 99.0])
    if high <= low:
        high = low + 1e-8
    return float(low), float(high)


def normalize(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip((values - low) / max(high - low, 1e-8), 0.0, 1.0)


def brain_crop(mask: np.ndarray, margin: int = 4) -> tuple[slice, slice]:
    points = np.argwhere(mask)
    if points.size == 0:
        return slice(0, mask.shape[0]), slice(0, mask.shape[1])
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


def orient(image: np.ndarray) -> np.ndarray:
    """Match the existing manuscript figures' upright display convention."""
    return np.flipud(image)


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_prefix = args.output_prefix.expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    methods: list[tuple[str, Path]] = [
        (label, input_dir / directory) for label, directory in args.method
    ]
    n_rows = len(args.case_slice)
    n_image_columns = 2 + len(methods)
    width_mm = 183.0
    if args.compact_reference_layout:
        usable_width_mm = width_mm * (0.94 - 0.035)
        panel_width_mm = usable_width_mm / (n_image_columns + 0.055)
        height_mm = 21.0 + panel_width_mm * n_rows
    else:
        height_mm = 12.0 + 35.0 * n_rows
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    grid_bottom = 0.085 if args.titles_position == "bottom" else 0.045
    grid = fig.add_gridspec(
        n_rows,
        n_image_columns + 1,
        width_ratios=[1.0] * n_image_columns + [0.055],
        left=0.035,
        right=0.94,
        bottom=grid_bottom,
        top=0.86,
        wspace=0.035,
        hspace=0.075,
    )

    image_handle = None
    selected_slices: dict[str, int] = {}
    for row, (case_id, requested_slice) in enumerate(args.case_slice):
        case_data: list[dict[str, np.ndarray]] = []
        for _label, method_dir in methods:
            case_path = method_dir / "cases" / f"{case_id}.npz"
            with np.load(case_path) as data:
                required = ("flair", "target", "brain_mask", args.map_key)
                missing = [key for key in required if key not in data]
                if missing:
                    raise KeyError(f"{case_path} is missing arrays: {missing}")
                case_data.append(
                    {
                        key: restore_volume_order(data[key], args.legacy_transposed)
                        for key in required
                    }
                )

        reference = case_data[0]
        z_index = requested_slice
        if z_index is None:
            tumor_area = (reference["target"] > 0).sum(axis=(1, 2))
            z_index = int(np.argmax(tumor_area))
        if not 0 <= z_index < reference["target"].shape[0]:
            raise IndexError(f"{case_id}: z={z_index} is outside the axial volume")
        selected_slices[case_id] = z_index

        flair = reference["flair"][z_index]
        target = reference["target"][z_index]
        brain = reference["brain_mask"][z_index].astype(bool)
        crop = brain_crop(brain) if args.crop_to_brain else (slice(None), slice(None))
        flair, target, brain = flair[crop], target[crop], brain[crop]
        mri_low, mri_high = robust_limits(flair[brain])
        flair_display = normalize(flair, mri_low, mri_high)
        if args.mask_outside_brain:
            flair_display[~brain] = 0.0

        response_slices = []
        for data in case_data:
            response = data[args.map_key][z_index][crop].astype(np.float32, copy=True)
            if args.positive_only:
                response = np.maximum(response, 0.0)
            if args.mask_outside_brain:
                response[~brain] = 0.0
            response_slices.append(response)
        if args.normalization == "shared":
            pooled = np.concatenate([response[brain] for response in response_slices])
            shared_low, shared_high = robust_limits(pooled)
            responses = [normalize(response, shared_low, shared_high) for response in response_slices]
        else:
            responses = []
            for response in response_slices:
                low, high = robust_limits(response[brain])
                responses.append(normalize(response, low, high))

        axes = [fig.add_subplot(grid[row, column]) for column in range(n_image_columns)]
        axes[0].imshow(orient(flair_display), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1].imshow(orient(flair_display), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        labels = np.ma.masked_where(orient(target) == 0, orient(target))
        axes[1].imshow(labels, cmap=SEGMENTATION_CMAP, vmin=0, vmax=3, alpha=0.88, interpolation="nearest")
        for ax, response in zip(axes[2:], responses):
            image_handle = ax.imshow(
                orient(response),
                cmap=args.cmap,
                vmin=0,
                vmax=1,
                interpolation="bilinear",
            )

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#111111")
                spine.set_linewidth(0.55)
        if not args.hide_row_labels:
            axes[0].text(
                -0.055,
                0.5,
                chr(ord("a") + row),
                transform=axes[0].transAxes,
                ha="right",
                va="center",
                fontsize=7,
                fontweight="bold",
            )
        titles = ["FLAIR", "GT", *[label for label, _path in methods]]
        if args.titles_position == "top" and row == 0:
            for ax, title in zip(axes, titles):
                ax.set_title(title, fontsize=7.2, fontweight="bold", pad=3)
        if args.titles_position == "bottom" and row == n_rows - 1:
            for ax, title in zip(axes, titles):
                ax.set_xlabel(title, fontsize=7.2, fontweight="bold", labelpad=3)

    if image_handle is None:
        raise RuntimeError("No response map was drawn")
    colorbar_axis = fig.add_subplot(grid[:, -1])
    colorbar = fig.colorbar(image_handle, cax=colorbar_axis)
    colorbar.set_ticks(np.linspace(0, 1, 6))
    colorbar.ax.tick_params(labelsize=6, width=0.5, length=2)
    colorbar.outline.set_linewidth(0.55)
    fig.legend(
        handles=SEGMENTATION_LEGEND,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.985),
        ncol=3,
        frameon=False,
        fontsize=7,
        handlelength=1.0,
        handleheight=1.0,
        columnspacing=1.6,
    )

    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    qa = {
        "map_key": args.map_key,
        "normalization": args.normalization,
        "normalization_percentiles": [1.0, 99.0],
        "normalization_scope": "all methods within each case" if args.normalization == "shared" else "each panel",
        "selected_axial_slices": selected_slices,
        "legacy_axis_correction": bool(args.legacy_transposed),
        "positive_only_relu": bool(args.positive_only),
        "outside_brain_masked": bool(args.mask_outside_brain),
        "titles_position": args.titles_position,
        "row_labels": [chr(ord("a") + row) for row in range(n_rows)],
        "row_labels_visible": not args.hide_row_labels,
        "compact_reference_layout": bool(args.compact_reference_layout),
        "methods": [label for label, _path in methods],
        "colormap": args.cmap,
    }
    output_prefix.with_name(output_prefix.name + "_qa.json").write_text(
        json.dumps(qa, indent=2), encoding="utf-8"
    )
    print(output_prefix.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
