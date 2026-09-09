#!/usr/bin/env python3
"""Draw the manuscript figure summarizing DG-CMFNet's target challenges."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 183.0
FIGURE_HEIGHT_MM = 78.0

INK = "#202731"
MUTED = "#5E6875"
HAIRLINE = "#CBD2DB"
WHITE = "#FFFFFF"

BLUE = "#315B96"
BLUE_LIGHT = "#F3F7FC"
CORAL = "#B84E5B"
CORAL_LIGHT = "#FFF6F6"
VIOLET = "#74569A"
VIOLET_LIGHT = "#F8F5FC"

LABEL_COLORS = {
    1: "#F03B43",  # NCR/NET
    2: "#2ED34F",  # edema
    3: "#FFD51F",  # enhancing tumor
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", default="dgcmfnet_challenges")
    return parser.parse_args()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def normalize_mri(image: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(brain_mask, dtype=bool)
    values = np.asarray(image, dtype=float)[mask]
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("MRI slice has an empty brain mask")
    low, high = np.percentile(values, [1.0, 99.0])
    if high <= low:
        raise ValueError("MRI display percentile range is degenerate")
    result = np.clip((np.asarray(image, dtype=float) - low) / (high - low), 0.0, 1.0)
    result[~mask] = 0.0
    return result


def square_crop(mask: np.ndarray, pad: int = 8) -> Tuple[slice, slice]:
    rows, cols = np.where(mask)
    if rows.size == 0:
        raise ValueError("Cannot crop an empty mask")
    r0, r1 = max(0, int(rows.min()) - pad), min(mask.shape[0], int(rows.max()) + pad + 1)
    c0, c1 = max(0, int(cols.min()) - pad), min(mask.shape[1], int(cols.max()) + pad + 1)
    height, width = r1 - r0, c1 - c0
    side = max(height, width)
    r_center = (r0 + r1) // 2
    c_center = (c0 + c1) // 2
    r0 = max(0, min(mask.shape[0] - side, r_center - side // 2))
    c0 = max(0, min(mask.shape[1] - side, c_center - side // 2))
    return slice(r0, r0 + side), slice(c0, c0 + side)


def rotate_crop(array: np.ndarray, crop: Tuple[slice, slice]) -> np.ndarray:
    return np.rot90(np.asarray(array)[crop])


def segmentation_rgba(segmentation: np.ndarray, alpha: float = 0.78) -> np.ndarray:
    seg = np.asarray(segmentation)
    rgba = np.zeros((*seg.shape, 4), dtype=float)
    for label, color in LABEL_COLORS.items():
        rgba[seg == label, :3] = mpl.colors.to_rgb(color)
        rgba[seg == label, 3] = alpha
    return rgba


def card(fig: Figure, x: float, y: float, w: float, h: float, edge: str, face: str, number: str, title: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.025",
        transform=fig.transFigure,
        facecolor=face,
        edgecolor=edge,
        linewidth=1.1,
        zorder=-10,
    )
    fig.add_artist(patch)
    number_box = FancyBboxPatch(
        (x + 0.011, y + h - 0.078),
        0.029,
        0.064,
        boxstyle="round,pad=0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=edge,
        edgecolor="none",
        zorder=20,
    )
    fig.add_artist(number_box)
    fig.text(
        x + 0.0255,
        y + h - 0.046,
        number,
        ha="center",
        va="center",
        color=WHITE,
        fontsize=6.2,
        weight="bold",
        zorder=25,
    )
    fig.text(x + 0.049, y + h - 0.046, title, ha="left", va="center", color=edge, fontsize=7.5, weight="bold")


def image_axis(fig: Figure, bounds: Sequence[float]) -> Axes:
    ax = fig.add_axes(bounds)
    ax.set_axis_off()
    ax.set_facecolor("black")
    return ax


def draw_panel_a(fig: Figure, data: Dict[str, np.ndarray], bounds: Tuple[float, float, float, float]) -> None:
    x, y, w, h = bounds
    modalities = [
        ("T1", "case044_t1", "#6E87A8"),
        ("T1ce", "case044_t1ce", "#D98A62"),
        ("T2", "case044_t2", "#5E9A8C"),
        ("FLAIR", "case044_flair", "#9A72A7"),
    ]
    brain = data["case044_brain_mask"].astype(bool)
    crop = square_crop(brain, pad=2)

    img_w = 0.078
    img_h = 0.205
    x_positions = [x + 0.042, x + 0.146]
    y_positions = [y + 0.405, y + 0.165]
    axes = []
    for index, (name, key, color) in enumerate(modalities):
        col, row = index % 2, index // 2
        ax = image_axis(fig, [x_positions[col], y_positions[row], img_w, img_h])
        image = rotate_crop(normalize_mri(data[key], brain), crop)
        ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(1.0)
        ax.set_title(name, fontsize=6.4, color=INK, pad=1.5, weight="bold")
        axes.append(ax)

    # A small network of solid and dashed links communicates non-uniform,
    # complementary modality relationships without implying measured weights.
    centers = []
    for ax in axes:
        pos = ax.get_position()
        centers.append((pos.x0 + pos.width / 2, pos.y0 + pos.height / 2))
    connections = [(0, 1, "-"), (0, 2, "--"), (1, 3, "--"), (2, 3, "-")]
    for start, end, style in connections:
        arrow = FancyArrowPatch(
            centers[start],
            centers[end],
            transform=fig.transFigure,
            arrowstyle="<->",
            mutation_scale=6,
            linewidth=0.8,
            linestyle=style,
            color=BLUE,
            alpha=0.85,
            zorder=15,
        )
        fig.add_artist(arrow)

    ribbon_y = y + 0.075
    fig.text(x + w / 2 - 0.014, ribbon_y + 0.038, "Fine voxel cues", ha="right", va="center", fontsize=5.7, color=INK)
    fig.text(x + w / 2, ribbon_y + 0.038, "  ↔  ", ha="center", va="center", fontsize=8.5, color=BLUE, weight="bold")
    fig.text(x + w / 2 + 0.014, ribbon_y + 0.038, "Global context", ha="left", va="center", fontsize=5.7, color=INK)
    fig.text(
        x + w / 2,
        y + 0.035,
        "Complementary contrast; non-uniform relationships",
        ha="center",
        va="center",
        fontsize=5.5,
        color=MUTED,
    )


def draw_panel_b(fig: Figure, data: Dict[str, np.ndarray], bounds: Tuple[float, float, float, float]) -> None:
    x, y, w, h = bounds
    examples = [
        ("case044_model", "Small focus"),
        ("case050", "Irregular core"),
        ("case098", "Diffuse edema"),
    ]
    img_w = 0.082
    img_h = 0.255
    x_positions = [x + 0.024, x + 0.116, x + 0.208]
    for (prefix, label), x_pos in zip(examples, x_positions):
        flair = data[f"{prefix}_flair"]
        target = data[f"{prefix}_target"]
        brain = data[f"{prefix}_brain_mask"].astype(bool)
        crop = square_crop(brain, pad=2)
        ax = image_axis(fig, [x_pos, y + 0.285, img_w, img_h])
        ax.imshow(rotate_crop(normalize_mri(flair, brain), crop), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.imshow(segmentation_rgba(rotate_crop(target, crop), alpha=0.76), interpolation="nearest")
        ax.set_title(label, fontsize=5.8, color=INK, pad=1.6, weight="bold")

    # BraTS disjoint-label legend.
    legend_y = y + 0.236
    items = [("NCR/NET", 1), ("Edema", 2), ("ET", 3)]
    item_x = [x + 0.047, x + 0.137, x + 0.216]
    for (label, code), x_pos in zip(items, item_x):
        fig.add_artist(
            Rectangle(
                (x_pos, legend_y - 0.007),
                0.012,
                0.014,
                transform=fig.transFigure,
                facecolor=LABEL_COLORS[code],
                edgecolor="none",
                zorder=20,
            )
        )
        fig.text(x_pos + 0.016, legend_y, label, ha="left", va="center", fontsize=5.1, color=MUTED)

    arrow = FancyArrowPatch(
        (x + 0.045, y + 0.125),
        (x + w - 0.045, y + 0.125),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.2,
        color=CORAL,
        alpha=0.92,
    )
    fig.add_artist(arrow)
    fig.text(x + 0.045, y + 0.158, "small / compact", ha="left", va="center", fontsize=5.5, color=MUTED)
    fig.text(x + w - 0.045, y + 0.158, "large / diffuse", ha="right", va="center", fontsize=5.5, color=MUTED)
    fig.text(
        x + w / 2,
        y + 0.055,
        "Strong variation in size, shape, location and composition",
        ha="center",
        va="center",
        fontsize=5.5,
        color=MUTED,
    )


def tumor_crop(mask: np.ndarray, pad: int = 14) -> Tuple[slice, slice]:
    return square_crop(np.asarray(mask) > 0, pad=pad)


def draw_panel_c(fig: Figure, data: Dict[str, np.ndarray], bounds: Tuple[float, float, float, float]) -> None:
    x, y, w, h = bounds
    flair = data["case098_flair"]
    target = data["case098_target"]
    brain = data["case098_brain_mask"].astype(bool)
    prediction = data["case098_ours__pred"]
    aleatoric = np.asarray(data["case098_ours__aleatoric_uncertainty"], dtype=float)
    epistemic = np.asarray(data["case098_ours__epistemic_uncertainty"], dtype=float)
    crop = tumor_crop(target, pad=18)

    mri_crop = rotate_crop(normalize_mri(flair, brain), crop)
    target_crop = rotate_crop(target, crop)
    prediction_crop = rotate_crop(prediction, crop)
    brain_crop = rotate_crop(brain, crop)

    # Put the segmentation result above the two uncertainty outputs so the
    # panel reads as one prediction branching into complementary confidence
    # estimates, following the visual grammar in uncertainty-aware networks.
    ax_prediction = image_axis(fig, [x + 0.103, y + 0.500, 0.100, 0.255])
    ax_prediction.imshow(mri_crop, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax_prediction.imshow(segmentation_rgba(prediction_crop, alpha=0.82), interpolation="nearest")
    ax_prediction.contour(target_crop > 0, levels=[0.5], colors=["#31C5D7"], linewidths=0.9)
    ax_prediction.set_title("Prediction at weak margin", fontsize=5.7, color=INK, pad=1.8, weight="bold")

    def uncertainty_panel(array: np.ndarray, axis_bounds: Sequence[float], title: str, subtitle: str) -> None:
        ax = image_axis(fig, axis_bounds)
        array_crop = rotate_crop(array, crop)
        finite = array[brain & np.isfinite(array)]
        high = float(np.percentile(finite, 99.5)) if finite.size else 1.0
        high = max(high, np.finfo(float).eps)
        displayed = np.clip(array_crop / high, 0.0, 1.0)
        displayed[~brain_crop] = 0.0
        ax.imshow(displayed, cmap="magma", norm=Normalize(0, 1), interpolation="nearest")
        ax.contour(target_crop > 0, levels=[0.5], colors=["#31C5D7"], linewidths=0.65, alpha=0.9)
        ax.set_title(
            title,
            fontsize=5.7,
            color=INK,
            pad=1.8,
            weight="bold",
            bbox={"facecolor": VIOLET_LIGHT, "edgecolor": "none", "pad": 0.5},
        )
        pos = ax.get_position()
        fig.text(
            pos.x0 + pos.width / 2,
            pos.y0 - 0.014,
            subtitle,
            ha="center",
            va="top",
            fontsize=5.0,
            color=MUTED,
        )

    uncertainty_panel(
        aleatoric,
        [x + 0.032, y + 0.145, 0.100, 0.230],
        "Aleatoric",
        "data / boundary ambiguity",
    )
    uncertainty_panel(
        epistemic,
        [x + 0.174, y + 0.145, 0.100, 0.230],
        "Epistemic",
        "model uncertainty",
    )

    junction_x = x + w / 2
    left_target_x = x + 0.082
    right_target_x = x + 0.224
    split_y = y + 0.465
    target_y = y + 0.405
    fig.add_artist(
        mpl.lines.Line2D(
            [junction_x, junction_x],
            [y + 0.498, split_y],
            transform=fig.transFigure,
            linewidth=1.55,
            color=VIOLET,
            solid_capstyle="round",
            clip_on=False,
            zorder=35,
        )
    )
    fig.add_artist(
        mpl.lines.Line2D(
            [left_target_x, right_target_x],
            [split_y, split_y],
            transform=fig.transFigure,
            linewidth=1.55,
            color=VIOLET,
            solid_capstyle="round",
            clip_on=False,
            zorder=35,
        )
    )
    for endpoint_x in (left_target_x, right_target_x):
        fig.add_artist(
            FancyArrowPatch(
                (endpoint_x, split_y),
                (endpoint_x, target_y),
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=14,
                linewidth=1.55,
                color=VIOLET,
                shrinkA=0,
                shrinkB=0,
                clip_on=False,
                zorder=35,
            )
        )
    fig.text(
        junction_x + 0.015,
        y + 0.480,
        "MC dropout",
        ha="left",
        va="center",
        fontsize=5.0,
        color=VIOLET,
        weight="bold",
        zorder=40,
    )

    # The shared bar communicates relative spatial concentration. Each map is
    # independently normalized for display and is not a calibrated risk score.
    gradient_ax = fig.add_axes([x + 0.102, y + 0.084, 0.102, 0.015])
    gradient_ax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap="magma", vmin=0, vmax=1)
    gradient_ax.set_xticks([])
    gradient_ax.set_yticks([])
    for spine in gradient_ax.spines.values():
        spine.set_visible(False)
    fig.text(x + 0.096, y + 0.092, "low", ha="right", va="center", fontsize=5.0, color=MUTED)
    fig.text(x + 0.210, y + 0.092, "high", ha="left", va="center", fontsize=5.0, color=MUTED)

    fig.text(
        x + w / 2,
        y + 0.030,
        "A mask alone cannot separate data ambiguity\nfrom model uncertainty",
        ha="center",
        va="center",
        fontsize=5.0,
        color=MUTED,
        linespacing=1.12,
    )


def save_figure(fig: Figure, output_dir: Path, stem: str) -> Iterable[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "svg": output_dir / f"{stem}.svg",
        "pdf": output_dir / f"{stem}.pdf",
        "png": output_dir / f"{stem}.png",
        "tiff": output_dir / f"{stem}.tiff",
    }
    fig.savefig(paths["svg"], bbox_inches=None, facecolor=WHITE)
    fig.savefig(paths["pdf"], bbox_inches=None, facecolor=WHITE)
    fig.savefig(paths["png"], dpi=300, bbox_inches=None, facecolor=WHITE)
    fig.savefig(paths["tiff"], dpi=600, bbox_inches=None, facecolor=WHITE, pil_kwargs={"compression": "tiff_lzw"})
    return paths.values()


def main() -> None:
    args = parse_args()
    configure_style()
    with np.load(args.source) as loaded:
        data = {key: np.asarray(loaded[key]) for key in loaded.files}

    fig = plt.figure(
        figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH),
        facecolor=WHITE,
    )
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_axis_off()

    panels = [
        (0.018, 0.055, 0.306, 0.89, BLUE, BLUE_LIGHT, "1", "Cross-modal dual-scale context"),
        (0.347, 0.055, 0.306, 0.89, CORAL, CORAL_LIGHT, "2", "Tumor heterogeneity"),
        (0.676, 0.055, 0.306, 0.89, VIOLET, VIOLET_LIGHT, "3", "Boundary ambiguity & reliability"),
    ]
    for panel in panels:
        card(fig, *panel)

    draw_panel_a(fig, data, panels[0][:4])
    draw_panel_b(fig, data, panels[1][:4])
    draw_panel_c(fig, data, panels[2][:4])

    outputs = save_figure(fig, args.output_dir, args.stem)
    plt.close(fig)
    for output in outputs:
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
