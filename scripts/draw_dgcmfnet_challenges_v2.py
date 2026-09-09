#!/usr/bin/env python3
"""Draw the DG-CMFNet challenges figure (v2, isometric-cube style).

Three challenge cards mirror the paper introduction: complex cross-modal
correlations, tumor heterogeneity, and boundary ambiguity with prediction
reliability. All imagery is drawn from real BraTS 2020 volumes stored in the
v2 challenges source-data archive.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D

MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 183.0
FIGURE_HEIGHT_MM = 72.0

INK = "#202731"
MUTED = "#5E6875"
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
CONTOUR_CYAN = "#31C5D7"

KX = 1.0 / FIGURE_WIDTH_MM
KY = 1.0 / FIGURE_HEIGHT_MM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", default="dgcmfnet_challenges_v2")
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
            "legend.frameon": False,
        }
    )


def fx(x_mm: float) -> float:
    return x_mm * KX


def fy(y_mm: float) -> float:
    return y_mm * KY


def ftext(fig: Figure, x_mm: float, y_mm: float, text: str, **kwargs) -> None:
    fig.text(fx(x_mm), fy(y_mm), text, transform=fig.transFigure, **kwargs)


def normalize_mri(image: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(brain_mask, dtype=bool)
    values = np.asarray(image, dtype=float)[mask]
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("MRI plane has an empty brain mask")
    low, high = np.percentile(values, [1.0, 99.0])
    if high <= low:
        raise ValueError("MRI display percentile range is degenerate")
    result = np.clip((np.asarray(image, dtype=float) - low) / (high - low), 0.0, 1.0)
    result[~mask] = 0.0
    return result


def compose_rgb(gray: np.ndarray, seg: Optional[np.ndarray] = None, labels: Sequence[int] = (), alpha: float = 0.85) -> np.ndarray:
    rgb = np.repeat(np.clip(gray, 0.0, 1.0)[..., None], 3, axis=2)
    if seg is not None:
        for code in labels:
            color = mpl.colors.to_rgb(LABEL_COLORS[code])
            mask = np.asarray(seg) == code
            for channel in range(3):
                plane = rgb[..., channel]
                plane[mask] = (1.0 - alpha) * plane[mask] + alpha * color[channel]
    return rgb


# ---------------------------------------------------------------------------
# Isometric cube rendering
# ---------------------------------------------------------------------------


def _draw_face(canvas: Axes, image: np.ndarray, transform: Affine2D, shade: Optional[float]) -> None:
    # The affine maps the unit face square into figure-fraction coordinates, so
    # it must be composed with the figure transform to reach display space.
    full_transform = transform + canvas.figure.transFigure
    canvas.imshow(
        image,
        extent=(0, 1, 0, 1),
        transform=full_transform,
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        interpolation="bilinear",
        zorder=10,
    )
    if shade:
        canvas.add_patch(
            Rectangle(
                (0, 0),
                1,
                1,
                transform=full_transform,
                facecolor="black",
                alpha=shade,
                edgecolor="none",
                zorder=11,
            )
        )


def iso_cube(
    canvas: Axes,
    front: np.ndarray,
    right: np.ndarray,
    top: np.ndarray,
    x_mm: float,
    y_mm: float,
    size_mm: float = 11.0,
    depth_mm: Tuple[float, float] = (4.4, 2.9),
    shade_top: float = 0.28,
    shade_right: float = 0.42,
    edge: bool = True,
) -> Tuple[float, float]:
    """Draw one isometric cube; returns the figure-fraction center of the front face."""
    x, y = fx(x_mm), fy(y_mm)
    w, h = size_mm * KX, size_mm * KY
    dx, dy = depth_mm[0] * KX, depth_mm[1] * KY

    _draw_face(canvas, front, Affine2D.from_values(w, 0, 0, h, x, y), None)
    _draw_face(canvas, top, Affine2D.from_values(w, 0, dx, dy, x, y + h), shade_top)
    _draw_face(canvas, right, Affine2D.from_values(dx, dy, 0, h, x + w, y), shade_right)

    if edge:
        hexagon = [
            (x, y),
            (x, y + h),
            (x + dx, y + h + dy),
            (x + w + dx, y + h + dy),
            (x + w + dx, y + dy),
            (x + w, y),
        ]
        canvas.add_patch(
            Polygon(hexagon, closed=True, fill=False, edgecolor="#40474F", linewidth=0.55, alpha=0.65, zorder=12)
        )
    return x + w / 2, y + h / 2


# ---------------------------------------------------------------------------
# Card scaffolding
# ---------------------------------------------------------------------------


def card(fig: Figure, x_mm: float, y_mm: float, w_mm: float, h_mm: float, edge: str, face: str, title_lines: Sequence[str]) -> None:
    fig.add_artist(
        FancyBboxPatch(
            (fx(x_mm), fy(y_mm)),
            w_mm * KX,
            h_mm * KY,
            boxstyle="round,pad=0.006,rounding_size=0.025",
            transform=fig.transFigure,
            facecolor=face,
            edgecolor=edge,
            linewidth=1.1,
            zorder=-10,
        )
    )
    for offset, line in enumerate(title_lines):
        ftext(
            fig,
            x_mm + 5.0,
            y_mm + h_mm - 7.4 - offset * 3.9,
            line,
            ha="left",
            va="center",
            color=edge,
            fontsize=7.4,
            weight="bold",
        )


def square_crop(mask: np.ndarray, pad: int = 4) -> Tuple[slice, slice]:
    rows, cols = np.where(mask)
    if rows.size == 0:
        raise ValueError("Cannot crop an empty mask")
    r0, r1 = max(0, int(rows.min()) - pad), min(mask.shape[0], int(rows.max()) + pad + 1)
    c0, c1 = max(0, int(cols.min()) - pad), min(mask.shape[1], int(cols.max()) + pad + 1)
    height, width = r1 - r0, c1 - c0
    side = max(height, width)
    r_center, c_center = (r0 + r1) // 2, (c0 + c1) // 2
    r0 = max(0, min(mask.shape[0] - side, r_center - side // 2))
    c0 = max(0, min(mask.shape[1] - side, c_center - side // 2))
    return slice(r0, r0 + side), slice(c0, c0 + side)


def grayscale_plane(payload: Dict[str, np.ndarray], prefix: str, plane: str, modality: str) -> np.ndarray:
    brain = payload[f"{prefix}_brain_{plane}"]
    crop = square_crop(brain)
    gray = normalize_mri(payload[f"{prefix}_{modality}_{plane}"][crop], brain[crop])
    return np.rot90(gray)


def rgb_plane(payload: Dict[str, np.ndarray], prefix: str, plane: str, modality: str, seg_labels: Sequence[int] = ()) -> np.ndarray:
    brain = payload[f"{prefix}_brain_{plane}"]
    crop = square_crop(brain)
    gray = normalize_mri(payload[f"{prefix}_{modality}_{plane}"][crop], brain[crop])
    seg = payload[f"{prefix}_seg_{plane}"][crop] if seg_labels else None
    rgb = compose_rgb(gray, seg, seg_labels)
    return np.rot90(rgb)


# ---------------------------------------------------------------------------
# Panel A: complex correlation among MRI modalities
# ---------------------------------------------------------------------------


def draw_panel_a(fig: Figure, canvas: Axes, data: Dict[str, np.ndarray], card_x: float, card_y: float, card_w: float) -> None:
    size = 10.0
    depth = (4.2, 2.8)
    left_x = card_x + 9.5
    right_x = card_x + 30.0
    top_row = card_y + 29.0
    bottom_row = card_y + 8.5

    plan = [
        ("FLAIR", left_x, top_row, "flair"),
        ("T2", right_x, top_row, "t2"),
        ("T1", left_x, bottom_row, "t1"),
        ("T1ce", right_x, bottom_row, "t1ce"),
    ]
    for name, x_mm, front_bottom, key in plan:
        prefix = "case044"
        front = grayscale_plane(data, prefix, "axial", key)
        right_face = grayscale_plane(data, prefix, "sagittal", key)
        top_face = grayscale_plane(data, prefix, "coronal", key)
        iso_cube(
            canvas,
            front=front,
            right=right_face,
            top=top_face,
            x_mm=x_mm,
            y_mm=front_bottom,
            size_mm=size,
            depth_mm=depth,
        )
        ftext(
            fig,
            x_mm + size / 2,
            front_bottom + size + depth[1] + 1.2,
            name,
            ha="center",
            va="bottom",
            fontsize=6.2,
            weight="bold",
            color=INK,
        )

    def arrow_between(a_mm: Tuple[float, float], b_mm: Tuple[float, float], solid: bool) -> None:
        arrow = FancyArrowPatch(
            (fx(a_mm[0]), fy(a_mm[1])),
            (fx(b_mm[0]), fy(b_mm[1])),
            transform=fig.transFigure,
            arrowstyle="<|-|>",
            mutation_scale=5.0,
            shrinkA=0,
            shrinkB=0,
            linewidth=1.05 if solid else 0.85,
            linestyle="-" if solid else (0, (3.0, 1.6)),
            color=BLUE,
            alpha=0.9,
            zorder=16,
        )
        fig.add_artist(arrow)

    gap = 1.1
    # Solid pairs share strong sequence/fluid contrast relationships; arrows
    # start beyond the right face of the source cube so they never overlap it.
    arrow_between(
        (left_x + size + depth[0] + gap, top_row + size / 2),
        (right_x - gap, top_row + size / 2),
        solid=True,
    )
    arrow_between(
        (left_x + size + depth[0] + gap, bottom_row + size / 2),
        (right_x - gap, bottom_row + size / 2),
        solid=True,
    )
    # Dashed pairs: outer vertical neighbours and the two diagonals, routed so
    # they never cross the modality labels between the rows.
    arrow_between(
        (left_x - 2.4, bottom_row + size + depth[1] + gap),
        (left_x - 2.4, top_row - gap),
        solid=False,
    )
    arrow_between(
        (right_x + size + depth[0] + 2.4, bottom_row + size + depth[1] + gap),
        (right_x + size + depth[0] + 2.4, top_row - gap),
        solid=False,
    )
    arrow_between(
        (left_x + size - 1.2, top_row + 1.2),
        (right_x + 1.2, bottom_row + size - 1.2),
        solid=False,
    )
    arrow_between(
        (left_x + 1.2, bottom_row + size - 1.2),
        (right_x + 1.2, top_row + 1.2),
        solid=False,
    )

    # Legend row along the bottom of the card.
    legend_y = card_y + 3.6
    sample_specs = [
        (card_x + 8.0, "-", "High correlation", 1.05),
        (card_x + 30.0, (0, (3.0, 1.6)), "Weak correlation", 0.85),
    ]
    for sample_x, style, label, width in sample_specs:
        arrow = FancyArrowPatch(
            (fx(sample_x), fy(legend_y)),
            (fx(sample_x + 6.0), fy(legend_y)),
            transform=fig.transFigure,
            arrowstyle="<|-|>",
            mutation_scale=5.0,
            linewidth=width,
            linestyle=style,
            color=BLUE,
            alpha=0.9,
        )
        fig.add_artist(arrow)
        ftext(fig, sample_x + 8.0, legend_y, label, ha="left", va="center", fontsize=5.4, color=INK)


# ---------------------------------------------------------------------------
# Panel B: tumor heterogeneity
# ---------------------------------------------------------------------------


def gradient_arrow(fig: Figure, x0_mm: float, x1_mm: float, y_mm: float, thickness_mm: float = 2.4) -> None:
    ax = fig.add_axes([fx(x0_mm), fy(y_mm - thickness_mm / 2), (x1_mm - x0_mm) * KX, thickness_mm * KY])
    ax.imshow(np.linspace(0.05, 0.9, 256)[None, :], aspect="auto", cmap="gray_r", vmin=0.0, vmax=1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    head_mm = 4.2
    head = [
        (fx(x1_mm), fy(y_mm + thickness_mm)),
        (fx(x1_mm + head_mm), fy(y_mm)),
        (fx(x1_mm), fy(y_mm - thickness_mm)),
    ]
    fig.add_artist(Polygon(head, closed=True, facecolor="#17191C", edgecolor="none", zorder=20))


def draw_panel_b(fig: Figure, canvas: Axes, data: Dict[str, np.ndarray], card_x: float, card_y: float) -> None:
    size = 11.0
    depth = (4.2, 2.8)
    front_bottom = card_y + 26.0
    lefts_x = [card_x + 3.2, card_x + 21.4, card_x + 39.6]

    subregions = [("NCR/NET", 1), ("Enhancing", 3), ("Edema", 2)]
    prefix = "case098"
    for (label, code), x_mm in zip(subregions, lefts_x):
        front = rgb_plane(data, prefix, "axial", "flair", seg_labels=(code,))
        right_face = rgb_plane(data, prefix, "sagittal", "flair", seg_labels=(code,))
        top_face = rgb_plane(data, prefix, "coronal", "flair", seg_labels=(code,))
        iso_cube(canvas, front=front, right=right_face, top=top_face, x_mm=x_mm, y_mm=front_bottom, size_mm=size, depth_mm=depth)
        ftext(
            fig,
            x_mm + size / 2,
            front_bottom + size + depth[1] + 1.6,
            label,
            ha="center",
            va="bottom",
            fontsize=6.1,
            weight="bold",
            color=INK,
        )

    ftext(
        fig,
        card_x + 28.5,
        front_bottom - 3.8,
        "Heterogeneous tumor subregions",
        ha="center",
        va="center",
        fontsize=5.9,
        color=INK,
        weight="bold",
    )

    gradient_arrow(fig, card_x + 8.0, card_x + 44.0, card_y + 15.5)
    ftext(
        fig,
        card_x + 28.5,
        card_y + 9.0,
        "Variability in shape, size, location and appearance",
        ha="center",
        va="center",
        fontsize=5.6,
        color=MUTED,
    )


# ---------------------------------------------------------------------------
# Panel C: boundary ambiguity & prediction reliability
# ---------------------------------------------------------------------------


def draw_panel_c(fig: Figure, data: Dict[str, np.ndarray], card_x: float, card_y: float, card_w: float) -> None:
    flair = data["case098_flair_axial"]
    seg = data["case098_seg_axial"]
    brain = data["case098_brain_axial"].astype(bool)
    uncertainty = np.asarray(data["case098_aleatoric_uncertainty"], dtype=float)

    rows, cols = np.where(seg > 0)
    r0, r1 = int(rows.min()) - 18, int(rows.max()) + 19
    c0, c1 = int(cols.min()) - 18, int(cols.max()) + 19
    side = max(r1 - r0, c1 - c0)
    r_center, c_center = (r0 + r1) // 2, (c0 + c1) // 2
    r0 = max(0, min(flair.shape[0] - side, r_center - side // 2))
    c0 = max(0, min(flair.shape[1] - side, c_center - side // 2))
    crop = (slice(r0, r0 + side), slice(c0, c0 + side))

    def crop_plane(plane: np.ndarray) -> np.ndarray:
        return np.rot90(np.asarray(plane)[crop])

    gray = normalize_mri(flair, brain)
    seg_crop = crop_plane(seg)

    panel_mm = 17.0
    left_x = card_x + 6.5
    right_x = card_x + card_w - 6.5 - panel_mm
    panel_bottom = card_y + 26.0

    ax_left = fig.add_axes([fx(left_x), fy(panel_bottom), panel_mm * KX, panel_mm * KY])
    ax_left.imshow(crop_plane(gray), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax_left.contour(seg_crop > 0, levels=[0.5], colors=[CONTOUR_CYAN], linewidths=1.0)
    ax_left.set_axis_off()
    for spine in ax_left.spines.values():
        spine.set_visible(True)
        spine.set_color("#3C434B")
        spine.set_linewidth(0.8)
    ftext(fig, left_x + panel_mm / 2, panel_bottom + panel_mm + 1.6, "Weak, irregular margin", ha="center", va="bottom", fontsize=5.9, weight="bold", color=INK)

    finite = uncertainty[brain & np.isfinite(uncertainty)]
    high = float(np.percentile(finite, 99.5)) if finite.size else 1.0
    high = max(high, np.finfo(float).eps)
    unc_display = np.clip(crop_plane(uncertainty) / high, 0.0, 1.0)
    unc_display[~crop_plane(brain)] = 0.0

    ax_right = fig.add_axes([fx(right_x), fy(panel_bottom), panel_mm * KX, panel_mm * KY])
    ax_right.imshow(unc_display, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    ax_right.contour(seg_crop > 0, levels=[0.5], colors=[CONTOUR_CYAN], linewidths=0.8, alpha=0.9)
    ax_right.set_axis_off()
    for spine in ax_right.spines.values():
        spine.set_visible(True)
        spine.set_color("#3C434B")
        spine.set_linewidth(0.8)
    ftext(fig, right_x + panel_mm / 2, panel_bottom + panel_mm + 1.6, "Predictive uncertainty", ha="center", va="bottom", fontsize=5.9, weight="bold", color=INK)

    arrow = FancyArrowPatch(
        (fx(left_x + panel_mm + 1.2), fy(panel_bottom + panel_mm / 2)),
        (fx(right_x - 1.2), fy(panel_bottom + panel_mm / 2)),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=9,
        linewidth=1.0,
        color=VIOLET,
    )
    fig.add_artist(arrow)

    strip_w, strip_h = 12.0, 1.8
    gradient_ax = fig.add_axes([fx(right_x + (panel_mm - strip_w) / 2), fy(panel_bottom - 4.6), strip_w * KX, strip_h * KY])
    gradient_ax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap="magma", vmin=0, vmax=1)
    gradient_ax.set_xticks([])
    gradient_ax.set_yticks([])
    for spine in gradient_ax.spines.values():
        spine.set_visible(False)
    ftext(fig, right_x + (panel_mm - strip_w) / 2 - 0.8, panel_bottom - 3.7, "low", ha="right", va="center", fontsize=4.8, color=MUTED)
    ftext(fig, right_x + (panel_mm + strip_w) / 2 + 0.8, panel_bottom - 3.7, "high", ha="left", va="center", fontsize=4.8, color=MUTED)

    ftext(
        fig,
        card_x + card_w / 2,
        card_y + 12.0,
        "Hard voxels cluster at weak boundaries\nand heterogeneous subregions",
        ha="center",
        va="center",
        fontsize=5.6,
        color=INK,
        weight="bold",
        linespacing=1.35,
    )
    ftext(
        fig,
        card_x + card_w / 2,
        card_y + 4.6,
        "A deterministic mask alone does not convey reliability",
        ha="center",
        va="center",
        fontsize=5.4,
        color=MUTED,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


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
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.set_autoscale_on(False)

    card_y, card_h, card_w = 4.0, 64.0, 57.0
    card_x = [3.0, 63.0, 123.0]

    card(fig, card_x[0], card_y, card_w, card_h, BLUE, BLUE_LIGHT, ["Challenge 1: Complex correlation", "among MRI modalities"])
    card(fig, card_x[1], card_y, card_w, card_h, CORAL, CORAL_LIGHT, ["Challenge 2: Tumor heterogeneity"])
    card(fig, card_x[2], card_y, card_w, card_h, VIOLET, VIOLET_LIGHT, ["Challenge 3: Boundary ambiguity", "& prediction reliability"])

    draw_panel_a(fig, canvas, data, card_x[0], card_y, card_w)
    draw_panel_b(fig, canvas, data, card_x[1], card_y)
    draw_panel_c(fig, data, card_x[2], card_y, card_w)

    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)

    outputs = save_figure(fig, args.output_dir, args.stem)
    plt.close(fig)
    for output in outputs:
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
