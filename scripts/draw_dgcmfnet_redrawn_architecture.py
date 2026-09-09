#!/usr/bin/env python3
"""Draw the DG-CMFNet architecture as a publication-ready vector schematic.

The layout is rebuilt from the implemented model configuration. It deliberately
uses flat vector geometry and does not import any earlier architecture drawing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
ASSET_FILE = ROOT / "Paper" / "figures" / "assets" / "dgcmfnet_architecture_mri_slices.npz"
OUTPUT_STEM = ROOT / "Paper" / "figures" / "dgcmfnet_architecture_redrawn"


COLORS = {
    "ink": "#24313F",
    "muted": "#627184",
    "line": "#9AA8B8",
    "panel": "#F7F9FC",
    "blue": "#446B9E",
    "blue_dark": "#2E527F",
    "blue_soft": "#E5EDF7",
    "green": "#4D9B82",
    "green_soft": "#DFF1E9",
    "purple": "#7868A6",
    "purple_soft": "#EAE5F6",
    "amber": "#D08A3C",
    "amber_soft": "#F9E8D0",
    "coral": "#CE6B61",
    "coral_soft": "#F8E2DF",
    "cyan": "#3F95A4",
    "cyan_soft": "#DDF0F3",
    "neutral": "#ECEFF3",
    "white": "#FFFFFF",
    "black": "#111417",
}

MODALITY_COLORS = {
    "T1": "#7185B5",
    "T1ce": "#C47691",
    "T2": "#5F9C97",
    "FLAIR": "#D49B5B",
}

SEG_CMAP = ListedColormap(["#0A0D10", "#4E79A7", "#F28E2B", "#E15759"])


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 6.4,
        "axes.linewidth": 0.8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def configure_axis(ax: plt.Axes, xlim: tuple[float, float] = (0, 100), ylim: tuple[float, float] = (0, 100)) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor(COLORS["white"])
    for spine in ax.spines.values():
        spine.set_visible(False)


def panel_background(ax: plt.Axes, facecolor: str = "white") -> None:
    ax.add_patch(
        FancyBboxPatch(
            (0.25, 0.25),
            99.5,
            99.5,
            boxstyle="round,pad=0.0,rounding_size=1.6",
            facecolor=facecolor,
            edgecolor="#D9E0E8",
            linewidth=0.75,
            zorder=-20,
        )
    )


def panel_header(ax: plt.Axes, letter: str, title: str, subtitle: str | None = None) -> None:
    ax.text(2.2, 95.0, letter, fontsize=8.2, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(8.0, 95.0, title, fontsize=7.4, fontweight="bold", color=COLORS["ink"], va="top")
    if subtitle:
        ax.text(8.0, 86.2, subtitle, fontsize=5.4, color=COLORS["muted"], va="top")


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str = "",
    *,
    facecolor: str = "white",
    edgecolor: str = COLORS["line"],
    linewidth: float = 0.85,
    fontsize: float = 6.0,
    textcolor: str = COLORS["ink"],
    fontweight: str = "normal",
    rounding: float = 1.2,
    zorder: float = 4,
) -> FancyBboxPatch:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.12,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=textcolor,
            fontweight=fontweight,
            zorder=zorder + 1,
            linespacing=1.05,
        )
    return patch


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = COLORS["ink"],
    linewidth: float = 0.85,
    linestyle: str = "-",
    mutation_scale: float = 7.5,
    connectionstyle: str = "arc3,rad=0",
    zorder: float = 2,
) -> FancyArrowPatch:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=1.5,
        shrinkB=1.5,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def blend_color(color: str, target: str, amount: float) -> tuple[float, float, float]:
    source_rgb = np.asarray(mpl.colors.to_rgb(color))
    target_rgb = np.asarray(mpl.colors.to_rgb(target))
    mixed = source_rgb * (1.0 - amount) + target_rgb * amount
    return tuple(float(value) for value in mixed)


def draw_cuboid(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    depth_x: float,
    depth_y: float,
    facecolor: str,
    edgecolor: str,
    alpha: float = 1.0,
    linewidth: float = 0.75,
    zorder: float = 5,
) -> None:
    """Draw a flat-shaded feature cuboid with editable vector faces."""
    front = mpl.colors.to_rgba(facecolor, alpha)
    top = (*blend_color(facecolor, "#FFFFFF", 0.42), alpha)
    side = (*blend_color(facecolor, "#172331", 0.24), alpha)
    edge = mpl.colors.to_rgba(edgecolor, min(alpha + 0.08, 1.0))

    top_face = Polygon(
        [
            (x, y + height),
            (x + depth_x, y + height + depth_y),
            (x + width + depth_x, y + height + depth_y),
            (x + width, y + height),
        ],
        closed=True,
        facecolor=top,
        edgecolor=edge,
        linewidth=linewidth,
        joinstyle="round",
        zorder=zorder + 1,
    )
    side_face = Polygon(
        [
            (x + width, y),
            (x + width + depth_x, y + depth_y),
            (x + width + depth_x, y + height + depth_y),
            (x + width, y + height),
        ],
        closed=True,
        facecolor=side,
        edgecolor=edge,
        linewidth=linewidth,
        joinstyle="round",
        zorder=zorder + 1,
    )
    front_face = Rectangle(
        (x, y),
        width,
        height,
        facecolor=front,
        edgecolor=edge,
        linewidth=linewidth,
        joinstyle="round",
        zorder=zorder + 2,
    )
    ax.add_patch(top_face)
    ax.add_patch(side_face)
    ax.add_patch(front_face)
    ax.plot(
        [x + 0.16 * width, x + 0.16 * width],
        [y + 0.3, y + height - 0.3],
        color=mpl.colors.to_rgba("white", 0.34 * alpha),
        linewidth=0.45,
        zorder=zorder + 3,
    )


def draw_feature_stack(
    ax: plt.Axes,
    x: float,
    y: float,
    *,
    width: float = 4.4,
    height: float = 6.4,
    label: str,
    detail: str,
    active_fg: bool = False,
) -> None:
    cuboid_width = 1.45
    cuboid_height = height - 1.55
    step_x = (width - cuboid_width - 0.72) / 3.0
    step_y = 0.22
    for idx, color in enumerate(MODALITY_COLORS.values()):
        draw_cuboid(
            ax,
            x + idx * step_x,
            y + idx * step_y,
            cuboid_width,
            cuboid_height,
            depth_x=0.72,
            depth_y=0.72,
            facecolor=color,
            edgecolor=COLORS["blue_dark"],
            alpha=0.94 if active_fg else 0.82,
            linewidth=0.82 if active_fg else 0.68,
            zorder=5 + idx * 0.1,
        )
    ax.text(x + width / 2, y - 0.55, label, ha="center", va="top", fontsize=5.8, fontweight="bold")
    ax.text(x + width / 2, y - 1.85, detail, ha="center", va="top", fontsize=4.8, color=COLORS["muted"])


def draw_decoder_block(ax: plt.Axes, x: float, y: float, label: str, detail: str) -> None:
    draw_cuboid(
        ax,
        x + 0.35,
        y,
        3.75,
        5.45,
        depth_x=0.95,
        depth_y=0.88,
        facecolor=COLORS["amber_soft"],
        edgecolor=COLORS["amber"],
        linewidth=0.9,
        zorder=5,
    )
    ax.text(x + 2.22, y + 3.72, label, ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=9)
    ax.text(x + 2.22, y + 1.72, detail, ha="center", va="center", fontsize=4.9, color=COLORS["muted"], zorder=9)


def draw_concat_node(ax: plt.Axes, x: float, y: float, radius: float = 0.88) -> None:
    ax.add_patch(Circle((x, y), radius, facecolor="white", edgecolor=COLORS["line"], linewidth=0.75, zorder=4))
    ax.text(x, y + 0.05, "C", ha="center", va="center", fontsize=5.1, fontweight="bold", color=COLORS["muted"], zorder=5)


def normalize_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=float)
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros_like(image)
    lo, hi = np.percentile(finite, [1.0, 99.5])
    if hi <= lo:
        return np.zeros_like(image)
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0)


def load_image_assets() -> dict[str, np.ndarray]:
    if ASSET_FILE.exists():
        loaded = np.load(ASSET_FILE)
        return {key: loaded[key] for key in loaded.files}

    # Deterministic schematic fallback; used only when the optional image asset is absent.
    yy, xx = np.mgrid[-1:1:240j, -1:1:240j]
    brain = np.exp(-2.2 * (xx**2 / 0.78**2 + yy**2 / 0.92**2))
    lesion = np.exp(-35 * ((xx - 0.22) ** 2 + (yy + 0.05) ** 2))
    modalities = {
        "t1": brain * 0.72 + lesion * 0.10,
        "t1ce": brain * 0.62 + lesion * 0.52,
        "t2": brain * 0.82 + lesion * 0.35,
        "flair": brain * 0.75 + lesion * 0.72,
    }
    segmentation = np.zeros_like(brain, dtype=np.uint8)
    segmentation[lesion > 0.20] = 1
    segmentation[lesion > 0.45] = 2
    segmentation[lesion > 0.72] = 3
    modalities.update({"prediction": segmentation, "ground_truth": segmentation})
    return modalities


def draw_image_tile(
    ax: plt.Axes,
    image: np.ndarray,
    extent: tuple[float, float, float, float],
    *,
    segmentation: bool = False,
    bordercolor: str = "#B8C2CE",
    linewidth: float = 0.7,
    zorder: float = 3,
) -> None:
    x0, x1, y0, y1 = extent
    if segmentation:
        ax.imshow(image, extent=extent, origin="lower", cmap=SEG_CMAP, vmin=0, vmax=3, interpolation="nearest", zorder=zorder)
    else:
        ax.imshow(normalize_image(image), extent=extent, origin="lower", cmap="gray", vmin=0, vmax=1, zorder=zorder)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=bordercolor, linewidth=linewidth, zorder=zorder + 1))


def schematic_uncertainty(kind: str, size: int = 96) -> np.ndarray:
    yy, xx = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    mask = (xx**2 / 0.76**2 + yy**2 / 0.92**2) <= 1
    if kind == "variance":
        heat = (
            np.exp(-20 * ((xx - 0.25) ** 2 + (yy + 0.03) ** 2))
            + 0.7 * np.exp(-32 * ((xx + 0.22) ** 2 + (yy - 0.22) ** 2))
        )
    else:
        radius = np.sqrt((xx - 0.12) ** 2 + (yy + 0.02) ** 2)
        heat = np.exp(-90 * (radius - 0.34) ** 2) + 0.35 * np.exp(-14 * (xx**2 + yy**2))
    heat = np.clip(heat / max(float(heat.max()), 1e-8), 0, 1)
    heat[~mask] = np.nan
    return heat


def draw_main_panel(ax: plt.Axes, assets: dict[str, np.ndarray]) -> None:
    configure_axis(ax, (0, 112), (0, 60))
    ax.add_patch(
        FancyBboxPatch(
            (0.3, 0.4),
            111.4,
            59.1,
            boxstyle="round,pad=0.0,rounding_size=1.2",
            facecolor="#FBFCFE",
            edgecolor="#D9E0E8",
            linewidth=0.75,
            zorder=-20,
        )
    )
    ax.text(1.5, 58.2, "a", fontsize=8.4, fontweight="bold", va="top")
    ax.text(5.0, 58.2, "DG-CMFNet: dual-granularity cross-modal fusion", fontsize=7.8, fontweight="bold", va="top")
    ax.text(
        5.0,
        55.6,
        "Shared-weight modality encoder  •  local graph interaction  •  global token fusion  •  frequency-aware decoding",
        fontsize=5.6,
        color=COLORS["muted"],
        va="top",
    )

    # Inputs: direct modality labels avoid a detached legend.
    input_specs = [
        ("T1", "t1", 47.0),
        ("T1ce", "t1ce", 40.3),
        ("T2", "t2", 33.6),
        ("FLAIR", "flair", 26.9),
    ]
    for modality, key, y in input_specs:
        draw_image_tile(ax, assets[key], (1.7, 6.2, y, y + 4.5), bordercolor=MODALITY_COLORS[modality])
        ax.add_patch(Rectangle((1.7, y - 1.05), 4.5, 0.95, facecolor=MODALITY_COLORS[modality], edgecolor="none", zorder=4))
        ax.text(3.95, y - 0.58, modality, ha="center", va="center", fontsize=4.8, color="white", fontweight="bold", zorder=5)
    ax.text(3.95, 24.2, "co-registered\n128³ volumes", ha="center", va="top", fontsize=4.8, color=COLORS["muted"])

    encoder_xy = [(10.2, 46.5), (19.2, 39.5), (28.2, 32.5), (37.2, 25.5), (46.2, 18.5), (55.2, 11.5)]
    encoder_details = ["8 × 128³", "16 × 64³", "32 × 32³", "64 × 16³", "128 × 8³", "256 × 4³"]
    for idx, ((x, y), detail) in enumerate(zip(encoder_xy, encoder_details), start=1):
        draw_feature_stack(ax, x, y, label=f"L{idx}", detail=detail, active_fg=idx in {3, 4, 5})
    ax.text(20.5, 53.3, "shared encoder θ", color=COLORS["blue_dark"], fontsize=5.7, fontweight="bold", ha="center")

    arrow(ax, (6.4, 38.4), (10.0, 49.6), color=COLORS["blue_dark"], linewidth=1.0)
    for (x0, y0), (x1, y1) in zip(encoder_xy[:-1], encoder_xy[1:]):
        arrow(ax, (x0 + 4.3, y0 + 2.3), (x1, y1 + 4.1), color=COLORS["blue_dark"], linewidth=1.0)

    # Fine-grained graph interaction at the reported L3-L5 stages.
    for idx in (2, 3, 4):
        x, y = encoder_xy[idx]
        rounded_box(
            ax,
            (x - 0.25, y + 7.5),
            4.9,
            2.55,
            "FG-GIM",
            facecolor=COLORS["green_soft"],
            edgecolor=COLORS["green"],
            fontsize=4.8,
            fontweight="bold",
            rounding=0.75,
            zorder=7,
        )
        arrow(ax, (x + 2.2, y + 7.5), (x + 2.2, y + 6.2), color=COLORS["green"], linewidth=0.75, mutation_scale=6.5, zorder=6)

    # CG-GFM processes the four modality bottlenecks before concatenation.
    rounded_box(
        ax,
        (60.2, 11.7),
        6.7,
        5.9,
        "CG-GFM\nMHSA ×2",
        facecolor=COLORS["purple_soft"],
        edgecolor=COLORS["purple"],
        fontsize=5.1,
        fontweight="bold",
        rounding=0.9,
        zorder=7,
    )
    arrow(ax, (59.5, 14.6), (60.1, 14.6), color=COLORS["purple"], linewidth=0.85, zorder=6)
    draw_concat_node(ax, 68.4, 14.6, radius=0.92)
    arrow(ax, (66.9, 14.6), (67.4, 14.6), color=COLORS["purple"], linewidth=0.85, zorder=6)
    ax.text(68.4, 11.9, "concat ×4\n1024 × 4³", ha="center", va="top", fontsize=4.5, color=COLORS["muted"])
    ax.text(57.4, 8.0, "Dropout3D  p=0.2", ha="center", fontsize=4.4, color=COLORS["purple"], fontweight="bold")

    decoder_xy = [(68.5, 18.5), (77.5, 25.5), (86.5, 32.5), (95.5, 39.5), (104.0, 46.5)]
    decoder_details = ["512 × 8³", "256 × 16³", "128 × 32³", "64 × 64³", "32 × 128³"]
    for idx, ((x, y), detail) in enumerate(zip(decoder_xy, decoder_details), start=1):
        draw_decoder_block(ax, x, y, f"D{idx}", detail)
    arrow(ax, (69.0, 15.1), (68.7, 21.3), color=COLORS["amber"], linewidth=1.0)
    for (x0, y0), (x1, y1) in zip(decoder_xy[:-1], decoder_xy[1:]):
        arrow(ax, (x0 + 5.0, y0 + 4.1), (x1, y1 + 2.2), color=COLORS["amber"], linewidth=1.0)
    ax.text(90.0, 53.3, "shared decoder", color=COLORS["amber"], fontsize=5.7, fontweight="bold", ha="center")

    # Per-level modality concatenation skip paths.
    skip_pairs = [
        (encoder_xy[0], decoder_xy[4]),
        (encoder_xy[1], decoder_xy[3]),
        (encoder_xy[2], decoder_xy[2]),
        (encoder_xy[3], decoder_xy[1]),
        (encoder_xy[4], decoder_xy[0]),
    ]
    for idx, ((xe, ye), (xd, yd)) in enumerate(skip_pairs):
        yline = ye + 5.55
        ax.plot([xe + 4.4, xd - 1.05], [yline, yline], color="#AAB7C6", linewidth=0.72, linestyle=(0, (2.4, 2.0)), zorder=1)
        draw_concat_node(ax, xd - 0.55, yline, radius=0.65)
        arrow(ax, (xd - 0.1, yline), (xd + 0.35, yd + 4.8), color="#8998A9", linewidth=0.72, mutation_scale=6.2, zorder=2)
        if idx == 0:
            ax.text(61.5, yline + 0.85, "per-level modality concat", ha="center", va="bottom", fontsize=4.5, color=COLORS["muted"])

    # Frequency guidance connections, mapped exactly as F0→F3, F1→F4, F2→F5.
    fdfm_pairs = [
        ((68.4, 13.9), (89.1, 34.0), -0.28),
        ((71.0, 19.1), (98.0, 41.2), -0.30),
        ((80.0, 26.1), (106.5, 48.2), -0.30),
    ]
    for source, target, rad in fdfm_pairs:
        arrow(
            ax,
            source,
            target,
            color=COLORS["coral"],
            linewidth=0.9,
            linestyle=(0, (3.0, 2.0)),
            mutation_scale=7.0,
            connectionstyle=f"arc3,rad={rad}",
            zorder=3,
        )
    rounded_box(
        ax,
        (78.0, 7.5),
        14.5,
        3.6,
        "FDFM  deep low-frequency → shallow detail",
        facecolor=COLORS["coral_soft"],
        edgecolor=COLORS["coral"],
        fontsize=4.6,
        fontweight="bold",
        rounding=0.8,
        zorder=5,
    )
    ax.text(85.3, 5.8, "stage pairs: (0→3), (1→4), (2→5)", ha="center", fontsize=4.4, color=COLORS["muted"])

    # Output head and a representative segmentation tile.
    arrow(ax, (109.0, 49.7), (109.8, 49.7), color=COLORS["amber"], linewidth=1.0)
    draw_image_tile(ax, assets["prediction"], (109.7, 112.0, 48.5, 50.8), segmentation=True, bordercolor=COLORS["ink"], linewidth=0.7, zorder=6)
    ax.text(110.85, 46.7, "Conv 3³ → 8\nConv 1³ → 4\nSoftmax", ha="center", va="top", fontsize=4.3, color=COLORS["muted"])

    # Minimal operator key.
    ax.text(2.0, 5.4, "solid", fontsize=4.4, color=COLORS["muted"], va="center")
    arrow(ax, (6.2, 5.4), (10.5, 5.4), color=COLORS["ink"], linewidth=0.8, mutation_scale=6.5)
    ax.text(11.2, 5.4, "main path", fontsize=4.4, color=COLORS["muted"], va="center")
    ax.plot([22.5, 27.0], [5.4, 5.4], color="#AAB7C6", linewidth=0.72, linestyle=(0, (2.4, 2.0)))
    ax.text(27.8, 5.4, "skip", fontsize=4.4, color=COLORS["muted"], va="center")
    ax.plot([34.5, 39.0], [5.4, 5.4], color=COLORS["coral"], linewidth=0.9, linestyle=(0, (3.0, 2.0)))
    ax.text(39.8, 5.4, "frequency guidance", fontsize=4.4, color=COLORS["muted"], va="center")
    ax.text(52.5, 5.4, "E: Conv 3³ + IN + LReLU", fontsize=4.35, color=COLORS["muted"], va="center")
    ax.text(67.8, 5.4, "D: ↑2 + Conv + skip concat + Conv", fontsize=4.35, color=COLORS["muted"], va="center")


def draw_graph_icon(ax: plt.Axes, center: tuple[float, float], scale: float = 1.0) -> None:
    cx, cy = center
    offsets = [(-7, 5), (-2, 8), (4, 5), (-6, -3), (0, 0), (6, -3), (-1, -8)]
    modalities = list(MODALITY_COLORS.values())
    for i, (ox, oy) in enumerate(offsets):
        for j, (px, py) in enumerate(offsets):
            if j <= i:
                continue
            if (ox - px) ** 2 + (oy - py) ** 2 < 85:
                ax.plot([cx + ox * scale, cx + px * scale], [cy + oy * scale, cy + py * scale], color="#AAB7C6", linewidth=0.55, alpha=0.8, zorder=1)
    for i, (ox, oy) in enumerate(offsets):
        ax.add_patch(Circle((cx + ox * scale, cy + oy * scale), 1.25 * scale, facecolor=modalities[i % 4], edgecolor="white", linewidth=0.55, zorder=3))


def draw_fg_gim_panel(ax: plt.Axes) -> None:
    configure_axis(ax)
    panel_background(ax, "#FBFDFC")
    panel_header(ax, "b", "Fine-grained graph interaction (FG-GIM)", "L3–L5  |  pooled grid 8³  |  4 heads  |  local 3³ neighborhood")

    # Four modality features.
    for idx, (name, color) in enumerate(MODALITY_COLORS.items()):
        y = 67.0 - idx * 8.5
        rounded_box(ax, (4.5, y), 11.5, 5.3, name, facecolor=mpl.colors.to_rgba(color, 0.17), edgecolor=color, fontsize=5.3, fontweight="bold", rounding=0.8)
        arrow(ax, (16.3, y + 2.65), (22.0, 53.8), color=color, linewidth=0.65, mutation_scale=6.0)
    rounded_box(ax, (22.5, 46.0), 15.5, 15.2, "Pool 8³\n+ flatten\nN = 512", facecolor=COLORS["green_soft"], edgecolor=COLORS["green"], fontsize=5.2, fontweight="bold", rounding=1.0)
    arrow(ax, (38.2, 53.6), (43.0, 53.6), color=COLORS["green"], linewidth=0.85)

    draw_graph_icon(ax, (53.0, 53.5), scale=0.95)
    ax.text(53.0, 36.5, "multimodal sparse graph", ha="center", fontsize=4.9, color=COLORS["muted"])
    arrow(ax, (62.1, 53.5), (66.8, 53.5), color=COLORS["green"], linewidth=0.85)
    rounded_box(ax, (66.6, 44.8), 16.2, 17.5, "4-head GAT\nsparse local\naggregation", facecolor="#D8EEE7", edgecolor=COLORS["green"], fontsize=4.9, fontweight="bold", rounding=1.0)
    arrow(ax, (83.0, 53.5), (85.0, 53.5), color=COLORS["green"], linewidth=0.85)
    rounded_box(ax, (85.2, 44.8), 10.8, 17.5, "reshape ↑\nConv 1³\n+ residual", facecolor=COLORS["neutral"], edgecolor=COLORS["line"], fontsize=4.5, rounding=1.0)

    ax.text(50.0, 26.0, r"$\widetilde{X}^{,l}_m = X^l_m + \psi(\widehat{Z}^{,l}_m)$", ha="center", va="center", fontsize=7.0, color=COLORS["ink"])
    rounded_box(ax, (22.0, 9.0), 56.0, 10.5, "raw feature + graph-refined feature → concat → Conv 1³", facecolor="#F2F7F5", edgecolor="#C2D9D0", fontsize=5.1, textcolor=COLORS["muted"], rounding=1.0)


def draw_token_sequence(ax: plt.Axes, x: float, y: float, colors: Sequence[str], token_w: float = 2.0, gap: float = 0.7) -> None:
    for idx, color in enumerate(colors):
        ax.add_patch(Rectangle((x + idx * (token_w + gap), y), token_w, 7.0, facecolor=color, edgecolor="white", linewidth=0.4, zorder=3))


def draw_cg_gfm_panel(ax: plt.Axes) -> None:
    configure_axis(ax)
    panel_background(ax, "#FCFBFE")
    panel_header(ax, "c", "Coarse-grained global fusion (CG-GFM)", "4³ bottleneck  |  patch 1³  |  256-D tokens  |  8 heads  |  2 blocks")

    y_positions = [66.5, 58.5, 50.5, 42.5]
    for (name, color), y in zip(MODALITY_COLORS.items(), y_positions):
        rounded_box(ax, (4.5, y), 10.0, 5.0, name, facecolor=mpl.colors.to_rgba(color, 0.17), edgecolor=color, fontsize=5.1, fontweight="bold", rounding=0.7)
        arrow(ax, (14.8, y + 2.5), (20.0, 56.0), color=color, linewidth=0.6, mutation_scale=5.8)
    rounded_box(ax, (20.5, 45.0), 13.5, 20.5, "PatchEmbed\n1³ + pos.", facecolor=COLORS["purple_soft"], edgecolor=COLORS["purple"], fontsize=5.0, fontweight="bold", rounding=1.0)
    arrow(ax, (34.2, 55.2), (39.0, 55.2), color=COLORS["purple"], linewidth=0.85)

    token_colors: list[str] = []
    for color in MODALITY_COLORS.values():
        token_colors.extend([color] * 3)
    draw_token_sequence(ax, 39.2, 51.7, token_colors, token_w=1.65, gap=0.35)
    ax.text(50.4, 44.2, "concatenate modality tokens", ha="center", fontsize=4.6, color=COLORS["muted"])
    arrow(ax, (62.0, 55.2), (66.0, 55.2), color=COLORS["purple"], linewidth=0.85)

    rounded_box(ax, (66.2, 43.5), 17.0, 23.5, "LN → MHSA\n+ residual\n\nLN → MLP\n+ residual", facecolor="#E3DDF2", edgecolor=COLORS["purple"], fontsize=4.9, fontweight="bold", rounding=1.1)
    ax.text(74.7, 39.2, "Transformer ×2", ha="center", fontsize=5.0, color=COLORS["purple"], fontweight="bold")
    arrow(ax, (83.4, 55.2), (87.0, 55.2), color=COLORS["purple"], linewidth=0.85)
    rounded_box(ax, (87.3, 45.0), 8.5, 20.5, "split\n+ fold\n+ residual", facecolor=COLORS["neutral"], edgecolor=COLORS["line"], fontsize=4.8, rounding=1.0)

    ax.text(50.0, 25.5, r"$T=[T_1\,\|\,T_2\,\|\,T_3\,\|\,T_4]+P$", ha="center", fontsize=6.6, color=COLORS["ink"])
    ax.text(50.0, 14.8, "global spatial context and cross-modal semantics are modeled jointly", ha="center", fontsize=5.0, color=COLORS["muted"])


def draw_frequency_wave(ax: plt.Axes, x0: float, x1: float, y: float, amplitude: float, cycles: float, color: str, linewidth: float = 1.1) -> None:
    x = np.linspace(x0, x1, 160)
    phase = (x - x0) / max(x1 - x0, 1e-8)
    yy = y + amplitude * np.sin(2 * np.pi * cycles * phase)
    ax.plot(x, yy, color=color, linewidth=linewidth, zorder=4)


def draw_fdfm_panel(ax: plt.Axes) -> None:
    configure_axis(ax)
    panel_background(ax, "#FFFCFB")
    panel_header(ax, "d", "Frequency-decoupled fusion (FDFM)", "decoder-feature mode  |  low-pass AvgPool 3³  |  residual tanh gate")

    rounded_box(ax, (4.2, 56.5), 14.0, 12.0, facecolor=COLORS["purple_soft"], edgecolor=COLORS["purple"], rounding=0.9)
    ax.text(11.2, 66.0, r"deep $F^i$", ha="center", va="center", fontsize=5.4, fontweight="bold", color=COLORS["purple"], zorder=7)
    draw_frequency_wave(ax, 6.5, 15.7, 61.0, 1.1, 1.2, COLORS["purple"], 1.2)
    arrow(ax, (18.4, 62.5), (24.2, 62.5), color=COLORS["purple"], linewidth=0.85)
    rounded_box(ax, (24.5, 56.5), 15.0, 12.0, "AvgPool 3³\nlow semantics", facecolor="#E4DDF2", edgecolor=COLORS["purple"], fontsize=4.6, fontweight="bold", rounding=0.9)
    arrow(ax, (39.8, 62.5), (44.3, 62.5), color=COLORS["purple"], linewidth=0.85)
    rounded_box(ax, (44.6, 56.5), 16.5, 12.0, "Conv 3³ + ↑\nTanh gate S", facecolor=COLORS["neutral"], edgecolor=COLORS["line"], fontsize=4.6, fontweight="bold", rounding=0.9)

    rounded_box(ax, (4.2, 30.5), 14.0, 12.0, facecolor=COLORS["coral_soft"], edgecolor=COLORS["coral"], rounding=0.9)
    ax.text(11.2, 40.0, r"shallow $F^j$", ha="center", va="center", fontsize=5.3, fontweight="bold", color=COLORS["coral"], zorder=7)
    draw_frequency_wave(ax, 6.5, 15.7, 35.0, 1.0, 4.4, COLORS["coral"], 1.1)
    arrow(ax, (18.4, 36.5), (24.2, 36.5), color=COLORS["coral"], linewidth=0.85)
    rounded_box(ax, (24.5, 30.5), 15.0, 12.0, "subtract\nAvgPool 3³", facecolor="#F5E6E3", edgecolor=COLORS["coral"], fontsize=4.6, fontweight="bold", rounding=0.9)
    arrow(ax, (39.8, 36.5), (44.3, 36.5), color=COLORS["coral"], linewidth=0.85)
    rounded_box(ax, (44.6, 30.5), 16.5, 12.0, "high-frequency\ndetail", facecolor="#F2DAD6", edgecolor=COLORS["coral"], fontsize=4.6, fontweight="bold", rounding=0.9)

    # Gate and residual fusion.
    arrow(ax, (61.3, 62.5), (69.0, 49.8), color=COLORS["purple"], linewidth=0.85)
    arrow(ax, (61.3, 36.5), (69.0, 47.2), color=COLORS["coral"], linewidth=0.85)
    ax.add_patch(Circle((70.5, 48.5), 2.1, facecolor="white", edgecolor=COLORS["ink"], linewidth=0.8, zorder=5))
    ax.text(70.5, 48.5, "×", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=6)
    arrow(ax, (72.8, 48.5), (79.0, 48.5), color=COLORS["ink"], linewidth=0.85)
    ax.add_patch(Circle((80.8, 48.5), 2.1, facecolor="white", edgecolor=COLORS["ink"], linewidth=0.8, zorder=5))
    ax.text(80.8, 48.5, "+", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=6)
    arrow(ax, (14.0, 31.8), (80.0, 45.9), color=COLORS["line"], linewidth=0.65, connectionstyle="arc3,rad=-0.24", zorder=1)
    arrow(ax, (83.0, 48.5), (88.0, 48.5), color=COLORS["ink"], linewidth=0.85)
    rounded_box(ax, (88.3, 43.0), 7.5, 11.0, r"$\widetilde{F}^{,j}$", facecolor="#F6EDEA", edgecolor=COLORS["coral"], fontsize=6.8, fontweight="bold", rounding=0.9)

    ax.text(50.0, 20.5, r"$\widetilde{F}^{,j}=F^j+\left(F^j-\mathrm{AvgPool}(F^j)\right)\odot S_{i\rightarrow j}$", ha="center", fontsize=6.3, color=COLORS["ink"])
    ax.text(50.0, 10.5, "configured mappings: 0→3  •  1→4  •  2→5", ha="center", fontsize=5.0, color=COLORS["muted"])


def draw_footer_panel(ax: plt.Axes, assets: dict[str, np.ndarray]) -> None:
    configure_axis(ax, (0, 112), (0, 15))
    ax.add_patch(
        FancyBboxPatch(
            (0.3, 0.3),
            111.4,
            14.2,
            boxstyle="round,pad=0.0,rounding_size=1.0",
            facecolor="#FBFCFE",
            edgecolor="#D9E0E8",
            linewidth=0.75,
            zorder=-20,
        )
    )
    ax.text(1.5, 13.4, "e", fontsize=8.2, fontweight="bold", va="top")

    ax.text(5.0, 12.9, "Training", fontsize=6.2, fontweight="bold", color=COLORS["ink"], va="top")
    rounded_box(ax, (13.0, 5.1), 12.0, 6.2, "logits + GT", facecolor=COLORS["blue_soft"], edgecolor=COLORS["blue"], fontsize=5.1, fontweight="bold", rounding=0.8)
    arrow(ax, (25.3, 8.2), (30.0, 8.2), color=COLORS["blue"], linewidth=0.8)
    rounded_box(ax, (30.3, 4.2), 26.0, 8.0, "UAHL = Dice + λₐ Focal + λᵦ Entropy", facecolor="#EEF2F8", edgecolor="#A9B7C9", fontsize=5.4, fontweight="bold", rounding=0.9)

    ax.plot([59.0, 59.0], [2.0, 13.0], color="#D6DDE6", linewidth=0.8)
    ax.text(61.5, 12.9, "Inference", fontsize=6.2, fontweight="bold", color=COLORS["ink"], va="top")
    rounded_box(ax, (70.0, 5.1), 11.0, 6.2, "MC dropout\nT passes", facecolor=COLORS["purple_soft"], edgecolor=COLORS["purple"], fontsize=5.0, fontweight="bold", rounding=0.8)
    arrow(ax, (81.2, 8.2), (84.8, 8.2), color=COLORS["purple"], linewidth=0.8)

    draw_image_tile(ax, assets["prediction"], (85.2, 91.4, 4.3, 10.5), segmentation=True, bordercolor=COLORS["ink"], linewidth=0.6)
    ax.text(88.3, 2.9, "mean prediction", ha="center", fontsize=4.4, color=COLORS["muted"])
    ax.imshow(schematic_uncertainty("variance"), extent=(94.0, 100.2, 4.3, 10.5), origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="bilinear", zorder=3)
    ax.add_patch(Rectangle((94.0, 4.3), 6.2, 6.2, fill=False, edgecolor=COLORS["ink"], linewidth=0.6, zorder=4))
    ax.text(97.1, 2.9, "predictive variance", ha="center", fontsize=4.4, color=COLORS["muted"])
    ax.imshow(schematic_uncertainty("entropy"), extent=(103.0, 109.2, 4.3, 10.5), origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="bilinear", zorder=3)
    ax.add_patch(Rectangle((103.0, 4.3), 6.2, 6.2, fill=False, edgecolor=COLORS["ink"], linewidth=0.6, zorder=4))
    ax.text(106.1, 2.9, "expected entropy", ha="center", fontsize=4.4, color=COLORS["muted"])


def save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.03, pil_kwargs={"compression": "tiff_lzw"})


def build_figure() -> plt.Figure:
    assets = load_image_assets()
    fig = plt.figure(figsize=(7.2, 7.05), constrained_layout=False)
    ax_main = fig.add_axes([0.025, 0.475, 0.95, 0.505])
    ax_fg = fig.add_axes([0.025, 0.175, 0.306, 0.265])
    ax_cg = fig.add_axes([0.347, 0.175, 0.306, 0.265])
    ax_fd = fig.add_axes([0.669, 0.175, 0.306, 0.265])
    ax_footer = fig.add_axes([0.025, 0.025, 0.95, 0.125])

    draw_main_panel(ax_main, assets)
    draw_fg_gim_panel(ax_fg)
    draw_cg_gfm_panel(ax_cg)
    draw_fdfm_panel(ax_fd)
    draw_footer_panel(ax_footer, assets)
    return fig


def main() -> None:
    fig = build_figure()
    save_figure(fig, OUTPUT_STEM)
    plt.close(fig)
    print(f"Saved figure bundle to {OUTPUT_STEM.parent}")


if __name__ == "__main__":
    main()
