#!/usr/bin/env python3
"""Draw a journal-style DG-CMFNet architecture with FG-GIM, CG-GFM and FDFM insets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 183.0
FIGURE_HEIGHT_MM = 137.0


COLORS = {
    "ink": "#252B31",
    "muted": "#626C75",
    "line": "#3E464D",
    "encoder_bg": "#FFF3CD",
    "decoder_bg": "#E4F0F8",
    "module_bg": "#FFFFFF",
    "conv": "#CBDDEC",
    "conv_top": "#EEF5FA",
    "conv_side": "#91A9BB",
    "deep": "#647C8D",
    "deep_top": "#AAB9C2",
    "deep_side": "#435866",
    "up": "#E7A477",
    "up_top": "#F7D8C3",
    "up_side": "#B8754E",
    "proj": "#C7A7E8",
    "proj_top": "#EADCF8",
    "proj_side": "#9874BD",
    "gim": "#A9D58F",
    "gim_dark": "#4E873B",
    "gim_pale": "#EDF7E8",
    "gfm": "#B9A7D9",
    "gfm_dark": "#695293",
    "gfm_pale": "#F2EDF8",
    "fgfm": "#F1D36D",
    "fgfm_dark": "#967210",
    "fgfm_pale": "#FFF9E8",
    "skip": "#9A7A2F",
    "frequency": "#D5524B",
    "residual": "#7C8992",
    "t1": "#DF754A",
    "t1ce": "#C44E75",
    "t2": "#527FBD",
    "flair": "#3C9B98",
    "tumor_1": "#F1645D",
    "tumor_2": "#FFD45A",
    "tumor_3": "#7657B5",
    "tumor_4": "#48CFC4",
}

MODALITIES = (
    ("T1", "t1", COLORS["t1"]),
    ("T1ce", "t1ce", COLORS["t1ce"]),
    ("T2", "t2", COLORS["t2"]),
    ("FLAIR", "flair", COLORS["flair"]),
)


@dataclass(frozen=True)
class ArchitectureSpec:
    encoder_channels: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
    decoder_channels: tuple[int, ...] = (1024, 512, 256, 128, 64, 32)
    gim_stages: tuple[int, ...] = (2, 3, 4)
    frequency_mapping: tuple[tuple[int, int], ...] = ((0, 3), (1, 4), (2, 5))


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.2,
            "font.weight": "normal",
            "axes.linewidth": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def lighten(color: str, amount: float) -> tuple[float, float, float]:
    rgb = np.asarray(mpl.colors.to_rgb(color))
    return tuple(rgb + (1.0 - rgb) * amount)


def darken(color: str, amount: float) -> tuple[float, float, float]:
    rgb = np.asarray(mpl.colors.to_rgb(color))
    return tuple(rgb * (1.0 - amount))


def panel_frame(ax: Axes, x: float, y: float, w: float, h: float, label: str) -> None:
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor="white",
            edgecolor=COLORS["ink"],
            linewidth=0.75,
            zorder=0,
        )
    )
    ax.text(
        x + 0.008,
        y + h - 0.011,
        label,
        ha="left",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color=COLORS["ink"],
        zorder=30,
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = COLORS["ink"],
    linewidth: float = 0.75,
    mutation_scale: float = 6.0,
    connectionstyle: str = "arc3",
    zorder: float = 6,
    shrink_a: float = 0.0,
    shrink_b: float = 0.0,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color=color,
            connectionstyle=connectionstyle,
            shrinkA=shrink_a,
            shrinkB=shrink_b,
            capstyle="round",
            joinstyle="round",
            zorder=zorder,
        )
    )


def polyline_arrow(
    ax: Axes,
    points: Iterable[tuple[float, float]],
    *,
    color: str,
    linewidth: float = 0.65,
    zorder: float = 4,
    linestyle: str = "-",
) -> None:
    pts = list(points)
    if len(pts) < 2:
        return
    for p0, p1 in zip(pts[:-2], pts[1:-1]):
        ax.plot(
            [p0[0], p1[0]],
            [p0[1], p1[1]],
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            solid_capstyle="round",
            zorder=zorder,
        )
    arrow(
        ax,
        pts[-2],
        pts[-1],
        color=color,
        linewidth=linewidth,
        mutation_scale=5.2,
        zorder=zorder,
    )


def cuboid(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    face: str,
    depth: float = 0.006,
    edge: str = COLORS["line"],
    linewidth: float = 0.48,
    zorder: float = 10,
) -> tuple[float, float]:
    dx = depth
    dy = depth * 0.72
    ax.add_patch(
        Polygon(
            [(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
            closed=True,
            facecolor=lighten(face, 0.42),
            edgecolor=edge,
            linewidth=linewidth,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Polygon(
            [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
            closed=True,
            facecolor=darken(face, 0.22),
            edgecolor=edge,
            linewidth=linewidth,
            zorder=zorder + 0.1,
        )
    )
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=face,
            edgecolor=edge,
            linewidth=linewidth,
            zorder=zorder + 0.2,
        )
    )
    return x + w + dx, y + h / 2


def modality_stack(
    ax: Axes,
    x: float,
    center_y: float,
    height: float,
    *,
    width: float = 0.0085,
    gap: float = 0.0052,
    depth: float = 0.0048,
    zorder: float = 10,
) -> tuple[float, float]:
    colors = [COLORS["t1"], COLORS["t1ce"], COLORS["t2"], COLORS["flair"]]
    y = center_y - height / 2
    for idx in reversed(range(4)):
        cuboid(
            ax,
            x + idx * gap,
            y + idx * 0.0013,
            width,
            height,
            face=lighten(colors[idx], 0.56),
            depth=depth,
            edge=darken(colors[idx], 0.18),
            linewidth=0.48,
            zorder=zorder + (4 - idx) * 0.1,
        )
    return x + 3 * gap + width + depth, center_y


def decoder_unit(
    ax: Axes,
    x: float,
    center_y: float,
    height: float,
    *,
    bottleneck: bool = False,
    zorder: float = 13,
) -> tuple[float, float]:
    y = center_y - height / 2
    if bottleneck:
        return cuboid(
            ax,
            x,
            y,
            0.015,
            height,
            face=COLORS["deep"],
            depth=0.006,
            zorder=zorder,
        )
    cuboid(
        ax,
        x,
        y + 0.003,
        0.008,
        height - 0.006,
        face=COLORS["up"],
        depth=0.0045,
        zorder=zorder,
    )
    return cuboid(
        ax,
        x + 0.012,
        y,
        0.011,
        height,
        face=COLORS["conv"],
        depth=0.0055,
        zorder=zorder + 0.4,
    )


def op_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    face: str = "white",
    edge: str = COLORS["line"],
    fontsize: float = 5.4,
    linewidth: float = 0.65,
    text_color: str = COLORS["ink"],
    zorder: float = 14,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.0015,rounding_size=0.004",
            facecolor=face,
            edgecolor=edge,
            linewidth=linewidth,
            zorder=zorder,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=text_color,
        fontweight="bold",
        linespacing=1.05,
        zorder=zorder + 1,
    )


def operator_circle(
    ax: Axes,
    x: float,
    y: float,
    symbol: str,
    *,
    radius: float = 0.0072,
    edge: str = COLORS["line"],
    face: str = "white",
    text_color: str | None = None,
    zorder: float = 18,
) -> None:
    ax.add_patch(
        Circle((x, y), radius, facecolor=face, edgecolor=edge, linewidth=0.65, zorder=zorder)
    )
    ax.text(
        x,
        y - 0.0002,
        symbol,
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=text_color or edge,
        zorder=zorder + 1,
    )


def mri_tile(
    ax: Axes,
    image: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    label: str | None = None,
    label_color: str = COLORS["ink"],
    zorder: float = 12,
) -> None:
    depth = 0.006
    dy = depth * 0.72
    ax.add_patch(
        Polygon(
            [(x, y + h), (x + depth, y + h + dy), (x + w + depth, y + h + dy), (x + w, y + h)],
            facecolor="#44484C",
            edgecolor=COLORS["line"],
            linewidth=0.48,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Polygon(
            [(x + w, y), (x + w + depth, y + dy), (x + w + depth, y + h + dy), (x + w, y + h)],
            facecolor="#191C1F",
            edgecolor=COLORS["line"],
            linewidth=0.48,
            zorder=zorder,
        )
    )
    ax.imshow(
        image,
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        extent=(x, x + w, y, y + h),
        interpolation="bilinear",
        zorder=zorder + 0.2,
    )
    ax.add_patch(
        Rectangle((x, y), w, h, fill=False, edgecolor=COLORS["line"], linewidth=0.55, zorder=zorder + 0.4)
    )
    if label:
        ax.text(
            x - 0.004,
            y + h / 2,
            label,
            ha="right",
            va="center",
            fontsize=5.5,
            fontweight="bold",
            color=label_color,
            zorder=zorder + 1,
        )


def segmentation_rgb(base: np.ndarray, segmentation: np.ndarray) -> np.ndarray:
    base = np.clip(np.asarray(base, dtype=float), 0.0, 1.0)
    rgb = np.repeat(base[..., None], 3, axis=-1) * 0.78
    label_colors = {
        1: mpl.colors.to_rgb(COLORS["tumor_1"]),
        2: mpl.colors.to_rgb(COLORS["tumor_2"]),
        3: mpl.colors.to_rgb(COLORS["tumor_3"]),
        4: mpl.colors.to_rgb(COLORS["tumor_4"]),
    }
    for label, color in label_colors.items():
        mask = segmentation == label
        if np.any(mask):
            rgb[mask] = 0.18 * rgb[mask] + 0.82 * np.asarray(color)
    return np.clip(rgb, 0.0, 1.0)


def segmentation_tile(
    ax: Axes,
    base: np.ndarray,
    segmentation: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
) -> None:
    mri_tile(ax, segmentation_rgb(base, segmentation), x, y, w, h)


def small_module_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    face: str,
    edge: str,
    *,
    fontsize: float = 5.2,
    zorder: float = 19,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.0012,rounding_size=0.0035",
            facecolor=face,
            edgecolor=edge,
            linewidth=0.65,
            zorder=zorder,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=COLORS["ink"],
        zorder=zorder + 1,
    )


def draw_overview(ax: Axes, spec: ArchitectureSpec, assets: dict[str, np.ndarray]) -> None:
    x0, y0, w, h = 0.015, 0.420, 0.970, 0.565
    panel_frame(ax, x0, y0, w, h, "(a) DG-CMFNet architecture")

    ax.add_patch(
        Rectangle(
            (0.026, 0.447),
            0.552,
            0.493,
            facecolor=COLORS["encoder_bg"],
            edgecolor="none",
            zorder=0.3,
        )
    )
    ax.add_patch(
        Rectangle(
            (0.578, 0.447),
            0.396,
            0.493,
            facecolor=COLORS["decoder_bg"],
            edgecolor="none",
            zorder=0.3,
        )
    )
    ax.text(0.333, 0.948, "weight-shared encoder", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=COLORS["muted"])
    ax.text(0.790, 0.948, "shared decoder", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=COLORS["muted"])

    input_x = 0.061
    tile_w, tile_h = 0.048, 0.061
    tile_centers = (0.850, 0.772, 0.694, 0.616)
    input_targets: list[tuple[float, float, str]] = []
    for (label, key, color), cy in zip(MODALITIES, tile_centers):
        mri_tile(
            ax,
            assets[key],
            input_x,
            cy - tile_h / 2,
            tile_w,
            tile_h,
            label=label,
            label_color=color,
        )
        input_targets.append((input_x + tile_w + 0.006, cy, color))

    centers = [0.840, 0.775, 0.705, 0.630, 0.555, 0.480]
    heights = [0.074, 0.068, 0.062, 0.057, 0.052, 0.047]
    encoder_x = [0.142, 0.217, 0.294, 0.374, 0.456, 0.538]
    encoder_ends: list[tuple[float, float]] = []
    gim_boxes: dict[int, tuple[float, float, float, float]] = {}

    # Long skip routes sit behind the encoder and decoder blocks.
    decoder_x = [0.619, 0.676, 0.735, 0.794, 0.851, 0.898]
    decoder_centers = [0.480, 0.555, 0.630, 0.705, 0.775, 0.840]
    decoder_heights = [0.047, 0.052, 0.057, 0.062, 0.068, 0.074]
    concat_x = [None, 0.669, 0.728, 0.787, 0.844, 0.891]

    # Draw input-to-shared-encoder routes in modality colours.
    l1_offsets = (0.018, 0.006, -0.006, -0.018)
    for (sx, sy, color), offset in zip(input_targets, l1_offsets):
        polyline_arrow(
            ax,
            [(sx, sy), (0.118, sy), (encoder_x[0] - 0.004, centers[0] + offset)],
            color=color,
            linewidth=0.62,
            zorder=5,
        )

    # Encoder tensors and the GIM refinement stages.
    for idx, (x, cy, stage_h, channels) in enumerate(zip(encoder_x, centers, heights, spec.encoder_channels)):
        end = modality_stack(ax, x, cy, stage_h, zorder=12)
        encoder_ends.append(end)
        ax.text(x + 0.011, cy - stage_h / 2 - 0.011, f"L{idx + 1}  {channels}", ha="center", va="top", fontsize=4.8, color=COLORS["ink"])
        if idx in spec.gim_stages:
            gx = end[0] + 0.006
            gy = cy - 0.013
            gim_boxes[idx] = (gx, gy, 0.047, 0.026)
            small_module_box(ax, gx, gy, 0.047, 0.026, "FG-GIM", COLORS["gim"], COLORS["gim_dark"], fontsize=4.5)
            arrow(ax, (end[0] + 0.001, cy), (gx - 0.002, cy), color=COLORS["gim_dark"], linewidth=0.65, zorder=16)

    # Multi-scale modality-concatenation skips.
    for enc_idx, dec_idx in zip(range(5), range(5, 0, -1)):
        source_x = encoder_ends[enc_idx][0]
        if enc_idx in gim_boxes:
            gx, _, gw, _ = gim_boxes[enc_idx]
            source_x = gx + gw
        target_x = float(concat_x[dec_idx])
        cy = centers[enc_idx]
        arrow(
            ax,
            (source_x + 0.002, cy),
            (target_x - 0.007, cy),
            color=COLORS["skip"],
            linewidth=0.68,
            mutation_scale=5.5,
            zorder=4,
        )

    # Encoder downsampling chain, using refined outputs at L3-L5.
    for idx in range(5):
        start_x = encoder_ends[idx][0]
        if idx in gim_boxes:
            gx, gy, gw, gh = gim_boxes[idx]
            start_x = gx + gw
            start_y = gy + gh / 2
        else:
            start_y = centers[idx]
        arrow(
            ax,
            (start_x + 0.002, start_y),
            (encoder_x[idx + 1] - 0.004, centers[idx + 1]),
            linewidth=0.78,
            mutation_scale=6.2,
            zorder=8,
        )

    # Global fusion at the bottleneck.
    gfm_x, gfm_y, gfm_w, gfm_h = 0.565, 0.462, 0.052, 0.036
    arrow(ax, (encoder_ends[-1][0] + 0.002, centers[-1]), (gfm_x - 0.003, centers[-1]), color=COLORS["gfm_dark"], linewidth=0.75, zorder=16)
    small_module_box(ax, gfm_x, gfm_y, gfm_w, gfm_h, "CG-GFM", COLORS["gfm"], COLORS["gfm_dark"], fontsize=4.6)

    # Frequency-guidance paths are placed behind the decoder units.
    fgfm_boxes: list[tuple[float, float, float, float]] = []
    for route_idx, (deep_idx, shallow_idx) in enumerate(spec.frequency_mapping):
        start = (decoder_x[deep_idx] + 0.027, decoder_centers[deep_idx])
        end = (decoder_x[shallow_idx] - 0.010, decoder_centers[shallow_idx] - 0.007)
        t = 0.52
        mx = start[0] * (1 - t) + end[0] * t
        my = start[1] * (1 - t) + end[1] * t
        box_w, box_h = 0.035, 0.020
        bx, by = mx - box_w / 2, my - box_h / 2
        fgfm_boxes.append((bx, by, box_w, box_h))
        arrow(ax, start, (bx - 0.002, my), color=COLORS["frequency"], linewidth=0.78, mutation_scale=5.5, zorder=7)
        small_module_box(ax, bx, by, box_w, box_h, "FDFM", COLORS["fgfm"], COLORS["fgfm_dark"], fontsize=4.2, zorder=17)
        arrow(ax, (bx + box_w + 0.002, my), end, color=COLORS["frequency"], linewidth=0.78, mutation_scale=5.5, zorder=8)

    # Decoder blocks, concat nodes, and the ordinary upsampling chain.
    decoder_ends: list[tuple[float, float]] = []
    for idx, (x, cy, stage_h, channels) in enumerate(zip(decoder_x, decoder_centers, decoder_heights, spec.decoder_channels)):
        if idx > 0:
            operator_circle(ax, float(concat_x[idx]), cy, "C", radius=0.0065, edge=COLORS["skip"], zorder=20)
        end = decoder_unit(ax, x, cy, stage_h, bottleneck=idx == 0, zorder=14)
        decoder_ends.append(end)
        ax.text(x + 0.010, cy - stage_h / 2 - 0.011, f"D{idx}  {channels}", ha="center", va="top", fontsize=4.8, color=COLORS["ink"])

    arrow(ax, (gfm_x + gfm_w + 0.002, centers[-1]), (decoder_x[0] - 0.003, decoder_centers[0]), color=COLORS["gfm_dark"], linewidth=0.75, zorder=16)
    for idx in range(5):
        target_x = float(concat_x[idx + 1])
        arrow(
            ax,
            (decoder_ends[idx][0] + 0.002, decoder_centers[idx]),
            (target_x - 0.007, decoder_centers[idx + 1] - 0.004),
            linewidth=0.78,
            mutation_scale=6.0,
            zorder=11,
        )
        arrow(
            ax,
            (target_x + 0.007, decoder_centers[idx + 1]),
            (decoder_x[idx + 1] - 0.003, decoder_centers[idx + 1]),
            linewidth=0.72,
            mutation_scale=5.5,
            zorder=11,
        )

    # Segmentation head and representative output.
    head_x, head_y = 0.930, decoder_centers[-1] - 0.022
    cuboid(ax, head_x, head_y, 0.008, 0.048, face=COLORS["proj"], depth=0.0045, zorder=15)
    arrow(ax, (decoder_ends[-1][0] + 0.001, decoder_centers[-1]), (head_x - 0.002, decoder_centers[-1]), linewidth=0.72, zorder=15)
    out_x, out_y, out_w, out_h = 0.946, 0.818, 0.033, 0.044
    arrow(ax, (head_x + 0.013, decoder_centers[-1]), (out_x - 0.002, decoder_centers[-1]), linewidth=0.72, zorder=15)
    segmentation_tile(ax, assets["flair"], assets["prediction"], out_x, out_y, out_w, out_h)

    # A compact, reference-like legend strip.
    legend_y = 0.424
    cuboid(ax, 0.064, legend_y, 0.005, 0.017, face=COLORS["conv"], depth=0.0030, zorder=22)
    ax.text(0.077, legend_y + 0.0085, "Conv block", ha="left", va="center", fontsize=4.4, color=COLORS["muted"])
    cuboid(ax, 0.159, legend_y, 0.005, 0.017, face=COLORS["up"], depth=0.0030, zorder=22)
    ax.text(0.172, legend_y + 0.0085, "Up + Conv", ha="left", va="center", fontsize=4.4, color=COLORS["muted"])
    modality_stack(ax, 0.260, legend_y + 0.0085, 0.017, width=0.0036, gap=0.0022, depth=0.0025, zorder=22)
    ax.text(0.280, legend_y + 0.0085, "four modalities", ha="left", va="center", fontsize=4.4, color=COLORS["muted"])
    operator_circle(ax, 0.388, legend_y + 0.0085, "C", radius=0.0048, edge=COLORS["skip"], zorder=22)
    ax.text(0.399, legend_y + 0.0085, "concatenate", ha="left", va="center", fontsize=4.4, color=COLORS["muted"])
    arrow(ax, (0.740, legend_y + 0.0085), (0.775, legend_y + 0.0085), color=COLORS["frequency"], linewidth=0.8, mutation_scale=5.0, zorder=22)
    ax.text(0.781, legend_y + 0.0085, "frequency guidance", ha="left", va="center", fontsize=4.4, color=COLORS["muted"])


def draw_sparse_graph(ax: Axes, cx: float, cy: float, sx: float, sy: float) -> None:
    nodes = [
        (-0.62, 0.54, COLORS["t1"]),
        (0.00, 0.72, COLORS["t1ce"]),
        (0.62, 0.48, COLORS["t2"]),
        (-0.68, -0.10, COLORS["flair"]),
        (0.05, 0.06, COLORS["t1"]),
        (0.70, -0.24, COLORS["t1ce"]),
        (-0.20, -0.70, COLORS["t2"]),
    ]
    edges = [(0, 1), (1, 2), (0, 4), (1, 4), (2, 4), (3, 4), (4, 5), (3, 6), (4, 6), (5, 6)]
    coords = [(cx + dx * sx, cy + dy * sy) for dx, dy, _ in nodes]
    for a, b in edges:
        ax.plot([coords[a][0], coords[b][0]], [coords[a][1], coords[b][1]], color="#9BA5AC", linewidth=0.48, zorder=10)
    for (x, y), (_, _, color) in zip(coords, nodes):
        ax.add_patch(Circle((x, y), 0.0046, facecolor=color, edgecolor="white", linewidth=0.45, zorder=12))


def draw_gim_panel(ax: Axes) -> None:
    x0, y0, w, h = 0.015, 0.015, 0.316, 0.388
    panel_frame(ax, x0, y0, w, h, "(b) FG-GIM")
    cy = 0.225

    input_end = modality_stack(ax, x0 + 0.020, cy, 0.076, width=0.009, gap=0.0048, depth=0.0048, zorder=13)
    ax.text(x0 + 0.032, cy + 0.052, "features", ha="center", va="bottom", fontsize=4.7, color=COLORS["muted"])

    pool_x, pool_y, pool_w, pool_h = x0 + 0.064, cy - 0.034, 0.048, 0.068
    arrow(ax, (input_end[0] + 0.003, cy), (pool_x - 0.003, cy), color=COLORS["gim_dark"], linewidth=0.72, zorder=14)
    op_box(ax, pool_x, pool_y, pool_w, pool_h, "Adaptive\npool", face=COLORS["gim_pale"], edge=COLORS["gim_dark"], fontsize=5.0)
    ax.text(pool_x + pool_w / 2, pool_y - 0.013, "8×8×8", ha="center", va="top", fontsize=4.6, color=COLORS["muted"])

    graph_cx = x0 + 0.148
    arrow(ax, (pool_x + pool_w + 0.003, cy), (graph_cx - 0.031, cy), color=COLORS["gim_dark"], linewidth=0.72, zorder=14)
    draw_sparse_graph(ax, graph_cx, cy, 0.029, 0.041)
    ax.text(graph_cx, cy + 0.058, "sparse cross-modal graph", ha="center", va="bottom", fontsize=4.6, color=COLORS["gim_dark"])

    gat_x, gat_y, gat_w, gat_h = x0 + 0.183, cy - 0.037, 0.044, 0.074
    arrow(ax, (graph_cx + 0.033, cy), (gat_x - 0.003, cy), color=COLORS["gim_dark"], linewidth=0.72, zorder=14)
    op_box(ax, gat_x, gat_y, gat_w, gat_h, "GAT", face=COLORS["gim"], edge=COLORS["gim_dark"], fontsize=5.8)
    for idx in range(4):
        ax.add_patch(Rectangle((gat_x + 0.006 + idx * 0.0085, gat_y + gat_h - 0.009), 0.006, 0.004, facecolor=darken(COLORS["gim"], 0.08 * idx), edgecolor="none", zorder=17))
    ax.text(gat_x + gat_w / 2, gat_y - 0.013, "4 heads", ha="center", va="top", fontsize=4.6, color=COLORS["muted"])

    rec_x = x0 + 0.240
    arrow(ax, (gat_x + gat_w + 0.003, cy), (rec_x - 0.003, cy), color=COLORS["gim_dark"], linewidth=0.72, zorder=14)
    cuboid(ax, rec_x, cy - 0.030, 0.007, 0.060, face=COLORS["proj"], depth=0.004, zorder=15)
    ax.text(rec_x + 0.004, cy + 0.043, "Up + 1×1×1", ha="center", va="bottom", fontsize=4.4, color=COLORS["muted"])

    add_x = x0 + 0.260
    operator_circle(ax, add_x, cy, "+", radius=0.0064, edge=COLORS["gim_dark"], zorder=18)
    arrow(ax, (rec_x + 0.013, cy), (add_x - 0.007, cy), color=COLORS["gim_dark"], linewidth=0.68, zorder=16)

    concat_x = x0 + 0.282
    operator_circle(ax, concat_x, cy, "C", radius=0.0064, edge=COLORS["skip"], zorder=18)
    arrow(ax, (add_x + 0.007, cy), (concat_x - 0.007, cy), color=COLORS["gim_dark"], linewidth=0.68, zorder=16)

    raw_y = y0 + 0.072
    polyline_arrow(
        ax,
        [
            (x0 + 0.032, cy - 0.042),
            (x0 + 0.032, raw_y),
            (add_x, raw_y),
            (add_x, cy - 0.007),
        ],
        color=COLORS["residual"],
        linewidth=0.58,
        zorder=8,
    )
    ax.plot([x0 + 0.032, concat_x], [raw_y, raw_y], color=COLORS["residual"], linewidth=0.58, zorder=8)
    arrow(ax, (concat_x, raw_y), (concat_x, cy - 0.007), color=COLORS["residual"], linewidth=0.58, mutation_scale=5.0, zorder=8)
    ax.text(x0 + 0.152, raw_y - 0.012, "raw-feature auxiliary skip", ha="center", va="top", fontsize=4.5, color=COLORS["muted"])

    output_x = x0 + 0.296
    arrow(ax, (concat_x + 0.007, cy), (output_x - 0.003, cy), color=COLORS["skip"], linewidth=0.68, zorder=16)
    modality_stack(ax, output_x, cy, 0.062, width=0.0048, gap=0.0024, depth=0.0032, zorder=15)


def draw_token_grid(ax: Axes, x: float, y: float, cols: int = 4, rows: int = 4) -> None:
    colors = [COLORS["t1"], COLORS["t1ce"], COLORS["t2"], COLORS["flair"]]
    cell_w, cell_h, gap = 0.0062, 0.0080, 0.0022
    for row in range(rows):
        for col in range(cols):
            ax.add_patch(
                Rectangle(
                    (x + col * (cell_w + gap), y + (rows - 1 - row) * (cell_h + gap)),
                    cell_w,
                    cell_h,
                    facecolor=lighten(colors[(row + col) % 4], 0.10),
                    edgecolor="white",
                    linewidth=0.35,
                    zorder=15,
                )
            )


def draw_transformer_block(ax: Axes, x: float, y: float, w: float, h: float) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.002,rounding_size=0.004",
            facecolor=COLORS["gfm_pale"],
            edgecolor=COLORS["gfm_dark"],
            linewidth=0.7,
            zorder=12,
        )
    )
    row_y = [y + h * 0.68, y + h * 0.31]
    labels = [("LN", "MHSA", "+"), ("LN", "MLP", "+")]
    for cy, row in zip(row_y, labels):
        left = x + 0.007
        widths = (0.018, 0.032, 0.016)
        for idx, (label, box_w) in enumerate(zip(row, widths)):
            face = "white" if idx != 1 else COLORS["gfm"]
            edge = COLORS["gfm_dark"]
            op_box(ax, left, cy - 0.012, box_w, 0.024, label, face=face, edge=edge, fontsize=4.2, linewidth=0.5, zorder=14)
            if idx < 2:
                arrow(ax, (left + box_w + 0.001, cy), (left + box_w + 0.006, cy), color=edge, linewidth=0.52, mutation_scale=4.2, zorder=16)
            left += box_w + 0.007
    ax.text(x + w - 0.005, y + h - 0.005, "×2", ha="right", va="top", fontsize=4.8, fontweight="bold", color=COLORS["gfm_dark"], zorder=18)
    ax.text(x + w / 2, y - 0.012, "8-head global attention", ha="center", va="top", fontsize=4.5, color=COLORS["muted"])


def draw_gfm_panel(ax: Axes) -> None:
    x0, y0, w, h = 0.342, 0.015, 0.316, 0.388
    panel_frame(ax, x0, y0, w, h, "(c) CG-GFM")
    cy = 0.226

    input_end = modality_stack(ax, x0 + 0.020, cy, 0.078, width=0.009, gap=0.0048, depth=0.0048, zorder=13)
    ax.text(x0 + 0.043, cy + 0.053, "bottleneck", ha="center", va="bottom", fontsize=4.7, color=COLORS["muted"])

    patch_x = x0 + 0.062
    cuboid(ax, patch_x, cy - 0.031, 0.007, 0.062, face=COLORS["proj"], depth=0.0042, zorder=14)
    arrow(ax, (input_end[0] + 0.003, cy), (patch_x - 0.003, cy), color=COLORS["gfm_dark"], linewidth=0.72, zorder=15)
    ax.text(patch_x + 0.004, cy + 0.045, "1×1×1", ha="center", va="bottom", fontsize=4.3, color=COLORS["muted"])

    tokens_x, tokens_y = x0 + 0.084, cy - 0.019
    arrow(ax, (patch_x + 0.014, cy), (tokens_x - 0.003, cy), color=COLORS["gfm_dark"], linewidth=0.72, zorder=15)
    draw_token_grid(ax, tokens_x, tokens_y)
    ax.text(tokens_x + 0.015, tokens_y - 0.012, "modality tokens", ha="center", va="top", fontsize=4.5, color=COLORS["muted"])

    pos_x = x0 + 0.128
    operator_circle(ax, pos_x, cy, "+P", radius=0.0080, edge=COLORS["gfm_dark"], zorder=18)
    arrow(ax, (tokens_x + 0.034, cy), (pos_x - 0.009, cy), color=COLORS["gfm_dark"], linewidth=0.68, zorder=16)

    trans_x, trans_y, trans_w, trans_h = x0 + 0.143, cy - 0.072, 0.092, 0.144
    arrow(ax, (pos_x + 0.009, cy), (trans_x - 0.003, cy), color=COLORS["gfm_dark"], linewidth=0.72, zorder=16)
    draw_transformer_block(ax, trans_x, trans_y, trans_w, trans_h)

    fold_x, fold_y, fold_w, fold_h = x0 + 0.245, cy - 0.035, 0.033, 0.070
    arrow(ax, (trans_x + trans_w + 0.003, cy), (fold_x - 0.003, cy), color=COLORS["gfm_dark"], linewidth=0.72, zorder=16)
    op_box(ax, fold_x, fold_y, fold_w, fold_h, "Split\n+ Fold", face="white", edge=COLORS["gfm_dark"], fontsize=4.7)

    add_x = x0 + 0.288
    operator_circle(ax, add_x, cy, "+", radius=0.0066, edge=COLORS["gfm_dark"], zorder=19)
    arrow(ax, (fold_x + fold_w + 0.003, cy), (add_x - 0.007, cy), color=COLORS["gfm_dark"], linewidth=0.68, zorder=17)

    residual_y = y0 + 0.072
    polyline_arrow(
        ax,
        [(x0 + 0.032, cy - 0.044), (x0 + 0.032, residual_y), (add_x, residual_y), (add_x, cy - 0.007)],
        color=COLORS["residual"],
        linewidth=0.58,
        zorder=8,
    )
    ax.text(x0 + 0.157, residual_y - 0.012, "modality-wise residual", ha="center", va="top", fontsize=4.5, color=COLORS["muted"])

    output_x = x0 + 0.299
    arrow(ax, (add_x + 0.007, cy), (output_x - 0.002, cy), color=COLORS["gfm_dark"], linewidth=0.68, zorder=17)
    modality_stack(ax, output_x, cy, 0.062, width=0.0044, gap=0.0020, depth=0.0030, zorder=15)


def draw_frequency_texture(ax: Axes, x: float, y: float, w: float, h: float, *, high: bool) -> None:
    n = 24
    yy, xx = np.mgrid[0:n, 0:n]
    if high:
        image = 0.50 + 0.40 * np.sin(xx * 1.65) * np.sin(yy * 1.35)
    else:
        image = 0.28 + 0.62 * np.exp(-((xx - 12) ** 2 + (yy - 12) ** 2) / 70.0)
    ax.imshow(image, cmap="gray", vmin=0, vmax=1, extent=(x, x + w, y, y + h), interpolation="bilinear", zorder=14)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=COLORS["line"], linewidth=0.5, zorder=15))


def draw_fgfm_panel(ax: Axes) -> None:
    x0, y0, w, h = 0.669, 0.015, 0.316, 0.388
    panel_frame(ax, x0, y0, w, h, "(d) FDFM")
    deep_y = 0.283
    shallow_y = 0.145

    cuboid(ax, x0 + 0.022, deep_y - 0.032, 0.016, 0.064, face=COLORS["deep"], depth=0.0055, zorder=14)
    ax.text(x0 + 0.052, deep_y + 0.048, "deep feature", ha="center", va="bottom", fontsize=4.7, color=COLORS["muted"])

    deep_lp_x = x0 + 0.067
    arrow(ax, (x0 + 0.045, deep_y), (deep_lp_x - 0.003, deep_y), color=COLORS["fgfm_dark"], linewidth=0.72, zorder=15)
    op_box(ax, deep_lp_x, deep_y - 0.025, 0.043, 0.050, "LP\n3×3×3", face=COLORS["fgfm_pale"], edge=COLORS["fgfm_dark"], fontsize=4.7)

    conv_x = x0 + 0.123
    arrow(ax, (deep_lp_x + 0.046, deep_y), (conv_x - 0.003, deep_y), color=COLORS["fgfm_dark"], linewidth=0.70, zorder=15)
    op_box(ax, conv_x, deep_y - 0.027, 0.046, 0.054, "Conv\n3×3×3", face=lighten(COLORS["fgfm"], 0.42), edge=COLORS["fgfm_dark"], fontsize=4.7)

    gate_x, gate_y = x0 + 0.184, deep_y - 0.025
    arrow(ax, (conv_x + 0.049, deep_y), (gate_x - 0.003, deep_y), color=COLORS["fgfm_dark"], linewidth=0.70, zorder=15)
    draw_frequency_texture(ax, gate_x, gate_y, 0.030, 0.050, high=False)
    ax.text(gate_x + 0.015, gate_y + 0.061, "tanh gate", ha="center", va="bottom", fontsize=4.5, color=COLORS["fgfm_dark"])

    # Shallow branch: separate low- and high-frequency detail.
    cuboid(ax, x0 + 0.022, shallow_y - 0.038, 0.016, 0.076, face=COLORS["conv"], depth=0.0055, zorder=14)
    ax.text(x0 + 0.052, shallow_y + 0.052, "shallow feature", ha="center", va="bottom", fontsize=4.7, color=COLORS["muted"])
    shallow_split_x = x0 + 0.055
    ax.plot([x0 + 0.045, shallow_split_x], [shallow_y, shallow_y], color=COLORS["fgfm_dark"], linewidth=0.66, zorder=13)

    shallow_lp_x, shallow_lp_y = x0 + 0.071, shallow_y + 0.030
    polyline_arrow(
        ax,
        [(shallow_split_x, shallow_y), (shallow_split_x, shallow_lp_y), (shallow_lp_x - 0.003, shallow_lp_y)],
        color=COLORS["fgfm_dark"],
        linewidth=0.62,
        zorder=13,
    )
    op_box(ax, shallow_lp_x, shallow_lp_y - 0.020, 0.042, 0.040, "LP", face=COLORS["fgfm_pale"], edge=COLORS["fgfm_dark"], fontsize=5.1)

    sub_x = x0 + 0.135
    arrow(ax, (shallow_split_x, shallow_y), (sub_x - 0.007, shallow_y), color=COLORS["fgfm_dark"], linewidth=0.66, zorder=14)
    operator_circle(ax, sub_x, shallow_y, "-", radius=0.0067, edge=COLORS["fgfm_dark"], zorder=18)
    polyline_arrow(
        ax,
        [(shallow_lp_x + 0.045, shallow_lp_y), (sub_x, shallow_lp_y), (sub_x, shallow_y + 0.007)],
        color=COLORS["fgfm_dark"],
        linewidth=0.60,
        zorder=13,
    )

    high_x, high_y = x0 + 0.154, shallow_y - 0.025
    arrow(ax, (sub_x + 0.007, shallow_y), (high_x - 0.003, shallow_y), color=COLORS["fgfm_dark"], linewidth=0.66, zorder=15)
    draw_frequency_texture(ax, high_x, high_y, 0.030, 0.050, high=True)
    ax.text(high_x + 0.015, high_y - 0.011, "high-pass", ha="center", va="top", fontsize=4.4, color=COLORS["muted"])

    multiply_x, multiply_y = x0 + 0.225, 0.205
    arrow(ax, (gate_x + 0.033, deep_y), (multiply_x - 0.006, multiply_y + 0.005), color=COLORS["frequency"], linewidth=0.76, zorder=16)
    arrow(ax, (high_x + 0.033, shallow_y), (multiply_x - 0.006, multiply_y - 0.005), color=COLORS["frequency"], linewidth=0.76, zorder=16)
    operator_circle(ax, multiply_x, multiply_y, "x", radius=0.0072, edge=COLORS["frequency"], text_color=COLORS["frequency"], zorder=19)

    add_x = x0 + 0.265
    arrow(ax, (multiply_x + 0.007, multiply_y), (add_x - 0.007, multiply_y), color=COLORS["frequency"], linewidth=0.76, zorder=17)
    operator_circle(ax, add_x, multiply_y, "+", radius=0.0072, edge=COLORS["frequency"], text_color=COLORS["frequency"], zorder=19)

    residual_y = y0 + 0.060
    polyline_arrow(
        ax,
        [(x0 + 0.030, shallow_y - 0.044), (x0 + 0.030, residual_y), (add_x, residual_y), (add_x, multiply_y - 0.007)],
        color=COLORS["residual"],
        linewidth=0.58,
        zorder=8,
    )
    ax.text(x0 + 0.152, residual_y - 0.012, "residual boundary", ha="center", va="top", fontsize=4.5, color=COLORS["muted"])

    output_x = x0 + 0.285
    arrow(ax, (add_x + 0.007, multiply_y), (output_x - 0.003, multiply_y), color=COLORS["frequency"], linewidth=0.76, zorder=17)
    cuboid(ax, output_x, multiply_y - 0.036, 0.014, 0.072, face=COLORS["fgfm"], depth=0.0048, zorder=15)
    ax.text(output_x + 0.007, multiply_y + 0.050, "refined", ha="center", va="bottom", fontsize=4.5, color=COLORS["fgfm_dark"])


def build_figure(spec: ArchitectureSpec, assets: dict[str, np.ndarray]) -> Figure:
    configure_matplotlib()
    fig = plt.figure(figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    draw_overview(ax, spec, assets)
    draw_gim_panel(ax)
    draw_gfm_panel(ax)
    draw_fgfm_panel(ax)
    return fig


def export_figure(fig: Figure, output_dir: Path, stem: str, dpi: int, preview_dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.tiff",
        output_dir / f"{stem}.png",
    ]
    fig.savefig(
        outputs[0],
        format="svg",
        metadata={
            "Title": "DG-CMFNet architecture",
            "Description": "Overall DG-CMFNet with FG-GIM, CG-GFM and FDFM module diagrams",
            "Creator": "Matplotlib",
        },
    )
    fig.savefig(
        outputs[1],
        format="pdf",
        metadata={
            "Title": "DG-CMFNet architecture",
            "Subject": "Overall DG-CMFNet with FG-GIM, CG-GFM and FDFM module diagrams",
            "Creator": "Matplotlib",
        },
    )
    fig.savefig(outputs[2], format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(outputs[3], format="png", dpi=preview_dpi)
    plt.close(fig)
    return outputs


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset",
        type=Path,
        default=repo_root / "Paper/figures/assets/dgcmfnet_architecture_mri_slices.npz",
    )
    parser.add_argument("--output-dir", type=Path, default=repo_root / "Paper/figures")
    parser.add_argument("--stem", default="dgcmfnet_architecture_submission")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--preview-dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.asset) as loaded:
        assets = {key: loaded[key].copy() for key in loaded.files}
    figure = build_figure(ArchitectureSpec(), assets)
    for path in export_figure(figure, args.output_dir, args.stem, args.dpi, args.preview_dpi):
        print(path)


if __name__ == "__main__":
    main()
