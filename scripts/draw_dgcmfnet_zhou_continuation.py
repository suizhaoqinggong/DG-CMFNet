#!/usr/bin/env python3
"""Draw DG-CMFNet in a Tongxue-Zhou continuation style.

This is a ground-up redraw.  It deliberately uses the recurring visual
grammar in Zhou's recent medical-image-segmentation papers: four retained
modality lanes, pastel 2.5-D feature slabs, embedded coloured method blocks,
thin black topology lines, task boxes, and a complete operation legend.

Figure contract
---------------
Core conclusion: DG-CMFNet coordinates local cross-modal graph interaction,
global bottleneck fusion, and deep-to-shallow frequency guidance inside one
shared-weight multi-modal encoder and one fused decoder.
Archetype: schematic-led composite.
Outputs: editable SVG/PDF plus 600-dpi TIFF and PNG preview.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dgcmfnet_mplconfig")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

MM_PER_INCH = 25.4

INK = "#1E2329"
MUTED = "#68727D"
ENCODER = "#C7D7EA"
ENCODER_SIDE = "#7087A0"
ENCODER_TOP = "#EAF1F8"
DOWN = "#7A8796"
DOWN_SIDE = "#434E5A"
DECODER = "#E2A274"
DECODER_SIDE = "#9E5936"
DECODER_TOP = "#F4D4BD"
HEAD = "#C8A4D7"
HEAD_SIDE = "#765286"
HEAD_TOP = "#E9D8EF"

GREEN = "#B8DDA5"
GREEN_EDGE = "#4D8B3D"
BLUE = "#C8D8EE"
BLUE_EDGE = "#5577A5"
GOLD = "#F7D77A"
GOLD_EDGE = "#A57400"
PURPLE = "#D6C5E4"
PURPLE_EDGE = "#75578A"
CORAL = "#F6C5BD"
CORAL_EDGE = "#D94A45"

PANEL_ENCODER = "#FFF4CF"
PANEL_DECODER = "#E8F2FA"
PANEL_UQ = "#F5F5F5"

MODALITY_COLORS = {
    "T1": "#E58B36",
    "T1ce": "#5C9ED6",
    "T2": "#55A879",
    "FLAIR": "#9A74C2",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif", "serif"],
            "font.size": 7.0,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def figure_canvas(width_mm: float, height_mm: float) -> tuple[Figure, Axes]:
    fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    return fig, ax


def text(
    ax: Axes,
    x: float,
    y: float,
    value: str,
    *,
    size: float = 7.0,
    color: str = INK,
    weight: str = "normal",
    ha: str = "center",
    va: str = "center",
    rotation: float = 0,
    style: str = "normal",
    zorder: int = 20,
    linespacing: float = 1.08,
) -> None:
    ax.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        rotation=rotation,
        fontstyle=style,
        zorder=zorder,
        linespacing=linespacing,
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 0.8,
    mutation: float = 6.0,
    style: str = "-|>",
    zorder: int = 8,
    connectionstyle: str = "arc3",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=mutation,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=connectionstyle,
            zorder=zorder,
        )
    )


def route_arrow(
    ax: Axes,
    points: Sequence[tuple[float, float]],
    *,
    color: str = INK,
    lw: float = 0.75,
    linestyle: str | tuple = "solid",
    mutation: float = 5.5,
    zorder: int = 7,
) -> None:
    if len(points) < 2:
        raise ValueError("route_arrow requires at least two points")
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
    path = MplPath(points, codes)
    ax.add_patch(
        PathPatch(
            path,
            fill=False,
            edgecolor=color,
            linewidth=lw,
            linestyle=linestyle,
            capstyle="round",
            joinstyle="round",
            zorder=zorder,
        )
    )
    arrow(ax, points[-2], points[-1], color=color, lw=lw, mutation=mutation, zorder=zorder + 1)


def panel(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    title: str,
    face: str,
    *,
    title_size: float = 8.5,
) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=INK, linewidth=0.9, zorder=0))
    ax.text(
        x + 0.008,
        y + h - 0.012,
        f"({label}) {title}",
        fontsize=title_size,
        color=INK,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=30,
        bbox={"facecolor": face, "edgecolor": "none", "pad": 0.8},
    )


def module_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    face: str,
    edge: str,
    size: float = 6.5,
    radius: float = 0.006,
    lw: float = 0.8,
    zorder: int = 12,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.002,rounding_size={radius}",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder,
        )
    )
    text(ax, x + w / 2, y + h / 2, label, size=size, weight="bold", zorder=zorder + 1)


def op_circle(
    ax: Axes,
    x: float,
    y: float,
    symbol: str,
    *,
    radius: float = 0.011,
    edge: str = INK,
    face: str = "white",
    size: float = 8.0,
    zorder: int = 15,
) -> None:
    ax.add_patch(Circle((x, y), radius, facecolor=face, edgecolor=edge, linewidth=0.85, zorder=zorder))
    text(ax, x, y, symbol, size=size, weight="bold", color=edge, zorder=zorder + 1)


def slab(
    ax: Axes,
    x: float,
    y: float,
    *,
    w: float = 0.012,
    h: float = 0.035,
    depth_x: float = 0.005,
    depth_y: float = 0.006,
    front: str = ENCODER,
    side: str = ENCODER_SIDE,
    top: str = ENCODER_TOP,
    edge: str = INK,
    lw: float = 0.6,
    zorder: int = 12,
) -> None:
    x0 = x - w / 2
    y0 = y - h / 2
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor=front, edgecolor=edge, linewidth=lw, zorder=zorder))
    ax.add_patch(
        Polygon(
            [(x0 + w, y0), (x0 + w + depth_x, y0 + depth_y), (x0 + w + depth_x, y0 + h + depth_y), (x0 + w, y0 + h)],
            closed=True,
            facecolor=side,
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder - 1,
        )
    )
    ax.add_patch(
        Polygon(
            [(x0, y0 + h), (x0 + depth_x, y0 + h + depth_y), (x0 + w + depth_x, y0 + h + depth_y), (x0 + w, y0 + h)],
            closed=True,
            facecolor=top,
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder + 1,
        )
    )


def slab_stack(
    ax: Axes,
    x: float,
    y: float,
    *,
    count: int = 4,
    spacing: float = 0.006,
    w: float = 0.020,
    h: float = 0.072,
) -> None:
    colors = ["#6EA4D4", "#64B5A2", "#B38BCB", "#A7B8C9"]
    for idx in reversed(range(count)):
        slab(
            ax,
            x + idx * spacing,
            y + idx * spacing * 0.35,
            w=w,
            h=h,
            depth_x=0.006,
            depth_y=0.006,
            front=colors[idx % len(colors)],
            side=ENCODER_SIDE,
            top=ENCODER_TOP,
            zorder=10 + count - idx,
        )


def _overlay_rgb(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    base = np.clip(image, 0, 1)
    rgb = np.repeat(base[..., None], 3, axis=-1) * 0.72
    colors = {1: np.array([0.98, 0.85, 0.10]), 2: np.array([0.15, 0.72, 0.30]), 3: np.array([0.95, 0.12, 0.18])}
    for value, color in colors.items():
        mask = labels == value
        rgb[mask] = 0.25 * rgb[mask] + 0.75 * color
    return rgb


def thumbnail(
    ax: Axes,
    image: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    label: str | None = None,
    label_color: str = INK,
    labels: np.ndarray | None = None,
    border: str = INK,
    cube: bool = True,
) -> None:
    if cube:
        dx, dy = w * 0.12, h * 0.08
        ax.add_patch(
            Polygon(
                [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                closed=True,
                facecolor="#0B0B0B",
                edgecolor=border,
                linewidth=0.6,
                zorder=2,
            )
        )
        ax.add_patch(
            Polygon(
                [(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                closed=True,
                facecolor="#363636",
                edgecolor=border,
                linewidth=0.6,
                zorder=3,
            )
        )
    shown = _overlay_rgb(image, labels) if labels is not None else image
    ax.imshow(
        shown,
        cmap=None if labels is not None else "gray",
        extent=(x, x + w, y, y + h),
        aspect="auto",
        interpolation="bilinear",
        zorder=4,
    )
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=border, linewidth=0.7, zorder=5))
    if label is not None:
        text(ax, x + w / 2, y - 0.012, label, size=6.2, color=label_color, weight="bold", va="top")


def story_arrow(ax: Axes, x: float, y_top: float, y_bottom: float) -> None:
    ax.plot([x, x], [y_bottom + 0.018, y_top], color=INK, linewidth=0.8, zorder=5)
    ax.add_patch(
        Polygon(
            [(x - 0.012, y_bottom + 0.020), (x + 0.012, y_bottom + 0.020), (x, y_bottom)],
            closed=True,
            facecolor="white",
            edgecolor=INK,
            linewidth=0.8,
            zorder=6,
        )
    )


def load_assets(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def draw_overall(assets: dict[str, np.ndarray]) -> Figure:
    fig, ax = figure_canvas(190.0, 145.0)

    panel(ax, 0.145, 0.595, 0.845, 0.390, "a", "Shared-weight multi-modal encoders", PANEL_ENCODER)
    panel(ax, 0.145, 0.350, 0.845, 0.235, "b", "Single decoder with frequency-decoupled fusion", PANEL_DECODER)
    panel(ax, 0.145, 0.125, 0.845, 0.215, "c", "Training and uncertainty quantification", PANEL_UQ)
    panel(ax, 0.145, 0.015, 0.845, 0.100, "d", "Legend", "white", title_size=7.8)

    text(
        ax,
        0.072,
        0.805,
        "Four MRI modalities\nOne shared 3D encoder\nFine- and coarse-grained\ncross-modal interaction",
        size=7.0,
        weight="bold",
        linespacing=1.18,
    )
    story_arrow(ax, 0.072, 0.665, 0.610)
    text(
        ax,
        0.072,
        0.475,
        "Multi-scale fusion\nOne shared decoder\nFrequency guidance",
        size=7.0,
        weight="bold",
        linespacing=1.18,
    )
    story_arrow(ax, 0.072, 0.405, 0.355)
    text(ax, 0.072, 0.235, "UAHL training\nMC-dropout inference\nVoxel-wise uncertainty", size=6.8, color=MUTED, linespacing=1.18)

    lane_y = {"T1": 0.900, "T1ce": 0.825, "T2": 0.750, "FLAIR": 0.675}
    stage_x = [0.270, 0.385, 0.500, 0.615, 0.730, 0.825]
    channels = [8, 16, 32, 64, 128, 256]

    # MRI cubes and four explicit modality lanes.
    for name in ("T1", "T1ce", "T2", "FLAIR"):
        key = name.lower()
        thumbnail(
            ax,
            assets[key],
            0.168,
            lane_y[name] - 0.025,
            0.033,
            0.050,
            label=name,
            label_color=MODALITY_COLORS[name],
        )
        arrow(ax, (0.207, lane_y[name]), (stage_x[0] - 0.012, lane_y[name]), color=MODALITY_COLORS[name], lw=0.8)

    for index, (x, ch) in enumerate(zip(stage_x, channels), start=1):
        text(ax, x, 0.942, f"L{index}  {ch}", size=6.3, weight="bold")
        for y in lane_y.values():
            slab(ax, x, y, w=0.012, h=0.036)

    # Stages L1-L2 advance normally. L3-L5 pass through joint FG-GIM blocks,
    # drawn as four linked green cells to preserve the four output streams.
    for lane in lane_y.values():
        arrow(ax, (stage_x[0] + 0.012, lane), (stage_x[1] - 0.010, lane), lw=0.65)
        arrow(ax, (stage_x[1] + 0.012, lane), (stage_x[2] - 0.010, lane), lw=0.65)

    for stage_idx in (2, 3, 4):
        x0 = stage_x[stage_idx] + 0.025
        for y in lane_y.values():
            module_box(ax, x0, y - 0.012, 0.036, 0.024, "GIM", face=GREEN, edge=GREEN_EDGE, size=5.1, radius=0.004)
            arrow(ax, (stage_x[stage_idx] + 0.012, y), (x0, y), color=GREEN_EDGE, lw=0.62)
            arrow(ax, (x0 + 0.036, y), (stage_x[stage_idx + 1] - 0.010, y), color=GREEN_EDGE, lw=0.62)
        ax.plot([x0 + 0.018, x0 + 0.018], [lane_y["FLAIR"] + 0.012, lane_y["T1"] - 0.012], color=GREEN_EDGE, linewidth=0.72, zorder=11)
        text(ax, x0 + 0.018, 0.628, "FG-GIM", size=5.7, color=GREEN_EDGE, weight="bold")

    # L6 is jointly modelled by a single tall CG-GFM block, then concatenated.
    for y in lane_y.values():
        arrow(ax, (stage_x[-1] + 0.012, y), (0.866, y), color=GOLD_EDGE, lw=0.65)
    module_box(ax, 0.866, 0.655, 0.064, 0.265, "CG-GFM", face=GOLD, edge=GOLD_EDGE, size=6.2, radius=0.008)
    for y in lane_y.values():
        arrow(ax, (0.930, y), (0.953, y), color=GOLD_EDGE, lw=0.62)
    ax.plot([0.953, 0.953], [lane_y["FLAIR"], lane_y["T1"]], color=GOLD_EDGE, linewidth=0.7, zorder=7)
    op_circle(ax, 0.953, 0.630, "C", radius=0.012, edge=GOLD_EDGE)
    arrow(ax, (0.953, lane_y["FLAIR"]), (0.953, 0.643), color=GOLD_EDGE, lw=0.7)
    text(ax, 0.955, 0.948, "global token fusion", size=5.3, color=GOLD_EDGE, ha="right")

    # Five fused skip connections descend from the aligned modality lanes.
    decoder_x = {5: 0.270, 4: 0.385, 3: 0.500, 2: 0.615, 1: 0.730, 0: 0.880}
    for level in range(1, 6):
        sx = stage_x[level - 1]
        target_stage = 6 - level
        ax.plot([sx, sx], [0.650, 0.535], color=INK, linewidth=0.65, linestyle=(0, (2.2, 1.7)), zorder=5)
        op_circle(ax, sx, 0.535, "C", radius=0.010, size=6.7)
        arrow(ax, (sx, 0.525), (decoder_x[target_stage], 0.505), lw=0.65)

    # Bottleneck fusion enters D0 from the CG-GFM concat node.
    route_arrow(ax, [(0.953, 0.618), (0.953, 0.535), (decoder_x[0], 0.505)], color=GOLD_EDGE, lw=0.7)

    # Decoder runs right to left, as in the reference family.
    for stage in range(6):
        slab(
            ax,
            decoder_x[stage],
            0.480,
            w=0.014,
            h=0.052,
            front=DECODER,
            side=DECODER_SIDE,
            top=DECODER_TOP,
        )
        text(ax, decoder_x[stage], 0.445, f"D{stage}", size=6.1, weight="bold")
    for source, target in zip((0, 1, 2, 3, 4), (1, 2, 3, 4, 5)):
        arrow(ax, (decoder_x[source] - 0.012, 0.480), (decoder_x[target] + 0.012, 0.480), lw=0.75)

    # Exact implemented semantic-to-detail routes. FDFM is located immediately
    # before each target refinement, with three separated baselines for clarity.
    route_y = {3: 0.375, 4: 0.390, 5: 0.405}
    mapping = [(0, 3), (1, 4), (2, 5)]
    for source, target in mapping:
        tx = decoder_x[target]
        ry = route_y[target]
        module_box(ax, tx - 0.026, ry - 0.011, 0.052, 0.022, "FDFM", face=CORAL, edge=CORAL_EDGE, size=5.5, radius=0.004)
        route_arrow(
            ax,
            [(decoder_x[source], 0.451), (decoder_x[source], ry), (tx - 0.028, ry)],
            color=CORAL_EDGE,
            lw=0.72,
        )
        arrow(ax, (tx, ry + 0.011), (tx, 0.451), color=CORAL_EDGE, lw=0.72)
        text(ax, (decoder_x[source] + tx) / 2, ry + 0.012, f"D{source}→D{target}", size=4.9, color=CORAL_EDGE)

    # Segmentation head and representative output.
    slab(ax, 0.215, 0.480, w=0.014, h=0.052, front=HEAD, side=HEAD_SIDE, top=HEAD_TOP)
    arrow(ax, (decoder_x[5] - 0.012, 0.480), (0.227, 0.480), lw=0.75)
    thumbnail(ax, assets["flair"], 0.158, 0.452, 0.040, 0.058, labels=assets["prediction"], label="Segmentation")
    arrow(ax, (0.207, 0.480), (0.198, 0.480), lw=0.7)

    # UQ/training panel.
    text(ax, 0.170, 0.285, "MC sampling", size=6.7, weight="bold", ha="left")
    for offset in (0.012, 0.008, 0.004, 0.0):
        ax.add_patch(Rectangle((0.177 + offset, 0.205 + offset * 0.4), 0.055, 0.070, facecolor="#1F1F1F", edgecolor=INK, linewidth=0.55, zorder=6))
    thumbnail(ax, assets["flair"], 0.177, 0.205, 0.055, 0.070, labels=assets["prediction"], cube=False)
    text(ax, 0.205, 0.190, "T stochastic passes", size=5.3, color=MUTED)
    arrow(ax, (0.237, 0.240), (0.282, 0.240), lw=0.75)

    # Task boxes mirror Zhou's dashed task partitions.
    ax.add_patch(Rectangle((0.282, 0.175), 0.265, 0.120, facecolor="white", edgecolor=INK, linewidth=0.75, linestyle=(0, (3, 2)), zorder=1))
    text(ax, 0.292, 0.282, "Task 1: tumor segmentation", size=6.5, weight="bold", ha="left")
    thumbnail(ax, assets["flair"], 0.306, 0.203, 0.055, 0.065, labels=assets["prediction"], cube=False)
    thumbnail(ax, assets["flair"], 0.397, 0.203, 0.055, 0.065, labels=assets["ground_truth"], cube=False)
    text(ax, 0.3335, 0.190, "Mean segmentation", size=5.0, weight="bold")
    text(ax, 0.4245, 0.190, "Ground truth", size=5.0, weight="bold")
    arrow(ax, (0.363, 0.235), (0.392, 0.235), lw=0.6)

    ax.add_patch(Rectangle((0.560, 0.175), 0.405, 0.120, facecolor="white", edgecolor=INK, linewidth=0.75, linestyle=(0, (3, 2)), zorder=1))
    text(ax, 0.570, 0.282, "Task 2: predictive uncertainty", size=6.5, weight="bold", ha="left")
    # Deterministic illustrative uncertainty proxies derived from the shown masks.
    pred = assets["prediction"].astype(float)
    gt = assets["ground_truth"].astype(float)
    variance = np.abs(pred - gt)
    entropy_proxy = np.zeros_like(pred)
    entropy_proxy[1:, :] += np.abs(pred[1:, :] - pred[:-1, :])
    entropy_proxy[:, 1:] += np.abs(pred[:, 1:] - pred[:, :-1])
    thumbnail(ax, variance, 0.610, 0.203, 0.055, 0.065, label="Predictive variance", border="#EA7434", cube=False)
    thumbnail(ax, entropy_proxy, 0.765, 0.203, 0.055, 0.065, label="Expected entropy", border="#D83C43", cube=False)
    text(ax, 0.900, 0.235, "voxel-wise\nconfidence proxies", size=6.0, color=MUTED)
    text(ax, 0.620, 0.147, r"$\mathcal{L}_{UAHL}=\mathcal{L}_{Dice}+\lambda_a\mathcal{L}_{Focal}+\lambda_b\mathcal{L}_{Entropy}$", size=7.2, color=CORAL_EDGE, weight="bold")

    # Compact, complete legend.
    legend_y_top = 0.066
    slab(ax, 0.172, legend_y_top, w=0.010, h=0.030, front=ENCODER, side=ENCODER_SIDE, top=ENCODER_TOP)
    text(ax, 0.187, legend_y_top, r"Conv $3^3$ → IN → LeakyReLU", size=5.4, ha="left")
    slab(ax, 0.337, legend_y_top, w=0.010, h=0.030, front=DOWN, side=DOWN_SIDE, top="#B5BEC8")
    text(ax, 0.352, legend_y_top, r"Conv $3^3$ (stride 2)", size=5.4, ha="left")
    slab(ax, 0.477, legend_y_top, w=0.010, h=0.030, front=DECODER, side=DECODER_SIDE, top=DECODER_TOP)
    text(ax, 0.492, legend_y_top, "Upsample → Conv", size=5.4, ha="left")
    slab(ax, 0.607, legend_y_top, w=0.010, h=0.030, front=HEAD, side=HEAD_SIDE, top=HEAD_TOP)
    text(ax, 0.622, legend_y_top, r"Conv $1^3$ → Softmax", size=5.4, ha="left")
    op_circle(ax, 0.775, legend_y_top, "C", radius=0.008, size=5.5)
    text(ax, 0.789, legend_y_top, "Concatenate", size=5.4, ha="left")
    ax.plot([0.886, 0.886], [0.061, 0.095], color=INK, linewidth=0.7, linestyle=(0, (2, 1.5)))
    text(ax, 0.899, legend_y_top, "Skip", size=5.4, ha="left")

    legend_y_bottom = 0.030
    module_box(ax, 0.162, legend_y_bottom - 0.010, 0.055, 0.020, "FG-GIM", face=GREEN, edge=GREEN_EDGE, size=5.1, radius=0.004)
    text(ax, 0.225, legend_y_bottom, "Fine-grained graph interaction", size=5.2, ha="left")
    module_box(ax, 0.410, legend_y_bottom - 0.010, 0.058, 0.020, "CG-GFM", face=GOLD, edge=GOLD_EDGE, size=5.1, radius=0.004)
    text(ax, 0.476, legend_y_bottom, "Coarse-grained global fusion", size=5.2, ha="left")
    module_box(ax, 0.662, legend_y_bottom - 0.010, 0.050, 0.020, "FDFM", face=CORAL, edge=CORAL_EDGE, size=5.1, radius=0.004)
    text(ax, 0.720, legend_y_bottom, "Frequency-decoupled fusion", size=5.2, ha="left")

    return fig


def _operator_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    face: str,
    edge: str,
    size: float = 6.5,
) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.010", facecolor=face, edgecolor=edge, linewidth=0.8, zorder=5))
    text(ax, x + w / 2, y + h / 2, label, size=size, weight="bold")


def draw_fg_gim_panel(ax: Axes, y0: float, h: float, label: str = "a") -> None:
    ax.add_patch(Rectangle((0.015, y0), 0.970, h, facecolor="white", edgecolor=INK, linewidth=0.8))
    text(ax, 0.030, y0 + h - 0.022, f"({label}) FG-GIM", size=8.0, weight="bold", ha="left", va="top")
    text(ax, 0.970, y0 + h - 0.022, r"L3–L5 · pooled grid $8^3$ · local neighbourhood $3^3$ · 4 heads", size=5.8, color=MUTED, ha="right", va="top")
    cy = y0 + h * 0.50
    slab_stack(ax, 0.070, cy, w=0.018, h=h * 0.28)
    text(ax, 0.075, y0 + 0.035, "four modality features", size=5.6, color=MUTED)
    arrow(ax, (0.115, cy), (0.150, cy), lw=0.75)
    _operator_box(ax, 0.150, cy - 0.050, 0.105, 0.100, "Adaptive pool\n8 × 8 × 8", face=BLUE, edge=BLUE_EDGE)
    arrow(ax, (0.255, cy), (0.292, cy), lw=0.75)

    # A compact sparse graph, kept symbolic and bounded.
    graph_x, graph_y, graph_w, graph_h = 0.292, cy - 0.070, 0.125, 0.140
    ax.add_patch(Rectangle((graph_x, graph_y), graph_w, graph_h, facecolor="#FCFBF7", edgecolor=GREEN_EDGE, linewidth=0.8))
    nodes = [(0.315, cy + 0.030), (0.345, cy + 0.052), (0.380, cy + 0.027), (0.325, cy - 0.035), (0.360, cy - 0.050), (0.397, cy - 0.027)]
    node_colors = ["#659BC8", "#659BC8", "#65B29F", "#B38BCB", "#B38BCB", "#9AA9B7"]
    for i, j, dash in [(0, 1, False), (1, 2, True), (3, 4, False), (4, 5, True), (0, 3, True), (2, 5, False)]:
        ax.plot([nodes[i][0], nodes[j][0]], [nodes[i][1], nodes[j][1]], color=GREEN_EDGE if dash else MUTED, linewidth=0.75, linestyle=(0, (3, 2)) if dash else "solid", zorder=6)
    for (nx, ny), color in zip(nodes, node_colors):
        ax.add_patch(Circle((nx, ny), 0.008, facecolor=color, edgecolor=INK, linewidth=0.55, zorder=8))
    text(ax, graph_x + graph_w / 2, graph_y - 0.018, "sparse cross-modal graph", size=5.5, color=GREEN_EDGE)
    arrow(ax, (0.417, cy), (0.452, cy), color=GREEN_EDGE, lw=0.8)
    _operator_box(ax, 0.452, cy - 0.050, 0.100, 0.100, "Additive GAT\n4 heads", face=GREEN, edge=GREEN_EDGE)
    arrow(ax, (0.552, cy), (0.590, cy), color=GREEN_EDGE, lw=0.8)
    _operator_box(ax, 0.590, cy - 0.050, 0.125, 0.100, "Split ×4 · upsample\n$1^3$ Conv + IN", face="#F2D0B7", edge="#A8663E")
    arrow(ax, (0.715, cy), (0.755, cy), color=GREEN_EDGE, lw=0.8)
    op_circle(ax, 0.770, cy, "C", edge=GREEN_EDGE, radius=0.012)
    route_arrow(ax, [(0.095, cy - 0.060), (0.095, y0 + 0.035), (0.770, y0 + 0.035), (0.770, cy - 0.012)], color=INK, lw=0.62)
    arrow(ax, (0.782, cy), (0.812, cy), color=INK, lw=0.75)
    _operator_box(ax, 0.812, cy - 0.040, 0.070, 0.080, "$1^3$ Conv", face=PURPLE, edge=PURPLE_EDGE)
    arrow(ax, (0.882, cy), (0.915, cy), color=INK, lw=0.75)
    slab_stack(ax, 0.925, cy, w=0.018, h=h * 0.28)
    text(ax, 0.970, y0 + 0.035, "refined modality features", size=5.6, color=MUTED, ha="right")


def draw_cg_gfm_panel(ax: Axes, y0: float, h: float, label: str = "b") -> None:
    ax.add_patch(Rectangle((0.015, y0), 0.970, h, facecolor="white", edgecolor=INK, linewidth=0.8))
    text(ax, 0.030, y0 + h - 0.022, f"({label}) CG-GFM", size=8.0, weight="bold", ha="left", va="top")
    text(ax, 0.970, y0 + h - 0.022, r"L6 · patch $1^3$ · 256-D tokens · 8 heads · 2 Transformer blocks", size=5.8, color=MUTED, ha="right", va="top")
    cy = y0 + h * 0.49
    slab_stack(ax, 0.070, cy, w=0.018, h=h * 0.28)
    arrow(ax, (0.115, cy), (0.150, cy), lw=0.75)
    _operator_box(ax, 0.150, cy - 0.050, 0.110, 0.100, "Patch embedding ×4\n$1 × 1 × 1$", face=GOLD, edge=GOLD_EDGE)
    arrow(ax, (0.260, cy), (0.300, cy), color=GOLD_EDGE, lw=0.8)
    for row in range(2):
        for col, color in enumerate(("#6EA4D4", "#64B5A2", "#B38BCB", "#9AA9B7")):
            ax.add_patch(Rectangle((0.300 + col * 0.016, cy - 0.027 + row * 0.030), 0.012, 0.023, facecolor=color, edgecolor=INK, linewidth=0.45))
    text(ax, 0.330, cy - 0.055, "4N × 256", size=5.3, color=MUTED)
    arrow(ax, (0.370, cy), (0.400, cy), lw=0.75)
    op_circle(ax, 0.415, cy, "+", edge=GOLD_EDGE, radius=0.012)
    _operator_box(ax, 0.385, cy + 0.060, 0.060, 0.046, "Position P", face="#FFF0B7", edge=GOLD_EDGE, size=5.4)
    arrow(ax, (0.415, cy + 0.060), (0.415, cy + 0.012), color=GOLD_EDGE, lw=0.7)
    arrow(ax, (0.427, cy), (0.462, cy), color=GOLD_EDGE, lw=0.8)

    tx, ty, tw, th = 0.462, cy - 0.080, 0.210, 0.160
    ax.add_patch(Rectangle((tx, ty), tw, th, facecolor="#FFF9E8", edgecolor=GOLD_EDGE, linewidth=0.9))
    text(ax, tx + 0.012, ty + th - 0.018, "Transformer", size=6.3, weight="bold", ha="left")
    text(ax, tx + tw - 0.012, ty + th - 0.018, "×2", size=6.3, weight="bold", color=GOLD_EDGE, ha="right")
    _operator_box(ax, tx + 0.018, cy + 0.012, 0.040, 0.040, "LN", face=BLUE, edge=BLUE_EDGE, size=5.4)
    _operator_box(ax, tx + 0.075, cy + 0.012, 0.065, 0.040, "MHSA", face=PURPLE, edge=PURPLE_EDGE, size=5.4)
    op_circle(ax, tx + 0.175, cy + 0.032, "+", edge=GOLD_EDGE, radius=0.010, size=6)
    arrow(ax, (tx + 0.140, cy + 0.032), (tx + 0.165, cy + 0.032), lw=0.6)
    _operator_box(ax, tx + 0.018, cy - 0.052, 0.040, 0.040, "LN", face=BLUE, edge=BLUE_EDGE, size=5.4)
    _operator_box(ax, tx + 0.075, cy - 0.052, 0.065, 0.040, "MLP", face=GREEN, edge=GREEN_EDGE, size=5.4)
    op_circle(ax, tx + 0.175, cy - 0.032, "+", edge=GOLD_EDGE, radius=0.010, size=6)
    arrow(ax, (tx + 0.140, cy - 0.032), (tx + 0.165, cy - 0.032), lw=0.6)

    arrow(ax, (0.672, cy), (0.710, cy), color=GOLD_EDGE, lw=0.8)
    _operator_box(ax, 0.710, cy - 0.050, 0.115, 0.100, "Split ×4\nUnpatch + fold", face=BLUE, edge=BLUE_EDGE)
    arrow(ax, (0.825, cy), (0.855, cy), color=GOLD_EDGE, lw=0.8)
    op_circle(ax, 0.870, cy, "+", edge=GOLD_EDGE, radius=0.012)
    route_arrow(ax, [(0.095, cy - 0.060), (0.095, y0 + 0.032), (0.870, y0 + 0.032), (0.870, cy - 0.012)], color=INK, lw=0.62)
    arrow(ax, (0.882, cy), (0.915, cy), lw=0.75)
    slab_stack(ax, 0.925, cy, w=0.018, h=h * 0.28)


def draw_fdfm_panel(ax: Axes, y0: float, h: float, label: str = "c") -> None:
    ax.add_patch(Rectangle((0.015, y0), 0.970, h, facecolor="white", edgecolor=INK, linewidth=0.8))
    text(ax, 0.030, y0 + h - 0.022, f"({label}) FDFM", size=8.0, weight="bold", ha="left", va="top")
    text(ax, 0.970, y0 + h - 0.022, r"decoder-feature guidance · $3^3$ average low-pass · residual tanh gate", size=5.8, color=MUTED, ha="right", va="top")
    deep_y = y0 + h * 0.63
    shallow_y = y0 + h * 0.34
    slab(ax, 0.075, deep_y, w=0.020, h=0.075, front=DECODER, side=DECODER_SIDE, top=DECODER_TOP)
    slab(ax, 0.075, shallow_y, w=0.024, h=0.095, front=DECODER, side=DECODER_SIDE, top=DECODER_TOP)
    text(ax, 0.075, deep_y + 0.055, r"deep $F_i$", size=5.8, weight="bold")
    text(ax, 0.075, shallow_y - 0.065, r"shallow $F_j$", size=5.8, weight="bold")

    arrow(ax, (0.090, deep_y), (0.135, deep_y), color=GOLD_EDGE, lw=0.75)
    _operator_box(ax, 0.135, deep_y - 0.032, 0.075, 0.064, r"LP $3^3$", face=GOLD, edge=GOLD_EDGE)
    arrow(ax, (0.210, deep_y), (0.245, deep_y), color=GOLD_EDGE, lw=0.75)
    _operator_box(ax, 0.245, deep_y - 0.032, 0.080, 0.064, r"Conv $3^3$", face=GOLD, edge=GOLD_EDGE)
    arrow(ax, (0.325, deep_y), (0.360, deep_y), color=GOLD_EDGE, lw=0.75)
    _operator_box(ax, 0.360, deep_y - 0.032, 0.075, 0.064, "Resize", face=BLUE, edge=BLUE_EDGE)
    arrow(ax, (0.435, deep_y), (0.470, deep_y), color=GOLD_EDGE, lw=0.75)
    _operator_box(ax, 0.470, deep_y - 0.032, 0.075, 0.064, "tanh", face=GREEN, edge=GREEN_EDGE)

    arrow(ax, (0.092, shallow_y), (0.145, shallow_y), lw=0.75)
    _operator_box(ax, 0.145, shallow_y - 0.032, 0.075, 0.064, r"LP $3^3$", face=BLUE, edge=BLUE_EDGE)
    arrow(ax, (0.220, shallow_y), (0.260, shallow_y), lw=0.75)
    op_circle(ax, 0.275, shallow_y, "−", edge=CORAL_EDGE, radius=0.012)
    route_arrow(ax, [(0.090, shallow_y + 0.020), (0.125, shallow_y + 0.070), (0.275, shallow_y + 0.012)], color=INK, lw=0.62)
    arrow(ax, (0.287, shallow_y), (0.335, shallow_y), color=CORAL_EDGE, lw=0.75)
    _operator_box(ax, 0.335, shallow_y - 0.036, 0.135, 0.072, "High-frequency detail\n$F_j-\\mathrm{LP}(F_j)$", face=CORAL, edge=CORAL_EDGE, size=6.2)

    op_circle(ax, 0.600, y0 + h * 0.46, "×", edge=CORAL_EDGE, radius=0.014)
    arrow(ax, (0.545, deep_y), (0.588, y0 + h * 0.47), color=CORAL_EDGE, lw=0.8, connectionstyle="arc3,rad=-0.20")
    arrow(ax, (0.470, shallow_y), (0.588, y0 + h * 0.45), color=CORAL_EDGE, lw=0.8, connectionstyle="arc3,rad=0.12")
    arrow(ax, (0.614, y0 + h * 0.46), (0.700, y0 + h * 0.46), color=CORAL_EDGE, lw=0.8)
    op_circle(ax, 0.715, y0 + h * 0.46, "+", edge=CORAL_EDGE, radius=0.014)
    route_arrow(ax, [(0.090, shallow_y - 0.030), (0.090, y0 + 0.030), (0.715, y0 + 0.030), (0.715, y0 + h * 0.446)], color=INK, lw=0.62)
    arrow(ax, (0.729, y0 + h * 0.46), (0.820, y0 + h * 0.46), lw=0.75)
    slab(ax, 0.845, y0 + h * 0.46, w=0.026, h=0.105, front=DECODER, side=DECODER_SIDE, top=DECODER_TOP)
    text(ax, 0.845, y0 + 0.035, r"refined $F_j$", size=6.0, weight="bold")
    text(ax, 0.610, y0 + 0.020, r"$F_j^{ref}=F_j+\tanh(\mathrm{Conv}(\mathrm{LP}(F_i)))\odot[F_j-\mathrm{LP}(F_j)]$", size=6.2, color=CORAL_EDGE, weight="bold")


def draw_modules_composite() -> Figure:
    fig, ax = figure_canvas(190.0, 132.0)
    draw_fg_gim_panel(ax, 0.675, 0.310, "a")
    draw_cg_gfm_panel(ax, 0.345, 0.310, "b")
    draw_fdfm_panel(ax, 0.015, 0.310, "c")
    return fig


def draw_standalone(panel_name: str) -> Figure:
    fig, ax = figure_canvas(190.0, 58.0)
    if panel_name == "fg_gim":
        draw_fg_gim_panel(ax, 0.04, 0.92, "a")
    elif panel_name == "cg_gfm":
        draw_cg_gfm_panel(ax, 0.04, 0.92, "b")
    elif panel_name == "fdfm":
        draw_fdfm_panel(ax, 0.04, 0.92, "c")
    else:
        raise ValueError(panel_name)
    return fig


def save_figure(fig: Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".png"), dpi=320, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.02, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        type=Path,
        default=Path("Paper/figures/assets/dgcmfnet_architecture_mri_slices.npz"),
        help="NPZ file containing the four MRI slices and illustrative masks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Paper/figures/dgcmfnet_zhou_continuation"),
        help="Destination directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    assets = load_assets(args.assets)
    save_figure(draw_overall(assets), args.output_dir / "dgcmfnet_overall")
    save_figure(draw_modules_composite(), args.output_dir / "dgcmfnet_modules")
    for name in ("fg_gim", "cg_gfm", "fdfm"):
        save_figure(draw_standalone(name), args.output_dir / name)


if __name__ == "__main__":
    main()
