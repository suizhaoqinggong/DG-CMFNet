#!/usr/bin/env python3
"""Draw a dimension-explicit DG-CMFNet architecture schematic.

Figure contract
---------------
Core conclusion: DG-CMFNet preserves four modality-specific encoder streams,
interacts across modalities at fine and coarse granularity, and reconstructs a
full-resolution segmentation through one frequency-guided shared decoder.
Archetype: schematic-led composite.
Ground truth: ``src/models/dgcmfnet.py``, ``configs/model.dgcmfnet_V2.toml``,
and the BraTS 2020 experiment crop size.

All tensor annotations omit the batch dimension and use C x D x H x W.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dgcmfnet_dimensional_mplconfig")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath


MM_PER_INCH = 25.4
CANVAS_W = 2400.0
CANVAS_H = 1320.0
FINAL_WIDTH_MM = 183.0

INK = "#17202A"
MUTED = "#637181"
LIGHT = "#8B97A5"
GRID = "#D9E0E7"
PAPER = "#FFFFFF"

ENCODER_FILL = "#EAF1F8"
ENCODER_EDGE = "#4B78A8"
FUSION_FILL = "#F9E8E8"
FUSION_EDGE = "#C65358"
GLOBAL_FILL = "#EEE9F8"
GLOBAL_EDGE = "#7B64B1"
SKIP_FILL = "#E9E4F6"
SKIP_EDGE = "#7965AA"
DECODER_FILL = "#E4F1E6"
DECODER_EDGE = "#4E9864"
FDFM_FILL = "#E3F5F7"
FDFM_EDGE = "#36A6BA"
OUTPUT_FILL = "#F4E7F7"
OUTPUT_EDGE = "#9359A0"

MODALITIES = (
    ("T1", "#78A8D8", "#3E78B2"),
    ("T1ce", "#7FBE82", "#43884A"),
    ("T2", "#E9B83E", "#B27B00"),
    ("FLAIR", "#E58B58", "#B95625"),
)

ENCODER_STAGES = (
    ("E1", 8, 128),
    ("E2", 16, 64),
    ("E3", 32, 32),
    ("E4", 64, 16),
    ("E5", 128, 8),
    ("B", 256, 4),
)

FUSED_SKIPS = (
    ("S5", 512, 8),
    ("S4", 256, 16),
    ("S3", 128, 32),
    ("S2", 64, 64),
    ("S1", 32, 128),
)

DECODER_STAGES = (
    ("D0", 1024, 4),
    ("D1", 512, 8),
    ("D2", 256, 16),
    ("D3", 128, 32),
    ("D4", 64, 64),
    ("D5", 32, 128),
)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": PAPER,
            "savefig.facecolor": PAPER,
        }
    )


def make_canvas(width_mm: float) -> tuple[Figure, Axes]:
    height_mm = width_mm * CANVAS_H / CANVAS_W
    fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(0, CANVAS_H)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax


def label(
    ax: Axes,
    x: float,
    y: float,
    value: str,
    *,
    size: float = 7.0,
    color: str = INK,
    weight: str = "normal",
    style: str = "normal",
    ha: str = "center",
    va: str = "center",
    zorder: int = 40,
    linespacing: float = 1.05,
) -> None:
    ax.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        fontweight=weight,
        fontstyle=style,
        ha=ha,
        va=va,
        zorder=zorder,
        linespacing=linespacing,
    )


def rounded_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    face: str = PAPER,
    edge: str = GRID,
    lw: float = 1.0,
    radius: float = 14.0,
    dashed: bool = False,
    alpha: float = 1.0,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        linestyle=(0, (5, 3)) if dashed else "solid",
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 0.9,
    dashed: bool = False,
    mutation: float = 8.0,
    zorder: int = 20,
    connectionstyle: str = "arc3",
) -> FancyArrowPatch:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation,
        linewidth=lw,
        color=color,
        linestyle=(0, (4, 3)) if dashed else "solid",
        shrinkA=2.0,
        shrinkB=2.0,
        connectionstyle=connectionstyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def route(
    ax: Axes,
    points: Sequence[tuple[float, float]],
    *,
    color: str = INK,
    lw: float = 0.8,
    dashed: bool = False,
    arrowhead: bool = True,
    zorder: int = 12,
) -> None:
    path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
    ax.add_patch(
        PathPatch(
            path,
            fill=False,
            edgecolor=color,
            linewidth=lw,
            linestyle=(0, (4, 3)) if dashed else "solid",
            capstyle="round",
            joinstyle="round",
            zorder=zorder,
        )
    )
    if arrowhead:
        arrow(
            ax,
            points[-2],
            points[-1],
            color=color,
            lw=lw,
            dashed=dashed,
            mutation=7.0,
            zorder=zorder + 1,
        )


def mix_with_white(hex_color: str, amount: float) -> str:
    raw = hex_color.lstrip("#")
    rgb = [int(raw[index : index + 2], 16) for index in (0, 2, 4)]
    mixed = [round(channel + (255 - channel) * amount) for channel in rgb]
    return "#" + "".join(f"{channel:02X}" for channel in mixed)


def cuboid(
    ax: Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    *,
    face: str,
    edge: str,
    depth: float = 10.0,
    lw: float = 0.7,
    zorder: int = 22,
) -> None:
    x = cx - w / 2
    y = cy - h / 2
    top = Polygon(
        [(x, y + h), (x + depth, y + h + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
        closed=True,
        facecolor=mix_with_white(face, 0.52),
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder + 1,
    )
    side = Polygon(
        [(x + w, y), (x + w + depth, y + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
        closed=True,
        facecolor=mix_with_white(face, 0.24),
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder + 1,
    )
    front = Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder + 2)
    ax.add_patch(top)
    ax.add_patch(side)
    ax.add_patch(front)


def draw_brain_slice(ax: Axes, cx: float, cy: float, edge: str) -> None:
    rounded_box(ax, cx - 35, cy - 43, 70, 86, face="#17202A", edge=edge, lw=1.0, radius=7, zorder=18)
    ax.add_patch(Ellipse((cx, cy), 50, 67, facecolor="#AAB2BA", edgecolor="#E5E9ED", linewidth=0.7, zorder=20))
    ax.add_patch(Ellipse((cx - 8, cy), 15, 31, angle=-11, facecolor="#5B6570", edgecolor="none", zorder=21))
    ax.add_patch(Ellipse((cx + 8, cy), 15, 31, angle=11, facecolor="#5B6570", edgecolor="none", zorder=21))
    ax.add_patch(Ellipse((cx + 14, cy + 9), 10, 14, facecolor="#D8DDE2", edgecolor="none", zorder=22))


def draw_header(ax: Axes) -> None:
    label(
        ax,
        1200,
        1268,
        "DG-CMFNet: Dual-granularity Cross-modal Fusion with Frequency-guided Decoding",
        size=12.2,
        weight="bold",
    )
    label(
        ax,
        1200,
        1218,
        "Four modality-specific encoders  →  FG-GIM / CG-GFM  →  one shared decoder",
        size=7.5,
        color=MUTED,
        style="italic",
    )

    section_specs = (
        (40, 1138, 120, "Input"),
        (170, 1138, 810, "Modality-specific 3D encoders"),
        (1000, 1138, 290, "Cross-modal fusion"),
        (1340, 1138, 830, "Frequency-guided shared decoder"),
        (2200, 1138, 160, "Output"),
    )
    for x, y, width, value in section_specs:
        ax.plot([x, x + width], [y, y], color=GRID, linewidth=1.1, zorder=4)
        label(ax, x + width / 2, y + 26, value, size=7.1, weight="bold", color=MUTED)


def draw_fg_gim_bands(ax: Axes, stage_x: Sequence[float]) -> None:
    for stage_number, x in zip((3, 4, 5), stage_x[2:5]):
        rounded_box(
            ax,
            x - 45,
            462,
            90,
            548,
            face=FUSION_FILL,
            edge=FUSION_EDGE,
            lw=0.9,
            radius=18,
            dashed=True,
            alpha=0.34,
            zorder=5,
        )
        rounded_box(ax, x - 46, 1016, 92, 35, face=PAPER, edge=FUSION_EDGE, lw=0.9, radius=11, zorder=31)
        label(ax, x, 1033, f"FG-GIM L{stage_number}", size=5.2, color=FUSION_EDGE, weight="bold")


def draw_encoder_rows(ax: Axes) -> tuple[list[float], list[float]]:
    stage_x = [260, 390, 520, 650, 780, 905]
    row_y = [950, 810, 670, 530]
    draw_fg_gim_bands(ax, stage_x)

    for x, (stage, channels, resolution) in zip(stage_x, ENCODER_STAGES):
        label(ax, x, 1108, stage, size=6.0, weight="bold", color=ENCODER_EDGE)
        label(ax, x, 1089, f"{channels} × {resolution}³", size=5.5, color=MUTED)

    for (modality, face, edge), cy in zip(MODALITIES, row_y):
        draw_brain_slice(ax, 78, cy, edge)
        label(ax, 78, cy - 61, modality, size=7.0, weight="bold", color=edge)
        arrow(ax, (116, cy), (166, cy), color=INK, lw=0.85, mutation=7)

        wedge = Polygon(
            [(170, cy - 55), (170, cy + 55), (962, cy + 30), (962, cy - 30)],
            closed=True,
            facecolor=mix_with_white(face, 0.88),
            edgecolor=edge,
            linewidth=1.0,
            zorder=7,
        )
        ax.add_patch(wedge)

        heights = [76, 68, 59, 51, 43, 35]
        widths = [29, 29, 28, 27, 26, 25]
        for index, (x, h, w) in enumerate(zip(stage_x, heights, widths)):
            cuboid(ax, x, cy, w, h, face=face, edge=edge, depth=8.0, lw=0.65)
            if index < len(stage_x) - 1:
                arrow(ax, (x + w / 2 + 11, cy), (stage_x[index + 1] - widths[index + 1] / 2 - 9, cy), color=edge, lw=0.7, mutation=6)
                pool_x = (x + stage_x[index + 1]) / 2
                ax.add_patch(Rectangle((pool_x - 5, cy - 5), 10, 10, facecolor=PAPER, edgecolor=edge, linewidth=0.6, zorder=25))

        # The ellipsis keeps the visual language of the supplied reference while
        # all six actual stages remain explicitly represented and dimensioned.
        label(ax, 590, cy + 1, "···", size=8.0, weight="bold", color=edge, zorder=30)

    return stage_x, row_y


def draw_cross_modal_fusion(ax: Axes, row_y: Sequence[float]) -> None:
    # CG-GFM acts jointly on the four bottleneck tensors but preserves one output
    # tensor per modality before the explicit channel concatenation.
    rounded_box(ax, 1005, 505, 138, 500, face=GLOBAL_FILL, edge=GLOBAL_EDGE, lw=1.1, radius=20, zorder=8)
    rounded_box(ax, 1022, 1016, 104, 35, face=PAPER, edge=GLOBAL_EDGE, lw=0.9, radius=11, zorder=31)
    label(ax, 1074, 1033, "CG-GFM", size=5.7, weight="bold", color=GLOBAL_EDGE)
    label(ax, 1074, 766, "MHSA ×2", size=5.7, color=GLOBAL_EDGE, weight="bold")
    label(ax, 1074, 739, "global token fusion", size=5.1, color=MUTED)

    for cy, (_, face, edge) in zip(row_y, MODALITIES):
        arrow(ax, (968, cy), (1003, cy), color=edge, lw=0.72, mutation=6)
        cuboid(ax, 1074, cy, 25, 34, face=face, edge=edge, depth=7, lw=0.6, zorder=22)

    rounded_box(ax, 1172, 680, 128, 150, face=PAPER, edge=GLOBAL_EDGE, lw=1.1, radius=18, zorder=12)
    label(ax, 1236, 789, "Concat ×4", size=5.7, weight="bold", color=GLOBAL_EDGE)
    label(ax, 1236, 752, "[B1 || ··· || B4]", size=5.5, color=INK)
    cuboid(ax, 1236, 709, 42, 48, face=SKIP_FILL, edge=SKIP_EDGE, depth=10, lw=0.75, zorder=22)
    label(ax, 1236, 668, "1024 × 4³", size=6.1, color=GLOBAL_EDGE, weight="bold")
    for cy, (_, _, edge) in zip(row_y, MODALITIES):
        route(ax, [(1145, cy), (1160, cy), (1160, 755), (1170, 755)], color=edge, lw=0.58, arrowhead=False, zorder=10)
    arrow(ax, (1302, 755), (1372, 342), color=GLOBAL_EDGE, lw=1.0, mutation=8, connectionstyle="arc3,rad=0.22", zorder=14)


def draw_skip_fusion_bridge(ax: Axes) -> None:
    rounded_box(ax, 1010, 344, 284, 120, face="#FAFBFC", edge=SKIP_EDGE, lw=0.9, radius=16, dashed=True, zorder=7)
    label(ax, 1152, 435, "Scale-wise skip fusion", size=5.6, color=SKIP_EDGE, weight="bold")
    label(ax, 1152, 402, "S(l) = concat over modalities", size=5.0, color=INK)
    label(ax, 1152, 371, "channel concatenation", size=5.1, color=MUTED, style="italic")

    # A compact bundle indicates that E1--E5 are collected across all four rows;
    # the exact fused tensors are repeated beside their matching decoder stages.
    for index, color in enumerate([value[2] for value in MODALITIES]):
        route(ax, [(950, 515 + index * 11), (985, 515 + index * 11), (985, 405), (1008, 405)], color=color, lw=0.55, arrowhead=index == 3, zorder=9)


def draw_decoder(ax: Axes) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    decoder_xy = [(1390, 300), (1545, 450), (1700, 600), (1855, 750), (2010, 900), (2110, 1050)]
    decoder_sizes = [(82, 56), (92, 62), (102, 68), (112, 75), (122, 82), (132, 90)]

    # Light decoder field visually separates the one shared path from the four
    # modality-specific encoders.
    rounded_box(ax, 1330, 220, 860, 930, face="#FBFDFB", edge="#C9D9CD", lw=0.8, radius=24, zorder=1)
    label(ax, 1760, 1111, "Shared decoder", size=7.2, weight="bold", color=DECODER_EDGE)
    label(ax, 1760, 1085, "UpConv 2×  →  concat skip  →  DoubleConv3d", size=5.6, color=MUTED)

    # FDFM semantic guidance is drawn behind the main feature path.
    fdfm_pairs = ((0, 3, 0.30), (1, 4, 0.23), (2, 5, 0.18))
    for pair_index, (deep_index, shallow_index, bend) in enumerate(fdfm_pairs, start=1):
        start = (decoder_xy[deep_index][0] + 28, decoder_xy[deep_index][1] + 36)
        end = (decoder_xy[shallow_index][0] - 20, decoder_xy[shallow_index][1] - 42)
        arrow(
            ax,
            start,
            end,
            color=FDFM_EDGE,
            lw=1.05,
            dashed=True,
            mutation=7.5,
            connectionstyle=f"arc3,rad={bend}",
            zorder=6,
        )
        mid_x = (start[0] + end[0]) / 2 + 10
        mid_y = (start[1] + end[1]) / 2 - 38 - pair_index * 3
        rounded_box(ax, mid_x - 35, mid_y - 14, 70, 28, face=FDFM_FILL, edge=FDFM_EDGE, lw=0.75, radius=9, zorder=9)
        label(ax, mid_x, mid_y, f"FDFM {pair_index}", size=5.0, color=FDFM_EDGE, weight="bold", zorder=10)

    # Main decoder stages.
    for index, ((stage, channels, resolution), (cx, cy), (w, h)) in enumerate(zip(DECODER_STAGES, decoder_xy, decoder_sizes)):
        cuboid(ax, cx, cy, w, h, face=DECODER_FILL if index else GLOBAL_FILL, edge=DECODER_EDGE if index else GLOBAL_EDGE, depth=11, lw=0.85, zorder=22)
        label(ax, cx, cy + 9, stage, size=6.1, weight="bold", color=DECODER_EDGE if index else GLOBAL_EDGE)
        label(ax, cx, cy - 13, f"{channels} × {resolution}³", size=5.2, color=MUTED)
        if index < len(decoder_xy) - 1:
            next_cx, next_cy = decoder_xy[index + 1]
            arrow(ax, (cx + w / 2 + 10, cy + h / 4), (next_cx - decoder_sizes[index + 1][0] / 2 - 8, next_cy - decoder_sizes[index + 1][1] / 4), color=DECODER_EDGE, lw=1.05, mutation=8, zorder=24)
            label(ax, (cx + next_cx) / 2, (cy + next_cy) / 2 + 18, "↑2", size=5.2, color=DECODER_EDGE, weight="bold")

    # Skip tensors are placed immediately before their matched decoder stages.
    skip_xy: list[tuple[float, float]] = []
    for index, ((skip_name, channels, resolution), (decoder_cx, decoder_cy), (decoder_w, _)) in enumerate(
        zip(FUSED_SKIPS, decoder_xy[1:], decoder_sizes[1:]), start=1
    ):
        sx = decoder_cx - decoder_w / 2 - 58
        sy = decoder_cy + 53
        skip_xy.append((sx, sy))
        cuboid(ax, sx, sy, 31 + index * 2, 29 + index * 3, face=SKIP_FILL, edge=SKIP_EDGE, depth=7, lw=0.65, zorder=26)
        label(ax, sx, sy + 30 + index * 1.5, f"{skip_name}: {channels} × {resolution}³", size=5.1, color=SKIP_EDGE, weight="bold")
        route(
            ax,
            [(sx + 21, sy), (decoder_cx - decoder_w / 2 - 17, sy), (decoder_cx - decoder_w / 2 - 17, decoder_cy), (decoder_cx - decoder_w / 2 - 5, decoder_cy)],
            color=SKIP_EDGE,
            lw=0.75,
            arrowhead=True,
            zorder=19,
        )
        label(ax, decoder_cx - decoder_w / 2 - 24, decoder_cy + 13, "‖", size=7.0, color=SKIP_EDGE, weight="bold", zorder=28)

    label(ax, 1390, 246, "fused bottleneck", size=5.2, color=GLOBAL_EDGE, weight="bold")
    return decoder_xy, skip_xy


def draw_output(ax: Axes, decoder_xy: Sequence[tuple[float, float]]) -> None:
    start_x, start_y = decoder_xy[-1]
    arrow(ax, (start_x + 78, start_y), (2223, start_y), color=OUTPUT_EDGE, lw=1.0, mutation=8, zorder=25)
    rounded_box(ax, 2225, 985, 118, 130, face=OUTPUT_FILL, edge=OUTPUT_EDGE, lw=1.0, radius=18, zorder=15)
    label(ax, 2284, 1088, "1×1×1 Conv", size=5.3, color=OUTPUT_EDGE, weight="bold")
    label(ax, 2284, 1060, "logits", size=5.0, color=MUTED)
    cuboid(ax, 2284, 1023, 43, 50, face="#CDA7D8", edge=OUTPUT_EDGE, depth=9, lw=0.75, zorder=24)
    label(ax, 2284, 980, "4 × 128³", size=5.7, color=OUTPUT_EDGE, weight="bold")

    arrow(ax, (2284, 982), (2284, 920), color=OUTPUT_EDGE, lw=0.9, mutation=7, zorder=20)
    rounded_box(ax, 2224, 794, 120, 120, face="#18212B", edge=OUTPUT_EDGE, lw=1.0, radius=10, zorder=18)
    ax.add_patch(Ellipse((2284, 854), 83, 101, facecolor="#AEB6BE", edgecolor="#E3E7EB", linewidth=0.6, zorder=20))
    for width, height, face in ((56, 65, "#4A90D9"), (42, 48, "#7BC96F"), (25, 30, "#F0C747")):
        ax.add_patch(Ellipse((2295, 858), width, height, facecolor=face, edgecolor="none", alpha=0.88, zorder=21))
    label(ax, 2284, 762, "Segmentation", size=5.8, color=OUTPUT_EDGE, weight="bold")


def draw_dimension_key(ax: Axes) -> None:
    rounded_box(ax, 38, 35, 2324, 142, face="#FAFBFC", edge=GRID, lw=0.9, radius=16, zorder=2)
    label(ax, 66, 144, "Tensor-size key", size=6.3, weight="bold", color=INK, ha="left")
    label(ax, 66, 111, "C × D × H × W (batch omitted); 128³ = 128 × 128 × 128", size=5.7, color=MUTED, ha="left")
    label(ax, 66, 73, "Encoder branch:", size=5.5, color=ENCODER_EDGE, weight="bold", ha="left")
    label(ax, 290, 73, "1×128³ → 8×128³ → 16×64³ → 32×32³ → 64×16³ → 128×8³ → 256×4³", size=5.0, color=INK, ha="left")

    x2 = 1210
    label(ax, x2, 144, "Operators", size=6.3, weight="bold", color=INK, ha="left")
    label(ax, x2, 111, "||  channel concat     ↑2  upsampling", size=5.3, color=MUTED, ha="left")
    ax.plot([x2, x2 + 45], [73, 73], color=FDFM_EDGE, linewidth=1.2, linestyle=(0, (4, 3)))
    label(ax, x2 + 58, 73, "FDFM deep→shallow guidance", size=5.5, color=FDFM_EDGE, ha="left")
    label(ax, 1810, 144, "Configuration", size=6.3, weight="bold", color=INK, ha="left")
    label(ax, 1810, 111, "FG-GIM: E3–E5   |   CG-GFM: bottleneck", size=5.2, color=MUTED, ha="left")
    label(ax, 1810, 73, "Skip fusion: channel concat", size=5.2, color=MUTED, ha="left")


def build_figure(width_mm: float = FINAL_WIDTH_MM) -> Figure:
    configure_matplotlib()
    fig, ax = make_canvas(width_mm)
    draw_header(ax)
    _, row_y = draw_encoder_rows(ax)
    draw_cross_modal_fusion(ax, row_y)
    draw_skip_fusion_bridge(ax)
    decoder_xy, _ = draw_decoder(ax)
    draw_output(ax, decoder_xy)
    draw_dimension_key(ax)
    return fig


def save_figure(fig: Figure, output_dir: Path, stem: str, dpi: int, preview_dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.tiff",
        output_dir / f"{stem}.png",
    ]
    fig.savefig(outputs[0], format="svg", bbox_inches=None, pad_inches=0)
    fig.savefig(outputs[1], format="pdf", bbox_inches=None, pad_inches=0)
    fig.savefig(outputs[2], format="tiff", dpi=dpi, bbox_inches=None, pad_inches=0, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(outputs[3], format="png", dpi=preview_dpi, bbox_inches=None, pad_inches=0)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Paper/figures/dgcmfnet_dimensional_architecture"),
    )
    parser.add_argument("--stem", default="dgcmfnet_dimensional_architecture")
    parser.add_argument("--width-mm", type=float, default=FINAL_WIDTH_MM)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--preview-dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig = build_figure(width_mm=args.width_mm)
    outputs = save_figure(fig, args.output_dir, args.stem, args.dpi, args.preview_dpi)
    plt.close(fig)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
