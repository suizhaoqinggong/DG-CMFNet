#!/usr/bin/env python3
"""Draw a template-style DG-CMFNet framework schematic.

Figure contract
---------------
Core conclusion: DG-CMFNet preserves modality-specific MRI representations,
combines fine voxel-level and coarse global cross-modal interactions, and then
uses frequency-guided decoding for boundary-aware segmentation.
Results-level question: how do the three proposed modules cooperate in the
actual V2 forward path?
Archetype: schematic-led composite.
Ground truth: src/models/dgcmfnet.py and configs/model.dgcmfnet_V2.toml.

Outputs are editable SVG/PDF plus a PNG preview and a 600-dpi TIFF.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dgcmfnet_framework_mplconfig")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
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
CANVAS_W = 2000.0
CANVAS_H = 1250.0
FINAL_WIDTH_MM = 183.0

# Figure-level palette: blue = encoding, orange = cross-modal fusion,
# red = decoding/optimization. Modality hues remain stable throughout.
INK = "#15191F"
MUTED = "#657080"
LIGHT_TEXT = "#8792A2"
BLUE = "#2569B3"
BLUE_DARK = "#174D91"
BLUE_PALE = "#F2F7FD"
ORANGE = "#D66A08"
ORANGE_DARK = "#9C4300"
ORANGE_PALE = "#FFF8F1"
RED = "#D63B3B"
RED_DARK = "#A91820"
RED_PALE = "#FFF5F5"
GREEN = "#4D9B63"
CYAN = "#48AFC8"
PURPLE = "#7C63B8"
GOLD = "#E8B43D"
PAPER = "#FFFFFF"
GRID = "#D8DEE7"

MODALITIES = (
    ("T1", "#6F9ED6", "#376FAE"),
    ("T1ce", "#77B77A", "#3D8143"),
    ("T2", "#F0BE43", "#B77E00"),
    ("FLAIR", "#E58B55", "#B9511A"),
)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.3,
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
    ax.set_ylim(CANVAS_H, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax


def text(
    ax: Axes,
    x: float,
    y: float,
    value: str,
    *,
    size: float = 7.3,
    color: str = INK,
    weight: str = "normal",
    style: str = "normal",
    ha: str = "center",
    va: str = "center",
    zorder: int = 40,
    linespacing: float = 1.06,
) -> None:
    # MathText reduces scripts to ~70% of the parent size. Keeping mathematical
    # labels at >=7.3 pt preserves a >=5 pt glyph floor in the exported PDF.
    if "$" in value:
        size = max(size, 7.3)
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
    edge: str,
    face: str = PAPER,
    lw: float = 1.0,
    radius: float = 12.0,
    dashed: bool = False,
    zorder: int = 1,
    alpha: float = 1.0,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            linestyle=(0, (4, 2.6)) if dashed else "solid",
            zorder=zorder,
            alpha=alpha,
        )
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 0.9,
    mutation: float = 7.0,
    dashed: bool = False,
    zorder: int = 20,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation,
            linewidth=lw,
            color=color,
            linestyle=(0, (4, 2.6)) if dashed else "solid",
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=zorder,
        )
    )


def route(
    ax: Axes,
    points: Sequence[tuple[float, float]],
    *,
    color: str = INK,
    lw: float = 0.8,
    dashed: bool = False,
    arrowhead: bool = True,
    zorder: int = 14,
) -> None:
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
    ax.add_patch(
        PathPatch(
            MplPath(points, codes),
            fill=False,
            edgecolor=color,
            linewidth=lw,
            linestyle=(0, (4, 2.8)) if dashed else "solid",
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
            mutation=6.5,
            dashed=dashed,
            zorder=zorder + 1,
        )


def lighten(hex_color: str, amount: float) -> str:
    raw = hex_color.lstrip("#")
    rgb = [int(raw[i : i + 2], 16) for i in (0, 2, 4)]
    mixed = [round(channel + (255 - channel) * amount) for channel in rgb]
    return "#" + "".join(f"{channel:02X}" for channel in mixed)


def cuboid(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    face: str,
    edge: str,
    depth: float = 8.0,
    lw: float = 0.7,
    zorder: int = 18,
) -> None:
    ax.add_patch(
        Polygon(
            [(x, y), (x + depth, y - depth), (x + w + depth, y - depth), (x + w, y)],
            closed=True,
            facecolor=lighten(face, 0.48),
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Polygon(
            [(x + w, y), (x + w + depth, y - depth), (x + w + depth, y + h - depth), (x + w, y + h)],
            closed=True,
            facecolor=lighten(edge, 0.28),
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder + 1)
    )


def plus_node(ax: Axes, x: float, y: float, *, color: str = INK, radius: float = 11.0) -> None:
    ax.add_patch(Circle((x, y), radius, facecolor=PAPER, edgecolor=color, linewidth=0.9, zorder=30))
    ax.plot([x - radius * 0.48, x + radius * 0.48], [y, y], color=color, linewidth=0.9, zorder=31)
    ax.plot([x, x], [y - radius * 0.48, y + radius * 0.48], color=color, linewidth=0.9, zorder=31)


def section_title(ax: Axes, x: float, y: float, number: str, title: str, color: str) -> None:
    ax.add_patch(Circle((x, y), 20, facecolor=PAPER, edgecolor=color, linewidth=1.25, zorder=35))
    text(ax, x, y + 1, number, size=10.4, color=color, weight="bold")
    text(ax, x + 37, y, title, size=8.6, color=color, weight="bold", ha="left")


def subsection(ax: Axes, x: float, y: float, w: float, h: float, title_value: str, edge: str, face: str) -> None:
    rounded_box(ax, x, y, w, h, edge=edge, face=face, lw=0.85, radius=10, zorder=2)
    text(ax, x + w / 2, y + 22, title_value, size=6.5, weight="bold")


def draw_mri(ax: Axes, x: float, y: float, w: float, h: float, modality: str) -> None:
    """Draw a compact synthetic axial MRI slice without external raster assets."""
    rounded_box(ax, x, y, w, h, edge=INK, face="#080A0C", lw=0.7, radius=4, zorder=10)
    cx, cy = x + w / 2, y + h / 2
    contrast = {"T1": (0.60, 0.34), "T1ce": (0.70, 0.30), "T2": (0.76, 0.44), "FLAIR": (0.72, 0.38)}
    outer, inner = contrast[modality]
    ax.add_patch(Ellipse((cx, cy), w * 0.72, h * 0.86, facecolor=str(outer), edgecolor="#D6DADF", lw=0.45, zorder=11))
    ax.add_patch(Ellipse((cx, cy), w * 0.55, h * 0.68, facecolor=str(inner), edgecolor="none", zorder=12))
    vent = "#DADDE0" if modality in {"T2", "FLAIR"} else "#202327"
    ax.add_patch(Ellipse((cx - w * 0.085, cy), w * 0.12, h * 0.21, angle=-10, facecolor=vent, edgecolor="none", zorder=13))
    ax.add_patch(Ellipse((cx + w * 0.085, cy), w * 0.12, h * 0.21, angle=10, facecolor=vent, edgecolor="none", zorder=13))
    lesion = "#F2F2F2" if modality == "T1ce" else "#B8BDC4"
    lesion_alpha = 0.95 if modality in {"T1ce", "FLAIR"} else 0.58
    ax.add_patch(Ellipse((cx + w * 0.19, cy - h * 0.10), w * 0.18, h * 0.20, angle=22, facecolor=lesion, edgecolor="none", alpha=lesion_alpha, zorder=14))


def draw_encoder(ax: Axes, x: float, cy: float, face: str, edge: str) -> None:
    """Tapered modality-specific encoder styled after the provided reference."""
    ax.add_patch(
        Polygon(
            [(x, cy - 38), (x + 264, cy - 17), (x + 264, cy + 17), (x, cy + 38)],
            closed=True,
            facecolor=lighten(face, 0.82),
            edgecolor=edge,
            linewidth=0.65,
            zorder=4,
        )
    )
    bars = [
        (x + 18, 54, 17),
        (x + 63, 46, 15),
        (x + 108, 38, 13),
        (x + 182, 29, 11),
        (x + 228, 22, 10),
    ]
    for bx, bh, bw in bars:
        cuboid(ax, bx, cy - bh / 2, bw, bh, face=face, edge=edge, depth=6, lw=0.55, zorder=8)
    text(ax, x + 154, cy + 1, r"$\cdots$", size=9.5)
    rounded_box(ax, x + 216, cy - 30, 38, 60, edge=edge, face="none", lw=0.6, radius=3, dashed=True, zorder=12)


def draw_feature_stack(ax: Axes, x: float, y: float, face: str, edge: str, *, count: int = 3) -> None:
    for index in range(count - 1, -1, -1):
        cuboid(ax, x + index * 6, y - index * 3, 20, 28, face=face, edge=edge, depth=5, lw=0.48, zorder=16 + index)


def draw_encoder_panel(ax: Axes) -> None:
    x, y, w, h = 25, 112, 560, 965
    rounded_box(ax, x, y, w, h, edge=BLUE, face=BLUE_PALE, lw=1.25, radius=14)
    section_title(ax, x + 52, y + 40, "1", "Modality-specific encoders", BLUE_DARK)

    subsection(ax, x + 14, y + 76, w - 28, 610, "1.1 Four independent 3D encoders", BLUE, "#FAFCFF")
    centers = [285, 400, 515, 630]
    for (name, face, edge), cy in zip(MODALITIES, centers):
        text(ax, x + 34, cy, name, size=6.8, weight="bold", ha="left")
        draw_mri(ax, x + 78, cy - 35, 52, 70, name)
        arrow(ax, (x + 135, cy), (x + 157, cy), lw=0.75)
        draw_encoder(ax, x + 160, cy, face, edge)
        arrow(ax, (x + 431, cy), (x + 454, cy), lw=0.75)
        draw_feature_stack(ax, x + 458, cy - 13, face, edge)

    stage_x = [x + 183, x + 228, x + 273, x + 347, x + 393]
    for sx, stage, channels in zip(stage_x, ["L1", "L2", "L3", "L4", "L5"], [8, 16, 32, 64, 128]):
        text(ax, sx, y + 116, stage, size=5.4, color=MUTED, weight="bold")
        text(ax, sx, y + 132, str(channels), size=5.0, color=LIGHT_TEXT)
    text(ax, x + 495, y + 122, "hierarchical\nfeatures", size=5.1, color=MUTED, linespacing=1.0)

    subsection(ax, x + 14, y + 700, w - 28, 150, "1.2 Preserved modality hierarchy", BLUE, "#FAFCFF")
    text(ax, x + 37, y + 757, "x = [T1, T1ce, T2, FLAIR]", size=7.0, ha="left")
    text(ax, x + 37, y + 790, r"$\{X_m^l\}_{l=1}^{5},\ B_m=E_m(x_m)$", size=8.0, color=BLUE_DARK, ha="left")
    text(ax, x + 37, y + 824, "No early modality mixing", size=6.9, color=MUTED, style="italic", ha="left")
    for idx, (_, face, edge) in enumerate(MODALITIES):
        draw_feature_stack(ax, x + 339 + idx * 40, y + 771, face, edge, count=2)
    route(ax, [(x + 503, y + 782), (x + 520, y + 782), (x + 520, y + 888)], color=BLUE, lw=0.85)
    arrow(ax, (x + 520, y + 888), (x + 558, y + 888), color=BLUE, lw=0.95, mutation=8)

    rounded_box(ax, x + 25, y + 873, w - 50, 70, edge="#9CBDE1", face="#EAF3FD", lw=0.7, radius=8)
    text(ax, x + 45, y + 896, "• Preserve modality-specific contrast.", size=6.2, ha="left")
    text(ax, x + 45, y + 924, "• L3–L5 → FG-GIM; bottleneck → CG-GFM.", size=6.2, ha="left")


def draw_graph_icon(ax: Axes, cx: float, cy: float) -> None:
    nodes: list[tuple[float, float, str]] = []
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    node_colors = [item[1] for item in MODALITIES] * 2
    for angle, color in zip(angles, node_colors):
        nodes.append((cx + 48 * np.cos(angle), cy + 40 * np.sin(angle), color))
    for i, (x1, y1, _) in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            x2, y2, _ = nodes[j]
            if (i + j) % 3 == 0 or j == (i + 1) % len(nodes):
                ax.plot([x1, x2], [y1, y2], color="#A7ADB6", linewidth=0.45, alpha=0.75, zorder=10)
    for nx, ny, color in nodes:
        ax.add_patch(Circle((nx, ny), 7.5, facecolor=color, edgecolor=INK, linewidth=0.45, zorder=12))
    ax.add_patch(Circle((cx, cy), 9.5, facecolor=ORANGE, edgecolor=ORANGE_DARK, linewidth=0.65, zorder=13))


def draw_token_row(ax: Axes, x: float, y: float, colors: Sequence[str]) -> None:
    for i, color in enumerate(colors):
        ax.add_patch(Rectangle((x + i * 15, y), 10, 14, facecolor=color, edgecolor=INK, linewidth=0.35, zorder=15))


def draw_fusion_panel(ax: Axes) -> None:
    x, y, w, h = 600, 112, 750, 965
    rounded_box(ax, x, y, w, h, edge=ORANGE, face=ORANGE_PALE, lw=1.25, radius=14)
    section_title(ax, x + 52, y + 40, "2", "Dual-granularity fusion", ORANGE_DARK)

    # 2.1 FG-GIM
    sx, sy, sw, sh = x + 14, y + 76, w - 28, 340
    subsection(ax, sx, sy, sw, sh, "2.1 Fine-grained interaction (FG-GIM; L3–L5)", ORANGE, "#FFFDFB")
    labels = [("L3", "64"), ("L4", "128"), ("L5", "256")]
    for idx, (stage, _dim) in enumerate(labels):
        bx = sx + 45 + idx * 72
        rounded_box(ax, bx, sy + 48, 58, 36, edge=ORANGE, face="#FFF0E2", lw=0.65, radius=6)
        text(ax, bx + 29, sy + 66, stage, size=6.6, color=ORANGE_DARK, weight="bold")
    text(ax, sx + 122, sy + 94, "Embed dims C′: 64 / 128 / 256", size=5.1, color=MUTED)

    in_x = sx + 55
    for idx, (_, face, edge) in enumerate(MODALITIES):
        draw_feature_stack(ax, in_x + idx * 42, sy + 139, face, edge, count=2)
    text(ax, sx + 118, sy + 196, r"$\{X_m^l\}_{m=1}^{4}$", size=7.3)
    arrow(ax, (sx + 224, sy + 156), (sx + 266, sy + 156), lw=0.85)

    rounded_box(ax, sx + 270, sy + 108, 92, 96, edge="#C9894F", face="#FFF5EB", lw=0.7, radius=8)
    for rr in range(3):
        for cc in range(3):
            ax.add_patch(
                Circle(
                    (sx + 292 + cc * 24, sy + 133 + rr * 24),
                    5.0,
                    facecolor="#F0AD67",
                    edgecolor=ORANGE_DARK,
                    linewidth=0.35,
                    zorder=15,
                )
            )
    text(ax, sx + 316, sy + 222, "adaptive pool", size=5.0, color=MUTED)
    arrow(ax, (sx + 364, sy + 156), (sx + 405, sy + 156), lw=0.85)

    draw_graph_icon(ax, sx + 462, sy + 156)
    text(ax, sx + 462, sy + 239, "sparse cross-modal graph", size=5.0, color=MUTED)
    arrow(ax, (sx + 517, sy + 156), (sx + 555, sy + 156), lw=0.85)

    rounded_box(ax, sx + 560, sy + 105, 125, 101, edge=ORANGE, face="#FFF0E2", lw=0.75, radius=8)
    text(ax, sx + 622, sy + 127, "GAT ×4 heads", size=5.9, color=ORANGE_DARK, weight="bold")
    text(ax, sx + 622, sy + 157, r"$\hat z_i=\sum_j\alpha_{ij}h_j$", size=6.7)
    text(ax, sx + 622, sy + 187, "reconstruct + residual", size=5.0, color=MUTED)

    route(ax, [(sx + 622, sy + 207), (sx + 622, sy + 266), (sx + 240, sy + 266)], color=ORANGE, lw=0.75)
    plus_node(ax, sx + 225, sy + 266, color=ORANGE_DARK, radius=10)
    route(ax, [(sx + 118, sy + 205), (sx + 118, sy + 266), (sx + 212, sy + 266)], color="#8E949B", lw=0.7)
    arrow(ax, (sx + 237, sy + 266), (sx + 272, sy + 266), color=ORANGE_DARK, lw=0.8)
    text(ax, sx + 398, sy + 266, r"$\widetilde X_m^l=X_m^l+\psi(\hat Z_m^l)$", size=8.1, color=ORANGE_DARK)

    # 2.2 CG-GFM
    sy2, sh2 = y + 430, 247
    subsection(ax, sx, sy2, sw, sh2, "2.2 Coarse global fusion (CG-GFM; bottleneck)", ORANGE, "#FFFDFB")
    for idx, (_, face, edge) in enumerate(MODALITIES):
        draw_feature_stack(ax, sx + 45 + idx * 42, sy2 + 89, face, edge, count=2)
    text(ax, sx + 112, sy2 + 145, r"$\{B_m\}$", size=7.0)
    arrow(ax, (sx + 218, sy2 + 101), (sx + 255, sy2 + 101), lw=0.85)

    rounded_box(ax, sx + 260, sy2 + 65, 95, 82, edge="#AF8A54", face="#FFF4DE", lw=0.7, radius=8)
    draw_token_row(ax, sx + 277, sy2 + 89, [item[1] for item in MODALITIES])
    text(ax, sx + 307, sy2 + 127, "patch embed", size=5.8, color=MUTED)
    arrow(ax, (sx + 357, sy2 + 101), (sx + 390, sy2 + 101), lw=0.85)
    text(ax, sx + 407, sy2 + 101, "[ ‖ ]", size=9.2, weight="bold")
    arrow(ax, (sx + 430, sy2 + 101), (sx + 460, sy2 + 101), lw=0.85)

    rounded_box(ax, sx + 465, sy2 + 58, 112, 90, edge=PURPLE, face="#F2EEFA", lw=0.8, radius=9)
    text(ax, sx + 521, sy2 + 85, "MHSA ×2", size=7.2, color=PURPLE, weight="bold")
    text(ax, sx + 521, sy2 + 113, "LN → attention", size=5.7, color=MUTED)
    text(ax, sx + 521, sy2 + 133, "LN → MLP", size=5.7, color=MUTED)
    arrow(ax, (sx + 579, sy2 + 101), (sx + 612, sy2 + 101), lw=0.85)
    for idx, (_, face, edge) in enumerate(MODALITIES):
        draw_feature_stack(ax, sx + 616 + idx * 19, sy2 + 89, face, edge, count=1)
    text(ax, sx + 596, sy2 + 169, "split + reshape", size=5.0, color=MUTED, ha="left")
    text(ax, sx + 360, sy2 + 197, r"$T=[T_1\Vert\cdots\Vert T_4]\ \longrightarrow_{\mathrm{MHSA}}\ T''$", size=6.7, color=ORANGE_DARK)

    # 2.3 Stage fusion
    sy3, sh3 = y + 692, 258
    subsection(ax, sx, sy3, sw, sh3, "2.3 Multi-modal concatenation", ORANGE, "#FFFDFB")
    text(ax, sx + 38, sy3 + 73, "Skip scales", size=6.4, color=MUTED, ha="left")
    for idx, (_, face, edge) in enumerate(MODALITIES):
        draw_feature_stack(ax, sx + 48 + idx * 41, sy3 + 101, face, edge, count=2)
    arrow(ax, (sx + 213, sy3 + 113), (sx + 255, sy3 + 113), lw=0.85)
    text(ax, sx + 274, sy3 + 113, "[ ‖ ]", size=9.0, weight="bold")
    arrow(ax, (sx + 294, sy3 + 113), (sx + 330, sy3 + 113), lw=0.85)
    draw_feature_stack(ax, sx + 338, sy3 + 100, "#CDB8E4", PURPLE, count=3)
    text(ax, sx + 379, sy3 + 113, r"$S_l$", size=8.5, color=PURPLE, ha="left")

    text(ax, sx + 38, sy3 + 184, "Bottleneck", size=6.4, color=MUTED, ha="left")
    for idx, (_, face, edge) in enumerate(MODALITIES):
        draw_feature_stack(ax, sx + 120 + idx * 34, sy3 + 172, face, edge, count=1)
    arrow(ax, (sx + 258, sy3 + 184), (sx + 302, sy3 + 184), lw=0.85)
    text(ax, sx + 321, sy3 + 184, "[ ‖ ]", size=9.0, weight="bold")
    arrow(ax, (sx + 341, sy3 + 184), (sx + 377, sy3 + 184), lw=0.85)
    draw_feature_stack(ax, sx + 385, sy3 + 171, "#B9B0D7", PURPLE, count=3)
    text(ax, sx + 426, sy3 + 184, r"$B_f$", size=8.5, color=PURPLE, ha="left")

    rounded_box(ax, sx + 490, sy3 + 65, 177, 151, edge="#D8A067", face="#FFF6EC", lw=0.75, radius=9)
    text(ax, sx + 578, sy3 + 91, "Decoder inputs", size=5.9, color=ORANGE_DARK, weight="bold")
    text(ax, sx + 510, sy3 + 125, r"$S_l=[\widetilde X_1^l\Vert\cdots\Vert\widetilde X_4^l]$", size=6.3, ha="left")
    text(ax, sx + 510, sy3 + 158, r"$B_f=[B_1'\Vert\cdots\Vert B_4']$", size=6.3, ha="left")
    text(ax, sx + 578, sy3 + 194, "concat (all channels)", size=5.0, color=MUTED, style="italic")
    arrow(ax, (x + w - 8, sy3 + 140), (x + w + 26, sy3 + 140), color=ORANGE_DARK, lw=1.0, mutation=8)


def draw_segmentation(ax: Axes, x: float, y: float, w: float, h: float) -> None:
    rounded_box(ax, x, y, w, h, edge=INK, face="#0B0D10", lw=0.7, radius=5, zorder=12)
    cx, cy = x + w / 2, y + h / 2
    ax.add_patch(Ellipse((cx, cy), w * 0.72, h * 0.84, facecolor="#9CA1A8", edgecolor="#ECEFF2", linewidth=0.45, zorder=13))
    ax.add_patch(Ellipse((cx, cy), w * 0.55, h * 0.66, facecolor="#3B3F45", edgecolor="none", zorder=14))
    ax.add_patch(Ellipse((cx + w * 0.13, cy - h * 0.02), w * 0.32, h * 0.40, angle=16, facecolor="#4EA467", edgecolor="#2E7444", linewidth=0.45, zorder=15))
    ax.add_patch(Ellipse((cx + w * 0.14, cy - h * 0.03), w * 0.22, h * 0.28, angle=16, facecolor="#E6874C", edgecolor="#A84724", linewidth=0.45, zorder=16))
    ax.add_patch(Ellipse((cx + w * 0.16, cy - h * 0.04), w * 0.11, h * 0.14, angle=16, facecolor="#F0C84D", edgecolor="#A97800", linewidth=0.45, zorder=17))


def draw_decoder_panel(ax: Axes) -> None:
    x, y, w, h = 1365, 112, 610, 965
    rounded_box(ax, x, y, w, h, edge=RED, face=RED_PALE, lw=1.25, radius=14)
    section_title(ax, x + 52, y + 40, "3", "FDFM & shared decoder", RED_DARK)

    # 3.1 Decoder
    sx, sy, sw, sh = x + 14, y + 76, w - 28, 410
    subsection(ax, sx, sy, sw, sh, "3.1 Shared decoder & segmentation", RED, "#FFFCFC")
    base_x, base_y = sx + 70, sy + 340
    draw_feature_stack(ax, base_x, base_y - 13, "#B9B0D7", PURPLE, count=3)
    text(ax, base_x + 10, base_y + 35, r"$B_f$", size=7.0, color=PURPLE)

    stage_positions = [
        (sx + 145, sy + 310),
        (sx + 215, sy + 265),
        (sx + 285, sy + 220),
        (sx + 355, sy + 175),
        (sx + 425, sy + 130),
    ]
    previous = (base_x + 30, base_y)
    for idx, (bx, by) in enumerate(stage_positions, start=1):
        arrow(ax, previous, (bx - 6, by + 18), lw=0.85)
        ax.add_patch(
            Polygon(
                [(bx, by + 34), (bx + 52, by + 34), (bx + 61, by), (bx - 9, by)],
                closed=True,
                facecolor="#E6DDF4",
                edgecolor=PURPLE,
                linewidth=0.75,
                zorder=16,
            )
        )
        text(ax, bx + 26, by + 17, f"Up{idx}", size=6.4, color=PURPLE, weight="bold")
        previous = (bx + 55, by + 17)

        # Fused skip enters each Up block from the left.
        skip_y = by + 17
        draw_feature_stack(ax, sx + 18, skip_y - 12, "#D8CBEA", PURPLE, count=2)
        route(ax, [(sx + 48, skip_y), (bx - 18, skip_y), (bx - 8, skip_y)], color="#6E7077", lw=0.65)

    arrow(ax, previous, (sx + 520, sy + 102), lw=0.9)
    ax.add_patch(
        Polygon(
            [(sx + 515, sy + 82), (sx + 548, sy + 102), (sx + 515, sy + 122)],
            closed=True,
            facecolor="#F1F1F1",
            edgecolor=INK,
            linewidth=0.7,
            zorder=18,
        )
    )
    text(ax, sx + 531, sy + 63, "1×1×1", size=5.6, color=MUTED)
    arrow(ax, (sx + 550, sy + 102), (sx + 566, sy + 102), lw=0.8)
    draw_segmentation(ax, sx + 490, sy + 145, 70, 86)
    text(ax, sx + 525, sy + 249, "Softmax\nsegmentation", size=5.2, color=RED_DARK, weight="bold", linespacing=1.0)

    # FDFM guidance arcs: deep decoder features guide shallow outputs.
    pair_indices = [(0, 3), (1, 4), (2, 5)]
    arc_specs = [
        ((sx + 167, sy + 302), (sx + 372, sy + 166), sy + 360),
        ((sx + 237, sy + 257), (sx + 442, sy + 121), sy + 385),
        ((sx + 307, sy + 212), (sx + 510, sy + 102), sy + 405),
    ]
    for index, (start, end, control_y) in enumerate(arc_specs):
        verts = [start, (start[0] + 70, control_y), (end[0] + 35, control_y - 5), end]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        ax.add_patch(PathPatch(MplPath(verts, codes), fill=False, edgecolor=CYAN, linewidth=0.9, linestyle=(0, (4, 2.5)), zorder=12))
        ax.add_patch(Circle(start, 4.5, facecolor=PAPER, edgecolor=CYAN, linewidth=0.8, zorder=21))
        ax.add_patch(Circle(end, 4.5, facecolor=PAPER, edgecolor=CYAN, linewidth=0.8, zorder=21))
        if index == 1:
            rounded_box(ax, sx + 350, sy + 326, 70, 30, edge=CYAN, face="#EAF8FB", lw=0.7, radius=6, zorder=22)
            text(ax, sx + 385, sy + 341, "FDFM ×3", size=6.1, color="#277F96", weight="bold")
    text(ax, sx + 290, sy + 388, r"deep→shallow pairs: $(F_6,F_3),(F_5,F_2),(F_4,F_1)$", size=5.7, color=MUTED)

    # 3.2 FDFM detail
    sy2, sh2 = y + 500, 250
    subsection(ax, sx, sy2, sw, sh2, "3.2 Frequency-decoupled fusion (FDFM)", RED, "#FFFCFC")
    rounded_box(ax, sx + 25, sy2 + 62, 105, 64, edge=PURPLE, face="#F2EEFA", lw=0.7, radius=7)
    text(ax, sx + 78, sy2 + 83, "deep feature", size=6.2, color=PURPLE, weight="bold")
    text(ax, sx + 78, sy2 + 108, "AvgPool → low", size=5.5, color=MUTED)
    arrow(ax, (sx + 132, sy2 + 94), (sx + 207, sy2 + 94), lw=0.8)
    rounded_box(ax, sx + 210, sy2 + 63, 200, 62, edge=CYAN, face="#EDF8FB", lw=0.7, radius=7)
    text(ax, sx + 310, sy2 + 83, r"$G=\tanh(\mathrm{Conv}(F_d^{low}))$", size=7.3, color="#277F96")
    text(ax, sx + 310, sy2 + 108, "semantic gate", size=5.4, color=MUTED)

    rounded_box(ax, sx + 25, sy2 + 145, 105, 64, edge=BLUE, face="#EDF4FC", lw=0.7, radius=7)
    text(ax, sx + 78, sy2 + 166, "shallow feature", size=6.2, color=BLUE_DARK, weight="bold")
    text(ax, sx + 78, sy2 + 191, "low + high", size=5.5, color=MUTED)
    arrow(ax, (sx + 132, sy2 + 177), (sx + 174, sy2 + 177), lw=0.8)
    rounded_box(ax, sx + 178, sy2 + 146, 105, 62, edge="#DC8150", face="#FFF2EA", lw=0.7, radius=7)
    text(ax, sx + 231, sy2 + 168, r"$F_s^{high}\odot G$", size=7.0, color="#A94B1F")
    text(ax, sx + 231, sy2 + 192, "boundary detail", size=5.4, color=MUTED)

    route(ax, [(sx + 412, sy2 + 94), (sx + 430, sy2 + 94), (sx + 430, sy2 + 152)], color=CYAN, lw=0.75)
    route(ax, [(sx + 285, sy2 + 177), (sx + 415, sy2 + 177)], color="#DC8150", lw=0.75)
    plus_node(ax, sx + 430, sy2 + 177, color=RED_DARK, radius=9)
    arrow(ax, (sx + 440, sy2 + 177), (sx + 452, sy2 + 177), color=RED_DARK, lw=0.8)
    rounded_box(ax, sx + 455, sy2 + 117, 105, 105, edge=GREEN, face="#EFF8F1", lw=0.75, radius=9)
    text(ax, sx + 507, sy2 + 145, r"$\widetilde F_s^i$", size=10.0, color=GREEN, weight="bold")
    text(ax, sx + 507, sy2 + 177, "low + gated high", size=5.1)
    text(ax, sx + 507, sy2 + 205, "refined feature", size=5.0, color=MUTED)

    # 3.3 Optimization and uncertainty are visually separated from topology.
    sy3, sh3 = y + 765, 185
    subsection(ax, sx, sy3, sw, sh3, "3.3 Optimization & uncertainty", RED, "#FFFCFC")
    rounded_box(ax, sx + 22, sy3 + 58, 335, 98, edge="#E7A4A4", face="#FFF8F8", lw=0.65, radius=8)
    text(ax, sx + 42, sy3 + 82, "Training: UAHL", size=5.7, color=RED_DARK, weight="bold", ha="left")
    text(ax, sx + 42, sy3 + 116, r"$\mathcal{L}_{Dice}+\lambda_{\alpha}\mathcal{L}_{Focal}+\lambda_{\beta}\mathcal{L}_{Ent}$", size=6.1, ha="left")
    text(ax, sx + 42, sy3 + 143, "hard voxels • imbalance", size=5.0, color=MUTED, ha="left")

    rounded_box(ax, sx + 370, sy3 + 58, 190, 98, edge="#9CC7A8", face="#F5FBF6", lw=0.65, radius=8)
    text(ax, sx + 465, sy3 + 82, "Inference", size=5.7, color=GREEN, weight="bold")
    text(ax, sx + 465, sy3 + 111, "MC dropout ×T", size=6.0)
    text(ax, sx + 465, sy3 + 140, "prediction + uncertainty", size=5.0, color=MUTED)


def draw_footer(ax: Axes) -> None:
    x, y, w, h = 25, 1092, 1950, 140
    rounded_box(ax, x, y, w, h, edge="#AAB2BD", face="#FCFCFD", lw=0.75, radius=10, dashed=True)

    text(ax, x + 24, y + 25, "Modalities", size=7.1, weight="bold", ha="left")
    for idx, (name, face, edge) in enumerate(MODALITIES):
        bx = x + 28 + (idx % 2) * 145
        by = y + 49 + (idx // 2) * 34
        ax.add_patch(Rectangle((bx, by), 18, 18, facecolor=face, edgecolor=edge, linewidth=0.55, zorder=20))
        text(ax, bx + 27, by + 9, name, size=6.2, ha="left")

    ax.plot([x + 350, x + 350], [y + 14, y + h - 14], color=GRID, linewidth=0.7)
    text(ax, x + 378, y + 25, "Module colors", size=7.1, weight="bold", ha="left")
    modules = [
        ("FG-GIM", "#FFE6D0", ORANGE),
        ("CG-GFM", "#EEE8F8", PURPLE),
        ("FDFM", "#E7F7FA", CYAN),
        ("Decoder", "#F8EAEA", RED),
    ]
    for idx, (name, face, edge) in enumerate(modules):
        bx = x + 380 + (idx % 2) * 155
        by = y + 49 + (idx // 2) * 34
        rounded_box(ax, bx, by, 48, 20, edge=edge, face=face, lw=0.6, radius=4)
        text(ax, bx + 57, by + 10, name, size=6.0, ha="left")

    ax.plot([x + 700, x + 700], [y + 14, y + h - 14], color=GRID, linewidth=0.7)
    text(ax, x + 728, y + 25, "Connections", size=7.1, weight="bold", ha="left")
    arrow(ax, (x + 730, y + 59), (x + 805, y + 59), lw=0.85)
    text(ax, x + 820, y + 59, "data flow", size=6.1, ha="left")
    arrow(ax, (x + 730, y + 95), (x + 805, y + 95), color=CYAN, lw=0.85, dashed=True)
    text(ax, x + 820, y + 95, "FDFM guidance", size=6.1, ha="left")

    ax.plot([x + 1020, x + 1020], [y + 14, y + h - 14], color=GRID, linewidth=0.7)
    text(ax, x + 1048, y + 25, "Configuration represented", size=7.1, weight="bold", ha="left")
    text(ax, x + 1048, y + 57, "FG-GIM at L3–L5  •  CG-GFM at bottleneck  •  skip fusion: concat", size=6.2, ha="left")
    text(ax, x + 1048, y + 88, "Channels: 8–16–32–64–128–256  •  FDFM pairs: (F6→F3), (F5→F2), (F4→F1)", size=6.2, ha="left")
    text(ax, x + 1048, y + 116, "Solid arrows show the forward path; training/inference boxes are auxiliary to the topology.", size=5.7, color=MUTED, style="italic", ha="left")


def build_figure(width_mm: float) -> Figure:
    fig, ax = make_canvas(width_mm)
    text(ax, CANVAS_W / 2, 35, "DG-CMFNet Framework for Multi-modal Brain Tumor Segmentation", size=15.0, weight="bold")
    text(
        ax,
        CANVAS_W / 2,
        76,
        "Modality-specific encoding → fine/coarse cross-modal interaction → frequency-guided reconstruction",
        size=7.6,
        style="italic",
        color="#29313B",
    )
    draw_encoder_panel(ax)
    draw_fusion_panel(ax)
    draw_decoder_panel(ax)
    draw_footer(ax)
    return fig


def save_outputs(fig: Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches=None, pad_inches=0)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches=None, pad_inches=0)
    fig.savefig(output_dir / f"{stem}.png", dpi=600, bbox_inches=None, pad_inches=0)
    fig.savefig(
        output_dir / f"{stem}.tiff",
        dpi=600,
        bbox_inches=None,
        pad_inches=0,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("Paper/figures/dgcmfnet_framework_template"))
    parser.add_argument("--stem", default="dgcmfnet_framework_template")
    parser.add_argument("--width-mm", type=float, default=FINAL_WIDTH_MM)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    fig = build_figure(args.width_mm)
    save_outputs(fig, args.output_dir, args.stem)
    plt.close(fig)


if __name__ == "__main__":
    main()
