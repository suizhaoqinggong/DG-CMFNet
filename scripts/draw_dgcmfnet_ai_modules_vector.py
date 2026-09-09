#!/usr/bin/env python3
"""Draw editable vector FG-GIM, CG-GFM, and FDFM module figures.

The ``nature-v1`` and ``nature-v2`` variants derive their labels and topology
from the current ``dgcmfnet_V2`` configuration while preserving the historical
compact exports. ``nature-v2`` keeps the same scientific contract while
reducing label crowding at final publication size.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from dgcmfnet_nature_vector_contract import (
    FDFM_HEIGHT_MM,
    FIGURE_WIDTH_MM,
    MODULE_HEIGHT_MM,
    TIFF_DPI,
    ArchitectureSpec,
    load_architecture_spec,
)
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image


MM_PER_INCH = 25.4
WIDTH_MM = 190.0

INK = "#303743"
MUTED = "#68727D"
LINE = "#303743"
BLUE = "#33475E"
BLUE_PALE = "#E7EDF4"
GREEN = "#4E873B"
GREEN_PALE = "#E3F1DC"
GOLD = "#B98512"
GOLD_PALE = "#FFF0B8"
CORAL = "#EA5A53"
CORAL_PALE = "#F7C8C4"
PURPLE = "#795C85"
PURPLE_PALE = "#E8D7ED"
PEACH = "#F2CDB0"
ENCODER_PANEL = "#FFF7DF"
DECODER_PANEL = "#EEF5FB"
PANEL_EDGE = "#41464D"

MODALITIES = (
    ("T1", "#5B8FC2"),
    ("T1ce", "#52AA98"),
    ("T2", "#A984C4"),
    ("FLAIR", "#8795A5"),
)


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def canvas(height_mm: float, width_mm: float = WIDTH_MM) -> tuple[Figure, plt.Axes]:
    fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    return fig, ax


def panel_background(ax, face: str, *, name: str) -> None:
    patch = Rectangle(
        (0.012, 0.018),
        0.976,
        0.962,
        facecolor=face,
        edgecolor=PANEL_EDGE,
        linewidth=0.85,
        zorder=0,
    )
    ax.add_patch(patch)
    gid(patch, name)


def gid(artist, value: str):
    artist.set_gid(value)
    return artist


def text(
    ax,
    x: float,
    y: float,
    value: str,
    *,
    name: str,
    size: float = 7.0,
    weight: str = "normal",
    color: str = INK,
    ha: str = "center",
    va: str = "center",
    rotation: float = 0,
    style: str = "normal",
    z: float = 30,
    spacing: float = 1.1,
):
    return gid(
        ax.text(
            x,
            y,
            value,
            fontsize=size,
            fontweight=weight,
            color=color,
            ha=ha,
            va=va,
            rotation=rotation,
            fontstyle=style,
            linespacing=spacing,
            zorder=z,
        ),
        name,
    )


def variable_label(
    ax,
    x: float,
    y: float,
    subscript: str,
    *,
    name: str,
    size: float = 7.4,
    va: str = "center",
) -> None:
    """Editable italic variable plus a separately editable lowered subscript."""
    text(ax, x - 0.003, y, "F", name=f"{name}_base", size=size, style="italic", ha="right", va=va)
    text(
        ax,
        x - 0.002,
        y - 0.004,
        subscript,
        name=f"{name}_subscript",
        size=size * 0.70,
        style="italic",
        ha="left",
        va=va,
    )


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    name: str,
    face: str = "white",
    edge: str = LINE,
    size: float = 7.0,
    weight: str = "normal",
    radius: float = 0.003,
    linewidth: float = 0.9,
    color: str = INK,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.002,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=12,
    )
    ax.add_patch(patch)
    gid(patch, f"{name}_box")
    if label:
        text(
            ax,
            x + w / 2,
            y + h / 2,
            label,
            name=f"{name}_label",
            size=size,
            weight=weight,
            color=color,
            spacing=1.12,
            z=15,
        )
    return patch


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    name: str,
    color: str = LINE,
    width: float = 0.85,
    scale: float = 6.0,
    z: float = 9,
    style: str = "-|>",
    connectionstyle: str = "arc3",
):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=scale,
        linewidth=width,
        color=color,
        capstyle="round",
        joinstyle="round",
        connectionstyle=connectionstyle,
        zorder=z,
    )
    ax.add_patch(patch)
    return gid(patch, name)


def path_arrow(ax, points: list[tuple[float, float]], *, name: str, color: str = LINE, width: float = 0.75) -> None:
    for index, (a, b) in enumerate(zip(points[:-2], points[1:-1]), start=1):
        line = ax.plot([a[0], b[0]], [a[1], b[1]], color=color, linewidth=width, zorder=7)[0]
        gid(line, f"{name}_segment_{index}")
    arrow(ax, points[-2], points[-1], name=f"{name}_arrow", color=color, width=width)


def cube(ax, x: float, y: float, w: float, h: float, *, name: str, face: str, depth: float = 0.010) -> None:
    front = Rectangle((x, y), w, h, facecolor=face, edgecolor=LINE, linewidth=0.7, zorder=12)
    side = Polygon(
        [(x + w, y), (x + w + depth, y + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
        closed=True,
        facecolor=mpl.colors.to_rgba(face, 0.72),
        edgecolor=LINE,
        linewidth=0.7,
        zorder=11,
    )
    top = Polygon(
        [(x, y + h), (x + depth, y + h + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
        closed=True,
        facecolor=mpl.colors.to_rgba(face, 0.45),
        edgecolor=LINE,
        linewidth=0.7,
        zorder=11,
    )
    ax.add_patch(side)
    ax.add_patch(top)
    ax.add_patch(front)
    gid(front, f"{name}_front")
    gid(side, f"{name}_side")
    gid(top, f"{name}_top")


def feature_stack(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    name: str,
    label: str = "",
    dx: float = 0.006,
    dy: float = 0.006,
    depth: float = 0.004,
) -> None:
    """Draw an editable four-modality tensor stack with visible layer offsets."""
    for index in reversed(range(len(MODALITIES))):
        modality, color = MODALITIES[index]
        cube(
            ax,
            x + index * dx,
            y + index * dy,
            w,
            h,
            name=f"{name}_{modality}",
            face=color,
            depth=depth,
        )
    if label:
        variable_label(
            ax,
            x + w / 2 + 1.5 * dx,
            y - 0.014,
            label,
            name=f"{name}_label",
            size=7.4,
            va="top",
        )


def token_matrix(
    ax,
    x: float,
    y: float,
    *,
    name: str,
    cols: int = 4,
    rows: int = 2,
    w: float = 0.012,
    h: float = 0.018,
    gap: float = 0.003,
) -> None:
    """Compact token matrix, coloured by modality and fully vector editable."""
    colors = [color for _, color in MODALITIES]
    for row in range(rows):
        for col in range(cols):
            rect = Rectangle(
                (x + col * (w + gap), y + (rows - row - 1) * (h + gap)),
                w,
                h,
                facecolor=colors[col % len(colors)],
                edgecolor=LINE,
                linewidth=0.5,
                zorder=14,
            )
            ax.add_patch(rect)
            gid(rect, f"{name}_r{row + 1}_c{col + 1}")


def compact_graph(ax, x: float, y: float, w: float, h: float, *, name: str) -> None:
    """Sparse graph glyph used in the journal-size composite."""
    frame = Rectangle((x, y), w, h, facecolor="#FCFCFC", edgecolor=LINE, linewidth=0.9, zorder=5)
    ax.add_patch(frame)
    gid(frame, f"{name}_frame")
    rel = (
        (0.18, 0.72), (0.35, 0.82), (0.40, 0.60),
        (0.66, 0.78), (0.82, 0.68), (0.65, 0.56),
        (0.20, 0.30), (0.36, 0.42), (0.42, 0.20),
        (0.64, 0.34), (0.82, 0.26), (0.76, 0.44),
    )
    links = (
        (0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3),
        (6, 7), (7, 8), (8, 6), (9, 10), (10, 11), (11, 9),
        (2, 5), (2, 7), (5, 11), (7, 9),
    )
    pts = [(x + px * w, y + py * h) for px, py in rel]
    for idx, (src, dst) in enumerate(links, start=1):
        cross = idx > 12
        line = ax.plot(
            [pts[src][0], pts[dst][0]],
            [pts[src][1], pts[dst][1]],
            color=GREEN if cross else "#777777",
            linewidth=0.75 if cross else 0.55,
            linestyle=(0, (3, 2)) if cross else "-",
            zorder=6,
        )[0]
        gid(line, f"{name}_edge_{idx}")
    for idx, (px, py) in enumerate(pts):
        color = MODALITIES[min(idx // 3, 3)][1]
        circ = Circle((px, py), 0.0043, facecolor=color, edgecolor=LINE, linewidth=0.55, zorder=9)
        ax.add_patch(circ)
        gid(circ, f"{name}_node_{idx + 1}")




def operator(ax, x: float, y: float, symbol: str, *, name: str, edge: str = LINE, radius: float = 0.012) -> None:
    fig_w, fig_h = ax.figure.get_size_inches()
    circ = Ellipse(
        (x, y),
        width=2 * radius,
        height=2 * radius * fig_w / fig_h,
        facecolor="white",
        edgecolor=edge,
        linewidth=0.9,
        zorder=15,
    )
    ax.add_patch(circ)
    gid(circ, f"{name}_circle")
    symbol_size = 7.0 if radius <= 0.007 else 8.0
    text(ax, x, y, symbol, name=f"{name}_label", size=symbol_size, weight="bold", color=edge, z=18)


def title(ax, panel: str, value: str, *, name: str) -> None:
    text(
        ax,
        0.028,
        0.957,
        f"({panel}) {value}",
        name=name,
        size=8.4,
        weight="bold",
        ha="left",
        va="top",
    )


def node_row(ax, x: float, y: float, color: str, *, name: str, count: int = 5, spacing: float = 0.009) -> None:
    for i in range(count):
        circ = Circle((x + i * spacing, y), 0.0042, facecolor=color, edgecolor=LINE, linewidth=0.45, zorder=14)
        ax.add_patch(circ)
        gid(circ, f"{name}_node_{i + 1}")
    text(ax, x + count * spacing + 0.003, y, "...", name=f"{name}_ellipsis", size=7.0, ha="left")


def token_row(ax, x: float, y: float, color: str, *, name: str, count: int = 5, w: float = 0.009, h: float = 0.016) -> None:
    for i in range(count):
        rect = Rectangle((x + i * (w + 0.002), y - h / 2), w, h, facecolor=color, edgecolor=LINE, linewidth=0.4, zorder=14)
        ax.add_patch(rect)
        gid(rect, f"{name}_token_{i + 1}")


def graph(ax, x: float, y: float, w: float, h: float, *, name: str, show_local_label: bool = True) -> None:
    frame = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.003", facecolor="#FCFDFD", edgecolor=LINE, linewidth=0.9, zorder=5
    )
    ax.add_patch(frame)
    gid(frame, f"{name}_frame")
    centers = [(0.24, 0.70), (0.73, 0.71), (0.25, 0.28), (0.72, 0.28)]
    colors = [MODALITIES[i][1] for i in range(4)]
    modality_nodes: list[list[tuple[float, float]]] = []
    for m, (cx, cy) in enumerate(centers):
        angles = np.linspace(0, 2 * np.pi, 7, endpoint=False) + 0.15 * m
        coords = [(x + w * (cx + 0.13 * np.cos(a)), y + h * (cy + 0.17 * np.sin(a))) for a in angles]
        coords.append((x + w * cx, y + h * cy))
        modality_nodes.append(coords)
        for i in range(7):
            for j in (i + 1, i + 2):
                j %= 7
                line = ax.plot([coords[i][0], coords[j][0]], [coords[i][1], coords[j][1]], color="#7D8993", linewidth=0.45, zorder=6)[0]
                gid(line, f"{name}_m{m + 1}_edge_{i}_{j}")
        for i, (nx, ny) in enumerate(coords):
            circ = Circle((nx, ny), 0.0042 if i < 7 else 0.0052, facecolor=colors[m], edgecolor=LINE, linewidth=0.5, zorder=9)
            ax.add_patch(circ)
            gid(circ, f"{name}_m{m + 1}_node_{i + 1}")

    # Explicit inter-modal edges make the cross-modal mechanism legible at
    # journal size. Central nodes represent anatomically aligned locations;
    # perimeter links indicate the bounded local spatial neighbourhood.
    center_order = (0, 1, 3, 2, 0)
    for k, (src, dst) in enumerate(zip(center_order[:-1], center_order[1:]), start=1):
        a = modality_nodes[src][-1]
        b = modality_nodes[dst][-1]
        line = ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=GREEN,
            linewidth=0.75,
            linestyle=(0, (3, 2)),
            zorder=7,
        )[0]
        gid(line, f"{name}_cross_modal_center_edge_{k}")
    for k, node_index in enumerate((0, 2, 4), start=1):
        a = modality_nodes[0][node_index]
        b = modality_nodes[3][node_index]
        line = ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=GREEN,
            linewidth=0.55,
            alpha=0.9,
            linestyle=(0, (2, 2)),
            zorder=6,
        )[0]
        gid(line, f"{name}_cross_modal_aligned_edge_{k}")
    hx, hy = modality_nodes[0][-1]
    highlight = Circle((hx, hy), 0.008, fill=False, edgecolor="#1167D8", linewidth=1.0, zorder=11)
    ax.add_patch(highlight)
    gid(highlight, f"{name}_local_neighborhood")
    if show_local_label:
        text(ax, x + 0.038, y + h - 0.018, "Local 3×3×3\nneighborhood", name=f"{name}_local_label", size=6.0, color="#1167D8", ha="left", va="top")


def legend_frame(ax, x: float, y: float, w: float, h: float, *, name: str) -> None:
    frame = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.003", facecolor="white", edgecolor=LINE, linewidth=0.85, zorder=3
    )
    ax.add_patch(frame)
    gid(frame, name)


def draw_fg_gim(
    spec: Optional[ArchitectureSpec] = None,
    *,
    width_mm: float = WIDTH_MM,
    height_mm: float = 95.0,
) -> Figure:
    fig, ax = canvas(height_mm, width_mm)
    title(ax, "a", "Fine-grained Graph Interaction Module (FG-GIM)", name="fg_title")
    ys = (0.735, 0.585, 0.435, 0.285)
    text(ax, 0.010, 0.825, "Input features", name="fg_input_heading", size=7.2, weight="bold", ha="left")
    box(ax, 0.082, 0.245, 0.065, 0.540, "Adaptive\nAvgPool\n8×8×8", name="fg_pool", face=BLUE_PALE, edge=BLUE, size=7.0)
    box(ax, 0.196, 0.245, 0.060, 0.540, "Flatten +\nshared linear\nC → C′", name="fg_input_projection", face=BLUE_PALE, edge=BLUE, size=7.0)
    text(ax, 0.174, 0.825, "8³ pooled grids", name="fg_grid_heading", size=7.0, weight="bold")
    text(ax, 0.284, 0.825, "Projected nodes", name="fg_nodes_heading", size=7.0, weight="bold")

    for idx, ((modality, color), y) in enumerate(zip(MODALITIES, ys), start=1):
        text(ax, 0.012, y, f"X({modality})", name=f"fg_input_{modality}_label", size=6.8, weight="bold", ha="left")
        cube(ax, 0.042, y - 0.035, 0.028, 0.070, name=f"fg_input_{modality}", face=color, depth=0.009)
        arrow(ax, (0.073, y), (0.080, y), name=f"fg_input_{modality}_to_pool")
        arrow(ax, (0.149, y), (0.158, y), name=f"fg_pool_to_grid_{modality}")
        cube(ax, 0.160, y - 0.033, 0.026, 0.066, name=f"fg_grid_{modality}", face=color, depth=0.007)
        arrow(ax, (0.190, y), (0.194, y), name=f"fg_grid_to_projection_{modality}")
        arrow(ax, (0.258, y), (0.267, y), name=f"fg_projection_to_nodes_{modality}")
        node_row(ax, 0.270, y, color, name=f"fg_projected_{modality}")
        box(ax, 0.332, y - 0.025, 0.035, 0.050, "E_m", name=f"fg_embedding_{modality}", face=GOLD_PALE, edge=GOLD, size=7.0, weight="bold")

    box(ax, 0.382, 0.245, 0.062, 0.540, "Relation bias\nb_mn", name="fg_relation_bias", face="#FFF5DE", edge=LINE, size=6.2)
    for idx, ((modality, color), y) in enumerate(zip(MODALITIES, ys), start=1):
        arrow(ax, (0.369, y), (0.380, y), name=f"fg_embedding_to_bias_{modality}", style="-", color=color)
    operator(ax, 0.458, 0.515, "C", name="fg_concat")
    text(ax, 0.458, 0.650, "4N", name="fg_concat_note", size=5.0, weight="bold")
    arrow(ax, (0.444, 0.515), (0.445, 0.515), name="fg_bias_to_concat")
    arrow(ax, (0.471, 0.515), (0.480, 0.515), name="fg_concat_to_graph")
    graph(ax, 0.482, 0.250, 0.165, 0.535, name="fg_sparse_graph")
    text(ax, 0.565, 0.825, "Sparse multimodal graph\nwithin + cross edges (mode=all)", name="fg_graph_heading", size=6.6, weight="bold")
    box(
        ax,
        0.485,
        0.155,
        0.160,
        0.075,
        "4-head additive GAT\nLeakyReLU → Softmax\nweighted aggregation",
        name="fg_attention_formula",
        face=GREEN_PALE,
        edge=GREEN,
        size=5.2,
    )

    box(
        ax,
        0.652,
        0.245,
        0.050,
        0.540,
        "Output\nprojection\nC′ → C\n+ split",
        name="fg_output_projection",
        face=GREEN_PALE,
        edge=GREEN,
        size=6.6,
        weight="bold",
    )
    arrow(ax, (0.649, 0.515), (0.650, 0.515), name="fg_graph_to_output_projection", color=GREEN, scale=3.5)

    for idx, ((modality, color), y) in enumerate(zip(MODALITIES, ys), start=1):
        arrow(ax, (0.704, y), (0.711, y), name=f"fg_projection_to_updated_{modality}")
        node_row(ax, 0.714, y, color, name=f"fg_updated_{modality}", count=3, spacing=0.0075)
        box(ax, 0.748, y - 0.030, 0.043, 0.060, "Reshape\n8×8×8", name=f"fg_reshape_{modality}", face=PEACH, edge=LINE, size=6.4)
        box(ax, 0.801, y - 0.030, 0.043, 0.060, "Trilinear\nresize", name=f"fg_upsample_{modality}", face=PEACH, edge=LINE, size=6.4)
        box(ax, 0.854, y - 0.030, 0.047, 0.060, "1³ Conv\n+ IN", name=f"fg_reconstruct_{modality}", face=PEACH, edge=LINE, size=6.4)
        arrow(ax, (0.739, y), (0.746, y), name=f"fg_updated_to_reshape_{modality}")
        arrow(ax, (0.793, y), (0.799, y), name=f"fg_reshape_to_up_{modality}")
        arrow(ax, (0.846, y), (0.852, y), name=f"fg_up_to_conv_{modality}")
        operator(ax, 0.920, y, "+", name=f"fg_residual_add_{modality}", radius=0.009)
        arrow(ax, (0.903, y), (0.909, y), name=f"fg_conv_to_add_{modality}")
        raw_marker = Rectangle(
            (0.912, y + 0.032),
            0.016,
            0.016,
            facecolor=color,
            edgecolor=LINE,
            linewidth=0.45,
            zorder=14,
        )
        ax.add_patch(raw_marker)
        gid(raw_marker, f"fg_raw_residual_{modality}_source")
        text(ax, 0.920, y + 0.056, "raw", name=f"fg_raw_residual_{modality}_label", size=4.8, color=MUTED)
        arrow(
            ax,
            (0.920, y + 0.031),
            (0.920, y + 0.011),
            name=f"fg_raw_residual_{modality}",
            color=LINE,
            width=0.55,
            scale=4.5,
        )
        cube(ax, 0.945, y - 0.030, 0.021, 0.060, name=f"fg_output_{modality}", face=color, depth=0.006)
        arrow(ax, (0.931, y), (0.943, y), name=f"fg_add_to_output_{modality}", scale=4.5)
        text(ax, 0.958, y - 0.044, f"Y({modality})", name=f"fg_output_{modality}_label", size=5.5, weight="bold")

    box(
        ax,
        0.210,
        0.020,
        0.580,
        0.085,
        "L3 ×4 · L4 ×2 · L5 ×1 resize\nAuxiliary skip outside FG-GIM: concat(raw, refined) → 1³ Conv + BN + ReLU",
        name="fg_aux_fusion",
        face="white",
        edge=GREEN,
        size=5.5,
        weight="bold",
    )

    text(
        ax,
        0.500,
        0.125,
        "C: concatenate   ·   +: residual add   ·   E_m: modality embedding   ·   b_mn: source–target relation bias",
        name="fg_direct_legend",
        size=5.5,
        color=MUTED,
    )
    return fig


def transformer_block(ax, x: float, y: float, w: float, h: float) -> None:
    box(ax, x, y, w, h, "", name="cg_transformer", face="#F7FAFE", edge=BLUE, radius=0.012)
    text(ax, x + w / 2, y + h - 0.030, "Pre-norm Transformer × 2", name="cg_transformer_title", size=8.0, weight="bold")
    text(ax, x + w - 0.064, y + h - 0.062, "B1", name="cg_transformer_block_1", size=4.6, color=MUTED)
    text(ax, x + w - 0.024, y + h - 0.062, "B2", name="cg_transformer_block_2", size=4.6, color=MUTED)
    rows = ((y + h * 0.63, "LN", "8-head\nMHSA"), (y + h * 0.28, "LN", "MLP\n(GELU)"))
    for i, (cy, left_label, main_label) in enumerate(rows, start=1):
        box(ax, x + 0.025, cy - 0.037, 0.040, 0.074, left_label, name=f"cg_ln_{i}", face=BLUE_PALE, edge=BLUE, size=7.0, weight="bold")
        box(ax, x + 0.085, cy - 0.037, 0.065, 0.074, main_label, name=f"cg_main_{i}", face=PURPLE_PALE if i == 1 else GREEN_PALE, edge=PURPLE if i == 1 else GREEN, size=7.0, weight="bold")
        operator(ax, x + w - 0.026, cy, "+", name=f"cg_transformer_add_{i}", radius=0.011)
        arrow(ax, (x + 0.067, cy), (x + 0.082, cy), name=f"cg_ln_to_main_{i}")
        arrow(ax, (x + 0.152, cy), (x + w - 0.039, cy), name=f"cg_main_to_add_{i}")
        path_arrow(ax, [(x + 0.010, cy), (x + 0.010, cy - 0.060), (x + w - 0.026, cy - 0.060), (x + w - 0.026, cy - 0.013)], name=f"cg_transformer_residual_{i}", width=0.55)
    arrow(ax, (x + w / 2, y + h * 0.47), (x + w / 2, y + h * 0.40), name="cg_attn_to_mlp")


def draw_cg_gfm(
    spec: Optional[ArchitectureSpec] = None,
    *,
    width_mm: float = WIDTH_MM,
    height_mm: float = 95.0,
) -> Figure:
    fig, ax = canvas(height_mm, width_mm)
    title(ax, "b", "Coarse-grained Global Fusion Module (CG-GFM)", name="cg_title")
    ys = (0.745, 0.600, 0.455, 0.310)
    concat = (0.342, 0.525)
    for idx, ((modality, color), y) in enumerate(zip(MODALITIES, ys), start=1):
        text(ax, 0.010, y, f"X̃({modality})", name=f"cg_input_{modality}_label", size=6.8, weight="bold", ha="left")
        cube(ax, 0.055, y - 0.040, 0.035, 0.080, name=f"cg_input_{modality}", face=color, depth=0.010)
        box(ax, 0.120, y - 0.031, 0.060, 0.062, "PatchEmbed\n1×1×1", name=f"cg_patch_{modality}", face=GOLD_PALE, edge=GOLD, size=7.0)
        arrow(ax, (0.102, y), (0.118, y), name=f"cg_input_to_patch_{modality}")
        token_row(ax, 0.200, y, color, name=f"cg_tokens_{modality}", count=6, w=0.009)
        arrow(ax, (0.182, y), (0.198, y), name=f"cg_patch_to_tokens_{modality}")
        text(ax, 0.229, y + 0.032, f"T({modality})  [N × 256]", name=f"cg_tokens_{modality}_label", size=6.2)
        token_row(ax, 0.278, y, "#FFE68D", name=f"cg_pos_{modality}", count=4, w=0.008)
        text(ax, 0.295, y + 0.032, "+ P_m", name=f"cg_pos_{modality}_label", size=7.0, weight="bold")
        arrow(ax, (0.266, y), (0.276, y), name=f"cg_tokens_to_pos_{modality}")
        path_arrow(ax, [(0.316, y), (0.328, y), (0.328, concat[1]), (concat[0] - 0.013, concat[1])], name=f"cg_pos_to_concat_{modality}", width=0.65)
    operator(ax, *concat, "C", name="cg_concat")
    text(ax, 0.490, 0.258, "T = [T(T1) ‖ T(T1ce) ‖ T(T2) ‖ T(FLAIR)] + P\n[4N × 256]", name="cg_concat_formula", size=6.2)
    arrow(ax, (concat[0] + 0.014, concat[1]), (0.398, concat[1]), name="cg_concat_to_transformer")
    transformer_block(ax, 0.400, 0.300, 0.180, 0.475)
    text(ax, 0.490, 0.215, "Global attention across spatial and modality tokens", name="cg_transformer_note", size=7.0, weight="bold")
    box(ax, 0.600, 0.445, 0.050, 0.160, "Split by\nmodality", name="cg_split", face=BLUE_PALE, edge=BLUE, size=7.0)
    arrow(ax, (0.582, 0.525), (0.598, 0.525), name="cg_transformer_to_split")
    for idx, ((modality, color), y) in enumerate(zip(MODALITIES, ys), start=1):
        path_arrow(ax, [(0.652, 0.525), (0.662, 0.525), (0.662, y), (0.675, y)], name=f"cg_split_to_tokens_{modality}", width=0.65)
        token_row(ax, 0.677, y, color, name=f"cg_output_tokens_{modality}", count=6, w=0.0085)
        text(ax, 0.702, y - 0.034, "[N × 256]", name=f"cg_output_tokens_{modality}_shape", size=7.0)
        box(ax, 0.752, y - 0.034, 0.058, 0.068, "Linear E→C\nunpatch", name=f"cg_unpatch_{modality}", face=PEACH, edge=LINE, size=5.6)
        box(ax, 0.830, y - 0.034, 0.050, 0.068, "Fold /\nreshape", name=f"cg_fold_{modality}", face="#FFF8DE", edge=LINE, size=6.0)
        operator(ax, 0.903, y, "+", name=f"cg_residual_add_{modality}", radius=0.011)
        cube(ax, 0.930, y - 0.040, 0.028, 0.080, name=f"cg_output_{modality}", face=color, depth=0.009)
        arrow(ax, (0.736, y), (0.750, y), name=f"cg_tokens_to_unpatch_{modality}")
        arrow(ax, (0.812, y), (0.828, y), name=f"cg_unpatch_to_fold_{modality}")
        arrow(ax, (0.882, y), (0.890, y), name=f"cg_fold_to_add_{modality}")
        arrow(ax, (0.915, y), (0.928, y), name=f"cg_add_to_output_{modality}")
        raw_marker = Rectangle(
            (0.895, y + 0.036),
            0.016,
            0.016,
            facecolor=color,
            edgecolor=LINE,
            linewidth=0.45,
            zorder=14,
        )
        ax.add_patch(raw_marker)
        gid(raw_marker, f"cg_raw_residual_{modality}_source")
        text(ax, 0.903, y + 0.060, "raw", name=f"cg_raw_residual_{modality}_label", size=4.8, color=MUTED)
        arrow(
            ax,
            (0.903, y + 0.035),
            (0.903, y + 0.013),
            name=f"cg_raw_residual_{modality}",
            width=0.55,
            scale=4.5,
        )
        text(ax, 0.947, y - 0.060, f"Xout({modality})", name=f"cg_output_{modality}_label", size=5.8, weight="bold")

    legend_frame(ax, 0.075, 0.055, 0.850, 0.095, name="cg_legend_frame")
    operator(ax, 0.105, 0.102, "C", name="cg_legend_concat", radius=0.010)
    text(ax, 0.122, 0.102, "Concatenate", name="cg_legend_concat_text", size=7.0, ha="left")
    operator(ax, 0.265, 0.102, "+", name="cg_legend_add", radius=0.010)
    text(ax, 0.282, 0.102, "Residual add", name="cg_legend_add_text", size=7.0, ha="left")
    token_row(ax, 0.430, 0.102, "#FFE68D", name="cg_legend_pos", count=1, w=0.012, h=0.022)
    text(ax, 0.452, 0.102, "P_m  positional encoding", name="cg_legend_pos_text", size=7.0, ha="left")
    box(ax, 0.655, 0.078, 0.050, 0.048, "MHSA", name="cg_legend_mhsa", face=BLUE_PALE, edge=BLUE, size=7.0, weight="bold")
    text(ax, 0.716, 0.102, "8-head self-attention", name="cg_legend_mhsa_text", size=7.0, ha="left")
    text(ax, 0.500, 0.182, "Embedding 256  •  Heads 8  •  Blocks 2  •  Patch 1×1×1", name="cg_spec_note", size=5.4, weight="bold", spacing=1.0)
    return fig


def draw_fdfm(
    spec: Optional[ArchitectureSpec] = None,
    *,
    width_mm: float = WIDTH_MM,
    height_mm: float = 92.0,
) -> Figure:
    fig, ax = canvas(height_mm, width_mm)
    title(ax, "c", "Frequency-decoupled Fusion Module (FDFM)", name="fd_title")

    text(ax, 0.018, 0.720, "Deep semantic feature Fᶦ\n[Cᵢ, Hᵢ, Wᵢ, Dᵢ]", name="fd_deep_input_label", size=6.4, weight="bold", ha="left")
    cube(ax, 0.145, 0.665, 0.043, 0.110, name="fd_deep_input", face=GOLD_PALE, depth=0.012)
    box(ax, 0.245, 0.682, 0.080, 0.076, "Replicate pad", name="fd_deep_pad", face=GOLD_PALE, edge=GOLD, size=7.2)
    box(ax, 0.360, 0.682, 0.092, 0.076, "AvgPool 3×3×3\nstride 1", name="fd_deep_pool", face=GOLD_PALE, edge=GOLD, size=7.0)
    text(ax, 0.478, 0.775, "Fᵢ low", name="fd_deep_low_label", size=6.2, weight="bold")
    box(ax, 0.525, 0.682, 0.090, 0.076, "Conv 3×3×3\nCᵢ → Cj", name="fd_semantic_conv", face=GOLD_PALE, edge=GOLD, size=6.6)
    box(ax, 0.650, 0.670, 0.092, 0.100, "Trilinear upsample\nto stage j", name="fd_upsample", face=GOLD_PALE, edge=GOLD, size=7.0)
    box(ax, 0.770, 0.688, 0.050, 0.064, "tanh", name="fd_tanh", face=GREEN_PALE, edge=GREEN, size=7.4, weight="bold")
    text(ax, 0.854, 0.720, "Sᵢ→j semantic gate", name="fd_gate_label", size=6.5, weight="bold", ha="left")
    deep_points = [(0.202, 0.720), (0.243, 0.720), (0.327, 0.720), (0.358, 0.720), (0.454, 0.720), (0.522, 0.720), (0.617, 0.720), (0.648, 0.720), (0.744, 0.720), (0.768, 0.720), (0.822, 0.720), (0.848, 0.720)]
    for i in range(0, len(deep_points), 2):
        arrow(ax, deep_points[i], deep_points[i + 1], name=f"fd_deep_path_{i // 2 + 1}")

    text(ax, 0.018, 0.420, "Shallow detail feature Fʲ\n[Cj, Hj, Wj, Dj]", name="fd_shallow_input_label", size=6.4, weight="bold", ha="left")
    cube(ax, 0.145, 0.335, 0.060, 0.150, name="fd_shallow_input", face=BLUE_PALE, depth=0.013)
    box(ax, 0.245, 0.405, 0.080, 0.076, "Replicate pad", name="fd_shallow_pad", face=BLUE_PALE, edge=BLUE, size=7.2)
    box(ax, 0.360, 0.405, 0.092, 0.076, "AvgPool 3×3×3\nstride 1", name="fd_shallow_pool", face=BLUE_PALE, edge=BLUE, size=7.0)
    text(ax, 0.478, 0.505, "Fj low", name="fd_shallow_low_label", size=6.2, weight="bold")
    operator(ax, 0.535, 0.443, "−", name="fd_subtract", radius=0.013)
    box(ax, 0.585, 0.402, 0.140, 0.082, "Fj high = Fʲ − Fj low", name="fd_high_formula", face=CORAL_PALE, edge=CORAL, size=6.6, weight="bold")
    operator(ax, 0.775, 0.443, "×", name="fd_multiply", radius=0.013)
    operator(ax, 0.845, 0.335, "+", name="fd_output_add", radius=0.013)
    cube(ax, 0.900, 0.275, 0.045, 0.120, name="fd_output", face=BLUE_PALE, depth=0.012)
    text(ax, 0.923, 0.435, "Refined F̃ʲ\n[Cj, Hj, Wj, Dj]", name="fd_output_label", size=5.9, weight="bold")

    arrow(ax, (0.220, 0.443), (0.243, 0.443), name="fd_shallow_to_pad")
    arrow(ax, (0.327, 0.443), (0.358, 0.443), name="fd_pad_to_pool")
    arrow(ax, (0.454, 0.443), (0.520, 0.443), name="fd_pool_to_subtract")
    path_arrow(ax, [(0.220, 0.420), (0.230, 0.420), (0.230, 0.540), (0.535, 0.540), (0.535, 0.458)], name="fd_shallow_raw_to_subtract", width=0.65)
    arrow(ax, (0.549, 0.443), (0.583, 0.443), name="fd_subtract_to_high", color=CORAL)
    arrow(ax, (0.727, 0.443), (0.760, 0.443), name="fd_high_to_multiply", color=CORAL)
    arrow(ax, (0.795, 0.684), (0.775, 0.458), name="fd_gate_to_multiply", color=CORAL, width=0.9)
    path_arrow(ax, [(0.788, 0.443), (0.825, 0.443), (0.825, 0.335), (0.830, 0.335)], name="fd_product_to_add", color=LINE, width=0.8)
    path_arrow(ax, [(0.220, 0.410), (0.230, 0.410), (0.230, 0.335), (0.830, 0.335)], name="fd_shallow_residual", width=0.65)
    arrow(ax, (0.860, 0.335), (0.898, 0.335), name="fd_add_to_output")
    text(ax, 0.600, 0.225, "F̃ʲ = Fʲ + Fj high × Sᵢ→j", name="fd_output_formula", size=7.0, weight="bold")
    box(ax, 0.320, 0.125, 0.360, 0.060, "Applied after decoder fusion:  P = {(0,3), (1,4), (2,5)}", name="fd_mapping_note", face="white", edge=CORAL, size=7.2)

    legend_frame(ax, 0.070, 0.025, 0.860, 0.070, name="fd_legend_frame")
    operator(ax, 0.100, 0.060, "−", name="fd_legend_subtract", radius=0.010)
    text(ax, 0.118, 0.060, "Element-wise subtract", name="fd_legend_subtract_text", size=7.0, ha="left")
    operator(ax, 0.330, 0.060, "×", name="fd_legend_multiply", radius=0.010)
    text(ax, 0.348, 0.060, "Element-wise multiply", name="fd_legend_multiply_text", size=7.0, ha="left")
    operator(ax, 0.560, 0.060, "+", name="fd_legend_add", radius=0.010)
    text(ax, 0.578, 0.060, "Residual add", name="fd_legend_add_text", size=7.0, ha="left")
    box(ax, 0.710, 0.040, 0.027, 0.040, "", name="fd_legend_low", face=BLUE_PALE, edge=BLUE)
    text(ax, 0.747, 0.060, "Low frequency", name="fd_legend_low_text", size=7.0, ha="left")
    box(ax, 0.842, 0.040, 0.027, 0.040, "", name="fd_legend_high", face=CORAL_PALE, edge=CORAL)
    text(ax, 0.879, 0.060, "High frequency", name="fd_legend_high_text", size=7.0, ha="left")
    return fig


def _rename_figure_gids(
    fig: Figure,
    source_prefix: str,
    target_prefix: str,
    *,
    exact: Optional[dict[str, str]] = None,
) -> None:
    replacements = exact or {}
    seen: set[str] = set()
    for artist in fig.findobj():
        current = artist.get_gid() if hasattr(artist, "get_gid") else None
        if not current:
            continue
        if current in replacements:
            updated = replacements[current]
        elif current.startswith(source_prefix):
            updated = target_prefix + current[len(source_prefix) :]
        else:
            updated = current
        if updated in seen:
            raise ValueError(f"duplicate semantic ID after rename: {updated}")
        artist.set_gid(updated)
        seen.add(updated)


def _set_text_by_gid(fig: Figure, gid_value: str, value: str) -> None:
    for artist in fig.findobj():
        if hasattr(artist, "get_gid") and artist.get_gid() == gid_value and hasattr(artist, "set_text"):
            artist.set_text(value)
            return
    raise ValueError(f"text artist not found: {gid_value}")


def _set_font_size_by_gid(fig: Figure, gid_value: str, size: float) -> None:
    for artist in fig.findobj():
        if hasattr(artist, "get_gid") and artist.get_gid() == gid_value and hasattr(artist, "set_fontsize"):
            artist.set_fontsize(size)
            return
    raise ValueError(f"text artist not found: {gid_value}")


def _enforce_minimum_text_size(fig: Figure, minimum: float = 5.0) -> None:
    for artist in fig.findobj():
        getter = getattr(artist, "get_fontsize", None)
        setter = getattr(artist, "set_fontsize", None)
        if getter is not None and setter is not None and float(getter()) < minimum:
            setter(minimum)


def draw_fg_gim_nature(spec: ArchitectureSpec) -> Figure:
    fig = draw_fg_gim(spec, width_mm=FIGURE_WIDTH_MM, height_mm=MODULE_HEIGHT_MM)
    _set_text_by_gid(
        fig,
        "fg_attention_formula_label",
        f"{spec.fg_gim_num_heads}-head additive GAT\nLeakyReLU → neighbourhood Softmax\nweighted aggregation",
    )
    _set_text_by_gid(
        fig,
        "fg_pool_label",
        f"Adaptive\nAvgPool\n{spec.fg_pool_label}",
    )
    _rename_figure_gids(
        fig,
        "fg_",
        "fgs_",
        exact={
            "fg_input_projection_box": "fgs_input_projection",
            "fg_output_projection_box": "fgs_output_projection",
            "fg_aux_fusion_box": "fgs_aux_fusion",
        },
    )
    return fig


def draw_cg_gfm_nature(spec: ArchitectureSpec) -> Figure:
    fig = draw_cg_gfm(spec, width_mm=FIGURE_WIDTH_MM, height_mm=MODULE_HEIGHT_MM)
    _set_text_by_gid(
        fig,
        "cg_spec_note",
        (
            f"Embedding {spec.cg_gfm_embed_dim}  •  Heads {spec.cg_gfm_num_heads}  •  "
            f"Blocks {spec.cg_gfm_num_layers}  •  Patch {spec.cg_patch_label}\n"
            f"Interpolated position grid {spec.cg_pos_grid_label}  •  modality concat follows CG-GFM"
        ),
    )
    _rename_figure_gids(
        fig,
        "cg_",
        "cgs_",
        exact={
            "cg_pos_T1_label": "cgs_positional_encoding",
        },
    )
    return fig


def draw_fdfm_nature(spec: ArchitectureSpec) -> Figure:
    fig = draw_fdfm(spec, width_mm=FIGURE_WIDTH_MM, height_mm=FDFM_HEIGHT_MM)
    _set_text_by_gid(
        fig,
        "fd_mapping_note_label",
        "After decoder fusion:  " + "  ·  ".join(spec.fdfm_mapping_labels),
    )
    _rename_figure_gids(
        fig,
        "fd_",
        "fds_",
        exact={
            "fd_mapping_note_box": "fds_mapping_note",
        },
    )
    return fig


def draw_fg_gim_nature_v2(spec: ArchitectureSpec) -> Figure:
    """Clean the dense FG-GIM labels without changing its vector topology."""

    fig = draw_fg_gim_nature(spec)
    _set_font_size_by_gid(fig, "fgs_graph_heading", 5.8)
    _set_font_size_by_gid(fig, "fgs_attention_formula_label", 4.6)
    _set_text_by_gid(
        fig,
        "fgs_attention_formula_label",
        f"{spec.fg_gim_num_heads}-head additive GAT\nLeakyReLU → local Softmax\nweighted aggregation",
    )
    _set_font_size_by_gid(fig, "fgs_output_projection_label", 5.0)
    _set_text_by_gid(fig, "fgs_output_projection_label", "Output proj.\nC′ → C\n+ split")
    _set_font_size_by_gid(fig, "fgs_direct_legend", 5.0)
    _set_font_size_by_gid(fig, "fgs_title", 7.0)
    _enforce_minimum_text_size(fig)
    return fig


def draw_cg_gfm_nature_v2(spec: ArchitectureSpec) -> Figure:
    """Reduce token-label crowding in the CG-GFM vector schematic."""

    fig = draw_cg_gfm_nature(spec)
    for modality in ("T1", "T1ce", "T2", "FLAIR"):
        _set_font_size_by_gid(fig, f"cgs_patch_{modality}_label", 5.6)
        _set_font_size_by_gid(fig, f"cgs_tokens_{modality}_label", 5.0)
        _set_font_size_by_gid(fig, f"cgs_output_{modality}_label", 5.0)
    _set_font_size_by_gid(fig, "cgs_positional_encoding", 5.6)
    for modality in ("T1ce", "T2", "FLAIR"):
        _set_font_size_by_gid(fig, f"cgs_pos_{modality}_label", 5.6)
    _set_font_size_by_gid(fig, "cgs_transformer_note", 5.8)
    _set_text_by_gid(fig, "cgs_transformer_note", "Global cross-modal self-attention")
    _set_font_size_by_gid(fig, "cgs_concat_formula", 5.6)
    _set_font_size_by_gid(fig, "cgs_spec_note", 5.0)
    _set_font_size_by_gid(fig, "cgs_title", 7.0)
    _enforce_minimum_text_size(fig)
    return fig


def draw_fdfm_nature_v2(spec: ArchitectureSpec) -> Figure:
    """Return the already-spacious FDFM panel under the v2 export contract."""

    fig = draw_fdfm_nature(spec)
    _set_font_size_by_gid(fig, "fds_title", 7.0)
    _enforce_minimum_text_size(fig)
    return fig


def draw_fg_gim_simple() -> Figure:
    fig, ax = canvas(78.0)
    panel_background(ax, ENCODER_PANEL, name="fgs_panel_background")
    title(ax, "a", "Fine-grained Graph Interaction Module (FG-GIM)", name="fgs_title")
    ys = (0.690, 0.565, 0.440, 0.315)
    text(ax, 0.030, 0.790, "Modality features", name="fgs_input_heading", size=7.4, weight="bold", ha="left")
    text(ax, 0.030, 0.748, "C × D × H × W", name="fgs_input_shape", size=7.0, color=MUTED, ha="left")
    text(ax, 0.982, 0.790, "Four refined features", name="fgs_output_heading", size=7.4, weight="bold", ha="right")
    for modality, color in MODALITIES:
        y = ys[[m[0] for m in MODALITIES].index(modality)]
        text(ax, 0.022, y, modality, name=f"fgs_input_{modality}_label", size=7.2, weight="bold", ha="left")
        cube(ax, 0.070, y - 0.032, 0.032, 0.064, name=f"fgs_input_{modality}", face=color, depth=0.008)
        arrow(ax, (0.112, y), (0.168, y), name=f"fgs_input_to_pool_{modality}", color=color, width=0.75)
        cube(ax, 0.945, y - 0.032, 0.026, 0.064, name=f"fgs_output_{modality}", face=color, depth=0.007)

    box(
        ax,
        0.170,
        0.275,
        0.135,
        0.455,
        "Adaptive AvgPool\nto 8 × 8 × 8\n+ shared projection",
        name="fgs_pool_project",
        face=BLUE_PALE,
        edge=BLUE,
        size=7.2,
        weight="normal",
    )
    arrow(ax, (0.307, 0.505), (0.365, 0.505), name="fgs_pool_to_graph", color=GREEN, width=0.95)
    graph(ax, 0.370, 0.300, 0.185, 0.410, name="fgs_graph", show_local_label=False)
    text(ax, 0.462, 0.755, "Cross-modal local graph", name="fgs_graph_heading", size=7.6, weight="bold")
    text(
        ax,
        0.462,
        0.250,
        "local 3 × 3 × 3 neighbourhood  ·  modality/relation encoding",
        name="fgs_graph_note",
        size=7.0,
        color=MUTED,
    )
    arrow(ax, (0.558, 0.505), (0.615, 0.505), name="fgs_graph_to_attention", color=GREEN, width=0.95)
    box(
        ax,
        0.620,
        0.385,
        0.125,
        0.240,
        "4-head\ngraph attention",
        name="fgs_attention",
        face=GREEN_PALE,
        edge=GREEN,
        size=7.5,
        weight="normal",
    )
    arrow(ax, (0.747, 0.505), (0.785, 0.505), name="fgs_attention_to_reconstruct", color=GREEN, width=0.95)
    box(
        ax,
        0.790,
        0.385,
        0.100,
        0.240,
        "Split ×4\nreshape\nupsample\n1³ Conv + IN",
        name="fgs_reconstruct",
        face=PEACH,
        edge=LINE,
        size=6.4,
        weight="normal",
    )
    operator(ax, 0.915, 0.505, "+", name="fgs_residual_add", radius=0.014)
    text(ax, 0.915, 0.650, "×4", name="fgs_residual_note", size=6.4, color=MUTED)
    arrow(ax, (0.892, 0.505), (0.899, 0.505), name="fgs_reconstruct_to_add")
    for modality, _ in MODALITIES:
        y = ys[[m[0] for m in MODALITIES].index(modality)]
        arrow(ax, (0.929, 0.505), (0.943, y), name=f"fgs_add_to_output_{modality}", width=0.65)
    path_arrow(
        ax,
        [(0.105, 0.275), (0.125, 0.275), (0.125, 0.185), (0.915, 0.185), (0.915, 0.490)],
        name="fgs_residual_path",
        color=LINE,
        width=0.65,
    )
    box(
        ax,
        0.300,
        0.045,
        0.400,
        0.068,
        "L3–L5 · configured auxiliary fusion: concat(raw, refined) → 1³ Conv–BN–ReLU",
        name="fgs_location",
        face="white",
        edge=GREEN,
        size=7.0,
    )
    return fig


def draw_cg_gfm_simple() -> Figure:
    fig, ax = canvas(76.0)
    panel_background(ax, ENCODER_PANEL, name="cgs_panel_background")
    title(ax, "b", "Coarse-grained Global Fusion Module (CG-GFM)", name="cgs_title")
    ys = (0.675, 0.555, 0.435, 0.315)
    text(ax, 0.030, 0.775, "Bottleneck modalities", name="cgs_input_heading", size=7.4, weight="bold", ha="left")
    text(ax, 0.982, 0.775, "Four globally refined features", name="cgs_output_heading", size=7.4, weight="bold", ha="right")
    for modality, color in MODALITIES:
        y = ys[[m[0] for m in MODALITIES].index(modality)]
        text(ax, 0.022, y, modality, name=f"cgs_input_{modality}_label", size=7.2, weight="bold", ha="left")
        cube(ax, 0.070, y - 0.030, 0.030, 0.060, name=f"cgs_input_{modality}", face=color, depth=0.008)
        arrow(ax, (0.110, y), (0.155, y), name=f"cgs_input_to_patch_{modality}", color=color, width=0.70)
        cube(ax, 0.935, y - 0.030, 0.028, 0.060, name=f"cgs_output_{modality}", face=color, depth=0.007)
    box(
        ax,
        0.160,
        0.285,
        0.125,
        0.420,
        "Per-modality ×4\n1 × 1 × 1\npatch embedding",
        name="cgs_patch_embed",
        face=GOLD_PALE,
        edge=GOLD,
        size=7.4,
        weight="normal",
    )
    arrow(ax, (0.287, 0.495), (0.325, 0.495), name="cgs_patch_to_tokens", color=GOLD, width=0.95)
    token_colors = [color for _, color in MODALITIES for _ in range(2)]
    for idx, color in enumerate(token_colors):
        rect = Rectangle((0.330 + idx * 0.0105, 0.477), 0.0085, 0.036, facecolor=color, edgecolor="white", linewidth=0.35, zorder=14)
        ax.add_patch(rect)
        gid(rect, f"cgs_token_{idx + 1}")
    text(ax, 0.367, 0.548, "Concatenate", name="cgs_tokens_label", size=7.1, weight="bold")
    text(ax, 0.367, 0.442, "[4N × 256]", name="cgs_tokens_shape", size=7.0, color=MUTED)
    operator(ax, 0.435, 0.495, "+", name="cgs_positional_add", radius=0.012)
    box(
        ax,
        0.414,
        0.555,
        0.070,
        0.060,
        "Positional\nencoding P",
        name="cgs_positional_encoding",
        face=GOLD_PALE,
        edge=GOLD,
        size=7.0,
    )
    arrow(ax, (0.414, 0.495), (0.421, 0.495), name="cgs_tokens_to_positional_add", color=GOLD, width=0.85)
    arrow(ax, (0.449, 0.495), (0.495, 0.495), name="cgs_positional_to_transformer", color=GOLD, width=0.95)
    arrow(ax, (0.449, 0.553), (0.440, 0.510), name="cgs_positional_box_to_add", color=GOLD, width=0.70)
    box(
        ax,
        0.500,
        0.330,
        0.170,
        0.330,
        "Transformer ×2\n\n8-head global attention",
        name="cgs_transformer",
        face=GOLD_PALE,
        edge=GOLD,
        size=7.5,
        weight="normal",
    )
    arrow(ax, (0.672, 0.495), (0.720, 0.495), name="cgs_transformer_to_split", color=GOLD, width=0.95)
    box(
        ax,
        0.725,
        0.375,
        0.110,
        0.240,
        "Split ×4\nlinear unpatch\n+ fold",
        name="cgs_split_reshape",
        face=BLUE_PALE,
        edge=BLUE,
        size=7.3,
        weight="normal",
    )
    operator(ax, 0.865, 0.495, "+", name="cgs_residual_add", radius=0.014)
    text(ax, 0.865, 0.650, "×4", name="cgs_residual_note", size=6.4, color=MUTED)
    arrow(ax, (0.837, 0.495), (0.849, 0.495), name="cgs_split_to_add")
    for modality, _ in MODALITIES:
        y = ys[[m[0] for m in MODALITIES].index(modality)]
        arrow(ax, (0.879, 0.495), (0.933, y), name=f"cgs_add_to_output_{modality}", width=0.65)
    path_arrow(
        ax,
        [(0.105, 0.285), (0.125, 0.285), (0.125, 0.195), (0.865, 0.195), (0.865, 0.480)],
        name="cgs_residual_path",
        color=LINE,
        width=0.65,
    )
    box(
        ax,
        0.300,
        0.100,
        0.400,
        0.068,
        "L6 · outputs remain four modalities; channel concatenation occurs after CG-GFM",
        name="cgs_location",
        face="white",
        edge=GOLD,
        size=7.0,
    )
    return fig


def draw_fdfm_simple() -> Figure:
    fig, ax = canvas(78.0)
    panel_background(ax, DECODER_PANEL, name="fds_panel_background")
    title(ax, "c", "Frequency-decoupled Fusion Module (FDFM)", name="fds_title")
    deep_y, shallow_y, fusion_y = 0.680, 0.365, 0.525
    text(ax, 0.140, 0.770, "Deep semantics", name="fds_deep_label", size=7.4, weight="bold")
    cube(ax, 0.120, deep_y - 0.045, 0.040, 0.090, name="fds_deep_input", face=GOLD_PALE, depth=0.010)
    arrow(ax, (0.172, deep_y), (0.230, deep_y), name="fds_deep_to_low", color=GOLD, width=0.95)
    box(
        ax,
        0.225,
        deep_y - 0.055,
        0.125,
        0.110,
        "Replicate pad\nAvgPool 3 × 3 × 3",
        name="fds_low_semantics",
        face=GOLD_PALE,
        edge=GOLD,
        size=6.5,
        weight="normal",
    )
    arrow(ax, (0.352, deep_y), (0.395, deep_y), name="fds_low_to_gate", color=GOLD, width=0.95)
    box(
        ax,
        0.400,
        deep_y - 0.055,
        0.170,
        0.110,
        "3 × 3 × 3 Conv → upsample\n→ tanh semantic gate",
        name="fds_semantic_gate",
        face=GREEN_PALE,
        edge=GREEN,
        size=7.2,
        weight="normal",
    )

    text(ax, 0.145, 0.465, "Shallow detail", name="fds_shallow_label", size=7.4, weight="bold")
    cube(ax, 0.120, shallow_y - 0.055, 0.050, 0.110, name="fds_shallow_input", face=BLUE_PALE, depth=0.010)
    arrow(ax, (0.182, shallow_y), (0.455, shallow_y), name="fds_shallow_to_subtract", color=CORAL, width=0.90)
    box(
        ax,
        0.265,
        0.205,
        0.125,
        0.100,
        "Replicate pad\nAvgPool 3 × 3 × 3",
        name="fds_shallow_lowpass",
        face=BLUE_PALE,
        edge=BLUE,
        size=6.5,
        weight="normal",
    )
    path_arrow(
        ax,
        [(0.205, shallow_y), (0.215, shallow_y), (0.215, 0.255), (0.263, 0.255)],
        name="fds_shallow_to_lowpass",
        color=BLUE,
        width=0.70,
    )
    operator(ax, 0.475, shallow_y, "−", name="fds_highpass_subtract", radius=0.014)
    arrow(ax, (0.392, 0.255), (0.467, shallow_y - 0.012), name="fds_lowpass_to_subtract", color=BLUE, width=0.80)
    text(ax, 0.550, 0.315, "High-frequency = shallow − low-pass", name="fds_high_formula", size=7.0, color=CORAL)
    operator(ax, 0.690, fusion_y, "×", name="fds_multiply", radius=0.015)
    arrow(ax, (0.572, deep_y), (0.675, fusion_y + 0.010), name="fds_gate_to_multiply", color=GREEN, width=0.95)
    arrow(ax, (0.490, shallow_y), (0.675, fusion_y - 0.010), name="fds_high_to_multiply", color=CORAL, width=0.95)
    operator(ax, 0.790, fusion_y, "+", name="fds_residual_add", radius=0.015)
    arrow(ax, (0.706, fusion_y), (0.774, fusion_y), name="fds_product_to_add", color=CORAL, width=0.95)
    path_arrow(
        ax,
        [(0.180, shallow_y - 0.045), (0.195, shallow_y - 0.045), (0.195, 0.135), (0.790, 0.135), (0.790, fusion_y - 0.016)],
        name="fds_residual_path",
        color=LINE,
        width=0.70,
    )
    arrow(ax, (0.806, fusion_y), (0.875, fusion_y), name="fds_add_to_output", width=0.95)
    cube(ax, 0.880, fusion_y - 0.065, 0.055, 0.130, name="fds_output", face=BLUE_PALE, depth=0.011)
    text(ax, 0.910, 0.730, "Refined shallow feature", name="fds_output_label", size=7.4, weight="bold")
    box(
        ax,
        0.320,
        0.045,
        0.360,
        0.068,
        "After decoder fusion · D0→D3  ·  D1→D4  ·  D2→D5",
        name="fds_location",
        face="white",
        edge=CORAL,
        size=6.8,
    )
    return fig


def compact_transformer(ax, x: float, y: float, w: float, h: float, *, name: str) -> None:
    frame = Rectangle((x, y), w, h, facecolor="#FAF7FC", edgecolor=LINE, linewidth=0.95, zorder=5)
    ax.add_patch(frame)
    gid(frame, f"{name}_frame")
    text(ax, x + 0.010, y + h - 0.010, "Transformer", name=f"{name}_title", size=7.3, weight="bold", ha="left", va="top")
    text(ax, x + w - 0.010, y + h - 0.010, "×2", name=f"{name}_repeat", size=7.3, weight="bold", ha="right", va="top")
    rows = ((0.61, "MHSA", PURPLE_PALE), (0.25, "MLP", GREEN_PALE))
    for idx, (rel_y, central, face) in enumerate(rows, start=1):
        cy = y + h * rel_y
        box(ax, x + 0.014, cy - 0.018, 0.034, 0.036, "LN", name=f"{name}_ln_{idx}", face=BLUE_PALE, size=6.8, weight="bold")
        box(ax, x + 0.064, cy - 0.018, 0.060, 0.036, central, name=f"{name}_{central.lower()}", face=face, size=6.8, weight="bold")
        operator(ax, x + w - 0.021, cy, "+", name=f"{name}_add_{idx}", radius=0.0065)
        arrow(ax, (x + 0.050, cy), (x + 0.062, cy), name=f"{name}_ln_to_main_{idx}", width=0.7, scale=4.8)
        arrow(ax, (x + 0.126, cy), (x + w - 0.029, cy), name=f"{name}_main_to_add_{idx}", width=0.7, scale=4.8)
        path_arrow(
            ax,
            [(x + 0.008, cy), (x + 0.008, cy - 0.027), (x + w - 0.021, cy - 0.027), (x + w - 0.021, cy - 0.008)],
            name=f"{name}_residual_{idx}",
            width=0.5,
        )


def draw_modules_composite() -> Figure:
    """MIA/PR-style editable Figure 3 assembly with a public legend."""
    fig, ax = canvas(135.0)

    panels = (
        (0.705, 0.280, "a", "FG-GIM", "L3–L5 · auxiliary fusion enabled", ENCODER_PANEL),
        (0.405, 0.280, "b", "CG-GFM", "L6 · concat after module", ENCODER_PANEL),
        (0.105, 0.280, "c", "FDFM", "after decoder fusion · D0→D3  ·  D1→D4  ·  D2→D5", DECODER_PANEL),
    )
    for y, h, panel, heading, location, face in panels:
        frame = Rectangle((0.018, y), 0.964, h, facecolor=face, edgecolor=PANEL_EDGE, linewidth=0.85, zorder=1)
        ax.add_patch(frame)
        gid(frame, f"composite_panel_{panel}_frame")
        text(
            ax,
            0.030,
            y + h - 0.012,
            f"({panel}) {heading}",
            name=f"composite_panel_{panel}_title",
            size=8.8,
            weight="bold",
            ha="left",
            va="top",
        )
        text(
            ax,
            0.968,
            y + h - 0.013,
            location,
            name=f"composite_panel_{panel}_location",
            size=7.0,
            ha="right",
            va="top",
        )

    # (a) Fine-grained graph interaction.
    y0 = 0.705
    feature_stack(ax, 0.050, y0 + 0.080, 0.038, 0.078, name="cmp_fg_input", label="in")
    box(ax, 0.145, y0 + 0.078, 0.115, 0.105, "Adaptive Pool\n8 × 8 × 8", name="cmp_fg_pool", face=BLUE_PALE, size=7.1)
    arrow(ax, (0.105, y0 + 0.130), (0.142, y0 + 0.130), name="cmp_fg_input_to_pool")
    compact_graph(ax, 0.310, y0 + 0.062, 0.120, 0.142, name="cmp_fg_graph")
    text(ax, 0.370, y0 + 0.216, "Sparse graph", name="cmp_fg_graph_label", size=7.0, weight="bold")
    arrow(ax, (0.263, y0 + 0.130), (0.307, y0 + 0.130), name="cmp_fg_pool_to_graph")
    box(ax, 0.480, y0 + 0.083, 0.100, 0.095, "GAT\n4 heads", name="cmp_fg_gat", face=GREEN_PALE, size=7.2, weight="bold")
    arrow(ax, (0.433, y0 + 0.130), (0.477, y0 + 0.130), name="cmp_fg_graph_to_gat")
    box(ax, 0.630, y0 + 0.083, 0.112, 0.095, "Split ×4 · upsample\n1³ Conv + IN", name="cmp_fg_reconstruct", face=PEACH, size=6.8)
    arrow(ax, (0.583, y0 + 0.130), (0.627, y0 + 0.130), name="cmp_fg_gat_to_reconstruct")
    operator(ax, 0.790, y0 + 0.130, "+", name="cmp_fg_add", radius=0.010)
    text(ax, 0.790, y0 + 0.183, "×4", name="cmp_fg_add_note", size=6.3, color=MUTED)
    arrow(ax, (0.745, y0 + 0.130), (0.778, y0 + 0.130), name="cmp_fg_reconstruct_to_add")
    feature_stack(ax, 0.892, y0 + 0.080, 0.038, 0.078, name="cmp_fg_output", label="out")
    arrow(ax, (0.802, y0 + 0.130), (0.889, y0 + 0.130), name="cmp_fg_add_to_output")
    path_arrow(
        ax,
        [(0.098, y0 + 0.075), (0.118, y0 + 0.075), (0.118, y0 + 0.035), (0.790, y0 + 0.035), (0.790, y0 + 0.116)],
        name="cmp_fg_residual",
        width=0.65,
    )

    # (b) Coarse-grained global fusion with explicit Transformer internals.
    y0 = 0.405
    feature_stack(ax, 0.050, y0 + 0.080, 0.038, 0.078, name="cmp_cg_input", label="in")
    box(ax, 0.140, y0 + 0.078, 0.108, 0.105, "Patch Embed ×4\n1 × 1 × 1", name="cmp_cg_patch", face=GOLD_PALE, size=7.1)
    arrow(ax, (0.105, y0 + 0.130), (0.137, y0 + 0.130), name="cmp_cg_input_to_patch")
    token_matrix(ax, 0.292, y0 + 0.106, name="cmp_cg_tokens")
    text(ax, 0.321, y0 + 0.080, "4N × 256", name="cmp_cg_token_shape", size=7.0)
    arrow(ax, (0.251, y0 + 0.130), (0.289, y0 + 0.130), name="cmp_cg_patch_to_tokens")
    operator(ax, 0.405, y0 + 0.130, "+", name="cmp_cg_pos_add", radius=0.009)
    box(ax, 0.370, y0 + 0.190, 0.070, 0.038, "Position P", name="cmp_cg_position", face=GOLD_PALE, size=6.9)
    arrow(ax, (0.355, y0 + 0.130), (0.394, y0 + 0.130), name="cmp_cg_tokens_to_pos_add")
    arrow(ax, (0.405, y0 + 0.188), (0.405, y0 + 0.143), name="cmp_cg_position_to_add", color=GOLD, width=0.7)
    compact_transformer(ax, 0.468, y0 + 0.057, 0.205, 0.150, name="cmp_cg_transformer")
    arrow(ax, (0.416, y0 + 0.130), (0.465, y0 + 0.130), name="cmp_cg_pos_to_transformer")
    box(ax, 0.720, y0 + 0.083, 0.090, 0.095, "Split ×4\nUnpatch + fold", name="cmp_cg_split", face=BLUE_PALE, size=6.8)
    arrow(ax, (0.676, y0 + 0.130), (0.717, y0 + 0.130), name="cmp_cg_transformer_to_split")
    operator(ax, 0.846, y0 + 0.130, "+", name="cmp_cg_add", radius=0.010)
    text(ax, 0.846, y0 + 0.183, "×4", name="cmp_cg_add_note", size=6.3, color=MUTED)
    arrow(ax, (0.813, y0 + 0.130), (0.834, y0 + 0.130), name="cmp_cg_split_to_add")
    feature_stack(ax, 0.906, y0 + 0.080, 0.034, 0.078, name="cmp_cg_output", label="out")
    arrow(ax, (0.858, y0 + 0.130), (0.903, y0 + 0.130), name="cmp_cg_add_to_output")
    path_arrow(
        ax,
        [(0.098, y0 + 0.075), (0.118, y0 + 0.075), (0.118, y0 + 0.035), (0.846, y0 + 0.035), (0.846, y0 + 0.116)],
        name="cmp_cg_residual",
        width=0.65,
    )

    # (c) Frequency-decoupled fusion: compact labels and explicit operators.
    y0 = 0.105
    cube(ax, 0.056, y0 + 0.151, 0.040, 0.070, name="cmp_fd_fi", face=GOLD_PALE, depth=0.006)
    variable_label(ax, 0.076, y0 + 0.232, "i", name="cmp_fd_fi_label", size=7.4)
    cube(ax, 0.052, y0 + 0.050, 0.048, 0.080, name="cmp_fd_fj", face=BLUE_PALE, depth=0.006)
    variable_label(ax, 0.076, y0 + 0.040, "j", name="cmp_fd_fj_label", size=7.4, va="top")
    box(ax, 0.150, y0 + 0.161, 0.075, 0.055, "LP", name="cmp_fd_deep_lp", face=GOLD_PALE, size=7.2, weight="bold")
    arrow(ax, (0.103, y0 + 0.186), (0.147, y0 + 0.188), name="cmp_fd_fi_to_lp", color=GOLD)
    box(ax, 0.275, y0 + 0.161, 0.080, 0.055, "Conv", name="cmp_fd_conv", face=GOLD_PALE, size=7.2, weight="bold")
    arrow(ax, (0.228, y0 + 0.188), (0.272, y0 + 0.188), name="cmp_fd_lp_to_conv", color=GOLD)
    box(ax, 0.405, y0 + 0.161, 0.075, 0.055, "tanh", name="cmp_fd_tanh", face=GREEN_PALE, size=7.2, weight="bold")
    arrow(ax, (0.358, y0 + 0.188), (0.402, y0 + 0.188), name="cmp_fd_conv_to_tanh", color=GREEN)
    box(ax, 0.165, y0 + 0.060, 0.075, 0.055, "LP", name="cmp_fd_shallow_lp", face=BLUE_PALE, size=7.2, weight="bold")
    arrow(ax, (0.107, y0 + 0.090), (0.162, y0 + 0.088), name="cmp_fd_fj_to_lp", color=BLUE)
    operator(ax, 0.315, y0 + 0.105, "−", name="cmp_fd_subtract", radius=0.010)
    arrow(ax, (0.103, y0 + 0.105), (0.303, y0 + 0.105), name="cmp_fd_fj_to_subtract")
    arrow(ax, (0.243, y0 + 0.088), (0.304, y0 + 0.098), name="cmp_fd_lp_to_subtract", color=BLUE)
    box(ax, 0.375, y0 + 0.077, 0.095, 0.055, "F_high", name="cmp_fd_high", face=CORAL_PALE, size=7.1, weight="bold")
    arrow(ax, (0.327, y0 + 0.105), (0.372, y0 + 0.105), name="cmp_fd_subtract_to_high", color=CORAL)
    operator(ax, 0.620, y0 + 0.145, "×", name="cmp_fd_multiply", radius=0.011)
    arrow(ax, (0.483, y0 + 0.188), (0.607, y0 + 0.151), name="cmp_fd_gate_to_multiply", color=GREEN)
    arrow(ax, (0.473, y0 + 0.105), (0.607, y0 + 0.138), name="cmp_fd_high_to_multiply", color=CORAL)
    operator(ax, 0.755, y0 + 0.145, "+", name="cmp_fd_add", radius=0.011)
    arrow(ax, (0.633, y0 + 0.145), (0.742, y0 + 0.145), name="cmp_fd_product_to_add")
    path_arrow(
        ax,
        [(0.105, y0 + 0.060), (0.125, y0 + 0.060), (0.125, y0 + 0.025), (0.755, y0 + 0.025), (0.755, y0 + 0.130)],
        name="cmp_fd_residual",
        width=0.65,
    )
    arrow(ax, (0.768, y0 + 0.145), (0.855, y0 + 0.145), name="cmp_fd_add_to_output")
    cube(ax, 0.862, y0 + 0.095, 0.055, 0.100, name="cmp_fd_output", face=BLUE_PALE, depth=0.008)
    variable_label(ax, 0.889, y0 + 0.075, "out", name="cmp_fd_output_label", size=7.4, va="top")

    # (d) Shared operation legend, matching the public-legend convention in MIA/PR figures.
    legend = Rectangle((0.018, 0.015), 0.964, 0.075, facecolor="white", edgecolor=LINE, linewidth=0.95, zorder=1)
    ax.add_patch(legend)
    gid(legend, "composite_legend_frame")
    text(ax, 0.030, 0.083, "(d) Legend", name="composite_legend_title", size=8.2, weight="bold", ha="left", va="top")
    feature_stack(ax, 0.115, 0.030, 0.017, 0.024, name="legend_feature_stack", dx=0.003, dy=0.003, depth=0.002)
    text(ax, 0.150, 0.045, "Feature stack", name="legend_feature_text", size=7.0, ha="left")
    operator(ax, 0.280, 0.045, "C", name="legend_concat", radius=0.006)
    text(ax, 0.294, 0.045, "Concatenate", name="legend_concat_text", size=7.0, ha="left")
    operator(ax, 0.420, 0.045, "+", name="legend_add", radius=0.006)
    text(ax, 0.434, 0.045, "Add", name="legend_add_text", size=7.0, ha="left")
    operator(ax, 0.500, 0.045, "−", name="legend_subtract", radius=0.006)
    text(ax, 0.514, 0.045, "Subtract", name="legend_subtract_text", size=7.0, ha="left")
    operator(ax, 0.605, 0.045, "×", name="legend_multiply", radius=0.006)
    text(ax, 0.619, 0.045, "Multiply", name="legend_multiply_text", size=7.0, ha="left")
    arrow(ax, (0.705, 0.045), (0.755, 0.045), name="legend_main_flow", width=0.8)
    text(ax, 0.765, 0.045, "Main flow", name="legend_main_flow_text", size=7.0, ha="left")
    path_arrow(ax, [(0.850, 0.035), (0.892, 0.035), (0.892, 0.055), (0.912, 0.055)], name="legend_residual", width=0.6)
    text(ax, 0.922, 0.045, "Residual", name="legend_residual_text", size=7.0, ha="left")
    return fig


def flatten_rgb(path: Path) -> None:
    with Image.open(path) as source:
        if source.mode == "RGB":
            return
        background = Image.new("RGB", source.size, "white")
        if "A" in source.getbands():
            background.paste(source, mask=source.getchannel("A"))
        else:
            background.paste(source.convert("RGB"))
        kwargs = {"compression": "tiff_lzw", "dpi": source.info.get("dpi", (600, 600))} if path.suffix.lower() in {".tif", ".tiff"} else {"dpi": source.info.get("dpi", (300, 300))}
        background.save(path, **kwargs)


def export(fig: Figure, output_dir: Path, stem: str, dpi: int = 600) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    svg = output_dir / f"{stem}.svg"
    pdf = output_dir / f"{stem}.pdf"
    png = output_dir / f"{stem}.png"
    tiff = output_dir / f"{stem}.tiff"
    metadata = {"Title": stem.replace("_", " "), "Creator": "Python / Matplotlib"}
    fig.savefig(svg, format="svg", metadata=metadata)
    fig.savefig(pdf, format="pdf", metadata=metadata)
    fig.savefig(png, format="png", dpi=300)
    fig.savefig(tiff, format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    flatten_rgb(png)
    flatten_rgb(tiff)
    return [svg, pdf, png, tiff]


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=repo / "configs/model.dgcmfnet_V2.toml",
        help="Model configuration used by the Nature-vector contract",
    )
    parser.add_argument(
        "--variant",
        choices=("legacy", "nature-v1", "nature-v2"),
        default="legacy",
        help="Preserve the compact historical exports or render the detailed Nature vectors",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo / "Paper/figures/dgcmfnet_imagegen_v1/vector_redraw_modules",
    )
    parser.add_argument("--dpi", type=int, default=TIFF_DPI)
    parser.add_argument(
        "--include-composite",
        action="store_true",
        help="Also export the legacy three-module composite",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure()
    if args.variant in {"nature-v1", "nature-v2"}:
        spec = load_architecture_spec(args.config)
        if args.variant == "nature-v2":
            figures = [
                ("02_fg_gim", draw_fg_gim_nature_v2(spec)),
                ("03_cg_gfm", draw_cg_gfm_nature_v2(spec)),
                ("04_fdfm", draw_fdfm_nature_v2(spec)),
            ]
        else:
            figures = [
                ("02_fg_gim", draw_fg_gim_nature(spec)),
                ("03_cg_gfm", draw_cg_gfm_nature(spec)),
                ("04_fdfm", draw_fdfm_nature(spec)),
            ]
    else:
        figures = [
            ("02_fg_gim_vector", draw_fg_gim_simple()),
            ("03_cg_gfm_vector", draw_cg_gfm_simple()),
            ("04_fdfm_vector", draw_fdfm_simple()),
        ]
        if args.include_composite:
            figures.append(("05_dgcmfnet_modules_composite", draw_modules_composite()))

    for stem, fig in figures:
        for output in export(fig, args.output_dir, stem, args.dpi):
            print(output)


if __name__ == "__main__":
    main()
