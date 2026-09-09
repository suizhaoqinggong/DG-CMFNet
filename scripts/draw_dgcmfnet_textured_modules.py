#!/usr/bin/env python3
"""Draw three standalone DG-CMFNet module schematics in the architecture style.

Figure contracts
----------------
FG-GIM: pooled local nodes exchange bounded cross-modal information before
reconstruction and modality-wise residual refinement.
CG-GFM: all bottleneck tokens receive global cross-modal context while the
module preserves four modality-specific output tensors.
FDFM: deep low-frequency semantics gate shallow high-frequency detail before a
residual update.

Archetype: three independent schematic-led mechanism figures.
Export: 190 x 58 mm each; editable SVG/PDF, PNG preview, and 600 dpi RGB TIFF.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

import draw_dgcmfnet_textured_architecture as arch


MM_PER_INCH = 25.4
WIDTH_MM = 190.0
HEIGHT_MM = 58.0
PREVIEW_WIDTH_PX = 2400


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "legend.frameon": False,
        }
    )


def canvas(title: str, context: str, face: str, gid: str) -> tuple[Figure, plt.Axes]:
    fig = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH), facecolor=arch.PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    frame = Rectangle(
        (0.018, 0.045),
        0.964,
        0.910,
        facecolor=face,
        edgecolor=arch.PANEL_EDGE,
        linewidth=0.9,
        zorder=0,
    )
    ax.add_patch(frame)
    arch.add_gid(frame, f"{gid}_frame")
    arch.text(
        ax,
        0.035,
        0.915,
        title,
        f"{gid}_title",
        fontsize=8.8,
        weight="bold",
        ha="left",
        va="top",
    )
    arch.text(
        ax,
        0.965,
        0.912,
        context,
        f"{gid}_context",
        fontsize=6.5,
        color=arch.MUTED,
        ha="right",
        va="top",
    )
    return fig, ax


def physical_circle(
    ax,
    x: float,
    y: float,
    symbol: str,
    gid: str,
    *,
    radius: float = 0.010,
    edge: str = arch.INK,
    face: str = arch.PAPER,
    fontsize: float = 7.0,
) -> None:
    fig_w, fig_h = ax.figure.get_size_inches()
    patch = Ellipse(
        (x, y),
        width=2 * radius,
        height=2 * radius * fig_w / fig_h,
        facecolor=face,
        edgecolor=edge,
        linewidth=0.85,
        zorder=18,
    )
    ax.add_patch(patch)
    arch.add_gid(patch, f"{gid}_circle")
    arch.text(ax, x, y, symbol, f"{gid}_symbol", fontsize=fontsize, weight="bold", color=edge, zorder=20)


def module_cuboid(
    ax,
    center_x: float,
    center_y: float,
    width: float,
    height: float,
    label: str,
    gid: str,
    *,
    front: str,
    top: str,
    side: str,
    edge: str,
    fontsize: float = 6.3,
    label_color: str | None = None,
) -> None:
    arch.cuboid(
        ax,
        center_x - width / 2,
        center_y - height / 2,
        width,
        height,
        gid,
        front=front,
        top=top,
        side=side,
        edge=edge,
        depth=0.008,
        linewidth=0.75,
        zorder=14,
    )
    arch.text(
        ax,
        center_x,
        center_y,
        label,
        f"{gid}_label",
        fontsize=fontsize,
        weight="bold",
        color=label_color or edge,
        zorder=22,
    )


def feature_stack(
    ax,
    x: float,
    center_y: float,
    gid: str,
    *,
    width: float = 0.034,
    height: float = 0.245,
) -> None:
    """Four encoder-style cuboids with the architecture's modality stripes."""
    dx = 0.006
    dy = 0.016
    for index in reversed(range(len(arch.MODALITIES))):
        key, _, color = arch.MODALITIES[index]
        y = center_y - height / 2 + index * dy
        front, _, _ = arch.cuboid(
            ax,
            x + index * dx,
            y,
            width,
            height,
            f"{gid}_{key}",
            front=arch.ENCODER_FRONT,
            top=arch.ENCODER_TOP,
            side=arch.ENCODER_SIDE,
            edge=arch.ENCODER_EDGE,
            depth=0.008,
            linewidth=0.72,
            zorder=13 + (len(arch.MODALITIES) - index),
        )
        stripe = Rectangle(
            (front.get_x() + 0.003, y + 0.010),
            0.006,
            height - 0.020,
            facecolor=color,
            edgecolor="none",
            zorder=22,
        )
        ax.add_patch(stripe)
        arch.add_gid(stripe, f"{gid}_{key}_stripe")


def decoder_feature(
    ax,
    x: float,
    center_y: float,
    gid: str,
    *,
    width: float,
    height: float,
) -> None:
    arch.cuboid(
        ax,
        x,
        center_y - height / 2,
        width,
        height,
        gid,
        front=arch.DECODER_FRONT,
        top=arch.DECODER_TOP,
        side=arch.DECODER_SIDE,
        edge=arch.DECODER_EDGE,
        depth=0.010,
        linewidth=0.78,
        zorder=15,
    )


def token_strip(ax, x: float, center_y: float, gid: str) -> None:
    cell_w = 0.011
    cell_h = 0.050
    gap = 0.0025
    for index, (key, _, color) in enumerate(arch.MODALITIES):
        for row in range(2):
            y = center_y + (row - 0.5) * (cell_h + 0.006) - cell_h / 2
            patch = Rectangle(
                (x + index * (cell_w + gap), y),
                cell_w,
                cell_h,
                facecolor=color,
                edgecolor=arch.INK,
                linewidth=0.45,
                zorder=14,
            )
            ax.add_patch(patch)
            arch.add_gid(patch, f"{gid}_{key}_{row}")


def graph_glyph(ax, x: float, y: float, w: float, h: float, gid: str) -> None:
    frame = Rectangle((x, y), w, h, facecolor="#FFFDF8", edgecolor=arch.FG_EDGE, linewidth=0.8, zorder=4)
    ax.add_patch(frame)
    arch.add_gid(frame, f"{gid}_frame")

    rel = (
        (0.16, 0.72), (0.31, 0.82), (0.38, 0.62),
        (0.67, 0.80), (0.83, 0.67), (0.65, 0.57),
        (0.18, 0.30), (0.34, 0.42), (0.40, 0.20),
        (0.64, 0.34), (0.82, 0.23), (0.76, 0.45),
    )
    within = ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (6, 7), (7, 8), (8, 6), (9, 10), (10, 11), (11, 9))
    cross = ((2, 5), (2, 7), (5, 11), (7, 9))
    pts = [(x + px * w, y + py * h) for px, py in rel]
    for index, (source, target) in enumerate(within, start=1):
        item = ax.plot(
            [pts[source][0], pts[target][0]],
            [pts[source][1], pts[target][1]],
            color=arch.MUTED,
            linewidth=0.55,
            zorder=6,
        )[0]
        arch.add_gid(item, f"{gid}_within_{index}")
    for index, (source, target) in enumerate(cross, start=1):
        item = ax.plot(
            [pts[source][0], pts[target][0]],
            [pts[source][1], pts[target][1]],
            color=arch.FG_EDGE,
            linewidth=0.85,
            linestyle=(0, (3, 2)),
            zorder=7,
        )[0]
        arch.add_gid(item, f"{gid}_cross_{index}")

    fig_w, fig_h = ax.figure.get_size_inches()
    node_width = 0.009
    node_height = node_width * fig_w / fig_h
    for index, point in enumerate(pts):
        color = arch.MODALITIES[min(index // 3, 3)][2]
        node = Ellipse(
            point,
            width=node_width,
            height=node_height,
            facecolor=color,
            edgecolor=arch.INK,
            linewidth=0.5,
            zorder=10,
        )
        ax.add_patch(node)
        arch.add_gid(node, f"{gid}_node_{index + 1}")


def transformer_block(ax, x: float, y: float, w: float, h: float, gid: str) -> None:
    arch.cuboid(
        ax,
        x,
        y,
        w,
        h,
        gid,
        front="#FBF5E4",
        top=arch.CG_TOP,
        side=arch.CG_SIDE,
        edge=arch.CG_EDGE,
        depth=0.009,
        linewidth=0.8,
        zorder=7,
    )
    arch.text(
        ax,
        x + 0.012,
        y + h - 0.035,
        "Transformer",
        f"{gid}_title",
        fontsize=6.6,
        weight="bold",
        color=arch.CG_EDGE,
        ha="left",
    )
    arch.text(
        ax,
        x + w - 0.012,
        y + h - 0.035,
        "×2",
        f"{gid}_repeat",
        fontsize=6.6,
        weight="bold",
        color=arch.CG_EDGE,
        ha="right",
    )
    rows = ((0.61, "LN", "MHSA", arch.OUTPUT_TOP), (0.27, "LN", "MLP", arch.FG_TOP))
    for index, (fraction, left_label, main_label, main_face) in enumerate(rows, start=1):
        cy = y + h * fraction
        left = Rectangle(
            (x + 0.015, cy - 0.045),
            0.032,
            0.090,
            facecolor=arch.ENCODER_TOP,
            edgecolor=arch.ENCODER_EDGE,
            linewidth=0.55,
            zorder=12,
        )
        main = Rectangle(
            (x + 0.057, cy - 0.045),
            0.060,
            0.090,
            facecolor=main_face,
            edgecolor=arch.INK,
            linewidth=0.55,
            zorder=12,
        )
        for patch, suffix in ((left, "ln"), (main, "main")):
            ax.add_patch(patch)
            arch.add_gid(patch, f"{gid}_{suffix}_{index}")
        arch.text(ax, x + 0.031, cy, left_label, f"{gid}_ln_label_{index}", fontsize=5.4, weight="bold")
        arch.text(ax, x + 0.087, cy, main_label, f"{gid}_main_label_{index}", fontsize=5.4, weight="bold")
        physical_circle(
            ax,
            x + w - 0.020,
            cy,
            "+",
            f"{gid}_add_{index}",
            radius=0.0065,
            edge=arch.CG_EDGE,
            fontsize=5.4,
        )
        arch.arrow(
            ax,
            (x + 0.119, cy),
            (x + w - 0.030, cy),
            f"{gid}_main_to_add_{index}",
            color=arch.INK,
            linewidth=0.6,
            mutation_scale=4.5,
        )


def curved_arrow(
    ax,
    start: tuple[float, float],
    control_1: tuple[float, float],
    control_2: tuple[float, float],
    end: tuple[float, float],
    gid: str,
    *,
    color: str,
    linewidth: float = 0.8,
) -> None:
    path = MplPath(
        [start, control_1, control_2, end],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    arrow = FancyArrowPatch(
        path=path,
        arrowstyle="-|>",
        mutation_scale=6.0,
        color=color,
        linewidth=linewidth,
        zorder=12,
    )
    ax.add_patch(arrow)
    arch.add_gid(arrow, gid)


def draw_fg_gim() -> Figure:
    fig, ax = canvas(
        "FG-GIM · Fine-grained Graph Interaction Module",
        "encoder L3–L5 · pooled grid 8³ · local neighborhood 3³ · 4 heads",
        arch.ENCODER_PANEL,
        "fg_gim",
    )
    center_y = 0.505
    feature_stack(ax, 0.045, center_y - 0.020, "fg_input")
    arch.text(
        ax,
        0.040,
        0.115,
        "four modality features",
        "fg_input_label",
        fontsize=5.8,
        color=arch.MUTED,
        ha="left",
    )

    module_cuboid(
        ax,
        0.205,
        center_y,
        0.105,
        0.205,
        "Adaptive Pool\n8 × 8 × 8",
        "fg_pool",
        front=arch.ENCODER_FRONT,
        top=arch.ENCODER_TOP,
        side=arch.ENCODER_SIDE,
        edge=arch.ENCODER_EDGE,
        fontsize=6.1,
    )
    arch.arrow(ax, (0.105, center_y), (0.145, center_y), "fg_input_to_pool", color=arch.INK, linewidth=0.82)

    graph_glyph(ax, 0.330, 0.330, 0.140, 0.350, "fg_graph")
    arch.text(
        ax,
        0.400,
        0.715,
        "Sparse cross-modal graph",
        "fg_graph_title",
        fontsize=6.3,
        weight="bold",
        color=arch.FG_EDGE,
    )
    arch.text(
        ax,
        0.400,
        0.300,
        "solid: local · dashed: cross-modal",
        "fg_graph_note",
        fontsize=5.3,
        color=arch.MUTED,
    )
    arch.arrow(ax, (0.267, center_y), (0.325, center_y), "fg_pool_to_graph", color=arch.INK, linewidth=0.82)

    module_cuboid(
        ax,
        0.555,
        center_y,
        0.105,
        0.205,
        "GAT\n4 heads",
        "fg_gat",
        front=arch.FG_FRONT,
        top=arch.FG_TOP,
        side=arch.FG_SIDE,
        edge=arch.FG_EDGE,
        fontsize=6.5,
    )
    arch.arrow(ax, (0.475, center_y), (0.497, center_y), "fg_graph_to_gat", color=arch.FG_EDGE, linewidth=0.9)

    module_cuboid(
        ax,
        0.710,
        center_y,
        0.130,
        0.205,
        "Split ×4 · Upsample\n1×1×1 Conv + IN",
        "fg_reconstruct",
        front=arch.DECODER_TOP,
        top="#FBE5D4",
        side=arch.DECODER_FRONT,
        edge=arch.DECODER_EDGE,
        fontsize=5.8,
    )
    arch.arrow(ax, (0.615, center_y), (0.642, center_y), "fg_gat_to_reconstruct", color=arch.FG_EDGE, linewidth=0.9)

    physical_circle(ax, 0.830, center_y, "+", "fg_residual_add", radius=0.010, edge=arch.FG_EDGE)
    arch.arrow(ax, (0.779, center_y), (0.817, center_y), "fg_reconstruct_to_add", color=arch.FG_EDGE, linewidth=0.9)
    feature_stack(ax, 0.895, center_y - 0.020, "fg_output")
    arch.arrow(ax, (0.843, center_y), (0.892, center_y), "fg_add_to_output", color=arch.INK, linewidth=0.82)
    arch.text(
        ax,
        0.960,
        0.115,
        "refined modality features",
        "fg_output_label",
        fontsize=5.8,
        color=arch.MUTED,
        ha="right",
    )

    arch.line(
        ax,
        [(0.075, 0.235), (0.830, 0.235)],
        "fg_residual_line",
        color=arch.INK,
        linewidth=0.6,
        zorder=8,
    )
    arch.arrow(
        ax,
        (0.830, 0.235),
        (0.830, center_y - 0.045),
        "fg_residual_to_add",
        color=arch.INK,
        linewidth=0.6,
        mutation_scale=4.8,
    )
    arch.text(ax, 0.455, 0.195, "raw-feature residual", "fg_residual_label", fontsize=5.3, color=arch.MUTED)
    return fig


def draw_cg_gfm() -> Figure:
    fig, ax = canvas(
        "CG-GFM · Coarse-grained Global Fusion Module",
        "encoder L6 · embedding 256 · 8 heads · 2 Transformer blocks",
        arch.ENCODER_PANEL,
        "cg_gfm",
    )
    center_y = 0.505
    feature_stack(ax, 0.040, center_y - 0.020, "cg_input")
    arch.text(
        ax,
        0.035,
        0.115,
        "four bottleneck features",
        "cg_input_label",
        fontsize=5.8,
        color=arch.MUTED,
        ha="left",
    )

    module_cuboid(
        ax,
        0.185,
        center_y,
        0.105,
        0.205,
        "Patch Embed ×4\n1 × 1 × 1",
        "cg_patch",
        front=arch.CG_FRONT,
        top=arch.CG_TOP,
        side=arch.CG_SIDE,
        edge=arch.CG_EDGE,
        fontsize=6.0,
    )
    arch.arrow(ax, (0.100, center_y), (0.130, center_y), "cg_input_to_patch", color=arch.INK, linewidth=0.82)

    token_strip(ax, 0.270, center_y, "cg_tokens")
    arch.text(ax, 0.292, 0.345, "4N × 256 tokens", "cg_token_shape", fontsize=5.6, color=arch.MUTED)
    arch.arrow(ax, (0.242, center_y), (0.264, center_y), "cg_patch_to_tokens", color=arch.CG_EDGE, linewidth=0.85)

    physical_circle(ax, 0.365, center_y, "+", "cg_position_add", radius=0.009, edge=arch.CG_EDGE)
    module_cuboid(
        ax,
        0.365,
        0.705,
        0.080,
        0.105,
        "Position P",
        "cg_position",
        front=arch.CG_TOP,
        top="#FFF8D7",
        side=arch.CG_FRONT,
        edge=arch.CG_EDGE,
        fontsize=5.6,
    )
    arch.arrow(ax, (0.330, center_y), (0.353, center_y), "cg_tokens_to_position", color=arch.INK, linewidth=0.75)
    arch.arrow(
        ax,
        (0.365, 0.650),
        (0.365, center_y + 0.045),
        "cg_position_to_add",
        color=arch.CG_EDGE,
        linewidth=0.75,
        mutation_scale=5.0,
    )

    transformer_block(ax, 0.425, 0.335, 0.195, 0.350, "cg_transformer")
    arch.arrow(
        ax,
        (0.378, center_y),
        (0.420, center_y),
        "cg_position_to_transformer",
        color=arch.CG_EDGE,
        linewidth=0.9,
    )

    module_cuboid(
        ax,
        0.715,
        center_y,
        0.115,
        0.205,
        "Split ×4\nUnpatch + Fold",
        "cg_split_fold",
        front=arch.ENCODER_FRONT,
        top=arch.ENCODER_TOP,
        side=arch.ENCODER_SIDE,
        edge=arch.ENCODER_EDGE,
        fontsize=6.0,
    )
    arch.arrow(ax, (0.630, center_y), (0.654, center_y), "cg_transformer_to_split", color=arch.CG_EDGE, linewidth=0.9)

    physical_circle(ax, 0.825, center_y, "+", "cg_residual_add", radius=0.010, edge=arch.CG_EDGE)
    arch.arrow(ax, (0.776, center_y), (0.812, center_y), "cg_split_to_add", color=arch.CG_EDGE, linewidth=0.9)
    feature_stack(ax, 0.892, center_y - 0.020, "cg_output")
    arch.arrow(ax, (0.838, center_y), (0.889, center_y), "cg_add_to_output", color=arch.INK, linewidth=0.82)
    arch.text(
        ax,
        0.965,
        0.115,
        "four outputs · concatenate after module",
        "cg_output_label",
        fontsize=5.6,
        color=arch.MUTED,
        ha="right",
    )

    arch.line(
        ax,
        [(0.070, 0.235), (0.825, 0.235)],
        "cg_residual_line",
        color=arch.INK,
        linewidth=0.6,
        zorder=8,
    )
    arch.arrow(
        ax,
        (0.825, 0.235),
        (0.825, center_y - 0.045),
        "cg_residual_to_add",
        color=arch.INK,
        linewidth=0.6,
        mutation_scale=4.8,
    )
    arch.text(ax, 0.450, 0.195, "modality-wise residual", "cg_residual_label", fontsize=5.3, color=arch.MUTED)
    return fig


def draw_fdfm() -> Figure:
    fig, ax = canvas(
        "FDFM · Frequency-decoupled Fusion Module",
        "decoder guidance · D0→D3 · D1→D4 · D2→D5",
        arch.DECODER_PANEL,
        "fdfm",
    )
    deep_y = 0.660
    shallow_y = 0.385

    decoder_feature(ax, 0.050, deep_y, "fd_deep_input", width=0.030, height=0.175)
    arch.text(ax, 0.067, 0.770, "deep  F_i", "fd_deep_label", fontsize=5.8, weight="bold", color=arch.DECODER_EDGE)
    module_cuboid(
        ax,
        0.190,
        deep_y,
        0.090,
        0.150,
        "LP 3×3×3",
        "fd_deep_lp",
        front=arch.CG_FRONT,
        top=arch.CG_TOP,
        side=arch.CG_SIDE,
        edge=arch.CG_EDGE,
        fontsize=6.1,
    )
    module_cuboid(
        ax,
        0.325,
        deep_y,
        0.095,
        0.150,
        "Conv 3×3×3",
        "fd_semantic_conv",
        front=arch.CG_FRONT,
        top=arch.CG_TOP,
        side=arch.CG_SIDE,
        edge=arch.CG_EDGE,
        fontsize=6.0,
    )
    module_cuboid(
        ax,
        0.455,
        deep_y,
        0.090,
        0.150,
        "Resize",
        "fd_resize",
        front=arch.ENCODER_FRONT,
        top=arch.ENCODER_TOP,
        side=arch.ENCODER_SIDE,
        edge=arch.ENCODER_EDGE,
        fontsize=6.1,
    )
    module_cuboid(
        ax,
        0.575,
        deep_y,
        0.075,
        0.150,
        "tanh",
        "fd_tanh",
        front=arch.FG_FRONT,
        top=arch.FG_TOP,
        side=arch.FG_SIDE,
        edge=arch.FG_EDGE,
        fontsize=6.3,
    )
    deep_pairs = (
        ((0.091, deep_y), (0.142, deep_y)),
        ((0.238, deep_y), (0.274, deep_y)),
        ((0.376, deep_y), (0.408, deep_y)),
        ((0.504, deep_y), (0.535, deep_y)),
    )
    for index, (start, end) in enumerate(deep_pairs, start=1):
        arch.arrow(ax, start, end, f"fd_deep_arrow_{index}", color=arch.CG_EDGE, linewidth=0.85)
    arch.text(ax, 0.383, 0.790, "low-frequency semantic gate", "fd_semantic_note", fontsize=5.7, color=arch.CG_EDGE)

    decoder_feature(ax, 0.045, shallow_y, "fd_shallow_input", width=0.040, height=0.225)
    arch.text(
        ax,
        0.068,
        0.230,
        "shallow  F_j",
        "fd_shallow_label",
        fontsize=5.8,
        weight="bold",
        color=arch.DECODER_EDGE,
    )
    module_cuboid(
        ax,
        0.195,
        shallow_y,
        0.090,
        0.150,
        "LP 3×3×3",
        "fd_shallow_lp",
        front=arch.ENCODER_FRONT,
        top=arch.ENCODER_TOP,
        side=arch.ENCODER_SIDE,
        edge=arch.ENCODER_EDGE,
        fontsize=6.1,
    )
    physical_circle(ax, 0.320, shallow_y, "−", "fd_subtract", radius=0.010, edge=arch.FDFM)
    module_cuboid(
        ax,
        0.445,
        shallow_y,
        0.120,
        0.150,
        "High-frequency\nF_j,high",
        "fd_high",
        front=arch.FDFM_LIGHT,
        top="#FCE2DF",
        side=arch.FDFM,
        edge=arch.FDFM,
        fontsize=6.4,
    )
    arch.arrow(ax, (0.098, shallow_y), (0.147, shallow_y), "fd_shallow_to_lp", color=arch.INK, linewidth=0.82)
    arch.arrow(ax, (0.243, shallow_y), (0.307, shallow_y), "fd_lp_to_subtract", color=arch.INK, linewidth=0.78)
    arch.arrow(ax, (0.333, shallow_y), (0.382, shallow_y), "fd_subtract_to_high", color=arch.FDFM, linewidth=0.92)
    curved_arrow(
        ax,
        (0.092, shallow_y + 0.020),
        (0.155, shallow_y + 0.170),
        (0.270, shallow_y + 0.120),
        (0.307, shallow_y + 0.035),
        "fd_raw_to_subtract",
        color=arch.INK,
        linewidth=0.58,
    )
    arch.text(ax, 0.245, 0.500, "F_j − LP(F_j)", "fd_high_formula", fontsize=5.4, color=arch.MUTED)

    physical_circle(ax, 0.680, 0.505, "×", "fd_multiply", radius=0.011, edge=arch.FDFM)
    curved_arrow(
        ax,
        (0.613, deep_y),
        (0.635, deep_y),
        (0.650, 0.560),
        (0.668, 0.530),
        "fd_gate_to_multiply",
        color=arch.FDFM,
        linewidth=0.95,
    )
    curved_arrow(
        ax,
        (0.508, shallow_y),
        (0.575, shallow_y),
        (0.625, 0.460),
        (0.668, 0.492),
        "fd_high_to_multiply",
        color=arch.FDFM,
        linewidth=0.95,
    )

    physical_circle(ax, 0.805, 0.505, "+", "fd_residual_add", radius=0.011, edge=arch.FDFM)
    arch.arrow(ax, (0.693, 0.505), (0.792, 0.505), "fd_product_to_add", color=arch.FDFM, linewidth=0.92)
    arch.line(
        ax,
        [(0.085, 0.245), (0.805, 0.245)],
        "fd_residual_line",
        color=arch.INK,
        linewidth=0.62,
        zorder=8,
    )
    arch.arrow(
        ax,
        (0.805, 0.245),
        (0.805, 0.465),
        "fd_residual_to_add",
        color=arch.INK,
        linewidth=0.62,
        mutation_scale=4.8,
    )
    arch.text(ax, 0.500, 0.205, "residual boundary path", "fd_residual_note", fontsize=5.3, color=arch.MUTED)

    decoder_feature(ax, 0.900, 0.505, "fd_output", width=0.038, height=0.225)
    arch.arrow(ax, (0.818, 0.505), (0.895, 0.505), "fd_add_to_output", color=arch.INK, linewidth=0.82)
    arch.text(ax, 0.925, 0.335, "refined  F_j", "fd_output_label", fontsize=5.8, weight="bold", color=arch.DECODER_EDGE)
    arch.text(
        ax,
        0.695,
        0.145,
        "F_j^ref = F_j + tanh(Conv(LP(F_i))) × [F_j − LP(F_j)]",
        "fd_formula",
        fontsize=6.2,
        weight="bold",
        color=arch.FDFM,
    )
    return fig


def export(
    fig: Figure,
    output_dir: Path,
    stem: str,
    title: str,
    description: str,
    dpi: int,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "svg": output_dir / f"{stem}.svg",
        "pdf": output_dir / f"{stem}.pdf",
        "png": output_dir / f"{stem}.png",
        "tiff": output_dir / f"{stem}.tiff",
    }
    metadata = {"Title": title, "Description": description, "Creator": "Python / Matplotlib"}
    fig.savefig(paths["svg"], format="svg", metadata=metadata)
    fig.savefig(
        paths["pdf"],
        format="pdf",
        metadata={"Title": title, "Subject": description, "Creator": metadata["Creator"]},
    )
    if not arch.render_pdf_preview(paths["pdf"], paths["png"], PREVIEW_WIDTH_PX):
        preview_dpi = PREVIEW_WIDTH_PX / (WIDTH_MM / MM_PER_INCH)
        fig.savefig(paths["png"], format="png", dpi=preview_dpi)
    fig.savefig(paths["tiff"], format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    arch.base.flatten_rgb(paths["png"])
    arch.base.flatten_rgb(paths["tiff"], dpi=dpi)
    return list(paths.values())


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "Paper/figures/dgcmfnet_textured_modules",
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure()
    figures = (
        (
            "fg_gim_textured",
            "FG-GIM · Fine-grained Graph Interaction Module",
            "Pooled sparse graph attention and modality-wise residual reconstruction",
            draw_fg_gim(),
        ),
        (
            "cg_gfm_textured",
            "CG-GFM · Coarse-grained Global Fusion Module",
            "Global cross-modal Transformer fusion with four modality outputs",
            draw_cg_gfm(),
        ),
        (
            "fdfm_textured",
            "FDFM · Frequency-decoupled Fusion Module",
            "Deep low-frequency semantic gating of shallow high-frequency detail",
            draw_fdfm(),
        ),
    )
    for stem, title, description, figure in figures:
        for path in export(figure, args.output_dir, stem, title, description, args.dpi):
            print(path)


if __name__ == "__main__":
    main()
