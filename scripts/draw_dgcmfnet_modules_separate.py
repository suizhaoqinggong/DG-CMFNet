#!/usr/bin/env python3
"""Render three detailed, standalone DG-CMFNet module illustrations.

The figures are independently composed landscape panels rather than crops from
the combined overview.  Equations follow ``Paper/main.tex`` exactly.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-dgcmfnet-separate"))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle  # noqa: E402

from dgcmfnet_figure_style import MODALITY_COLORS, MPL_FONT_STACK, PALETTE  # noqa: E402

from draw_dgcmfnet_gim_gfm_fgfm_illustration import (  # noqa: E402
    arrow,
    path_arrow,
    tensor,
    token_row,
)


# Editorial palette: desaturated, ink-led, and intentionally asymmetric.
INK = PALETTE["ink"]
MUTED = PALETTE["muted"]
LINE = PALETTE["line"]
WHITE = PALETTE["white"]
GREEN = PALETTE["green"]
GREEN_PALE = PALETTE["green_pale"]
PURPLE = PALETTE["purple"]
PURPLE_PALE = PALETTE["purple_pale"]
AMBER = PALETTE["amber"]
AMBER_PALE = PALETTE["amber_pale"]
BLUE = PALETTE["blue"]
BLUE_PALE = PALETTE["blue_pale"]
CORAL = PALETTE["coral"]
CORAL_PALE = PALETTE["coral_pale"]
TEAL = PALETTE["teal"]
TEAL_PALE = PALETTE["teal_pale"]
ROSE = PALETTE["rose"]
ROSE_PALE = PALETTE["rose_pale"]
MODALITIES = (
    ("T1", MODALITY_COLORS["T1"]),
    ("T1ce", MODALITY_COLORS["T1ce"]),
    ("T2", MODALITY_COLORS["T2"]),
    ("FLAIR", MODALITY_COLORS["FLAIR"]),
)


def configure() -> None:
    mpl.rcParams.update(
        {
            # Use separate TTF faces so PDF/PNG/TIFF preserve regular, italic,
            # semibold and bold instead of collapsing a macOS TTC to Bold.
            "font.family": "sans-serif",
            "font.sans-serif": MPL_FONT_STACK,
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "savefig.facecolor": WHITE,
        }
    )


def rounded_box(
    ax: Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    face: str,
    edge: str,
    fontsize: float = 8.0,
    weight: str = "semibold",
    radius: float = 0.004,
    zorder: float = 5,
) -> FancyBboxPatch:
    """Editorial module box with restrained corners and no card-like padding."""
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.003,rounding_size={min(radius, 0.005)}",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.90,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=INK,
        linespacing=1.02,
        zorder=zorder + 1,
    )
    return patch


def pictorial_box(
    ax: Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    face: str,
    edge: str,
    icon: str,
    fontsize: float = 8.0,
) -> FancyBboxPatch:
    """Module box whose miniature diagram explains the operation at a glance."""
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.003,rounding_size=0.004",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.95,
        zorder=5,
    )
    ax.add_patch(patch)

    icon_x = x + width * 0.075
    icon_y = y + height * 0.25
    # Projection uses a denser node/matrix glyph. Give it a dedicated narrow
    # icon rail so the glyph and two-line label never share the same column.
    icon_w = width * (0.200 if icon == "project" else 0.255)
    icon_h = height * 0.50

    if icon in {"pool", "patch", "conv"}:
        cells = 3 if icon != "patch" else 2
        cell_w = icon_w * 0.46 / cells
        cell_h = icon_h / cells
        for row in range(cells):
            for col in range(cells):
                fill = edge if icon == "conv" and (row, col) == (cells // 2, cells // 2) else WHITE
                ax.add_patch(
                    Rectangle(
                        (icon_x + col * cell_w, icon_y + row * cell_h),
                        cell_w,
                        cell_h,
                        facecolor=fill,
                        edgecolor=edge,
                        linewidth=0.35,
                        zorder=7,
                    )
                )
        arrow(ax, (icon_x + icon_w * 0.50, icon_y + icon_h / 2), (icon_x + icon_w * 0.65, icon_y + icon_h / 2), color=edge, width=0.45)
        if icon == "pool":
            for row in range(2):
                for col in range(2):
                    ax.add_patch(
                        Rectangle(
                            (icon_x + icon_w * 0.70 + col * icon_w * 0.11, icon_y + icon_h * 0.12 + row * icon_h * 0.25),
                            icon_w * 0.10,
                            icon_h * 0.22,
                            facecolor=edge,
                            edgecolor=edge,
                            linewidth=0.3,
                            alpha=0.72,
                            zorder=7,
                        )
                    )
        elif icon == "patch":
            for idx in range(3):
                ax.add_patch(
                    Rectangle(
                        (icon_x + icon_w * (0.68 + idx * 0.105), icon_y + icon_h * 0.28),
                        icon_w * 0.075,
                        icon_h * 0.44,
                        facecolor=edge,
                        edgecolor=edge,
                        linewidth=0.3,
                        zorder=7,
                    )
                )
        else:
            for offset in (0.0, 0.075, 0.15):
                ax.add_patch(
                    Rectangle(
                        (icon_x + icon_w * (0.68 + offset), icon_y + icon_h * 0.28),
                        icon_w * 0.07,
                        icon_h * 0.44,
                        facecolor=edge,
                        edgecolor=edge,
                        linewidth=0.3,
                        alpha=0.45 + offset,
                        zorder=7,
                    )
                )
    elif icon == "project":
        ax.plot(
            (x + width * 0.315, x + width * 0.315),
            (y + height * 0.18, y + height * 0.82),
            color=edge,
            linewidth=0.35,
            alpha=0.45,
            zorder=6,
        )
        for idx in range(3):
            node_y = icon_y + icon_h * (0.18 + idx * 0.32)
            ax.add_patch(Circle((icon_x + icon_w * 0.08, node_y), icon_h * 0.07, facecolor=edge, edgecolor=edge, zorder=7))
            ax.plot(
                (icon_x + icon_w * 0.16, icon_x + icon_w * 0.58),
                (node_y, icon_y + icon_h / 2),
                color=edge,
                linewidth=0.45,
                zorder=6,
            )
        for col in range(2):
            for row in range(3):
                ax.add_patch(
                    Rectangle(
                        (icon_x + icon_w * (0.64 + col * 0.13), icon_y + row * icon_h / 3),
                        icon_w * 0.105,
                        icon_h / 3,
                        facecolor=edge if (row + col) % 2 else WHITE,
                        edgecolor=edge,
                        linewidth=0.35,
                        alpha=0.78,
                        zorder=7,
                    )
                )
    elif icon in {"resize", "reconstruct"}:
        ax.add_patch(Rectangle((icon_x, icon_y + icon_h * 0.34), icon_w * 0.32, icon_h * 0.34, facecolor=edge, edgecolor=edge, alpha=0.68, zorder=7))
        ax.add_patch(Rectangle((icon_x + icon_w * 0.56, icon_y), icon_w * 0.42, icon_h, facecolor=WHITE, edgecolor=edge, linewidth=0.65, zorder=7))
        arrow(
            ax,
            (icon_x + icon_w * 0.35, icon_y + icon_h / 2),
            (icon_x + icon_w * 0.53, icon_y + icon_h / 2),
            color=edge,
            width=0.50,
        )
        if icon == "reconstruct":
            ax.add_patch(Rectangle((icon_x + icon_w * 0.61, icon_y + icon_h * 0.10), icon_w * 0.42, icon_h, facecolor="none", edgecolor=edge, linewidth=0.45, alpha=0.55, zorder=6))
    elif icon == "tanh":
        xs = (-1.0, -0.65, -0.35, 0.0, 0.35, 0.65, 1.0)
        ys = (-0.76, -0.57, -0.34, 0.0, 0.34, 0.57, 0.76)
        curve_x = [icon_x + icon_w * (value + 1.0) / 2.0 for value in xs]
        curve_y = [icon_y + icon_h * (value + 1.0) / 2.0 for value in ys]
        ax.plot(curve_x, curve_y, color=edge, linewidth=1.0, zorder=7)
        ax.plot((icon_x, icon_x + icon_w), (icon_y + icon_h / 2, icon_y + icon_h / 2), color=edge, linewidth=0.30, alpha=0.55, zorder=6)

    text_anchor = 0.680 if icon == "project" else 0.655
    ax.text(
        x + width * text_anchor,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="semibold",
        color=INK,
        linespacing=1.00,
        zorder=8,
    )
    return patch


def canvas() -> tuple[Figure, Axes]:
    # Native double-column size: typography is evaluated at final print scale.
    fig = plt.figure(figsize=(7.2, 3.60), facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    return fig, ax


def frame(ax: Axes, title: str, subtitle: str, *, color: str, pale: str, tag: str = "") -> None:
    ax.plot((0.030, 0.970), (0.905, 0.905), color=INK, linewidth=1.05, zorder=2)
    ax.plot((0.030, 0.970), (0.030, 0.030), color=LINE, linewidth=0.55, zorder=2)
    title_x = 0.035
    if tag:
        ax.text(0.035, 0.946, tag.strip("()"), ha="left", va="center", fontsize=11.0, fontweight="bold", color=color)
        title_x = 0.072
    ax.text(title_x, 0.946, title, ha="left", va="center", fontsize=11.5, fontweight="semibold", color=INK)
    ax.text(0.965, 0.946, subtitle, ha="right", va="center", fontsize=7.6, color=color, style="italic")


def section_label(ax: Axes, center: float, y: float, number: str, label: str, *, color: str) -> None:
    """Center a compact two-line stage heading over its module geometry."""
    number_y = y + 0.014
    ax.plot((center - 0.035, center - 0.014), (number_y, number_y), color=color, linewidth=0.75, zorder=10)
    ax.plot((center + 0.014, center + 0.035), (number_y, number_y), color=color, linewidth=0.75, zorder=10)
    ax.text(center, number_y, f"0{number}", ha="center", va="center", fontsize=7.2, fontweight="bold", color=color, zorder=11)
    ax.text(center, y - 0.018, label, ha="center", va="center", fontsize=7.8, fontweight="semibold", color=INK, zorder=11)


def dimension_badge(ax: Axes, x: float, y: float, value: str, *, color: str) -> None:
    ax.text(x, y, value, ha="center", va="center", fontsize=8.2, color=color, zorder=20)
    ax.plot((x - 0.040, x + 0.040), (y - 0.013, y - 0.013), color=color, linewidth=0.45, zorder=19)


def modality_tensor(ax: Axes, x: float, y: float, width: float, height: float, *, color: str) -> None:
    """Small volumetric feature glyph with restrained technical linework."""
    for offset, alpha in ((0.007, 0.45), (0.0035, 0.70)):
        ax.add_patch(
            Rectangle(
                (x + offset, y + offset),
                width,
                height,
                facecolor=WHITE,
                edgecolor=color,
                linewidth=0.55,
                alpha=alpha,
                zorder=4,
            )
        )
    ax.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor=color, linewidth=0.75, zorder=6))
    for fraction in (1 / 3, 2 / 3):
        ax.plot(
            (x + width * fraction, x + width * fraction),
            (y, y + height),
            color=WHITE,
            linewidth=0.32,
            alpha=0.42,
            zorder=7,
        )
        ax.plot(
            (x, x + width),
            (y + height * fraction, y + height * fraction),
            color=WHITE,
            linewidth=0.32,
            alpha=0.42,
            zorder=7,
        )


def mini_formula(ax: Axes, x: float, y: float, value: str, *, color: str, width: float = 0.150) -> None:
    ax.add_patch(Rectangle((x, y), width, 0.045, facecolor="#FDFDFC", edgecolor="none", zorder=12))
    ax.plot((x, x + width), (y + 0.045, y + 0.045), color=color, linewidth=0.65, zorder=13)
    ax.text(x + width / 2, y + 0.0225, value, ha="center", va="center", fontsize=7.7, color=INK, zorder=13)


def feature_map_icon(
    ax: Axes,
    x: float,
    y: float,
    *,
    mode: str,
    color: str,
    label: str,
    size: float = 0.072,
) -> None:
    ax.add_patch(Rectangle((x, y), size, size, facecolor="#FBFCFD", edgecolor=color, linewidth=0.9, zorder=6))
    cells = 6
    cell = size / cells
    for row in range(cells):
        for col in range(cells):
            if mode == "smooth":
                distance = ((row - 2.5) ** 2 + (col - 2.5) ** 2) ** 0.5
                alpha = max(0.08, 0.72 - 0.13 * distance)
            elif mode == "edge":
                on_edge = row in {1, 4} or col in {1, 4} or row == col
                alpha = 0.82 if on_edge else 0.06
            elif mode == "gate":
                alpha = 0.20 + 0.10 * ((row + col) % 4)
            else:
                alpha = 0.20
            ax.add_patch(
                Rectangle(
                    (x + col * cell, y + row * cell),
                    cell,
                    cell,
                    facecolor=color,
                    edgecolor="none",
                    alpha=alpha,
                    zorder=7,
                )
            )
    ax.text(x + size / 2, y - 0.013, label, ha="center", va="top", fontsize=8.2, color=color)


def refined_feature_icon(ax: Axes, x: float, y: float, *, size: float = 0.072) -> None:
    """Low-frequency field with selectively restored boundary responses."""
    ax.add_patch(Rectangle((x, y), size, size, facecolor="#FFF9EB", edgecolor=AMBER, linewidth=0.9, zorder=6))
    cells = 6
    cell = size / cells
    for row in range(cells):
        for col in range(cells):
            distance = ((row - 2.5) ** 2 + (col - 2.5) ** 2) ** 0.5
            ax.add_patch(
                Rectangle(
                    (x + col * cell, y + row * cell),
                    cell,
                    cell,
                    facecolor=AMBER,
                    edgecolor="none",
                    alpha=max(0.08, 0.55 - 0.09 * distance),
                    zorder=7,
                )
            )
    for row, col in ((1, 1), (1, 2), (2, 1), (3, 4), (4, 3), (4, 4)):
        ax.add_patch(
            Rectangle(
                (x + col * cell, y + row * cell),
                cell,
                cell,
                facecolor=CORAL,
                edgecolor="none",
                alpha=0.82,
                zorder=8,
            )
        )
    ax.text(x + size / 2, y - 0.013, r"Refined $\tilde F_s$", ha="center", va="top", fontsize=8.3, color=INK)


def attention_matrix(ax: Axes, x: float, y: float, *, size: float = 0.072) -> None:
    cells = 8
    cell = size / cells
    ax.add_patch(Rectangle((x, y), size, size, facecolor=WHITE, edgecolor=PURPLE, linewidth=0.8, zorder=6))
    for row in range(cells):
        for col in range(cells):
            row_group = row // 2
            col_group = col // 2
            closeness = 1.0 - abs(row - col) / cells
            cross = 0.28 if row_group != col_group else 0.0
            alpha = min(0.90, 0.12 + 0.42 * closeness + cross)
            ax.add_patch(
                Rectangle(
                    (x + col * cell, y + (cells - row - 1) * cell),
                    cell,
                    cell,
                    facecolor=PURPLE,
                    edgecolor=WHITE,
                    linewidth=0.15,
                    alpha=alpha,
                    zorder=7,
                )
            )
    for boundary in (2, 4, 6):
        offset = boundary * cell
        ax.plot((x + offset, x + offset), (y, y + size), color=WHITE, linewidth=0.65, zorder=8)
        ax.plot((x, x + size), (y + offset, y + offset), color=WHITE, linewidth=0.65, zorder=8)
    for group, (_, color) in enumerate(MODALITIES):
        ax.add_patch(
            Rectangle((x + group * 2 * cell, y + size + 0.003), 2 * cell, 0.005, facecolor=color, edgecolor="none", zorder=9)
        )
        ax.add_patch(
            Rectangle((x - 0.008, y + size - (group + 1) * 2 * cell), 0.005, 2 * cell, facecolor=color, edgecolor="none", zorder=9)
        )
    ax.text(
        x + size / 2,
        y - 0.012,
        r"cross-modal $MN\!\times\!MN$",
        ha="center",
        va="top",
        fontsize=7.4,
        color=PURPLE,
    )


def equation_panel(
    ax: Axes,
    left: list[str],
    right: list[str],
    *,
    color: str,
    note: str,
    fontsize: float = 10.0,
) -> None:
    ax.plot((0.035, 0.965), (0.275, 0.275), color=color, linewidth=0.85, zorder=2)
    ax.text(0.045, 0.253, "Equations", ha="left", va="center", fontsize=9.4, fontweight="medium", color=INK)
    ax.text(0.955, 0.253, note, ha="right", va="center", fontsize=8.0, color=MUTED, style="italic")
    ax.plot((0.505, 0.505), (0.060, 0.232), color="#D9DEE2", linewidth=0.8, zorder=2)

    def render_column(x: float, formulas: list[str]) -> None:
        if len(formulas) == 1:
            ys = [0.145]
        else:
            ys = [0.220 - idx * (0.145 / (len(formulas) - 1)) for idx in range(len(formulas))]
        for y, formula in zip(ys, formulas):
            ax.text(x, y, formula, ha="left", va="center", fontsize=fontsize, color=INK)

    render_column(0.060, left)
    render_column(0.535, right)


def staged_equation_panel(
    ax: Axes,
    stages: list[tuple[str, list[object], str]],
    *,
    color: str,
    note: str,
    fontsize: float = 8.7,
    y_offset: float = 0.0,
) -> None:
    """Compact equation strip aligned with the computational stages above."""
    starts = (0.055, 0.365, 0.685)
    widths = (0.265, 0.275, 0.270)
    centers = (0.190, 0.500, 0.820)

    ax.plot((0.035, 0.965), (0.245 + y_offset, 0.245 + y_offset), color=color, linewidth=0.85, zorder=2)
    ax.text(0.045, 0.222 + y_offset, "Equation trace", ha="left", va="center", fontsize=9.4, fontweight="medium", color=INK)
    ax.text(0.955, 0.222 + y_offset, note, ha="right", va="center", fontsize=8.0, color=MUTED, style="italic")

    for separator in (0.340, 0.660):
        ax.plot((separator, separator), (0.055 + y_offset, 0.205 + y_offset), color="#D9DEE2", linewidth=0.8, zorder=2)

    for x, width, center, (label, formulas, stage_color) in zip(starts, widths, centers, stages):
        ax.text(center, 0.190 + y_offset, label, ha="center", va="center", fontsize=7.7, fontweight="semibold", color=stage_color)
        ax.plot((x, x + width), (0.177 + y_offset, 0.177 + y_offset), color=stage_color, linewidth=0.55, alpha=0.85, zorder=2)
        if len(formulas) == 1:
            ys = (0.104,)
        elif len(formulas) == 2:
            ys = (0.140, 0.082)
        else:
            ys = (0.148, 0.102, 0.060)
        for y, formula_spec in zip(ys, formulas):
            if isinstance(formula_spec, tuple):
                formula, formula_size = formula_spec
            else:
                formula, formula_size = formula_spec, fontsize
            ax.text(x, y + y_offset, formula, ha="left", va="center", fontsize=formula_size, color=INK)


def graph_cluster(ax: Axes, center: tuple[float, float], radius: float) -> None:
    cx, cy = center
    nodes = (
        (-0.78, 0.34, 0), (-0.36, 0.70, 1), (0.05, 0.32, 2), (0.54, 0.64, 3),
        (-0.66, -0.40, 2), (-0.18, -0.12, 0), (0.30, -0.36, 1), (0.76, -0.02, 3),
    )
    query = 5
    edges = ((0, 1), (1, 2), (2, 3), (0, 4), (0, 5), (1, 5), (2, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7))
    positions = [(cx + dx * radius, cy + dy * radius) for dx, dy, _ in nodes]
    for i, j in edges:
        x1, y1 = positions[i]
        x2, y2 = positions[j]
        incident = query in (i, j)
        ax.plot(
            (x1, x2),
            (y1, y2),
            color=TEAL if incident else LINE,
            linewidth=1.35 if incident else 0.65,
            alpha=0.92 if incident else 0.70,
            zorder=3,
        )
    for idx, ((x, y), (_, _, modality)) in enumerate(zip(positions, nodes)):
        ax.add_patch(
            Circle(
                (x, y),
                radius * (0.16 if idx == query else 0.12),
                facecolor=MODALITIES[modality][1],
                edgecolor=INK if idx == query else WHITE,
                linewidth=1.0 if idx == query else 0.6,
                zorder=6,
            )
        )
    ax.add_patch(Circle((cx - radius * 0.06, cy - radius * 0.02), radius * 0.62, fill=False, edgecolor=TEAL, linewidth=1.1, linestyle="--", zorder=4))
    ax.text(cx - radius * 0.05, cy + radius * 0.77, r"aligned local $\mathcal{N}(i)$", ha="center", va="bottom", fontsize=7.8, color=TEAL)
    qx, qy = positions[query]
    ax.text(qx, qy - radius * 0.25, "query", ha="center", va="top", fontsize=7.0, color=INK)


def draw_gim() -> Figure:
    fig, ax = canvas()
    frame(
        ax,
        "Fine-grained graph interaction · FG-GIM",
        r"L3–L5 · sparse aligned $\mathcal{N}(i)$ · 4 heads",
        color=GREEN,
        pale=GREEN_PALE,
    )

    section_label(ax, 0.105, 0.850, "1", "Inputs", color=BLUE)
    input_ys = (0.790, 0.710, 0.630, 0.550)
    for y, (name, color) in zip(input_ys, MODALITIES):
        modality_tensor(ax, 0.050, y - 0.026, 0.050, 0.052, color=color)
        ax.text(0.108, y, name, ha="left", va="center", fontsize=8.5, fontweight="semibold", color=INK)
        arrow(ax, (0.150, y), (0.182, 0.670), color=color, width=0.8)

    section_label(ax, 0.314, 0.850, "2", "Pool + project", color=BLUE)
    pictorial_box(ax, (0.185, 0.635), 0.115, 0.075, "AvgPool\n+ Flatten", face=TEAL_PALE, edge=TEAL, icon="pool", fontsize=7.4)
    dimension_badge(ax, 0.242, 0.605, r"$C_l\!\times\!N$, $N=H_l'W_l'D_l'$", color=TEAL)
    arrow(ax, (0.303, 0.673), (0.327, 0.673), color=TEAL)
    pictorial_box(ax, (0.330, 0.635), 0.112, 0.075, "Transpose\nProject $W$", face=ROSE_PALE, edge=ROSE, icon="project", fontsize=7.2)
    dimension_badge(ax, 0.386, 0.605, r"$N\times C_l\rightarrow N\times C'$", color=ROSE)
    for idx, (_, color) in enumerate(MODALITIES):
        for node in range(3):
            ax.add_patch(Circle((0.350 + node * 0.018, 0.570 - idx * 0.012), 0.0045, facecolor=color, edgecolor=WHITE, linewidth=0.25, zorder=8))

    section_label(ax, 0.545, 0.850, "3", "Local graph", color=GREEN)
    arrow(ax, (0.445, 0.673), (0.472, 0.673), color=ROSE)
    graph_cluster(ax, (0.545, 0.675), 0.085)
    dimension_badge(ax, 0.545, 0.555, r"$|\mathcal{V}|=MN$ · sparse $\mathcal{N}(i)$", color=GREEN)
    ax.text(
        0.545,
        0.515,
        r"query voxel $\leftrightarrow$ aligned cross-modal neighbors",
        ha="center",
        va="center",
        fontsize=7.0,
        color=MUTED,
    )

    section_label(ax, 0.728, 0.850, "4", "4-head GAT", color=PURPLE)
    arrow(ax, (0.620, 0.675), (0.657, 0.675), color=GREEN)
    ax.add_patch(Rectangle((0.655, 0.610), 0.145, 0.135, facecolor=PURPLE_PALE, edgecolor=PURPLE, linewidth=0.85, zorder=4))
    for head in range(4):
        hy = 0.625 + head * 0.027
        rounded_box(ax, (0.668, hy), 0.070, 0.020, f"head {head + 1}", face=WHITE, edge=PURPLE, fontsize=7.0, radius=0.005)
        ax.plot((0.741, 0.758), (hy + 0.010, 0.677), color=PURPLE, linewidth=0.55, zorder=5)
    arrow(ax, (0.758, 0.677), (0.762, 0.677), color=PURPLE, width=0.55)
    compact_operator(ax, (0.778, 0.677), "C", color=PURPLE)

    section_label(ax, 0.875, 0.850, "5", "Reconstruct", color=AMBER)
    arrow(ax, (0.794, 0.675), (0.812, 0.675), color=PURPLE)
    pictorial_box(ax, (0.812, 0.625), 0.102, 0.105, "Split ×M\nUpsample\n1×1×1 Conv", face=ROSE_PALE, edge=ROSE, icon="reconstruct", fontsize=6.7)
    dimension_badge(ax, 0.863, 0.760, r"$N\times C'\rightarrow C_l\times H_l\times W_l\times D_l$", color=ROSE)
    compact_operator(ax, (0.950, 0.675), "+", color=AMBER)
    arrow(ax, (0.916, 0.675), (0.934, 0.675), color=ROSE)
    path_arrow(
        ax,
        [(0.125, 0.535), (0.125, 0.330), (0.965, 0.330), (0.965, 0.620), (0.950, 0.647)],
        color=LINE,
        width=0.65,
    )
    ax.text(0.545, 0.315, r"per-modality residual: $X_m^l$", ha="center", va="top", fontsize=8.0, color=MUTED)
    tensor(ax, (0.895, 0.510), color="#82BD78", label="", small=True)
    ax.text(0.9225, 0.495, "Refined\n" + r"$\tilde X_m^l$", ha="center", va="top", fontsize=9.0, linespacing=0.90, color=INK)
    arrow(ax, (0.950, 0.647), (0.928, 0.590), color=AMBER)

    staged_equation_panel(
        ax,
        [
            (
                "02 · Node formation",
                [
                    (r"$Z_m^l=\phi(X_m^l)\in\mathbb{R}^{C_l\times N}$", 11.3),
                    r"$h_{m,i}=Wz_{m,i}$",
                ],
                BLUE,
            ),
            (
                "03–04 · Cross-modal attention",
                [
                    r"$e_{(m,i),(n,j)}=\sigma\!\left(\mathbf{a}^{\top}[h_{m,i}\Vert h_{n,j}]\right)$",
                    r"$\alpha_{(m,i),(n,j)}=\dfrac{\exp(e_{(m,i),(n,j)})}{\sum_{(n′,j′)\in\mathcal{N}(i)}\exp(e_{(m,i),(n′,j′)})}$",
                ],
                PURPLE,
            ),
            (
                "05 · Update + residual",
                [
                    r"$\hat z_{m,i}=\sum_{(n,j)\in\mathcal{N}(i)}\alpha_{(m,i),(n,j)}Wz_{n,j}$",
                    r"$\tilde X_m^l=X_m^l+\psi(\hat Z_m^l)$",
                ],
                AMBER,
            ),
        ],
        color=GREEN,
        note=r"$\sigma=\mathrm{LeakyReLU}$ · same order as the modules above",
        fontsize=8.3,
        y_offset=0.025,
    )
    return fig


def draw_transformer(ax: Axes, x: float, y: float, width: float, height: float) -> None:
    ax.add_patch(Rectangle((x, y), width, height, facecolor=PURPLE_PALE, edgecolor=PURPLE, linewidth=0.90, zorder=3))
    ax.text(x + width / 2, y + height - 0.014, "Pre-LN Transformer ×2", ha="center", va="top", fontsize=8.0, fontweight="semibold", color=PURPLE)

    top_y = y + height * 0.62
    rounded_box(ax, (x + 0.014, top_y - 0.025), 0.040, 0.050, "LN", face=WHITE, edge=PURPLE, fontsize=7.7)
    qkv_x = x + 0.070
    for idx, label in enumerate(("Q", "K", "V")):
        qkv_y = top_y + 0.038 - idx * 0.038
        rounded_box(ax, (qkv_x, qkv_y - 0.014), 0.031, 0.028, label, face=BLUE_PALE, edge=BLUE, fontsize=7.0, radius=0.004)
        arrow(ax, (x + 0.057, top_y), (qkv_x - 0.003, qkv_y), color=BLUE, width=0.55)
    attention_matrix(ax, x + 0.120, top_y - 0.040, size=0.080)
    arrow(ax, (qkv_x + 0.034, top_y + 0.020), (x + 0.117, top_y + 0.012), color=PURPLE, width=0.55)
    rounded_box(ax, (x + 0.205, top_y - 0.027), 0.055, 0.054, "Attn·V\n+ Proj", face=BLUE_PALE, edge=BLUE, fontsize=7.0)
    arrow(ax, (x + 0.193, top_y), (x + 0.202, top_y), color=PURPLE, width=0.7)
    compact_operator(ax, (x + width - 0.025, top_y), "+", color=PURPLE)
    arrow(ax, (x + 0.263, top_y), (x + width - 0.043, top_y), color=PURPLE, width=0.7)
    path_arrow(ax, [(x + 0.006, top_y), (x + 0.006, top_y + 0.070), (x + width - 0.025, top_y + 0.070), (x + width - 0.025, top_y + 0.028)], color=LINE, width=0.65)

    bottom_y = y + height * 0.22
    # The first residual produces T′, which then drives both the pre-LN MLP
    # branch and the second residual path in the manuscript equations.
    path_arrow(
        ax,
        [
            (x + width - 0.025, top_y - 0.028),
            (x + width - 0.025, bottom_y + 0.036),
            (x + 0.025, bottom_y + 0.036),
            (x + 0.025, bottom_y),
            (x + 0.032, bottom_y),
        ],
        color=PURPLE,
        width=0.75,
    )
    ax.text(x + 0.026, bottom_y + 0.045, "T′", ha="center", va="bottom", fontsize=6.8, color=PURPLE, style="italic")
    rounded_box(ax, (x + 0.035, bottom_y - 0.025), 0.045, 0.050, "LN", face=WHITE, edge=PURPLE, fontsize=7.7)
    arrow(ax, (x + 0.083, bottom_y), (x + 0.105, bottom_y), color=PURPLE, width=0.7)
    rounded_box(ax, (x + 0.110, bottom_y - 0.025), 0.115, 0.050, "MLP · GELU · MLP", face=CORAL_PALE, edge=CORAL, fontsize=7.0)
    compact_operator(ax, (x + width - 0.045, bottom_y), "+", color=PURPLE)
    arrow(ax, (x + 0.228, bottom_y), (x + width - 0.063, bottom_y), color=PURPLE, width=0.7)
    path_arrow(ax, [(x + 0.025, bottom_y), (x + 0.025, bottom_y - 0.050), (x + width - 0.045, bottom_y - 0.050), (x + width - 0.045, bottom_y - 0.028)], color=LINE, width=0.65)
    arrow(ax, (x + width - 0.029, bottom_y), (x + width, bottom_y), color=PURPLE, width=0.75)
    ax.text(x + width - 0.010, bottom_y + 0.014, "T″", ha="center", va="bottom", fontsize=6.8, color=PURPLE, style="italic")


def compact_operator(ax: Axes, center: tuple[float, float], symbol: str, *, color: str) -> None:
    """Draw a physically near-circular residual operator on the wide canvas."""
    x, y = center
    ax.add_patch(
        Ellipse(
            (x, y),
            width=0.030,
            height=0.054,
            facecolor=WHITE,
            edgecolor=color,
            linewidth=1.4,
            zorder=7,
        )
    )
    ax.text(x, y, symbol, ha="center", va="center", fontsize=11.0, fontweight="bold", color=color, zorder=8)


def draw_gfm() -> Figure:
    fig, ax = canvas()
    frame(
        ax,
        "Coarse-grained global fusion · CG-GFM",
        "bottleneck · global MHSA · 8 heads × 2 blocks",
        color=PURPLE,
        pale=PURPLE_PALE,
    )

    section_label(ax, 0.100, 0.850, "1", "Inputs", color=BLUE)
    ys = (0.790, 0.720, 0.650, 0.580)
    for y, (name, color) in zip(ys, MODALITIES):
        modality_tensor(ax, 0.045, y - 0.022, 0.050, 0.044, color=color)
        ax.text(0.102, y, name, ha="left", va="center", fontsize=8.5, fontweight="semibold", color=INK)
        arrow(ax, (0.140, y), (0.175, y), color=color, width=0.8)

    section_label(ax, 0.302, 0.850, "2", "Patch tokens", color=BLUE)
    ax.add_patch(Rectangle((0.180, 0.552), 0.122, 0.265, facecolor="#F8FAFA", edgecolor=TEAL, linewidth=0.9, zorder=4))
    for idx, (y, (_, color)) in enumerate(zip(ys, MODALITIES)):
        if idx:
            ax.plot((0.190, 0.292), (y + 0.035, y + 0.035), color="#D9E2E1", linewidth=0.45, zorder=5)
        ax.text(0.241, y, r"PatchEmbed $+P_m$", ha="center", va="center", fontsize=8.0, color=INK, zorder=6)
        arrow(ax, (0.305, y), (0.330, y), color=color, width=0.8)
        token_row(ax, (0.333, y - 0.015), color, count=4)
    dimension_badge(ax, 0.376, 0.545, r"each $T_m: N\times E$", color=PURPLE)

    section_label(ax, 0.455, 0.850, "3", "Concatenate", color=PURPLE)
    compact_operator(ax, (0.455, 0.685), "C", color=PURPLE)
    for y, (_, color) in zip(ys, MODALITIES):
        arrow(ax, (0.432, y), (0.438, 0.685), color=color, width=0.7)
    dimension_badge(ax, 0.455, 0.625, r"$MN\times E$", color=PURPLE)
    arrow(ax, (0.483, 0.685), (0.515, 0.685), color=PURPLE)

    section_label(ax, 0.650, 0.850, "4", "Global attention", color=PURPLE)
    draw_transformer(ax, 0.500, 0.515, 0.300, 0.290)

    section_label(ax, 0.880, 0.850, "5", "Reconstruct", color=AMBER)
    path_arrow(ax, [(0.800, 0.579), (0.810, 0.579), (0.810, 0.685), (0.817, 0.685)], color=PURPLE, width=0.75)
    pictorial_box(
        ax,
        (0.820, 0.630),
        0.120,
        0.110,
        "Split ×M\nUnpatch\n+ Reshape",
        face=AMBER_PALE,
        edge=AMBER,
        icon="reconstruct",
        fontsize=7.0,
    )
    for idx, (_, color) in enumerate(MODALITIES):
        x = 0.785 + idx * 0.050
        modality_tensor(ax, x, 0.475, 0.035, 0.075, color=color)
        arrow(ax, (0.878, 0.627), (x + 0.017, 0.553), color=color, width=0.7)
    ax.text(0.872, 0.445, r"$\{\tilde X_m^{out}\}_{m=1}^{M}$", ha="center", va="top", fontsize=8.1, color=INK, zorder=20)
    dimension_badge(ax, 0.875, 0.770, r"$M\times(N\times E)$", color=AMBER)
    staged_equation_panel(
        ax,
        [
            (
                "02–03 · Token sequence",
                [
                    r"$T_m=\mathrm{PatchEmbed}(\tilde X_m)+P_m$",
                    r"$T=[T_1\Vert T_2\Vert\cdots\Vert T_M]$",
                ],
                TEAL,
            ),
            (
                "04 · Global attention",
                [
                    r"$\mathrm{Attention}(Q,K,V)=\mathrm{Softmax}\!\left(\dfrac{QK^{\top}}{\sqrt{d}}\right)V$",
                    r"$T'=\mathrm{MHSA}(\mathrm{LN}(T))+T$",
                ],
                PURPLE,
            ),
            (
                "04–05 · Update + reshape",
                [
                    r"$T''=\mathrm{MLP}(\mathrm{LN}(T'))+T'$",
                    r"$\{T_m''\}=\mathrm{Split}(T''),\ \tilde X_m^{out}=\mathrm{Reshape}(T_m'')$",
                ],
                ROSE,
            ),
        ],
        color=PURPLE,
        note="global cross-modal token interaction",
        fontsize=8.3,
        y_offset=0.090,
    )
    return fig


def draw_fgfm() -> Figure:
    fig, ax = canvas()
    frame(
        ax,
        "Frequency-decoupled fusion · FDFM",
        r"three shallow–deep pairs · $i=1,2,3$",
        color=AMBER,
        pale=AMBER_PALE,
    )

    for x, label, color in (
        (0.180, "01 · Decompose", BLUE),
        (0.500, "02 · Semantic gate", AMBER),
        (0.820, "03 · Modulate + reconstruct", CORAL),
    ):
        ax.text(x, 0.867, label, ha="center", va="center", fontsize=7.0, fontweight="semibold", color=color, zorder=12)
        ax.plot((x - 0.066, x + 0.066), (0.852, 0.852), color=color, linewidth=0.55, alpha=0.85, zorder=11)

    ax.add_patch(Rectangle((0.035, 0.675), 0.930, 0.170, facecolor="#FFFDFC", edgecolor=AMBER, linewidth=0.75, zorder=1))
    ax.add_patch(Rectangle((0.035, 0.370), 0.930, 0.260, facecolor="#FCFEFF", edgecolor=BLUE, linewidth=0.75, zorder=1))
    ax.text(0.500, 0.825, "Deep semantic path · low-frequency guidance", ha="center", va="center", fontsize=9.0, fontweight="semibold", color=AMBER)
    ax.text(0.500, 0.610, "Shallow structural path · boundary detail", ha="center", va="center", fontsize=9.0, fontweight="semibold", color=BLUE)

    tensor(ax, (0.060, 0.715), color="#758B9F", label="", small=False)
    ax.text(0.094, 0.708, r"$F_d^i$", ha="center", va="top", fontsize=8.2, color=INK)
    arrow(ax, (0.142, 0.760), (0.190, 0.760), color=AMBER)
    pictorial_box(ax, (0.195, 0.723), 0.095, 0.070, "AvgPool", face=AMBER_PALE, edge=AMBER, icon="pool", fontsize=7.5)
    arrow(ax, (0.293, 0.760), (0.312, 0.760), color=AMBER)
    feature_map_icon(ax, 0.315, 0.728, mode="smooth", color=AMBER, label=r"$F_d^{low}$", size=0.064)
    arrow(ax, (0.382, 0.760), (0.410, 0.760), color=AMBER)
    pictorial_box(ax, (0.415, 0.723), 0.095, 0.070, "3×3×3\nConv", face=CORAL_PALE, edge=CORAL, icon="conv", fontsize=7.5)
    arrow(ax, (0.513, 0.760), (0.545, 0.760), color=CORAL)
    pictorial_box(ax, (0.550, 0.723), 0.075, 0.070, "tanh", face=AMBER_PALE, edge=AMBER, icon="tanh", fontsize=7.4)
    arrow(ax, (0.628, 0.760), (0.665, 0.760), color=AMBER)
    feature_map_icon(ax, 0.670, 0.728, mode="gate", color=AMBER, label=r"gate $G$", size=0.064)
    ax.text(0.587, 0.708, r"$G\in[-1,1]$", ha="center", va="top", fontsize=7.6, color=AMBER, style="italic")

    # The semantic gate is spatially aligned before it modulates the shallow
    # detail branch. A single orthogonal guide keeps that operation legible
    # without introducing a UI-style callout.
    ax.text(0.698, 0.653, "spatially align", ha="center", va="center", fontsize=6.7, color=BLUE, style="italic", zorder=7)

    tensor(ax, (0.060, 0.490), color="#61A5D8", label="", small=False)
    ax.text(0.094, 0.483, r"$F_s^i$", ha="center", va="top", fontsize=8.2, color=INK)
    arrow(ax, (0.142, 0.535), (0.190, 0.535), color=BLUE)
    pictorial_box(ax, (0.195, 0.498), 0.095, 0.070, "AvgPool", face=BLUE_PALE, edge=BLUE, icon="pool", fontsize=7.5)
    arrow(ax, (0.293, 0.535), (0.312, 0.535), color=BLUE)
    feature_map_icon(ax, 0.315, 0.503, mode="smooth", color=BLUE, label=r"$F_s^{low}$", size=0.064)

    compact_operator(ax, (0.415, 0.535), "−", color=BLUE)
    arrow(ax, (0.382, 0.535), (0.399, 0.535), color=BLUE)
    ax.text(0.415, 0.582, r"$F_s^i-F_s^{low}$", ha="center", va="top", fontsize=8.2, color=BLUE)
    arrow(ax, (0.431, 0.535), (0.462, 0.535), color=CORAL)
    feature_map_icon(ax, 0.465, 0.503, mode="edge", color=CORAL, label=r"$F_s^{high}$", size=0.064)

    compact_operator(ax, (0.600, 0.535), r"$\odot$", color=CORAL)
    arrow(ax, (0.532, 0.535), (0.584, 0.535), color=CORAL)
    path_arrow(
        ax,
        [(0.734, 0.760), (0.7945, 0.760), (0.7945, 0.638), (0.600, 0.638), (0.600, 0.563)],
        color=AMBER,
        width=0.85,
        style="--",
    )

    compact_operator(ax, (0.775, 0.535), "+", color=AMBER)
    arrow(ax, (0.616, 0.535), (0.759, 0.535), color=CORAL)
    path_arrow(ax, [(0.347, 0.500), (0.347, 0.385), (0.775, 0.385), (0.775, 0.507)], color=BLUE, width=0.85)
    refined_feature_icon(ax, 0.875, 0.499, size=0.072)
    arrow(ax, (0.791, 0.535), (0.872, 0.535), color=AMBER)

    staged_equation_panel(
        ax,
        [
            (
                "01 · Pair + decompose",
                [
                    r"$F_s^i=F_i,\quad F_d^i=F_{i+3},\quad i=1,2,3$",
                    r"$F_s^{low}=\mathrm{AvgPool}(F_s^i)$",
                    r"$F_s^{high}=F_s^i-F_s^{low}$",
                ],
                BLUE,
            ),
            (
                "02 · Semantic gate",
                [
                    r"$F_d^{low}=\mathrm{AvgPool}(F_d^i)$",
                    r"$G=\tanh(\mathrm{Conv}(F_d^{low}))$",
                ],
                AMBER,
            ),
            (
                "03 · Modulate + reconstruct",
                [
                    r"$\hat F_s=F_s^{high}\odot G$",
                    r"$\tilde F_s=F_s^{low}+\hat F_s$",
                ],
                CORAL,
            ),
        ],
        color=AMBER,
        note="manuscript formulation · low-pass base + gated high-frequency detail",
        fontsize=8.3,
        y_offset=0.050,
    )
    return fig


def export(fig: Figure, output_dir: Path, stem: str, *, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.png",
        output_dir / f"{stem}.tiff",
    ]
    title = stem.replace("_", " ")
    fig.savefig(outputs[0], format="svg", metadata={"Title": title, "Creator": "Matplotlib"})
    fig.savefig(outputs[1], format="pdf", metadata={"Title": title, "Creator": "Matplotlib"})
    fig.savefig(outputs[2], format="png", dpi=300, facecolor=WHITE)
    fig.savefig(outputs[3], format="tiff", dpi=dpi, facecolor=WHITE, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("Paper/figures/dgcmfnet_unified_v1"))
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure()
    figures = (
        ("01_gim_detailed", draw_gim()),
        ("02_gfm_detailed", draw_gfm()),
        ("03_fdfm_detailed", draw_fgfm()),
    )
    for stem, fig in figures:
        for output in export(fig, args.output_dir, stem, dpi=args.dpi):
            print(output)


if __name__ == "__main__":
    main()
