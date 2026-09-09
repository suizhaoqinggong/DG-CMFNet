#!/usr/bin/env python3
"""Draw three standalone, paper-faithful module figures for DG-CMFNet.

One figure per module, each self-contained with a position strip, stage
badges, a detailed data-flow diagram, a novelty line, and the exact paper
equations transcribed from ``Paper/main.tex``:

- FG-GIM, Fine-grained Graph Interaction Module (Sec. 3.3)
- CG-GFM, Coarse-grained Global Fusion Module (Sec. 3.4)
- FDFM, Frequency-decoupled Fusion Module (Sec. 3.5)
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-dgcmfnet-modules"))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

FIG_W_IN = 12.5
FIG_H_IN = 7.2

INK = "#1F2A33"
MUTED = "#5B6770"
LINE = "#8A97A1"
WHITE = "#FFFFFF"

GREEN = "#2E7D4F"
GREEN_PALE = "#F0F6F1"
PURPLE = "#6A4EA0"
PURPLE_PALE = "#F4F1F9"
AMBER = "#A66F14"
AMBER_PALE = "#FAF4E7"
CORAL = "#B34E42"
CORAL_PALE = "#FBF1EF"
BLUE = "#3B6F9E"
BLUE_PALE = "#EFF4F9"
SLATE = "#5D7386"

GRAY_FILL = "#F6F8F9"
GRAY_EDGE = "#D5DCE1"
GRAY_TEXT = "#9AA5AC"

MODALITIES = (
    ("T1", "#3E86E0"),
    ("T1ce", "#43A15F"),
    ("T2", "#8F4FD0"),
    ("FLAIR", "#F2A25B"),
)

STRIP_STEPS = (
    (0.026, 0.150, "Multi-modal MRI", "T1 · T1ce · T2 · FLAIR"),
    (0.172, 0.398, "Shared 3D Encoder ($L_1$–$L_5$)", "FG-GIM (a) at $L_3$–$L_5$: voxel-level graph interaction"),
    (0.420, 0.580, "Bottleneck", "CG-GFM (b): global patch-token attention"),
    (0.602, 0.828, "Shared 3D Decoder", "FDFM (c) on shallow–deep pairs $i=1,2,3$"),
    (0.850, 0.974, "Segmentation", "1$\\times$1$\\times$1 conv + softmax"),
)
STRIP_FOCUS = {
    0: (GREEN_PALE, GREEN, GREEN),
    1: (PURPLE_PALE, PURPLE, PURPLE),
    2: (AMBER_PALE, AMBER, AMBER),
}


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "stixsans",
            "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
            "font.size": 9.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "savefig.facecolor": WHITE,
        }
    )


def text(ax, xy, value, *, fontsize, color=INK, weight="normal", ha="center", va="center",
         zorder=9, bbox=None, style="normal"):
    ax.text(
        xy[0], xy[1], value,
        fontsize=fontsize, color=color, fontweight=weight, ha=ha, va=va,
        zorder=zorder, linespacing=1.18, bbox=bbox, fontstyle=style,
    )


def box(ax, xy, width, height, label, *, face, edge, fontsize=9.2, weight="normal",
        lw=0.95, text_color=INK, radius=0.003, zorder=5, label_dy=0.0):
    ax.add_patch(FancyBboxPatch(
        xy, width, height,
        boxstyle=f"round,pad=0.0012,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder,
    ))
    text(ax, (xy[0] + width / 2, xy[1] + height / 2 + label_dy), label,
         fontsize=fontsize, weight=weight, color=text_color, zorder=zorder + 1)


def arrow(ax, start, end, *, color=INK, lw=1.15, zorder=4, mutation=9.0):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=mutation, color=color,
        linewidth=lw, shrinkA=1.2, shrinkB=1.2, zorder=zorder,
    ))


def polyline(ax, points, *, color, lw=1.0, head=True, zorder=4):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=lw, zorder=zorder, solid_capstyle="round")
    if head:
        arrow(ax, points[-2], points[-1], color=color, lw=lw, zorder=zorder)


def circle_marker(ax, center, symbol, *, color, r_in=0.085, fontsize=9.5, lw=1.0,
                  fill=WHITE, zorder=7):
    ax.add_patch(Ellipse(
        center, width=2 * r_in / FIG_W_IN, height=2 * r_in / FIG_H_IN,
        facecolor=fill, edgecolor=color, linewidth=lw, zorder=zorder,
    ))
    if symbol:
        text(ax, center, symbol, fontsize=fontsize, weight="bold", color=color, zorder=zorder + 1)


def tensor(ax, left, bottom, *, color, w_in=0.34, h_in=0.44, zorder=6):
    w, h = w_in / FIG_W_IN, h_in / FIG_H_IN
    dx, dy = 0.030 / FIG_W_IN, 0.030 / FIG_H_IN
    for offset in (2, 1, 0):
        ax.add_patch(Rectangle(
            (left + offset * dx, bottom + offset * dy), w, h,
            facecolor=color if offset == 0 else WHITE, edgecolor=color,
            linewidth=0.9, alpha=1.0 if offset == 0 else 0.85, zorder=zorder - offset,
        ))
    for frac in (1.0 / 3.0, 2.0 / 3.0):
        ax.plot([left + w * frac, left + w * frac], [bottom, bottom + h],
                color=WHITE, linewidth=0.6, alpha=0.9, zorder=zorder + 0.5)
        ax.plot([left, left + w], [bottom + h * frac, bottom + h * frac],
                color=WHITE, linewidth=0.6, alpha=0.9, zorder=zorder + 0.5)
    return (left + w / 2, bottom + h / 2)


def token_row(ax, left, cy, color, *, count=4, w_in=0.10, h_in=0.18, gap_in=0.035,
              dots=True, zorder=6):
    w, h, gap = w_in / FIG_W_IN, h_in / FIG_H_IN, gap_in / FIG_W_IN
    for idx in range(count):
        ax.add_patch(Rectangle(
            (left + idx * (w + gap), cy - h / 2), w, h,
            facecolor=color, edgecolor=color, linewidth=0.7, zorder=zorder,
        ))
    end = left + count * (w + gap)
    if dots:
        text(ax, (end + 0.010, cy), r"$\cdots$", fontsize=9.0, color=MUTED, ha="left")
        end += 0.026
    return end


def glyph_lowfreq(ax, cx, cy, *, color, w_in=0.46, h_in=0.44, zorder=5):
    w, h = w_in / FIG_W_IN, h_in / FIG_H_IN
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.001,rounding_size=0.005",
        facecolor="#F4F7F9", edgecolor=color, linewidth=0.9, zorder=zorder,
    ))
    for k, frac in enumerate((0.66, 0.36)):
        ax.add_patch(Ellipse(
            (cx, cy), width=w * frac, height=h * frac * 1.35,
            facecolor=color, alpha=0.30 - 0.12 * k, edgecolor="none", zorder=zorder + 1,
        ))


def glyph_highfreq(ax, cx, cy, *, color, w_in=0.46, h_in=0.44, zorder=5):
    w, h = w_in / FIG_W_IN, h_in / FIG_H_IN
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.001,rounding_size=0.005",
        facecolor="#FDF6F4", edgecolor=color, linewidth=0.9, zorder=zorder,
    ))
    xs = [cx + w * f for f in (-0.30, -0.15, 0.0, 0.15, 0.30)]
    ys = [cy + h * f for f in (0.14, -0.16, 0.18, -0.14, 0.16)]
    ax.plot(xs, ys, color=color, linewidth=1.3, zorder=zorder + 1)
    ax.plot([cx - w * 0.30, cx - w * 0.14], [cy - h * 0.26, cy - h * 0.10],
            color=color, linewidth=1.0, alpha=0.55, zorder=zorder + 1)
    ax.plot([cx + w * 0.14, cx + w * 0.30], [cy + h * 0.26, cy + h * 0.10],
            color=color, linewidth=1.0, alpha=0.55, zorder=zorder + 1)


def glyph_gate(ax, cx, cy, *, color, w_in=0.50, h_in=0.44, zorder=5):
    w, h = w_in / FIG_W_IN, h_in / FIG_H_IN
    levels = ((0.15, 0.45, 0.25), (0.55, 0.85, 0.35), (0.25, 0.50, 0.70))
    cw, ch = w / 3.0, h / 3.0
    ax.add_patch(Rectangle(
        (cx - w / 2, cy - h / 2), w, h, facecolor=WHITE, edgecolor=color,
        linewidth=0.9, zorder=zorder,
    ))
    for row in range(3):
        for col in range(3):
            ax.add_patch(Rectangle(
                (cx - w / 2 + col * cw, cy - h / 2 + (2 - row) * ch), cw, ch,
                facecolor=color, alpha=levels[row][col], edgecolor=WHITE, linewidth=0.6,
                zorder=zorder + 1,
            ))


def new_figure():
    configure()
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), facecolor=WHITE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    return fig, ax


def draw_strip(ax, focus: int) -> None:
    cy = 0.941
    for k, (x0, x1, main_label, sub_label) in enumerate(STRIP_STEPS):
        if k - 1 in STRIP_FOCUS:
            face, edge, sub_color = WHITE, STRIP_FOCUS[k - 1][1], STRIP_FOCUS[k - 1][2]
            main_color, lw, weight = INK, 1.4, "bold"
        else:
            face, edge, sub_color = GRAY_FILL, GRAY_EDGE, GRAY_TEXT
            main_color, lw, weight = MUTED, 0.9, "normal"
        box(ax, (x0, cy - 0.031), x1 - x0, 0.062, main_label,
            face=face, edge=edge, fontsize=9.2, lw=lw, text_color=main_color,
            weight=weight, radius=0.0015, label_dy=0.011)
        text(ax, ((x0 + x1) / 2, cy - 0.0175), sub_label, fontsize=7.4,
             color=sub_color)
        if k < len(STRIP_STEPS) - 1:
            arrow(ax, (x1 + 0.004, cy), (STRIP_STEPS[k + 1][0] - 0.004, cy),
                  color=INK, lw=1.0, mutation=8.0)


def draw_title(ax, value, subtitle, *, color):
    text(ax, (0.016, 0.885), value, fontsize=14.5, weight="bold", color=color, ha="left")
    text(ax, (0.984, 0.887), subtitle, fontsize=9.0, color=MUTED, ha="right", style="italic")
    ax.plot([0.016, 0.984], [0.8665, 0.8665], color=color, linewidth=1.1, zorder=3,
            solid_capstyle="butt")


def draw_badge(ax, x, number, caption):
    circle_marker(ax, (x, 0.845), str(number), color=INK, r_in=0.080, fontsize=9.0, lw=1.0)
    text(ax, (x + 0.019, 0.845), caption.upper(), fontsize=7.6, color=MUTED, ha="left")


def draw_equations(ax, *, color, header, columns, fontsize=10.0):
    ax.add_patch(FancyBboxPatch(
        (0.013, 0.015), 0.974, 0.200,
        boxstyle="round,pad=0.001,rounding_size=0.0015",
        facecolor=WHITE, edgecolor="#C9D2D8", linewidth=0.9, zorder=2,
    ))
    ax.add_patch(Rectangle(
        (0.013, 0.015), 0.0045, 0.200, facecolor=color, edgecolor="none", zorder=3,
    ))
    text(ax, (0.033, 0.190), header, fontsize=7.8, weight="bold", color=color, ha="left")
    ys = (0.148, 0.089, 0.034)
    for col, lines in enumerate(columns):
        x = 0.035 + col * 0.485
        for y, value in zip(ys, lines):
            ax.text(x, y, value, fontsize=fontsize, color=INK, ha="left",
                    va="center", zorder=9, usetex=True)


def draw_novelty(ax, value, *, color):
    ax.add_patch(Rectangle((0.033, 0.2298), 0.0072, 0.0104, facecolor=color,
                           edgecolor="none", zorder=6))
    text(ax, (0.049, 0.235), "NOVELTY", fontsize=8.2, weight="bold", color=color, ha="left")
    text(ax, (0.104, 0.235), value, fontsize=9.6, color=INK, ha="left")


# ---------------------------------------------------------------------------
# Figure 1: FG-GIM
# ---------------------------------------------------------------------------

def figure_gim() -> Figure:
    fig, ax = new_figure()
    draw_strip(ax, focus=0)
    draw_title(
        ax,
        "(a) FG-GIM · Fine-grained Graph Interaction Module",
        "encoder stages $L_3$–$L_5$ · voxel-level cross-modal interaction",
        color=GREEN,
    )
    draw_badge(ax, 0.055, 1, "pool features to graph nodes")
    draw_badge(ax, 0.375, 2, "build multi-modal graph & attend")
    draw_badge(ax, 0.735, 3, "project, attend, reconstruct & fuse")

    # -- Stage 1: modality features -> pooled nodes --------------------------
    for k, (name, color) in enumerate(MODALITIES):
        cy = 0.800 - k * 0.070
        tensor(ax, 0.035, cy - 0.028, color=color, w_in=0.32, h_in=0.40)
        text(ax, (0.066, cy), f"{name} · $X_{k + 1}^l$", fontsize=8.5, ha="left")
    ax.plot([0.150, 0.150], [0.562, 0.828], color=LINE, linewidth=1.0, zorder=3)
    for k in range(4):
        cy = 0.800 - k * 0.070
        ax.plot([0.142, 0.150], [cy, cy], color=LINE, linewidth=1.0, zorder=3)
    arrow(ax, (0.150, 0.695), (0.163, 0.695), color=GREEN)
    box(ax, (0.165, 0.665), 0.140, 0.060, "Adaptive AvgPool\n+ Flatten  $\\phi(\\cdot)$",
        face=GREEN_PALE, edge=GREEN, fontsize=9.2, weight="bold", text_color=GREEN)
    arrow(ax, (0.235, 0.665), (0.235, 0.637), color=GREEN)
    ax.add_patch(FancyBboxPatch(
        (0.168, 0.455), 0.134, 0.180,
        boxstyle="round,pad=0.001,rounding_size=0.004",
        facecolor="#FAFBFC", edgecolor="#D9E2E8", linewidth=0.9, zorder=3,
    ))
    for row in range(4):
        for col in range(6):
            _, color = MODALITIES[(row + col) % 4]
            ax.add_patch(Ellipse(
                (0.180 + col * 0.023, 0.610 - row * 0.044),
                width=0.070 / FIG_W_IN, height=0.070 / FIG_H_IN,
                facecolor=color, edgecolor="none", zorder=5,
            ))
    text(ax, (0.235, 0.428),
         "$Z_m^l=\\phi(X_m^l)\\in\\mathbb{R}^{N\\times C_l}$\n"
         "$N=H'_l{\\times}W'_l{\\times}D'_l$ nodes · one row per node",
         fontsize=8.4, color=MUTED)

    # -- Stage 2: graph + attention inset ------------------------------------
    nodes = [
        (0.375, 0.760, 0), (0.428, 0.782, 1), (0.482, 0.752, 2), (0.538, 0.778, 3), (0.592, 0.748, 0),
        (0.372, 0.642, 1), (0.426, 0.612, 2), (0.484, 0.652, 3), (0.540, 0.618, 0), (0.590, 0.648, 1),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (8, 9),
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9), (1, 7), (2, 8), (2, 6),
    ]
    for i, j in edges:
        x1, y1, _ = nodes[i]
        x2, y2, _ = nodes[j]
        ax.plot((x1, x2), (y1, y2), color=LINE, linewidth=0.8, zorder=3)
    ax.add_patch(Ellipse(
        (0.512, 0.688), width=0.140, height=0.225, facecolor="none",
        edgecolor=GREEN, linewidth=1.0, linestyle=(0, (4, 3)), zorder=4,
    ))
    text(ax, (0.600, 0.764), r"$\mathcal{N}(i)$", fontsize=9.5, color=GREEN, ha="left")
    for x, y, modality in nodes:
        _, color = MODALITIES[modality]
        ax.add_patch(Ellipse(
            (x, y), width=0.110 / FIG_W_IN, height=0.110 / FIG_H_IN,
            facecolor=color, edgecolor=WHITE, linewidth=0.7, zorder=6,
        ))
    text(ax, (0.483, 0.818), r"multi-modal graph $\mathcal{G}=(\mathcal{V},\mathcal{E})$",
         fontsize=9.0, color=INK)
    text(ax, (0.50, 0.578),
         "nodes: aligned positions across modalities · edges: sparse neighborhood $\\mathcal{N}(i)$",
         fontsize=8.4, color=MUTED)

    ax.add_patch(FancyBboxPatch(
        (0.328, 0.338), 0.380, 0.210,
        boxstyle="round,pad=0.001,rounding_size=0.004",
        facecolor="#FBFCFD", edgecolor="#E3E9ED", linewidth=0.8, zorder=2,
    ))
    hub = (0.415, 0.452)
    neighbors = ((0.352, 0.512, 1, r"$\alpha_1$", (0.368, 0.500)),
                 (0.346, 0.396, 2, r"$\alpha_2$", (0.366, 0.410)),
                 (0.486, 0.506, 3, r"$\alpha_3$", (0.455, 0.494)),
                 (0.478, 0.402, 0, r"$\alpha_4$", (0.452, 0.416)))
    for u, v, _, _, _ in neighbors:
        ax.plot((hub[0], u), (hub[1], v), color=LINE, linewidth=0.9, zorder=3)
    for u, v, modality, alpha_label, alpha_xy in neighbors:
        _, color = MODALITIES[modality]
        ax.add_patch(Ellipse(
            (u, v), width=0.100 / FIG_W_IN, height=0.100 / FIG_H_IN,
            facecolor=color, edgecolor=WHITE, linewidth=0.7, zorder=6,
        ))
        text(ax, alpha_xy, alpha_label, fontsize=7.4, color=GREEN)
    _, hub_color = MODALITIES[0]
    ax.add_patch(Ellipse(
        hub, width=0.124 / FIG_W_IN, height=0.124 / FIG_H_IN,
        facecolor=hub_color, edgecolor=WHITE, linewidth=0.9, zorder=6,
    ))
    text(ax, (0.415, 0.386), r"$z_{m,i}$", fontsize=7.6)
    text(ax, (0.545, 0.442),
         "message passing within $\\mathcal{N}(i)$\n"
         "$\\hat{z}_{m,i}=\\sum_{(n,j)\\in\\mathcal{N}(i)}\\alpha\\,W\\,z_{n,j}$\n"
         "$\\alpha$: similarity-weighted aggregation",
         fontsize=8.4, ha="left")

    polyline(ax, [(0.302, 0.545), (0.325, 0.545), (0.325, 0.700), (0.348, 0.700)], color=GREEN)

    # -- Stage 3: projection, heads, psi, residual, output -------------------
    polyline(ax, [(0.615, 0.700), (0.690, 0.700), (0.690, 0.793), (0.715, 0.793)], color=GREEN)
    box(ax, (0.720, 0.758), 0.245, 0.070,
        "shared linear projection\n$h_{m,i}=W\\,z_{m,i}\\in\\mathbb{R}^{C'}$",
        face=WHITE, edge="#7A868F", fontsize=9.0, lw=1.0)
    arrow(ax, (0.8425, 0.758), (0.8425, 0.738), color=GREEN)
    box(ax, (0.720, 0.630), 0.245, 0.108, "multi-head graph attention (4 heads)",
        face=GREEN_PALE, edge=GREEN, fontsize=9.2, weight="bold", text_color=GREEN,
        label_dy=0.026)
    for k in range(4):
        box(ax, (0.765 + k * 0.045, 0.648), 0.032, 0.045, f"$h_{k + 1}$",
            face=WHITE, edge="#7A868F", fontsize=7.2, weight="normal", lw=0.9, radius=0.002)
    arrow(ax, (0.8425, 0.630), (0.8425, 0.575), color=GREEN)
    box(ax, (0.720, 0.495), 0.245, 0.080,
        "$\\psi(\\cdot)$: reshape → upsample\n→ 1$\\times$1$\\times$1 conv",
        face=WHITE, edge="#7A868F", fontsize=9.0, lw=1.0)
    circle_marker(ax, (0.8425, 0.435), "+", color=GREEN)
    arrow(ax, (0.8425, 0.495), (0.8425, 0.447), color=GREEN)
    arrow(ax, (0.859, 0.428), (0.872, 0.415), color=GREEN)
    tensor(ax, 0.875, 0.368, color="#7FB094", w_in=0.36, h_in=0.46)
    text(ax, (0.890, 0.344), r"$\tilde{X}_m^l$", fontsize=10.5, color=GREEN, weight="semibold")
    text(ax, (0.890, 0.318), "refined modality features", fontsize=8.0, color=MUTED)

    polyline(ax, [(0.0475, 0.562), (0.0475, 0.330), (0.8425, 0.330), (0.8425, 0.423)],
             color=LINE, lw=1.0)
    text(ax, (0.280, 0.342), r"skip $X_m^l$", fontsize=8.4, color=MUTED)

    draw_novelty(ax, "explicit voxel-level graph message passing across modalities", color=GREEN)
    draw_equations(
        ax,
        color=GREEN,
        header="EQUATIONS · SEC. 3.3",
        columns=(
            [
                r"$Z_m^l=\phi(X_m^l)\in\mathbb{R}^{N\times C_l}$",
                r"$h_{m,i}=W\,z_{m,i}$",
                r"$e_{(m,i),(n,j)}=\sigma\left(\mathbf{a}^{\top}\left[h_{m,i}\,\Vert\,h_{n,j}\right]\right),\ \ \sigma=\mathrm{LeakyReLU}$",
            ],
            [
                r"$\alpha_{(m,i),(n,j)}=\frac{\exp(e_{(m,i),(n,j)})}{\sum_{(n',j')\in\mathcal{N}(i)}\exp(e_{(m,i),(n',j')})}$",
                r"$\hat{z}_{m,i}=\sum_{(n,j)\in\mathcal{N}(i)}\alpha_{(m,i),(n,j)}\,W\,z_{n,j}$",
                r"$\tilde{X}_m^l=X_m^l+\psi(\hat{Z}_m^l)$",
            ],
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Figure 2: CG-GFM
# ---------------------------------------------------------------------------

def figure_gfm() -> Figure:
    fig, ax = new_figure()
    draw_strip(ax, focus=1)
    draw_title(
        ax,
        "(b) CG-GFM · Coarse-grained Global Fusion Module",
        "bottleneck · patch-level global context",
        color=PURPLE,
    )
    draw_badge(ax, 0.055, 1, "patch embedding + position")
    draw_badge(ax, 0.395, 2, "concatenate tokens")
    draw_badge(ax, 0.645, 3, "pre-LN transformer × 2")

    # -- Stage 1: per-modality patch embedding -------------------------------
    row_ys = (0.800, 0.706, 0.612, 0.518)
    for k, ((name, color), vc) in enumerate(zip(MODALITIES, row_ys)):
        box(ax, (0.030, vc - 0.0153), 0.026, 0.0306, name,
            face=color, edge=color, fontsize=6.8, text_color=WHITE, radius=0.002)
        text(ax, (0.061, vc), f"$\\tilde{{X}}_{k + 1}$", fontsize=8.5, ha="left")
        arrow(ax, (0.112, vc), (0.123, vc), color="#7A868F", lw=0.9)
        box(ax, (0.125, vc - 0.030), 0.120, 0.060, "PatchEmbed\n+ $P_m$",
            face=WHITE, edge=color, fontsize=8.8)
        arrow(ax, (0.245, vc), (0.253, vc), color="#7A868F", lw=0.9)
        token_row(ax, 0.255, vc, color, count=4)

    # -- Stage 2: concatenation ----------------------------------------------
    circle_marker(ax, (0.375, 0.672), r"$\Vert$", color=PURPLE)
    for (_, color), vc in zip(MODALITIES, row_ys):
        arrow(ax, (0.333, vc), (0.370, 0.672), color="#7A868F", lw=0.9)
    for g, (_, color) in enumerate(MODALITIES):
        token_row(ax, 0.395 + g * 0.046, 0.672, color, count=4 if g < 3 else 3,
                  w_in=0.085, h_in=0.20, gap_in=0.022, dots=(g == 3))
    text(ax, (0.470, 0.712), r"$T=[T_1\,\Vert\,T_2\,\Vert\,\cdots\,\Vert\,T_M]$", fontsize=10.0)
    text(ax, (0.470, 0.634), "$M{\\cdot}N$ spatial + cross-modal tokens in one sequence\n"
         "learnable positional encoding $P_m$ added per modality",
         fontsize=8.3, color=MUTED)

    # -- Stage 3: pre-LN transformer -----------------------------------------
    ax.add_patch(FancyBboxPatch(
        (0.630, 0.500), 0.345, 0.365,
        boxstyle="round,pad=0.0015,rounding_size=0.010",
        facecolor=PURPLE_PALE, edgecolor=PURPLE, linewidth=1.3, zorder=2,
    ))
    polyline(ax, [(0.556, 0.672), (0.605, 0.672), (0.605, 0.775), (0.650, 0.775)], color=PURPLE)
    circle_marker(ax, (0.655, 0.775), "", color=PURPLE, r_in=0.020, lw=0)
    ax.patches[-1].set_facecolor(PURPLE)
    box(ax, (0.665, 0.747), 0.050, 0.056, "LN", face=WHITE, edge=PURPLE, fontsize=9.0)
    arrow(ax, (0.715, 0.775), (0.742, 0.775), color=PURPLE, lw=0.9)
    box(ax, (0.745, 0.745), 0.110, 0.060, "MHSA\n8 heads", face=WHITE, edge=BLUE, fontsize=8.8)
    circle_marker(ax, (0.885, 0.775), "+", color=PURPLE, r_in=0.075, fontsize=9.5)
    polyline(ax, [(0.655, 0.775), (0.655, 0.825), (0.885, 0.825), (0.885, 0.791)],
             color=LINE, lw=0.9)
    polyline(ax, [(0.893, 0.775), (0.915, 0.775), (0.915, 0.712), (0.655, 0.712), (0.655, 0.674)],
             color=PURPLE, lw=0.95)
    circle_marker(ax, (0.655, 0.660), "", color=PURPLE, r_in=0.020, lw=0)
    ax.patches[-1].set_facecolor(PURPLE)
    box(ax, (0.665, 0.632), 0.050, 0.056, "LN", face=WHITE, edge=PURPLE, fontsize=9.0)
    arrow(ax, (0.715, 0.660), (0.742, 0.660), color=PURPLE, lw=0.9)
    box(ax, (0.745, 0.630), 0.110, 0.060, "MLP", face=CORAL_PALE, edge=CORAL, fontsize=9.0)
    circle_marker(ax, (0.885, 0.660), "+", color=PURPLE, r_in=0.075, fontsize=9.5)
    polyline(ax, [(0.655, 0.660), (0.655, 0.610), (0.885, 0.610), (0.885, 0.676)],
             color=LINE, lw=0.9)
    text(ax, (0.8025, 0.522), "pre-norm (LN) + residual after each sub-layer",
         fontsize=8.3, color=MUTED)

    polyline(ax, [(0.893, 0.660), (0.915, 0.660), (0.915, 0.545), (0.640, 0.545), (0.640, 0.439)],
             color=PURPLE)
    box(ax, (0.615, 0.375), 0.160, 0.060, "Split × M · Reshape",
        face=WHITE, edge=PURPLE, fontsize=9.0)
    for k, (_, color) in enumerate(MODALITIES):
        cy = 0.465 - k * 0.055
        tensor(ax, 0.875, cy - 0.025, color=color, w_in=0.26, h_in=0.36)
        arrow(ax, (0.781, 0.405), (0.873, cy), color=INK, lw=1.0, mutation=7.0)
    text(ax, (0.695, 0.352), r"$\tilde{X}_m^{\mathrm{out}}$ → decoder", fontsize=9.0, color=MUTED)

    # -- MHSA internals card --------------------------------------------------
    ax.add_patch(FancyBboxPatch(
        (0.335, 0.300), 0.255, 0.210,
        boxstyle="round,pad=0.0012,rounding_size=0.003",
        facecolor="#FBFAFD", edgecolor="#DCD3EC", linewidth=1.0, zorder=2,
    ))
    text(ax, (0.4625, 0.482), "inside MHSA", fontsize=9.2, weight="bold", color=PURPLE)
    for k, label in enumerate(("Q", "K", "V")):
        box(ax, (0.355 + k * 0.042, 0.425), 0.027, 0.040, label,
            face=WHITE, edge=BLUE, fontsize=9.0, radius=0.002)
        arrow(ax, (0.3685 + k * 0.042, 0.425), (0.410 + k * 0.015, 0.420), color=BLUE, lw=0.9, mutation=7.0)
    box(ax, (0.350, 0.372), 0.150, 0.048, "Scaled Dot-Product\n$QK^{\\top}/\\sqrt{d}$",
        face=WHITE, edge=BLUE, fontsize=8.2)
    arrow(ax, (0.425, 0.372), (0.425, 0.365), color=BLUE, lw=0.9, mutation=7.0)
    box(ax, (0.350, 0.317), 0.150, 0.048, "Softmax → weighted $V$\n(head outputs)",
        face=WHITE, edge=BLUE, fontsize=8.2)
    text(ax, (0.530, 0.395), "8 heads in\nparallel,\nconcatenated", fontsize=8.0,
         color=MUTED, ha="left")

    draw_novelty(ax, "one joint attention over all modalities’ patch tokens", color=PURPLE)
    draw_equations(
        ax,
        color=PURPLE,
        header="EQUATIONS · SEC. 3.4",
        columns=(
            [
                r"$T_m=\mathrm{PatchEmbed}(\tilde{X}_m)+P_m$",
                r"$T=[T_1\,\Vert\,T_2\,\Vert\,\cdots\,\Vert\,T_M]$",
                r"$\mathrm{Attention}(Q,K,V)=\mathrm{Softmax}\left(\frac{QK^{\top}}{\sqrt{d}}\right)V$",
            ],
            [
                r"$T'=\mathrm{MHSA}(\mathrm{LN}(T))+T$",
                r"$T''=\mathrm{MLP}(\mathrm{LN}(T'))+T'$",
                r"$\tilde{X}_m^{\mathrm{out}}=\mathrm{Reshape}\left(\mathrm{Split}(T'')\right)$",
            ],
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Figure 3: FDFM
# ---------------------------------------------------------------------------

def figure_fgfm() -> Figure:
    fig, ax = new_figure()
    draw_strip(ax, focus=2)
    draw_title(
        ax,
        "(c) FDFM · Frequency-decoupled Fusion Module",
        "decoder shallow–deep pairs $(F_s^i, F_d^i)$, $i=1,2,3$",
        color=AMBER,
    )
    draw_badge(ax, 0.055, 1, "frequency decomposition")
    draw_badge(ax, 0.420, 2, "semantic-guided modulation")
    draw_badge(ax, 0.695, 3, "reconstruction")

    ax.add_patch(Rectangle(
        (0.028, 0.345), 0.837, 0.470, fill=False, edgecolor=AMBER,
        linewidth=1.0, linestyle=(0, (3, 3)), zorder=2,
    ))
    text(ax, (0.045, 0.815),
         "for each decoder pair $(F_s^i, F_d^i)$, $i = 1, 2, 3$",
         fontsize=8.8, color=AMBER, weight="semibold", ha="left",
         bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 1.5})

    # -- Decoder stage pairing mini-diagram ----------------------------------
    text(ax, (0.685, 0.780), r"$F_s^i$", fontsize=8.6, color=BLUE)
    text(ax, (0.815, 0.780), r"$F_d^i$", fontsize=8.6, color=SLATE)
    for k, iy in enumerate((0.745, 0.695, 0.645)):
        box(ax, (0.665, iy - 0.017), 0.040, 0.034, "",
            face=BLUE_PALE, edge=BLUE, fontsize=6.0, lw=0.9, radius=0.002)
        box(ax, (0.795, iy - 0.017), 0.040, 0.034, "",
            face="#EDF1F4", edge=SLATE, fontsize=6.0, lw=0.9, radius=0.002)
        ax.plot([0.705, 0.795], [iy, iy], color="#B9A97E", linewidth=0.9,
                linestyle=(0, (2, 2)), zorder=3)
        text(ax, (0.750, iy + 0.021), f"$i={k + 1}$", fontsize=7.2, color=MUTED)

    # -- Deep branch: semantic gate ------------------------------------------
    tensor(ax, 0.045, 0.709, color=SLATE, w_in=0.44, h_in=0.52)
    text(ax, (0.0626, 0.795), "$F_d^i$ (deep)", fontsize=8.8)
    arrow(ax, (0.082, 0.745), (0.145, 0.745), color=AMBER)
    box(ax, (0.145, 0.715), 0.090, 0.060, "AvgPool", face=AMBER_PALE, edge=AMBER, fontsize=9.2)
    arrow(ax, (0.235, 0.745), (0.262, 0.745), color=AMBER)
    text(ax, (0.287, 0.788), r"$F_d^{\mathrm{low}}$", fontsize=9.0, color=AMBER)
    glyph_lowfreq(ax, 0.287, 0.745, color=SLATE)
    arrow(ax, (0.312, 0.745), (0.335, 0.745), color=AMBER)
    box(ax, (0.335, 0.715), 0.070, 0.060, "Conv", face=AMBER_PALE, edge=AMBER, fontsize=9.2)
    arrow(ax, (0.405, 0.745), (0.435, 0.745), color=AMBER)
    box(ax, (0.435, 0.715), 0.070, 0.060, "tanh", face=AMBER_PALE, edge=AMBER, fontsize=9.2)
    arrow(ax, (0.505, 0.745), (0.535, 0.745), color=AMBER)
    glyph_gate(ax, 0.560, 0.745, color=AMBER)
    text(ax, (0.585, 0.680), "gate $G$", fontsize=9.0, color=AMBER, ha="left")
    polyline(ax, [(0.560, 0.717), (0.560, 0.531)], color=AMBER)

    # -- Shallow branch: frequency decomposition ------------------------------
    tensor(ax, 0.045, 0.484, color=BLUE, w_in=0.44, h_in=0.52)
    text(ax, (0.0626, 0.464), "$F_s^i$ (shallow)", fontsize=8.8)
    arrow(ax, (0.082, 0.520), (0.145, 0.520), color=BLUE)
    box(ax, (0.145, 0.490), 0.090, 0.060, "AvgPool", face=BLUE_PALE, edge=BLUE, fontsize=9.2)
    arrow(ax, (0.235, 0.520), (0.258, 0.520), color=BLUE)
    text(ax, (0.262, 0.542), r"$F_s^{\mathrm{low}}$", fontsize=9.0, color=BLUE)
    ax.add_patch(Ellipse(
        (0.262, 0.520), width=0.050 / FIG_W_IN, height=0.050 / FIG_H_IN,
        facecolor=BLUE, edgecolor=BLUE, zorder=7,
    ))
    arrow(ax, (0.266, 0.520), (0.366, 0.520), color=BLUE, lw=0.95)
    polyline(ax, [(0.262, 0.520), (0.262, 0.473)], color=BLUE, lw=0.95, head=False)
    glyph_lowfreq(ax, 0.262, 0.445, color=BLUE)
    polyline(ax, [(0.262, 0.417), (0.262, 0.375), (0.710, 0.375), (0.710, 0.509)],
             color=BLUE, lw=0.95)
    text(ax, (0.335, 0.392), r"add back $F_s^{\mathrm{low}}$", fontsize=8.4, color=BLUE)

    circle_marker(ax, (0.375, 0.520), "$-$", color=CORAL)
    polyline(ax, [(0.065, 0.556), (0.065, 0.600), (0.375, 0.600), (0.375, 0.531)],
             color=BLUE, lw=0.95)
    text(ax, (0.200, 0.613), "$F_s^i$ (original)", fontsize=8.4, color=BLUE)

    arrow(ax, (0.403, 0.520), (0.531, 0.520), color=CORAL)
    text(ax, (0.467, 0.542), r"$F_s^{\mathrm{high}}$", fontsize=9.5, color=CORAL)
    polyline(ax, [(0.467, 0.520), (0.467, 0.473)], color=CORAL, lw=0.9, head=False)
    glyph_highfreq(ax, 0.467, 0.445, color=CORAL)
    text(ax, (0.467, 0.398), "high-freq: boundary detail", fontsize=7.8, color=CORAL)

    circle_marker(ax, (0.560, 0.520), r"$\odot$", color=CORAL)
    arrow(ax, (0.588, 0.520), (0.696, 0.520), color=CORAL)
    text(ax, (0.642, 0.498), r"$\widehat{F}_s$", fontsize=10.5, color=CORAL)
    text(ax, (0.642, 0.476), "(gated detail)", fontsize=7.6, color=MUTED)
    circle_marker(ax, (0.710, 0.520), "+", color=AMBER)
    arrow(ax, (0.724, 0.520), (0.772, 0.520), color=AMBER)
    tensor(ax, 0.775, 0.484, color="#E3A93C", w_in=0.44, h_in=0.52)
    text(ax, (0.7925, 0.570), r"$\tilde{F}_s$ (refined)", fontsize=10.0, color=AMBER, weight="semibold")
    text(ax, (0.7925, 0.452), "boundary detail enhanced,\nsemantically consistent",
         fontsize=8.0, color=MUTED)

    # -- Intuition cards ------------------------------------------------------
    cards = (
        (0.035, 0.265, "low frequency", "coarse semantic context", SLATE, "low"),
        (0.325, 0.265, "high frequency", "fine boundary structure", CORAL, "high"),
        (0.615, 0.265, "tanh gate", "semantic-guided modulation", AMBER, "gate"),
    )
    for x0, y0, name, desc, color, kind in cards:
        ax.add_patch(FancyBboxPatch(
            (x0, y0), 0.265, 0.063,
            boxstyle="round,pad=0.0012,rounding_size=0.006",
            facecolor="#FBF7EE", edgecolor="#E4D9C2", linewidth=0.9, zorder=3,
        ))
        cy = y0 + 0.0315
        if kind == "low":
            glyph_lowfreq(ax, x0 + 0.032, cy, color=color, w_in=0.40, h_in=0.36)
        elif kind == "high":
            glyph_highfreq(ax, x0 + 0.032, cy, color=color, w_in=0.40, h_in=0.36)
        else:
            glyph_gate(ax, x0 + 0.032, cy, color=color, w_in=0.40, h_in=0.36)
        text(ax, (x0 + 0.062, cy + 0.013), name, fontsize=8.6, weight="semibold", ha="left")
        text(ax, (x0 + 0.062, cy - 0.013), desc, fontsize=8.2, color=MUTED, ha="left")

    draw_novelty(ax, "deep low-frequency semantics gate shallow high-frequency detail", color=AMBER)
    draw_equations(
        ax,
        color=AMBER,
        header="EQUATIONS · SEC. 3.5",
        columns=(
            [
                r"$F_d^{\mathrm{low}}=\mathrm{AvgPool}(F_d^i)$",
                r"$F_s^{\mathrm{low}}=\mathrm{AvgPool}(F_s^i)$",
                r"$F_s^{\mathrm{high}}=F_s^i-F_s^{\mathrm{low}}$",
            ],
            [
                r"$G=\mathrm{tanh}\left(\mathrm{Conv}(F_d^{\mathrm{low}})\right)$",
                r"$\widehat{F}_s=F_s^{\mathrm{high}}\odot G$",
                r"$\tilde{F}_s=F_s^{\mathrm{low}}+\widehat{F}_s$",
            ],
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

BUILDERS = {"gim": figure_gim, "gfm": figure_gfm, "fgfm": figure_fgfm}
STEMS = {
    "gim": "dgcmfnet_fg_gim_module",
    "gfm": "dgcmfnet_cg_gfm_module",
    "fgfm": "dgcmfnet_fdfm_module",
}


def export(fig: Figure, output_dir: Path, stem: str, *, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.png",
        output_dir / f"{stem}.tiff",
    ]
    fig.savefig(outputs[0], format="svg")
    fig.savefig(outputs[1], format="pdf")
    fig.savefig(outputs[2], format="png", dpi=300, facecolor=WHITE)
    fig.savefig(outputs[3], format="tiff", dpi=dpi, facecolor=WHITE,
                pil_kwargs={"compression": "tiff_lzw"})
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("Paper/figures/dgcmfnet_modules_split"))
    parser.add_argument("--only", choices=(*BUILDERS, "all"), default="all")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = list(BUILDERS) if args.only == "all" else [args.only]
    for name in names:
        fig = BUILDERS[name]()
        outputs = export(fig, args.output_dir, STEMS[name], dpi=args.dpi)
        plt.close(fig)
        for output in outputs:
            print(output)


if __name__ == "__main__":
    main()
