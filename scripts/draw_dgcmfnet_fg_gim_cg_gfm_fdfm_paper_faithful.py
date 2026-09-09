#!/usr/bin/env python3
"""Draw a paper-faithful illustration of the three DG-CMFNet fusion modules.

Every label, operator, and equation is transcribed from ``Paper/main.tex``:

- (a) FG-GIM, Fine-grained Graph Interaction Module (Sec. 3.3)
- (b) CG-GFM, Coarse-grained Global Fusion Module (Sec. 3.4)
- (c) FDFM, Frequency-decoupled Fusion Module (Sec. 3.5)

A slim overview strip at the top shows where each module operates inside the
shared U-shaped encoder-decoder. Output is flat vector art (SVG/PDF) plus
raster previews (PNG/TIFF) on a white background.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-dgcmfnet-modules"))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

FIG_W_IN = 17.0
FIG_H_IN = 9.0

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

PILL_FILL = "#F3F5F7"
PILL_EDGE = "#C4CDD4"

MODALITIES = (
    ("T1", "#3E86E0"),
    ("T1ce", "#43A15F"),
    ("T2", "#8F4FD0"),
    ("FLAIR", "#F2A25B"),
)

PANEL_W = 0.318
PANEL_H = 0.855
PANEL_Y0 = 0.028
PANEL_X0 = (0.013, 0.341, 0.669)
PANEL_W_IN = PANEL_W * FIG_W_IN
PANEL_H_IN = PANEL_H * FIG_H_IN

STRIP_Y0, STRIP_Y1 = 0.905, 0.985


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "stixsans",
            "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
            "font.size": 9.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "savefig.facecolor": WHITE,
        }
    )


def text(
    ax,
    xy: tuple[float, float],
    value: str,
    *,
    fontsize: float,
    color: str = INK,
    weight: str = "normal",
    ha: str = "center",
    va: str = "center",
    style: str = "normal",
    zorder: float = 9,
) -> None:
    ax.text(
        xy[0],
        xy[1],
        value,
        fontsize=fontsize,
        color=color,
        fontweight=weight,
        fontstyle=style,
        ha=ha,
        va=va,
        zorder=zorder,
        linespacing=1.18,
    )


def box(
    ax,
    xy: tuple[float, float],
    width: float,
    height: float,
    label: str,
    *,
    face: str,
    edge: str,
    fontsize: float = 7.8,
    weight: str = "normal",
    lw: float = 0.95,
    text_color: str = INK,
    radius: float = 0.005,
    zorder: float = 5,
    label_dy: float = 0.0,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            xy,
            width,
            height,
            boxstyle=f"round,pad=0.0015,rounding_size={radius}",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder,
        )
    )
    text(
        ax,
        (xy[0] + width / 2, xy[1] + height / 2 + label_dy),
        label,
        fontsize=fontsize,
        weight=weight,
        color=text_color,
        zorder=zorder + 1,
    )


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 1.15,
    zorder: float = 4,
    mutation: float = 9.0,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation,
            color=color,
            linewidth=lw,
            shrinkA=1.2,
            shrinkB=1.2,
            zorder=zorder,
        )
    )


def polyline(
    ax,
    points: list[tuple[float, float]],
    *,
    color: str,
    lw: float = 1.0,
    head: bool = True,
    zorder: float = 4,
) -> None:
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=lw, zorder=zorder, solid_capstyle="round")
    if head:
        arrow(ax, points[-2], points[-1], color=color, lw=lw, zorder=zorder)


def circle_marker(
    ax,
    center: tuple[float, float],
    symbol: str,
    *,
    color: str,
    r_in: float = 0.085,
    fontsize: float = 9.5,
    lw: float = 1.0,
    fill: str = WHITE,
    zorder: float = 7,
) -> None:
    ax.add_patch(
        Ellipse(
            center,
            width=2 * r_in / FIG_W_IN,
            height=2 * r_in / FIG_H_IN,
            facecolor=fill,
            edgecolor=color,
            linewidth=lw,
            zorder=zorder,
        )
    )
    text(ax, center, symbol, fontsize=fontsize, weight="bold", color=color, zorder=zorder + 1)


def tensor(
    ax,
    left: float,
    bottom: float,
    *,
    color: str,
    w_in: float = 0.34,
    h_in: float = 0.44,
    zorder: float = 6,
) -> tuple[float, float]:
    """Stacked-squares tensor glyph; returns the center point."""
    w = w_in / FIG_W_IN
    h = h_in / FIG_H_IN
    dx = 0.030 / FIG_W_IN
    dy = 0.030 / FIG_H_IN
    for offset in (2, 1, 0):
        ax.add_patch(
            Rectangle(
                (left + offset * dx, bottom + offset * dy),
                w,
                h,
                facecolor=color if offset == 0 else WHITE,
                edgecolor=color,
                linewidth=0.9,
                alpha=1.0 if offset == 0 else 0.85,
                zorder=zorder - offset,
            )
        )
    for frac in (1.0 / 3.0, 2.0 / 3.0):
        ax.plot([left + w * frac, left + w * frac], [bottom, bottom + h],
                color=WHITE, linewidth=0.6, alpha=0.9, zorder=zorder + 0.5)
        ax.plot([left, left + w], [bottom + h * frac, bottom + h * frac],
                color=WHITE, linewidth=0.6, alpha=0.9, zorder=zorder + 0.5)
    return (left + w / 2, bottom + h / 2)


def token_row(
    ax,
    left: float,
    cy: float,
    color: str,
    *,
    count: int = 4,
    w_in: float = 0.11,
    h_in: float = 0.20,
    gap_in: float = 0.045,
    dots: bool = True,
    zorder: float = 6,
) -> float:
    w = w_in / FIG_W_IN
    h = h_in / FIG_H_IN
    gap = gap_in / FIG_W_IN
    for idx in range(count):
        ax.add_patch(
            Rectangle(
                (left + idx * (w + gap), cy - h / 2),
                w,
                h,
                facecolor=color,
                edgecolor=color,
                linewidth=0.7,
                zorder=zorder,
            )
        )
    end = left + count * (w + gap)
    if dots:
        text(ax, (end + 0.012, cy), r"$\cdots$", fontsize=8.5, color=MUTED, ha="left")
        end += 0.030
    return end


def panel_frame(
    ax,
    index: int,
    tag: str,
    subtitle: str,
    placement: str,
    *,
    color: str,
    pale: str,
) -> tuple[Callable[[float], float], Callable[[float], float]]:
    """Panel border, header, placement pill; returns (X, Y) mappers u,v -> figure coords."""
    x0 = PANEL_X0[index]

    def X(u: float) -> float:
        return x0 + u * PANEL_W

    def Y(v: float) -> float:
        return PANEL_Y0 + v * PANEL_H

    ax.add_patch(
        FancyBboxPatch(
            (X(0.004), Y(0.004)),
            X(0.996) - X(0.004),
            Y(0.996) - Y(0.004),
            boxstyle="round,pad=0.001,rounding_size=0.004",
            facecolor=WHITE,
            edgecolor=color,
            linewidth=1.2,
            zorder=1,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (X(0.006), Y(0.925)),
            X(0.994) - X(0.006),
            Y(0.995) - Y(0.925),
            boxstyle="round,pad=0.001,rounding_size=0.004",
            facecolor=WHITE,
            edgecolor=color,
            linewidth=1.1,
            zorder=2,
        )
    )
    text(ax, (X(0.028), Y(0.960)), tag, fontsize=13.0, weight="bold", color=color, ha="left")
    text(ax, (X(0.972), Y(0.960)), subtitle, fontsize=7.8, color=MUTED, ha="right", style="italic")
    box(
        ax,
        (X(0.30), Y(0.884)),
        X(0.82) - X(0.30),
        Y(0.918) - Y(0.884),
        placement,
        face=PILL_FILL,
        edge=PILL_EDGE,
        fontsize=7.3,
        weight="normal",
        lw=0.9,
        radius=0.015,
        zorder=3,
    )
    return X, Y


def equation_strip(
    ax,
    X: Callable[[float], float],
    Y: Callable[[float], float],
    *,
    color: str,
    header: str,
    lines: list[str],
    columns: int = 1,
    fontsize: float = 8.5,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (X(0.020), Y(0.015)),
            X(0.980) - X(0.020),
            Y(0.232) - Y(0.015),
            boxstyle="round,pad=0.001,rounding_size=0.002",
            facecolor=WHITE,
            edgecolor="#C9D2D8",
            linewidth=0.9,
            zorder=2,
        )
    )
    ax.add_patch(
        Rectangle(
            (X(0.020), Y(0.015)),
            X(0.0245) - X(0.020),
            Y(0.232) - Y(0.015),
            facecolor=color,
            edgecolor="none",
            zorder=3,
        )
    )
    text(ax, (X(0.040), Y(0.208)), header, fontsize=7.4, weight="bold", color=color, ha="left")
    if columns == 1:
        ys = [0.180 - i * (0.147 / max(1, len(lines) - 1)) for i in range(len(lines))]
        for y, value in zip(ys, lines):
            ax.text(X(0.042), Y(y), value, fontsize=fontsize, color=INK,
                    ha="left", va="center", zorder=9, usetex=True)
        return
    half = (len(lines) + 1) // 2
    for col, group in enumerate((lines[:half], lines[half:])):
        x = 0.045 + col * 0.48
        ys = [0.178 - i * 0.072 for i in range(len(group))]
        for y, value in zip(ys, group):
            ax.text(X(x), Y(y), value, fontsize=fontsize, color=INK,
                    ha="left", va="center", zorder=9, usetex=True)


def novelty_line(ax, X, Y, value: str, *, color: str) -> None:
    ax.add_patch(
        Rectangle(
            (X(0.040), Y(0.252) - 0.0034),
            0.0095,
            0.0068,
            facecolor=color,
            edgecolor="none",
            zorder=6,
        )
    )
    text(ax, (X(0.056), Y(0.252)), "NOVELTY", fontsize=7.8, weight="bold", color=color, ha="left")
    text(ax, (X(0.170), Y(0.252)), value, fontsize=8.6, color=INK, ha="left")


def draw_gim(ax) -> None:
    X, Y = panel_frame(
        ax,
        0,
        "(a) FG-GIM",
        "Fine-grained Graph Interaction Module",
        "Placement: encoder stages $L_3$–$L_5$ · voxel-level",
        color=GREEN,
        pale=GREEN_PALE,
    )

    # -- Row 1: modality feature maps -> adaptive pooling -------------------
    group_left = X(0.045)
    centers = []
    for k, (name, color) in enumerate(MODALITIES):
        left = X(0.045 + k * 0.100)
        cx, cy = tensor(ax, left, Y(0.790), color=color, w_in=0.32, h_in=0.42)
        centers.append((cx, cy))
        text(ax, (cx, Y(0.770)), name, fontsize=7.2, color=INK, weight="semibold")
    text(ax, (X(0.20), Y(0.868)), r"$\{X_m^l\}_{m=1}^{M}\in\mathbb{R}^{C_l\times H_l\times W_l\times D_l}$", fontsize=8.0)
    arrow(ax, (X(0.415), Y(0.830)), (X(0.468), Y(0.830)), color=GREEN)
    box(
        ax,
        (X(0.475), Y(0.795)),
        X(0.735) - X(0.475),
        Y(0.865) - Y(0.795),
        "Adaptive AvgPool + Flatten\n$Z_m^l=\\phi(X_m^l)$",
        face=GREEN_PALE,
        edge=GREEN,
        fontsize=7.6,
    )

    # -- Row 2: multi-modal graph -> projection -> graph attention ----------
    polyline(
        ax,
        [(X(0.605), Y(0.795)), (X(0.605), Y(0.660)), (X(0.345), Y(0.660))],
        color=GREEN,
    )
    text(ax, (X(0.200), Y(0.748)), r"multi-modal graph $\mathcal{G}=(\mathcal{V},\mathcal{E})$", fontsize=8.2)

    nodes = [
        (0.150, 0.660, 0), (0.200, 0.692, 1), (0.252, 0.658, 2), (0.303, 0.690, 3),
        (0.148, 0.578, 1), (0.202, 0.548, 2), (0.255, 0.580, 3), (0.306, 0.550, 0),
    ]
    edges = ((0, 1), (1, 2), (2, 3), (0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (1, 6), (2, 5))
    for i, j in edges:
        x1, y1, _ = nodes[i]
        x2, y2, _ = nodes[j]
        ax.plot((X(x1), X(x2)), (Y(y1), Y(y2)), color=LINE, linewidth=0.8, zorder=3)
    ax.add_patch(
        Ellipse(
            (X(0.278), Y(0.640)),
            width=0.135 * PANEL_W,
            height=0.205 * PANEL_H,
            facecolor="none",
            edgecolor=GREEN,
            linewidth=1.0,
            linestyle=(0, (4, 3)),
            zorder=4,
        )
    )
    text(ax, (X(0.360), Y(0.702)), r"$\mathcal{N}(i)$", fontsize=8.0, color=GREEN, ha="left")
    for u, v, modality in nodes:
        _, color = MODALITIES[modality]
        ax.add_patch(
            Ellipse(
                (X(u), Y(v)),
                width=0.10 / FIG_W_IN,
                height=0.10 / FIG_H_IN,
                facecolor=color,
                edgecolor=WHITE,
                linewidth=0.7,
                zorder=6,
            )
        )
    text(
        ax,
        (X(0.227), Y(0.520)),
        "nodes $z_{m,i}\\in\\mathbb{R}^{C_l}$ · color = modality\nedges join aligned voxels across modalities",
        fontsize=7.0,
        color=MUTED,
    )

    # Mini inset: one node aggregating weighted messages from cross-modal neighbors.
    hub = (0.175, 0.440)
    neighbors = ((0.090, 0.485, 1), (0.105, 0.398, 2), (0.255, 0.480, 3))
    for u_n, v_n, _ in neighbors:
        ax.plot((X(hub[0]), X(u_n)), (Y(hub[1]), Y(v_n)), color=LINE, linewidth=0.9, zorder=3)
    for (u_n, v_n, modality), alpha_label, alpha_xy in zip(
        neighbors, (r"$\alpha_1$", r"$\alpha_2$", r"$\alpha_3$"), ((0.118, 0.470), (0.122, 0.408), (0.228, 0.466))
    ):
        _, color = MODALITIES[modality]
        ax.add_patch(
            Ellipse(
                (X(u_n), Y(v_n)),
                width=0.10 / FIG_W_IN,
                height=0.10 / FIG_H_IN,
                facecolor=color,
                edgecolor=WHITE,
                linewidth=0.7,
                zorder=6,
            )
        )
        text(ax, (X(alpha_xy[0]), Y(alpha_xy[1])), alpha_label, fontsize=6.8, color=GREEN)
    _, hub_color = MODALITIES[0]
    ax.add_patch(
        Ellipse(
            (X(hub[0]), Y(hub[1])),
            width=0.11 / FIG_W_IN,
            height=0.11 / FIG_H_IN,
            facecolor=hub_color,
            edgecolor=WHITE,
            linewidth=0.8,
            zorder=6,
        )
    )
    text(ax, (X(0.175), Y(0.408)), r"$z_{m,i}$", fontsize=7.0)
    text(
        ax,
        (X(0.400), Y(0.440)),
        "weighted aggregation\nof cross-modal neighbors",
        fontsize=7.2,
        color=MUTED,
        ha="left",
    )

    arrow(ax, (X(0.350), Y(0.620)), (X(0.515), Y(0.620)), color=GREEN)
    box(
        ax,
        (X(0.520), Y(0.585)),
        X(0.735) - X(0.520),
        Y(0.655) - Y(0.585),
        "shared projection\n$h_{m,i}=W\\,z_{m,i}$",
        face=BLUE_PALE,
        edge=BLUE,
        fontsize=7.6,
    )
    arrow(ax, (X(0.735), Y(0.620)), (X(0.770), Y(0.620)), color=GREEN)
    box(
        ax,
        (X(0.775), Y(0.575)),
        X(0.985) - X(0.775),
        Y(0.665) - Y(0.575),
        "multi-head graph attention\n(4 heads)\n$\\alpha$: softmax over $\\mathcal{N}(i)$",
        face=GREEN_PALE,
        edge=GREEN,
        fontsize=7.3,
    )

    # -- Row 3: reconstruction psi, residual add, output --------------------
    arrow(ax, (X(0.845), Y(0.575)), (X(0.845), Y(0.490)), color=GREEN)
    box(
        ax,
        (X(0.775), Y(0.415)),
        X(0.985) - X(0.775),
        Y(0.485) - Y(0.415),
        "$\\psi(\\cdot)$: reshape → upsample\n→ 1$\\times$1$\\times$1 conv",
        face=BLUE_PALE,
        edge=BLUE,
        fontsize=7.6,
    )
    circle_marker(ax, (X(0.845), Y(0.368)), "+", color=GREEN)
    arrow(ax, (X(0.845), Y(0.415)), (X(0.845), Y(0.379)), color=GREEN)
    arrow(ax, (X(0.862), Y(0.368)), (X(0.880), Y(0.368)), color=GREEN)
    tensor(ax, X(0.885), Y(0.332), color="#7FB094", w_in=0.36, h_in=0.46)
    text(ax, (X(0.924), Y(0.316)), r"$\tilde{X}_m^l$", fontsize=8.6, color=GREEN, weight="semibold")

    polyline(
        ax,
        [(X(0.045), Y(0.815)), (X(0.028), Y(0.815)), (X(0.028), Y(0.345)), (X(0.845), Y(0.345)), (X(0.845), Y(0.356))],
        color=LINE,
        lw=1.0,
    )
    text(ax, (X(0.42), Y(0.362)), r"skip $X_m^l$", fontsize=7.3, color=MUTED)

    novelty_line(ax, X, Y, "explicit voxel-level graph message passing across modalities", color=GREEN)
    equation_strip(
        ax,
        X,
        Y,
        color=GREEN,
        header="EQUATIONS · SEC. 3.3",
        lines=[
            r"$Z_m^l=\phi(X_m^l)\in\mathbb{R}^{N\times C_l}$",
            r"$h_{m,i}=W\,z_{m,i}$",
            r"$e_{(m,i),(n,j)}=\sigma\left(\mathbf{a}^{\top}\left[h_{m,i}\,\Vert\,h_{n,j}\right]\right),\ \ \sigma=\mathrm{LeakyReLU}$",
            r"$\alpha_{(m,i),(n,j)}=\frac{\exp(e_{(m,i),(n,j)})}{\sum_{(n',j')\in\mathcal{N}(i)}\exp(e_{(m,i),(n',j')})}$",
            r"$\hat{z}_{m,i}=\sum_{(n,j)\in\mathcal{N}(i)}\alpha_{(m,i),(n,j)}\,W\,z_{n,j}$",
            r"$\tilde{X}_m^l=X_m^l+\psi(\hat{Z}_m^l)$",
        ],
    )


def draw_gfm(ax) -> None:
    X, Y = panel_frame(
        ax,
        1,
        "(b) CG-GFM",
        "Coarse-grained Global Fusion Module",
        "Placement: bottleneck · patch-level tokens",
        color=PURPLE,
        pale=PURPLE_PALE,
    )

    # -- Per-modality patch embedding and token rows ------------------------
    row_ys = (0.845, 0.762, 0.679, 0.596)
    for (name, color), vc in zip(MODALITIES, row_ys):
        box(
            ax,
            (X(0.028), Y(vc - 0.0155)),
            X(0.084) - X(0.028),
            Y(vc + 0.0155) - Y(vc - 0.0155),
            name,
            face=color,
            edge=color,
            fontsize=6.5,
            text_color=WHITE,
            radius=0.03,
        )
        arrow(ax, (X(0.086), Y(vc)), (X(0.105), Y(vc)), color="#7A868F", lw=0.9)
        box(
            ax,
            (X(0.105), Y(vc - 0.028)),
            X(0.300) - X(0.105),
            Y(vc + 0.028) - Y(vc - 0.028),
            "PatchEmbed + $P_m$",
            face=WHITE,
            edge=color,
            fontsize=7.5,
        )
        arrow(ax, (X(0.300), Y(vc)), (X(0.320), Y(vc)), color="#7A868F", lw=0.9)
        token_row(ax, X(0.322), Y(vc), color, count=4)

    # -- Concatenation into a unified token sequence ------------------------
    circle_marker(ax, (X(0.470), Y(0.780)), r"$\Vert$", color=PURPLE)
    for (_, color), vc in zip(MODALITIES, row_ys):
        arrow(ax, (X(0.455), Y(vc)), (X(0.462), Y(0.780)), color="#7A868F", lw=0.9)
    token_row(ax, X(0.500), Y(0.780), MODALITIES[0][1], count=3, w_in=0.07, h_in=0.18, gap_in=0.024)
    token_row(ax, X(0.556), Y(0.780), MODALITIES[1][1], count=3, w_in=0.07, h_in=0.18, gap_in=0.024, dots=False)
    token_row(ax, X(0.612), Y(0.780), MODALITIES[2][1], count=3, w_in=0.07, h_in=0.18, gap_in=0.024, dots=False)
    token_row(ax, X(0.668), Y(0.780), MODALITIES[3][1], count=2, w_in=0.07, h_in=0.18, gap_in=0.024, dots=False)
    text(ax, (X(0.720), Y(0.780)), r"$T=[T_1\,\Vert\,T_2\,\Vert\,\cdots\,\Vert\,T_M]$", fontsize=8.2, ha="left")

    # -- Pre-LN transformer container ---------------------------------------
    ax.add_patch(
        FancyBboxPatch(
            (X(0.500), Y(0.440)),
            X(0.975) - X(0.500),
            Y(0.720) - Y(0.440),
            boxstyle="round,pad=0.0015,rounding_size=0.014",
            facecolor=PURPLE_PALE,
            edgecolor=PURPLE,
            linewidth=1.2,
            zorder=2,
        )
    )
    text(ax, (X(0.955), Y(0.700)), "Pre-LN Transformer × 2", fontsize=8.3, weight="bold", color=PURPLE, ha="right")

    polyline(ax, [(X(0.512), Y(0.764)), (X(0.512), Y(0.723)), (X(0.512), Y(0.640))], color=PURPLE)
    # block 1: LN -> MHSA -> add
    circle_marker(ax, (X(0.522), Y(0.628)), "", color=PURPLE, r_in=0.020, lw=0)
    ax.patches[-1].set_facecolor(PURPLE)
    box(ax, (X(0.535), Y(0.603)), X(0.600) - X(0.535), Y(0.653) - Y(0.603), "LN", face=WHITE, edge=PURPLE, fontsize=7.5)
    arrow(ax, (X(0.600), Y(0.628)), (X(0.626), Y(0.628)), color=PURPLE, lw=0.9)
    box(
        ax,
        (X(0.630), Y(0.600)),
        X(0.755) - X(0.630),
        Y(0.656) - Y(0.600),
        "MHSA\n8 heads",
        face=WHITE,
        edge=BLUE,
        fontsize=7.2,
    )
    circle_marker(ax, (X(0.790), Y(0.628)), "+", color=PURPLE, r_in=0.075, fontsize=8.5)
    polyline(
        ax,
        [(X(0.512), Y(0.628)), (X(0.512), Y(0.678)), (X(0.790), Y(0.678)), (X(0.790), Y(0.640))],
        color=LINE,
        lw=0.9,
    )
    # connector to block 2
    polyline(
        ax,
        [(X(0.790), Y(0.628)), (X(0.845), Y(0.628)), (X(0.845), Y(0.545)), (X(0.512), Y(0.545)), (X(0.512), Y(0.517))],
        color=PURPLE,
        lw=0.95,
    )
    # block 2: LN -> MLP -> add
    circle_marker(ax, (X(0.522), Y(0.505)), "", color=PURPLE, r_in=0.020, lw=0)
    ax.patches[-1].set_facecolor(PURPLE)
    box(ax, (X(0.535), Y(0.480)), X(0.600) - X(0.535), Y(0.530) - Y(0.480), "LN", face=WHITE, edge=PURPLE, fontsize=7.5)
    arrow(ax, (X(0.600), Y(0.505)), (X(0.626), Y(0.505)), color=PURPLE, lw=0.9)
    box(
        ax,
        (X(0.630), Y(0.478)),
        X(0.755) - X(0.630),
        Y(0.532) - Y(0.478),
        "MLP",
        face=CORAL_PALE,
        edge=CORAL,
        fontsize=7.5,
    )
    circle_marker(ax, (X(0.790), Y(0.505)), "+", color=PURPLE, r_in=0.075, fontsize=8.5)
    polyline(
        ax,
        [(X(0.512), Y(0.505)), (X(0.512), Y(0.462)), (X(0.790), Y(0.462)), (X(0.790), Y(0.492))],
        color=LINE,
        lw=0.9,
    )

    # -- Split back to per-modality volumes ---------------------------------
    polyline(
        ax,
        [(X(0.865), Y(0.505)), (X(0.900), Y(0.505)), (X(0.900), Y(0.330)), (X(0.728), Y(0.330))],
        color=PURPLE,
    )
    box(
        ax,
        (X(0.500), Y(0.300)),
        X(0.725) - X(0.500),
        Y(0.360) - Y(0.300),
        "Split × M · Reshape\n→ decoder",
        face=WHITE,
        edge=PURPLE,
        fontsize=7.4,
    )
    for k, (_, color) in enumerate(MODALITIES):
        left = X(0.775 + k * 0.055)
        tensor(ax, left, Y(0.302), color=color, w_in=0.22, h_in=0.28)
    text(ax, (X(0.865), Y(0.283)), r"$\tilde{X}_m^{\mathrm{out}}$", fontsize=7.8, color=MUTED)

    novelty_line(ax, X, Y, "one joint attention over all modalities’ patch tokens", color=PURPLE)
    equation_strip(
        ax,
        X,
        Y,
        color=PURPLE,
        header="EQUATIONS · SEC. 3.4",
        lines=[
            r"$T_m=\mathrm{PatchEmbed}(\tilde{X}_m)+P_m$",
            r"$T=[T_1\,\Vert\,T_2\,\Vert\,\cdots\,\Vert\,T_M]$",
            r"$\mathrm{Attention}(Q,K,V)=\mathrm{Softmax}\left(\frac{QK^{\top}}{\sqrt{d}}\right)V$",
            r"$T'=\mathrm{MHSA}(\mathrm{LN}(T))+T$",
            r"$T''=\mathrm{MLP}(\mathrm{LN}(T'))+T'$",
            r"$\tilde{X}_m^{\mathrm{out}}=\mathrm{Reshape}\left(\mathrm{Split}(T'')\right)$",
        ],
    )


def draw_fgfm(ax) -> None:
    X, Y = panel_frame(
        ax,
        2,
        "(c) FDFM",
        "Frequency-decoupled Fusion Module",
        "Placement: decoder pairs $(F_s^i, F_d^i)$, $i=1,2,3$",
        color=AMBER,
        pale=AMBER_PALE,
    )

    # -- Deep branch: semantic gate ------------------------------------------
    tensor(ax, X(0.033), Y(0.768), color=SLATE, w_in=0.35, h_in=0.44)
    text(ax, (X(0.078), Y(0.843)), r"$F_d^i$ (deep)", fontsize=8.0)
    arrow(ax, (X(0.105), Y(0.800)), (X(0.122), Y(0.800)), color=AMBER)
    box(
        ax,
        (X(0.122), Y(0.770)),
        X(0.245) - X(0.122),
        Y(0.830) - Y(0.770),
        "AvgPool",
        face=AMBER_PALE,
        edge=AMBER,
    )
    arrow(ax, (X(0.245), Y(0.800)), (X(0.272), Y(0.800)), color=AMBER)
    text(ax, (X(0.258), Y(0.782)), r"$F_d^{\mathrm{low}}$", fontsize=7.6, color=AMBER)
    box(
        ax,
        (X(0.272), Y(0.770)),
        X(0.352) - X(0.272),
        Y(0.830) - Y(0.770),
        "Conv",
        face=CORAL_PALE,
        edge=CORAL,
    )
    arrow(ax, (X(0.352), Y(0.800)), (X(0.378), Y(0.800)), color=AMBER)
    box(
        ax,
        (X(0.378), Y(0.770)),
        X(0.452) - X(0.378),
        Y(0.830) - Y(0.770),
        "tanh",
        face=AMBER_PALE,
        edge=AMBER,
    )
    polyline(
        ax,
        [(X(0.472), Y(0.800)), (X(0.600), Y(0.800)), (X(0.600), Y(0.568))],
        color=AMBER,
    )
    text(ax, (X(0.618), Y(0.690)), r"gate $G$", fontsize=8.0, color=AMBER, ha="left")
    text(
        ax,
        (X(0.720), Y(0.868)),
        r"$F_d^{\mathrm{low}}$: coarse semantics · $F_s^{\mathrm{high}}$: boundary structure",
        fontsize=7.3,
        color=MUTED,
    )

    # -- Shallow branch: frequency decomposition -----------------------------
    tensor(ax, X(0.033), Y(0.523), color=BLUE, w_in=0.35, h_in=0.44)
    text(ax, (X(0.078), Y(0.598)), r"$F_s^i$ (shallow)", fontsize=8.0)
    arrow(ax, (X(0.105), Y(0.555)), (X(0.122), Y(0.555)), color=BLUE)
    box(
        ax,
        (X(0.122), Y(0.525)),
        X(0.245) - X(0.122),
        Y(0.585) - Y(0.525),
        "AvgPool",
        face=BLUE_PALE,
        edge=BLUE,
    )
    arrow(ax, (X(0.245), Y(0.555)), (X(0.372), Y(0.555)), color=BLUE)
    text(ax, (X(0.295), Y(0.575)), r"$F_s^{\mathrm{low}}$", fontsize=7.6, color=BLUE)
    circle_marker(ax, (X(0.400), Y(0.555)), "$-$", color=CORAL)
    polyline(
        ax,
        [(X(0.065), Y(0.523)), (X(0.065), Y(0.465)), (X(0.400), Y(0.465)), (X(0.400), Y(0.544))],
        color=BLUE,
        lw=0.95,
    )
    text(ax, (X(0.200), Y(0.482)), r"$F_s^i$", fontsize=7.3, color=BLUE)

    arrow(ax, (X(0.428), Y(0.555)), (X(0.570), Y(0.555)), color=CORAL)
    text(ax, (X(0.500), Y(0.577)), r"$F_s^{\mathrm{high}}$", fontsize=7.8, color=CORAL)

    # -- Semantic-guided modulation and reconstruction -----------------------
    circle_marker(ax, (X(0.600), Y(0.555)), r"$\odot$", color=CORAL)
    arrow(ax, (X(0.630), Y(0.555)), (X(0.726), Y(0.555)), color=CORAL)
    text(ax, (X(0.678), Y(0.532)), r"$\hat{F}_s$", fontsize=7.8, color=CORAL)
    circle_marker(ax, (X(0.755), Y(0.555)), "+", color=AMBER)
    polyline(
        ax,
        [(X(0.330), Y(0.555)), (X(0.330), Y(0.400)), (X(0.755), Y(0.400)), (X(0.755), Y(0.544))],
        color=BLUE,
        lw=0.95,
    )
    text(ax, (X(0.540), Y(0.418)), r"$F_s^{\mathrm{low}}$ (add back)", fontsize=7.3, color=BLUE)
    ax.add_patch(
        Ellipse(
            (X(0.330), Y(0.555)),
            width=0.045 / FIG_W_IN,
            height=0.045 / FIG_H_IN,
            facecolor=BLUE,
            edgecolor=BLUE,
            zorder=7,
        )
    )
    arrow(ax, (X(0.785), Y(0.555)), (X(0.812), Y(0.555)), color=AMBER)
    tensor(ax, X(0.815), Y(0.520), color="#E3A93C", w_in=0.38, h_in=0.46)
    text(ax, (X(0.855), Y(0.598)), r"$\tilde{F}_s$ (refined)", fontsize=8.0, color=AMBER, weight="semibold")

    novelty_line(
        ax,
        X,
        Y,
        "deep semantics modulate shallow boundary detail",
        color=AMBER,
    )
    equation_strip(
        ax,
        X,
        Y,
        color=AMBER,
        header="EQUATIONS · SEC. 3.5",
        columns=2,
        fontsize=8.8,
        lines=[
            r"$F_d^{\mathrm{low}}=\mathrm{AvgPool}(F_d^i)$",
            r"$F_s^{\mathrm{low}}=\mathrm{AvgPool}(F_s^i)$",
            r"$F_s^{\mathrm{high}}=F_s^i-F_s^{\mathrm{low}}$",
            r"$G=\mathrm{tanh}\left(\mathrm{Conv}(F_d^{\mathrm{low}})\right)$",
            r"$\hat{F}_s=F_s^{\mathrm{high}}\odot G$",
            r"$\tilde{F}_s=F_s^{\mathrm{low}}+\hat{F}_s$",
        ],
    )


def draw_overview_strip(ax) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (0.013, STRIP_Y0),
            0.974,
            STRIP_Y1 - STRIP_Y0,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor="#F7F9FA",
            edgecolor="#C9D2D9",
            linewidth=1.1,
            zorder=1,
        )
    )
    cy = (STRIP_Y0 + STRIP_Y1) / 2 - 0.004
    steps = (
        (0.026, 0.150, "Multi-modal MRI", "T1 · T1ce · T2 · FLAIR", "#EDF1F4", "#B6C1C9", MUTED),
        (0.172, 0.398, "Shared 3D Encoder ($L_1$–$L_5$)", "FG-GIM (a) at $L_3$–$L_5$: voxel-level graph interaction", GREEN_PALE, GREEN, GREEN),
        (0.420, 0.580, "Bottleneck", "CG-GFM (b): global patch-token attention", PURPLE_PALE, PURPLE, PURPLE),
        (0.602, 0.828, "Shared 3D Decoder", "FDFM (c) on shallow–deep pairs $i=1,2,3$", AMBER_PALE, AMBER, AMBER),
        (0.850, 0.974, "Segmentation", "1$\\times$1$\\times$1 conv + softmax", "#EDF1F4", "#B6C1C9", MUTED),
    )
    for k, (x0, x1, main_label, sub_label, face, edge, sub_color) in enumerate(steps):
        box(
            ax,
            (x0, cy - 0.031),
            x1 - x0,
            0.062,
            main_label,
            face=face,
            edge=edge,
            fontsize=8.6,
            lw=1.1,
            label_dy=0.011,
        )
        text(ax, ((x0 + x1) / 2, cy - 0.0175), sub_label, fontsize=6.9, color=sub_color, weight="semibold")
        if k < len(steps) - 1:
            arrow(ax, (x1 + 0.004, cy), (steps[k + 1][0] - 0.004, cy), color=INK, lw=1.0, mutation=8.0)


def build_figure() -> Figure:
    configure()
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), facecolor=WHITE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    draw_overview_strip(ax)
    draw_gim(ax)
    draw_gfm(ax)
    draw_fgfm(ax)
    return fig


def export(fig: Figure, output_dir: Path, stem: str, *, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.png",
        output_dir / f"{stem}.tiff",
    ]
    metadata = {
        "Title": "DG-CMFNet FG-GIM, CG-GFM, and FDFM module illustration",
        "Creator": "Matplotlib",
        "Description": "Paper-faithful three-module illustration grounded in Paper/main.tex Sec. 3.3-3.5",
    }
    fig.savefig(outputs[0], format="svg", metadata=metadata)
    fig.savefig(outputs[1], format="pdf", metadata={"Title": metadata["Title"], "Creator": metadata["Creator"]})
    fig.savefig(outputs[2], format="png", dpi=300, facecolor=WHITE)
    fig.savefig(outputs[3], format="tiff", dpi=dpi, facecolor=WHITE, pil_kwargs={"compression": "tiff_lzw"})
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("Paper/figures/dgcmfnet_three_modules"))
    parser.add_argument("--stem", default="dgcmfnet_fg_gim_cg_gfm_fdfm_paper_faithful")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig = build_figure()
    outputs = export(fig, args.output_dir, args.stem, dpi=args.dpi)
    plt.close(fig)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
