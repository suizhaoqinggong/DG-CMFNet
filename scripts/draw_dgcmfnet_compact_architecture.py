"""Draw a concise, publication-ready DG-CMFNet architecture figure.

Panel (a) gives the model overview. Panels (b)-(d) isolate GIM, GFM,
and FGFM. The figure intentionally uses short labels and vector primitives.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "matplotlib-dgcmfnet-compact"),
)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402


@dataclass(frozen=True)
class ArchitectureSpec:
    modalities: tuple[str, ...] = ("T1", "T1ce", "T2", "FLAIR")
    encoder_levels: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5", "L6")
    decoder_levels: tuple[str, ...] = ("D0", "D1", "D2", "D3", "D4", "D5")
    gim_levels: tuple[int, ...] = (2, 3, 4)


COLORS = {
    "ink": "#26343D",
    "muted": "#65737D",
    "line": "#98A4AC",
    "white": "#FFFFFF",
    "panel_a": "#FFF6D8",
    "panel_b": "#F8FBF5",
    "panel_c": "#FAF8FD",
    "panel_d": "#FFF9F7",
    "feature": "#DDE8EF",
    "feature_top": "#F4F8FA",
    "feature_side": "#9FB2BF",
    "deep": "#536776",
    "deep_top": "#718592",
    "deep_side": "#334550",
    "decoder": "#D7E7EC",
    "decoder_top": "#EEF6F7",
    "decoder_side": "#80A4AE",
    "gim": "#A8D58A",
    "gim_edge": "#4F7D3E",
    "gfm": "#B7A6D8",
    "gfm_edge": "#6D5997",
    "fgfm": "#F1D77A",
    "fgfm_edge": "#967617",
    "guidance": "#C9554C",
    "skip": "#52778D",
    "upsample": "#D99365",
    "seg_green": "#68A85F",
    "seg_yellow": "#E1B947",
    "seg_red": "#D5574E",
}

MODALITY_COLORS = ("#D77750", "#B95270", "#547DB8", "#4A9792")


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def panel(ax: Axes, x: float, y: float, w: float, h: float, label: str, fill: str) -> None:
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=fill,
            edgecolor=COLORS["ink"],
            linewidth=0.9,
            zorder=0,
        )
    )
    ax.text(
        x + 0.008,
        y + h - 0.012,
        label,
        ha="left",
        va="top",
        fontsize=8,
        fontweight="bold",
        color=COLORS["ink"],
        zorder=20,
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = COLORS["ink"],
    linewidth: float = 0.8,
    mutation_scale: float = 7.0,
    linestyle: str = "-",
    connectionstyle: str = "arc3",
    zorder: float = 3,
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
        shrinkA=1.0,
        shrinkB=1.0,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def polyline(
    ax: Axes,
    points: Sequence[tuple[float, float]],
    *,
    color: str,
    linewidth: float = 0.75,
    linestyle: str = "-",
    zorder: float = 2,
) -> None:
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=linewidth, linestyle=linestyle, zorder=zorder)


def rounded_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 5.5,
    fontweight: str = "bold",
    textcolor: str = COLORS["ink"],
    radius: float = 0.005,
    linewidth: float = 0.8,
    zorder: float = 5,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=textcolor,
        linespacing=0.95,
        zorder=zorder + 1,
    )
    return patch


def slab(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = COLORS["feature"],
    topcolor: str = COLORS["feature_top"],
    sidecolor: str = COLORS["feature_side"],
    edgecolor: str = COLORS["ink"],
    depth: float = 0.005,
    linewidth: float = 0.55,
    zorder: float = 5,
) -> None:
    ax.add_patch(
        Polygon(
            [
                (x, y + h),
                (x + depth, y + h + depth),
                (x + w + depth, y + h + depth),
                (x + w, y + h),
            ],
            closed=True,
            facecolor=topcolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Polygon(
            [
                (x + w, y),
                (x + w + depth, y + depth),
                (x + w + depth, y + h + depth),
                (x + w, y + h),
            ],
            closed=True,
            facecolor=sidecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder + 0.1,
        )
    )


def modality_stack(
    ax: Axes,
    cx: float,
    cy: float,
    *,
    scale: float = 1.0,
    deep: bool = False,
) -> None:
    w, h = 0.011 * scale, 0.050 * scale
    offsets = (0.009, 0.006, 0.003, 0.0)
    for idx, offset in enumerate(offsets):
        slab(
            ax,
            cx - w / 2 + offset * scale,
            cy - h / 2 + offset * 0.42 * scale,
            w,
            h,
            facecolor=COLORS["deep"] if deep else COLORS["feature"],
            topcolor=COLORS["deep_top"] if deep else COLORS["feature_top"],
            sidecolor=COLORS["deep_side"] if deep else COLORS["feature_side"],
            edgecolor=MODALITY_COLORS[idx],
            depth=0.0035 * scale,
            linewidth=0.55,
            zorder=5 + idx * 0.1,
        )


def decoder_slab(ax: Axes, cx: float, cy: float, *, deep: bool = False, scale: float = 1.0) -> None:
    slab(
        ax,
        cx - 0.007 * scale,
        cy - 0.026 * scale,
        0.014 * scale,
        0.052 * scale,
        facecolor=COLORS["deep"] if deep else COLORS["decoder"],
        topcolor=COLORS["deep_top"] if deep else COLORS["decoder_top"],
        sidecolor=COLORS["deep_side"] if deep else COLORS["decoder_side"],
        depth=0.004 * scale,
    )


def operator(ax: Axes, x: float, y: float, label: str, *, color: str = COLORS["ink"], radius: float = 0.008) -> None:
    ax.add_patch(
        Circle(
            (x, y),
            radius,
            facecolor=COLORS["white"],
            edgecolor=color,
            linewidth=0.8,
            zorder=7,
        )
    )
    ax.text(
        x,
        y,
        label,
        ha="center",
        va="center",
        fontsize=5.0,
        fontweight="bold",
        color=color,
        zorder=8,
    )


def segmentation_tile(ax: Axes, x: float, y: float, w: float = 0.032, h: float = 0.054) -> None:
    slab(
        ax,
        x,
        y,
        w,
        h,
        facecolor="#202B31",
        topcolor="#4A5961",
        sidecolor="#121A1E",
        depth=0.005,
    )
    ax.add_patch(Circle((x + 0.016, y + 0.027), 0.013, facecolor=COLORS["seg_green"], edgecolor="none", zorder=8))
    ax.add_patch(Circle((x + 0.020, y + 0.028), 0.008, facecolor=COLORS["seg_yellow"], edgecolor="none", zorder=9))
    ax.add_patch(Circle((x + 0.023, y + 0.030), 0.0045, facecolor=COLORS["seg_red"], edgecolor="none", zorder=10))


def draw_overview(ax: Axes, spec: ArchitectureSpec) -> None:
    x0, y0, w, h = 0.025, 0.425, 0.950, 0.550
    panel(ax, x0, y0, w, h, "(a) DG-CMFNet", COLORS["panel_a"])

    # Four MRI streams.
    card_x, card_w, card_h = 0.045, 0.050, 0.029
    card_ys = (0.812, 0.772, 0.732, 0.692)
    for label, color, card_y in zip(spec.modalities, MODALITY_COLORS, card_ys):
        rounded_box(
            ax,
            card_x,
            card_y,
            card_w,
            card_h,
            label,
            facecolor=COLORS["white"],
            edgecolor=color,
            fontsize=5.2,
            textcolor=color,
            radius=0.003,
            linewidth=0.7,
        )
        arrow(ax, (card_x + card_w + 0.003, card_y + card_h / 2), (0.111, card_y + card_h / 2), color=color, linewidth=0.65)
    polyline(ax, [(0.112, 0.706), (0.112, 0.827)], color=COLORS["line"], linewidth=0.65)

    encoder_x = (0.145, 0.215, 0.285, 0.355, 0.425, 0.485)
    encoder_y = (0.787, 0.737, 0.687, 0.637, 0.587, 0.537)
    decoder_x = (0.595, 0.660, 0.725, 0.790, 0.855)
    decoder_y = (0.587, 0.637, 0.687, 0.737, 0.787)

    ax.text(0.325, 0.906, "Shared encoder", ha="center", va="center", fontsize=5.8, fontweight="bold", color=COLORS["muted"])
    ax.text(0.748, 0.906, "Shared decoder", ha="center", va="center", fontsize=5.8, fontweight="bold", color=COLORS["muted"])

    arrow(ax, (0.116, 0.767), (encoder_x[0] - 0.016, encoder_y[0]), linewidth=0.8)
    for idx, (cx, cy, label) in enumerate(zip(encoder_x, encoder_y, spec.encoder_levels)):
        modality_stack(ax, cx, cy, deep=idx == 5)
        ax.text(cx + 0.003, cy - 0.039, label, ha="center", va="top", fontsize=5.0, fontweight="bold")
        if idx in spec.gim_levels:
            rounded_box(
                ax,
                cx - 0.019,
                cy + 0.032,
                0.038,
                0.021,
                "GIM",
                facecolor=COLORS["gim"],
                edgecolor=COLORS["gim_edge"],
                fontsize=4.6,
                radius=0.003,
                linewidth=0.7,
            )
        if idx < len(encoder_x) - 1:
            arrow(ax, (cx + 0.020, cy), (encoder_x[idx + 1] - 0.014, encoder_y[idx + 1]), linewidth=0.75)

    rounded_box(
        ax,
        0.510,
        0.505,
        0.047,
        0.052,
        "GFM",
        facecolor=COLORS["gfm"],
        edgecolor=COLORS["gfm_edge"],
        fontsize=5.3,
        radius=0.005,
        linewidth=0.9,
    )
    arrow(ax, (encoder_x[-1] + 0.020, encoder_y[-1]), (0.507, 0.531), color=COLORS["gfm_edge"])
    operator(ax, 0.570, 0.557, "C", color=COLORS["gfm_edge"], radius=0.0075)
    arrow(ax, (0.560, 0.531), (0.566, 0.551), color=COLORS["gfm_edge"], linewidth=0.7)

    # Encoder-to-decoder skip paths.
    for enc_idx in range(5):
        dec_idx = 4 - enc_idx
        source = (encoder_x[enc_idx] + 0.018, encoder_y[enc_idx])
        target_y = decoder_y[dec_idx]
        concat_x = decoder_x[dec_idx] - 0.018
        polyline(
            ax,
            [source, (concat_x - 0.009, target_y)],
            color=COLORS["skip"],
            linewidth=0.65,
        )
        operator(ax, concat_x, target_y, "C", color=COLORS["skip"], radius=0.0065)

    for idx, (cx, cy, label) in enumerate(zip(decoder_x, decoder_y, spec.decoder_levels[1:])):
        decoder_slab(ax, cx, cy)
        ax.text(cx, cy - 0.038, label, ha="center", va="top", fontsize=5.0, fontweight="bold")
        if idx == 0:
            arrow(ax, (0.578, 0.557), (cx - 0.012, cy), color=COLORS["ink"])
        else:
            arrow(ax, (decoder_x[idx - 1] + 0.013, decoder_y[idx - 1]), (cx - 0.012, cy), color=COLORS["ink"])

    ax.text(0.570, 0.490, "D0", ha="center", va="top", fontsize=5.0, fontweight="bold")

    # Three frequency-guidance paths, shown only as short visual links.
    guide_sources = ((0.575, 0.548), (0.607, 0.588), (0.672, 0.638))
    guide_targets = ((0.735, 0.678), (0.800, 0.728), (0.865, 0.778))
    guide_radii = (-0.25, -0.20, -0.16)
    for start, end, radius in zip(guide_sources, guide_targets, guide_radii):
        arrow(
            ax,
            start,
            end,
            color=COLORS["guidance"],
            linewidth=1.0,
            mutation_scale=6.5,
            connectionstyle=f"arc3,rad={radius}",
            zorder=8,
        )
    rounded_box(
        ax,
        0.704,
        0.514,
        0.056,
        0.024,
        "FGFM",
        facecolor=COLORS["fgfm"],
        edgecolor=COLORS["fgfm_edge"],
        fontsize=4.8,
        radius=0.003,
        linewidth=0.7,
    )

    rounded_box(
        ax,
        0.897,
        0.761,
        0.027,
        0.052,
        "1³\nConv",
        facecolor=COLORS["white"],
        edgecolor=COLORS["skip"],
        fontsize=4.5,
        radius=0.003,
        linewidth=0.7,
    )
    arrow(ax, (decoder_x[-1] + 0.013, decoder_y[-1]), (0.894, 0.787), linewidth=0.8)
    segmentation_tile(ax, 0.934, 0.760, 0.027, 0.052)
    arrow(ax, (0.927, 0.787), (0.931, 0.787), linewidth=0.7, mutation_scale=5.5)

    ax.text(0.542, 0.467, "C  concat", ha="left", va="center", fontsize=4.8, color=COLORS["muted"])
    polyline(ax, [(0.662, 0.467), (0.686, 0.467)], color=COLORS["guidance"], linewidth=1.0)
    ax.text(0.691, 0.467, "frequency guidance", ha="left", va="center", fontsize=4.8, color=COLORS["muted"])


def draw_graph(ax: Axes, cx: float, cy: float, scale: float = 1.0) -> None:
    nodes = (
        (-0.021, 0.022, 0),
        (0.000, 0.030, 1),
        (0.022, 0.018, 2),
        (-0.025, -0.009, 3),
        (0.000, 0.000, 0),
        (0.024, -0.014, 1),
        (-0.005, -0.027, 2),
    )
    for idx, (x1, y1, _) in enumerate(nodes):
        for x2, y2, _ in nodes[idx + 1 :]:
            if abs(x1 - x2) <= 0.028 and abs(y1 - y2) <= 0.030:
                ax.plot(
                    [cx + x1 * scale, cx + x2 * scale],
                    [cy + y1 * scale, cy + y2 * scale],
                    color="#B9C1C6",
                    linewidth=0.55,
                    zorder=2,
                )
    for dx, dy, modality_idx in nodes:
        ax.add_patch(
            Circle(
                (cx + dx * scale, cy + dy * scale),
                0.0055 * scale,
                facecolor=MODALITY_COLORS[modality_idx],
                edgecolor=COLORS["white"],
                linewidth=0.35,
                zorder=6,
            )
        )


def draw_gim(ax: Axes) -> None:
    x0, y0, w, h = 0.025, 0.035, 0.305, 0.355
    panel(ax, x0, y0, w, h, "(b) GIM", COLORS["panel_b"])
    cy = 0.205

    modality_stack(ax, 0.055, cy, scale=1.05)
    arrow(ax, (0.074, cy), (0.091, cy), color=COLORS["gim_edge"])
    rounded_box(ax, 0.094, cy - 0.030, 0.046, 0.060, "Pool", facecolor=COLORS["white"], edgecolor=COLORS["gim_edge"], fontsize=5.0)
    ax.text(0.117, cy - 0.045, "8³", ha="center", va="top", fontsize=4.8, color=COLORS["muted"])
    arrow(ax, (0.143, cy), (0.159, cy), color=COLORS["gim_edge"])
    draw_graph(ax, 0.188, cy, scale=0.92)
    arrow(ax, (0.216, cy), (0.229, cy), color=COLORS["gim_edge"])
    rounded_box(ax, 0.232, cy - 0.030, 0.046, 0.060, "GAT", facecolor=COLORS["gim"], edgecolor=COLORS["gim_edge"], fontsize=5.2)
    ax.text(0.255, cy - 0.045, "4 heads", ha="center", va="top", fontsize=4.8, color=COLORS["muted"])
    arrow(ax, (0.281, cy), (0.293, cy), color=COLORS["gim_edge"])
    ax.text(0.290, cy + 0.026, "↑ + 1³", ha="center", va="bottom", fontsize=4.5, color=COLORS["gim_edge"])
    operator(ax, 0.306, cy, "C", color=COLORS["gim_edge"], radius=0.007)
    slab(
        ax,
        0.318,
        cy - 0.025,
        0.006,
        0.050,
        facecolor=COLORS["gim"],
        topcolor="#DDEFD2",
        sidecolor="#78A961",
        edgecolor=COLORS["gim_edge"],
        depth=0.003,
    )
    arrow(ax, (0.314, cy), (0.316, cy), color=COLORS["gim_edge"], mutation_scale=5.0)

    # Raw-feature bypass into the auxiliary fusion.
    polyline(ax, [(0.055, cy - 0.036), (0.055, 0.119), (0.306, 0.119), (0.306, cy - 0.010)], color=COLORS["line"], linewidth=0.65)
    arrow(ax, (0.306, 0.150), (0.306, cy - 0.009), color=COLORS["line"], linewidth=0.65, mutation_scale=5.5)
    ax.text(0.179, 0.105, "raw feature", ha="center", va="top", fontsize=4.8, color=COLORS["muted"])

    ax.text(0.188, 0.335, "local cross-modal graph", ha="center", va="center", fontsize=5.2, color=COLORS["gim_edge"], fontweight="bold")


def draw_gfm(ax: Axes) -> None:
    x0, y0, w, h = 0.347, 0.035, 0.305, 0.355
    panel(ax, x0, y0, w, h, "(c) GFM", COLORS["panel_c"])
    cy = 0.205

    modality_stack(ax, 0.377, cy, scale=1.05, deep=True)
    arrow(ax, (0.397, cy), (0.416, cy), color=COLORS["gfm_edge"])

    # Compact token grid with modality colors.
    for row in range(2):
        for col in range(4):
            ax.add_patch(
                Rectangle(
                    (0.423 + col * 0.011, cy - 0.019 + row * 0.022),
                    0.008,
                    0.016,
                    facecolor=MODALITY_COLORS[(row * 2 + col) % 4],
                    edgecolor=COLORS["white"],
                    linewidth=0.25,
                    zorder=6,
                )
            )
    ax.text(0.440, cy - 0.045, "1³ tokens", ha="center", va="top", fontsize=4.8, color=COLORS["muted"])
    arrow(ax, (0.469, cy), (0.485, cy), color=COLORS["gfm_edge"])
    rounded_box(
        ax,
        0.488,
        cy - 0.043,
        0.076,
        0.086,
        "MHSA\n×2",
        facecolor=COLORS["gfm"],
        edgecolor=COLORS["gfm_edge"],
        fontsize=5.4,
        radius=0.006,
        linewidth=0.9,
    )
    ax.text(0.526, cy - 0.057, "8 heads", ha="center", va="top", fontsize=4.8, color=COLORS["muted"])
    arrow(ax, (0.567, cy), (0.577, cy), color=COLORS["gfm_edge"])
    rounded_box(ax, 0.580, cy - 0.030, 0.034, 0.060, "Fold", facecolor=COLORS["white"], edgecolor=COLORS["gfm_edge"], fontsize=4.9)
    operator(ax, 0.626, cy, "+", color=COLORS["gfm_edge"], radius=0.007)
    arrow(ax, (0.617, cy), (0.618, cy), color=COLORS["gfm_edge"], mutation_scale=5.0)
    slab(
        ax,
        0.640,
        cy - 0.025,
        0.006,
        0.050,
        facecolor=COLORS["gfm"],
        topcolor="#DDD5EC",
        sidecolor="#8470AA",
        edgecolor=COLORS["gfm_edge"],
        depth=0.003,
    )
    arrow(ax, (0.634, cy), (0.638, cy), color=COLORS["gfm_edge"], mutation_scale=5.0)

    # Residual connection from bottleneck features.
    polyline(ax, [(0.377, cy - 0.036), (0.377, 0.118), (0.626, 0.118), (0.626, cy - 0.010)], color=COLORS["line"], linewidth=0.65)
    arrow(ax, (0.626, 0.150), (0.626, cy - 0.009), color=COLORS["line"], linewidth=0.65, mutation_scale=5.5)
    ax.text(0.505, 0.105, "residual", ha="center", va="top", fontsize=4.8, color=COLORS["muted"])

    ax.text(0.500, 0.335, "global multi-modal attention", ha="center", va="center", fontsize=5.2, color=COLORS["gfm_edge"], fontweight="bold")


def draw_fgfm(ax: Axes) -> None:
    x0, y0, w, h = 0.669, 0.035, 0.306, 0.355
    panel(ax, x0, y0, w, h, "(d) FGFM", COLORS["panel_d"])

    deep_y, shallow_y = 0.257, 0.145
    rounded_box(ax, 0.690, deep_y - 0.022, 0.051, 0.044, "Deep", facecolor=COLORS["deep_top"], edgecolor=COLORS["deep"], fontsize=5.0)
    rounded_box(ax, 0.690, shallow_y - 0.022, 0.051, 0.044, "Shallow", facecolor=COLORS["decoder_top"], edgecolor=COLORS["decoder_side"], fontsize=4.8)

    rounded_box(ax, 0.765, deep_y - 0.022, 0.043, 0.044, "LP", facecolor=COLORS["white"], edgecolor=COLORS["fgfm_edge"], fontsize=5.0)
    rounded_box(ax, 0.765, shallow_y - 0.022, 0.043, 0.044, "HP", facecolor=COLORS["white"], edgecolor=COLORS["fgfm_edge"], fontsize=5.0)
    arrow(ax, (0.744, deep_y), (0.762, deep_y), color=COLORS["fgfm_edge"])
    arrow(ax, (0.744, shallow_y), (0.762, shallow_y), color=COLORS["fgfm_edge"])

    rounded_box(ax, 0.831, deep_y - 0.022, 0.050, 0.044, "Conv", facecolor=COLORS["fgfm"], edgecolor=COLORS["fgfm_edge"], fontsize=4.9)
    arrow(ax, (0.811, deep_y), (0.828, deep_y), color=COLORS["fgfm_edge"])
    ax.text(0.856, deep_y - 0.039, "tanh", ha="center", va="top", fontsize=4.8, color=COLORS["muted"])

    operator(ax, 0.894, 0.202, "×", color=COLORS["guidance"], radius=0.008)
    arrow(ax, (0.884, deep_y), (0.892, 0.213), color=COLORS["guidance"])
    arrow(ax, (0.811, shallow_y), (0.890, 0.194), color=COLORS["guidance"], connectionstyle="arc3,rad=-0.16")

    operator(ax, 0.936, 0.202, "+", color=COLORS["guidance"], radius=0.008)
    arrow(ax, (0.903, 0.202), (0.925, 0.202), color=COLORS["guidance"])
    polyline(ax, [(0.716, shallow_y - 0.028), (0.716, 0.099), (0.936, 0.099), (0.936, 0.190)], color=COLORS["line"], linewidth=0.65)
    arrow(ax, (0.936, 0.162), (0.936, 0.190), color=COLORS["line"], linewidth=0.65, mutation_scale=5.5)

    slab(
        ax,
        0.956,
        0.177,
        0.010,
        0.050,
        facecolor=COLORS["fgfm"],
        topcolor="#F8E9B6",
        sidecolor="#C2A54C",
        depth=0.004,
        edgecolor=COLORS["fgfm_edge"],
    )
    arrow(ax, (0.945, 0.202), (0.953, 0.202), color=COLORS["guidance"], mutation_scale=5.5)

    ax.text(0.822, 0.335, "semantic-guided detail refinement", ha="center", va="center", fontsize=5.2, color=COLORS["fgfm_edge"], fontweight="bold")


def build_figure(spec: ArchitectureSpec) -> Figure:
    configure_matplotlib()
    fig = plt.figure(figsize=(7.20, 5.20), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    draw_overview(ax, spec)
    draw_gim(ax)
    draw_gfm(ax)
    draw_fgfm(ax)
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
            "Title": "DG-CMFNet compact architecture",
            "Creator": "Matplotlib",
            "Description": "DG-CMFNet overview with GIM, GFM, and FGFM panels",
        },
    )
    fig.savefig(
        outputs[1],
        format="pdf",
        metadata={
            "Title": "DG-CMFNet compact architecture",
            "Author": "DG-CMFNet project",
            "Subject": "Multi-modal brain tumor segmentation architecture",
            "Creator": "Matplotlib",
        },
    )
    fig.savefig(outputs[2], format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(outputs[3], format="png", dpi=preview_dpi)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("Paper/figures"))
    parser.add_argument("--stem", default="dgcmfnet_architecture_submission")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--preview-dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig = build_figure(ArchitectureSpec())
    outputs = export_figure(fig, args.output_dir, args.stem, args.dpi, args.preview_dpi)
    plt.close(fig)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
