"""Draw a publication-ready architecture schematic for DG-CMFNetV2.

The architecture values in this figure follow ``configs/model.dgcmfnet_V2.toml``
and the tensor flow implemented by ``DGCMFNetV2``.  The script intentionally
uses matplotlib only so SVG/PDF labels remain editable.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-dgcmfnet-v2"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402


@dataclass(frozen=True)
class ArchitectureSpec:
    modality_names: tuple[str, ...] = ("T1", "T1ce", "T2", "FLAIR")
    encoder_channels: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
    scale_labels: tuple[str, ...] = ("1×", "1/2×", "1/4×", "1/8×", "1/16×", "1/32×")
    fg_gim_stages: tuple[int, ...] = (2, 3, 4)
    fg_gim_embed_dims: tuple[int, ...] = (64, 128, 256)
    cg_gfm_embed_dim: int = 256
    cg_gfm_heads: int = 8
    cg_gfm_layers: int = 2
    fdfm_mapping: tuple[tuple[int, int], ...] = ((0, 3), (1, 4), (2, 5))
    num_classes: int = 4

    @property
    def fused_channels(self) -> tuple[int, ...]:
        return tuple(len(self.modality_names) * channels for channels in self.encoder_channels)

    @property
    def decoder_feature_channels(self) -> tuple[int, ...]:
        return tuple(reversed(self.fused_channels))


COLORS = {
    "ink": "#26313A",
    "muted": "#69747E",
    "hairline": "#AAB4BC",
    "panel": "#F7F9FA",
    "encoder_fill": "#EDF2F5",
    "encoder_edge": "#587084",
    "decoder_fill": "#DCECEF",
    "decoder_edge": "#2F7582",
    "skip": "#79AEB5",
    "fg": "#D4933B",
    "fg_light": "#FAEEDC",
    "cg": "#7764A4",
    "cg_light": "#ECE8F5",
    "fdfm": "#BF5968",
    "fdfm_light": "#F7E6E9",
    "output": "#416A85",
    "white": "#FFFFFF",
}

MODALITY_COLORS = ("#5778A4", "#4F9A98", "#8172A6", "#B87585")


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def rounded_box(
    ax: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 0.8,
    radius: float = 0.008,
    linestyle: str = "-",
    zorder: float = 3,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = COLORS["ink"],
    linewidth: float = 0.8,
    linestyle: str = "-",
    mutation_scale: float = 7.0,
    connectionstyle: str = "arc3",
    zorder: float = 2,
    alpha: float = 1.0,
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
        alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def line_arrow_sequence(
    ax: Axes,
    points: Sequence[tuple[float, float]],
    *,
    color: str,
    linewidth: float = 0.8,
) -> None:
    for start, end in zip(points[:-1], points[1:]):
        arrow(ax, start, end, color=color, linewidth=linewidth)


def panel_label(ax: Axes, label: str, x: float, y: float) -> None:
    ax.text(
        x,
        y,
        label,
        ha="left",
        va="top",
        fontsize=8,
        fontweight="bold",
        color=COLORS["ink"],
        zorder=20,
    )


def modality_bar(ax: Axes, x: float, y: float, width: float, height: float) -> None:
    segment_width = width / len(MODALITY_COLORS)
    for idx, color in enumerate(MODALITY_COLORS):
        ax.add_patch(
            Rectangle(
                (x + idx * segment_width, y),
                segment_width,
                height,
                facecolor=color,
                edgecolor="none",
                zorder=5,
            )
        )


def encoder_stage(
    ax: Axes,
    x: float,
    y: float,
    stage: int,
    channels: int,
    scale: str,
    *,
    fg_gim: bool,
) -> None:
    width, height = 0.048, 0.050
    edge = COLORS["fg"] if fg_gim else COLORS["encoder_edge"]
    linewidth = 1.15 if fg_gim else 0.85
    rounded_box(
        ax,
        x,
        y,
        width,
        height,
        facecolor=COLORS["encoder_fill"],
        edgecolor=edge,
        linewidth=linewidth,
        radius=0.005,
    )
    modality_bar(ax, x + 0.002, y + height - 0.009, width - 0.004, 0.007)
    ax.text(
        x + width / 2,
        y + 0.021,
        f"L{stage + 1}",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=COLORS["ink"],
        zorder=6,
    )
    ax.text(
        x + width / 2,
        y - 0.010,
        f"{channels} ch · {scale}",
        ha="center",
        va="top",
        fontsize=4.9,
        color=COLORS["muted"],
        zorder=6,
    )
    if fg_gim:
        rounded_box(
            ax,
            x + width - 0.012,
            y + height - 0.003,
            0.016,
            0.012,
            facecolor=COLORS["fg"],
            edgecolor=COLORS["fg"],
            linewidth=0.4,
            radius=0.004,
            zorder=7,
        )
        ax.text(
            x + width - 0.004,
            y + height + 0.003,
            "FG",
            ha="center",
            va="center",
            fontsize=4.5,
            fontweight="bold",
            color=COLORS["white"],
            zorder=8,
        )


def decoder_stage(
    ax: Axes,
    x: float,
    y: float,
    feature_idx: int,
    channels: int,
    scale: str,
) -> None:
    width, height = 0.047, 0.050
    rounded_box(
        ax,
        x,
        y,
        width,
        height,
        facecolor=COLORS["decoder_fill"],
        edgecolor=COLORS["decoder_edge"],
        linewidth=0.95,
        radius=0.006,
    )
    ax.text(
        x + width / 2,
        y + 0.031,
        f"F{feature_idx}",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=COLORS["decoder_edge"],
        zorder=6,
    )
    ax.text(
        x + width / 2,
        y + 0.015,
        f"{channels} ch",
        ha="center",
        va="center",
        fontsize=4.8,
        color=COLORS["ink"],
        zorder=6,
    )
    ax.text(
        x + width / 2,
        y - 0.009,
        scale,
        ha="center",
        va="top",
        fontsize=4.8,
        color=COLORS["muted"],
        zorder=6,
    )


def fusion_node(ax: Axes, x: float, y: float, label: str, color: str) -> None:
    ax.add_patch(
        Circle(
            (x, y),
            radius=0.010,
            facecolor=COLORS["white"],
            edgecolor=color,
            linewidth=0.9,
            zorder=8,
        )
    )
    ax.text(
        x,
        y - 0.0005,
        label,
        ha="center",
        va="center",
        fontsize=4.7,
        fontweight="bold",
        color=color,
        zorder=9,
    )


def draw_inputs(ax: Axes, spec: ArchitectureSpec) -> None:
    x, width, height, gap = 0.025, 0.062, 0.027, 0.007
    start_y = 0.824
    for idx, (name, color) in enumerate(zip(spec.modality_names, MODALITY_COLORS)):
        y = start_y - idx * (height + gap)
        rounded_box(
            ax,
            x,
            y,
            width,
            height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.6,
            radius=0.004,
        )
        ax.text(
            x + width / 2,
            y + height / 2,
            name,
            ha="center",
            va="center",
            fontsize=5.2,
            fontweight="bold",
            color=COLORS["white"],
            zorder=7,
        )
    ax.text(
        x + width / 2,
        start_y + height + 0.013,
        "MRI modalities",
        ha="center",
        va="bottom",
        fontsize=5.4,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        x + width / 2,
        start_y - 3 * (height + gap) - 0.014,
        "[B, 4, D, H, W]",
        ha="center",
        va="top",
        fontsize=4.8,
        color=COLORS["muted"],
    )


def draw_main_architecture(ax: Axes, spec: ArchitectureSpec) -> None:
    panel_label(ax, "a", 0.014, 0.950)
    ax.text(
        0.040,
        0.953,
        "DG-CMFNet · dual-granularity cross-modal fusion with frequency-guided decoding",
        ha="left",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.plot([0.040, 0.982], [0.927, 0.927], color=COLORS["hairline"], linewidth=0.55, zorder=1)

    draw_inputs(ax, spec)

    encoder_x = (0.120, 0.193, 0.266, 0.339, 0.412, 0.485)
    encoder_y = (0.808, 0.748, 0.688, 0.628, 0.568, 0.508)
    decoder_x = (0.610, 0.680, 0.750, 0.820, 0.890)
    decoder_y = (0.568, 0.628, 0.688, 0.748, 0.808)
    block_width, block_height = 0.048, 0.050

    rounded_box(
        ax,
        0.103,
        0.480,
        0.442,
        0.420,
        facecolor="#FBFCFD",
        edgecolor=COLORS["hairline"],
        linewidth=0.65,
        radius=0.010,
        linestyle=(0, (3, 2)),
        zorder=0.5,
    )
    ax.text(
        0.324,
        0.890,
        "Shared 3D encoder · one parameter set applied independently to all four modalities",
        ha="center",
        va="center",
        fontsize=5.5,
        color=COLORS["encoder_edge"],
        fontweight="bold",
    )

    arrow(ax, (0.090, 0.769), (encoder_x[0] - 0.005, encoder_y[0] + block_height / 2), linewidth=0.9)

    fg_stage_set = set(spec.fg_gim_stages)
    for stage, (x, y, channels, scale) in enumerate(
        zip(encoder_x, encoder_y, spec.encoder_channels, spec.scale_labels)
    ):
        encoder_stage(ax, x, y, stage, channels, scale, fg_gim=stage in fg_stage_set)
        if stage < len(encoder_x) - 1:
            arrow(
                ax,
                (x + block_width, y + block_height / 2),
                (encoder_x[stage + 1] - 0.004, encoder_y[stage + 1] + block_height / 2),
                color=COLORS["encoder_edge"],
                linewidth=0.9,
            )

    ax.text(
        0.360,
        0.534,
        "FG-GIM at L3–L5\nraw + refined → 1×1×1",
        ha="center",
        va="center",
        fontsize=4.8,
        color=COLORS["fg"],
        fontweight="bold",
    )

    cg_x, cg_y, cg_w, cg_h = 0.548, 0.502, 0.052, 0.062
    arrow(
        ax,
        (encoder_x[-1] + block_width, encoder_y[-1] + block_height / 2),
        (cg_x - 0.004, cg_y + cg_h / 2),
        color=COLORS["cg"],
        linewidth=0.95,
    )
    rounded_box(
        ax,
        cg_x,
        cg_y,
        cg_w,
        cg_h,
        facecolor=COLORS["cg_light"],
        edgecolor=COLORS["cg"],
        linewidth=1.1,
        radius=0.006,
    )
    ax.text(
        cg_x + cg_w / 2,
        cg_y + 0.039,
        "CG-GFM",
        ha="center",
        va="center",
        fontsize=5.5,
        color=COLORS["cg"],
        fontweight="bold",
    )
    ax.text(
        cg_x + cg_w / 2,
        cg_y + 0.019,
        "2× Transformer",
        ha="center",
        va="center",
        fontsize=4.5,
        color=COLORS["ink"],
    )

    # Draw the five per-level modality-concat skip routes behind decoder blocks.
    for encoder_idx in range(5):
        decoder_idx = 4 - encoder_idx
        source = (encoder_x[encoder_idx] + block_width, encoder_y[encoder_idx] + block_height / 2)
        target_y = decoder_y[decoder_idx] + block_height / 2
        modality_x = source[0] + 0.42 * (decoder_x[decoder_idx] - source[0])
        concat_x = decoder_x[decoder_idx] - 0.017
        ax.plot(
            [source[0], modality_x - 0.010],
            [source[1], target_y],
            color=COLORS["skip"],
            linewidth=0.8,
            zorder=1.2,
        )
        fusion_node(ax, modality_x, target_y, "M", COLORS["skip"])
        ax.plot(
            [modality_x + 0.010, concat_x - 0.010],
            [target_y, target_y],
            color=COLORS["skip"],
            linewidth=0.8,
            zorder=1.2,
        )
        fusion_node(ax, concat_x, target_y, "C", COLORS["decoder_edge"])
        arrow(
            ax,
            (concat_x + 0.010, target_y),
            (decoder_x[decoder_idx] - 0.003, target_y),
            color=COLORS["decoder_edge"],
            linewidth=0.8,
            mutation_scale=6.0,
            zorder=2,
        )

    # Bottleneck modality concat and the F1 state.
    bottleneck_fusion_x = 0.606
    fusion_node(ax, bottleneck_fusion_x, 0.533, "M", COLORS["cg"])
    arrow(
        ax,
        (cg_x + cg_w, cg_y + cg_h / 2),
        (bottleneck_fusion_x - 0.010, 0.533),
        color=COLORS["cg"],
        linewidth=0.9,
        mutation_scale=6.0,
    )
    ax.text(
        0.603,
        0.490,
        "F1\n1024 ch · 1/32×",
        ha="center",
        va="top",
        fontsize=4.7,
        fontweight="bold",
        color=COLORS["cg"],
    )

    decoder_channels = spec.decoder_feature_channels[1:]
    decoder_scales = tuple(reversed(spec.scale_labels[:-1]))
    for idx, (x, y, channels, scale) in enumerate(zip(decoder_x, decoder_y, decoder_channels, decoder_scales)):
        decoder_stage(ax, x, y, idx + 2, channels, scale)
        if idx == 0:
            arrow(
                ax,
                (bottleneck_fusion_x + 0.010, 0.533),
                (x - 0.004, y + block_height / 2),
                color=COLORS["decoder_edge"],
                linewidth=1.0,
            )
        else:
            previous_x, previous_y = decoder_x[idx - 1], decoder_y[idx - 1]
            arrow(
                ax,
                (previous_x + 0.047, previous_y + block_height / 2),
                (x - 0.004, y + block_height / 2),
                color=COLORS["decoder_edge"],
                linewidth=1.0,
            )

    # FDFM maps deep low-frequency semantics to shallow high-frequency decoder states.
    fdfm_sources = ((0.608, 0.544), (0.633, 0.568), (0.703, 0.628))
    fdfm_targets = ((0.773, 0.688), (0.843, 0.748), (0.913, 0.808))
    fdfm_radii = (-0.33, -0.28, -0.23)
    for source, target, radius in zip(fdfm_sources, fdfm_targets, fdfm_radii):
        arrow(
            ax,
            source,
            target,
            color=COLORS["fdfm"],
            linewidth=1.15,
            mutation_scale=7.5,
            connectionstyle=f"arc3,rad={radius}",
            zorder=7,
        )
    ax.text(
        0.760,
        0.518,
        "FDFM · deep low-frequency semantics → shallow high-frequency boundaries",
        ha="center",
        va="center",
        fontsize=5.0,
        fontweight="bold",
        color=COLORS["fdfm"],
    )
    ax.text(
        0.760,
        0.497,
        "F1→F4     F2→F5     F3→F6",
        ha="center",
        va="center",
        fontsize=4.7,
        color=COLORS["fdfm"],
    )

    output_x, output_y, output_w, output_h = 0.952, 0.794, 0.038, 0.078
    arrow(
        ax,
        (decoder_x[-1] + 0.047, decoder_y[-1] + block_height / 2),
        (output_x - 0.003, output_y + output_h / 2),
        color=COLORS["output"],
        linewidth=1.0,
    )
    rounded_box(
        ax,
        output_x,
        output_y,
        output_w,
        output_h,
        facecolor=COLORS["output"],
        edgecolor=COLORS["output"],
        linewidth=0.9,
        radius=0.006,
    )
    ax.text(
        output_x + output_w / 2,
        output_y + output_h / 2,
        "1×1×1\nConv\n4 classes",
        ha="center",
        va="center",
        fontsize=4.5,
        color=COLORS["white"],
        fontweight="bold",
    )
    ax.text(
        output_x + output_w / 2,
        output_y - 0.011,
        "[B, 4, D, H, W]",
        ha="center",
        va="top",
        fontsize=4.5,
        color=COLORS["muted"],
    )

    # Compact notation key for the main architecture.
    fusion_node(ax, 0.119, 0.460, "M", COLORS["skip"])
    ax.text(0.134, 0.460, "modality concat", ha="left", va="center", fontsize=4.6, color=COLORS["muted"])
    fusion_node(ax, 0.228, 0.460, "C", COLORS["decoder_edge"])
    ax.text(0.243, 0.460, "skip concat", ha="left", va="center", fontsize=4.6, color=COLORS["muted"])
    ax.plot([0.313, 0.335], [0.460, 0.460], color=COLORS["fdfm"], linewidth=1.2)
    ax.text(0.340, 0.460, "frequency guidance", ha="left", va="center", fontsize=4.6, color=COLORS["muted"])


def small_feature_stack(
    ax: Axes,
    x: float,
    y: float,
    *,
    width: float = 0.026,
    height: float = 0.056,
    colors: Iterable[str] = MODALITY_COLORS,
) -> None:
    color_list = tuple(colors)
    stripe_height = height / len(color_list)
    rounded_box(
        ax,
        x,
        y,
        width,
        height,
        facecolor=COLORS["white"],
        edgecolor=COLORS["hairline"],
        linewidth=0.6,
        radius=0.004,
    )
    for idx, color in enumerate(color_list):
        ax.add_patch(
            Rectangle(
                (x + 0.002, y + 0.002 + idx * (stripe_height - 0.001)),
                width - 0.004,
                stripe_height - 0.002,
                facecolor=color,
                edgecolor="none",
                zorder=5,
            )
        )


def inset_container(ax: Axes, x: float, y: float, width: float, height: float, edge: str, face: str) -> None:
    rounded_box(
        ax,
        x,
        y,
        width,
        height,
        facecolor=face,
        edgecolor=edge,
        linewidth=0.75,
        radius=0.010,
        zorder=0.5,
    )


def draw_fg_gim_inset(ax: Axes) -> None:
    x0, y0, width, height = 0.025, 0.075, 0.305, 0.330
    inset_container(ax, x0, y0, width, height, COLORS["fg"], "#FEFBF6")
    panel_label(ax, "b", x0 + 0.010, y0 + height - 0.012)
    ax.text(
        x0 + 0.034,
        y0 + height - 0.015,
        "FG-GIM · fine-grained graph interaction (L3–L5)",
        ha="left",
        va="top",
        fontsize=6.0,
        fontweight="bold",
        color=COLORS["fg"],
    )

    cy = y0 + 0.185
    small_feature_stack(ax, x0 + 0.020, cy - 0.028)
    ax.text(x0 + 0.033, cy + 0.045, "4 modalities", ha="center", va="bottom", fontsize=4.5, color=COLORS["muted"])
    arrow(ax, (x0 + 0.051, cy), (x0 + 0.076, cy), color=COLORS["fg"], mutation_scale=6.0)

    rounded_box(
        ax,
        x0 + 0.078,
        cy - 0.030,
        0.050,
        0.060,
        facecolor=COLORS["fg_light"],
        edgecolor=COLORS["fg"],
        linewidth=0.7,
        radius=0.005,
    )
    ax.text(x0 + 0.103, cy + 0.008, "Adaptive", ha="center", va="center", fontsize=4.5, color=COLORS["ink"])
    ax.text(x0 + 0.103, cy - 0.009, "pool 8³", ha="center", va="center", fontsize=4.8, fontweight="bold", color=COLORS["fg"])
    arrow(ax, (x0 + 0.132, cy), (x0 + 0.153, cy), color=COLORS["fg"], mutation_scale=6.0)

    graph_cx, graph_cy = x0 + 0.184, cy
    node_positions = (
        (-0.020, 0.020, 0),
        (0.000, 0.026, 1),
        (0.020, 0.017, 2),
        (-0.022, -0.012, 3),
        (0.001, -0.004, 0),
        (0.022, -0.017, 1),
        (-0.003, -0.028, 2),
    )
    for idx, (dx1, dy1, _) in enumerate(node_positions):
        for dx2, dy2, _ in node_positions[idx + 1 :]:
            if abs(dx1 - dx2) <= 0.026 and abs(dy1 - dy2) <= 0.026:
                ax.plot(
                    [graph_cx + dx1, graph_cx + dx2],
                    [graph_cy + dy1, graph_cy + dy2],
                    color="#CDBA9B",
                    linewidth=0.45,
                    zorder=2,
                )
    for dx, dy, modality_idx in node_positions:
        ax.add_patch(
            Circle(
                (graph_cx + dx, graph_cy + dy),
                0.0055,
                facecolor=MODALITY_COLORS[modality_idx],
                edgecolor=COLORS["white"],
                linewidth=0.35,
                zorder=5,
            )
        )
    ax.text(graph_cx, cy + 0.049, "sparse GAT", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=COLORS["fg"])
    ax.text(graph_cx, cy - 0.047, "3³ window · 4 heads", ha="center", va="top", fontsize=4.5, color=COLORS["muted"])
    arrow(ax, (graph_cx + 0.031, cy), (x0 + 0.230, cy), color=COLORS["fg"], mutation_scale=6.0)

    rounded_box(
        ax,
        x0 + 0.232,
        cy - 0.030,
        0.045,
        0.060,
        facecolor=COLORS["fg_light"],
        edgecolor=COLORS["fg"],
        linewidth=0.7,
        radius=0.005,
    )
    ax.text(x0 + 0.2545, cy + 0.010, "upsample", ha="center", va="center", fontsize=4.5, color=COLORS["ink"])
    ax.text(x0 + 0.2545, cy - 0.009, "+ 1×1×1", ha="center", va="center", fontsize=4.5, fontweight="bold", color=COLORS["fg"])
    arrow(ax, (x0 + 0.279, cy), (x0 + 0.282, cy), color=COLORS["fg"], mutation_scale=6.0)
    fusion_node(ax, x0 + 0.292, cy, "+", COLORS["fg"])

    arrow(
        ax,
        (x0 + 0.033, cy - 0.034),
        (x0 + 0.292, cy - 0.012),
        color=COLORS["hairline"],
        linewidth=0.65,
        mutation_scale=5.5,
        connectionstyle="arc3,rad=-0.10",
        zorder=1,
    )
    ax.text(
        x0 + width / 2,
        y0 + 0.075,
        "pooled cross-modal nodes → additive attention → residual reconstruction",
        ha="center",
        va="center",
        fontsize=4.6,
        color=COLORS["ink"],
    )
    ax.text(
        x0 + width / 2,
        y0 + 0.043,
        "modality embedding + modality-pair relation bias\nauxiliary raw/refined skip fusion",
        ha="center",
        va="center",
        fontsize=4.5,
        color=COLORS["muted"],
        linespacing=1.15,
    )


def draw_cg_gfm_inset(ax: Axes, spec: ArchitectureSpec) -> None:
    x0, y0, width, height = 0.347, 0.075, 0.305, 0.330
    inset_container(ax, x0, y0, width, height, COLORS["cg"], "#FBFAFD")
    panel_label(ax, "c", x0 + 0.010, y0 + height - 0.012)
    ax.text(
        x0 + 0.034,
        y0 + height - 0.015,
        "CG-GFM · global fusion at the bottleneck",
        ha="left",
        va="top",
        fontsize=6.0,
        fontweight="bold",
        color=COLORS["cg"],
    )

    cy = y0 + 0.188
    small_feature_stack(ax, x0 + 0.019, cy - 0.028)
    ax.text(x0 + 0.032, cy + 0.045, "L6 features", ha="center", va="bottom", fontsize=4.5, color=COLORS["muted"])
    arrow(ax, (x0 + 0.049, cy), (x0 + 0.071, cy), color=COLORS["cg"], mutation_scale=6.0)

    for row in range(2):
        for col in range(4):
            ax.add_patch(
                Rectangle(
                    (x0 + 0.075 + col * 0.012, cy - 0.021 + row * 0.022),
                    0.009,
                    0.016,
                    facecolor=MODALITY_COLORS[(row * 2 + col) % 4],
                    edgecolor=COLORS["white"],
                    linewidth=0.25,
                    zorder=5,
                )
            )
    ax.text(x0 + 0.096, cy + 0.045, "1³ patch tokens", ha="center", va="bottom", fontsize=4.5, color=COLORS["muted"])
    arrow(ax, (x0 + 0.124, cy), (x0 + 0.145, cy), color=COLORS["cg"], mutation_scale=6.0)

    rounded_box(
        ax,
        x0 + 0.148,
        cy - 0.040,
        0.083,
        0.080,
        facecolor=COLORS["cg_light"],
        edgecolor=COLORS["cg"],
        linewidth=0.85,
        radius=0.006,
    )
    ax.text(x0 + 0.1895, cy + 0.020, "MHSA + MLP", ha="center", va="center", fontsize=5.0, fontweight="bold", color=COLORS["cg"])
    ax.text(x0 + 0.1895, cy - 0.002, "8 heads · 2 layers", ha="center", va="center", fontsize=4.6, color=COLORS["ink"])
    ax.text(x0 + 0.1895, cy - 0.023, "+ interpolated position", ha="center", va="center", fontsize=4.5, color=COLORS["muted"])
    arrow(ax, (x0 + 0.234, cy), (x0 + 0.253, cy), color=COLORS["cg"], mutation_scale=6.0)

    small_feature_stack(ax, x0 + 0.258, cy - 0.028)
    fusion_node(ax, x0 + 0.291, cy, "+", COLORS["cg"])
    ax.text(x0 + 0.276, cy + 0.045, "split + fold", ha="center", va="bottom", fontsize=4.5, color=COLORS["muted"])

    arrow(
        ax,
        (x0 + 0.032, cy - 0.034),
        (x0 + 0.291, cy - 0.012),
        color=COLORS["hairline"],
        linewidth=0.65,
        mutation_scale=5.5,
        connectionstyle="arc3,rad=-0.10",
        zorder=1,
    )
    ax.text(
        x0 + width / 2,
        y0 + 0.075,
        "concatenate modality tokens → global self-attention → split back by modality",
        ha="center",
        va="center",
        fontsize=4.6,
        color=COLORS["ink"],
    )
    ax.text(
        x0 + width / 2,
        y0 + 0.043,
        f"embed {spec.cg_gfm_embed_dim} · residual unpatching\nthen modality concatenation",
        ha="center",
        va="center",
        fontsize=4.5,
        color=COLORS["muted"],
        linespacing=1.15,
    )


def draw_fdfm_inset(ax: Axes) -> None:
    x0, y0, width, height = 0.669, 0.075, 0.306, 0.330
    inset_container(ax, x0, y0, width, height, COLORS["fdfm"], "#FEFAFB")
    panel_label(ax, "d", x0 + 0.010, y0 + height - 0.012)
    ax.text(
        x0 + 0.034,
        y0 + height - 0.015,
        "FDFM · cross-layer frequency guidance (decoder)",
        ha="left",
        va="top",
        fontsize=6.0,
        fontweight="bold",
        color=COLORS["fdfm"],
    )

    semantic_x, boundary_x = x0 + 0.024, x0 + 0.024
    semantic_y, boundary_y = y0 + 0.220, y0 + 0.137
    rounded_box(
        ax,
        semantic_x,
        semantic_y,
        0.060,
        0.040,
        facecolor=COLORS["cg_light"],
        edgecolor=COLORS["cg"],
        linewidth=0.7,
        radius=0.005,
    )
    ax.text(semantic_x + 0.030, semantic_y + 0.020, "deep semantic Fi", ha="center", va="center", fontsize=4.7, color=COLORS["cg"], fontweight="bold")
    rounded_box(
        ax,
        boundary_x,
        boundary_y,
        0.060,
        0.040,
        facecolor=COLORS["decoder_fill"],
        edgecolor=COLORS["decoder_edge"],
        linewidth=0.7,
        radius=0.005,
    )
    ax.text(boundary_x + 0.030, boundary_y + 0.020, "shallow Fj", ha="center", va="center", fontsize=4.7, color=COLORS["decoder_edge"], fontweight="bold")

    rounded_box(
        ax,
        x0 + 0.108,
        semantic_y,
        0.052,
        0.040,
        facecolor=COLORS["fdfm_light"],
        edgecolor=COLORS["fdfm"],
        linewidth=0.7,
        radius=0.005,
    )
    ax.text(x0 + 0.134, semantic_y + 0.020, "LP3 + Conv", ha="center", va="center", fontsize=4.7, color=COLORS["fdfm"], fontweight="bold")
    rounded_box(
        ax,
        x0 + 0.108,
        boundary_y,
        0.052,
        0.040,
        facecolor=COLORS["fdfm_light"],
        edgecolor=COLORS["fdfm"],
        linewidth=0.7,
        radius=0.005,
    )
    ax.text(x0 + 0.134, boundary_y + 0.020, "HP = I − LP3", ha="center", va="center", fontsize=4.5, color=COLORS["fdfm"], fontweight="bold")
    arrow(ax, (semantic_x + 0.061, semantic_y + 0.020), (x0 + 0.105, semantic_y + 0.020), color=COLORS["fdfm"], mutation_scale=6.0)
    arrow(ax, (boundary_x + 0.061, boundary_y + 0.020), (x0 + 0.105, boundary_y + 0.020), color=COLORS["fdfm"], mutation_scale=6.0)

    gate_x, gate_y = x0 + 0.190, y0 + 0.185
    fusion_node(ax, gate_x, gate_y, "×", COLORS["fdfm"])
    arrow(ax, (x0 + 0.163, semantic_y + 0.020), (gate_x - 0.010, gate_y + 0.008), color=COLORS["fdfm"], mutation_scale=6.0)
    arrow(ax, (x0 + 0.163, boundary_y + 0.020), (gate_x - 0.010, gate_y - 0.008), color=COLORS["fdfm"], mutation_scale=6.0)
    ax.text(gate_x, gate_y + 0.033, "tanh gate", ha="center", va="bottom", fontsize=4.6, color=COLORS["muted"])

    fusion_node(ax, x0 + 0.245, gate_y, "+", COLORS["fdfm"])
    arrow(ax, (gate_x + 0.011, gate_y), (x0 + 0.234, gate_y), color=COLORS["fdfm"], mutation_scale=6.0)
    arrow(
        ax,
        (boundary_x + 0.030, boundary_y - 0.002),
        (x0 + 0.245, gate_y - 0.011),
        color=COLORS["hairline"],
        linewidth=0.65,
        mutation_scale=5.5,
        connectionstyle="arc3,rad=-0.28",
        zorder=1,
    )
    rounded_box(
        ax,
        x0 + 0.269,
        gate_y - 0.022,
        0.026,
        0.044,
        facecolor=COLORS["fdfm"],
        edgecolor=COLORS["fdfm"],
        linewidth=0.7,
        radius=0.005,
    )
    ax.text(x0 + 0.282, gate_y, "Fj*", ha="center", va="center", fontsize=5.3, color=COLORS["white"], fontweight="bold")
    arrow(ax, (x0 + 0.256, gate_y), (x0 + 0.266, gate_y), color=COLORS["fdfm"], mutation_scale=6.0)

    ax.text(
        x0 + width / 2,
        y0 + 0.073,
        "Fj* = Fj + HP(Fj) × tanh[g(LP(Fi))]",
        ha="center",
        va="center",
        fontsize=5.0,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        x0 + width / 2,
        y0 + 0.041,
        "low-pass base at zero gate\nmappings: F1→F4, F2→F5, F3→F6",
        ha="center",
        va="center",
        fontsize=4.5,
        color=COLORS["muted"],
        linespacing=1.15,
    )


def draw_footer(ax: Axes, spec: ArchitectureSpec) -> None:
    ax.plot([0.025, 0.975], [0.053, 0.053], color=COLORS["hairline"], linewidth=0.45)
    x = 0.032
    for name, color in zip(spec.modality_names, MODALITY_COLORS):
        ax.add_patch(Rectangle((x, 0.027), 0.010, 0.010, facecolor=color, edgecolor="none", zorder=4))
        ax.text(x + 0.014, 0.032, name, ha="left", va="center", fontsize=4.6, color=COLORS["muted"])
        x += 0.060 if name != "FLAIR" else 0.074
    ax.text(
        0.345,
        0.032,
        "Encoder block: Conv3d–InstanceNorm–LeakyReLU   ·   Down: stride-2 Conv3d   ·   Up: trilinear + Conv3d",
        ha="left",
        va="center",
        fontsize=4.5,
        color=COLORS["muted"],
    )
    ax.text(
        0.970,
        0.032,
        "base_ch=8 · bottleneck dropout=0.2",
        ha="right",
        va="center",
        fontsize=4.5,
        color=COLORS["muted"],
    )


def build_figure(spec: ArchitectureSpec) -> Figure:
    configure_matplotlib()
    fig = plt.figure(figsize=(7.20, 5.50), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    draw_main_architecture(ax, spec)
    draw_fg_gim_inset(ax)
    draw_cg_gfm_inset(ax, spec)
    draw_fdfm_inset(ax)
    draw_footer(ax, spec)
    return fig


def export_figure(fig: Figure, output_dir: Path, stem: str, dpi: int, preview_dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.tiff",
        output_dir / f"{stem}.png",
    ]
    svg_metadata = {
        "Title": "DG-CMFNet network architecture",
        "Creator": "matplotlib",
        "Description": "Dual-granularity cross-modal fusion network for brain tumor segmentation",
    }
    pdf_metadata = {
        "Title": "DG-CMFNet network architecture",
        "Author": "DG-CMFNet project",
        "Subject": "Dual-granularity cross-modal fusion network for brain tumor segmentation",
        "Creator": "matplotlib",
    }
    fig.savefig(outputs[0], format="svg", metadata=svg_metadata)
    fig.savefig(outputs[1], format="pdf", metadata=pdf_metadata)
    fig.savefig(outputs[2], format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(outputs[3], format="png", dpi=preview_dpi)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/figures/dgcmfnet_v2_architecture"),
        help="Directory for SVG, PDF, TIFF, and PNG outputs.",
    )
    parser.add_argument("--stem", default="dgcmfnet_v2_architecture", help="Output filename stem.")
    parser.add_argument("--dpi", type=int, default=600, help="TIFF resolution.")
    parser.add_argument("--preview-dpi", type=int, default=300, help="PNG preview resolution.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = ArchitectureSpec()
    fig = build_figure(spec)
    outputs = export_figure(fig, args.output_dir, args.stem, args.dpi, args.preview_dpi)
    plt.close(fig)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
