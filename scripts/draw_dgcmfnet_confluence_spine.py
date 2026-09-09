#!/usr/bin/env python3
"""Draw DG-CMFNet as an asymmetric confluence-spine architecture.

The composition is intentionally independent of the stacked MIA-style panel
layout. Four MRI modalities fan into a descending multi-scale encoder spine,
meet at a central coarse-grained fusion hub, and rise through a single decoder.
Local graph interaction is represented by green stage enclosures; long-range
frequency guidance is represented by three nested coral arcs outside the
decoder. The visual vocabulary remains consistent with Tongxue Zhou's figures:
pastel 2.5-D slabs, thin arrows, compact rounded modules, serif labels, real MRI
thumbnails, and restrained operation symbols.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dgcmfnet_mplconfig")

import matplotlib

matplotlib.use("Agg")

import draw_dgcmfnet_zhou_continuation as zhou
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath

INK = zhou.INK
MUTED = zhou.MUTED
GREEN = zhou.GREEN
GREEN_EDGE = zhou.GREEN_EDGE
GOLD = zhou.GOLD
GOLD_EDGE = zhou.GOLD_EDGE
CORAL = zhou.CORAL
CORAL_EDGE = zhou.CORAL_EDGE
BLUE = zhou.BLUE
BLUE_EDGE = zhou.BLUE_EDGE
PURPLE = zhou.PURPLE
PURPLE_EDGE = zhou.PURPLE_EDGE


def dashed_curve(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    rad: float,
    color: str = "#8A949E",
    lw: float = 0.65,
    zorder: int = 3,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=5.4,
            linewidth=lw,
            linestyle=(0, (3, 2)),
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def cubic_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    control1: tuple[float, float],
    control2: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str,
    lw: float = 0.8,
    zorder: int = 6,
) -> None:
    path = MplPath(
        [start, control1, control2, end],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    ax.add_patch(
        FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            mutation_scale=6.0,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def encoder_stage(
    ax: plt.Axes,
    x: float,
    y: float,
    level: int,
    channels: int,
    height: float,
    *,
    graph_refined: bool,
) -> None:
    if graph_refined:
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.035, y - height * 0.62),
                0.080,
                height * 1.32,
                boxstyle="round,pad=0.003,rounding_size=0.010",
                facecolor="#EFF8E9",
                edgecolor=GREEN_EDGE,
                linewidth=0.85,
                zorder=4,
            )
        )
        zhou.text(ax, x + 0.005, y - height * 0.78, "FG-GIM", size=5.5, color=GREEN_EDGE, weight="bold")
    zhou.slab_stack(ax, x - 0.012, y, count=4, spacing=0.006, w=0.018, h=height)
    zhou.text(ax, x, y + height * 1.00, f"L{level}", size=6.4, weight="bold")
    zhou.text(ax, x, y + height * 0.80, f"{channels}", size=5.3, color=MUTED)


def downsample_marker(ax: plt.Axes, x: float, y: float) -> None:
    zhou.slab(
        ax,
        x,
        y,
        w=0.008,
        h=0.027,
        depth_x=0.004,
        depth_y=0.004,
        front=zhou.DOWN,
        side=zhou.DOWN_SIDE,
        top="#B8C0C8",
        lw=0.5,
        zorder=8,
    )


def decoder_stage(ax: plt.Axes, x: float, y: float, stage: int, height: float) -> None:
    zhou.slab(
        ax,
        x,
        y,
        w=0.014,
        h=height,
        depth_x=0.005,
        depth_y=0.006,
        front=zhou.DECODER,
        side=zhou.DECODER_SIDE,
        top=zhou.DECODER_TOP,
        zorder=12,
    )
    zhou.text(ax, x, y - height * 0.72, f"D{stage}", size=6.1, weight="bold")


def stage_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
) -> None:
    zhou.arrow(ax, start, end, color=color, lw=0.72, mutation=5.8, zorder=5)


def task_satellite(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor="#FAFAFA",
            edgecolor="#6B7075",
            linewidth=0.7,
            linestyle=(0, (3, 2)),
            zorder=1,
        )
    )
    zhou.text(ax, x + 0.012, y + h - 0.012, title, size=6.6, weight="bold", ha="left", va="top")


def draw_training_satellite(ax: plt.Axes) -> None:
    x, y, w, h = 0.050, 0.035, 0.355, 0.145
    task_satellite(ax, x, y, w, h, "Training objective")
    boxes = [
        (x + 0.018, "Dice", BLUE, BLUE_EDGE),
        (x + 0.105, "Focal", CORAL, CORAL_EDGE),
        (x + 0.192, "Entropy", PURPLE, PURPLE_EDGE),
    ]
    cy = y + 0.066
    for bx, label, face, edge in boxes:
        zhou.module_box(ax, bx, cy - 0.018, 0.070, 0.036, label, face=face, edge=edge, size=5.8, radius=0.006)
    zhou.text(ax, x + 0.096, cy, "+", size=7.0, color=INK, weight="bold")
    zhou.text(ax, x + 0.183, cy, "+", size=7.0, color=INK, weight="bold")
    zhou.arrow(ax, (x + 0.262, cy), (x + 0.292, cy), color=CORAL_EDGE, lw=0.65, mutation=5.0)
    zhou.text(ax, x + 0.305, cy, "UAHL", size=6.1, color=CORAL_EDGE, weight="bold", ha="left")
    zhou.text(
        ax,
        x + w / 2,
        y + 0.018,
        r"$\mathcal{L}_{Dice}+\lambda_a\mathcal{L}_{Focal}+\lambda_b\mathcal{L}_{Entropy}$",
        size=5.6,
        color=CORAL_EDGE,
    )


def draw_inference_satellite(ax: plt.Axes, assets: dict[str, np.ndarray]) -> None:
    x, y, w, h = 0.510, 0.035, 0.440, 0.145
    task_satellite(ax, x, y, w, h, "MC-dropout inference")
    for offset in (0.010, 0.006, 0.002):
        ax.add_patch(
            Rectangle(
                (x + 0.018 + offset, y + 0.042 + offset * 0.4),
                0.052,
                0.064,
                facecolor="#202020",
                edgecolor=INK,
                linewidth=0.5,
                zorder=4,
            )
        )
    zhou.thumbnail(
        ax,
        assets["flair"],
        x + 0.018,
        y + 0.042,
        0.052,
        0.064,
        labels=assets["prediction"],
        cube=False,
    )
    zhou.text(ax, x + 0.044, y + 0.025, "T passes", size=4.9, color=MUTED)
    zhou.arrow(ax, (x + 0.078, y + 0.074), (x + 0.112, y + 0.074), lw=0.6, mutation=5.0)

    pred = assets["prediction"].astype(float)
    gt = assets["ground_truth"].astype(float)
    variance = np.abs(pred - gt)
    entropy_proxy = np.zeros_like(pred)
    entropy_proxy[1:, :] += np.abs(pred[1:, :] - pred[:-1, :])
    entropy_proxy[:, 1:] += np.abs(pred[:, 1:] - pred[:, :-1])
    tiles = [
        (x + 0.122, assets["flair"], assets["prediction"], "Mean", INK),
        (x + 0.218, variance, None, "Variance", "#E97831"),
        (x + 0.314, entropy_proxy, None, "Entropy", "#D63D48"),
    ]
    for tx, image, labels, label, border in tiles:
        zhou.thumbnail(ax, image, tx, y + 0.042, 0.052, 0.064, labels=labels, border=border, cube=False)
        zhou.text(ax, tx + 0.026, y + 0.025, label, size=4.9, color=border, weight="bold")


def draw_operator_key(ax: plt.Axes) -> None:
    y = 0.205
    zhou.slab(ax, 0.070, y, w=0.009, h=0.028, front=zhou.ENCODER, side=zhou.ENCODER_SIDE, top=zhou.ENCODER_TOP)
    zhou.text(ax, 0.083, y, "shared encoder feature", size=5.1, color=MUTED, ha="left")
    zhou.slab(ax, 0.235, y, w=0.009, h=0.028, front=zhou.DECODER, side=zhou.DECODER_SIDE, top=zhou.DECODER_TOP)
    zhou.text(ax, 0.248, y, "fused decoder feature", size=5.1, color=MUTED, ha="left")
    ax.plot([0.403, 0.445], [y, y], color="#6D747C", linewidth=0.7, linestyle=(0, (3, 2)))
    zhou.text(ax, 0.453, y, "level-matched skip", size=5.1, color=MUTED, ha="left")
    ax.plot([0.585, 0.627], [y, y], color=CORAL_EDGE, linewidth=0.9)
    zhou.text(ax, 0.635, y, "frequency guidance", size=5.1, color=MUTED, ha="left")
    zhou.op_circle(ax, 0.805, y, "C", radius=0.008, size=5.2)
    zhou.text(ax, 0.818, y, "concatenate", size=5.1, color=MUTED, ha="left")


def draw_confluence_spine(assets: dict[str, np.ndarray]) -> Figure:
    fig, ax = zhou.figure_canvas(190.0, 118.0)

    zhou.text(ax, 0.025, 0.970, "DG-CMFNet", size=9.0, weight="bold", ha="left", va="top")
    zhou.text(
        ax,
        0.025,
        0.940,
        "dual-granularity cross-modal confluence",
        size=6.0,
        color=MUTED,
        ha="left",
        va="top",
    )

    # Input fan.
    input_y = {"T1": 0.835, "T1ce": 0.720, "T2": 0.605, "FLAIR": 0.490}
    for name, y in input_y.items():
        zhou.thumbnail(
            ax,
            assets[name.lower()],
            0.035,
            y - 0.034,
            0.043,
            0.068,
            label=name,
            label_color=zhou.MODALITY_COLORS[name],
        )
    zhou.text(ax, 0.055, 0.415, "co-registered MRI", size=5.2, color=MUTED)

    encoder_positions = [
        (0.170, 0.750, 1, 8, 0.112, False),
        (0.280, 0.655, 2, 16, 0.100, False),
        (0.390, 0.555, 3, 32, 0.090, True),
        (0.500, 0.455, 4, 64, 0.080, True),
        (0.610, 0.355, 5, 128, 0.070, True),
        (0.700, 0.270, 6, 256, 0.060, False),
    ]

    # Four modality-specific routes enter different leaves of the L1 stack.
    target_offsets = (0.018, 0.006, -0.006, -0.018)
    for (name, y), offset in zip(input_y.items(), target_offsets):
        ax.add_patch(
            FancyArrowPatch(
                (0.083, y),
                (0.145, encoder_positions[0][1] + offset),
                arrowstyle="-|>",
                mutation_scale=5.8,
                linewidth=0.75,
                color=zhou.MODALITY_COLORS[name],
                connectionstyle="arc3,rad=0.12",
                zorder=5,
            )
        )

    # Descending shared-weight encoder spine.
    for x, y, level, channels, height, refined in encoder_positions:
        encoder_stage(ax, x, y, level, channels, height, graph_refined=refined)
    for current, following in zip(encoder_positions[:-1], encoder_positions[1:]):
        x1, y1 = current[0], current[1]
        x2, y2 = following[0], following[1]
        stage_arrow(ax, (x1 + 0.030, y1 - 0.005), (x2 - 0.028, y2 + 0.005))
        downsample_marker(ax, (x1 + x2) / 2, (y1 + y2) / 2)

    # Central global confluence hub.
    zhou.arrow(ax, (0.723, 0.270), (0.752, 0.270), color=GOLD_EDGE, lw=0.8, mutation=6.0)
    zhou.module_box(
        ax,
        0.752,
        0.225,
        0.090,
        0.090,
        "CG-GFM\n8 heads × 2",
        face=GOLD,
        edge=GOLD_EDGE,
        size=6.0,
        radius=0.012,
    )
    for row in range(2):
        for col, color in enumerate(("#6EA4D4", "#64B5A2", "#B38BCB", "#9AA9B7")):
            ax.add_patch(
                Rectangle(
                    (0.765 + col * 0.011, 0.236 + row * 0.012),
                    0.008,
                    0.009,
                    facecolor=color,
                    edgecolor=INK,
                    linewidth=0.35,
                    zorder=16,
                )
            )
    zhou.text(ax, 0.797, 0.205, "global token confluence", size=5.2, color=GOLD_EDGE)
    zhou.op_circle(ax, 0.855, 0.270, "C", radius=0.011, edge=GOLD_EDGE, size=6.4)
    zhou.arrow(ax, (0.842, 0.270), (0.844, 0.270), color=GOLD_EDGE, lw=0.7, mutation=5.0)

    # Rising decoder spine. D0 is deliberately close to the confluence hub;
    # D1-D5 form an open staircase rather than a mirrored U.
    decoder_positions = {
        0: (0.875, 0.300, 0.052),
        1: (0.865, 0.405, 0.060),
        2: (0.870, 0.515, 0.069),
        3: (0.885, 0.625, 0.078),
        4: (0.910, 0.735, 0.087),
        5: (0.938, 0.840, 0.096),
    }
    zhou.arrow(ax, (0.866, 0.278), (0.868, 0.292), color=GOLD_EDGE, lw=0.75, mutation=5.5)
    decoder_stage(ax, *decoder_positions[0][:2], 0, decoder_positions[0][2])

    concat_positions: dict[int, tuple[float, float]] = {}
    for stage in range(1, 6):
        x, y, height = decoder_positions[stage]
        concat = (x - 0.033, y)
        concat_positions[stage] = concat
        previous = decoder_positions[stage - 1]
        zhou.arrow(
            ax,
            (previous[0] + 0.006, previous[1] + previous[2] * 0.45),
            (concat[0], concat[1] - 0.010),
            lw=0.72,
            mutation=5.6,
            connectionstyle="arc3,rad=-0.08",
        )
        zhou.op_circle(ax, *concat, "C", radius=0.009, size=5.6)
        zhou.arrow(ax, (concat[0] + 0.009, concat[1]), (x - 0.010, y), lw=0.65, mutation=4.8)
        decoder_stage(ax, x, y, stage, height)

    # Level-matched skip chords span the open interior of the confluence shape.
    skip_pairs = [
        (encoder_positions[4], 1, -0.10),
        (encoder_positions[3], 2, -0.13),
        (encoder_positions[2], 3, -0.16),
        (encoder_positions[1], 4, -0.19),
        (encoder_positions[0], 5, -0.22),
    ]
    for encoder, target_stage, rad in skip_pairs:
        dashed_curve(
            ax,
            (encoder[0] + 0.028, encoder[1] + 0.004),
            concat_positions[target_stage],
            rad=rad,
        )

    # Three nested semantic-to-detail arcs sit outside the decoder staircase.
    fdfm_specs = [
        (0, 3, 0.925),
        (1, 4, 0.945),
        (2, 5, 0.965),
    ]
    for source_stage, target_stage, bulge_x in fdfm_specs:
        source = decoder_positions[source_stage]
        target = decoder_positions[target_stage]
        cubic_arrow(
            ax,
            (source[0] + 0.010, source[1]),
            (bulge_x, source[1] + 0.030),
            (bulge_x, target[1] - 0.030),
            (target[0] + 0.010, target[1]),
            color=CORAL_EDGE,
            lw=0.85,
            zorder=7,
        )

    zhou.module_box(
        ax,
        0.550,
        0.925,
        0.052,
        0.025,
        "FDFM",
        face=CORAL,
        edge=CORAL_EDGE,
        size=5.4,
        radius=0.005,
        zorder=15,
    )
    zhou.text(
        ax,
        0.612,
        0.937,
        "D0→D3  ·  D1→D4  ·  D2→D5",
        size=5.0,
        color=CORAL_EDGE,
        weight="bold",
        ha="left",
    )

    # Segmentation output grows directly out of the ascending spine.
    zhou.slab(
        ax,
        0.960,
        0.900,
        w=0.012,
        h=0.055,
        front=zhou.HEAD,
        side=zhou.HEAD_SIDE,
        top=zhou.HEAD_TOP,
        zorder=12,
    )
    zhou.arrow(ax, (0.945, 0.875), (0.955, 0.892), lw=0.7, mutation=5.2)
    zhou.thumbnail(
        ax,
        assets["flair"],
        0.943,
        0.930,
        0.037,
        0.052,
        labels=assets["prediction"],
        label="Segmentation",
        cube=True,
    )

    # Two small workflow satellites preserve training/inference information
    # without turning the architecture into stacked horizontal panels.
    draw_training_satellite(ax)
    draw_inference_satellite(ax, assets)
    zhou.text(ax, 0.825, 0.945, "single fused decoder", size=5.4, color=zhou.DECODER_SIDE)

    return fig


def save_figure(fig: Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".png"), dpi=320, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        type=Path,
        default=Path("Paper/figures/assets/dgcmfnet_architecture_mri_slices.npz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Paper/figures/dgcmfnet_confluence_spine"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    zhou.configure_matplotlib()
    assets = zhou.load_assets(args.assets)
    save_figure(draw_confluence_spine(assets), args.output_dir / "dgcmfnet_confluence_spine")


if __name__ == "__main__":
    main()
