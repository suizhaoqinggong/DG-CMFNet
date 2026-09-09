#!/usr/bin/env python3
"""Draw a DG-CMFNet-aligned architecture in the supplied horizontal style.

Figure contract
---------------
Core conclusion: DG-CMFNet retains four modality-specific feature streams under
one weight-shared encoder, performs joint local graph interaction at L3-L5 and
global token interaction at the bottleneck, then decodes concatenated features
with deep-to-shallow frequency guidance.
Archetype: schematic-led composite.
Outputs: editable SVG/PDF plus 600-dpi TIFF and PNG preview.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dgcmfnet_mplconfig")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from draw_multimodal_skip_fusion_replica import (
    BLUE,
    BLUE_EDGE,
    GOLD,
    GOLD_EDGE,
    GREEN,
    GREEN_EDGE,
    INK,
    ORANGE,
    ORANGE_EDGE,
    PURPLE,
    PURPLE_EDGE,
    arrow,
    configure_matplotlib,
    cuboid,
    encoder_wedge,
    label,
    lighten,
    load_mri,
    rounded_box,
    route,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

MM_PER_INCH = 25.4
CANVAS_W = 1600.0
CANVAS_H = 880.0

CORAL = "#E76F61"
CORAL_LIGHT = "#FBE3DE"
TEAL = "#4C9A93"
TEAL_LIGHT = "#E2F2EF"
VIOLET_LIGHT = "#F1EAF7"
GREEN_LIGHT = "#ECF5E7"
GOLD_LIGHT = "#FFF5D5"
NEUTRAL = "#69727C"
NEUTRAL_LIGHT = "#F3F5F6"

LANE_Y = [225.0, 365.0, 505.0, 645.0]
MODALITIES = ["T1", "T1ce", "T2", "FLAIR"]
LANE_FACES = [BLUE, GREEN, GOLD, ORANGE]
LANE_EDGES = [BLUE_EDGE, GREEN_EDGE, GOLD_EDGE, ORANGE_EDGE]


def figure_canvas(width_mm: float, height_mm: float) -> tuple[Figure, Axes]:
    fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax


def add_shifted_mri_inputs(ax: Axes, reference: Path) -> None:
    crop_y = [(104, 190), (229, 314), (353, 439), (478, 563)]
    for (y0, y1), center_y in zip(crop_y, LANE_Y):
        image = load_mri(reference, (53, 1054 + y0, 122, 1054 + y1))
        ax.imshow(
            image,
            extent=(72, 134, center_y + 43, center_y - 43),
            interpolation="lanczos",
            zorder=5,
        )
        ax.add_patch(
            Rectangle(
                (72, center_y - 43),
                62,
                86,
                fill=False,
                edgecolor=INK,
                linewidth=0.65,
                zorder=7,
            )
        )


def stage_badge(ax: Axes, x: float, y: float, text_value: str, *, face: str, edge: str) -> None:
    rounded_box(ax, x, y, 43, 22, edge=edge, face=face, lw=0.65, radius=7, zorder=20)
    label(ax, x + 21.5, y + 11, text_value, size=5.8, color=edge, weight="bold")


def concat_node(ax: Axes, x: float, y: float, *, radius: float = 11.0) -> None:
    ax.add_patch(Circle((x, y), radius, facecolor="white", edgecolor=TEAL, linewidth=0.9, zorder=30))
    label(ax, x, y + 0.5, "C", size=7.0, color=TEAL, weight="bold")


def graph_icon(ax: Axes, x: float, y: float, lane_color: str) -> None:
    points = [(x, y - 12), (x - 13, y + 8), (x + 14, y + 8), (x, y + 20)]
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
    for start, end in edges:
        x0, y0 = points[start]
        x1, y1 = points[end]
        ax.plot([x0, x1], [y0, y1], color="#91A0AA", linewidth=0.55, zorder=20)
    for idx, (px, py) in enumerate(points):
        face = lane_color if idx in {0, 3} else "#FFFFFF"
        ax.add_patch(Circle((px, py), 4.2, facecolor=face, edgecolor=GREEN_EDGE, linewidth=0.6, zorder=22))


def fdfm_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    radius: float,
    text_xy: tuple[float, float],
    mapping: str,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=7.0,
            linewidth=0.95,
            color=CORAL,
            connectionstyle=f"arc3,rad={radius}",
            shrinkA=1,
            shrinkB=1,
            zorder=18,
        )
    )
    label(ax, text_xy[0], text_xy[1], f"FDFM\n{mapping}", size=5.5, color=CORAL, weight="bold")


def draw_inputs_and_shared_encoder(ax: Axes, reference: Path) -> None:
    add_shifted_mri_inputs(ax, reference)
    rounded_box(
        ax,
        137,
        112,
        221,
        590,
        edge="#82909B",
        face="#FAFBFC",
        lw=0.75,
        dashed=True,
        radius=15,
        zorder=0,
    )

    for center_y, modality, face, edge in zip(LANE_Y, MODALITIES, LANE_FACES, LANE_EDGES):
        label(ax, 61, center_y, modality, size=7.4, ha="right")
        arrow(ax, (135, center_y), (149, center_y), lw=0.75, mutation=7.0)
        encoder_wedge(ax, center_y, face, edge)

    label(ax, 247, 37, "Weight-shared 3D encoder", size=8.2, weight="bold")
    label(ax, 247, 63, r"same parameters $\theta$; four retained modality streams", size=5.9, color=NEUTRAL)
    rounded_box(ax, 294, 121, 51, 27, edge="#82909B", face="#FFFFFF", lw=0.65, radius=8, zorder=25)
    label(ax, 319.5, 134.5, r"shared $\theta$", size=5.5, color=NEUTRAL, weight="bold")

    label(ax, 172, 718, "L1", size=5.2, color=NEUTRAL)
    label(ax, 201, 718, "L2", size=5.2, color=NEUTRAL)
    label(ax, 230, 718, "L3", size=5.2, color=GREEN_EDGE, weight="bold")
    label(ax, 288, 718, "L4", size=5.2, color=GREEN_EDGE, weight="bold")
    label(ax, 319, 718, "L5", size=5.2, color=GREEN_EDGE, weight="bold")
    label(ax, 247, 739, "FG-GIM selected at L3-L5", size=5.7, color=GREEN_EDGE, weight="bold")


def draw_joint_fggim(ax: Axes) -> None:
    rounded_box(
        ax,
        390,
        112,
        235,
        590,
        edge=GREEN_EDGE,
        face=GREEN_LIGHT,
        lw=0.9,
        dashed=True,
        radius=18,
        zorder=1,
    )
    label(ax, 507.5, 137, "FG-GIM", size=7.8, color=GREEN_EDGE, weight="bold")
    label(ax, 507.5, 159, "joint local graph interaction", size=5.7, color=NEUTRAL)
    stage_badge(ax, 433, 174, "L3", face="#FFFFFF", edge=GREEN_EDGE)
    stage_badge(ax, 486, 174, "L4", face="#FFFFFF", edge=GREEN_EDGE)
    stage_badge(ax, 539, 174, "L5", face="#FFFFFF", edge=GREEN_EDGE)

    node_points: list[tuple[float, float]] = []
    for center_y, face, edge, idx in zip(LANE_Y, LANE_FACES, LANE_EDGES, range(1, 5)):
        arrow(ax, (334, center_y), (418, center_y), lw=0.75)
        cuboid(ax, 421, center_y - 15, 22, 30, face, edge, depth=6, lw=0.55)
        graph_icon(ax, 507, center_y - 2, face)
        node_points.append((507, center_y - 2))
        arrow(ax, (531, center_y), (578, center_y), color=GREEN_EDGE, lw=0.7)
        cuboid(ax, 581, center_y - 15, 22, 30, lighten(face, 0.18), edge, depth=6, lw=0.55)
        label(ax, 432, center_y - 28, rf"$X_{idx}^l$", size=6.2)
        label(ax, 592, center_y - 29, rf"$\widetilde{{X}}_{idx}^l$", size=6.2)

    for (x0, y0), (x1, y1) in zip(node_points[:-1], node_points[1:]):
        ax.plot([x0, x1], [y0 + 20, y1 - 12], color=GREEN_EDGE, linewidth=0.75, linestyle=(0, (2, 2)), zorder=16)

    label(ax, 507.5, 680, r"$8^3$ pool · 4 heads · $3^3$ window", size=5.0, color=NEUTRAL)


def draw_auxiliary_skips(ax: Axes) -> None:
    rounded_box(
        ax,
        650,
        112,
        158,
        590,
        edge="#7B8790",
        face=NEUTRAL_LIGHT,
        lw=0.8,
        radius=16,
        zorder=1,
    )
    label(ax, 729, 137, "Auxiliary skip", size=7.1, weight="bold")
    label(ax, 729, 164, r"$[\mathrm{raw}\Vert\mathrm{refined}]\rightarrow1^3$ Conv", size=4.8, color=NEUTRAL)

    for center_y, face, edge, idx in zip(LANE_Y, LANE_FACES, LANE_EDGES, range(1, 5)):
        arrow(ax, (609, center_y), (669, center_y), lw=0.7)
        concat_node(ax, 680, center_y, radius=8.0)
        label(ax, 680, center_y + 19, "+ raw", size=4.8, color=NEUTRAL)
        rounded_box(ax, 694, center_y - 18, 70, 36, edge=edge, face=lighten(face, 0.80), lw=0.65, radius=6)
        label(ax, 729, center_y, "1×1×1\nConv", size=5.2, linespacing=1.0)
        arrow(ax, (764, center_y), (779, center_y), lw=0.65)
        cuboid(ax, 781, center_y - 13, 18, 26, face, edge, depth=5, lw=0.5)
        label(ax, 790, center_y - 25, rf"$\bar{{X}}_{idx}^l$", size=5.9)


def draw_stagewise_concat(ax: Axes) -> None:
    rounded_box(
        ax,
        835,
        132,
        205,
        550,
        edge=TEAL,
        face=TEAL_LIGHT,
        lw=0.95,
        dashed=True,
        radius=20,
        zorder=1,
    )
    label(ax, 937.5, 160, "Stage-wise skip fusion", size=7.4, color=TEAL, weight="bold")
    label(ax, 937.5, 183, "direct modality concatenation", size=5.6, color=NEUTRAL)
    stage_badge(ax, 916, 199, "L1-L5", face="#FFFFFF", edge=TEAL)

    icon_y = [275, 345, 415, 485]
    for y, face, edge, center_y in zip(icon_y, LANE_FACES, LANE_EDGES, LANE_Y):
        route(ax, [(804, center_y), (822, center_y), (822, y), (870, y)], lw=0.65)
        cuboid(ax, 875, y - 11, 16, 22, face, edge, depth=5, lw=0.5)

    label(ax, 955, 386, r"$S_l=[\bar{X}_1^l\Vert\bar{X}_2^l\Vert\bar{X}_3^l\Vert\bar{X}_4^l]$", size=6.5)
    label(ax, 937.5, 552, "Direct concat; no projection", size=5.5, color=NEUTRAL)
    arrow(ax, (1040, 407), (1136, 407), color=TEAL, lw=0.9)
    label(ax, 1084, 388, r"$S_l$", size=7.3, color=TEAL, weight="bold")


def draw_cggfm_bottleneck(ax: Axes) -> None:
    colors = list(zip(LANE_EDGES, [765, 781, 797, 813]))
    for idx, (color, y) in enumerate(colors):
        start_x = 291 + idx * 10
        route(ax, [(start_x, 683), (start_x, y), (425, y)], color=color, lw=0.65, dashed=True)

    rounded_box(ax, 430, 748, 310, 112, edge=PURPLE_EDGE, face=VIOLET_LIGHT, lw=0.85, radius=14)
    label(ax, 585, 772, "CG-GFM", size=7.7, color=PURPLE_EDGE, weight="bold")
    label(ax, 585, 797, "four bottleneck streams → global MHSA", size=5.4, color=NEUTRAL)
    label(ax, 585, 820, "1³ patches · 256-d · 8 heads · 2 blocks", size=5.2, color=NEUTRAL)
    label(ax, 585, 842, "split/fold → four refined streams", size=5.1, color=NEUTRAL)

    arrow(ax, (740, 804), (785, 804), color=PURPLE_EDGE, lw=0.8)
    concat_node(ax, 800, 804, radius=10.0)
    label(ax, 800, 837, "modality concat", size=5.0, color=TEAL)
    arrow(ax, (811, 804), (848, 804), color=TEAL, lw=0.8)
    cuboid(ax, 852, 785, 34, 38, PURPLE, PURPLE_EDGE, depth=9, lw=0.65)
    label(ax, 869, 770, "D0 · 1024 ch", size=5.7, color=PURPLE_EDGE, weight="bold")
    route(ax, [(895, 804), (1320, 804), (1320, 752)], lw=0.85)


def decoder_block(ax: Axes, x: float, y: float, w: float, h: float, stage: str, channels: int) -> None:
    cuboid(ax, x, y, w, h, PURPLE, PURPLE_EDGE, depth=10, lw=0.7)
    label(ax, x + w / 2, y + h / 2, stage, size=6.3, color=PURPLE_EDGE, weight="bold")
    label(ax, x + w + 18, y + h / 2, f"{channels}", size=5.3, color=NEUTRAL, ha="left")


def draw_frequency_guided_decoder(ax: Axes) -> None:
    label(ax, 1320, 38, "Shared frequency-guided decoder", size=8.2, weight="bold")
    label(ax, 1320, 64, "skip concatenation + FDFM deep-to-shallow guidance", size=5.7, color=NEUTRAL)

    blocks = [
        (1296, 121, 48, 30, "D5", 32),
        (1286, 220, 68, 38, "D4", 64),
        (1276, 329, 88, 42, "D3", 128),
        (1267, 446, 106, 48, "D2", 256),
        (1258, 568, 124, 54, "D1", 512),
        (1249, 693, 142, 58, "D0", 1024),
    ]
    for x, y, w, h, stage, channels in blocks:
        decoder_block(ax, x, y, w, h, stage, channels)

    arrow(ax, (1320, 693), (1320, 622), lw=0.8)
    arrow(ax, (1320, 568), (1320, 494), lw=0.8)
    arrow(ax, (1320, 446), (1320, 371), lw=0.8)
    arrow(ax, (1320, 329), (1320, 258), lw=0.8)
    arrow(ax, (1320, 220), (1320, 151), lw=0.8)

    concat_node(ax, 1150, 407, radius=11.0)
    arrow(ax, (1161, 407), (1275, 350), color=TEAL, lw=0.8)
    label(ax, 1205, 424, "decoder skip\nconcatenation", size=5.3, color=TEAL, linespacing=1.0)

    fdfm_arrow(ax, (1391, 722), (1367, 350), radius=-0.30, text_xy=(1510, 540), mapping="D0→D3")
    fdfm_arrow(ax, (1382, 595), (1357, 239), radius=-0.25, text_xy=(1525, 418), mapping="D1→D4")
    fdfm_arrow(ax, (1373, 470), (1347, 136), radius=-0.20, text_xy=(1540, 295), mapping="D2→D5")

    arrow(ax, (1320, 121), (1320, 103), lw=0.8)
    rounded_box(ax, 1278, 81, 84, 22, edge=PURPLE_EDGE, face="#FFFFFF", lw=0.65, radius=5)
    label(ax, 1320, 92, "1×1×1 Conv", size=5.3, color=PURPLE_EDGE)
    arrow(ax, (1320, 81), (1320, 74), lw=0.7)
    label(ax, 1320, 19, "4-class segmentation", size=6.0, color=PURPLE_EDGE, weight="bold")


def draw_legend(ax: Axes) -> None:
    del ax


def build_figure(reference: Path, width_mm: float) -> Figure:
    height_mm = width_mm * CANVAS_H / CANVAS_W
    fig, ax = figure_canvas(width_mm, height_mm)
    draw_inputs_and_shared_encoder(ax, reference)
    draw_joint_fggim(ax)
    draw_auxiliary_skips(ax)
    draw_stagewise_concat(ax)
    draw_cggfm_bottleneck(ax)
    draw_frequency_guided_decoder(ax)
    return fig


def save_outputs(fig: Figure, output_dir: Path, stem: str, dpi: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches=None, pad_inches=0)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches=None, pad_inches=0)
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches=None, pad_inches=0)
    fig.savefig(
        output_dir / f"{stem}.tiff",
        dpi=dpi,
        bbox_inches=None,
        pad_inches=0,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("reference_architecture.jpg"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Paper/figures/dgcmfnet_aligned_architecture"),
    )
    parser.add_argument("--stem", default="dgcmfnet_aligned_architecture")
    parser.add_argument("--width-mm", type=float, default=183.0)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.reference.is_file():
        raise FileNotFoundError(f"Reference image not found: {args.reference}")
    configure_matplotlib()
    fig = build_figure(args.reference, args.width_mm)
    save_outputs(fig, args.output_dir, args.stem, args.dpi)
    plt.close(fig)


if __name__ == "__main__":
    main()
