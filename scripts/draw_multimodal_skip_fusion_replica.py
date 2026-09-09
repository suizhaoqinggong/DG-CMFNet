#!/usr/bin/env python3
"""Reproduce the provided multi-modal skip-fusion architecture schematic.

Figure contract
---------------
Core conclusion: modality-specific encoders are refined by FG-GIM, fused at
each skip scale, and decoded by a shared U-Net decoder, while the deepest
features are fused at the bottleneck.
Archetype: schematic-led composite.
Outputs: editable SVG/PDF plus 600-dpi TIFF and PNG preview.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dgcmfnet_mplconfig")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from PIL import Image

MM_PER_INCH = 25.4
CANVAS_W = 1260.0
CANVAS_H = 692.0
REFERENCE_TOP = 1054

INK = "#111111"
BLUE = "#6FA0DC"
BLUE_EDGE = "#315F9E"
GREEN = "#9BC56B"
GREEN_EDGE = "#4E792C"
GOLD = "#F3B832"
GOLD_EDGE = "#A87000"
ORANGE = "#EF8C4B"
ORANGE_EDGE = "#C65B21"
PURPLE = "#CDB8E4"
PURPLE_EDGE = "#65418A"
GREY = "#B9B9B9"
GREY_EDGE = "#6D6D6D"
YELLOW_EDGE = "#D7A800"
CREAM = "#FFF9DD"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def canvas(width_mm: float, height_mm: float) -> tuple[Figure, Axes]:
    fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax


def label(
    ax: Axes,
    x: float,
    y: float,
    value: str,
    *,
    size: float = 7.0,
    color: str = INK,
    weight: str = "normal",
    ha: str = "center",
    va: str = "center",
    style: str = "normal",
    zorder: int = 30,
    linespacing: float = 1.05,
) -> None:
    ax.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        fontstyle=style,
        zorder=zorder,
        linespacing=linespacing,
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 0.85,
    mutation: float = 7.0,
    zorder: int = 15,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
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
    zorder: int = 12,
) -> None:
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
    ax.add_patch(
        PathPatch(
            MplPath(points, codes),
            fill=False,
            edgecolor=color,
            linewidth=lw,
            linestyle=(0, (3.0, 2.2)) if dashed else "solid",
            capstyle="round",
            joinstyle="round",
            zorder=zorder,
        )
    )
    if arrowhead:
        arrow(ax, points[-2], points[-1], color=color, lw=lw, mutation=6.5, zorder=zorder + 1)


def lighten(hex_color: str, amount: float) -> str:
    value = hex_color.lstrip("#")
    rgb = [int(value[i : i + 2], 16) for i in (0, 2, 4)]
    mixed = [round(channel + (255 - channel) * amount) for channel in rgb]
    return "#" + "".join(f"{channel:02X}" for channel in mixed)


def cuboid(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    face: str,
    edge: str,
    *,
    depth: float = 9.0,
    lw: float = 0.7,
    zorder: int = 20,
) -> None:
    top = Polygon(
        [(x, y), (x + depth, y - depth), (x + w + depth, y - depth), (x + w, y)],
        closed=True,
        facecolor=lighten(face, 0.50),
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    side = Polygon(
        [(x + w, y), (x + w + depth, y - depth), (x + w + depth, y + h - depth), (x + w, y + h)],
        closed=True,
        facecolor=lighten(edge, 0.28),
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    front = Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder + 1)
    ax.add_patch(top)
    ax.add_patch(side)
    ax.add_patch(front)


def rounded_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    edge: str,
    face: str = "white",
    lw: float = 0.9,
    dashed: bool = False,
    radius: float = 13.0,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={radius}",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            linestyle=(0, (3.0, 2.0)) if dashed else "solid",
            zorder=zorder,
        )
    )


def encoder_wedge(
    ax: Axes,
    center_y: float,
    face: str,
    edge: str,
) -> None:
    ax.add_patch(
        Polygon(
            [(150, center_y - 50), (334, center_y - 23), (334, center_y + 23), (150, center_y + 50)],
            closed=True,
            facecolor=lighten(face, 0.76),
            edgecolor=edge,
            linewidth=0.65,
            zorder=1,
        )
    )
    bars = [
        (164, center_y - 37, 11, 73),
        (193, center_y - 31, 10, 61),
        (222, center_y - 23, 9, 45),
        (286, center_y - 14, 8, 27),
        (313, center_y - 18, 9, 35),
    ]
    for x, y, w, h in bars:
        cuboid(ax, x, y, w, h, face, edge, depth=6, lw=0.58, zorder=6)
    label(ax, 259, center_y + 1, r"$\cdots$", size=10.0)
    ax.add_patch(
        FancyBboxPatch(
            (304, center_y - 28),
            29,
            56,
            boxstyle="round,pad=0.0,rounding_size=3",
            fill=False,
            edgecolor=edge,
            linewidth=0.65,
            linestyle=(0, (3, 2)),
            zorder=12,
        )
    )
    label(ax, 318, center_y - 43, r"$l$", size=9.0, style="italic")


def load_mri(reference: Path, crop: tuple[int, int, int, int]) -> Image.Image:
    with Image.open(reference) as source:
        return source.crop(crop).convert("RGB")


def add_mri_inputs(ax: Axes, reference: Path) -> None:
    crops = [
        (53, REFERENCE_TOP + 104, 122, REFERENCE_TOP + 190),
        (53, REFERENCE_TOP + 229, 122, REFERENCE_TOP + 314),
        (53, REFERENCE_TOP + 353, 122, REFERENCE_TOP + 439),
        (53, REFERENCE_TOP + 478, 122, REFERENCE_TOP + 563),
    ]
    extents = [(54, 121, 104, 190), (54, 121, 229, 314), (54, 121, 353, 439), (54, 121, 478, 563)]
    for crop, (x0, x1, y0, y1) in zip(crops, extents):
        image = load_mri(reference, crop)
        ax.imshow(image, extent=(x0, x1, y1, y0), interpolation="lanczos", zorder=5)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK, linewidth=0.65, zorder=7))


def draw_encoder_lanes(ax: Axes, reference: Path) -> None:
    centers = [150, 275, 400, 525]
    modalities = ["T1", "T1ce", "T2", "FLAIR"]
    faces = [BLUE, GREEN, GOLD, ORANGE]
    edges = [BLUE_EDGE, GREEN_EDGE, GOLD_EDGE, ORANGE_EDGE]

    add_mri_inputs(ax, reference)
    for center_y, modality, face, edge in zip(centers, modalities, faces, edges):
        label(ax, 47, center_y, modality, size=8.1, ha="right")
        arrow(ax, (122, center_y), (149, center_y), lw=0.8, mutation=7.5)
        encoder_wedge(ax, center_y, face, edge)
        arrow(ax, (334, center_y), (366, center_y), lw=0.85)

        rounded_box(ax, 368, center_y - 20, 74, 40, edge=edge, face=lighten(face, 0.81), lw=0.75, radius=6)
        label(ax, 405, center_y, "FG-GIM", size=6.6)
        arrow(ax, (442, center_y), (483, center_y), lw=0.85)

        cuboid(ax, 486, center_y - 18, 30, 36, face, edge, depth=10, lw=0.65)
        label(ax, 548, center_y - 8, rf"$\widetilde{{X}}_{{{centers.index(center_y) + 1}}}^l$", size=10.2)

    route(ax, [(516, 150), (602, 150), (602, 212), (643, 212)], lw=0.8)
    route(ax, [(516, 275), (602, 275), (602, 250), (643, 250)], lw=0.8)
    route(ax, [(516, 400), (602, 400), (602, 250), (643, 250)], lw=0.8)
    route(ax, [(516, 525), (602, 525), (602, 250), (643, 250)], lw=0.8)

    # Encoder-stage bracket and captions.
    route(ax, [(78, 580), (78, 586), (447, 586), (447, 580)], lw=0.7, arrowhead=False)
    ax.plot([264, 264], [586, 593], color=INK, linewidth=0.7, zorder=15)
    label(ax, 151, 615, "... earlier stages ...", size=6.5)
    label(ax, 264, 614, r"$l$", size=9.0, style="italic")
    label(ax, 363, 615, "... deeper stages ...", size=6.5)


def draw_skip_fusion(ax: Axes) -> None:
    rounded_box(ax, 643, 116, 357, 406, edge=YELLOW_EDGE, face=CREAM, lw=1.0, dashed=True, radius=24)
    label(ax, 821, 148, "Multi-modal skip fusion", size=8.4, color="#B18400", weight="bold")

    rounded_box(ax, 658, 176, 327, 129, edge=BLUE_EDGE, face="#FFFFFF", lw=0.95, dashed=True, radius=19)
    label(ax, 821, 201, "Original: mean", size=8.3, color="#4477B6", weight="bold")
    label(ax, 821, 251, r"$S_l=\dfrac{1}{M}\sum_{m=1}^{M}\widetilde{X}_m^l$", size=13.2)

    label(ax, 821, 328, "or", size=7.2)

    rounded_box(ax, 658, 346, 327, 156, edge=GREEN_EDGE, face="#FFFFFF", lw=0.95, dashed=True, radius=19)
    label(ax, 821, 372, "Improved: concat + 1x1x1 conv", size=8.1, color=GREEN_EDGE, weight="bold")
    label(ax, 724, 416, r"$[\widetilde{X}_1^l\;\Vert\;\cdots\;\Vert\;\widetilde{X}_M^l]$", size=9.7)

    cuboid(ax, 667, 449, 15, 21, BLUE, BLUE_EDGE, depth=5, lw=0.5)
    cuboid(ax, 696, 449, 15, 21, GREEN, GREEN_EDGE, depth=5, lw=0.5)
    label(ax, 737, 460, r"$\cdots$", size=8.5)
    cuboid(ax, 760, 449, 15, 21, ORANGE, ORANGE_EDGE, depth=5, lw=0.5)
    arrow(ax, (782, 460), (817, 460), lw=0.8)

    rounded_box(ax, 820, 421, 111, 72, edge=GREEN_EDGE, face=lighten(GREEN, 0.79), lw=0.7, radius=7)
    label(ax, 875, 457, "Conv 1x1x1\n+ BN + ReLU", size=7.0, linespacing=1.15)
    arrow(ax, (931, 460), (954, 460), lw=0.8)
    label(ax, 967, 460, r"$S_l$", size=10.0)

    arrow(ax, (1000, 326), (1031, 326), lw=0.9)
    cuboid(ax, 1033, 313, 28, 36, PURPLE, PURPLE_EDGE, depth=9, lw=0.7)
    label(ax, 1051, 286, r"$S_l$", size=10.0)
    arrow(ax, (1070, 331), (1140, 331), lw=0.9)
    label(ax, 1106, 373, "U-Net skip\nconnection", size=7.0, color=PURPLE_EDGE, linespacing=1.08)


def draw_decoder(ax: Axes) -> None:
    # Bottleneck-to-decoder route and blocks.
    route(ax, [(858, 637), (1183, 637), (1183, 581)], lw=0.85)
    cuboid(ax, 1123, 529, 111, 57, PURPLE, PURPLE_EDGE, depth=14, lw=0.7)
    arrow(ax, (1183, 529), (1183, 468), lw=0.85)
    cuboid(ax, 1147, 421, 63, 42, PURPLE, PURPLE_EDGE, depth=12, lw=0.7)
    arrow(ax, (1183, 421), (1183, 360), lw=0.85)

    # Skip-add block.
    cuboid(ax, 1142, 309, 82, 43, PURPLE, PURPLE_EDGE, depth=12, lw=0.75)
    ax.add_patch(Circle((1183, 331), 10.3, facecolor="white", edgecolor=INK, linewidth=0.75, zorder=31))
    ax.plot([1177, 1189], [331, 331], color=INK, linewidth=0.8, zorder=32)
    ax.plot([1183, 1183], [325, 337], color=INK, linewidth=0.8, zorder=32)

    arrow(ax, (1183, 309), (1183, 282), lw=0.85)
    label(ax, 1183, 273, r"$\cdots$", size=9.0)
    arrow(ax, (1183, 254), (1183, 227), lw=0.85)
    cuboid(ax, 1151, 187, 55, 39, PURPLE, PURPLE_EDGE, depth=10, lw=0.7)
    arrow(ax, (1183, 187), (1183, 158), lw=0.85)
    cuboid(ax, 1167, 128, 28, 26, PURPLE, PURPLE_EDGE, depth=8, lw=0.7)
    arrow(ax, (1183, 128), (1183, 96), lw=0.85)


def draw_bottleneck(ax: Axes) -> None:
    lane_data: Iterable[tuple[float, str]] = [
        (612, BLUE_EDGE),
        (625, GREEN_EDGE),
        (638, GOLD_EDGE),
        (651, ORANGE_EDGE),
    ]
    starts = [(493, 544), (499, 544), (505, 544), (511, 544)]
    for (end_y, color), (start_x, start_y) in zip(lane_data, starts):
        route(ax, [(start_x, start_y), (start_x, end_y), (615, end_y)], color=color, lw=0.75, dashed=True)

    rounded_box(ax, 620, 599, 158, 71, edge=GREY_EDGE, face="#F2F2F2", lw=0.75, radius=10)
    label(ax, 699, 634, "Bottleneck fusion\n(across modalities)", size=7.0, linespacing=1.12)
    arrow(ax, (778, 635), (817, 635), lw=0.8)
    cuboid(ax, 820, 618, 29, 36, GREY, GREY_EDGE, depth=10, lw=0.65)
    arrow(ax, (859, 637), (882, 637), lw=0.8)


def draw_titles(ax: Axes) -> None:
    label(ax, 190, 37, "Modality-specific\nencoders", size=8.8, weight="bold", linespacing=1.0)
    label(ax, 448, 37, "FG-GIM refined\nskip features", size=8.8, weight="bold", linespacing=1.0)
    label(ax, 1171, 31, "Shared decoder", size=8.8, weight="bold")
    label(ax, 1183, 70, "Segmentation\nprediction", size=7.0, linespacing=1.05)


def build_figure(reference: Path, width_mm: float) -> Figure:
    height_mm = width_mm * CANVAS_H / CANVAS_W
    fig, ax = canvas(width_mm, height_mm)
    draw_titles(ax)
    draw_encoder_lanes(ax, reference)
    draw_skip_fusion(ax)
    draw_bottleneck(ax)
    draw_decoder(ax)
    return fig


def save_outputs(fig: Figure, output_dir: Path, stem: str, dpi: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches=None, pad_inches=0)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches=None, pad_inches=0)
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches=None, pad_inches=0)
    fig.savefig(output_dir / f"{stem}.tiff", dpi=dpi, bbox_inches=None, pad_inches=0, pil_kwargs={"compression": "tiff_lzw"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("reference_architecture.jpg"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Paper/figures/multimodal_skip_fusion_replica"),
    )
    parser.add_argument("--stem", default="multimodal_skip_fusion_replica")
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
