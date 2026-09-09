#!/usr/bin/env python3
"""Draw a clean, dimension-free DG-CMFNet architecture schematic.

The four repeated encoder branches are compressed into one representative
funnel containing four colour-coded modality streams. This preserves the true
topology while avoiding four visually redundant encoder drawings.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dgcmfnet_clean_mplconfig")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath


MM_PER_INCH = 25.4
CANVAS_W = 2300.0
CANVAS_H = 920.0
FINAL_WIDTH_MM = 183.0

PAPER = "#FFFFFF"
INK = "#17202A"
MUTED = "#687786"
LIGHT = "#A4AFB9"
GRID = "#D9E0E7"

BLUE = "#4D79A7"
BLUE_FILL = "#EEF4FA"
FG = "#C7555A"
FG_FILL = "#F9E9E9"
CG = "#7762AC"
CG_FILL = "#EEE9F7"
DEC = "#4F9864"
DEC_FILL = "#E8F3EA"
FDFM = "#38A6B9"
FDFM_FILL = "#E5F5F7"
OUT = "#935AA0"
OUT_FILL = "#F3E9F5"

MODALITIES = (
    ("T1", "#78A8D8", "#3F78B1"),
    ("T1ce", "#7FBE82", "#43884A"),
    ("T2", "#E9B83E", "#B27B00"),
    ("FLAIR", "#E58B58", "#B95625"),
)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": PAPER,
            "savefig.facecolor": PAPER,
        }
    )


def make_canvas(width_mm: float) -> tuple[Figure, Axes]:
    height_mm = width_mm * CANVAS_H / CANVAS_W
    fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(0, CANVAS_H)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax


def text(
    ax: Axes,
    x: float,
    y: float,
    value: str,
    *,
    size: float = 7.0,
    color: str = INK,
    weight: str = "normal",
    style: str = "normal",
    ha: str = "center",
    va: str = "center",
    zorder: int = 40,
    linespacing: float = 1.05,
) -> None:
    ax.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        fontweight=weight,
        fontstyle=style,
        ha=ha,
        va=va,
        zorder=zorder,
        linespacing=linespacing,
    )


def rounded_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    face: str = PAPER,
    edge: str = GRID,
    lw: float = 1.0,
    radius: float = 14.0,
    dashed: bool = False,
    alpha: float = 1.0,
    zorder: int = 3,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            linestyle=(0, (5, 3)) if dashed else "solid",
            alpha=alpha,
            zorder=zorder,
        )
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 0.9,
    dashed: bool = False,
    mutation: float = 8.0,
    connectionstyle: str = "arc3",
    zorder: int = 20,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation,
            linewidth=lw,
            color=color,
            linestyle=(0, (4, 3)) if dashed else "solid",
            connectionstyle=connectionstyle,
            shrinkA=2,
            shrinkB=2,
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
    ax.add_patch(
        PathPatch(
            MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)),
            fill=False,
            edgecolor=color,
            linewidth=lw,
            linestyle=(0, (4, 3)) if dashed else "solid",
            capstyle="round",
            joinstyle="round",
            zorder=zorder,
        )
    )
    if arrowhead:
        arrow(
            ax,
            points[-2],
            points[-1],
            color=color,
            lw=lw,
            dashed=dashed,
            mutation=7.0,
            zorder=zorder + 1,
        )


def lighten(hex_color: str, amount: float) -> str:
    raw = hex_color.lstrip("#")
    rgb = [int(raw[index : index + 2], 16) for index in (0, 2, 4)]
    mixed = [round(channel + (255 - channel) * amount) for channel in rgb]
    return "#" + "".join(f"{channel:02X}" for channel in mixed)


def feature_stack(ax: Axes, cx: float, cy: float, width: float, height: float, *, zorder: int = 24) -> None:
    """Four offset feature slabs, one for each MRI modality."""
    offsets = ((-12, 10), (-4, 5), (4, 0), (12, -5))
    for (dx, dy), (_, face, edge) in zip(offsets, MODALITIES):
        x = cx + dx - width / 2
        y = cy + dy - height / 2
        ax.add_patch(
            Rectangle(
                (x, y),
                width,
                height,
                facecolor=face,
                edgecolor=edge,
                linewidth=0.65,
                zorder=zorder,
            )
        )
        ax.add_patch(
            Polygon(
                [(x, y + height), (x + 6, y + height + 6), (x + width + 6, y + height + 6), (x + width, y + height)],
                closed=True,
                facecolor=lighten(face, 0.55),
                edgecolor=edge,
                linewidth=0.55,
                zorder=zorder + 1,
            )
        )


def single_block(
    ax: Axes,
    cx: float,
    cy: float,
    width: float,
    height: float,
    *,
    face: str,
    edge: str,
    label: str,
    size: float = 6.2,
) -> None:
    rounded_box(ax, cx - width / 2, cy - height / 2, width, height, face=face, edge=edge, lw=1.0, radius=12, zorder=20)
    ax.add_patch(
        Polygon(
            [
                (cx - width / 2, cy + height / 2),
                (cx - width / 2 + 9, cy + height / 2 + 9),
                (cx + width / 2 + 9, cy + height / 2 + 9),
                (cx + width / 2, cy + height / 2),
            ],
            closed=True,
            facecolor=lighten(face, 0.45),
            edgecolor=edge,
            linewidth=0.75,
            zorder=21,
        )
    )
    text(ax, cx, cy, label, size=size, color=edge, weight="bold", zorder=25)


def draw_brain(ax: Axes, cx: float, cy: float, *, edge: str, segmentation: bool = False) -> None:
    rounded_box(ax, cx - 31, cy - 38, 62, 76, face="#19222C", edge=edge, lw=0.9, radius=7, zorder=18)
    ax.add_patch(Ellipse((cx, cy), 43, 58, facecolor="#AFB7BF", edgecolor="#E5E9ED", linewidth=0.55, zorder=20))
    if segmentation:
        for width, height, face in ((31, 40, "#4A90D9"), (23, 29, "#79C66D"), (13, 17, "#EEC747")):
            ax.add_patch(Ellipse((cx + 6, cy + 2), width, height, facecolor=face, edgecolor="none", alpha=0.9, zorder=22))
    else:
        ax.add_patch(Ellipse((cx - 7, cy), 12, 26, angle=-10, facecolor="#5D6873", edgecolor="none", zorder=21))
        ax.add_patch(Ellipse((cx + 7, cy), 12, 26, angle=10, facecolor="#5D6873", edgecolor="none", zorder=21))


def draw_inputs(ax: Axes) -> None:
    text(ax, 105, 748, "MRI modalities", size=6.2, weight="bold", color=MUTED)
    centers = (645, 535, 425, 315)
    for cy, (name, _, edge) in zip(centers, MODALITIES):
        draw_brain(ax, 72, cy, edge=edge)
        text(ax, 72, cy - 52, name, size=5.7, color=edge, weight="bold")
        arrow(ax, (107, cy), (176, 510 + (cy - 480) * 0.12), color=edge, lw=0.7, mutation=6.5, zorder=14)


def draw_encoder(ax: Axes) -> tuple[list[float], float]:
    center_y = 500.0
    stage_x = [285, 420, 555, 690, 825, 940]
    heights = [132, 116, 98, 82, 68, 56]

    funnel = Polygon(
        [(185, 390), (185, 650), (1000, 565), (1000, 435)],
        closed=True,
        facecolor=BLUE_FILL,
        edgecolor=BLUE,
        linewidth=1.1,
        zorder=5,
    )
    ax.add_patch(funnel)

    text(ax, 580, 683, "Modality-specific encoders ×4", size=7.4, color=BLUE, weight="bold")
    text(ax, 580, 656, "same architecture · independent parameters · no early modality mixing", size=5.4, color=MUTED, style="italic")

    # One quiet region replaces three separate FG-GIM boxes.
    rounded_box(ax, 505, 405, 380, 190, face=FG_FILL, edge=FG, lw=0.95, radius=20, dashed=True, alpha=0.34, zorder=6)
    rounded_box(ax, 620, 579, 150, 34, face=PAPER, edge=FG, lw=0.9, radius=10, zorder=28)
    text(ax, 695, 596, "FG-GIM ×3", size=5.7, color=FG, weight="bold", zorder=30)

    for index, (x, height) in enumerate(zip(stage_x, heights)):
        feature_stack(ax, x, center_y, 30, height)
        if index < len(stage_x) - 1:
            arrow(ax, (x + 34, center_y), (stage_x[index + 1] - 33, center_y), color=BLUE, lw=0.72, mutation=6.5, zorder=25)

    text(ax, 285, 360, "shallow", size=5.4, color=MUTED)
    text(ax, 940, 360, "deep", size=5.4, color=MUTED)
    arrow(ax, (325, 360), (900, 360), color=LIGHT, lw=0.7, mutation=6.5, zorder=8)
    return stage_x, center_y


def draw_skip_bus(ax: Axes, encoder_x: Sequence[float]) -> None:
    bus_y = 733
    ax.plot([encoder_x[0], 1910], [bus_y, bus_y], color=CG, linewidth=1.1, zorder=9)
    rounded_box(ax, 780, 716, 360, 34, face=PAPER, edge=CG, lw=0.85, radius=10, zorder=28)
    text(ax, 960, 733, "Multi-scale skip bus · modality concat", size=5.5, color=CG, weight="bold", zorder=30)

    for x in encoder_x[:-1]:
        ax.plot([x, x], [570, bus_y], color=lighten(CG, 0.42), linewidth=0.72, zorder=8)
        ax.add_patch(Ellipse((x, bus_y), 9, 9, facecolor=PAPER, edgecolor=CG, linewidth=0.7, zorder=15))


def draw_global_fusion(ax: Axes) -> tuple[float, float]:
    arrow(ax, (980, 500), (1035, 500), color=BLUE, lw=0.9, mutation=7.5)
    rounded_box(ax, 1040, 418, 150, 164, face=CG_FILL, edge=CG, lw=1.05, radius=18, zorder=16)
    text(ax, 1115, 548, "CG-GFM", size=6.5, color=CG, weight="bold")
    text(ax, 1115, 522, "global fusion", size=5.1, color=MUTED)
    feature_stack(ax, 1115, 468, 28, 58)

    arrow(ax, (1193, 500), (1234, 500), color=CG, lw=0.9, mutation=7.5)
    rounded_box(ax, 1238, 447, 110, 106, face=PAPER, edge=CG, lw=1.0, radius=15, zorder=16)
    text(ax, 1293, 526, "Concat", size=5.8, color=CG, weight="bold")
    text(ax, 1293, 485, "[ || ]", size=7.0, color=INK, weight="bold")
    return 1293, 447


def draw_decoder(ax: Axes, bottleneck: tuple[float, float]) -> list[tuple[float, float]]:
    decoder_xy = [(1380, 385), (1495, 440), (1610, 500), (1725, 560), (1840, 620), (1955, 675)]
    sizes = [(72, 54), (82, 58), (92, 63), (103, 69), (114, 76), (126, 84)]

    text(ax, 1690, 792, "Shared decoder", size=7.4, color=DEC, weight="bold")
    text(ax, 1690, 766, "upsample · concatenate skip · refine", size=5.4, color=MUTED, style="italic")

    arrow(ax, (bottleneck[0], bottleneck[1]), (decoder_xy[0][0] - 40, decoder_xy[0][1]), color=CG, lw=1.0, mutation=7.5, connectionstyle="arc3,rad=-0.15")

    for index, ((cx, cy), (w, h)) in enumerate(zip(decoder_xy, sizes)):
        single_block(
            ax,
            cx,
            cy,
            w,
            h,
            face=CG_FILL if index == 0 else DEC_FILL,
            edge=CG if index == 0 else DEC,
            label="B" if index == 0 else f"D{index}",
            size=5.8,
        )
        if index < len(decoder_xy) - 1:
            next_x, next_y = decoder_xy[index + 1]
            arrow(ax, (cx + w / 2 + 8, cy + 4), (next_x - sizes[index + 1][0] / 2 - 7, next_y - 5), color=DEC, lw=1.0, mutation=7.5, zorder=25)

    # The bus-to-decoder drops are quiet and share one visual channel.
    for x, y in decoder_xy[1:]:
        route(ax, [(x, 728), (x, y + 52)], color=CG, lw=0.72, arrowhead=True, zorder=10)

    # A single readable semantic path replaces three overlapping FDFM arcs.
    rounded_box(ax, 1570, 255, 175, 55, face=FDFM_FILL, edge=FDFM, lw=0.9, radius=14, zorder=18)
    text(ax, 1657, 287, "FDFM ×3", size=6.0, color=FDFM, weight="bold")
    text(ax, 1657, 268, "deep → shallow guidance", size=5.0, color=MUTED)
    arrow(
        ax,
        (decoder_xy[0][0] + 8, decoder_xy[0][1] - 34),
        (1568, 284),
        color=FDFM,
        lw=1.15,
        dashed=True,
        mutation=8,
        connectionstyle="arc3,rad=-0.12",
        zorder=15,
    )
    arrow(
        ax,
        (1747, 286),
        (decoder_xy[-1][0] - 28, decoder_xy[-1][1] - 52),
        color=FDFM,
        lw=1.15,
        dashed=True,
        mutation=8,
        connectionstyle="arc3,rad=0.16",
        zorder=15,
    )
    return decoder_xy


def draw_output(ax: Axes, decoder_xy: Sequence[tuple[float, float]]) -> None:
    start_x, start_y = decoder_xy[-1]
    arrow(ax, (start_x + 72, start_y), (2068, start_y), color=OUT, lw=1.0, mutation=7.5)
    rounded_box(ax, 2072, 619, 86, 112, face=OUT_FILL, edge=OUT, lw=1.0, radius=15, zorder=18)
    text(ax, 2115, 704, "1×1×1", size=5.2, color=OUT, weight="bold")
    single_block(ax, 2115, 661, 40, 47, face="#D0AFD9", edge=OUT, label="", size=5.0)
    arrow(ax, (2115, 617), (2180, 570), color=OUT, lw=0.9, mutation=7)
    draw_brain(ax, 2210, 535, edge=OUT, segmentation=True)
    text(ax, 2210, 479, "Segmentation", size=5.8, color=OUT, weight="bold")


def draw_legend(ax: Axes) -> None:
    rounded_box(ax, 40, 35, 2220, 130, face="#FAFBFC", edge=GRID, lw=0.9, radius=16, zorder=2)
    text(ax, 70, 136, "Reading guide", size=6.1, color=INK, weight="bold", ha="left")

    legend_items = (
        (80, BLUE_FILL, BLUE, "Encoder"),
        (360, FG_FILL, FG, "FG-GIM"),
        (650, CG_FILL, CG, "CG-GFM / concat"),
        (1050, DEC_FILL, DEC, "Shared decoder"),
        (1450, FDFM_FILL, FDFM, "FDFM guidance"),
    )
    for x, face, edge, value in legend_items:
        rounded_box(ax, x, 78, 54, 30, face=face, edge=edge, lw=0.8, radius=8, zorder=12)
        text(ax, x + 70, 93, value, size=5.4, color=MUTED, ha="left")

    ax.plot([1890, 1950], [94, 94], color=CG, linewidth=1.0)
    text(ax, 1970, 94, "skip bus", size=5.4, color=MUTED, ha="left")
    text(ax, 70, 57, "Four colours denote the four MRI streams; repeated encoder branches are visually compressed, not weight-shared.", size=5.2, color=MUTED, style="italic", ha="left")


def build_figure(width_mm: float = FINAL_WIDTH_MM) -> Figure:
    configure_matplotlib()
    fig, ax = make_canvas(width_mm)
    text(ax, 1150, 870, "DG-CMFNet architecture", size=13.2, weight="bold")
    text(ax, 1150, 834, "modality-specific encoding → dual-granularity fusion → frequency-guided reconstruction", size=6.5, color=MUTED, style="italic")
    draw_inputs(ax)
    encoder_x, _ = draw_encoder(ax)
    draw_skip_bus(ax, encoder_x)
    bottleneck = draw_global_fusion(ax)
    decoder_xy = draw_decoder(ax, bottleneck)
    draw_output(ax, decoder_xy)
    draw_legend(ax)
    return fig


def save_figure(fig: Figure, output_dir: Path, stem: str, dpi: int, preview_dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.tiff",
        output_dir / f"{stem}.png",
    ]
    fig.savefig(paths[0], format="svg", bbox_inches=None, pad_inches=0)
    fig.savefig(paths[1], format="pdf", bbox_inches=None, pad_inches=0)
    fig.savefig(paths[2], format="tiff", dpi=dpi, bbox_inches=None, pad_inches=0, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(paths[3], format="png", dpi=preview_dpi, bbox_inches=None, pad_inches=0)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("Paper/figures/dgcmfnet_clean_architecture"))
    parser.add_argument("--stem", default="dgcmfnet_clean_architecture")
    parser.add_argument("--width-mm", type=float, default=FINAL_WIDTH_MM)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--preview-dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig = build_figure(args.width_mm)
    outputs = save_figure(fig, args.output_dir, args.stem, args.dpi, args.preview_dpi)
    plt.close(fig)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
