#!/usr/bin/env python3
"""Draw DG-CMFNet in an ENCODE-FUSE-RECONSTRUCT reference style.

Figure contract
---------------
Core conclusion: DG-CMFNet preserves four modality-specific encoder streams,
performs fine- and coarse-grained cross-modal fusion, and reconstructs the
segmentation with a shared frequency-guided decoder.
Archetype: schematic-led architecture overview.
Output: editable SVG/PDF plus 600-dpi TIFF and a PNG preview.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dgcmfnet_reference_style_mplconfig")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath


MM_PER_INCH = 25.4
CANVAS_W = 2400.0
CANVAS_H = 1200.0
FINAL_WIDTH_MM = 183.0

PAPER = "#FFFFFF"
INK = "#12161B"
MUTED = "#66727E"
LIGHT = "#D9E0E6"
ENCODE = "#1457C6"
ENCODE_PALE = "#EDF4FF"
FUSE = "#D51D1D"
FUSE_PALE = "#FFF1F1"
RECON = "#2F701D"
RECON_PALE = "#F1F8EE"
SKIP = "#4C21B6"
FDFM = "#1265F2"
CG = "#5624B8"
CG_PALE = "#F3EEFF"

MODALITIES = (
    ("T1", "#1756CC", "#DDEAFF"),
    ("T1ce", "#207A31", "#E3F3E5"),
    ("T2", "#F09500", "#FFF0CF"),
    ("FLAIR", "#F04422", "#FFE3DD"),
)
ROW_Y = (835.0, 630.0, 425.0, 220.0)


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
    ha: str = "center",
    va: str = "center",
    style: str = "normal",
    zorder: int = 50,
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


def rounded_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    edge: str,
    face: str = PAPER,
    lw: float = 1.0,
    radius: float = 16.0,
    dashed: bool = False,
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
            zorder=zorder,
        )
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 0.85,
    mutation: float = 7.0,
    dashed: bool = False,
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
            linestyle=(0, (5, 3)) if dashed else "solid",
            connectionstyle=connectionstyle,
            shrinkA=1.5,
            shrinkB=1.5,
            capstyle="round",
            joinstyle="round",
            zorder=zorder,
        )
    )


def route(
    ax: Axes,
    points: Sequence[tuple[float, float]],
    *,
    color: str,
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
            linestyle=(0, (5, 3)) if dashed else "solid",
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
            mutation=6.5,
            zorder=zorder + 1,
        )


def brush_label(ax: Axes, center_x: float, center_y: float, width: float, color: str, value: str) -> None:
    """Approximate a dry-brush title plaque with editable vector strokes."""
    stroke_offsets = (
        (-0.48, 0.45, -0.010),
        (-0.50, 0.48, 0.006),
        (-0.46, 0.50, -0.004),
        (-0.51, 0.44, 0.010),
        (-0.47, 0.49, -0.007),
        (-0.49, 0.46, 0.004),
        (-0.45, 0.50, -0.010),
        (-0.50, 0.47, 0.008),
        (-0.48, 0.50, -0.004),
        (-0.46, 0.45, 0.009),
        (-0.50, 0.49, -0.006),
    )
    for idx, (left, right, slope) in enumerate(stroke_offsets):
        y = center_y - 35 + idx * 7
        ax.plot(
            [center_x + width * left, center_x + width * right],
            [y, y + slope * width],
            color=color,
            linewidth=8.4,
            alpha=0.83 if idx in (0, 10) else 0.96,
            solid_capstyle="butt",
            zorder=32,
        )
    text(ax, center_x, center_y, value, size=10.2, color=PAPER, weight="bold", zorder=40)


def draw_mri(ax: Axes, cx: float, cy: float, edge: str, *, segmented: bool = False) -> None:
    rounded_box(ax, cx - 54, cy - 61, 108, 122, edge=edge, face="#101419", lw=1.0, radius=11, zorder=15)
    ax.add_patch(Ellipse((cx, cy), 73, 94, facecolor="#BBC2C8", edgecolor="#F3F5F6", linewidth=0.65, zorder=17))
    if segmented:
        ax.add_patch(Ellipse((cx + 3, cy), 57, 72, facecolor="#E8EAEB", edgecolor="none", zorder=18))
        ax.add_patch(Ellipse((cx + 9, cy + 1), 39, 52, facecolor="#7EB3E6", edgecolor="none", zorder=19))
        ax.add_patch(Ellipse((cx + 12, cy + 2), 25, 34, facecolor="#72C36A", edgecolor="none", zorder=20))
        ax.add_patch(Ellipse((cx + 14, cy + 4), 14, 21, facecolor="#F1CE3C", edgecolor="none", zorder=21))
        return
    ax.add_patch(Ellipse((cx - 15, cy), 16, 45, angle=-8, facecolor="#626C75", edgecolor="none", zorder=18))
    ax.add_patch(Ellipse((cx + 15, cy), 16, 45, angle=8, facecolor="#626C75", edgecolor="none", zorder=18))
    ax.add_patch(Ellipse((cx, cy + 1), 10, 27, facecolor="#DDE1E4", edgecolor="none", zorder=19))


def feature_slab(
    ax: Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    *,
    face: str,
    edge: str,
    hatch: str = "////",
    zorder: int = 18,
) -> None:
    depth = 8.0
    x = cx - w / 2
    y = cy - h / 2
    ax.add_patch(
        Polygon(
            [(x, y + h), (x + depth, y + h + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
            closed=True,
            facecolor=PAPER,
            edgecolor=edge,
            linewidth=0.65,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Polygon(
            [(x + w, y), (x + w + depth, y + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
            closed=True,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.65,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.72,
            hatch=hatch,
            zorder=zorder + 1,
        )
    )


def draw_panels(ax: Axes) -> None:
    rounded_box(ax, 14, 35, 676, 1050, edge=ENCODE, lw=1.0, radius=18, zorder=1)
    rounded_box(ax, 712, 35, 840, 1050, edge=FUSE, lw=1.0, radius=18, zorder=1)
    rounded_box(ax, 1574, 35, 812, 1050, edge=RECON, lw=1.0, radius=18, zorder=1)
    brush_label(ax, 352, 1100, 350, ENCODE, "ENCODE")
    brush_label(ax, 1132, 1100, 350, FUSE, "FUSE")
    brush_label(ax, 1980, 1100, 420, RECON, "RECONSTRUCT")


def draw_encode(ax: Axes) -> list[float]:
    text(ax, 350, 950, "Modality-specific encoders ×4", size=8.1, weight="bold")
    text(ax, 350, 915, "DoubleConv3d + max-pool", size=5.8, color=MUTED)
    stage_x = [296, 354, 410, 463, 513]
    stage_heights = [125, 101, 78, 59, 43]

    for row_idx, ((name, edge, face), cy) in enumerate(zip(MODALITIES, ROW_Y)):
        text(ax, 96, cy, name, size=6.8, color=edge, weight="bold", ha="right")
        draw_mri(ax, 165, cy, edge)
        arrow(ax, (222, cy), (237, cy), color=edge, lw=0.9, mutation=8.0)
        for idx, (x, h) in enumerate(zip(stage_x, stage_heights), start=1):
            feature_slab(ax, x, cy, 30, h, face=face, edge=edge)
            if idx < len(stage_x):
                arrow(ax, (x + 23, cy), (stage_x[idx] - 23, cy), color=edge, lw=0.74, mutation=5.5)
        arrow(ax, (536, cy), (738, cy), color=edge, lw=0.82, mutation=6.5)
        text(ax, 560, cy - 54, f"E1–E5 · stream {row_idx + 1}", size=5.0, color=MUTED)
    return stage_x


def draw_fg_gim_column(ax: Axes, center_x: float, label_text: str) -> None:
    rounded_box(ax, center_x - 47, 150, 94, 715, edge=FUSE, face="#FFFDFD", lw=0.95, radius=11, zorder=6)
    text(ax, center_x, 890, label_text, size=6.6, color=FUSE, weight="bold")

    node_y = list(ROW_Y)
    node_colors = [item[1] for item in MODALITIES]
    for cy, color in zip(node_y, node_colors):
        ax.add_patch(Circle((center_x, cy), 13, facecolor=PAPER, edgecolor=color, linewidth=0.9, zorder=24))

    # Sparse cross-modal graph links, deliberately quieter than the modality flows.
    link_pairs = ((0, 1), (0, 2), (1, 3), (2, 3))
    for source, target in link_pairs:
        ax.plot(
            [center_x, center_x],
            [node_y[source] - 13, node_y[target] + 13],
            color="#33383D",
            linewidth=0.55,
            alpha=0.68,
            zorder=10,
        )
    ax.plot(
        [center_x - 4, center_x + 21, center_x - 15, center_x + 4],
        [node_y[0] - 16, node_y[1] + 10, node_y[2] - 5, node_y[3] + 15],
        color="#33383D",
        linewidth=0.58,
        alpha=0.72,
        zorder=11,
    )


def draw_cg_gfm(ax: Axes) -> None:
    x, y, w, h = 1310, 335, 205, 510
    rounded_box(ax, x, y, w, h, edge=CG, face=CG_PALE, lw=1.0, radius=14, zorder=8)
    text(ax, x + w / 2, y + h + 35, "CG-GFM", size=7.1, color=CG, weight="bold")
    text(ax, x + w / 2, y + h - 52, "Patch tokens", size=5.8)

    for idx in range(4):
        feature_slab(ax, x + 50 + idx * 31, y + h - 112, 20, 31, face="#D4BDF1", edge=CG, hatch="//")
    text(ax, x + 172, y + h - 111, "…", size=8.0, color=CG)
    arrow(ax, (x + w / 2, y + h - 151), (x + w / 2, y + 265), color=INK, lw=0.85, mutation=7.0)

    rounded_box(ax, x + 27, y + 86, w - 54, 184, edge=CG, face=PAPER, lw=0.9, radius=11, zorder=12)
    text(ax, x + w / 2, y + 233, "MHSA ×2", size=6.4, weight="bold")
    node_x = [x + 61, x + 103, x + 145]
    for nx in node_x:
        ax.add_patch(Circle((nx, y + 130), 10, facecolor="#E4D7F8", edgecolor=CG, linewidth=0.75, zorder=20))
    for idx, nx in enumerate(node_x):
        for jdx, mx in enumerate(node_x):
            if idx != jdx:
                ax.add_patch(
                    FancyArrowPatch(
                        (nx, y + 140),
                        (mx, y + 140),
                        arrowstyle="-",
                        connectionstyle=f"arc3,rad={0.22 if idx < jdx else -0.22}",
                        color="#3B3B3B",
                        linewidth=0.45,
                        zorder=15,
                    )
                )


def draw_fuse(ax: Axes) -> None:
    text(ax, 1130, 950, "Dual-granularity cross-modal fusion", size=8.0, color=FUSE, weight="bold")
    column_x = [800, 995, 1190]
    for x, label_text in zip(column_x, ("FG-GIM · E3", "FG-GIM · E4", "FG-GIM · E5")):
        draw_fg_gim_column(ax, x, label_text)

    # Four modality streams traverse the three scale-specific interaction columns.
    cg_targets = (720, 630, 540, 450)
    for (_, edge, _), cy, cg_y in zip(MODALITIES, ROW_Y, cg_targets):
        arrow(ax, (752, cy), (786, cy), color=edge, lw=0.82, mutation=6.5)
        arrow(ax, (814, cy), (981, cy), color=edge, lw=0.78, mutation=6.2)
        arrow(ax, (1009, cy), (1176, cy), color=edge, lw=0.78, mutation=6.2)
        route(ax, [(1204, cy), (1270, cy), (1270, cg_y), (1304, cg_y)], color=edge, lw=0.70, zorder=14)

    draw_cg_gfm(ax)
    text(
        ax,
        1130,
        92,
        "FG-GIM: local voxel graph interaction\nCG-GFM: global bottleneck token fusion",
        size=5.0,
        color=MUTED,
        linespacing=1.18,
    )


def concat_node(ax: Axes, cx: float, cy: float) -> None:
    ax.add_patch(Circle((cx, cy), 26, facecolor=PAPER, edgecolor=SKIP, linewidth=0.95, zorder=24))
    text(ax, cx, cy, "||", size=6.6, color=SKIP, weight="bold", zorder=26)


def decoder_block(ax: Axes, cx: float, cy: float, w: float, h: float, label_text: str, *, bottleneck: bool = False) -> None:
    face = "#EDE5FA" if bottleneck else "#E7F2E4"
    edge = CG if bottleneck else "#3F8C42"
    feature_slab(ax, cx, cy, w, h, face=face, edge=edge, hatch="////")
    text(ax, cx, cy, label_text, size=6.2, color=edge, weight="bold", zorder=30)


def draw_skip_routes(ax: Axes, encoder_stage_x: Sequence[float], decoder_x: Sequence[float]) -> None:
    text(ax, 1120, 1060, "Skip connections · modality concat", size=6.7, color=SKIP, weight="bold")
    source_y = [978, 996, 1014, 1032, 1050]
    for idx, (sx, tx, sy) in enumerate(zip(encoder_stage_x, decoder_x, source_y)):
        source_x = sx + 2
        # Route over the fusion panel, then descend to a fixed decoder concat node.
        route(
            ax,
            [(source_x, 900), (source_x, sy), (tx, sy), (tx, 903)],
            color=SKIP,
            lw=0.72,
            arrowhead=True,
            zorder=7 + idx,
        )


def draw_reconstruct(ax: Axes, encoder_stage_x: Sequence[float]) -> None:
    text(ax, 1978, 950, "Frequency-guided shared decoder", size=8.0, color=RECON, weight="bold")
    text(ax, 1978, 920, "UpConv 2×  →  concat skip  →  DoubleConv3d", size=5.6, color=MUTED)

    decoder_x = [1690, 1810, 1930, 2050, 2170]
    concat_y = 875.0
    for cx in decoder_x:
        concat_node(ax, cx, concat_y)
    draw_skip_routes(ax, encoder_stage_x, decoder_x)

    # Fused bottleneck and the five ascending decoder stages.
    decoder_specs = [
        (1608, 430, 54, 67, "D0", True),
        (1690, 500, 62, 82, "D1", False),
        (1810, 565, 70, 101, "D2", False),
        (1930, 630, 78, 121, "D3", False),
        (2050, 695, 86, 141, "D4", False),
        (2170, 760, 94, 164, "D5", False),
    ]
    for cx, cy, w, h, label_text, bottleneck in decoder_specs:
        decoder_block(ax, cx, cy, w, h, label_text, bottleneck=bottleneck)

    for (cx, cy, w, _, _, _), (nx, ny, nw, _, _, _) in zip(decoder_specs[:-1], decoder_specs[1:]):
        arrow(ax, (cx + w / 2 + 9, cy), (nx - nw / 2 - 9, ny), color=RECON, lw=0.90, mutation=7.2)

    # Vertical skip drops from each concat node into its corresponding decoder stage.
    for cx, (_, cy, _, h, _, _) in zip(decoder_x, decoder_specs[1:]):
        arrow(ax, (cx, concat_y - 27), (cx, cy + h / 2 + 11), color=SKIP, lw=0.78, mutation=6.5)

    # Explicit current mapping: D0→D3, D1→D4, D2→D5.
    fdfm_pairs = (
        (decoder_specs[0], decoder_specs[3], 280),
        (decoder_specs[1], decoder_specs[4], 230),
        (decoder_specs[2], decoder_specs[5], 180),
    )
    for source, target, guide_y in fdfm_pairs:
        sx, sy, _, sh, _, _ = source
        tx, ty, _, th, _, _ = target
        route(
            ax,
            [
                (sx, sy - sh / 2 - 7),
                (sx, guide_y),
                (tx, guide_y),
                (tx, ty - th / 2 - 8),
            ],
            color=FDFM,
            lw=0.92,
            dashed=True,
            zorder=14,
        )
    text(ax, 1920, 112, "FDFM ×3", size=7.2, color=FDFM, weight="bold")
    text(ax, 1920, 79, "deep semantic → shallow boundary guidance", size=5.2, color=FDFM)

    # Segmentation head and output.
    arrow(ax, (2226, 760), (2242, 760), color=RECON, lw=0.9, mutation=7.0)
    rounded_box(ax, 2244, 707, 54, 106, edge=CG, face=CG_PALE, lw=0.9, radius=9, zorder=18)
    text(ax, 2271, 788, "1×1×1", size=5.1, color=CG, weight="bold")
    feature_slab(ax, 2271, 742, 23, 38, face="#D7C4EE", edge=CG, hatch="//")
    arrow(ax, (2300, 760), (2313, 700), color=CG, lw=0.82, mutation=6.5)
    draw_mri(ax, 2315, 622, CG, segmented=True)
    text(ax, 2315, 545, "Segmentation", size=5.6, color=CG, weight="bold")


def build_figure(width_mm: float = FINAL_WIDTH_MM) -> Figure:
    configure_matplotlib()
    fig, ax = make_canvas(width_mm)
    draw_panels(ax)
    encoder_stage_x = draw_encode(ax)
    draw_fuse(ax)
    draw_reconstruct(ax, encoder_stage_x)
    return fig


def save_outputs(fig: Figure, output_dir: Path, stem: str, dpi: int, preview_dpi: int) -> list[Path]:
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
    parser.add_argument("--output-dir", type=Path, default=Path("Paper/figures/dgcmfnet_reference_style"))
    parser.add_argument("--stem", default="dgcmfnet_reference_style")
    parser.add_argument("--width-mm", type=float, default=FINAL_WIDTH_MM)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--preview-dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig = build_figure(args.width_mm)
    outputs = save_outputs(fig, args.output_dir, args.stem, args.dpi, args.preview_dpi)
    plt.close(fig)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
