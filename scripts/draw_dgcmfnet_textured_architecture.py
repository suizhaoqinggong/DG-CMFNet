#!/usr/bin/env python3
"""Draw a textured, journal-ready DG-CMFNet architecture schematic.

Figure contract
---------------
Core conclusion: four modality-specific streams are locally refined at L3--L5,
globally fused at the bottleneck, and reconstructed with frequency-decoupled
deep-to-shallow guidance.
Archetype: schematic-led composite with encoder, decoder, and legend bands.
Export: 190 x 112 mm; editable SVG/PDF, PNG preview, and RGB 600 dpi LZW TIFF.

The visual language is intentionally architectural rather than UI-like: feature
tensors are three-face isometric slabs, image inputs/outputs are shallow cubes,
and semantic families are separated by restrained material colours.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

import draw_dgcmfnet_braided_stream as base


MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 190.0
FIGURE_HEIGHT_MM = 112.0
PREVIEW_WIDTH_PX = 2400

INK = "#303743"
MUTED = "#68727D"
PANEL_EDGE = "#41464D"
PAPER = "#FFFFFF"
ENCODER_PANEL = "#FFF7DF"
DECODER_PANEL = "#EEF5FB"

ENCODER_FRONT = "#AFC0D4"
ENCODER_TOP = "#E7EDF4"
ENCODER_SIDE = "#627489"
ENCODER_EDGE = "#33475E"
DOWN_FRONT = "#808A96"
DOWN_TOP = "#D5DAE0"
DOWN_SIDE = "#4D5763"

DECODER_FRONT = "#D79B72"
DECODER_TOP = "#F2CDB0"
DECODER_SIDE = "#8A563D"
DECODER_EDGE = "#603C2B"

FG_FRONT = "#A9D58F"
FG_TOP = "#E3F1DC"
FG_SIDE = "#66984F"
FG_EDGE = "#4E873B"
CG_FRONT = "#F2CE72"
CG_TOP = "#FFF0B8"
CG_SIDE = "#B98512"
CG_EDGE = "#8D650C"
FDFM = "#EA5A53"
FDFM_LIGHT = "#F7C8C4"
OUTPUT_FRONT = "#BE9ACB"
OUTPUT_TOP = "#E8D7ED"
OUTPUT_SIDE = "#795C85"
OUTPUT_EDGE = "#554161"

MODALITIES = (
    ("t1", "T1", "#5B8FC2"),
    ("t1ce", "T1ce", "#52AA98"),
    ("t2", "T2", "#A984C4"),
    ("flair", "FLAIR", "#8795A5"),
)
LANE_Y = (0.808, 0.733, 0.658, 0.583)
STAGE_X = (0.180, 0.300, 0.420, 0.540, 0.660, 0.780)
DECODER_Y = 0.375
CG_CENTER_X = 0.895
CG_OUTPUT_Y = 0.588
INPUT_GROUP_SHIFT = 0.020
DECODER_LABEL_OFFSET_X = 0.014


def add_gid(artist, gid: str) -> None:
    artist.set_gid(gid)


def text(ax, x: float, y: float, value: str, gid: str, **kwargs) -> None:
    defaults = {
        "fontsize": 6.2,
        "ha": "center",
        "va": "center",
        "color": INK,
        "zorder": 40,
    }
    defaults.update(kwargs)
    artist = ax.text(x, y, value, **defaults)
    add_gid(artist, gid)


def panel(ax, x: float, y: float, w: float, h: float, label: str, title: str, face: str, gid: str) -> None:
    patch = Rectangle((x, y), w, h, facecolor=face, edgecolor=PANEL_EDGE, linewidth=0.9, zorder=0)
    ax.add_patch(patch)
    add_gid(patch, f"{gid}_background")
    text(
        ax,
        x + 0.010,
        y + h - 0.016,
        f"({label}) {title}",
        f"{gid}_title",
        fontsize=8.0,
        weight="bold",
        ha="left",
        va="top",
    )


def line(
    ax,
    points: Iterable[tuple[float, float]],
    gid: str,
    *,
    color: str = INK,
    linewidth: float = 0.8,
    linestyle: str | tuple = "-",
    zorder: float = 7,
) -> None:
    points = list(points)
    artist = ax.plot(
        [point[0] for point in points],
        [point[1] for point in points],
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder,
    )[0]
    add_gid(artist, gid)


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    gid: str,
    *,
    color: str = INK,
    linewidth: float = 0.82,
    mutation_scale: float = 6.0,
    zorder: float = 9,
) -> None:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        color=color,
        linewidth=linewidth,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(patch)
    add_gid(patch, gid)


def cuboid(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    gid: str,
    *,
    front: str,
    top: str,
    side: str,
    edge: str,
    depth: float = 0.007,
    linewidth: float = 0.72,
    zorder: float = 14,
    shadow: bool = True,
) -> tuple[Rectangle, Polygon, Polygon]:
    """Draw a three-face isometric cuboid from a front-face lower-left point."""
    dx = depth
    dy = depth * 0.68
    if shadow:
        shadow_patch = Polygon(
            [
                (x + 0.003, y - 0.003),
                (x + width + dx + 0.003, y + dy - 0.003),
                (x + width + dx + 0.003, y + height + dy - 0.003),
                (x + dx + 0.003, y + height + dy - 0.003),
            ],
            closed=True,
            facecolor="#17202A",
            edgecolor="none",
            alpha=0.075,
            zorder=zorder - 1,
        )
        ax.add_patch(shadow_patch)
        add_gid(shadow_patch, f"{gid}_shadow")

    top_patch = Polygon(
        [(x, y + height), (x + dx, y + height + dy), (x + width + dx, y + height + dy), (x + width, y + height)],
        closed=True,
        facecolor=top,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder,
    )
    side_patch = Polygon(
        [(x + width, y), (x + width + dx, y + dy), (x + width + dx, y + height + dy), (x + width, y + height)],
        closed=True,
        facecolor=side,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder + 0.1,
    )
    front_patch = Rectangle(
        (x, y), width, height, facecolor=front, edgecolor=edge, linewidth=linewidth, zorder=zorder + 0.2
    )
    for patch, suffix in ((top_patch, "top"), (side_patch, "side"), (front_patch, "front")):
        ax.add_patch(patch)
        add_gid(patch, f"{gid}_{suffix}")
    return front_patch, top_patch, side_patch


def image_cube(
    ax,
    image: np.ndarray,
    x: float,
    center_y: float,
    gid: str,
    *,
    width: float = 0.044,
    height: float = 0.052,
    depth: float = 0.008,
) -> None:
    y = center_y - height / 2
    cuboid(
        ax,
        x,
        y,
        width,
        height,
        gid,
        front="#17191C",
        top="#777D84",
        side="#35393E",
        edge="#22272C",
        depth=depth,
        linewidth=0.8,
        zorder=16,
    )
    artist = ax.imshow(
        image,
        extent=(x + 0.0025, x + width - 0.0025, y + 0.0025, y + height - 0.0025),
        origin="upper",
        cmap=None if image.ndim == 3 else "gray",
        vmin=None if image.ndim == 3 else 0,
        vmax=None if image.ndim == 3 else 1,
        interpolation="bilinear",
        aspect="auto",
        zorder=18,
    )
    add_gid(artist, f"{gid}_image")


def feature_slab(ax, x: float, center_y: float, stage: int, modality_key: str, color: str) -> None:
    heights = (0.046, 0.043, 0.040, 0.037, 0.034, 0.031)
    widths = (0.0160, 0.0150, 0.0140, 0.0130, 0.0120, 0.0110)
    height = heights[stage]
    width = widths[stage]
    y = center_y - height / 2
    front, _, _ = cuboid(
        ax,
        x - width / 2,
        y,
        width,
        height,
        f"encoder_L{stage + 1}_{modality_key}",
        front=ENCODER_FRONT,
        top=ENCODER_TOP,
        side=ENCODER_SIDE,
        edge=ENCODER_EDGE,
        depth=0.0062,
        linewidth=0.70,
        zorder=15,
    )
    stripe = Rectangle(
        (front.get_x() + 0.0018, y + 0.0020),
        max(0.0022, width * 0.20),
        height - 0.0040,
        facecolor=color,
        edgecolor="none",
        alpha=0.95,
        zorder=16,
    )
    ax.add_patch(stripe)
    add_gid(stripe, f"encoder_L{stage + 1}_{modality_key}_stripe")


def mini_module_cuboid(
    ax,
    center_x: float,
    center_y: float,
    label: str,
    gid: str,
    *,
    front: str,
    top: str,
    side: str,
    edge: str,
    width: float = 0.048,
    height: float = 0.027,
    fontsize: float = 5.1,
) -> None:
    cuboid(
        ax,
        center_x - width / 2,
        center_y - height / 2,
        width,
        height,
        gid,
        front=front,
        top=top,
        side=side,
        edge=edge,
        depth=0.005,
        linewidth=0.72,
        zorder=19,
    )
    text(ax, center_x, center_y, label, f"{gid}_label", fontsize=fontsize, weight="bold", color=edge, zorder=22)


def draw_encoder(ax, assets: dict[str, np.ndarray]) -> None:
    for (key, label, color), lane_y in zip(MODALITIES, LANE_Y):
        image_cube(ax, assets[key], 0.043 + INPUT_GROUP_SHIFT, lane_y, f"input_{key}")
        text(
            ax,
            0.034 + INPUT_GROUP_SHIFT,
            lane_y,
            label,
            f"input_{key}_label",
            fontsize=5.6,
            weight="bold",
            color=color,
            ha="right",
        )
        arrow(
            ax,
            (0.096 + INPUT_GROUP_SHIFT, lane_y),
            (STAGE_X[0] - 0.014, lane_y),
            f"input_{key}_to_L1",
            color=color,
            linewidth=0.88,
        )

    for stage, x in enumerate(STAGE_X):
        text(ax, x, 0.906, f"L{stage + 1}", f"encoder_L{stage + 1}_label", fontsize=6.4, weight="bold")
        for key, _, color in MODALITIES:
            lane_y = dict((item[0], y) for item, y in zip(MODALITIES, LANE_Y))[key]
            feature_slab(ax, x, lane_y, stage, key, color)
            if stage < len(STAGE_X) - 1:
                next_x = STAGE_X[stage + 1]
                arrow(
                    ax,
                    (x + 0.014, lane_y),
                    (next_x - 0.014, lane_y),
                    f"encoder_{key}_L{stage + 1}_to_L{stage + 2}",
                    color=color,
                    linewidth=0.75,
                    mutation_scale=5.0,
                    zorder=8,
                )

    # Local cross-modal graph interaction is shown as a compact four-node bus
    # attached to L3--L5. Nested curves remain legible after raster downscaling,
    # unlike the previous near-vertical crossing strokes.
    for stage in (2, 3, 4):
        x = STAGE_X[stage]
        rail_x = x + 0.027
        module_y = 0.867
        module_height = 0.024
        line(
            ax,
            [(rail_x, module_y - module_height / 2), (rail_x, LANE_Y[-1])],
            f"fg_gim_L{stage + 1}_rail",
            color=FG_EDGE,
            linewidth=0.72,
            zorder=12,
        )
        for lane_index, lane_y in enumerate(LANE_Y):
            node = Circle((rail_x, lane_y), 0.0037, facecolor=PAPER, edgecolor=FG_EDGE, linewidth=0.72, zorder=18)
            ax.add_patch(node)
            add_gid(node, f"fg_gim_L{stage + 1}_node_{lane_index}")

        for curve_index, (source_lane, target_lane, bulge) in enumerate(((0, 2, 0.012), (1, 3, 0.017))):
            source_y = LANE_Y[source_lane]
            target_y = LANE_Y[target_lane]
            path = MplPath(
                [
                    (rail_x, source_y),
                    (rail_x + bulge, source_y),
                    (rail_x + bulge, target_y),
                    (rail_x, target_y),
                ],
                [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
            )
            interaction = FancyArrowPatch(
                path=path,
                arrowstyle="-",
                color=FG_EDGE,
                linewidth=0.52,
                zorder=14,
            )
            ax.add_patch(interaction)
            add_gid(interaction, f"fg_gim_L{stage + 1}_interaction_{curve_index}")

        mini_module_cuboid(
            ax,
            rail_x,
            module_y,
            "FG-GIM",
            f"fg_gim_L{stage + 1}",
            front=FG_FRONT,
            top=FG_TOP,
            side=FG_SIDE,
            edge=FG_EDGE,
            width=0.055,
            height=module_height,
            fontsize=4.3,
        )

    draw_cg_gfm(ax)


def fusion_prism(
    ax,
    center_x: float,
    center_y: float,
    gid: str,
    *,
    width: float,
    height: float,
    depth: float,
    show_tokens: bool,
    label: str | None = None,
    zorder: float = 18,
) -> tuple[float, tuple[float, ...], tuple[float, float]]:
    """Draw a bevelled fusion prism and return its input and output ports."""
    left = center_x - width / 2
    right = center_x + width / 2
    bottom = center_y - height / 2
    top_y = center_y + height / 2
    bevel_x = width * 0.13
    bevel_y = height * 0.10
    dx = depth
    dy = depth * 0.68
    front_points = [
        (left + bevel_x, top_y),
        (right - bevel_x, top_y),
        (right, top_y - bevel_y),
        (right, bottom + bevel_y),
        (right - bevel_x, bottom),
        (left + bevel_x, bottom),
        (left, bottom + bevel_y),
        (left, top_y - bevel_y),
    ]

    shadow = Polygon(
        [(x + 0.003, y - 0.003) for x, y in front_points],
        closed=True,
        facecolor="#17202A",
        edgecolor="none",
        alpha=0.08,
        zorder=zorder - 1,
    )
    top_face = Polygon(
        [front_points[0], front_points[1], (front_points[1][0] + dx, front_points[1][1] + dy), (front_points[0][0] + dx, front_points[0][1] + dy)],
        closed=True,
        facecolor=CG_TOP,
        edgecolor=CG_EDGE,
        linewidth=0.8,
        zorder=zorder,
    )
    side_face = Polygon(
        [front_points[2], front_points[3], (front_points[3][0] + dx, front_points[3][1] + dy), (front_points[2][0] + dx, front_points[2][1] + dy)],
        closed=True,
        facecolor=CG_SIDE,
        edgecolor=CG_EDGE,
        linewidth=0.8,
        zorder=zorder + 0.1,
    )
    front_face = Polygon(
        front_points,
        closed=True,
        facecolor=CG_FRONT,
        edgecolor=CG_EDGE,
        linewidth=0.85,
        zorder=zorder + 0.2,
    )
    for patch, suffix in ((shadow, "shadow"), (top_face, "top"), (side_face, "side"), (front_face, "front")):
        ax.add_patch(patch)
        add_gid(patch, f"{gid}_{suffix}")

    port_ys = tuple(np.linspace(center_y + height * 0.33, center_y - height * 0.33, 4))
    port_x = left
    if show_tokens:
        token_xs = (center_x - width * 0.22, center_x, center_x + width * 0.22)
        token_points = [[(token_x, port_y) for token_x in token_xs] for port_y in port_ys]
        edge_pairs = (((0, 0), (1, 1)), ((0, 2), (2, 0)), ((1, 0), (3, 2)), ((2, 2), (3, 1)))
        for edge_index, (source, target) in enumerate(edge_pairs):
            line(
                ax,
                [token_points[source[0]][source[1]], token_points[target[0]][target[1]]],
                f"{gid}_token_edge_{edge_index}",
                color=CG_EDGE,
                linewidth=0.38,
                zorder=zorder + 1,
            )
        for row, color in enumerate(item[2] for item in MODALITIES):
            for col, point in enumerate(token_points[row]):
                dot = Circle(point, width * 0.043, facecolor=color, edgecolor=PAPER, linewidth=0.25, zorder=zorder + 2)
                ax.add_patch(dot)
                add_gid(dot, f"{gid}_token_{row}_{col}")
        for lane_index, port_y in enumerate(port_ys):
            port = Circle((port_x, port_y), width * 0.038, facecolor=PAPER, edgecolor=MODALITIES[lane_index][2], linewidth=0.7, zorder=zorder + 3)
            ax.add_patch(port)
            add_gid(port, f"{gid}_input_port_{lane_index}")

    output_port = Circle((center_x, bottom), width * 0.040, facecolor=PAPER, edgecolor=CG_EDGE, linewidth=0.72, zorder=zorder + 3)
    ax.add_patch(output_port)
    add_gid(output_port, f"{gid}_output_port")
    if label:
        text(ax, center_x, center_y, label, f"{gid}_label", fontsize=4.2, weight="bold", color=CG_EDGE, zorder=zorder + 4)
    return port_x, port_ys, (center_x, bottom)


def draw_cg_gfm(ax) -> None:
    center_y = 0.695
    width = 0.073
    height = 0.130
    port_x, port_ys, output_port = fusion_prism(
        ax,
        CG_CENTER_X,
        center_y,
        "cg_gfm",
        width=width,
        height=height,
        depth=0.010,
        show_tokens=True,
    )
    text(ax, CG_CENTER_X, 0.872, "CG-GFM", "cg_gfm_label", fontsize=6.0, weight="bold", color=CG_EDGE)

    for lane_index, ((key, _, color), lane_y) in enumerate(zip(MODALITIES, LANE_Y)):
        end_y = port_ys[lane_index]
        path = MplPath(
            [(STAGE_X[-1] + 0.012, lane_y), (0.825, lane_y), (0.840, end_y), (port_x - 0.003, end_y)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
        )
        route = FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            mutation_scale=5.0,
            color=color,
            linewidth=0.78,
            zorder=13,
        )
        ax.add_patch(route)
        add_gid(route, f"encoder_{key}_L6_to_cg_gfm")

    refined_height = 0.023
    refined_top = CG_OUTPUT_Y + refined_height
    arrow(
        ax,
        output_port,
        (CG_CENTER_X, refined_top + 0.005),
        "cg_gfm_to_refined_features",
        color=CG_EDGE,
        linewidth=0.82,
        mutation_scale=5.0,
        zorder=15,
    )
    slab_width = 0.0085
    slab_gap = 0.0055
    group_width = len(MODALITIES) * slab_width + (len(MODALITIES) - 1) * slab_gap
    start_x = CG_CENTER_X - group_width / 2
    for modality_index, (key, _, color) in enumerate(MODALITIES):
        cuboid(
            ax,
            start_x + modality_index * (slab_width + slab_gap),
            CG_OUTPUT_Y,
            slab_width,
            refined_height,
            f"cg_gfm_refined_{key}",
            front=color,
            top=ENCODER_TOP,
            side=ENCODER_SIDE,
            edge=INK,
            depth=0.0045,
            linewidth=0.62,
            zorder=18,
        )


def concat_node(ax, x: float, y: float, gid: str) -> None:
    circle = Circle((x, y), 0.009, facecolor=PAPER, edgecolor=INK, linewidth=0.82, zorder=22)
    ax.add_patch(circle)
    add_gid(circle, f"{gid}_circle")
    text(ax, x, y, "C", f"{gid}_label", fontsize=5.3, weight="bold", zorder=23)


def decoder_slab(ax, x: float, index: int) -> tuple[float, float]:
    # D0 is the deepest/smallest representation; spatial extent increases
    # monotonically towards D5 on the left.
    height = 0.044 + index * 0.0064
    width = 0.013 + index * 0.0018
    cuboid(
        ax,
        x - width / 2,
        DECODER_Y - height / 2,
        width,
        height,
        f"decoder_D{index}",
        front=DECODER_FRONT,
        top=DECODER_TOP,
        side=DECODER_SIDE,
        edge=DECODER_EDGE,
        depth=0.007,
        linewidth=0.76,
        zorder=18,
    )
    text(
        ax,
        x + DECODER_LABEL_OFFSET_X,
        0.432,
        f"D{index}",
        f"decoder_D{index}_label",
        fontsize=5.8,
        weight="bold",
        color=DECODER_EDGE,
    )
    return width, height


def draw_skip_connections(ax) -> None:
    # L1--L5 feed D5--D1 respectively. L3--L5 start after FG-GIM refinement.
    for encoder_index in range(5):
        x = STAGE_X[encoder_index]
        decoder_index = 5 - encoder_index
        source_y = 0.557 if encoder_index < 2 else 0.552
        concat_y = 0.475
        line(
            ax,
            [(x, source_y), (x, concat_y + 0.012)],
            f"skip_L{encoder_index + 1}_to_D{decoder_index}",
            color="#66727E",
            linewidth=0.72,
            linestyle=(0, (3.0, 2.0)),
            zorder=4,
        )
        arrow(
            ax,
            (x, concat_y + 0.014),
            (x, concat_y + 0.006),
            f"skip_L{encoder_index + 1}_arrowhead",
            color="#66727E",
            linewidth=0.66,
            mutation_scale=5.0,
            zorder=8,
        )


def draw_decoder(ax, assets: dict[str, np.ndarray]) -> None:
    # D0--D5 run from right to left and align vertically with L6--L1.
    stage_for_decoder = tuple(reversed(STAGE_X))
    sizes = [decoder_slab(ax, x, index) for index, x in enumerate(stage_for_decoder)]

    for index, x in enumerate(stage_for_decoder):
        concat_node(ax, x, 0.475, f"concat_D{index}")
        arrow(
            ax,
            (x, 0.465),
            (x, DECODER_Y + sizes[index][1] / 2 + 0.006),
            f"concat_D{index}_to_decoder",
            linewidth=0.70,
            mutation_scale=5.0,
        )

    # The four CG-GFM outputs remain modality-specific until the D0 concat.
    line(
        ax,
        [(CG_CENTER_X, CG_OUTPUT_Y - 0.003), (CG_CENTER_X, 0.505), (STAGE_X[-1], 0.505), (STAGE_X[-1], 0.487)],
        "cg_gfm_to_D0",
        color=CG_EDGE,
        linewidth=0.86,
        zorder=8,
    )
    arrow(ax, (STAGE_X[-1], 0.490), (STAGE_X[-1], 0.482), "cg_gfm_to_D0_arrowhead", color=CG_EDGE, linewidth=0.78, mutation_scale=5.5, zorder=10)

    for index in range(5):
        source_x = stage_for_decoder[index]
        target_x = stage_for_decoder[index + 1]
        source_width = sizes[index][0]
        target_width = sizes[index + 1][0]
        arrow(
            ax,
            (source_x - source_width / 2 - 0.004, DECODER_Y),
            (target_x + target_width / 2 + 0.011, DECODER_Y),
            f"decoder_D{index}_to_D{index + 1}",
            color=INK,
            linewidth=0.86,
            mutation_scale=6.0,
            zorder=11,
        )

    draw_fdfm_routes(ax, stage_for_decoder)

    # Editable vector head plus raster segmentation cube.
    head_x = 0.112
    cuboid(
        ax,
        head_x - 0.006,
        DECODER_Y - 0.034,
        0.012,
        0.068,
        "output_head",
        front=OUTPUT_FRONT,
        top=OUTPUT_TOP,
        side=OUTPUT_SIDE,
        edge=OUTPUT_EDGE,
        depth=0.006,
        linewidth=0.75,
        zorder=18,
    )
    arrow(ax, (STAGE_X[0] - 0.016, DECODER_Y), (head_x + 0.012, DECODER_Y), "decoder_D5_to_output_head", linewidth=0.84, mutation_scale=5.5)

    prediction = segmentation_rgb(assets["flair"], assets["prediction"])
    image_cube(ax, prediction, 0.035, DECODER_Y, "segmentation_output", width=0.048, height=0.060, depth=0.008)
    arrow(ax, (head_x - 0.009, DECODER_Y), (0.091, DECODER_Y), "output_head_to_segmentation", color=OUTPUT_EDGE, linewidth=0.82, mutation_scale=5.5)
    text(ax, 0.061, 0.329, "Segmentation", "segmentation_label", fontsize=5.5, weight="bold")


def draw_fdfm_routes(ax, stage_for_decoder: tuple[float, ...]) -> None:
    mappings = ((0, 3, 0.307, 1), (1, 4, 0.278, 2), (2, 5, 0.249, 3))
    for source, target, route_y, number in mappings:
        source_x = stage_for_decoder[source]
        target_x = stage_for_decoder[target]
        start_y = DECODER_Y - (0.044 + source * 0.0064) / 2 - 0.005
        end_y = DECODER_Y - (0.044 + target * 0.0064) / 2 - 0.005
        vertices = [
            (source_x, start_y),
            (source_x, route_y),
            (target_x, route_y),
            (target_x, end_y),
        ]
        path = MplPath(vertices, [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO])
        carrier = FancyArrowPatch(path=path, arrowstyle="-", color=FDFM_LIGHT, linewidth=4.2, zorder=5, joinstyle="round")
        ax.add_patch(carrier)
        add_gid(carrier, f"fdfm_D{source}_to_D{target}_carrier")
        detail = FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            mutation_scale=5.5,
            color=FDFM,
            linewidth=0.88,
            linestyle=(0, (2.2, 1.4)),
            zorder=7,
            joinstyle="round",
        )
        ax.add_patch(detail)
        add_gid(detail, f"fdfm_D{source}_to_D{target}_detail")
        marker_x = (source_x + target_x) / 2
        marker = Circle((marker_x, route_y), 0.008, facecolor=PAPER, edgecolor=FDFM, linewidth=0.78, zorder=12)
        ax.add_patch(marker)
        add_gid(marker, f"fdfm_marker_{number}")
        text(ax, marker_x, route_y, str(number), f"fdfm_marker_{number}_label", fontsize=4.6, weight="bold", color=FDFM, zorder=13)


def segmentation_rgb(flair: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    background = np.asarray(flair, dtype=np.float32)
    rgb = np.repeat(background[..., None], 3, axis=-1) * 0.84
    colors = {
        1: np.asarray((0.95, 0.27, 0.23), dtype=np.float32),
        2: np.asarray((0.22, 0.78, 0.42), dtype=np.float32),
        3: np.asarray((0.98, 0.84, 0.16), dtype=np.float32),
    }
    for label, color in colors.items():
        mask = prediction == label
        rgb[mask] = 0.22 * rgb[mask] + 0.78 * color
    return np.clip(rgb, 0.0, 1.0)


def draw_legend_slab(ax, x: float, y: float, gid: str, family: str) -> None:
    palettes = {
        "encoder": (ENCODER_FRONT, ENCODER_TOP, ENCODER_SIDE, ENCODER_EDGE),
        "down": (DOWN_FRONT, DOWN_TOP, DOWN_SIDE, INK),
        "decoder": (DECODER_FRONT, DECODER_TOP, DECODER_SIDE, DECODER_EDGE),
        "output": (OUTPUT_FRONT, OUTPUT_TOP, OUTPUT_SIDE, OUTPUT_EDGE),
    }
    front, top, side, edge = palettes[family]
    cuboid(
        ax,
        x - 0.0045,
        y - 0.018,
        0.009,
        0.036,
        gid,
        front=front,
        top=top,
        side=side,
        edge=edge,
        depth=0.005,
        linewidth=0.65,
        zorder=18,
        shadow=False,
    )


def draw_legend(ax) -> None:
    operator_y = 0.145
    module_y = 0.066

    draw_legend_slab(ax, 0.050, operator_y, "legend_encoder_slab", "encoder")
    text(ax, 0.064, operator_y, "3×3×3 Conv · IN · LeakyReLU", "legend_encoder_text", fontsize=5.0, ha="left")

    draw_legend_slab(ax, 0.270, operator_y, "legend_down_slab", "down")
    text(ax, 0.284, operator_y, "stride-2 Conv", "legend_down_text", fontsize=5.0, ha="left")

    draw_legend_slab(ax, 0.410, operator_y, "legend_decoder_slab", "decoder")
    text(ax, 0.424, operator_y, "trilinear ×2 · 3×3×3 Conv", "legend_decoder_text", fontsize=5.0, ha="left")

    concat_node(ax, 0.646, operator_y, "legend_concat")
    text(ax, 0.660, operator_y, "channel concat.", "legend_concat_text", fontsize=5.0, ha="left")

    line(ax, [(0.770, operator_y + 0.020), (0.770, operator_y - 0.020)], "legend_skip", color="#66727E", linewidth=0.72, linestyle=(0, (3.0, 2.0)), zorder=15)
    text(ax, 0.783, operator_y, "skip", "legend_skip_text", fontsize=5.0, ha="left")

    draw_legend_slab(ax, 0.866, operator_y, "legend_output_slab", "output")
    text(ax, 0.880, operator_y, "1×1×1 Conv → logits", "legend_output_text", fontsize=5.0, ha="left")

    mini_module_cuboid(
        ax,
        0.061,
        module_y,
        "FG-GIM",
        "legend_fg_gim",
        front=FG_FRONT,
        top=FG_TOP,
        side=FG_SIDE,
        edge=FG_EDGE,
        width=0.068,
        height=0.027,
        fontsize=4.7,
    )
    text(ax, 0.103, module_y, "Fine-grained Graph Interaction Module", "legend_fg_gim_text", fontsize=5.0, ha="left")

    fusion_prism(
        ax,
        0.405,
        module_y,
        "legend_cg_gfm",
        width=0.073,
        height=0.032,
        depth=0.0045,
        show_tokens=False,
        label="CG-GFM",
    )
    text(ax, 0.450, module_y, "Coarse-grained Global Fusion Module", "legend_cg_gfm_text", fontsize=5.0, ha="left")

    line(ax, [(0.720, module_y), (0.770, module_y)], "legend_fdfm_carrier", color=FDFM_LIGHT, linewidth=4.2, zorder=15)
    arrow(ax, (0.720, module_y), (0.770, module_y), "legend_fdfm_detail", color=FDFM, linewidth=0.88, mutation_scale=5.5, zorder=16)
    text(ax, 0.782, module_y + 0.009, "FDFM · Frequency-decoupled Fusion Module", "legend_fdfm_text", fontsize=5.0, ha="left")
    text(ax, 0.782, module_y - 0.012, "(1) D0→D3   (2) D1→D4   (3) D2→D5", "legend_fdfm_mapping", fontsize=4.5, color=MUTED, ha="left")


def build_figure(assets: dict[str, np.ndarray]) -> Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "legend.frameon": False,
        }
    )
    fig = plt.figure(figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    panel(ax, 0.018, 0.545, 0.964, 0.430, "a", "Encoders", ENCODER_PANEL, "panel_a")
    panel(ax, 0.018, 0.225, 0.964, 0.310, "b", "Decoder", DECODER_PANEL, "panel_b")
    panel(ax, 0.018, 0.020, 0.964, 0.195, "c", "Legend", PAPER, "panel_c")

    draw_skip_connections(ax)
    draw_encoder(ax, assets)
    draw_decoder(ax, assets)
    draw_legend(ax)
    return fig


def render_pdf_preview(pdf_path: Path, png_path: Path, width_px: int) -> bool:
    """Rasterize the PDF source of truth so the PNG matches its appearance."""
    try:
        import fitz
    except ImportError:
        return False

    with fitz.open(pdf_path) as document:
        page = document[0]
        scale = width_px / page.rect.width
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(scale, scale),
            colorspace=fitz.csRGB,
            alpha=False,
        )
        preview_dpi = round(width_px / (FIGURE_WIDTH_MM / MM_PER_INCH))
        pixmap.set_dpi(preview_dpi, preview_dpi)
        pixmap.save(png_path)
    return True


def export_figure(fig: Figure, output_dir: Path, stem: str, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "svg": output_dir / f"{stem}.svg",
        "pdf": output_dir / f"{stem}.pdf",
        "png": output_dir / f"{stem}.png",
        "tiff": output_dir / f"{stem}.tiff",
    }
    metadata = {
        "Title": "DG-CMFNet textured architecture",
        "Description": "Four-stream encoder, dual-granularity fusion, and frequency-decoupled decoder",
        "Creator": "Python / Matplotlib",
    }
    fig.savefig(paths["svg"], format="svg", metadata=metadata)
    fig.savefig(
        paths["pdf"],
        format="pdf",
        metadata={"Title": metadata["Title"], "Subject": metadata["Description"], "Creator": metadata["Creator"]},
    )
    if not render_pdf_preview(paths["pdf"], paths["png"], PREVIEW_WIDTH_PX):
        preview_dpi = PREVIEW_WIDTH_PX / (FIGURE_WIDTH_MM / MM_PER_INCH)
        fig.savefig(paths["png"], format="png", dpi=preview_dpi)
    fig.savefig(paths["tiff"], format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    base.flatten_rgb(paths["png"])
    base.flatten_rgb(paths["tiff"], dpi=dpi)
    return list(paths.values())


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset",
        type=Path,
        default=repo_root / "Paper/figures/assets/dgcmfnet_architecture_mri_slices.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "Paper/figures/dgcmfnet_textured_architecture",
    )
    parser.add_argument("--stem", default="dgcmfnet_textured_architecture")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.asset) as loaded:
        assets = {key: loaded[key].copy() for key in loaded.files}
    figure = build_figure(assets)
    for path in export_figure(figure, args.output_dir, args.stem, args.dpi):
        print(path)


if __name__ == "__main__":
    main()
