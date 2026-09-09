#!/usr/bin/env python3
"""Rebuild the DG-CMFNet schematics as style-faithful editable vectors.

The earlier clean figures have a distinctive visual grammar: serif scientific
typesetting, pastel modality-specific tensor blocks, black signal paths, compact
left-to-right layouts, and small rounded mechanism boxes.  This renderer keeps
that grammar while producing real SVG/PDF artwork.  Only the MRI and mask
thumbnails remain raster layers; all labels, arrows, tensors, nodes and boxes are
vector objects with semantic SVG ids.

Figure contract
---------------
Core conclusion: DG-CMFNet combines shared multi-modal encoding, local graph
interaction at L3--L5, global bottleneck fusion, and frequency-guided decoding.
Archetype: schematic-led mechanism series.
Export: 183 mm wide SVG/PDF plus 300 dpi PNG and 600 dpi TIFF.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from dgcmfnet_nature_vector_contract import ArchitectureSpec, load_architecture_spec
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
from PIL import Image


MM_PER_INCH = 25.4
WIDTH_MM = 183.0
PNG_DPI = 300
TIFF_DPI = 600

INK = "#111111"
MUTED = "#616873"
HAIR = "#AEB4BA"
WHITE = "#FFFFFF"
BLUE = "#BFD8F4"
BLUE_EDGE = "#2D5C91"
ORANGE = "#FFC1A6"
ORANGE_EDGE = "#C65F23"
GREEN = "#CBE8BB"
GREEN_EDGE = "#4E873B"
PURPLE = "#D7B7EE"
PURPLE_EDGE = "#70419D"
YELLOW = "#FFF0B8"
YELLOW_EDGE = "#B77C00"
PEACH = "#F8D6C0"
PEACH_EDGE = "#A65E37"
SOFT_BLUE = "#E7F0FA"
SOFT_LILAC = "#F0E6F6"
HIGH = "#F7C9C7"
HIGH_EDGE = "#E6534E"

MODALITIES = (
    ("T1", "t1", BLUE, BLUE_EDGE),
    ("T1ce", "t1ce", ORANGE, ORANGE_EDGE),
    ("T2", "t2", GREEN, GREEN_EDGE),
    ("FLAIR", "flair", PURPLE, PURPLE_EDGE),
)


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIX Two Text", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "image.composite_image": False,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
        }
    )


def gid(artist, name: str):
    artist.set_gid(name)
    return artist


def text(
    ax: Axes,
    x: float,
    y: float,
    value: str,
    name: str,
    *,
    size: float = 7.0,
    weight: str = "normal",
    color: str = INK,
    ha: str = "center",
    va: str = "center",
    rotation: float = 0.0,
    zorder: float = 30,
    linespacing: float = 1.05,
):
    # The reference is exceptionally dense.  Keep its compact hierarchy while
    # preventing sub-4 pt labels from reintroducing the original fuzzy look.
    size = max(size, 4.5)
    return gid(
        ax.text(
            x,
            y,
            value,
            fontsize=size,
            fontweight=weight,
            color=color,
            ha=ha,
            va=va,
            rotation=rotation,
            zorder=zorder,
            linespacing=linespacing,
        ),
        name,
    )


def line(
    ax: Axes,
    points: Iterable[tuple[float, float]],
    name: str,
    *,
    color: str = INK,
    width: float = 0.82,
    style: str | tuple = "-",
    zorder: float = 8,
):
    pts = list(points)
    return gid(
        ax.plot(
            [point[0] for point in pts],
            [point[1] for point in pts],
            color=color,
            linewidth=width,
            linestyle=style,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )[0],
        name,
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    name: str,
    *,
    color: str = INK,
    width: float = 0.85,
    scale: float = 6.5,
    style: str = "-|>",
    connection: str = "arc3",
    zorder: float = 12,
):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=scale,
        color=color,
        linewidth=width,
        connectionstyle=connection,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return gid(patch, name)


def _mix(color: str, target: str, fraction: float) -> tuple[float, float, float]:
    source_rgb = np.asarray(to_rgb(color))
    target_rgb = np.asarray(to_rgb(target))
    result = source_rgb * (1.0 - fraction) + target_rgb * fraction
    return tuple(float(item) for item in result)


def rounded_box(
    ax: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    label: str,
    name: str,
    *,
    face: str = WHITE,
    edge: str = INK,
    size: float = 6.4,
    weight: str = "normal",
    radius: float = 0.007,
    linewidth: float = 0.72,
    rotation: float = 0.0,
):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.002,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=14,
    )
    ax.add_patch(patch)
    gid(patch, f"{name}_box")
    # A small vector highlight preserves the gentle material feel without
    # introducing a raster gradient. Compact tag boxes do not have enough
    # vertical clearance, so omit the highlight instead of crossing the label.
    if height >= 0.035:
        highlight = line(
            ax,
            [(x + 0.006, y + height - 0.006), (x + width - 0.006, y + height - 0.006)],
            f"{name}_highlight",
            color=_mix(face, WHITE, 0.75),
            width=0.90,
            zorder=15,
        )
        highlight.set_alpha(0.9)
    text(
        ax,
        x + width / 2,
        y + height / 2,
        label,
        f"{name}_label",
        size=size,
        weight=weight,
        rotation=rotation,
        zorder=18,
    )
    return patch


def cuboid(
    ax: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    name: str,
    *,
    face: str,
    edge: str,
    depth: float = 0.010,
    grid: tuple[int, int] | None = None,
    linewidth: float = 0.62,
):
    dx = depth
    dy = depth * 0.72
    top = Polygon(
        [(x, y + height), (x + dx, y + height + dy), (x + width + dx, y + height + dy), (x + width, y + height)],
        closed=True,
        facecolor=_mix(face, WHITE, 0.58),
        edgecolor=edge,
        linewidth=linewidth,
        zorder=14,
    )
    side = Polygon(
        [(x + width, y), (x + width + dx, y + dy), (x + width + dx, y + height + dy), (x + width, y + height)],
        closed=True,
        facecolor=_mix(face, INK, 0.20),
        edgecolor=edge,
        linewidth=linewidth,
        zorder=15,
    )
    front = Rectangle((x, y), width, height, facecolor=face, edgecolor=edge, linewidth=linewidth, zorder=16)
    for patch, suffix in ((top, "top"), (side, "side"), (front, "front")):
        ax.add_patch(patch)
        gid(patch, f"{name}_{suffix}")

    if grid is not None:
        columns, rows = grid
        for index in range(1, columns):
            xx = x + width * index / columns
            line(ax, [(xx, y), (xx, y + height)], f"{name}_grid_v{index}", color=edge, width=0.35, zorder=17)
        for index in range(1, rows):
            yy = y + height * index / rows
            line(ax, [(x, yy), (x + width, yy)], f"{name}_grid_h{index}", color=edge, width=0.35, zorder=17)
    return front


def stacked_cuboid(
    ax: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    name: str,
    *,
    face: str,
    edge: str,
    count: int = 3,
    offset: float = 0.005,
    grid: tuple[int, int] | None = None,
):
    for index in reversed(range(count)):
        cuboid(
            ax,
            x + index * offset,
            y + index * offset * 0.32,
            width,
            height,
            f"{name}_{index}",
            face=face,
            edge=edge,
            depth=0.007,
            grid=grid,
            linewidth=0.55,
        )


def concat(ax: Axes, x: float, y: float, name: str, *, edge: str = INK, size: float = 6.2) -> None:
    circle = Circle((x, y), 0.0125, facecolor=WHITE, edgecolor=edge, linewidth=0.75, zorder=17)
    ax.add_patch(circle)
    gid(circle, f"{name}_circle")
    text(ax, x, y, r"$\Vert$", f"{name}_label", size=size, weight="bold", color=edge, zorder=19)


def operator(ax: Axes, x: float, y: float, symbol: str, name: str, *, edge: str = INK) -> None:
    circle = Circle((x, y), 0.0125, facecolor=WHITE, edgecolor=edge, linewidth=0.75, zorder=17)
    ax.add_patch(circle)
    gid(circle, f"{name}_circle")
    text(ax, x, y, symbol, f"{name}_label", size=7.4, weight="bold", color=edge, zorder=19)


def downsample(ax: Axes, x: float, y: float, name: str, *, up: bool = False) -> None:
    direction = -1 if up else 1
    points = [
        (x - direction * 0.008, y + 0.016),
        (x + direction * 0.008, y + 0.010),
        (x + direction * 0.008, y - 0.010),
        (x - direction * 0.008, y - 0.016),
    ]
    patch = Polygon(points, closed=False, fill=False, edgecolor=INK, linewidth=0.65, linestyle=(0, (3, 2)), zorder=13)
    ax.add_patch(patch)
    gid(patch, name)


def node_grid(
    ax: Axes,
    x: float,
    y: float,
    name: str,
    *,
    face: str,
    edge: str,
    columns: int = 4,
    rows: int = 4,
    dx: float = 0.008,
    dy: float = 0.013,
    radius: float = 0.0029,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for row in range(rows):
        for column in range(columns):
            point = (x + column * dx, y + row * dy)
            patch = Circle(point, radius, facecolor=face, edgecolor=edge, linewidth=0.42, zorder=16)
            ax.add_patch(patch)
            gid(patch, f"{name}_{row}_{column}")
            points.append(point)
    return points


def tokens(
    ax: Axes,
    x: float,
    y: float,
    name: str,
    *,
    face: str,
    edge: str,
    count: int = 6,
    cell: float = 0.009,
    gap: float = 0.002,
) -> float:
    for index in range(count):
        patch = Rectangle(
            (x + index * (cell + gap), y - cell / 2),
            cell,
            cell,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.45,
            zorder=15,
        )
        ax.add_patch(patch)
        gid(patch, f"{name}_{index}")
    return x + count * (cell + gap) - gap


def canvas(height_mm: float) -> tuple[Figure, Axes]:
    fig = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, height_mm / MM_PER_INCH), facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    return fig, ax


def image_cube(ax: Axes, image: np.ndarray, x: float, y: float, name: str, *, width: float, height: float) -> None:
    cuboid(ax, x, y, width, height, f"{name}_frame", face="#242424", edge=INK, depth=0.009, linewidth=0.62)
    artist = ax.imshow(
        image,
        extent=(x + 0.003, x + width - 0.003, y + 0.003, y + height - 0.003),
        cmap="gray" if image.ndim == 2 else None,
        interpolation="lanczos",
        zorder=18,
        aspect="auto",
    )
    gid(artist, f"{name}_raster")


def segmentation_overlay(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Overlay a BraTS label map on its co-registered MRI slice."""
    gray = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    palette = {
        1: np.asarray((0.95, 0.18, 0.22), dtype=np.float32),
        2: np.asarray((0.18, 0.82, 0.34), dtype=np.float32),
        3: np.asarray((1.00, 0.83, 0.10), dtype=np.float32),
    }
    for class_id, color in palette.items():
        mask = np.asarray(labels) == class_id
        rgb[mask] = 0.25 * rgb[mask] + 0.75 * color
    return np.clip(rgb, 0.0, 1.0)


def uncertainty_rgb(values: np.ndarray, *, percentile: float = 99.5) -> np.ndarray:
    """Render a measured uncertainty map with a shared dark-background palette."""
    array = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    positive = array[array > 0]
    vmax = float(np.percentile(positive, percentile)) if positive.size else 1.0
    normalized = np.clip(array / max(vmax, np.finfo(np.float32).eps), 0.0, 1.0)
    return np.asarray(plt.get_cmap("inferno")(normalized)[..., :3], dtype=np.float32)


def draw_overall(spec: ArchitectureSpec, assets: dict[str, np.ndarray]) -> Figure:
    fig, ax = canvas(106.0)
    text(ax, 0.5, 0.965, "DG-CMFNet", "nature_figure_title", size=12.5, weight="bold")
    text(ax, 0.50, 0.914, "Shared 3D Encoder", "shared_encoder", size=9.0, weight="bold")
    # Compact bracket above the encoder lanes.
    line(ax, [(0.175, 0.875), (0.18, 0.89), (0.82, 0.89), (0.825, 0.875)], "encoder_bracket", width=0.82)

    ys = (0.785, 0.714, 0.643, 0.572)
    stage_xs = (0.185, 0.295, 0.415, 0.55, 0.685, 0.805)
    stage_widths = (0.030, 0.032, 0.035, 0.032, 0.030, 0.028)
    stage_heights = (0.034, 0.035, 0.037, 0.034, 0.032, 0.030)
    # L3--L5 transitions contain both FG-GIM and down-sampling. Give each
    # operation its own horizontal slot so the dashed sampling glyph remains
    # fully visible instead of being partially hidden behind the green module.
    fg_transition_layout = {
        2: (0.480, 0.516),
        3: (0.610, 0.647),
        4: (0.743, 0.780),
    }

    for row, (label, key, face, edge) in enumerate(MODALITIES):
        y = ys[row]
        text(ax, 0.060, y, label, f"input_{key}_label", size=8.2, weight="bold", ha="right")
        image_cube(ax, assets[key], 0.068, y - 0.027, f"input_{key}", width=0.040, height=0.054)
        arrow(ax, (0.112, y), (stage_xs[0] - 0.006, y), f"input_{key}_arrow", width=0.78)
        for stage, x in enumerate(stage_xs):
            width = stage_widths[stage]
            height = stage_heights[stage]
            cuboid(
                ax,
                x,
                y - height / 2,
                width,
                height,
                f"encoder_{key}_L{stage + 1}",
                face=face,
                edge=edge,
                depth=0.008,
                linewidth=0.55,
            )
            if stage < len(stage_xs) - 1:
                source_x = x + width + 0.009
                target_x = stage_xs[stage + 1] - 0.006
                if stage in fg_transition_layout:
                    fg_x, ds_x = fg_transition_layout[stage]
                    arrow(
                        ax,
                        (source_x, y),
                        (fg_x - 0.018, y),
                        f"encoder_{key}_l{stage + 1}_to_fg_gim",
                        width=0.62,
                    )
                    arrow(
                        ax,
                        (fg_x + 0.018, y),
                        (ds_x - 0.010, y),
                        f"encoder_{key}_l{stage + 1}_fg_gim_to_down",
                        width=0.62,
                    )
                else:
                    ds_x = (x + width + stage_xs[stage + 1]) / 2
                    arrow(
                        ax,
                        (source_x, y),
                        (ds_x - 0.010, y),
                        f"encoder_{key}_l{stage + 1}_pre_down",
                        width=0.62,
                    )
                downsample(ax, ds_x, y, f"encoder_{key}_down_{stage + 1}")
                arrow(
                    ax,
                    (ds_x + 0.010, y),
                    (target_x, y),
                    f"encoder_{key}_l{stage + 1}_post_down",
                    width=0.62,
                )

    for stage, x in enumerate(stage_xs, start=1):
        text(ax, x + 0.015, 0.842, f"L{stage}", f"encoder_l{stage}_label", size=7.7, weight="bold")

    # FG-GIM blocks share the encoder lanes, followed by a separately visible
    # down-sampling symbol at every enhanced transition.
    fg_xs = tuple(layout[0] for layout in fg_transition_layout.values())
    for index, x in enumerate(fg_xs, start=3):
        rounded_box(
            ax,
            x - 0.015,
            0.565,
            0.030,
            0.238,
            "FG-GIM",
            f"fg_gim_L{index}",
            face=_mix(GREEN, WHITE, 0.25),
            edge=GREEN_EDGE,
            size=7.0,
            weight="bold",
            radius=0.006,
            rotation=90,
        )

    # Global fusion and modality-specific outputs.
    cg_x = 0.875
    rounded_box(
        ax,
        cg_x - 0.024,
        0.585,
        0.048,
        0.180,
        "CG-\nGFM",
        "cg_gfm_L6",
        face=YELLOW,
        edge=YELLOW_EDGE,
        size=7.3,
        weight="bold",
        radius=0.009,
    )
    output_ys = (0.755, 0.700, 0.645, 0.590)
    for row, (_, key, face, edge) in enumerate(MODALITIES):
        arrow(ax, (cg_x + 0.026, output_ys[row]), (0.923, output_ys[row]), f"cg_{key}_out", width=0.62)
        cuboid(ax, 0.928, output_ys[row] - 0.014, 0.025, 0.028, f"cg_refined_{key}", face=face, edge=edge, depth=0.006)
        # Feed L6 feature to the shared module.
        arrow(ax, (stage_xs[-1] + 0.038, ys[row]), (cg_x - 0.027, output_ys[row]), f"cg_{key}_in", width=0.62)
    concat(ax, 0.972, 0.668, "cg_concat")
    for row, y in enumerate(output_ys):
        line(ax, [(0.959, y), (0.972, y), (0.972, 0.681 if y > 0.668 else 0.655)], f"cg_concat_route_{row}", width=0.55)

    # Same-level skips and decoder chain.
    skip_xs = (0.205, 0.325, 0.455, 0.590, 0.725)
    decoder_labels = ("D5", "D4", "D3", "D2", "D1")
    decoder_xs = skip_xs
    concat_y = 0.442
    decoder_y = 0.302
    for index, (sx, dx, label) in enumerate(zip(stage_xs[:5], decoder_xs, decoder_labels)):
        # All four modality tensors enter the same-level channel concatenation.
        for branch, source_x in enumerate((sx + 0.004, sx + 0.014, sx + 0.024, sx + 0.034)):
            line(
                ax,
                [
                    (source_x, ys[-1] - 0.020),
                    (source_x, 0.515),
                    (dx + (branch - 1.5) * 0.008, 0.515),
                    (dx + (branch - 1.5) * 0.008, concat_y + 0.014),
                ],
                f"skip_{index}_{branch}",
                width=0.55,
                style=(0, (4, 2)),
            )
        concat(ax, dx, concat_y, f"modality_concat_L{index + 1}", size=5.8)
        arrow(ax, (dx, concat_y - 0.014), (dx, decoder_y + 0.036), f"decoder_concat_to_{label}", width=0.62)
        stacked_cuboid(
            ax,
            dx - 0.025,
            decoder_y - 0.024,
            0.050,
            0.047,
            f"decoder_{label}",
            face=PURPLE,
            edge=PURPLE_EDGE,
            count=3,
            offset=0.004,
        )
        text(
            ax,
            dx + 0.018,
            decoder_y + 0.052,
            label,
            f"decoder_{label}_label",
            size=6.8,
            weight="bold",
            ha="left",
        )

    d0_x = 0.895
    line(ax, [(0.972, 0.655), (0.972, 0.455), (d0_x, 0.455)], "cg_to_d0_route", width=0.72)
    arrow(ax, (d0_x, 0.455), (d0_x, decoder_y + 0.036), "cg_to_d0", width=0.72)
    stacked_cuboid(
        ax,
        d0_x - 0.028,
        decoder_y - 0.024,
        0.056,
        0.047,
        "decoder_D0",
        face=PURPLE,
        edge=PURPLE_EDGE,
        count=3,
        offset=0.004,
    )
    text(ax, d0_x + 0.018, decoder_y + 0.052, "D0", "decoder_D0_label", size=6.8, weight="bold", ha="left")

    all_decoder_xs = list(reversed(decoder_xs)) + [d0_x]
    # Explicit leftward decoder flow from D0 to D5.
    flow = [d0_x, decoder_xs[4], decoder_xs[3], decoder_xs[2], decoder_xs[1], decoder_xs[0]]
    for index, (source, target) in enumerate(zip(flow[:-1], flow[1:])):
        up_x = (source + target) / 2
        downsample(ax, up_x, decoder_y, f"decoder_up_{index}", up=True)
        arrow(ax, (source - 0.032, decoder_y), (up_x + 0.010, decoder_y), f"decoder_flow_{index}_a", width=0.62)
        arrow(ax, (up_x - 0.010, decoder_y), (target + 0.030, decoder_y), f"decoder_flow_{index}_b", width=0.62)

    # FDFM routes retain the reference's orange lower rail.
    mappings = (
        (d0_x, decoder_xs[2], "D0→D3", 0.205),
        (decoder_xs[4], decoder_xs[1], "D1→D4", 0.178),
        (decoder_xs[3], decoder_xs[0], "D2→D5", 0.151),
    )
    for index, (source, target, label, rail_y) in enumerate(mappings):
        route_name = f"fdfm_route_{label.replace('→', '_')}"
        line(
            ax,
            [(source, decoder_y - 0.030), (source, rail_y), (target, rail_y)],
            route_name,
            color=ORANGE_EDGE,
            width=0.82,
        )
        arrow(ax, (target, rail_y), (target, decoder_y - 0.030), f"{route_name}_up", color=ORANGE_EDGE, width=0.82)
        rounded_box(
            ax,
            (source + target) / 2 - 0.039,
            rail_y - 0.014,
            0.078,
            0.028,
            f"FDFM  {label}",
            f"fdfm_box_{index}",
            face=_mix(ORANGE, WHITE, 0.20),
            edge=ORANGE_EDGE,
            size=4.7,
            weight="bold",
            radius=0.005,
        )

    # Output head, representative segmentation, uncertainty maps, and training objective.
    prediction_rgb = segmentation_overlay(assets["flair"], assets["prediction"])
    image_cube(ax, prediction_rgb, 0.010, decoder_y - 0.028, "segmentation", width=0.040, height=0.056)
    text(ax, 0.030, decoder_y - 0.047, "Segmentation", "segmentation_label", size=4.8, weight="bold", va="top")
    rounded_box(
        ax,
        0.060,
        decoder_y - 0.022,
        0.086,
        0.044,
        "1×1×1 Conv\n→ Softmax",
        "output_logits_conv",
        face=WHITE,
        edge=INK,
        size=5.0,
    )
    arrow(ax, (decoder_xs[0] - 0.030, decoder_y), (0.148, decoder_y), "d5_to_logits", width=0.62)
    arrow(ax, (0.060, decoder_y), (0.052, decoder_y), "conv_to_mask", width=0.62)

    rounded_box(
        ax,
        0.060,
        0.232,
        0.086,
        0.032,
        r"MC dropout $\times T$",
        "mc_dropout",
        face=_mix(SOFT_BLUE, WHITE, 0.28),
        edge=BLUE_EDGE,
        size=4.6,
        radius=0.005,
    )
    arrow(ax, (0.103, decoder_y - 0.024), (0.103, 0.266), "softmax_to_mc_dropout", width=0.55, scale=4.5)
    arrow(ax, (0.103, 0.230), (0.103, 0.219), "mc_dropout_to_uncertainty_split", width=0.55, scale=4.5)
    arrow(ax, (0.103, 0.219), (0.039, 0.195), "mc_to_epistemic", width=0.52)
    arrow(ax, (0.103, 0.219), (0.111, 0.195), "mc_to_aleatoric", width=0.52)
    image_cube(
        ax,
        uncertainty_rgb(assets["epistemic_uncertainty"]),
        0.016,
        0.139,
        "epistemic_uncertainty",
        width=0.046,
        height=0.052,
    )
    image_cube(
        ax,
        uncertainty_rgb(assets["aleatoric_uncertainty"]),
        0.088,
        0.139,
        "aleatoric_uncertainty",
        width=0.046,
        height=0.052,
    )
    text(ax, 0.039, 0.128, "Epistemic", "epistemic_uncertainty_label", size=4.5, weight="bold", va="top")
    text(ax, 0.111, 0.128, "Aleatoric", "aleatoric_uncertainty_label", size=4.5, weight="bold", va="top")
    rounded_box(
        ax,
        0.152,
        0.038,
        0.194,
        0.073,
        "UAHL training\n"
        + r"$\mathcal{L}_{Dice}+\lambda_{\alpha}\mathcal{L}_{Focal}+\lambda_{\beta}\mathcal{L}_{Ent}$",
        "uahl_objective",
        face=_mix(PEACH, WHITE, 0.55),
        edge=PEACH_EDGE,
        size=4.7,
        weight="bold",
        radius=0.008,
    )

    # Legend uses the same visual vocabulary rather than a dashboard key.
    frame = FancyBboxPatch(
        (0.365, 0.025),
        0.605,
        0.087,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor=WHITE,
        edgecolor=INK,
        linewidth=0.65,
        zorder=4,
    )
    ax.add_patch(frame)
    gid(frame, "overall_legend_frame")
    cuboid(ax, 0.382, 0.064, 0.010, 0.026, "legend_conv", face=BLUE, edge=BLUE_EDGE, depth=0.003)
    text(ax, 0.400, 0.077, "3³ Conv → IN → LeakyReLU", "legend_conv_text", size=4.5, ha="left")
    downsample(ax, 0.535, 0.077, "legend_downsample")
    text(ax, 0.550, 0.077, "Downsample", "legend_downsample_text", size=4.5, ha="left")
    downsample(ax, 0.635, 0.077, "legend_upsample", up=True)
    text(ax, 0.650, 0.077, "Upsample", "legend_upsample_text", size=4.5, ha="left")
    concat(ax, 0.725, 0.077, "legend_concat", size=5.0)
    text(ax, 0.742, 0.077, "Concat", "legend_concat_text", size=4.5, ha="left")
    rounded_box(ax, 0.805, 0.057, 0.025, 0.038, "", "legend_fg", face=GREEN, edge=GREEN_EDGE, radius=0.004)
    text(ax, 0.837, 0.076, "FG-GIM", "legend_fg_text", size=4.5, ha="left")
    rounded_box(ax, 0.895, 0.057, 0.025, 0.038, "", "legend_cg", face=YELLOW, edge=YELLOW_EDGE, radius=0.004)
    text(ax, 0.927, 0.076, "CG-GFM", "legend_cg_text", size=4.5, ha="left")
    rounded_box(
        ax,
        0.382,
        0.031,
        0.025,
        0.025,
        "",
        "legend_fdfm",
        face=_mix(ORANGE, WHITE, 0.18),
        edge=ORANGE_EDGE,
        radius=0.005,
    )
    text(ax, 0.414, 0.044, "FDFM route", "legend_fdfm_text", size=4.5, ha="left")
    return fig


def draw_fg_gim(spec: ArchitectureSpec) -> Figure:
    fig, ax = canvas(77.0)
    text(ax, 0.5, 0.958, "Fine-grained Graph Interaction Module (FG-GIM)", "fg_title", size=10.2, weight="bold")
    separators = (0.105, 0.215, 0.390, 0.555, 0.875)
    for index, xx in enumerate(separators):
        line(
            ax, [(xx, 0.125), (xx, 0.875)], f"fg_separator_{index}", color=HAIR, width=0.45, style=(0, (3, 3)), zorder=2
        )
    headings = (
        (0.055, "1. Modality-specific\nInput Features"),
        (0.160, "2. Adaptive Pooling\n& Flatten"),
        (0.302, "3. Sparse Multi-modal Graph\nConstruction"),
        (0.472, "4. Graph Attention\n(Shared)"),
        (0.710, "5. Split & Spatial Reconstruction"),
        (0.938, "6. Four-modality\nSkip Concatenation"),
    )
    for index, (xx, label) in enumerate(headings):
        text(
            ax,
            xx,
            0.866,
            label,
            f"fg_heading_{index}",
            size=5.0 if index >= 4 else 5.6,
            weight="bold",
            va="top",
        )

    row_ys = (0.735, 0.585, 0.435, 0.285)
    residual_x = 0.845
    for row, (label, key, face, edge) in enumerate(MODALITIES):
        yy = row_ys[row]
        # Right-align modality names against a shared gutter so the longer
        # FLAIR label never intrudes into the first feature tensor.
        text(ax, 0.043, yy, label, f"fg_{key}_label", size=6.5, weight="bold", color=edge, ha="right")
        stacked_cuboid(
            ax,
            0.048,
            yy - 0.035,
            0.040,
            0.070,
            f"fg_{key}_input",
            face=_mix(face, WHITE, 0.24),
            edge=edge,
            count=3,
            offset=0.004,
            grid=(4, 4),
        )
        text(ax, 0.068, yy - 0.057, rf"$X_{{{row + 1}}}^l$", f"fg_{key}_input_math", size=6.1, va="top")
        arrow(ax, (0.094, yy), (0.112, yy), f"fg_{key}_to_pool", width=0.58)
        rounded_box(
            ax,
            0.114,
            yy - 0.035,
            0.048,
            0.070,
            "Adaptive\nAvgPool\n8×8×8",
            f"fg_{key}_pool",
            face=SOFT_BLUE,
            edge=BLUE_EDGE,
            size=4.7,
            radius=0.006,
        )
        arrow(ax, (0.164, yy), (0.171, yy), f"fg_{key}_pool_to_flatten", width=0.55)
        rounded_box(
            ax,
            0.173,
            yy - 0.022,
            0.036,
            0.044,
            "Flatten",
            f"fg_{key}_flatten",
            face=SOFT_BLUE,
            edge=BLUE_EDGE,
            size=4.8,
            radius=0.004,
        )
        arrow(ax, (0.211, yy), (0.223, yy), f"fg_{key}_flatten_to_nodes", width=0.55)
        node_grid(
            ax,
            0.229,
            yy - 0.021,
            f"fg_{key}_nodes_in",
            face=_mix(face, WHITE, 0.12),
            edge=edge,
            columns=4,
            rows=4,
            dx=0.008,
            dy=0.014,
            radius=0.003,
        )
        text(
            ax,
            0.241,
            yy - 0.052,
            rf"$Z_{{{row + 1}}}^l$ · 8×8×8 nodes",
            f"fg_{key}_nodes_label",
            size=4.4,
            va="top",
        )
        # Output node strip and reconstruction lane.
        node_grid(
            ax,
            0.578,
            yy - 0.021,
            f"fg_{key}_nodes_out",
            face=_mix(face, WHITE, 0.12),
            edge=edge,
            columns=4,
            rows=4,
            dx=0.007,
            dy=0.014,
            radius=0.0028,
        )
        text(ax, 0.589, yy - 0.050, rf"$\widehat{{Z}}_{{{row + 1}}}^l$", f"fg_{key}_updated_nodes", size=4.6, va="top")
        arrow(ax, (0.606, yy), (0.666, yy), f"fg_{key}_nodes_to_reshape", width=0.50)
        rounded_box(
            ax,
            0.668,
            yy - 0.022,
            0.039,
            0.044,
            "Reshape",
            f"fg_{key}_reshape",
            face=SOFT_BLUE,
            edge=BLUE_EDGE,
            size=4.4,
            radius=0.004,
        )
        arrow(ax, (0.709, yy), (0.713, yy), f"fg_{key}_reshape_to_resize", width=0.50)
        rounded_box(
            ax,
            0.715,
            yy - 0.028,
            0.046,
            0.056,
            "Trilinear\nresize",
            f"fg_{key}_resize",
            face=SOFT_BLUE,
            edge=BLUE_EDGE,
            size=4.3,
            radius=0.004,
        )
        arrow(ax, (0.763, yy), (0.767, yy), f"fg_{key}_resize_to_conv", width=0.50)
        rounded_box(
            ax,
            0.769,
            yy - 0.028,
            0.047,
            0.056,
            "1³ Conv\n+ IN",
            f"fg_{key}_conv",
            face=SOFT_LILAC,
            edge=PURPLE_EDGE,
            size=4.5,
            radius=0.004,
        )
        arrow(ax, (0.818, yy), (residual_x - 0.014, yy), f"fg_{key}_conv_to_add", width=0.50)
        operator(ax, residual_x, yy, "+", f"fg_{key}_add")
        arrow(ax, (residual_x + 0.014, yy), (0.872, yy), f"fg_{key}_add_to_refined", width=0.50)
        stacked_cuboid(
            ax,
            0.876,
            yy - 0.033,
            0.034,
            0.066,
            f"fg_{key}_refined",
            face=_mix(face, WHITE, 0.22),
            edge=edge,
            count=2,
            offset=0.003,
            grid=(4, 4),
        )
        text(
            ax,
            0.894,
            yy - 0.052,
            rf"$\widetilde{{X}}_{{{row + 1}}}^l$",
            f"fg_{key}_refined_math",
            size=5.6,
            va="top",
        )
        # Four refined modality features converge into the configured raw
        # channel concatenation used by the shared decoder skip.
        route_x = 0.920 + row * 0.006
        destination_y = 0.519 - row * 0.006
        line(
            ax,
            [(0.916, yy), (route_x, yy), (route_x, destination_y)],
            f"fg_{key}_to_skip_concat_route",
            color=edge,
            width=0.52,
        )
        arrow(
            ax,
            (route_x, destination_y),
            (0.943, destination_y),
            f"fg_{key}_to_skip_concat",
            color=edge,
            width=0.52,
        )
        # Raw residual rail is modality-coloured, as in the reference.
        line(
            ax,
            [
                (0.091, yy - 0.040),
                (0.091, 0.170 - row * 0.012),
                (residual_x, 0.170 - row * 0.012),
                (residual_x, yy - 0.014),
            ],
            f"fg_{key}_residual",
            color=edge,
            width=0.46,
        )

    # Dense graph construction area with within- and cross-modal edges.
    graph_x, graph_y, graph_w, graph_h = 0.275, 0.245, 0.105, 0.535
    graph_frame = FancyBboxPatch(
        (graph_x, graph_y),
        graph_w,
        graph_h,
        boxstyle="round,pad=0.003,rounding_size=0.015",
        facecolor="#FFFDF8",
        edgecolor=MUTED,
        linewidth=0.60,
        linestyle=(0, (3, 2)),
        zorder=3,
    )
    ax.add_patch(graph_frame)
    gid(graph_frame, "fg_graph_frame")
    graph_points: list[list[tuple[float, float]]] = []
    for row, (_, key, face, edge) in enumerate(MODALITIES):
        y0 = 0.695 - row * 0.126
        pts = node_grid(
            ax,
            0.291,
            y0 - 0.025,
            f"fg_graph_{key}",
            face=face,
            edge=edge,
            columns=4,
            rows=4,
            dx=0.020,
            dy=0.016,
            radius=0.0041,
        )
        graph_points.append(pts)
        for index in range(len(pts) - 1):
            if index % 4 != 3:
                line(ax, [pts[index], pts[index + 1]], f"fg_graph_{key}_h_{index}", color=MUTED, width=0.34, zorder=6)
        for index in range(12):
            line(ax, [pts[index], pts[index + 4]], f"fg_graph_{key}_v_{index}", color=MUTED, width=0.34, zorder=6)
    # A regular aligned sparse pattern is shown instead of arbitrary-looking
    # dashed edges; the full graph uses the same local rule at all 8^3 nodes.
    cross_pairs = ((0, 0, 1, 0), (0, 5, 1, 5), (1, 10, 2, 10), (2, 15, 3, 15), (0, 6, 2, 6), (1, 9, 3, 9))
    for index, (src_row, src, dst_row, dst) in enumerate(cross_pairs):
        line(
            ax,
            [graph_points[src_row][src], graph_points[dst_row][dst]],
            f"fg_graph_cross_{index}",
            color=MUTED,
            width=0.38,
            style=(0, (3, 2)),
            zorder=7,
        )
    rounded_box(
        ax,
        0.279,
        0.177,
        0.096,
        0.058,
        "Modality embedding\n+ relation bias",
        "fg_relation_bias",
        face=YELLOW,
        edge=YELLOW_EDGE,
        size=4.3,
        radius=0.005,
    )
    for row, (_, key, _, edge) in enumerate(MODALITIES):
        arrow(
            ax,
            (0.263, row_ys[row]),
            (graph_x - 0.004, 0.705 - row * 0.126),
            f"fg_{key}_to_graph",
            color=edge,
            width=0.48,
        )

    # Local neighbourhood inset and shared graph-attention operator.
    rounded_box(
        ax,
        0.398,
        0.365,
        0.070,
        0.235,
        "",
        "fg_neighbourhood",
        face=WHITE,
        edge=MUTED,
        size=5.2,
        radius=0.010,
    )
    text(
        ax,
        0.433,
        0.565,
        "3×3×3 local\nneighbourhood",
        "fg_neighbourhood_label",
        size=4.7,
        weight="bold",
    )
    sample_pts = node_grid(
        ax,
        0.415,
        0.435,
        "fg_neighbour_nodes",
        face=BLUE,
        edge=BLUE_EDGE,
        columns=3,
        rows=3,
        dx=0.016,
        dy=0.033,
        radius=0.004,
    )
    for index in range(8):
        line(ax, [sample_pts[4], sample_pts[index]], f"fg_neighbour_edge_{index}", color=MUTED, width=0.35, zorder=16)
    arrow(ax, (graph_x + graph_w, 0.51), (0.395, 0.51), "fg_graph_to_neighbour", width=0.52)
    rounded_box(
        ax,
        0.476,
        0.350,
        0.068,
        0.280,
        "4-head\nAdditive GAT\n\nLeakyReLU\n→ local Softmax\n→ weighted\naggregation",
        "fg_gat",
        face=_mix(GREEN, WHITE, 0.38),
        edge=GREEN_EDGE,
        size=5.0,
        weight="bold",
        radius=0.012,
    )
    arrow(ax, (0.470, 0.51), (0.474, 0.51), "fg_neighbour_to_gat", width=0.52)
    rounded_box(
        ax,
        0.548,
        0.430,
        0.025,
        0.160,
        "Output\nprojection",
        "fg_projection",
        face=PEACH,
        edge=PEACH_EDGE,
        size=4.4,
        radius=0.007,
        rotation=90,
    )
    arrow(ax, (0.546, 0.51), (0.547, 0.51), "fg_gat_to_projection", color=GREEN_EDGE, width=0.55)
    line(
        ax,
        [(0.574, 0.51), (0.574, row_ys[-1]), (0.578, row_ys[-1])],
        "fg_projection_split_spine",
        color=GREEN_EDGE,
        width=0.55,
    )
    for row, yy in enumerate(row_ys):
        line(ax, [(0.574, yy), (0.578, yy)], f"fg_projection_split_{row}", color=MODALITIES[row][3], width=0.48)

    concat(ax, 0.956, 0.510, "fg_skip_concat", size=5.8)
    arrow(ax, (0.969, 0.510), (0.976, 0.510), "fg_skip_concat_to_fused", width=0.55)
    cuboid(
        ax,
        0.978,
        0.474,
        0.014,
        0.072,
        "fg_fused_skip",
        face=_mix(PURPLE, WHITE, 0.35),
        edge=PURPLE_EDGE,
        depth=0.005,
        grid=(2, 4),
    )
    text(ax, 0.985, 0.455, r"$S^l$", "fg_fused_skip_label", size=5.3, weight="bold", va="top")

    # Compact vector legend.
    frame = FancyBboxPatch(
        (0.100, 0.030),
        0.860,
        0.085,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor=WHITE,
        edgecolor=INK,
        linewidth=0.62,
        zorder=3,
    )
    ax.add_patch(frame)
    gid(frame, "fg_legend_frame")
    cuboid(ax, 0.137, 0.052, 0.020, 0.038, "fg_legend_tensor", face=SOFT_BLUE, edge=MUTED, depth=0.005, grid=(2, 2))
    text(ax, 0.166, 0.071, "Feature tensor", "fg_legend_tensor_text", size=4.7, ha="left")
    patch = Circle((0.278, 0.071), 0.004, facecolor=BLUE, edgecolor=BLUE_EDGE, linewidth=0.5, zorder=16)
    ax.add_patch(patch)
    gid(patch, "fg_legend_node")
    text(ax, 0.288, 0.071, "Graph node", "fg_legend_node_text", size=4.7, ha="left")
    line(ax, [(0.388, 0.071), (0.425, 0.071)], "fg_legend_within", color=MUTED, width=0.48)
    text(ax, 0.434, 0.071, "Within-modality edge", "fg_legend_within_text", size=4.7, ha="left")
    line(ax, [(0.565, 0.071), (0.602, 0.071)], "fg_legend_cross", color=MUTED, width=0.48, style=(0, (3, 2)))
    text(ax, 0.611, 0.071, "Cross-modality edge", "fg_legend_cross_text", size=4.7, ha="left")
    operator(ax, 0.783, 0.071, "+", "fg_legend_add")
    text(ax, 0.802, 0.071, "Element-wise addition", "fg_legend_add_text", size=4.7, ha="left")
    return fig


def draw_cg_gfm(spec: ArchitectureSpec) -> Figure:
    fig, ax = canvas(94.0)
    text(ax, 0.5, 0.957, "Coarse-grained Global Fusion Module (CG-GFM)", "cg_title", size=10.4, weight="bold")
    text(
        ax,
        0.060,
        0.870,
        r"$\widetilde{X}_m \in \mathbb{R}^{C\times D\times H\times W}$",
        "cg_input_shape",
        size=7.2,
        ha="left",
    )
    row_ys = (0.735, 0.595, 0.455, 0.315)
    for row, (label, key, face, edge) in enumerate(MODALITIES):
        yy = row_ys[row]
        text(ax, 0.030, yy, label, f"cg_{key}_label", size=7.0, weight="bold")
        cuboid(
            ax,
            0.056,
            yy - 0.038,
            0.044,
            0.076,
            f"cg_{key}_input",
            face=_mix(face, WHITE, 0.15),
            edge=edge,
            depth=0.012,
            grid=(4, 4),
        )
        text(
            ax,
            0.079,
            yy - 0.057,
            rf"$\widetilde{{X}}_{{{row + 1}}}$",
            f"cg_{key}_input_math",
            size=5.0,
            va="top",
        )
        arrow(ax, (0.112, yy), (0.132, yy), f"cg_{key}_to_patch", width=0.58)
        rounded_box(
            ax,
            0.134,
            yy - 0.033,
            0.076,
            0.066,
            "Patch Embed\n1×1×1",
            f"cg_{key}_patch",
            face=YELLOW,
            edge=YELLOW_EDGE,
            size=5.4,
            radius=0.007,
        )
        arrow(ax, (0.212, yy), (0.229, yy), f"cg_{key}_patch_to_tokens", width=0.55)
        end = tokens(ax, 0.232, yy, f"cg_{key}_tokens", face=face, edge=edge, count=6, cell=0.010, gap=0.002)
        text(ax, 0.267, yy + 0.038, "E = 256", f"cg_{key}_embed_dim", size=4.8, weight="bold")
        operator(ax, 0.336, yy, "+", f"cg_{key}_pos_add")
        arrow(ax, (end + 0.005, yy), (0.322, yy), f"cg_{key}_tokens_to_pos", width=0.50)
        arrow(ax, (0.350, yy), (0.402, yy), f"cg_{key}_to_concat", width=0.50)

    rounded_box(
        ax,
        0.287,
        0.790,
        0.100,
        0.085,
        "Interpolated positional\nembeddings $P_m$\n(4×4×4 init.)",
        "cg_positional",
        face=SOFT_BLUE,
        edge=BLUE_EDGE,
        size=5.0,
        radius=0.008,
    )
    for index, yy in enumerate(row_ys):
        text(
            ax,
            0.336,
            yy + 0.031,
            rf"$P_{{{index + 1}}}$",
            f"cg_pos_label_{index}",
            size=4.7,
            color=BLUE_EDGE,
        )
        arrow(
            ax,
            (0.336, yy + 0.023),
            (0.336, yy + 0.014),
            f"cg_pos_to_row_{index}",
            color=BLUE_EDGE,
            width=0.42,
            style="-|>",
        )
    concat(ax, 0.414, 0.510, "cg_token_concat", size=6.0)
    # Concatenated token strip crossing the transformer body.
    start = 0.440
    palette = (BLUE, ORANGE, GREEN, PURPLE)
    for group, face in enumerate(palette):
        tokens(
            ax,
            start + group * 0.060,
            0.510,
            f"cg_concat_tokens_{group}",
            face=face,
            edge=MODALITIES[group][3],
            count=5,
            cell=0.009,
            gap=0.002,
        )
    transformer = FancyBboxPatch(
        (0.535, 0.315),
        0.190,
        0.390,
        boxstyle="round,pad=0.004,rounding_size=0.018",
        facecolor=_mix(GREEN, WHITE, 0.45),
        edgecolor=GREEN_EDGE,
        linewidth=0.72,
        zorder=5,
    )
    ax.add_patch(transformer)
    gid(transformer, "cg_transformer_frame")
    text(ax, 0.630, 0.675, "Transformer Block ×2", "cg_transformer_title", size=6.5, weight="bold")
    rounded_box(ax, 0.555, 0.545, 0.038, 0.060, "LN", "cg_ln1", face=WHITE, edge=MUTED, size=5.8, weight="bold")
    rounded_box(
        ax,
        0.608,
        0.530,
        0.064,
        0.090,
        "8-head\nMHSA",
        "cg_mhsa",
        face=SOFT_BLUE,
        edge=BLUE_EDGE,
        size=5.8,
        weight="bold",
    )
    operator(ax, 0.696, 0.575, "+", "cg_attn_add")
    arrow(ax, (0.594, 0.575), (0.606, 0.575), "cg_ln1_to_mhsa", width=0.48)
    arrow(ax, (0.674, 0.575), (0.682, 0.575), "cg_mhsa_to_add", width=0.48)
    rounded_box(ax, 0.555, 0.405, 0.038, 0.060, "LN", "cg_ln2", face=WHITE, edge=MUTED, size=5.8, weight="bold")
    rounded_box(
        ax, 0.608, 0.390, 0.064, 0.090, "MLP\n(GELU)", "cg_mlp", face=SOFT_BLUE, edge=BLUE_EDGE, size=5.8, weight="bold"
    )
    operator(ax, 0.696, 0.435, "+", "cg_mlp_add")
    arrow(ax, (0.594, 0.435), (0.606, 0.435), "cg_ln2_to_mlp", width=0.48)
    arrow(ax, (0.674, 0.435), (0.682, 0.435), "cg_mlp_to_add", width=0.48)
    line(ax, [(0.548, 0.510), (0.548, 0.630), (0.696, 0.630), (0.696, 0.589)], "cg_attn_residual", width=0.48)
    line(ax, [(0.548, 0.510), (0.548, 0.490), (0.696, 0.490), (0.696, 0.449)], "cg_mlp_residual", width=0.48)

    rounded_box(
        ax, 0.735, 0.465, 0.064, 0.090, "Split by\nModality", "cg_split", face=WHITE, edge=MUTED, size=5.2, radius=0.007
    )
    arrow(ax, (0.726, 0.510), (0.733, 0.510), "cg_transformer_to_split", width=0.55)
    out_token_x = 0.808
    for row, (label, key, face, edge) in enumerate(MODALITIES):
        yy = row_ys[row]
        line(ax, [(0.799, 0.510), (0.803, 0.510), (0.803, yy)], f"cg_split_{key}_route", width=0.45)
        arrow(ax, (0.803, yy), (out_token_x - 0.002, yy), f"cg_split_to_{key}_tokens", width=0.45, scale=4.0)
        end = tokens(ax, out_token_x, yy, f"cg_{key}_tokens_out", face=face, edge=edge, count=4, cell=0.008, gap=0.002)
        rounded_box(
            ax,
            0.850,
            yy - 0.026,
            0.077,
            0.052,
            "Linear Unpatch\n+ Reshape",
            f"cg_{key}_unpatch",
            face=SOFT_LILAC,
            edge=PURPLE_EDGE,
            size=4.1,
            radius=0.005,
        )
        arrow(ax, (end + 0.001, yy), (0.849, yy), f"cg_{key}_tokens_to_unpatch", width=0.42, scale=4.0)
        operator(ax, 0.946, yy, "+", f"cg_{key}_add")
        arrow(ax, (0.927, yy), (0.933, yy), f"cg_{key}_reshape_to_add", width=0.42, scale=4.0)
        # Outputs sit just inside the page edge; use compact cuboids.
        arrow(ax, (0.959, yy), (0.964, yy), f"cg_{key}_add_to_output", width=0.42, scale=4.0)
        cuboid(
            ax,
            0.966,
            yy - 0.030,
            0.018,
            0.060,
            f"cg_{key}_output",
            face=_mix(face, WHITE, 0.15),
            edge=edge,
            depth=0.005,
            grid=(3, 3),
        )
        text(ax, 0.976, yy - 0.046, label, f"cg_{key}_output_label", size=4.5, weight="bold", va="top")
        text(
            ax,
            0.976,
            yy + 0.047,
            rf"$\widetilde{{X}}_{{{row + 1}}}^{{out}}$",
            f"cg_{key}_output_math",
            size=4.4,
            va="bottom",
        )
        rail_y = 0.205 + row * 0.008
        line(
            ax,
            [(0.100, yy - 0.038), (0.100, rail_y), (0.946, rail_y), (0.946, yy - 0.020)],
            f"cg_{key}_raw_residual",
            color=edge,
            width=0.45,
        )
        arrow(
            ax,
            (0.946, yy - 0.020),
            (0.946, yy - 0.013),
            f"cg_{key}_raw_residual_to_add",
            color=edge,
            width=0.45,
            scale=4.0,
        )

    # Bottom legend, matching the reference's single long key strip.
    frame = FancyBboxPatch(
        (0.060, 0.040),
        0.880,
        0.105,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor=WHITE,
        edgecolor=INK,
        linewidth=0.62,
        zorder=3,
    )
    ax.add_patch(frame)
    gid(frame, "cg_legend_frame")
    cuboid(ax, 0.078, 0.066, 0.025, 0.052, "cg_legend_tensor", face=SOFT_BLUE, edge=BLUE_EDGE, depth=0.006, grid=(3, 3))
    text(ax, 0.114, 0.092, "Feature tensor", "cg_legend_tensor_text", size=4.8, ha="left")
    tokens(ax, 0.230, 0.092, "cg_legend_tokens", face=BLUE, edge=BLUE_EDGE, count=4, cell=0.009, gap=0.003)
    text(ax, 0.284, 0.092, "Patch token", "cg_legend_tokens_text", size=4.8, ha="left")
    concat(ax, 0.407, 0.092, "cg_legend_concat", size=5.2)
    text(ax, 0.426, 0.092, "Concatenation", "cg_legend_concat_text", size=4.8, ha="left")
    operator(ax, 0.548, 0.092, "+", "cg_legend_add")
    text(ax, 0.567, 0.092, "Residual addition", "cg_legend_add_text", size=4.8, ha="left")
    rounded_box(ax, 0.690, 0.063, 0.042, 0.058, "LN", "cg_legend_ln", face=WHITE, edge=MUTED, size=5.2, weight="bold")
    text(ax, 0.742, 0.092, "Layer normalization", "cg_legend_ln_text", size=4.8, ha="left")
    rounded_box(
        ax,
        0.858,
        0.057,
        0.052,
        0.070,
        "8-head\nMHSA",
        "cg_legend_mhsa",
        face=SOFT_BLUE,
        edge=BLUE_EDGE,
        size=4.8,
        weight="bold",
    )
    return fig


def draw_fdfm(spec: ArchitectureSpec) -> Figure:
    fig, ax = canvas(101.0)
    text(ax, 0.5, 0.955, "Frequency-decoupled Fusion Module (FDFM)", "fdfm_title", size=11.0, weight="bold")
    # Top semantic-gate branch.
    text(ax, 0.083, 0.760, "Deep Semantic\nFeature $F^i$", "fdfm_deep_label", size=7.4, weight="bold")
    cuboid(ax, 0.135, 0.720, 0.048, 0.090, "fdfm_deep", face=BLUE, edge=BLUE_EDGE, depth=0.012, grid=(4, 4))
    arrow(ax, (0.196, 0.765), (0.222, 0.765), "fdfm_deep_to_lp", width=0.72)
    rounded_box(
        ax,
        0.225,
        0.705,
        0.135,
        0.120,
        "Low-pass $A_3$\nReplicate Pad +\nAvgPool 3×3×3, $s$=1",
        "fdfm_deep_lp",
        face=YELLOW,
        edge=YELLOW_EDGE,
        size=6.4,
        radius=0.010,
    )
    text(ax, 0.386, 0.790, r"$F^i_{low}$", "fdfm_deep_low_label", size=7.4, weight="bold")
    arrow(ax, (0.362, 0.765), (0.414, 0.765), "fdfm_lp_to_conv", width=0.72)
    rounded_box(
        ax,
        0.417,
        0.715,
        0.145,
        0.100,
        r"Conv 3×3×3, $C_i \rightarrow C_j$",
        "fdfm_semantic_conv",
        face=PEACH,
        edge=PEACH_EDGE,
        size=6.5,
        radius=0.009,
    )
    arrow(ax, (0.564, 0.765), (0.592, 0.765), "fdfm_conv_to_resize", width=0.70)
    rounded_box(
        ax,
        0.595,
        0.718,
        0.128,
        0.094,
        "Trilinear Upsample\nto $F^j$ size",
        "fdfm_resize",
        face=_mix(GREEN, WHITE, 0.32),
        edge=GREEN_EDGE,
        size=6.4,
        radius=0.009,
    )
    arrow(ax, (0.725, 0.765), (0.745, 0.765), "fdfm_resize_to_tanh", width=0.70)
    rounded_box(
        ax,
        0.748,
        0.728,
        0.060,
        0.074,
        "tanh",
        "fdfm_tanh",
        face=_mix(GREEN, WHITE, 0.30),
        edge=GREEN_EDGE,
        size=7.0,
        weight="bold",
        radius=0.009,
    )
    arrow(ax, (0.810, 0.765), (0.830, 0.765), "fdfm_tanh_to_gate", width=0.70)
    cuboid(ax, 0.835, 0.720, 0.050, 0.090, "fdfm_gate", face=GREEN, edge=GREEN_EDGE, depth=0.012, grid=(4, 4))
    text(ax, 0.915, 0.765, r"$S_{i\to j}$", "fdfm_gate_label", size=8.0, weight="bold")

    # Bottom detail branch.
    text(
        ax,
        0.066,
        0.540,
        "Shallow\nDetail\nFeature $F^j$",
        "fdfm_shallow_label",
        size=5.8,
        weight="bold",
        ha="right",
    )
    cuboid(ax, 0.070, 0.465, 0.085, 0.150, "fdfm_shallow", face=BLUE, edge=BLUE_EDGE, depth=0.014, grid=(5, 5))
    arrow(ax, (0.169, 0.540), (0.222, 0.540), "fdfm_shallow_to_lp", width=0.72)
    rounded_box(
        ax,
        0.225,
        0.480,
        0.135,
        0.120,
        "Low-pass $A_3$\nReplicate Pad +\nAvgPool 3×3×3, $s$=1",
        "fdfm_shallow_lp",
        face=YELLOW,
        edge=YELLOW_EDGE,
        size=6.4,
        radius=0.010,
    )
    text(ax, 0.390, 0.570, r"$F^j_{low}$", "fdfm_shallow_low_label", size=7.4, weight="bold")
    operator(ax, 0.462, 0.540, "−", "fdfm_subtract")
    arrow(ax, (0.362, 0.540), (0.448, 0.540), "fdfm_shallow_lp_to_subtract", width=0.72)
    # Original shallow feature also enters the subtraction from above.
    line(ax, [(0.155, 0.605), (0.462, 0.605), (0.462, 0.554)], "fdfm_raw_to_subtract", width=0.62)
    arrow(ax, (0.475, 0.540), (0.548, 0.540), "fdfm_subtract_to_high", color=HIGH_EDGE, width=0.80)
    cuboid(ax, 0.555, 0.490, 0.070, 0.100, "fdfm_high", face=PURPLE, edge=PURPLE_EDGE, depth=0.012, grid=(4, 4))
    text(ax, 0.592, 0.452, r"$F^j_{high}=F^j-F^j_{low}$", "fdfm_high_formula", size=7.0, weight="bold", va="top")
    operator(ax, 0.755, 0.540, r"$\odot$", "fdfm_multiply", edge=INK)
    arrow(ax, (0.638, 0.540), (0.741, 0.540), "fdfm_high_to_multiply", width=0.72)
    arrow(ax, (0.778, 0.728), (0.755, 0.554), "fdfm_gate_to_multiply", width=0.72)
    operator(ax, 0.835, 0.540, "+", "fdfm_add", edge=INK)
    arrow(ax, (0.768, 0.540), (0.821, 0.540), "fdfm_product_to_add", width=0.72)
    line(
        ax,
        [(0.155, 0.465), (0.155, 0.395), (0.835, 0.395), (0.835, 0.526)],
        "fdfm_residual_path",
        color=HIGH_EDGE,
        width=0.88,
    )
    arrow(ax, (0.848, 0.540), (0.887, 0.540), "fdfm_add_to_output", width=0.72)
    cuboid(ax, 0.892, 0.490, 0.060, 0.100, "fdfm_output", face=BLUE, edge=BLUE_EDGE, depth=0.012, grid=(4, 4))
    text(
        ax,
        0.920,
        0.445,
        r"$\widetilde{F}^j = F^j + F^j_{high}\odot S_{i\to j}$",
        "fdfm_output_formula",
        size=6.6,
        weight="bold",
        va="top",
    )

    # Deep-to-shallow mapping key and operation legend.
    guide = FancyBboxPatch(
        (0.055, 0.075),
        0.385,
        0.220,
        boxstyle="round,pad=0.003,rounding_size=0.020",
        facecolor=WHITE,
        edgecolor=INK,
        linewidth=0.66,
        linestyle=(0, (4, 2)),
        zorder=3,
    )
    ax.add_patch(guide)
    gid(guide, "fdfm_guidance_frame")
    text(ax, 0.247, 0.266, "Deep-to-shallow Guidance", "fdfm_guidance_title", size=7.3, weight="bold")
    mappings = (("D0", "D3"), ("D1", "D4"), ("D2", "D5"))
    for index, (source, target) in enumerate(mappings):
        xx = 0.095 + index * 0.115
        cuboid(
            ax, xx, 0.155, 0.022, 0.048, f"fdfm_guidance_{source}", face=BLUE, edge=BLUE_EDGE, depth=0.005, grid=(2, 2)
        )
        arrow(ax, (xx + 0.032, 0.179), (xx + 0.060, 0.179), f"fdfm_guidance_arrow_{index}", width=0.58)
        cuboid(
            ax,
            xx + 0.066,
            0.155,
            0.022,
            0.048,
            f"fdfm_guidance_{target}",
            face=BLUE,
            edge=BLUE_EDGE,
            depth=0.005,
            grid=(2, 2),
        )
        text(ax, xx + 0.011, 0.128, source, f"fdfm_guidance_{source}_label", size=6.0, weight="bold")
        text(ax, xx + 0.077, 0.128, target, f"fdfm_guidance_{target}_label", size=6.0, weight="bold")
        text(ax, xx + 0.044, 0.095, f"({source}→{target})", f"fdfm_guidance_mapping_{index}", size=5.1)

    legend = FancyBboxPatch(
        (0.475, 0.075),
        0.475,
        0.220,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        facecolor=WHITE,
        edgecolor=INK,
        linewidth=0.66,
        zorder=3,
    )
    ax.add_patch(legend)
    gid(legend, "fdfm_legend_frame")
    rounded_box(ax, 0.500, 0.217, 0.035, 0.040, "", "fdfm_legend_low", face=YELLOW, edge=YELLOW_EDGE, radius=0.005)
    text(ax, 0.548, 0.237, "Low-pass filtering", "fdfm_legend_low_text", size=5.5, ha="left")
    rounded_box(ax, 0.500, 0.157, 0.035, 0.040, "", "fdfm_legend_high", face=PURPLE, edge=PURPLE_EDGE, radius=0.005)
    text(ax, 0.548, 0.177, "High-frequency residual", "fdfm_legend_high_text", size=5.5, ha="left")
    rounded_box(ax, 0.500, 0.097, 0.035, 0.040, "", "fdfm_legend_up", face=GREEN, edge=GREEN_EDGE, radius=0.005)
    text(ax, 0.548, 0.117, "Trilinear upsampling", "fdfm_legend_up_text", size=5.5, ha="left")
    operator(ax, 0.740, 0.237, "−", "fdfm_legend_sub")
    text(ax, 0.760, 0.237, "Element-wise subtraction", "fdfm_legend_sub_text", size=5.5, ha="left")
    operator(ax, 0.740, 0.177, r"$\odot$", "fdfm_legend_mul")
    text(ax, 0.760, 0.177, "Element-wise multiplication", "fdfm_legend_mul_text", size=5.5, ha="left")
    operator(ax, 0.740, 0.117, "+", "fdfm_legend_add")
    text(ax, 0.760, 0.117, "Residual addition", "fdfm_legend_add_text", size=5.5, ha="left")
    return fig


def _flatten_rgb(path: Path, dpi: int) -> None:
    with Image.open(path) as source:
        if source.mode == "RGB":
            return
        background = Image.new("RGB", source.size, WHITE)
        if "A" in source.getbands():
            background.paste(source, mask=source.getchannel("A"))
        else:
            background.paste(source.convert("RGB"))
        kwargs = {"dpi": (dpi, dpi)}
        if path.suffix.lower() in {".tif", ".tiff"}:
            kwargs["compression"] = "tiff_lzw"
        background.save(path, **kwargs)


def export(fig: Figure, output_dir: Path, stem: str, *, title: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{stem}.{suffix}" for suffix in ("svg", "pdf", "png", "tiff")]
    svg, pdf, png, tiff = paths
    metadata = {
        "Title": title,
        "Description": "Style-faithful code-grounded editable vector reconstruction of DG-CMFNet",
        "Creator": "Python / Matplotlib",
    }
    fig.savefig(svg, format="svg", metadata=metadata)
    # dpi controls only the independent MRI/mask image layers in an otherwise
    # vector PDF.  600 avoids the 100 ppi thumbnail problem in the prior set.
    fig.savefig(
        pdf,
        format="pdf",
        dpi=600,
        metadata={"Title": title, "Subject": metadata["Description"], "Creator": metadata["Creator"]},
    )
    fig.savefig(png, format="png", dpi=PNG_DPI)
    fig.savefig(tiff, format="tiff", dpi=TIFF_DPI, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    _flatten_rgb(png, PNG_DPI)
    _flatten_rgb(tiff, TIFF_DPI)
    return paths


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=repo_root / "configs/model.dgcmfnet_V2.toml")
    parser.add_argument(
        "--asset", type=Path, default=repo_root / "Paper/figures/assets/dgcmfnet_architecture_mri_slices.npz"
    )
    parser.add_argument(
        "--uncertainty-asset",
        type=Path,
        default=(
            repo_root
            / "runs/brats2020_uncertainty_case050_case044_mc20_20260729"
            / "slices/BraTS20_Training_050_z062.npz"
        ),
        help="Measured MC-dropout slice containing the DG-CMFNet uncertainty maps.",
    )
    parser.add_argument("--output-dir", type=Path, default=repo_root / "Paper/figures/dgcmfnet_faithful_vector_v3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure()
    spec = load_architecture_spec(args.config)
    with np.load(args.asset) as loaded:
        assets = {name: loaded[name].copy() for name in loaded.files}
    with np.load(args.uncertainty_asset) as loaded:
        assets["epistemic_uncertainty"] = loaded["ours__epistemic_uncertainty"].copy()
        assets["aleatoric_uncertainty"] = loaded["ours__aleatoric_uncertainty"].copy()
    figures: Sequence[tuple[str, str, Figure]] = (
        ("01_dgcmfnet_overall", "DG-CMFNet", draw_overall(spec, assets)),
        ("02_fg_gim", "Fine-grained Graph Interaction Module (FG-GIM)", draw_fg_gim(spec)),
        ("03_cg_gfm", "Coarse-grained Global Fusion Module (CG-GFM)", draw_cg_gfm(spec)),
        ("04_fdfm", "Frequency-decoupled Fusion Module (FDFM)", draw_fdfm(spec)),
    )
    for stem, title, figure in figures:
        for path in export(figure, args.output_dir, stem, title=title):
            print(path)


if __name__ == "__main__":
    main()
