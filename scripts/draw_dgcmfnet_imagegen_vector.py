#!/usr/bin/env python3
"""Draw editable vector DG-CMFNet overview figures.

The legacy variant faithfully redraws the earlier AI draft. The ``nature-v1``
and ``nature-v2`` variants follow the current ``dgcmfnet_V2`` configuration and
implementation, keep labels as live text, and assign semantic IDs to all
architecture components. MRI and segmentation thumbnails remain independent
raster layers; all surrounding artwork is vector. ``nature-v2`` shortens the
dense implementation annotations for cleaner journal-size reading.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from dgcmfnet_nature_vector_contract import (
    FIGURE_WIDTH_MM as NATURE_FIGURE_WIDTH_MM,
    MODALITY_COLORS as NATURE_MODALITY_COLORS,
    NATURE_COLORS,
    OVERALL_HEIGHT_MM as NATURE_OVERALL_HEIGHT_MM,
    PNG_DPI as NATURE_PNG_DPI,
    TIFF_DPI as NATURE_TIFF_DPI,
    ArchitectureSpec,
    load_architecture_spec,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 183.0
FIGURE_HEIGHT_MM = 122.0
ORIGINAL_WIDTH_PX = 1536
ORIGINAL_HEIGHT_PX = 1024

COLORS = {
    "ink": "#111418",
    "muted": "#46505A",
    "blue": "#AFC8F0",
    "blue_light": "#E7EFFC",
    "blue_dark": "#506D9E",
    "blue_edge": "#263F67",
    "green": "#C9EBAC",
    "green_edge": "#5C952C",
    "orange": "#FFE2A2",
    "orange_edge": "#C98A0A",
    "red": "#FF5A50",
    "red_pale": "#FFF5F3",
    "up": "#FFA55C",
    "train_bg": "#EEF6E6",
    "infer_bg": "#ECF2FE",
    "train_ink": "#17652A",
    "infer_ink": "#173F8A",
    "outline": "#161616",
    "white": "#FFFFFF",
}

MODALITIES = (
    ("T1", "t1"),
    ("T1ce", "t1ce"),
    ("T2", "t2"),
    ("FLAIR", "flair"),
)


def configure_matplotlib() -> None:
    # Required by nature-figure: retain SVG text nodes and editable PDF fonts.
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["image.composite_image"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["font.size"] = 8.0


def add_gid(artist, gid: str):
    artist.set_gid(gid)
    return artist


def add_text(
    ax: Axes,
    x: float,
    y: float,
    value: str,
    *,
    gid: str,
    fontsize: float = 8.0,
    weight: str = "normal",
    color: str = COLORS["ink"],
    ha: str = "center",
    va: str = "center",
    zorder: float = 30,
    linespacing: float = 1.1,
):
    return add_gid(
        ax.text(
            x,
            y,
            value,
            fontsize=fontsize,
            fontweight=weight,
            color=color,
            ha=ha,
            va=va,
            zorder=zorder,
            linespacing=linespacing,
        ),
        gid,
    )


def rounded_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    gid: str,
    face: str,
    edge: str,
    linewidth: float = 0.9,
    radius: float = 0.006,
    zorder: float = 12,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.002,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return add_gid(patch, gid)


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    gid: str,
    color: str = COLORS["outline"],
    linewidth: float = 1.05,
    mutation_scale: float = 8.0,
    zorder: float = 10,
    connectionstyle: str = "arc3",
    arrowstyle: str = "-|>",
):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=arrowstyle,
        mutation_scale=mutation_scale,
        color=color,
        linewidth=linewidth,
        connectionstyle=connectionstyle,
        capstyle="round",
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return add_gid(patch, gid)


def polyline_arrow(
    ax: Axes,
    points: Iterable[tuple[float, float]],
    *,
    gid: str,
    color: str = COLORS["outline"],
    linewidth: float = 1.0,
    mutation_scale: float = 8.0,
    zorder: float = 9,
):
    pts = list(points)
    for index, (p0, p1) in enumerate(zip(pts[:-2], pts[1:-1])):
        line = ax.plot(
            [p0[0], p1[0]],
            [p0[1], p1[1]],
            color=color,
            linewidth=linewidth,
            solid_capstyle="round",
            zorder=zorder,
        )[0]
        add_gid(line, f"{gid}_segment_{index + 1}")
    return arrow(
        ax,
        pts[-2],
        pts[-1],
        gid=f"{gid}_arrowhead",
        color=color,
        linewidth=linewidth,
        mutation_scale=mutation_scale,
        zorder=zorder,
    )


def cuboid(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    gid: str,
    face: str = COLORS["blue"],
    edge: str = COLORS["blue_edge"],
    depth: float = 0.010,
    linewidth: float = 0.8,
    zorder: float = 12,
) -> tuple[float, float]:
    dx = depth
    dy = depth * 0.70
    top = Polygon(
        [(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        closed=True,
        facecolor=COLORS["blue_light"],
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder,
    )
    side = Polygon(
        [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        closed=True,
        facecolor=COLORS["blue_dark"],
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder + 0.1,
    )
    front = Rectangle(
        (x, y),
        w,
        h,
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder + 0.2,
    )
    for patch, suffix in ((top, "top"), (side, "side"), (front, "front")):
        ax.add_patch(patch)
        add_gid(patch, f"{gid}_{suffix}")
    return x + w + dx, y + h / 2


def encoder_stack(
    ax: Axes,
    x: float,
    center_y: float,
    *,
    gid: str,
    scale: float = 1.0,
) -> tuple[float, float]:
    h = 0.068 * scale
    w = 0.012 * scale
    gap = 0.009 * scale
    y = center_y - h / 2
    palette = ("#526F9B", "#7697CF", "#B3C9EF", "#E4ECFB")
    for index in reversed(range(4)):
        cuboid(
            ax,
            x + index * gap,
            y + index * 0.0017,
            w,
            h,
            gid=f"{gid}_modality_{index + 1}",
            face=palette[index],
            edge=COLORS["blue_edge"],
            depth=0.006,
            linewidth=0.65,
            zorder=12 + (4 - index) * 0.2,
        )
    return x + 3 * gap + w + 0.006, center_y


def concat_node(ax: Axes, x: float, y: float, *, gid: str, radius: float = 0.014) -> None:
    patch = Circle(
        (x, y),
        radius,
        facecolor="white",
        edgecolor=COLORS["outline"],
        linewidth=1.0,
        zorder=16,
    )
    ax.add_patch(patch)
    add_gid(patch, f"{gid}_circle")
    add_text(ax, x, y, "C", gid=f"{gid}_label", fontsize=8.5, zorder=17)


def module_box(
    ax: Axes,
    x: float,
    center_y: float,
    w: float,
    h: float,
    label: str,
    *,
    gid: str,
    face: str,
    edge: str,
    fontsize: float = 8.0,
) -> tuple[float, float]:
    rounded_box(
        ax,
        x,
        center_y - h / 2,
        w,
        h,
        gid=f"{gid}_box",
        face=face,
        edge=edge,
        linewidth=0.9,
        radius=0.005,
        zorder=14,
    )
    add_text(
        ax,
        x + w / 2,
        center_y,
        label,
        gid=f"{gid}_label",
        fontsize=fontsize,
        weight="bold",
        zorder=15,
    )
    return x + w, center_y


def draw_input_images(ax: Axes, assets: dict[str, np.ndarray]) -> None:
    ys = (0.825, 0.705, 0.585, 0.465)
    x0, x1 = 0.035, 0.084
    half_h = 0.043
    for (label, key), y in zip(MODALITIES, ys):
        add_text(
            ax,
            0.004,
            y,
            label,
            gid=f"input_{key}_label",
            fontsize=8.7 if key != "flair" else 7.8,
            weight="bold",
            ha="left",
        )
        frame = Rectangle(
            (x0 - 0.003, y - half_h - 0.003),
            (x1 - x0) + 0.006,
            2 * half_h + 0.006,
            facecolor="#080808",
            edgecolor=COLORS["outline"],
            linewidth=0.65,
            zorder=7,
        )
        ax.add_patch(frame)
        add_gid(frame, f"input_{key}_frame")
        image = ax.imshow(
            assets[key],
            cmap="gray",
            vmin=0,
            vmax=1,
            extent=(x0, x1, y - half_h, y + half_h),
            interpolation="bilinear",
            zorder=8,
            aspect="auto",
        )
        add_gid(image, f"input_{key}_image")

    # Shared encoder bracket and callout.
    line = ax.plot([0.093, 0.104, 0.104, 0.112], [0.825, 0.825, 0.465, 0.465], color="black", lw=1.15, zorder=9)[0]
    add_gid(line, "weight_shared_encoder_bracket")
    add_text(
        ax,
        0.139,
        0.635,
        "Weight-shared\n3D encoder",
        gid="weight_shared_encoder_label",
        fontsize=7.5,
        weight="bold",
        linespacing=1.15,
    )
    arrow(
        ax,
        (0.188, 0.635),
        (0.205, 0.635),
        gid="input_to_encoder_arrow",
        linewidth=1.25,
        mutation_scale=9.5,
    )


def draw_encoder(ax: Axes) -> dict[str, tuple[float, float]]:
    ys = (0.835, 0.715, 0.595, 0.475, 0.355, 0.235)
    endpoints: dict[str, tuple[float, float]] = {}
    for index, y in enumerate(ys, start=1):
        scale = 1.0 - (index - 1) * 0.028
        end = encoder_stack(ax, 0.213, y, gid=f"encoder_L{index}", scale=scale)
        endpoints[f"L{index}"] = end
        add_text(
            ax,
            0.197,
            y,
            f"L{index}",
            gid=f"encoder_L{index}_label",
            fontsize=9.2,
            weight="bold",
            ha="right",
        )
        if index < 6:
            arrow(
                ax,
                (0.239, y - 0.043),
                (0.239, ys[index] + 0.043),
                gid=f"encoder_downsample_L{index}_to_L{index + 1}",
                linewidth=1.05,
                mutation_scale=8.0,
            )
    return endpoints


def draw_skip_paths(ax: Axes, encoder_endpoints: dict[str, tuple[float, float]]) -> None:
    ys = (0.835, 0.715, 0.595, 0.475, 0.355)
    decoder_left = (0.648, 0.648, 0.648, 0.648, 0.648)
    concat_x = (0.493, 0.493, 0.493, 0.493, 0.493)
    for index, (y, target_x, cx) in enumerate(zip(ys, decoder_left, concat_x), start=1):
        start_x = encoder_endpoints[f"L{index}"][0] + 0.004
        if index >= 3:
            module_end, _ = module_box(
                ax,
                0.319,
                y,
                0.064,
                0.044,
                "FG-GIM",
                gid=f"fg_gim_L{index}",
                face=COLORS["green"],
                edge=COLORS["green_edge"],
                fontsize=8.0,
            )
            arrow(
                ax,
                (start_x, y),
                (0.315, y),
                gid=f"encoder_L{index}_to_fg_gim",
                linewidth=1.0,
                mutation_scale=7.5,
            )
            start_x = module_end + 0.004

        arrow(
            ax,
            (start_x, y),
            (cx - 0.016, y),
            gid=f"skip_L{index}_to_concat",
            linewidth=1.0,
            mutation_scale=7.5,
        )
        concat_node(ax, cx, y, gid=f"concat_L{index}")
        arrow(
            ax,
            (cx + 0.015, y),
            (target_x - 0.004, y),
            gid=f"concat_L{index}_to_D{6 - index}",
            linewidth=1.0,
            mutation_scale=7.5,
        )

    # Bidirectional-looking refinement cues in the AI draft are retained as
    # independent edit handles without changing the feed-forward topology.
    for index, y in zip((3, 4, 5), ys[2:]):
        arrow(
            ax,
            (0.314, y + 0.010),
            (encoder_endpoints[f"L{index}"][0] + 0.006, y + 0.010),
            gid=f"fg_gim_L{index}_residual_return",
            color=COLORS["outline"],
            linewidth=0.8,
            mutation_scale=6.5,
        )


def draw_decoder(ax: Axes) -> None:
    ys = (0.295, 0.415, 0.535, 0.655, 0.775)
    labels = ("D1", "D2", "D3", "D4", "D5")
    heights = (0.069, 0.067, 0.065, 0.063, 0.061)
    for label, y, h in zip(labels, ys, heights):
        add_text(
            ax,
            0.630,
            y + h / 2 + 0.017,
            label,
            gid=f"decoder_{label}_label",
            fontsize=9.0,
            weight="bold",
        )
        cuboid(
            ax,
            0.649,
            y - h / 2,
            0.047,
            h,
            gid=f"decoder_{label}",
            face=COLORS["blue"],
            edge=COLORS["blue_edge"],
            depth=0.010,
            linewidth=0.8,
        )

    # D0 bottleneck after CG-GFM.
    cuboid(
        ax,
        0.493,
        0.205,
        0.042,
        0.061,
        gid="decoder_D0",
        face=COLORS["blue"],
        edge=COLORS["blue_edge"],
        depth=0.010,
        linewidth=0.8,
    )
    add_text(ax, 0.485, 0.276, "D0", gid="decoder_D0_label", fontsize=9.0, weight="bold")
    polyline_arrow(
        ax,
        [(0.545, 0.235), (0.625, 0.235), (0.625, 0.295), (0.645, 0.295)],
        gid="decoder_D0_to_D1",
        color=COLORS["up"],
        linewidth=1.6,
        mutation_scale=9.5,
        zorder=11,
    )

    for index in range(len(ys) - 1):
        arrow(
            ax,
            (0.672, ys[index] + heights[index] / 2 + 0.004),
            (0.672, ys[index + 1] - heights[index + 1] / 2 - 0.005),
            gid=f"decoder_upsample_D{index + 1}_to_D{index + 2}",
            color=COLORS["up"],
            linewidth=1.6,
            mutation_scale=9.5,
            zorder=11,
        )

    # FDFM callouts are attached to D3-D5 as in the AI-generated draft.
    for d_index, y in zip((3, 4, 5), ys[2:]):
        module_box(
            ax,
            0.718,
            y,
            0.052,
            0.032,
            "FDFM",
            gid=f"fdfm_D{d_index}",
            face=COLORS["red_pale"],
            edge=COLORS["red"],
            fontsize=7.6,
        )
        arrow(
            ax,
            (0.718, y),
            (0.706, y),
            gid=f"fdfm_D{d_index}_pointer",
            color=COLORS["red"],
            linewidth=0.9,
            mutation_scale=7.0,
            zorder=14,
        )


def draw_bottleneck(ax: Axes, encoder_endpoints: dict[str, tuple[float, float]]) -> None:
    y = 0.235
    arrow(
        ax,
        (encoder_endpoints["L6"][0] + 0.004, y),
        (0.315, y),
        gid="encoder_L6_to_cg_gfm",
        linewidth=1.0,
        mutation_scale=7.5,
    )
    module_box(
        ax,
        0.319,
        y,
        0.064,
        0.044,
        "CG-GFM",
        gid="cg_gfm_L6",
        face=COLORS["orange"],
        edge=COLORS["orange_edge"],
        fontsize=8.0,
    )
    arrow(
        ax,
        (0.387, y),
        (0.463, y),
        gid="cg_gfm_to_concat_D0",
        linewidth=1.0,
        mutation_scale=7.5,
    )
    concat_node(ax, 0.477, y, gid="concat_L6")


def segmentation_rgba(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.uint8)
    rgba = np.zeros((*labels.shape, 4), dtype=np.float32)
    rgba[..., 3] = np.where(labels > 0, 1.0, 0.0)
    palette = {
        1: (0.05, 0.24, 0.95, 1.0),
        2: (0.10, 0.88, 0.16, 1.0),
        3: (0.97, 0.15, 0.10, 1.0),
        4: (1.00, 0.90, 0.04, 1.0),
    }
    for value, color in palette.items():
        rgba[labels == value] = color
    return rgba


def draw_output_chain(ax: Axes, assets: dict[str, np.ndarray]) -> None:
    y = 0.835
    arrow(ax, (0.707, y), (0.756, y), gid="decoder_D5_to_output_conv", linewidth=1.15, mutation_scale=8.5)
    module_box(
        ax,
        0.759,
        y,
        0.078,
        0.045,
        "1×1×1 Conv",
        gid="output_conv",
        face="white",
        edge=COLORS["outline"],
        fontsize=8.0,
    )
    arrow(ax, (0.841, y), (0.855, y), gid="output_conv_to_softmax", linewidth=1.15, mutation_scale=8.5)
    module_box(
        ax,
        0.858,
        y,
        0.064,
        0.045,
        "Softmax",
        gid="output_softmax",
        face="white",
        edge=COLORS["outline"],
        fontsize=8.0,
    )
    arrow(ax, (0.926, y), (0.938, y), gid="softmax_to_segmentation", linewidth=1.15, mutation_scale=8.5)

    frame = FancyBboxPatch(
        (0.941, 0.794),
        0.052,
        0.082,
        boxstyle="round,pad=0.001,rounding_size=0.003",
        facecolor="black",
        edgecolor=COLORS["outline"],
        linewidth=0.75,
        zorder=9,
    )
    ax.add_patch(frame)
    add_gid(frame, "segmentation_output_frame")
    prediction = segmentation_rgba(assets["prediction"])
    image = ax.imshow(
        prediction,
        extent=(0.945, 0.989, 0.800, 0.870),
        interpolation="nearest",
        zorder=10,
        aspect="auto",
    )
    add_gid(image, "segmentation_output_image")
    add_text(
        ax,
        0.991,
        0.775,
        "Segmentation",
        gid="segmentation_output_label",
        fontsize=7.4,
        weight="bold",
        ha="right",
    )


def draw_mapping_box(ax: Axes) -> None:
    rounded_box(
        ax,
        0.795,
        0.447,
        0.145,
        0.150,
        gid="fdfm_mapping_box",
        face="white",
        edge=COLORS["red"],
        linewidth=0.85,
        radius=0.008,
        zorder=11,
    )
    add_text(
        ax,
        0.8675,
        0.569,
        "FDFM stage mapping",
        gid="fdfm_mapping_title",
        fontsize=7.5,
        weight="bold",
        color=COLORS["red"],
    )
    for index, label in enumerate(("D0 → D3", "D1 → D4", "D2 → D5")):
        add_text(
            ax,
            0.8675,
            0.535 - index * 0.035,
            label,
            gid=f"fdfm_mapping_{index + 1}",
            fontsize=8.6,
            weight="bold",
        )


def draw_training_inference_strip(ax: Axes) -> None:
    frame = FancyBboxPatch(
        (0.022, 0.115),
        0.956,
        0.075,
        boxstyle="round,pad=0.003,rounding_size=0.006",
        facecolor="white",
        edgecolor=COLORS["outline"],
        linewidth=0.9,
        linestyle=(0, (4, 2)),
        zorder=8,
    )
    ax.add_patch(frame)
    add_gid(frame, "training_inference_outer_frame")

    rounded_box(
        ax,
        0.030,
        0.128,
        0.370,
        0.047,
        gid="training_strip_background",
        face=COLORS["train_bg"],
        edge="none",
        linewidth=0.0,
        radius=0.008,
        zorder=9,
    )
    rounded_box(
        ax,
        0.418,
        0.128,
        0.550,
        0.047,
        gid="inference_strip_background",
        face=COLORS["infer_bg"],
        edge="none",
        linewidth=0.0,
        radius=0.008,
        zorder=9,
    )
    add_text(
        ax,
        0.060,
        0.1515,
        "Training:",
        gid="training_strip_heading",
        fontsize=8.8,
        weight="bold",
        color=COLORS["train_ink"],
        ha="left",
    )
    add_text(
        ax,
        0.137,
        0.1515,
        "UAHL = Dice + Focal + Entropy",
        gid="training_strip_body",
        fontsize=8.5,
        ha="left",
    )
    add_text(
        ax,
        0.448,
        0.1515,
        "Inference:",
        gid="inference_strip_heading",
        fontsize=8.8,
        weight="bold",
        color=COLORS["infer_ink"],
        ha="left",
    )
    add_text(
        ax,
        0.557,
        0.1515,
        "MC dropout → Mean segmentation + Predictive variance + Expected entropy",
        gid="inference_strip_body",
        fontsize=6.7,
        ha="left",
    )


def draw_legend(ax: Axes) -> None:
    frame = FancyBboxPatch(
        (0.022, 0.026),
        0.956,
        0.065,
        boxstyle="round,pad=0.003,rounding_size=0.006",
        facecolor="white",
        edgecolor=COLORS["outline"],
        linewidth=0.9,
        zorder=8,
    )
    ax.add_patch(frame)
    add_gid(frame, "legend_outer_frame")

    cuboid(
        ax,
        0.039,
        0.042,
        0.008,
        0.031,
        gid="legend_conv_symbol",
        face=COLORS["blue"],
        edge=COLORS["blue_edge"],
        depth=0.005,
        linewidth=0.55,
        zorder=11,
    )
    add_text(ax, 0.054, 0.057, "Conv 3×3×3 + IN + LeakyReLU", gid="legend_conv_text", fontsize=5.9, ha="left")

    arrow(
        ax,
        (0.214, 0.073),
        (0.214, 0.041),
        gid="legend_downsample_symbol",
        linewidth=1.3,
        mutation_scale=8.5,
        zorder=12,
    )
    add_text(ax, 0.226, 0.057, "Downsample", gid="legend_downsample_text", fontsize=5.9, ha="left")

    arrow(
        ax,
        (0.316, 0.041),
        (0.316, 0.073),
        gid="legend_upsample_symbol",
        color=COLORS["up"],
        linewidth=1.6,
        mutation_scale=8.5,
        zorder=12,
    )
    add_text(ax, 0.328, 0.057, "Upsample", gid="legend_upsample_text", fontsize=5.9, ha="left")

    concat_node(ax, 0.407, 0.057, gid="legend_concat_symbol", radius=0.010)
    add_text(ax, 0.421, 0.057, "Modality concatenation", gid="legend_concat_text", fontsize=5.8, ha="left")

    module_box(
        ax,
        0.535,
        0.057,
        0.050,
        0.031,
        "FG-GIM",
        gid="legend_fg_gim",
        face=COLORS["green"],
        edge=COLORS["green_edge"],
        fontsize=5.8,
    )
    add_text(ax, 0.591, 0.057, "Fine-grained\ngraph interaction", gid="legend_fg_gim_text", fontsize=5.4, ha="left")

    module_box(
        ax,
        0.690,
        0.057,
        0.052,
        0.031,
        "CG-GFM",
        gid="legend_cg_gfm",
        face=COLORS["orange"],
        edge=COLORS["orange_edge"],
        fontsize=5.8,
    )
    add_text(ax, 0.748, 0.057, "Coarse-grained\nglobal fusion", gid="legend_cg_gfm_text", fontsize=5.4, ha="left")

    module_box(
        ax,
        0.833,
        0.057,
        0.050,
        0.031,
        "FDFM",
        gid="legend_fdfm",
        face=COLORS["red_pale"],
        edge=COLORS["red"],
        fontsize=5.8,
    )
    add_text(ax, 0.889, 0.057, "Frequency-decoupled\nfusion", gid="legend_fdfm_text", fontsize=5.1, ha="left")


def build_figure(assets: dict[str, np.ndarray]) -> Figure:
    configure_matplotlib()
    fig = plt.figure(figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    add_text(
        ax,
        0.5,
        0.962,
        "(a) Overall DG-CMFNet",
        gid="figure_title",
        fontsize=15.0,
        weight="bold",
    )
    draw_input_images(ax, assets)
    encoder_endpoints = draw_encoder(ax)
    draw_skip_paths(ax, encoder_endpoints)
    draw_bottleneck(ax, encoder_endpoints)
    draw_decoder(ax)
    draw_output_chain(ax, assets)
    draw_mapping_box(ax)
    draw_training_inference_strip(ax)
    draw_legend(ax)
    return fig


def _lighten(color: str, amount: float) -> tuple[float, float, float]:
    rgb = np.asarray(mpl.colors.to_rgb(color))
    return tuple(rgb + (1.0 - rgb) * amount)


def nature_tensor(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    gid: str,
    face: str,
    depth: float = 0.005,
    linewidth: float = 0.55,
    zorder: float = 12,
) -> tuple[float, float]:
    """Draw a restrained pseudo-3D tensor with independently editable faces."""

    dx = depth
    dy = depth * 0.65
    edge = NATURE_COLORS["ink"]
    top = Polygon(
        [(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        closed=True,
        facecolor=_lighten(face, 0.62),
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder,
    )
    side = Polygon(
        [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        closed=True,
        facecolor=_lighten(face, 0.24),
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder + 0.1,
    )
    front = Rectangle(
        (x, y),
        w,
        h,
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder + 0.2,
    )
    for patch, suffix in ((top, "top"), (side, "side"), (front, "front")):
        ax.add_patch(patch)
        add_gid(patch, f"{gid}_{suffix}")
    return x + w + dx, y + h / 2


def _nature_line(
    ax: Axes,
    xs: Iterable[float],
    ys: Iterable[float],
    *,
    gid: str,
    color: str,
    linewidth: float = 0.65,
    linestyle: str = "-",
    zorder: float = 6,
):
    line = ax.plot(
        list(xs),
        list(ys),
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        solid_capstyle="round",
        zorder=zorder,
    )[0]
    return add_gid(line, gid)


def draw_nature_inputs(
    ax: Axes,
    assets: dict[str, np.ndarray],
    row_y: tuple[float, ...],
    first_stage_x: float,
) -> None:
    x0, x1 = 0.030, 0.070
    half_h = 0.025
    for ((label, key), color, y) in zip(MODALITIES, NATURE_MODALITY_COLORS, row_y):
        add_text(
            ax,
            0.008,
            y,
            label,
            gid=f"input_{key}_label",
            fontsize=6.1,
            weight="bold",
            ha="left",
        )
        frame = Rectangle(
            (x0 - 0.002, y - half_h - 0.002),
            (x1 - x0) + 0.004,
            2 * half_h + 0.004,
            facecolor="#080808",
            edgecolor=color,
            linewidth=0.7,
            zorder=8,
        )
        ax.add_patch(frame)
        add_gid(frame, f"input_{key}_frame")
        image = ax.imshow(
            assets[key],
            cmap="gray",
            vmin=0,
            vmax=1,
            extent=(x0, x1, y - half_h, y + half_h),
            interpolation="bilinear",
            zorder=9,
            aspect="auto",
        )
        add_gid(image, f"input_{key}_image")
        lane = _nature_line(
            ax,
            (x1 + 0.004, first_stage_x - 0.006),
            (y, y),
            gid=f"modality_lane_{key}",
            color=color,
            linewidth=1.05,
            zorder=7,
        )
        lane.set_solid_capstyle("round")
        arrow(
            ax,
            (first_stage_x - 0.015, y),
            (first_stage_x - 0.003, y),
            gid=f"input_{key}_to_encoder",
            color=color,
            linewidth=0.9,
            mutation_scale=6.0,
            zorder=8,
        )


def draw_nature_encoder(
    ax: Axes,
    spec: ArchitectureSpec,
) -> tuple[tuple[float, ...], tuple[float, ...], dict[tuple[str, str], tuple[float, float]]]:
    stage_x = (0.145, 0.255, 0.365, 0.475, 0.585, 0.695)
    row_y = (0.805, 0.735, 0.665, 0.595)
    tensor_w, tensor_h = 0.027, 0.035
    endpoints: dict[tuple[str, str], tuple[float, float]] = {}

    frame = FancyBboxPatch(
        (0.105, 0.545),
        0.650,
        0.330,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor="#FBFCFD",
        edgecolor=NATURE_COLORS["hairline"],
        linewidth=0.65,
        linestyle=(0, (3, 2)),
        zorder=0,
    )
    ax.add_patch(frame)
    add_gid(frame, "shared_encoder_frame")
    add_text(
        ax,
        0.430,
        0.858,
        "One weight-shared 3D encoder applied independently to four modalities",
        gid="shared_encoder_label",
        fontsize=5.6,
        weight="bold",
        color=NATURE_COLORS["encoder_edge"],
    )

    for level_index, (x, level, channels) in enumerate(
        zip(stage_x, spec.encoder_level_labels, spec.encoder_channels)
    ):
        add_text(
            ax,
            x + tensor_w / 2,
            0.890,
            f"{level}\n{channels} ch",
            gid=f"encoder_{level}_heading",
            fontsize=5.3,
            weight="bold",
            linespacing=1.05,
        )
        for (modality, key), color, y in zip(MODALITIES, NATURE_MODALITY_COLORS, row_y):
            nature_tensor(
                ax,
                x,
                y - tensor_h / 2,
                tensor_w,
                tensor_h,
                gid=f"encoder_{key}_{level}",
                face=color,
                depth=0.0045,
                linewidth=0.50,
            )
            endpoints[(key, level)] = (x + tensor_w + 0.0045, y)
            if level_index < len(stage_x) - 1:
                next_x = stage_x[level_index + 1]
                arrow(
                    ax,
                    (x + tensor_w + 0.007, y),
                    (next_x - 0.006, y),
                    gid=f"encoder_{key}_{level}_to_{spec.encoder_level_labels[level_index + 1]}",
                    color=color,
                    linewidth=0.72,
                    mutation_scale=5.1,
                    zorder=7,
                )
        if level_index < len(stage_x) - 1:
            add_text(
                ax,
                (x + tensor_w + stage_x[level_index + 1]) / 2,
                0.565,
                "↓2",
                gid=f"encoder_downsample_note_{level}",
                fontsize=4.5,
                color=NATURE_COLORS["muted"],
            )
    return stage_x, row_y, endpoints


def _draw_feature_collection_bus(
    ax: Axes,
    *,
    x: float,
    row_y: tuple[float, ...],
    level: str,
) -> float:
    bus_x = x + 0.044
    for (modality, key), color, y in zip(MODALITIES, NATURE_MODALITY_COLORS, row_y):
        _nature_line(
            ax,
            (x + 0.033, bus_x),
            (y, y),
            gid=f"collect_{key}_{level}",
            color=color,
            linewidth=0.55,
            zorder=5,
        )
    _nature_line(
        ax,
        (bus_x, bus_x),
        (row_y[-1], row_y[0]),
        gid=f"collect_bus_{level}",
        color=NATURE_COLORS["hairline"],
        linewidth=0.62,
        zorder=4,
    )
    return bus_x


def draw_nature_fusion_taps(
    ax: Axes,
    spec: ArchitectureSpec,
    stage_x: tuple[float, ...],
    row_y: tuple[float, ...],
) -> dict[str, tuple[float, float]]:
    concat_y = 0.300
    fg_center_y = 0.485
    fg_concat_y = 0.415
    fg_conv_center_y = 0.360
    fused: dict[str, tuple[float, float]] = {}
    fg_levels = set(spec.fg_gim_level_labels)

    add_text(
        ax,
        0.432,
        0.525,
        "Stored stage features are refined before same-level modality fusion; FG-GIM does not feed later encoder levels",
        gid="fg_stage_refinement_note",
        fontsize=4.8,
        color=NATURE_COLORS["muted"],
    )

    for level_index, (x, level, fused_channels) in enumerate(
        zip(stage_x, spec.encoder_level_labels, spec.fused_channels)
    ):
        bus_x = _draw_feature_collection_bus(ax, x=x, row_y=row_y, level=level)
        if level in fg_levels:
            module_box(
                ax,
                x - 0.021,
                fg_center_y,
                0.070,
                0.036,
                "FG-GIM",
                gid=f"fg_gim_{level}",
                face=NATURE_COLORS["fg_fill"],
                edge=NATURE_COLORS["fg"],
                fontsize=5.5,
            )
            arrow(
                ax,
                (bus_x, row_y[-1] - 0.004),
                (bus_x, fg_center_y + 0.022),
                gid=f"stored_{level}_to_fg_gim",
                color=NATURE_COLORS["fg"],
                linewidth=0.72,
                mutation_scale=5.4,
            )
            concat_node(ax, bus_x, fg_concat_y, gid=f"fg_aux_concat_{level}", radius=0.010)
            arrow(
                ax,
                (bus_x, fg_center_y - 0.020),
                (bus_x, fg_concat_y + 0.012),
                gid=f"fg_refined_{level}_to_aux_concat",
                color=NATURE_COLORS["fg"],
                linewidth=0.72,
                mutation_scale=5.1,
            )
            polyline_arrow(
                ax,
                [
                    (bus_x - 0.005, row_y[-1] - 0.004),
                    (bus_x - 0.034, row_y[-1] - 0.004),
                    (bus_x - 0.034, fg_concat_y),
                    (bus_x - 0.012, fg_concat_y),
                ],
                gid=f"fg_raw_{level}_to_aux_concat",
                color=NATURE_COLORS["hairline"],
                linewidth=0.58,
                mutation_scale=4.7,
                zorder=5,
            )
            module_box(
                ax,
                x - 0.033,
                fg_conv_center_y,
                0.094,
                0.038,
                "1³ Conv + BN + ReLU",
                gid=f"fg_aux_conv_{level}",
                face="white",
                edge=NATURE_COLORS["fg"],
                fontsize=4.6,
            )
            arrow(
                ax,
                (bus_x, fg_concat_y - 0.012),
                (bus_x, fg_conv_center_y + 0.022),
                gid=f"fg_aux_concat_{level}_to_conv",
                color=NATURE_COLORS["fg"],
                linewidth=0.70,
                mutation_scale=5.0,
            )
            arrow(
                ax,
                (bus_x, fg_conv_center_y - 0.022),
                (bus_x, concat_y + 0.014),
                gid=f"fg_aux_{level}_to_modality_concat",
                color=NATURE_COLORS["fg"],
                linewidth=0.75,
                mutation_scale=5.2,
            )
        elif level == "L6":
            module_box(
                ax,
                x - 0.025,
                fg_center_y,
                0.078,
                0.040,
                "CG-GFM",
                gid="cg_gfm_L6",
                face=NATURE_COLORS["cg_fill"],
                edge=NATURE_COLORS["cg"],
                fontsize=5.6,
            )
            arrow(
                ax,
                (bus_x, row_y[-1] - 0.004),
                (bus_x, fg_center_y + 0.024),
                gid="stored_L6_to_cg_gfm",
                color=NATURE_COLORS["cg"],
                linewidth=0.75,
                mutation_scale=5.4,
            )
            refined_y = 0.413
            for index, ((_, key), color) in enumerate(zip(MODALITIES, NATURE_MODALITY_COLORS)):
                rect = Rectangle(
                    (x - 0.020 + index * 0.020, refined_y - 0.009),
                    0.014,
                    0.018,
                    facecolor=color,
                    edgecolor=NATURE_COLORS["ink"],
                    linewidth=0.40,
                    zorder=13,
                )
                ax.add_patch(rect)
                add_gid(rect, f"cg_refined_{key}")
            arrow(
                ax,
                (bus_x, fg_center_y - 0.024),
                (bus_x, refined_y + 0.014),
                gid="cg_gfm_to_refined_modalities",
                color=NATURE_COLORS["cg"],
                linewidth=0.75,
                mutation_scale=5.2,
            )
            arrow(
                ax,
                (bus_x, refined_y - 0.014),
                (bus_x, concat_y + 0.014),
                gid="cg_refined_to_modality_concat_L6",
                color=NATURE_COLORS["cg"],
                linewidth=0.75,
                mutation_scale=5.2,
            )
        else:
            arrow(
                ax,
                (bus_x, row_y[-1] - 0.004),
                (bus_x, concat_y + 0.014),
                gid=f"stored_{level}_to_modality_concat",
                color=NATURE_COLORS["skip"],
                linewidth=0.68,
                mutation_scale=5.0,
            )

        concat_node(ax, bus_x, concat_y, gid=f"modality_concat_{level}", radius=0.011)
        add_text(
            ax,
            bus_x,
            concat_y - 0.023,
            f"{fused_channels} ch",
            gid=f"modality_concat_{level}_channels",
            fontsize=4.3,
            color=NATURE_COLORS["muted"],
        )
        fused[level] = (bus_x, concat_y)
    return fused


def draw_nature_decoder(
    ax: Axes,
    spec: ArchitectureSpec,
    fused: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    y = 0.205
    decoder_x = (0.739, 0.629, 0.519, 0.409, 0.299, 0.189)
    decoder_centers: dict[str, tuple[float, float]] = {}
    box_w, box_h = 0.048, 0.052

    for index, (label, x, channels) in enumerate(
        zip(spec.decoder_labels, decoder_x, spec.decoder_feature_channels)
    ):
        nature_tensor(
            ax,
            x - box_w / 2,
            y - box_h / 2,
            box_w,
            box_h,
            gid=f"decoder_{label}",
            face=NATURE_COLORS["decoder_fill"],
            depth=0.005,
            linewidth=0.62,
            zorder=14,
        )
        add_text(
            ax,
            x,
            y,
            label,
            gid=f"decoder_{label}_label",
            fontsize=6.2,
            weight="bold",
            color=NATURE_COLORS["decoder_edge"],
            zorder=18,
        )
        add_text(
            ax,
            x,
            y - 0.041,
            f"{channels} ch",
            gid=f"decoder_{label}_channels",
            fontsize=4.2,
            color=NATURE_COLORS["muted"],
        )
        decoder_centers[label] = (x, y)
        if index < len(decoder_x) - 1:
            arrow(
                ax,
                (x - box_w / 2 - 0.004, y),
                (decoder_x[index + 1] + box_w / 2 + 0.006, y),
                gid=f"decoder_{label}_to_D{index + 1}",
                color=NATURE_COLORS["decoder_edge"],
                linewidth=1.05,
                mutation_scale=6.2,
                zorder=10,
            )

    skip_map = (("L6", "D0"), ("L5", "D1"), ("L4", "D2"), ("L3", "D3"), ("L2", "D4"), ("L1", "D5"))
    for level, decoder_label in skip_map:
        sx, sy = fused[level]
        tx, ty = decoder_centers[decoder_label]
        arrow(
            ax,
            (sx, sy - 0.015),
            (tx, ty + box_h / 2 + 0.008),
            gid=f"skip_{level}_to_{decoder_label}",
            color=NATURE_COLORS["skip"] if level != "L6" else NATURE_COLORS["cg"],
            linewidth=0.78,
            mutation_scale=5.4,
            zorder=8,
        )
    return decoder_centers


def draw_nature_fdfm_routes(ax: Axes, decoder: dict[str, tuple[float, float]]) -> None:
    route_specs = (
        ("D0", "D3", 0.128, "fdfm_route_D0_D3"),
        ("D1", "D4", 0.092, "fdfm_route_D1_D4"),
        ("D2", "D5", 0.056, "fdfm_route_D2_D5"),
    )
    for source, target, route_y, gid in route_specs:
        sx, sy = decoder[source]
        tx, ty = decoder[target]
        polyline_arrow(
            ax,
            [
                (sx, sy - 0.032),
                (sx, route_y),
                (tx, route_y),
                (tx, ty - 0.032),
            ],
            gid=gid,
            color=NATURE_COLORS["fdfm"],
            linewidth=1.0,
            mutation_scale=5.8,
            zorder=7,
        )
        add_text(
            ax,
            (sx + tx) / 2,
            route_y + 0.012,
            f"{source}→{target}",
            gid=f"{gid}_label",
            fontsize=4.5,
            weight="bold",
            color=NATURE_COLORS["fdfm"],
        )
    add_text(
        ax,
        0.790,
        0.150,
        "FDFM guidance after fusion",
        gid="fdfm_route_note",
        fontsize=4.2,
        weight="bold",
        color=NATURE_COLORS["fdfm"],
        ha="left",
    )


def draw_nature_output(ax: Axes, spec: ArchitectureSpec, assets: dict[str, np.ndarray]) -> None:
    y = 0.205
    module_box(
        ax,
        0.076,
        y,
        0.062,
        0.046,
        "1×1×1 Conv",
        gid="output_logits_conv",
        face="white",
        edge=NATURE_COLORS["ink"],
        fontsize=5.2,
    )
    add_text(
        ax,
        0.107,
        y - 0.036,
        f"{spec.num_classes}-class logits",
        gid="output_logits_label",
        fontsize=4.5,
        weight="bold",
    )
    arrow(
        ax,
        (0.163, y),
        (0.141, y),
        gid="decoder_D5_to_output_logits",
        color=NATURE_COLORS["decoder_edge"],
        linewidth=0.9,
        mutation_scale=5.6,
        zorder=11,
    )

    frame = FancyBboxPatch(
        (0.020, 0.168),
        0.043,
        0.073,
        boxstyle="round,pad=0.001,rounding_size=0.003",
        facecolor="black",
        edgecolor=NATURE_COLORS["ink"],
        linewidth=0.65,
        zorder=9,
    )
    ax.add_patch(frame)
    add_gid(frame, "segmentation_output_frame")
    prediction = segmentation_rgba(assets["prediction"])
    image = ax.imshow(
        prediction,
        extent=(0.024, 0.059, 0.173, 0.236),
        interpolation="nearest",
        zorder=10,
        aspect="auto",
    )
    add_gid(image, "segmentation_output_image")
    arrow(
        ax,
        (0.074, y),
        (0.065, y),
        gid="output_logits_to_segmentation_preview",
        color=NATURE_COLORS["ink"],
        linewidth=0.75,
        mutation_scale=5.0,
    )
    add_text(
        ax,
        0.0415,
        0.157,
        "Segmentation\npreview",
        gid="segmentation_output_label",
        fontsize=4.4,
        weight="bold",
        linespacing=1.0,
    )


def draw_nature_legend(ax: Axes) -> None:
    y = 0.018
    rounded_box(
        ax,
        0.760,
        y,
        0.226,
        0.045,
        gid="legend_frame",
        face="white",
        edge=NATURE_COLORS["hairline"],
        linewidth=0.55,
        radius=0.004,
        zorder=5,
    )
    specs = (
        (0.775, "FG-GIM", NATURE_COLORS["fg_fill"], NATURE_COLORS["fg"], "legend_fg_gim"),
        (0.842, "CG-GFM", NATURE_COLORS["cg_fill"], NATURE_COLORS["cg"], "legend_cg_gfm"),
        (0.912, "FDFM", NATURE_COLORS["fdfm_fill"], NATURE_COLORS["fdfm"], "legend_fdfm"),
    )
    for x, label, face, edge, gid in specs:
        module_box(ax, x, y + 0.0225, 0.056, 0.026, label, gid=gid, face=face, edge=edge, fontsize=4.2)


def build_nature_v1_figure(spec: ArchitectureSpec, assets: dict[str, np.ndarray]) -> Figure:
    configure_matplotlib()
    mpl.rcParams["font.size"] = 7.0
    fig = plt.figure(
        figsize=(NATURE_FIGURE_WIDTH_MM / MM_PER_INCH, NATURE_OVERALL_HEIGHT_MM / MM_PER_INCH),
        facecolor="white",
    )
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    add_text(
        ax,
        0.018,
        0.972,
        "DG-CMFNet: dual-granularity cross-modal fusion network",
        gid="nature_figure_title",
        fontsize=8.0,
        weight="bold",
        ha="left",
        va="top",
    )
    add_text(
        ax,
        0.982,
        0.971,
        "Current dgcmfnet_V2 implementation",
        gid="nature_figure_subtitle",
        fontsize=5.0,
        color=NATURE_COLORS["muted"],
        ha="right",
        va="top",
    )

    stage_x, row_y, _ = draw_nature_encoder(ax, spec)
    draw_nature_inputs(ax, assets, row_y, stage_x[0])
    fused = draw_nature_fusion_taps(ax, spec, stage_x, row_y)
    decoder = draw_nature_decoder(ax, spec, fused)
    draw_nature_fdfm_routes(ax, decoder)
    draw_nature_output(ax, spec, assets)
    draw_nature_legend(ax)
    return fig


def _set_artist_text(fig: Figure, gid: str, value: str) -> None:
    """Replace text on a semantic artist without depending on draw order."""

    for artist in fig.findobj():
        if getattr(artist, "get_gid", lambda: None)() != gid:
            continue
        setter = getattr(artist, "set_text", None)
        if setter is None:
            raise TypeError(f"artist {gid!r} does not support text replacement")
        setter(value)
        return
    raise ValueError(f"text artist not found: {gid}")


def _set_artist_font_size(fig: Figure, gid: str, size: float) -> None:
    for artist in fig.findobj():
        if getattr(artist, "get_gid", lambda: None)() != gid:
            continue
        setter = getattr(artist, "set_fontsize", None)
        if setter is None:
            raise TypeError(f"artist {gid!r} does not support font sizing")
        setter(size)
        return
    raise ValueError(f"text artist not found: {gid}")


def _enforce_minimum_text_size(fig: Figure, minimum: float = 5.0) -> None:
    for artist in fig.findobj():
        getter = getattr(artist, "get_fontsize", None)
        setter = getattr(artist, "set_fontsize", None)
        if getter is not None and setter is not None and float(getter()) < minimum:
            setter(minimum)


def _enforce_maximum_line_width(fig: Figure, maximum: float = 1.0) -> None:
    for artist in fig.findobj():
        getter = getattr(artist, "get_linewidth", None)
        setter = getattr(artist, "set_linewidth", None)
        if getter is None or setter is None:
            continue
        value = getter()
        if np.isscalar(value) and float(value) > maximum:
            setter(maximum)


def build_nature_v2_figure(spec: ArchitectureSpec, assets: dict[str, np.ndarray]) -> Figure:
    """Build the clean code-grounded revision of the overall architecture."""

    fig = build_nature_v1_figure(spec, assets)
    _set_artist_text(fig, "nature_figure_subtitle", "Code-grounded editable vector schematic")
    _set_artist_text(
        fig,
        "fg_stage_refinement_note",
        "FG-GIM refines stored L3–L5 features before same-level skip fusion",
    )
    _set_artist_text(fig, "segmentation_output_label", "Mask\npreview")
    _set_artist_font_size(fig, "nature_figure_title", 7.0)
    _enforce_minimum_text_size(fig)
    _enforce_maximum_line_width(fig)
    return fig


def _flatten_nature_rgb(path: Path, dpi: int) -> None:
    with Image.open(path) as source:
        if source.mode == "RGB":
            return
        background = Image.new("RGB", source.size, "white")
        if "A" in source.getbands():
            background.paste(source, mask=source.getchannel("A"))
        else:
            background.paste(source.convert("RGB"))
        if path.suffix.lower() in {".tif", ".tiff"}:
            background.save(path, compression="tiff_lzw", dpi=(dpi, dpi))
        else:
            background.save(path, dpi=(dpi, dpi))


def export_nature_v1_figure(
    fig: Figure,
    output_dir: Path,
    stem: str,
    *,
    png_dpi: int = NATURE_PNG_DPI,
    tiff_dpi: int = NATURE_TIFF_DPI,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    svg_path = output_dir / f"{stem}.svg"
    pdf_path = output_dir / f"{stem}.pdf"
    png_path = output_dir / f"{stem}.png"
    tiff_path = output_dir / f"{stem}.tiff"
    metadata = {
        "Title": "DG-CMFNet Nature vector architecture",
        "Description": "Code-grounded editable vector schematic of DG-CMFNetV2",
        "Creator": "Python / Matplotlib",
    }
    fig.savefig(svg_path, format="svg", metadata=metadata)
    fig.savefig(
        pdf_path,
        format="pdf",
        metadata={
            "Title": metadata["Title"],
            "Subject": metadata["Description"],
            "Creator": metadata["Creator"],
        },
    )
    fig.savefig(png_path, format="png", dpi=png_dpi)
    fig.savefig(tiff_path, format="tiff", dpi=tiff_dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    _flatten_nature_rgb(png_path, png_dpi)
    _flatten_nature_rgb(tiff_path, tiff_dpi)
    return [svg_path, pdf_path, png_path, tiff_path]


def export_figure(fig: Figure, output_dir: Path, stem: str, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    svg_path = output_dir / f"{stem}.svg"
    pdf_path = output_dir / f"{stem}.pdf"
    png_path = output_dir / f"{stem}.png"
    tiff_path = output_dir / f"{stem}.tiff"
    metadata = {
        "Title": "Overall DG-CMFNet — editable vector redraw",
        "Description": "Editable vector reconstruction of the DG-CMFNet overview architecture",
        "Creator": "Python / Matplotlib",
    }
    fig.savefig(svg_path, format="svg", metadata=metadata)
    fig.savefig(
        pdf_path,
        format="pdf",
        metadata={
            "Title": metadata["Title"],
            "Subject": metadata["Description"],
            "Creator": metadata["Creator"],
        },
    )
    exact_preview_dpi = ORIGINAL_WIDTH_PX / (FIGURE_WIDTH_MM / MM_PER_INCH)
    fig.savefig(png_path, format="png", dpi=exact_preview_dpi)
    fig.savefig(tiff_path, format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return [svg_path, pdf_path, png_path, tiff_path]


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset",
        type=Path,
        default=repo_root / "Paper/figures/assets/dgcmfnet_architecture_mri_slices.npz",
        help="Prepared MRI/prediction asset bundle",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=repo_root / "configs/model.dgcmfnet_V2.toml",
        help="Model configuration used by the Nature-vector contract",
    )
    parser.add_argument(
        "--variant",
        choices=("legacy", "nature-v1", "nature-v2"),
        default="legacy",
        help="Preserve the historical redraw or render the code-grounded Nature vector",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "Paper/figures/dgcmfnet_imagegen_v1/vector_redraw",
    )
    parser.add_argument("--stem", default=None)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.asset) as loaded:
        assets = {name: loaded[name].copy() for name in loaded.files}

    if args.variant in {"nature-v1", "nature-v2"}:
        spec = load_architecture_spec(args.config)
        figure = (
            build_nature_v2_figure(spec, assets)
            if args.variant == "nature-v2"
            else build_nature_v1_figure(spec, assets)
        )
        stem = args.stem or "01_dgcmfnet_overall"
        outputs = export_nature_v1_figure(figure, args.output_dir, stem, tiff_dpi=args.dpi)
    else:
        figure = build_figure(assets)
        stem = args.stem or "dgcmfnet_overall_vector"
        outputs = export_figure(figure, args.output_dir, stem, args.dpi)

    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
