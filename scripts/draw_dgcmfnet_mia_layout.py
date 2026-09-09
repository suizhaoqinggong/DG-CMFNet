#!/usr/bin/env python3
"""Draw DG-CMFNet in a four-band MIA-style architecture layout.

The composition follows a narrative side column plus aligned encoder, decoder,
uncertainty-quantification, and legend panels. All labels remain editable in
SVG/PDF; MRI, segmentation, and uncertainty thumbnails remain independent
embedded images.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
from PIL import Image
from scipy.ndimage import binary_dilation

import draw_dgcmfnet_imagegen_vector as base

MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 190.0
FIGURE_HEIGHT_MM = 131.0
PREVIEW_WIDTH_PX = 1700

PANEL = {
    "encoder": "#FFF6DC",
    "decoder": "#E7F0F8",
    "uq": "#F7F7F7",
    "legend": "#FFFFFF",
}

ACCENT = {
    "orange": "#D66A16",
    "blue": "#3C69C4",
    "green": "#A9D58F",
    "green_edge": "#4E873B",
    "gold": "#FFE49A",
    "gold_edge": "#B98512",
    "red": "#D93B36",
    "purple": "#C9A2D8",
    "purple_edge": "#725083",
    "panel_edge": "#171717",
    "dark": "#282D33",
    "muted": "#5F6872",
}

PANEL_X = 0.205
PANEL_W = 0.775
STAGE_X = (0.395, 0.504, 0.613, 0.722, 0.831, 0.940)

MODALITY_COLORS = {
    "t1": "#79A9D7",
    "t1ce": "#77C8BD",
    "t2": "#C39BE7",
    "flair": "#C7CED8",
}


def panel(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    title: str,
    face: str,
    gid: str,
    title_offset: float = 0.012,
) -> None:
    patch = Rectangle(
        (x, y),
        w,
        h,
        facecolor=face,
        edgecolor=ACCENT["panel_edge"],
        linewidth=0.85,
        zorder=0,
    )
    ax.add_patch(patch)
    base.add_gid(patch, f"{gid}_background")
    base.add_text(
        ax,
        x + 0.008,
        y + h - title_offset,
        f"({label}) {title}",
        gid=f"{gid}_title",
        fontsize=9.0,
        weight="bold",
        ha="left",
        va="top",
        zorder=40,
    )


def line(
    ax,
    points: list[tuple[float, float]],
    *,
    gid: str,
    color: str = base.COLORS["outline"],
    linewidth: float = 0.8,
    linestyle: Union[str, tuple] = "-",
    zorder: float = 8,
) -> None:
    for index, (start, end) in enumerate(zip(points[:-1], points[1:]), start=1):
        artist = ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            solid_capstyle="round",
            zorder=zorder,
        )[0]
        base.add_gid(artist, f"{gid}_segment_{index}")


def concat_node(ax, x: float, y: float, *, gid: str, radius: float = 0.010) -> None:
    patch = Ellipse(
        (x, y),
        width=2 * radius,
        height=2 * radius * FIGURE_WIDTH_MM / FIGURE_HEIGHT_MM,
        facecolor="white",
        edgecolor=base.COLORS["outline"],
        linewidth=0.9,
        zorder=16,
    )
    ax.add_patch(patch)
    base.add_gid(patch, f"{gid}_circle")
    base.add_text(ax, x, y, "C", gid=f"{gid}_label", fontsize=7.2, weight="bold", zorder=17)


def side_arrow(ax, x: float, y_top: float, y_bottom: float, gid: str) -> None:
    line(
        ax,
        [(x - 0.004, y_top), (x - 0.004, y_bottom + 0.020)],
        gid=f"{gid}_shaft_left",
        linewidth=0.9,
    )
    line(
        ax,
        [(x + 0.004, y_top), (x + 0.004, y_bottom + 0.020)],
        gid=f"{gid}_shaft_right",
        linewidth=0.9,
    )
    triangle = plt.Polygon(
        [(x - 0.012, y_bottom + 0.020), (x + 0.012, y_bottom + 0.020), (x, y_bottom)],
        closed=True,
        facecolor="white",
        edgecolor=base.COLORS["outline"],
        linewidth=0.9,
        zorder=10,
    )
    ax.add_patch(triangle)
    base.add_gid(triangle, f"{gid}_arrowhead")


def draw_side_story(ax) -> None:
    base.add_text(
        ax,
        0.102,
        0.824,
        "Four MRI modalities\n"
        "Weight-shared 3D encoder\n"
        "Dual-granularity fusion",
        gid="story_encoder",
        fontsize=7.3,
        weight="normal",
        linespacing=1.22,
    )
    side_arrow(ax, 0.102, 0.690, 0.650, "story_arrow_encoder_decoder")
    base.add_text(
        ax,
        0.102,
        0.545,
        "Shared decoder\n"
        "Multi-scale concatenation\n"
        "Frequency-decoupled fusion",
        gid="story_decoder",
        fontsize=7.3,
        weight="normal",
        linespacing=1.22,
    )
    side_arrow(ax, 0.102, 0.425, 0.385, "story_arrow_decoder_uq")
    base.add_text(
        ax,
        0.102,
        0.292,
        "MC dropout\n"
        "Voxel-wise uncertainty",
        gid="story_uq",
        fontsize=7.3,
        weight="normal",
        color=ACCENT["muted"],
        linespacing=1.25,
    )


def draw_mri_thumbnail(ax, image: np.ndarray, x: float, y: float, label: str, key: str) -> None:
    frame = Rectangle(
        (x, y),
        0.040,
        0.056,
        facecolor="#101010",
        edgecolor=base.COLORS["outline"],
        linewidth=0.65,
        zorder=10,
    )
    ax.add_patch(frame)
    base.add_gid(frame, f"input_{key}_frame")
    artist = ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1,
        extent=(x + 0.003, x + 0.037, y + 0.004, y + 0.052),
        interpolation="bilinear",
        aspect="auto",
        zorder=11,
    )
    base.add_gid(artist, f"input_{key}_image")
    base.add_text(
        ax,
        x + 0.020,
        y - 0.010,
        label,
        gid=f"input_{key}_label",
        fontsize=7.0,
        weight="bold",
        color=MODALITY_COLORS[key],
        va="top",
    )


def draw_modality_stack(ax, x: float, center_y: float, *, gid: str, scale: float = 0.67) -> None:
    h = 0.068 * scale
    w = 0.013 * scale
    gap = 0.012 * scale
    y = center_y - h / 2
    for layer, key in reversed(list(enumerate(("t1", "t1ce", "t2", "flair")))):
        base.cuboid(
            ax,
            x + layer * gap,
            y + layer * 0.0017 * scale,
            w,
            h,
            gid=f"{gid}_{key}",
            face=MODALITY_COLORS[key],
            edge=base.COLORS["outline"],
            depth=0.006,
            linewidth=0.65,
            zorder=12 + (4 - layer) * 0.2,
        )


def draw_thin_slab(
    ax,
    center_x: float,
    center_y: float,
    *,
    gid: str,
    face: str,
    top_face: str,
    side_face: str,
    edge: str,
    width: float = 0.012,
    height: float = 0.068,
    depth: float = 0.007,
) -> None:
    """Draw a single editable 3D feature slab in the reference-figure style."""
    x = center_x - width / 2.0
    y = center_y - height / 2.0
    dx = depth
    dy = depth * 0.70
    top = Polygon(
        [(x, y + height), (x + dx, y + height + dy), (x + width + dx, y + height + dy), (x + width, y + height)],
        closed=True,
        facecolor=top_face,
        edgecolor=edge,
        linewidth=0.7,
        zorder=12,
    )
    side = Polygon(
        [(x + width, y), (x + width + dx, y + dy), (x + width + dx, y + height + dy), (x + width, y + height)],
        closed=True,
        facecolor=side_face,
        edgecolor=edge,
        linewidth=0.7,
        zorder=12.1,
    )
    front = Rectangle(
        (x, y),
        width,
        height,
        facecolor=face,
        edgecolor=edge,
        linewidth=0.7,
        zorder=12.2,
    )
    for patch, suffix in ((top, "top"), (side, "side"), (front, "front")):
        ax.add_patch(patch)
        base.add_gid(patch, f"{gid}_{suffix}")


def draw_feature_stage(ax, x: float, y: float, index: int) -> None:
    draw_thin_slab(
        ax,
        x,
        y,
        gid=f"encoder_L{index}",
        face="#B8C3D2",
        top_face="#E8EDF4",
        side_face="#6D788A",
        edge="#253B5C",
    )
    base.add_text(
        ax,
        x + 0.018,
        y - 0.047,
        f"L{index}",
        gid=f"encoder_L{index}_label",
        fontsize=7.2,
        weight="bold",
    )


def draw_encoder_panel(ax, assets: dict[str, np.ndarray]) -> dict[int, float]:
    draw_mri_thumbnail(ax, assets["t1"], 0.218, 0.842, "T1", "t1")
    draw_mri_thumbnail(ax, assets["t1ce"], 0.265, 0.842, "T1ce", "t1ce")
    draw_mri_thumbnail(ax, assets["t2"], 0.218, 0.752, "T2", "t2")
    draw_mri_thumbnail(ax, assets["flair"], 0.265, 0.752, "FLAIR", "flair")

    # The four registered modalities merge before entering the shared encoder.
    line(
        ax,
        [
            (0.258, 0.870),
            (0.262, 0.870),
            (0.262, 0.805),
            (0.305, 0.805),
        ],
        gid="input_t1_route",
        color=MODALITY_COLORS["t1"],
        linewidth=0.8,
    )
    base.arrow(
        ax,
        (0.300, 0.805),
        (0.339, 0.800),
        gid="input_t1_arrow",
        color=MODALITY_COLORS["t1"],
        linewidth=0.8,
        mutation_scale=5.0,
    )
    base.arrow(
        ax,
        (0.305, 0.870),
        (0.339, 0.800),
        gid="input_t1ce_arrow",
        color=MODALITY_COLORS["t1ce"],
        linewidth=0.8,
        mutation_scale=5.0,
    )
    line(
        ax,
        [(0.258, 0.780), (0.292, 0.780), (0.292, 0.783), (0.305, 0.783)],
        gid="input_t2_route",
        color=MODALITY_COLORS["t2"],
        linewidth=0.8,
    )
    base.arrow(
        ax,
        (0.300, 0.783),
        (0.339, 0.800),
        gid="input_t2_arrow",
        color=MODALITY_COLORS["t2"],
        linewidth=0.8,
        mutation_scale=5.0,
    )
    base.arrow(
        ax,
        (0.305, 0.780),
        (0.339, 0.800),
        gid="input_flair_arrow",
        color=MODALITY_COLORS["flair"],
        linewidth=0.8,
        mutation_scale=5.0,
    )
    merge = Circle((0.342, 0.800), 0.0026, facecolor=base.COLORS["outline"], edgecolor="none", zorder=15)
    ax.add_patch(merge)
    base.add_gid(merge, "input_modality_merge")
    base.arrow(
        ax,
        (0.345, 0.801),
        (STAGE_X[0] - 0.013, 0.820),
        gid="input_merge_to_L1",
        color=base.COLORS["outline"],
        linewidth=0.85,
        mutation_scale=4.0,
    )

    stage_y = 0.820
    module_y = 0.713
    # L1–L5 are the five skip-bearing encoder levels.  The sixth encoder
    # resolution and the decoder input are summarized as one fused D0
    # bottleneck so the overall diagram does not duplicate the same scale.
    for index, x in enumerate(STAGE_X[:5], start=1):
        draw_feature_stage(ax, x, stage_y, index)
        if index < 5:
            base.arrow(
                ax,
                (x + 0.014, stage_y),
                (STAGE_X[index] - 0.013, stage_y),
                gid=f"encoder_forward_L{index}_to_L{index + 1}",
                color=base.COLORS["outline"],
                linewidth=0.85,
                mutation_scale=7.0,
            )

    for index in (3, 4, 5):
        x = STAGE_X[index - 1]
        base.module_box(
            ax,
            x - 0.028,
            module_y,
            0.056,
            0.032,
            "FG-GIM",
            gid=f"fg_gim_L{index}",
            face=ACCENT["green"],
            edge=ACCENT["green_edge"],
            fontsize=7.0,
        )
        base.arrow(
            ax,
            (x, stage_y - 0.030),
            (x, module_y + 0.019),
            gid=f"encoder_L{index}_to_fg_gim",
            color=ACCENT["green_edge"],
            linewidth=0.75,
            mutation_scale=6.5,
        )

    # CG-GFM is the internal fusion operator of the unified D0 bottleneck.
    x = STAGE_X[-1]
    base.module_box(
        ax,
        x - 0.036,
        stage_y,
        0.072,
        0.044,
        "CG-GFM",
        gid="bottleneck_cg_gfm",
        face=ACCENT["gold"],
        edge=ACCENT["gold_edge"],
        fontsize=7.0,
    )
    base.arrow(
        ax,
        (STAGE_X[4] + 0.014, stage_y),
        (x - 0.039, stage_y),
        gid="encoder_L5_to_bottleneck_cg_gfm",
        color=ACCENT["gold_edge"],
        linewidth=0.85,
        mutation_scale=7.0,
    )

    return {index: x for index, x in enumerate(STAGE_X[:5], start=1)}


def draw_skip_connections(ax) -> None:
    # L3–L5 skips leave the FG-GIM outputs.  CG-GFM feeds the same modality-
    # concatenation symbol used by the skip levels before entering D0.
    # Starting at the module boundary removes the former visual gap that made
    # the fusion modules look like detached side branches.
    source_y = {1: 0.785, 2: 0.785, 3: 0.713, 4: 0.713, 5: 0.713}
    for index, x in enumerate(STAGE_X[:5], start=1):
        target_y = 0.620
        line(
            ax,
            [(x, source_y[index]), (x, target_y + 0.010)],
            gid=f"skip_L{index}_to_D{6 - index}",
            color=base.COLORS["outline"],
            linewidth=0.8,
            linestyle=(0, (3, 2)),
            zorder=5,
        )
        base.arrow(
            ax,
            (x, target_y + 0.012),
            (x, target_y),
            gid=f"skip_L{index}_arrowhead",
            color=base.COLORS["outline"],
            linewidth=0.75,
            mutation_scale=6.0,
            zorder=7,
        )

    bottleneck_x = STAGE_X[-1]
    line(
        ax,
        [(bottleneck_x, 0.798), (bottleneck_x, 0.630)],
        gid="bottleneck_cg_gfm_to_D0_concat",
        color=ACCENT["gold_edge"],
        linewidth=0.85,
        zorder=5,
    )
    base.arrow(
        ax,
        (bottleneck_x, 0.632),
        (bottleneck_x, 0.620),
        gid="bottleneck_cg_gfm_to_D0_concat_arrowhead",
        color=ACCENT["gold_edge"],
        linewidth=0.8,
        mutation_scale=6.0,
        zorder=7,
    )


def draw_decoder_unit(ax, x: float, y: float, label: str, concat: bool) -> None:
    if concat:
        concat_node(ax, x, y + 0.075, gid=f"concat_{label}", radius=0.010)
        base.arrow(
            ax,
            (x, y + 0.064),
            (x, y + 0.036),
            gid=f"concat_{label}_to_decoder",
            linewidth=0.75,
            mutation_scale=6.0,
        )
    draw_thin_slab(
        ax,
        x,
        y,
        gid=f"decoder_{label}",
        face="#D39469",
        top_face="#F0C5A5",
        side_face="#8B563A",
        edge="#5D3828",
    )
    if label == "D0":
        base.add_text(
            ax,
            x - 0.016,
            y + 0.050,
            "D0\nBottleneck",
            gid="decoder_D0_label",
            fontsize=6.5,
            weight="bold",
            ha="right",
            va="center",
            linespacing=0.95,
        )
    else:
        base.add_text(
            ax,
            x + 0.019,
            y + 0.043,
            label,
            gid=f"decoder_{label}_label",
            fontsize=7.2,
            weight="bold",
            va="bottom",
        )


def draw_decoder_panel(ax) -> tuple[float, float]:
    y = 0.535
    labels = ("D5", "D4", "D3", "D2", "D1", "D0")
    for x, label in zip(STAGE_X, labels):
        draw_decoder_unit(ax, x, y, label, concat=True)

    # Shared decoder proceeds from D0 on the right to D5 on the left.
    for right_index in range(5, 0, -1):
        start_x = STAGE_X[right_index] - 0.012
        end_x = STAGE_X[right_index - 1] + 0.014
        base.arrow(
            ax,
            (start_x, y),
            (end_x, y),
            gid=f"decoder_forward_D{5 - right_index}_to_D{6 - right_index}",
            linewidth=0.9,
            mutation_scale=7.0,
        )

    # Explicit deep-to-shallow routes show both ends of every FDFM mapping.
    # Nested vertical levels keep the three long-range connections separable.
    mappings = (
        (STAGE_X[5], STAGE_X[2], 0.444, "D0→D3", "fdfm_mapping_1"),
        (STAGE_X[4], STAGE_X[1], 0.460, "D1→D4", "fdfm_mapping_2"),
        (STAGE_X[3], STAGE_X[0], 0.476, "D2→D5", "fdfm_mapping_3"),
    )
    for source_x, target_x, route_y, mapping, gid in mappings:
        line(
            ax,
            [(source_x, y - 0.034), (source_x, route_y), (target_x, route_y), (target_x, y - 0.044)],
            gid=f"{gid}_route",
            color=ACCENT["red"],
            linewidth=0.78,
            zorder=6,
        )
        base.arrow(
            ax,
            (target_x, y - 0.048),
            (target_x, y - 0.033),
            gid=f"{gid}_to_decoder",
            color=ACCENT["red"],
            linewidth=0.8,
            mutation_scale=6.0,
            zorder=8,
        )
        box_center = (source_x + target_x) / 2
        base.module_box(
            ax,
            box_center - 0.043,
            route_y,
            0.086,
            0.024,
            f"FDFM  {mapping}",
            gid=gid,
            face=base.COLORS["red_pale"],
            edge=base.COLORS["red"],
            fontsize=6.5,
        )

    # The output head reuses the purple operator slab defined in the legend;
    # keep the decoder panel label-free to avoid repeating its definition.
    output_head_x = 0.310
    draw_thin_slab(
        ax,
        output_head_x,
        y,
        gid="output_head",
        face="#C39ACA",
        top_face="#E6CEE8",
        side_face="#805E87",
        edge="#4E3B66",
    )
    base.arrow(
        ax,
        (STAGE_X[0] - 0.012, y),
        (output_head_x + 0.011, y),
        gid="decoder_D5_to_output_head",
        linewidth=0.9,
        mutation_scale=6.0,
    )
    return output_head_x, y


def segmentation_overlay(background: np.ndarray, labels: np.ndarray) -> np.ndarray:
    gray = np.clip(np.asarray(background, dtype=np.float32), 0.0, 1.0)
    rgb = np.repeat(gray[..., None], 3, axis=2) * 0.82
    colors = {
        1: np.asarray((0.05, 0.24, 0.95), dtype=np.float32),
        2: np.asarray((0.10, 0.88, 0.16), dtype=np.float32),
        3: np.asarray((0.97, 0.15, 0.10), dtype=np.float32),
        4: np.asarray((1.00, 0.90, 0.04), dtype=np.float32),
    }
    labels = np.asarray(labels, dtype=np.uint8)
    for value, color in colors.items():
        mask = labels == value
        rgb[mask] = 0.20 * rgb[mask] + 0.80 * color
    return np.clip(rgb, 0.0, 1.0)


def draw_segmentation_image(
    ax,
    background: np.ndarray,
    labels: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    gid: str,
) -> None:
    frame = Rectangle(
        (x, y),
        w,
        h,
        facecolor="black",
        edgecolor=base.COLORS["outline"],
        linewidth=0.65,
        zorder=11,
    )
    ax.add_patch(frame)
    base.add_gid(frame, f"{gid}_frame")
    artist = ax.imshow(
        segmentation_overlay(background, labels),
        extent=(x + 0.003, x + w - 0.003, y + 0.003, y + h - 0.003),
        interpolation="nearest",
        aspect="auto",
        zorder=12,
    )
    base.add_gid(artist, f"{gid}_image")


def uncertainty_roi(assets: dict[str, np.ndarray]) -> np.ndarray:
    """Return the shared lesion-centred display ROI used by both heatmaps."""
    foreground = (assets["uncertainty_target"] > 0) | (assets["uncertainty_prediction"] > 0)
    return binary_dilation(foreground, iterations=5)


def square_crop_bounds(mask: np.ndarray, margin: int = 6) -> tuple[slice, slice]:
    """Create one square crop so both uncertainty maps stay spatially aligned."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return slice(0, mask.shape[0]), slice(0, mask.shape[1])

    y0 = max(0, int(ys.min()) - margin)
    y1 = min(mask.shape[0], int(ys.max()) + margin + 1)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(mask.shape[1], int(xs.max()) + margin + 1)
    side = max(y1 - y0, x1 - x0)
    cy = (y0 + y1) / 2.0
    cx = (x0 + x1) / 2.0
    y0 = max(0, min(mask.shape[0] - side, int(round(cy - side / 2.0))))
    x0 = max(0, min(mask.shape[1] - side, int(round(cx - side / 2.0))))
    return slice(y0, y0 + side), slice(x0, x0 + side)


def draw_uncertainty_image(
    ax,
    uncertainty: np.ndarray,
    roi: np.ndarray,
    crop: tuple[slice, slice],
    x: float,
    y: float,
    w: float,
    h: float,
    gid: str,
    percentile: float,
    edge: str,
) -> None:
    """Draw a real MC-dropout heatmap with robust, map-specific scaling."""
    values = np.asarray(uncertainty, dtype=np.float32)[roi]
    vmax = float(np.percentile(values, percentile)) if values.size else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    normalized = np.clip(np.asarray(uncertainty, dtype=np.float32) / vmax, 0.0, 1.0)
    masked = np.ma.masked_where(~roi, normalized)
    display = np.rot90(masked[crop])

    frame = Rectangle(
        (x, y),
        w,
        h,
        facecolor="black",
        edgecolor=edge,
        linewidth=0.75,
        zorder=11,
    )
    ax.add_patch(frame)
    base.add_gid(frame, f"{gid}_frame")
    cmap = matplotlib.colormaps["inferno"].copy()
    cmap.set_bad("black")
    artist = ax.imshow(
        display,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        extent=(x + 0.003, x + w - 0.003, y + 0.003, y + h - 0.003),
        interpolation="nearest",
        aspect="auto",
        zorder=12,
    )
    base.add_gid(artist, f"{gid}_image")


def formula_tile(ax, x: float, y: float, formula: str, gid: str, edge: str) -> None:
    base.cuboid(
        ax,
        x,
        y,
        0.048,
        0.052,
        gid=gid,
        face=ACCENT["dark"],
        edge=edge,
        depth=0.007,
        linewidth=0.7,
    )
    base.add_text(
        ax,
        x + 0.024,
        y + 0.026,
        formula,
        gid=f"{gid}_formula",
        fontsize=8.0,
        weight="bold",
        color="white",
        zorder=20,
    )


def task_frame(ax, x: float, y: float, w: float, h: float, gid: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="square,pad=0.002",
        facecolor="none",
        edgecolor=base.COLORS["outline"],
        linewidth=0.9,
        linestyle=(0, (4, 3, 1, 3)),
        zorder=7,
    )
    ax.add_patch(patch)
    base.add_gid(patch, gid)


def draw_uq_panel(
    ax,
    assets: dict[str, np.ndarray],
    decoder_output: tuple[float, float],
    uncertainty_percentile: float,
) -> None:
    # Cross-panel route from the legend-defined output head to MC sampling.
    line(
        ax,
        [(decoder_output[0], decoder_output[1] - 0.038), (decoder_output[0], 0.320), (0.258, 0.320)],
        gid="output_head_to_mc_sampling",
        linewidth=0.9,
        zorder=10,
    )
    base.arrow(
        ax,
        (0.250, 0.320),
        (0.262, 0.320),
        gid="output_head_to_mc_sampling_arrowhead",
        linewidth=0.9,
        mutation_scale=7.0,
        zorder=11,
    )

    # Three stochastic passes, each retained as an independent editable image.
    offsets = ((0.000, 0.000), (0.006, 0.006), (0.012, 0.012))
    for index, (dx, dy) in enumerate(reversed(offsets), start=1):
        draw_segmentation_image(
            ax,
            assets["flair"],
            assets["prediction"],
            0.265 + dx,
            0.270 + dy,
            0.050,
            0.062,
            f"mc_sample_{index}",
        )
    base.add_text(
        ax,
        0.295,
        0.365,
        "MC sampling\n(T stochastic passes)",
        gid="mc_sampling_label",
        fontsize=7.2,
        weight="bold",
        linespacing=1.15,
    )
    base.arrow(
        ax,
        (0.330, 0.306),
        (0.372, 0.320),
        gid="mc_sampling_to_outputs",
        linewidth=0.9,
        mutation_scale=7.0,
    )
    task_frame(ax, 0.385, 0.245, 0.175, 0.140, "task_segmentation_frame")
    task_frame(ax, 0.575, 0.245, 0.385, 0.140, "task_uncertainty_frame")
    split = Circle((0.375, 0.320), 0.0026, facecolor=base.COLORS["outline"], edgecolor="none", zorder=13)
    ax.add_patch(split)
    base.add_gid(split, "mc_output_split")
    base.arrow(
        ax,
        (0.378, 0.320),
        (0.402, 0.320),
        gid="mc_outputs_to_segmentation",
        linewidth=0.8,
        mutation_scale=6.0,
        zorder=12,
    )
    line(
        ax,
        [(0.375, 0.320), (0.375, 0.398), (0.585, 0.398), (0.585, 0.392)],
        gid="mc_outputs_to_uncertainty_route",
        linewidth=0.75,
        zorder=9,
    )
    base.arrow(
        ax,
        (0.585, 0.394),
        (0.585, 0.386),
        gid="mc_outputs_to_uncertainty",
        linewidth=0.75,
        mutation_scale=5.5,
        zorder=10,
    )
    base.add_text(
        ax,
        0.4725,
        0.367,
        "Task 1: segmentation",
        gid="task_segmentation_title",
        fontsize=7.3,
        weight="bold",
    )
    base.add_text(
        ax,
        0.7675,
        0.367,
        "Task 2: uncertainty estimation",
        gid="task_uncertainty_title",
        fontsize=7.3,
        weight="bold",
    )

    draw_segmentation_image(
        ax,
        assets["flair"],
        assets["prediction"],
        0.405,
        0.278,
        0.052,
        0.064,
        "mean_segmentation",
    )
    base.add_text(
        ax,
        0.466,
        0.310,
        "Mean\nsegmentation",
        gid="mean_segmentation_label",
        fontsize=7.0,
        weight="bold",
        ha="left",
        linespacing=1.1,
    )
    roi = uncertainty_roi(assets)
    crop = square_crop_bounds(roi)
    draw_uncertainty_image(
        ax,
        assets["epistemic_uncertainty"],
        roi,
        crop,
        0.608,
        0.278,
        0.052,
        0.064,
        "epistemic_uncertainty",
        uncertainty_percentile,
        "#E25822",
    )
    base.add_text(
        ax,
        0.666,
        0.310,
        "Epistemic\nuncertainty",
        gid="epistemic_uncertainty_label",
        fontsize=7.0,
        weight="bold",
        ha="left",
        linespacing=1.1,
    )
    draw_uncertainty_image(
        ax,
        assets["aleatoric_uncertainty"],
        roi,
        crop,
        0.800,
        0.278,
        0.052,
        0.064,
        "aleatoric_uncertainty",
        uncertainty_percentile,
        "#D63C32",
    )
    base.add_text(
        ax,
        0.858,
        0.310,
        "Aleatoric\nuncertainty",
        gid="aleatoric_uncertainty_label",
        fontsize=7.0,
        weight="bold",
        ha="left",
        linespacing=1.1,
    )
    base.add_text(
        ax,
        0.674,
        0.223,
        "UAHL: Dice + λa Focal + λb Entropy",
        gid="uahl_training_note",
        fontsize=7.2,
        weight="bold",
        color=ACCENT["red"],
    )


def legend_feature(ax, x: float, y: float, gid: str) -> None:
    draw_modality_stack(ax, x, y, gid=gid, scale=0.45)


def legend_module(
    ax,
    x: float,
    y: float,
    label: str,
    text: str,
    gid: str,
    face: str,
    edge: str,
) -> None:
    base.module_box(
        ax,
        x,
        y,
        0.050,
        0.028,
        label,
        gid=gid,
        face=face,
        edge=edge,
        fontsize=7.0,
    )
    base.add_text(
        ax,
        x + 0.058,
        y,
        text,
        gid=f"{gid}_description",
        fontsize=6.4,
        ha="left",
    )


def draw_legend_panel(ax) -> None:
    operator_y, connection_y, module_y = 0.137, 0.091, 0.047

    # Row 1: implemented operators, drawn with the same editable slab grammar.
    draw_thin_slab(
        ax,
        0.224,
        operator_y,
        gid="legend_conv_block",
        face="#B8C3D2",
        top_face="#E8EDF4",
        side_face="#6D788A",
        edge="#253B5C",
        width=0.008,
        height=0.035,
        depth=0.005,
    )
    base.add_text(
        ax,
        0.241,
        operator_y,
        "3×3×3 Conv → IN → LeakyReLU",
        gid="legend_conv_block_label",
        fontsize=5.9,
        ha="left",
    )
    draw_thin_slab(
        ax,
        0.454,
        operator_y,
        gid="legend_downsample_block",
        face="#8D929A",
        top_face="#D8DADE",
        side_face="#545A63",
        edge="#2F3947",
        width=0.008,
        height=0.035,
        depth=0.005,
    )
    base.add_text(
        ax,
        0.471,
        operator_y,
        "Stride-2 3×3×3 Conv\n→ IN → LeakyReLU",
        gid="legend_downsample_block_label",
        fontsize=5.8,
        ha="left",
        linespacing=1.08,
    )
    draw_thin_slab(
        ax,
        0.735,
        operator_y,
        gid="legend_output_block",
        face="#C39ACA",
        top_face="#E6CEE8",
        side_face="#805E87",
        edge="#4E3B66",
        width=0.008,
        height=0.035,
        depth=0.005,
    )
    base.add_text(
        ax,
        0.752,
        operator_y,
        "1×1×1 Conv\n→ Softmax",
        gid="legend_output_block_label",
        fontsize=5.8,
        ha="left",
        linespacing=1.08,
    )

    # Row 2: decoder operator and connection semantics.
    draw_thin_slab(
        ax,
        0.224,
        connection_y,
        gid="legend_upsample_block",
        face="#D39469",
        top_face="#F0C5A5",
        side_face="#8B563A",
        edge="#5D3828",
        width=0.008,
        height=0.035,
        depth=0.005,
    )
    base.add_text(
        ax,
        0.241,
        connection_y,
        "Trilinear ×2 → 3×3×3 Conv\n→ IN → LeakyReLU",
        gid="legend_upsample_block_label",
        fontsize=5.8,
        ha="left",
        linespacing=1.08,
    )
    concat_node(ax, 0.525, connection_y, gid="legend_concat", radius=0.008)
    base.add_text(
        ax,
        0.539,
        connection_y,
        "Channel concat.",
        gid="legend_concat_description",
        fontsize=6.0,
        ha="left",
    )
    line(
        ax,
        [(0.690, connection_y + 0.016), (0.690, connection_y - 0.016)],
        gid="legend_skip",
        linewidth=0.8,
        linestyle=(0, (3, 2)),
    )
    base.add_text(
        ax,
        0.702,
        connection_y,
        "Skip connection",
        gid="legend_skip_label",
        fontsize=6.0,
        ha="left",
    )
    base.arrow(
        ax,
        (0.835, connection_y),
        (0.875, connection_y),
        gid="legend_fdfm_route",
        color=base.COLORS["red"],
        linewidth=1.1,
        mutation_scale=6.0,
    )
    base.add_text(
        ax,
        0.885,
        connection_y,
        "FDFM route",
        gid="legend_fdfm_route_label",
        fontsize=6.0,
        ha="left",
    )

    # Row 3: proposed modules and their full names.
    legend_module(
        ax,
        0.235,
        module_y,
        "FG-GIM",
        "Fine-grained graph interaction",
        "legend_fg_gim",
        ACCENT["green"],
        ACCENT["green_edge"],
    )
    legend_module(
        ax,
        0.490,
        module_y,
        "CG-GFM",
        "Coarse-grained global fusion",
        "legend_cg_gfm",
        ACCENT["gold"],
        ACCENT["gold_edge"],
    )
    legend_module(
        ax,
        0.735,
        module_y,
        "FDFM",
        "Frequency-decoupled fusion",
        "legend_fdfm",
        base.COLORS["red_pale"],
        base.COLORS["red"],
    )


def build_figure(assets: dict[str, np.ndarray], uncertainty_percentile: float) -> Figure:
    base.configure_matplotlib()
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif", "serif"]
    fig = plt.figure(figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    panel(ax, PANEL_X, 0.685, PANEL_W, 0.290, "a", "Encoders", PANEL["encoder"], "panel_a")
    panel(ax, PANEL_X, 0.430, PANEL_W, 0.245, "b", "Decoder", PANEL["decoder"], "panel_b")
    panel(
        ax,
        PANEL_X,
        0.205,
        PANEL_W,
        0.215,
        "c",
        "UQ",
        PANEL["uq"],
        "panel_c",
        title_offset=0.008,
    )
    panel(ax, PANEL_X, 0.020, PANEL_W, 0.175, "d", "Legend", PANEL["legend"], "panel_d")

    draw_side_story(ax)
    draw_encoder_panel(ax, assets)
    draw_skip_connections(ax)
    decoder_output = draw_decoder_panel(ax)
    draw_uq_panel(ax, assets, decoder_output, uncertainty_percentile)
    draw_legend_panel(ax)
    return fig


def flatten_rgb(path: Path) -> None:
    with Image.open(path) as source:
        if source.mode == "RGB":
            return
        background = Image.new("RGB", source.size, "white")
        if "A" in source.getbands():
            background.paste(source, mask=source.getchannel("A"))
        else:
            background.paste(source.convert("RGB"))
        save_kwargs = {}
        if path.suffix.lower() in {".tif", ".tiff"}:
            save_kwargs = {"compression": "tiff_lzw", "dpi": source.info.get("dpi", (600, 600))}
        elif path.suffix.lower() == ".png":
            save_kwargs = {"dpi": source.info.get("dpi", (300, 300))}
        background.save(path, **save_kwargs)


def export_figure(fig: Figure, output_dir: Path, stem: str, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    svg_path = output_dir / f"{stem}.svg"
    pdf_path = output_dir / f"{stem}.pdf"
    png_path = output_dir / f"{stem}.png"
    tiff_path = output_dir / f"{stem}.tiff"
    metadata = {
        "Title": "DG-CMFNet architecture in MIA-style panel layout",
        "Description": "Encoders, decoder, uncertainty estimation and legend",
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
    preview_dpi = PREVIEW_WIDTH_PX / (FIGURE_WIDTH_MM / MM_PER_INCH)
    fig.savefig(png_path, format="png", dpi=preview_dpi)
    fig.savefig(tiff_path, format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    flatten_rgb(png_path)
    flatten_rgb(tiff_path)
    return [svg_path, pdf_path, png_path, tiff_path]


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
        default=repo_root / "Paper/figures/dgcmfnet_mia_layout",
    )
    parser.add_argument(
        "--uncertainty-asset",
        type=Path,
        default=(
            repo_root
            / "runs/brats2020_uncertainty_case050_case044_mc20_20260729"
            / "slices/BraTS20_Training_050_z062.npz"
        ),
    )
    parser.add_argument("--uncertainty-percentile", type=float, default=99.5)
    parser.add_argument("--stem", default="dgcmfnet_mia_layout")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.asset) as loaded:
        assets = {key: loaded[key].copy() for key in loaded.files}
    with np.load(args.uncertainty_asset) as loaded:
        assets.update(
            {
                "uncertainty_target": loaded["target"].copy(),
                "uncertainty_prediction": loaded["ours__pred"].copy(),
                "epistemic_uncertainty": loaded["ours__epistemic_uncertainty"].copy(),
                "aleatoric_uncertainty": loaded["ours__aleatoric_uncertainty"].copy(),
            }
        )
    figure = build_figure(assets, args.uncertainty_percentile)
    for path in export_figure(figure, args.output_dir, args.stem, args.dpi):
        print(path)


if __name__ == "__main__":
    main()
