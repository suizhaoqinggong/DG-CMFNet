#!/usr/bin/env python3
"""Draw a compact, legend-led DG-CMFNet braided-stream architecture.

The network panel deliberately contains only stage names and module acronyms.
Operator definitions and expanded module names are consolidated in a dedicated
legend band, following the user's requested low-text manuscript layout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

import draw_dgcmfnet_braided_stream as base


MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 190.0
FIGURE_HEIGHT_MM = 96.0
PREVIEW_WIDTH_PX = 2244

LANE_Y = (0.715, 0.635, 0.555, 0.475)
ENCODER_X = (0.135, 0.202, 0.269, 0.336, 0.403, 0.470)
DECODER_X = (0.640, 0.696, 0.752, 0.808, 0.864, 0.920)

PANEL_EDGE = "#C8D1DA"
PANEL_A = "#FBFCFD"
PANEL_B = "#F6F8FA"
PANEL_C = "#FFFFFF"


def panel(ax, x: float, y: float, width: float, height: float, gid: str, facecolor: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.002,rounding_size=0.004",
        facecolor=facecolor,
        edgecolor=PANEL_EDGE,
        linewidth=0.75,
        zorder=0,
    )
    ax.add_patch(patch)
    base.add_gid(patch, gid)


def draw_image(ax, image: np.ndarray, extent: tuple[float, float, float, float], gid: str, cmap="gray") -> None:
    artist = ax.imshow(
        image,
        extent=extent,
        origin="upper",
        cmap=cmap,
        aspect="auto",
        interpolation="bilinear",
        zorder=10,
    )
    base.add_gid(artist, gid)


def draw_inputs(ax, assets: dict[str, np.ndarray]) -> None:
    for (key, label, color), y in zip(base.MODALITIES, LANE_Y):
        extent = (0.052, 0.094, y - 0.032, y + 0.032)
        draw_image(ax, assets[key], extent, f"input_{key}")
        border = Rectangle(
            (extent[0], extent[2]),
            extent[1] - extent[0],
            extent[3] - extent[2],
            fill=False,
            edgecolor=color,
            linewidth=1.15,
            zorder=11,
        )
        ax.add_patch(border)
        base.add_gid(border, f"input_{key}_border")
        base.add_text(ax, 0.045, y, label, f"input_{key}_label", fontsize=5.5, color=color, weight="bold", ha="right")
        base.arrow(ax, (0.096, y), (0.118, y), f"input_{key}_route", color=color, linewidth=0.9, mutation_scale=4.6)


def draw_feature_tile(ax, x: float, y: float, stage: int, color: str, gid: str) -> None:
    widths = (0.022, 0.021, 0.020, 0.019, 0.018, 0.017)
    heights = (0.029, 0.028, 0.027, 0.026, 0.025, 0.024)
    width = widths[stage]
    height = heights[stage]
    base.rounded_box(
        ax,
        x - width / 2,
        y - height / 2,
        width,
        height,
        gid,
        facecolor=base.ENCODER_FACE,
        edgecolor=color,
        linewidth=0.85,
        rounding=0.0035,
        zorder=10,
    )
    stripe = Rectangle(
        (x - width / 2 + 0.003, y - height / 2 + 0.003),
        0.0028,
        height - 0.006,
        facecolor=color,
        edgecolor="none",
        zorder=11,
    )
    ax.add_patch(stripe)
    base.add_gid(stripe, f"{gid}_stripe")


def draw_graph_bridge(ax, x: float, stage: str) -> None:
    patch = base.rounded_box(
        ax,
        x - 0.023,
        0.445,
        0.046,
        0.300,
        f"fg_gim_{stage}",
        facecolor=base.FUSION_GREEN_LIGHT,
        edgecolor=base.FUSION_GREEN,
        linewidth=0.75,
        rounding=0.010,
        zorder=2,
    )
    patch.set_alpha(0.72)

    for lane_index, y in enumerate(LANE_Y):
        left = (x - 0.009, y)
        right = (x + 0.009, y)
        for side_index, point in enumerate((left, right)):
            node = Circle(point, 0.0033, facecolor="white", edgecolor=base.FUSION_GREEN, linewidth=0.55, zorder=5)
            ax.add_patch(node)
            base.add_gid(node, f"fg_gim_{stage}_node_{lane_index}_{side_index}")
        if lane_index < len(LANE_Y) - 1:
            next_y = LANE_Y[lane_index + 1]
            for edge_index, (source, target) in enumerate(((left, (x + 0.009, next_y)), (right, (x - 0.009, next_y)))):
                line = ax.plot(
                    [source[0], target[0]],
                    [source[1], target[1]],
                    color=base.FUSION_GREEN,
                    linewidth=0.38,
                    alpha=0.55,
                    zorder=3,
                )[0]
                base.add_gid(line, f"fg_gim_{stage}_edge_{lane_index}_{edge_index}")
    base.add_text(ax, x, 0.423, "FG-GIM", f"fg_gim_{stage}_label", fontsize=5.0, color=base.FUSION_GREEN, weight="bold")


def draw_encoder(ax) -> None:
    base.add_text(ax, 0.302, 0.914, "Shared encoder ×4", "encoder_heading", fontsize=6.4, weight="bold", color=base.ENCODER_EDGE)
    for stage, x in enumerate(ENCODER_X):
        base.add_text(ax, x, 0.858, f"L{stage + 1}", f"encoder_stage_{stage + 1}", fontsize=5.8, weight="bold")
        for (key, _, color), y in zip(base.MODALITIES, LANE_Y):
            draw_feature_tile(ax, x, y, stage, color, f"encoder_{key}_L{stage + 1}")
            if stage < len(ENCODER_X) - 1:
                next_x = ENCODER_X[stage + 1]
                base.arrow(
                    ax,
                    (x + 0.013, y),
                    (next_x - 0.013, y),
                    f"encoder_{key}_L{stage + 1}_to_L{stage + 2}",
                    color=color,
                    linewidth=0.78,
                    mutation_scale=4.2,
                    zorder=7,
                )
    for x, stage in zip(ENCODER_X[2:5], ("L3", "L4", "L5")):
        draw_graph_bridge(ax, x, stage)


def draw_skip_routes(ax) -> None:
    for encoder_index, decoder_index in enumerate((5, 4, 3, 2, 1)):
        start_x = ENCODER_X[encoder_index]
        end_x = DECODER_X[decoder_index]
        start_y = 0.812
        peak_y = 0.895 - encoder_index * 0.014
        end_y = 0.614 + decoder_index * 0.003
        path = MplPath(
            [(start_x, start_y), (start_x + 0.035, peak_y), (end_x - 0.045, peak_y), (end_x, end_y)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
        )
        route = FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            mutation_scale=4.4,
            color="#BDC9D4",
            linewidth=0.54,
            zorder=1,
        )
        ax.add_patch(route)
        base.add_gid(route, f"skip_L{encoder_index + 1}_D{decoder_index}")
        concat = Circle((start_x, start_y), 0.0068, facecolor="white", edgecolor="#91A2B3", linewidth=0.65, zorder=12)
        ax.add_patch(concat)
        base.add_gid(concat, f"concat_L{encoder_index + 1}")
        base.add_text(ax, start_x, start_y, "C", f"concat_L{encoder_index + 1}_label", fontsize=4.2, weight="bold", color="#657789")


def draw_nucleus(ax) -> None:
    vertices = np.asarray(
        [
            (0.512, 0.700),
            (0.531, 0.775),
            (0.585, 0.775),
            (0.606, 0.700),
            (0.606, 0.490),
            (0.585, 0.415),
            (0.531, 0.415),
            (0.512, 0.490),
        ]
    )
    nucleus = Polygon(
        vertices,
        closed=True,
        facecolor=base.GLOBAL_GOLD_LIGHT,
        edgecolor=base.GLOBAL_GOLD,
        linewidth=1.05,
        zorder=10,
    )
    ax.add_patch(nucleus)
    base.add_gid(nucleus, "cg_gfm")

    target_y = (0.690, 0.625, 0.560, 0.495)
    for (key, _, color), source_y, end_y in zip(base.MODALITIES, LANE_Y, target_y):
        base.bezier_arrow(
            ax,
            [(0.480, source_y), (0.492, source_y), (0.500, end_y), (0.516, end_y)],
            f"{key}_to_cg_gfm",
            color=color,
            linewidth=0.9,
            mutation_scale=4.4,
            zorder=8,
        )

    token_x = (0.535, 0.550, 0.565, 0.580)
    token_y = (0.625, 0.595, 0.565, 0.535)
    for row_index, (row_y, (_, _, color)) in enumerate(zip(token_y, base.MODALITIES)):
        for column_index, column_x in enumerate(token_x):
            dot = Circle((column_x, row_y), 0.0027, facecolor=color, edgecolor="none", zorder=12)
            ax.add_patch(dot)
            base.add_gid(dot, f"cg_token_{row_index}_{column_index}")
    for source, target in ((0, 15), (3, 12), (4, 11), (7, 8)):
        source_row, source_col = divmod(source, 4)
        target_row, target_col = divmod(target, 4)
        line = ax.plot(
            [token_x[source_col], token_x[target_col]],
            [token_y[source_row], token_y[target_row]],
            color=base.GLOBAL_GOLD,
            linewidth=0.38,
            alpha=0.5,
            zorder=11,
        )[0]
        base.add_gid(line, f"cg_edge_{source}_{target}")
    base.add_text(ax, 0.559, 0.735, "CG-GFM", "cg_gfm_label", fontsize=6.4, weight="bold", color="#805A13")


def decoder_tile(ax, x: float, index: int) -> tuple[float, float]:
    width = 0.020 + index * 0.001
    height = 0.032 + index * 0.006
    fraction = index / 5.0
    face = (0.96 - 0.12 * fraction, 0.82 - 0.22 * fraction, 0.72 - 0.26 * fraction)
    base.rounded_box(
        ax,
        x - width / 2,
        0.585 - height / 2,
        width,
        height,
        f"decoder_D{index}",
        facecolor=face,
        edgecolor=base.DECODER_EDGE,
        linewidth=0.85,
        rounding=0.0035,
        zorder=12,
    )
    base.add_text(ax, x, 0.585 - height / 2 - 0.022, f"D{index}", f"decoder_D{index}_label", fontsize=5.2, weight="bold", color=base.DECODER_EDGE)
    return width, height


def draw_decoder(ax) -> None:
    base.add_text(ax, 0.795, 0.790, "Shared decoder", "decoder_heading", fontsize=6.4, weight="bold", color=base.DECODER_EDGE)
    sizes = [decoder_tile(ax, x, index) for index, x in enumerate(DECODER_X)]
    base.arrow(ax, (0.606, 0.585), (0.627, 0.585), "cg_gfm_to_D0", color=base.GLOBAL_GOLD, linewidth=0.9, mutation_scale=4.8)
    for index in range(5):
        width, _ = sizes[index]
        next_width, _ = sizes[index + 1]
        base.arrow(
            ax,
            (DECODER_X[index] + width / 2 + 0.003, 0.585),
            (DECODER_X[index + 1] - next_width / 2 - 0.003, 0.585),
            f"decoder_D{index}_D{index + 1}",
            color=base.DECODER_EDGE,
            linewidth=0.76,
            mutation_scale=4.6,
        )


def frequency_route(ax, source: int, target: int, dip_y: float, number: int) -> None:
    source_x = DECODER_X[source]
    target_x = DECODER_X[target]
    points = [
        (source_x, 0.558),
        (source_x + 0.036, dip_y),
        (target_x - 0.040, dip_y),
        (target_x, 0.550),
    ]
    path = MplPath(points, [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    carrier = PathPatch(path, fill=False, color=base.FREQUENCY_LIGHT, linewidth=4.2, alpha=0.92, zorder=5, capstyle="round")
    ax.add_patch(carrier)
    base.add_gid(carrier, f"fdfm_{source}_{target}_carrier")
    detail = FancyArrowPatch(
        path=path,
        arrowstyle="-|>",
        mutation_scale=5.3,
        color=base.FREQUENCY_RED,
        linewidth=0.85,
        linestyle=(0, (2.0, 1.4)),
        zorder=7,
    )
    ax.add_patch(detail)
    base.add_gid(detail, f"fdfm_{source}_{target}_detail")
    marker = Circle(((source_x + target_x) / 2, dip_y + 0.010), 0.0070, facecolor="white", edgecolor=base.FREQUENCY_RED, linewidth=0.7, zorder=14)
    ax.add_patch(marker)
    base.add_gid(marker, f"fdfm_marker_{number}")
    base.add_text(ax, (source_x + target_x) / 2, dip_y + 0.010, str(number), f"fdfm_marker_{number}_label", fontsize=4.2, color=base.FREQUENCY_RED, weight="bold")


def draw_frequency_routes(ax) -> None:
    frequency_route(ax, 0, 3, 0.485, 1)
    frequency_route(ax, 1, 4, 0.445, 2)
    frequency_route(ax, 2, 5, 0.405, 3)


def draw_output(ax) -> tuple[float, float]:
    base.arrow(ax, (0.934, 0.585), (0.949, 0.585), "D5_to_head", color=base.INK, linewidth=0.75, mutation_scale=4.6)
    head = Rectangle((0.950, 0.548), 0.011, 0.074, facecolor="#CDB6D8", edgecolor=base.OUTPUT_PURPLE, linewidth=0.9, zorder=12)
    ax.add_patch(head)
    base.add_gid(head, "output_head")
    base.arrow(ax, (0.962, 0.585), (0.980, 0.585), "head_to_output", color=base.OUTPUT_PURPLE, linewidth=0.75, mutation_scale=4.6)
    return 0.980, 0.585


def robust_display(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(values)
    if mask is not None:
        finite &= mask.astype(bool)
    selected = values[finite]
    if selected.size == 0:
        return np.zeros_like(values)
    low, high = np.percentile(selected, (1.0, 99.5))
    if high <= low:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def crop_bounds(mask: np.ndarray, padding: int = 8) -> tuple[slice, slice]:
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        return slice(0, mask.shape[0]), slice(0, mask.shape[1])
    y0, x0 = coordinates.min(axis=0)
    y1, x1 = coordinates.max(axis=0) + 1
    y0 = max(0, int(y0) - padding)
    x0 = max(0, int(x0) - padding)
    y1 = min(mask.shape[0], int(y1) + padding)
    x1 = min(mask.shape[1], int(x1) + padding)
    side = max(y1 - y0, x1 - x0)
    cy = (y0 + y1) // 2
    cx = (x0 + x1) // 2
    y0 = max(0, min(mask.shape[0] - side, cy - side // 2))
    x0 = max(0, min(mask.shape[1] - side, cx - side // 2))
    return slice(y0, y0 + side), slice(x0, x0 + side)


def segmentation_rgb(flair: np.ndarray, prediction: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    background = robust_display(flair, brain_mask)
    rgb = np.repeat(background[..., None], 3, axis=-1)
    colors = {
        1: np.asarray((0.93, 0.30, 0.28)),
        2: np.asarray((0.25, 0.78, 0.48)),
        3: np.asarray((0.98, 0.84, 0.18)),
    }
    for label, color in colors.items():
        region = prediction == label
        rgb[region] = 0.30 * rgb[region] + 0.70 * color
    return np.clip(rgb, 0.0, 1.0)


def draw_training_inference(ax, uncertainty: dict[str, np.ndarray]) -> None:
    base.add_text(ax, 0.025, 0.347, "(b) Training / inference", "panel_b_label", fontsize=6.2, weight="bold", ha="left")
    base.rounded_box(
        ax,
        0.175,
        0.294,
        0.105,
        0.044,
        "uahl_box",
        facecolor="#FFF4F2",
        edgecolor=base.FREQUENCY_RED,
        linewidth=0.75,
        rounding=0.009,
        zorder=8,
    )
    base.add_text(ax, 0.2275, 0.316, "Train · UAHL", "uahl_label", fontsize=5.8, weight="bold", color=base.FREQUENCY_RED)

    divider = ax.plot([0.330, 0.330], [0.282, 0.347], color="#D4DAE0", linewidth=0.65)[0]
    base.add_gid(divider, "training_inference_divider")

    base.rounded_box(
        ax,
        0.390,
        0.294,
        0.085,
        0.044,
        "mc_box",
        facecolor="#F1ECF5",
        edgecolor=base.OUTPUT_PURPLE,
        linewidth=0.75,
        rounding=0.009,
        zorder=8,
    )
    base.add_text(ax, 0.4325, 0.316, "Infer · MC × T", "mc_label", fontsize=5.6, weight="bold", color=base.OUTPUT_PURPLE)
    base.arrow(ax, (0.480, 0.316), (0.535, 0.316), "mc_to_outputs", color="#A9B2BB", linewidth=0.65, mutation_scale=4.5)

    brain = uncertainty["brain_mask"].astype(bool)
    crop = crop_bounds(brain)
    flair = uncertainty["flair"][crop]
    prediction = uncertainty["ours__pred"][crop]
    brain_crop = brain[crop]
    segmentation = segmentation_rgb(flair, prediction, brain_crop)
    epistemic = robust_display(uncertainty["ours__epistemic_uncertainty"][crop], brain_crop)
    aleatoric = robust_display(uncertainty["ours__aleatoric_uncertainty"][crop], brain_crop)

    items = (
        (segmentation, "Seg.", None, 0.545),
        (epistemic, r"$U_{epi}$", "inferno", 0.675),
        (aleatoric, r"$U_{ale}$", "inferno", 0.805),
    )
    for image, label, cmap, x in items:
        extent = (x, x + 0.052, 0.287, 0.339)
        draw_image(ax, image, extent, f"inference_{label}", cmap=cmap)
        border = Rectangle(
            (extent[0], extent[2]),
            extent[1] - extent[0],
            extent[3] - extent[2],
            fill=False,
            edgecolor="#6F7A85",
            linewidth=0.55,
            zorder=11,
        )
        ax.add_patch(border)
        base.add_gid(border, f"inference_{label}_border")
        base.add_text(ax, x + 0.026, 0.278, label, f"inference_{label}_label", fontsize=5.1, weight="bold")


def legend_tile(ax, x: float, y: float, face: str, edge: str, gid: str) -> None:
    patch = Rectangle((x, y - 0.014), 0.010, 0.028, facecolor=face, edgecolor=edge, linewidth=0.8, zorder=8)
    ax.add_patch(patch)
    base.add_gid(patch, gid)


def draw_operator_legend(ax) -> None:
    y = 0.193
    legend_tile(ax, 0.035, y, base.ENCODER_FACE, base.ENCODER_EDGE, "legend_conv")
    base.add_text(ax, 0.050, y, r"Conv$^3$–IN–LeakyReLU", "legend_conv_label", fontsize=5.1, ha="left")

    legend_tile(ax, 0.205, y, "#A6B0BD", "#566270", "legend_down")
    base.add_text(ax, 0.220, y, "stride-2 Conv", "legend_down_label", fontsize=5.1, ha="left")

    legend_tile(ax, 0.335, y, base.DECODER_LIGHT, base.DECODER_EDGE, "legend_up")
    base.add_text(ax, 0.350, y, r"trilinear upsample + Conv$^3$", "legend_up_label", fontsize=5.1, ha="left")

    concat = Circle((0.565, y), 0.008, facecolor="white", edgecolor="#657789", linewidth=0.75, zorder=8)
    ax.add_patch(concat)
    base.add_gid(concat, "legend_concat")
    base.add_text(ax, 0.565, y, "C", "legend_concat_symbol", fontsize=4.5, weight="bold", color="#657789")
    base.add_text(ax, 0.578, y, "modality concat.", "legend_concat_label", fontsize=5.1, ha="left")

    skip = ax.plot([0.705, 0.735], [y, y], color="#AAB8C5", linewidth=0.75, linestyle=(0, (2.2, 1.8)))[0]
    base.add_gid(skip, "legend_skip")
    base.add_text(ax, 0.742, y, "skip connection", "legend_skip_label", fontsize=5.1, ha="left")

    legend_tile(ax, 0.875, y, "#CDB6D8", base.OUTPUT_PURPLE, "legend_output")
    base.add_text(ax, 0.890, y, r"1$^3$ Conv → logits", "legend_output_label", fontsize=5.1, ha="left")


def draw_module_legend(ax) -> None:
    y = 0.095
    base.rounded_box(
        ax,
        0.035,
        y - 0.017,
        0.050,
        0.034,
        "legend_fg_box",
        facecolor=base.FUSION_GREEN_LIGHT,
        edgecolor=base.FUSION_GREEN,
        linewidth=0.75,
        rounding=0.007,
        zorder=8,
    )
    base.add_text(ax, 0.060, y, "FG-GIM", "legend_fg_symbol", fontsize=4.7, weight="bold", color=base.FUSION_GREEN)
    base.add_text(ax, 0.092, y, "Fine-grained Graph Interaction", "legend_fg_name", fontsize=5.0, weight="bold", ha="left")

    hexagon = Polygon(
        np.asarray(((0.338, y), (0.348, y + 0.017), (0.373, y + 0.017), (0.383, y), (0.373, y - 0.017), (0.348, y - 0.017))),
        closed=True,
        facecolor=base.GLOBAL_GOLD_LIGHT,
        edgecolor=base.GLOBAL_GOLD,
        linewidth=0.75,
        zorder=8,
    )
    ax.add_patch(hexagon)
    base.add_gid(hexagon, "legend_cg_symbol")
    base.add_text(ax, 0.3605, y, "CG", "legend_cg_short", fontsize=4.5, weight="bold", color="#805A13")
    base.add_text(ax, 0.392, y, "Coarse-grained Global Fusion", "legend_cg_name", fontsize=5.0, weight="bold", ha="left")

    route = ax.plot([0.665, 0.705], [y, y], color=base.FREQUENCY_LIGHT, linewidth=4.2, solid_capstyle="round", zorder=7)[0]
    base.add_gid(route, "legend_fdfm_carrier")
    detail = ax.plot([0.665, 0.705], [y, y], color=base.FREQUENCY_RED, linewidth=0.8, linestyle=(0, (2.0, 1.4)), zorder=8)[0]
    base.add_gid(detail, "legend_fdfm_detail")
    base.add_text(ax, 0.715, y + 0.009, "FDFM · Frequency-decoupled Fusion", "legend_fdfm_name", fontsize=5.0, weight="bold", ha="left")
    base.add_text(ax, 0.715, y - 0.011, "(1) 0→3   (2) 1→4   (3) 2→5", "legend_fdfm_note", fontsize=4.4, color=base.MUTED, ha="left")


def draw_legend(ax) -> None:
    base.add_text(ax, 0.025, 0.255, "(b) Legend", "panel_b_label", fontsize=6.2, weight="bold", ha="left")
    draw_operator_legend(ax)
    divider = ax.plot([0.025, 0.975], [0.150, 0.150], color="#E1E5E9", linewidth=0.55)[0]
    base.add_gid(divider, "legend_divider")
    draw_module_legend(ax)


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
    fig = plt.figure(
        figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH),
        facecolor="white",
    )
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    panel(ax, 0.010, 0.290, 0.980, 0.685, "panel_a", PANEL_A)
    panel(ax, 0.010, 0.018, 0.980, 0.260, "panel_b", PANEL_C)
    base.add_text(ax, 0.025, 0.950, "(a) Overall architecture", "panel_a_label", fontsize=6.4, weight="bold", ha="left")

    draw_skip_routes(ax)
    draw_inputs(ax, assets)
    draw_encoder(ax)
    draw_nucleus(ax)
    draw_decoder(ax)
    draw_frequency_routes(ax)
    draw_output(ax)
    draw_legend(ax)
    return fig


def export_figure(fig: Figure, output_dir: Path, stem: str, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "svg": output_dir / f"{stem}.svg",
        "pdf": output_dir / f"{stem}.pdf",
        "png": output_dir / f"{stem}.png",
        "tiff": output_dir / f"{stem}.tiff",
    }
    metadata = {
        "Title": "DG-CMFNet compact braided-stream architecture",
        "Description": "Compact network schematic with a dedicated operator and module legend",
        "Creator": "Python / Matplotlib",
    }
    fig.savefig(paths["svg"], format="svg", metadata=metadata)
    fig.savefig(
        paths["pdf"],
        format="pdf",
        metadata={"Title": metadata["Title"], "Subject": metadata["Description"], "Creator": metadata["Creator"]},
    )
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
        default=repo_root / "Paper/figures/dgcmfnet_braided_stream_legend",
    )
    parser.add_argument("--stem", default="dgcmfnet_braided_stream_legend")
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
