#!/usr/bin/env python3
"""Draw the DG-CMFNet braided-stream architecture concept.

Figure contract
---------------
Core conclusion: DG-CMFNet preserves four modality streams while adding local
graph bridges, a global fusion nucleus, and frequency-guided reconstruction.
Archetype: schematic-led hero panel.
Export: 190 x 96 mm; editable SVG/PDF, PNG preview, and 600 dpi TIFF.

The drawing is intentionally independent of the earlier U-shaped and banded
architecture figures. It uses real, globally processed MRI thumbnails but
keeps the network itself fully vector based.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath


MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 190.0
FIGURE_HEIGHT_MM = 96.0
PREVIEW_WIDTH_PX = 2244

INK = "#18212B"
MUTED = "#6E7A86"
LIGHT_INK = "#A8B3BE"
PAPER = "#FFFFFF"
ENCODER_FACE = "#EFF3F7"
ENCODER_EDGE = "#46617E"
FUSION_GREEN = "#4D8B64"
FUSION_GREEN_LIGHT = "#E3F1E5"
GLOBAL_GOLD = "#C48A19"
GLOBAL_GOLD_LIGHT = "#FFF0BF"
DECODER_EDGE = "#8B4F35"
DECODER_LIGHT = "#F4D2BD"
FREQUENCY_RED = "#DF514C"
FREQUENCY_LIGHT = "#FAD9D5"
OUTPUT_PURPLE = "#76558A"

MODALITIES = (
    ("t1", "T1", "#5B8FC2"),
    ("t1ce", "T1ce", "#52AA98"),
    ("t2", "T2", "#A984C4"),
    ("flair", "FLAIR", "#8D9AA7"),
)
LANE_Y = (0.680, 0.570, 0.460, 0.350)
ENCODER_X = (0.145, 0.213, 0.281, 0.349, 0.417, 0.485)
DECODER_X = (0.655, 0.713, 0.771, 0.829, 0.887, 0.945)


def add_gid(artist, gid: str) -> None:
    artist.set_gid(gid)


def add_text(ax, x: float, y: float, value: str, gid: str, **kwargs) -> None:
    defaults = {
        "fontsize": 6.5,
        "ha": "center",
        "va": "center",
        "color": INK,
        "zorder": 30,
    }
    defaults.update(kwargs)
    artist = ax.text(x, y, value, **defaults)
    add_gid(artist, gid)


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    gid: str,
    *,
    color: str = INK,
    linewidth: float = 0.8,
    mutation_scale: float = 6.0,
    zorder: float = 8,
) -> None:
    artist = FancyArrowPatch(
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
    ax.add_patch(artist)
    add_gid(artist, gid)


def bezier_arrow(
    ax,
    points: list[tuple[float, float]],
    gid: str,
    *,
    color: str,
    linewidth: float,
    mutation_scale: float = 5.5,
    linestyle: str | tuple = "-",
    zorder: float = 4,
) -> None:
    path = MplPath(points, [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    artist = FancyArrowPatch(
        path=path,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(artist)
    add_gid(artist, gid)


def rounded_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    gid: str,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 0.8,
    rounding: float = 0.008,
    zorder: float = 8,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.002,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    add_gid(patch, gid)
    return patch


def draw_header(ax) -> None:
    add_text(ax, 0.025, 0.952, "DG-CMFNet", "title", fontsize=10.0, weight="bold", ha="left")
    add_text(
        ax,
        0.025,
        0.916,
        "Braided multi-modal streams with graph, global and frequency-aware fusion",
        "subtitle",
        fontsize=6.3,
        color=MUTED,
        ha="left",
    )

    arrow(ax, (0.130, 0.862), (0.495, 0.862), "resolution_compress", color=LIGHT_INK, linewidth=0.65)
    arrow(ax, (0.647, 0.862), (0.958, 0.862), "resolution_expand", color=LIGHT_INK, linewidth=0.65)
    add_text(ax, 0.312, 0.882, "shared encoding · progressively compressed", "encoding_scale", fontsize=5.4, color=MUTED)
    add_text(ax, 0.804, 0.882, "shared decoding · progressively reconstructed", "decoding_scale", fontsize=5.4, color=MUTED)


def draw_mri(ax, image: np.ndarray, y: float, label: str, color: str, gid: str) -> None:
    extent = (0.033, 0.081, y - 0.039, y + 0.039)
    image_artist = ax.imshow(
        image,
        cmap="gray",
        origin="upper",
        extent=extent,
        zorder=10,
        interpolation="bilinear",
        aspect="auto",
    )
    add_gid(image_artist, f"{gid}_image")
    border = Rectangle(
        (extent[0], extent[2]),
        extent[1] - extent[0],
        extent[3] - extent[2],
        fill=False,
        edgecolor=color,
        linewidth=1.3,
        zorder=11,
    )
    ax.add_patch(border)
    add_gid(border, f"{gid}_border")
    add_text(
        ax,
        0.057,
        y + 0.050,
        label,
        f"{gid}_label",
        fontsize=5.8,
        color=color,
        weight="bold",
    )


def draw_inputs(ax, assets: dict[str, np.ndarray]) -> None:
    add_text(ax, 0.057, 0.792, "registered MRI", "input_heading", fontsize=5.8, weight="bold", color=MUTED)
    for (key, label, color), y in zip(MODALITIES, LANE_Y):
        draw_mri(ax, assets[key], y, label, color, key)
        arrow(ax, (0.083, y), (0.129, y), f"{key}_to_encoder", color=color, linewidth=1.0, mutation_scale=5.0)


def draw_feature_tile(ax, x: float, y: float, stage: int, color: str, gid: str) -> None:
    widths = (0.022, 0.021, 0.020, 0.019, 0.018, 0.017)
    heights = (0.034, 0.032, 0.030, 0.028, 0.026, 0.024)
    width = widths[stage]
    height = heights[stage]
    rounded_box(
        ax,
        x - width / 2,
        y - height / 2,
        width,
        height,
        gid,
        facecolor=ENCODER_FACE,
        edgecolor=color,
        linewidth=0.9,
        rounding=0.004,
        zorder=10,
    )
    inner = Rectangle(
        (x - width / 2 + 0.003, y - height / 2 + 0.003),
        0.003,
        height - 0.006,
        facecolor=color,
        edgecolor="none",
        alpha=0.8,
        zorder=11,
    )
    ax.add_patch(inner)
    add_gid(inner, f"{gid}_modality_stripe")


def draw_shared_encoder(ax) -> None:
    add_text(ax, 0.313, 0.818, "ONE ENCODER · FOUR PASSES · SHARED WEIGHTS", "encoder_heading", fontsize=6.1, weight="bold", color=ENCODER_EDGE)
    channels = (8, 16, 32, 64, 128, 256)

    for stage, x in enumerate(ENCODER_X):
        add_text(ax, x, 0.782, f"L{stage + 1}", f"encoder_L{stage + 1}_label", fontsize=6.0, weight="bold")
        add_text(ax, x, 0.755, str(channels[stage]), f"encoder_L{stage + 1}_channels", fontsize=5.0, color=MUTED)
        for modality_index, ((key, _, color), y) in enumerate(zip(MODALITIES, LANE_Y)):
            draw_feature_tile(ax, x, y, stage, color, f"encoder_L{stage + 1}_{key}")
            if stage < len(ENCODER_X) - 1:
                next_x = ENCODER_X[stage + 1]
                arrow(
                    ax,
                    (x + 0.013, y),
                    (next_x - 0.013, y),
                    f"encoder_{key}_L{stage + 1}_to_L{stage + 2}",
                    color=color,
                    linewidth=0.85,
                    mutation_scale=4.5,
                    zorder=7,
                )

    add_text(ax, 0.506, 0.755, "channels / modality", "encoder_channel_note", fontsize=4.8, color=MUTED, ha="left")


def graph_curve(ax, start: tuple[float, float], end: tuple[float, float], gid: str) -> None:
    control_x = start[0] + (end[0] - start[0]) * 0.55
    path = MplPath(
        [start, (control_x, start[1]), (control_x, end[1]), end],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    artist = PathPatch(path, fill=False, color=FUSION_GREEN, linewidth=0.45, alpha=0.55, zorder=4)
    ax.add_patch(artist)
    add_gid(artist, gid)


def draw_fg_gim_bridge(ax, x: float, stage_label: str) -> None:
    rounded_box(
        ax,
        x - 0.023,
        0.312,
        0.046,
        0.406,
        f"fg_gim_{stage_label}_field",
        facecolor=FUSION_GREEN_LIGHT,
        edgecolor=FUSION_GREEN,
        linewidth=0.8,
        rounding=0.012,
        zorder=2,
    ).set_alpha(0.72)

    node_x = (x - 0.010, x + 0.010)
    node_positions: list[tuple[float, float]] = []
    for lane_index, y in enumerate(LANE_Y):
        for side_index, nx in enumerate(node_x):
            node = Circle((nx, y), 0.0042, facecolor=PAPER, edgecolor=FUSION_GREEN, linewidth=0.7, zorder=6)
            ax.add_patch(node)
            add_gid(node, f"fg_gim_{stage_label}_node_{lane_index}_{side_index}")
            node_positions.append((nx, y))

    edge_pairs = ((0, 3), (2, 5), (4, 7), (1, 4), (3, 6), (0, 7))
    for edge_index, (source_index, target_index) in enumerate(edge_pairs):
        graph_curve(
            ax,
            node_positions[source_index],
            node_positions[target_index],
            f"fg_gim_{stage_label}_edge_{edge_index}",
        )

    add_text(ax, x, 0.287, "FG-GIM", f"fg_gim_{stage_label}_label", fontsize=5.5, color=FUSION_GREEN, weight="bold")
    add_text(ax, x, 0.265, "8³ local graph", f"fg_gim_{stage_label}_note", fontsize=4.5, color=MUTED)


def draw_graph_bridges(ax) -> None:
    for x, label in zip(ENCODER_X[2:5], ("L3", "L4", "L5")):
        draw_fg_gim_bridge(ax, x, label)

    add_text(
        ax,
        0.349,
        0.228,
        "fine-grained cross-modal correspondence",
        "fg_gim_family_caption",
        fontsize=5.2,
        color=FUSION_GREEN,
        weight="bold",
    )


def draw_skip_routes(ax) -> None:
    target_indices = (5, 4, 3, 2, 1)
    peaks = (0.848, 0.829, 0.810, 0.791, 0.772)
    for encoder_index, (decoder_index, peak_y) in enumerate(zip(target_indices, peaks)):
        start_x = ENCODER_X[encoder_index]
        end_x = DECODER_X[decoder_index]
        start_y = 0.735
        end_y = 0.520 + (0.033 + decoder_index * 0.008) / 2 + 0.006
        path = MplPath(
            [(start_x, start_y), (start_x + 0.035, peak_y), (end_x - 0.045, peak_y), (end_x, end_y)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
        )
        artist = FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            mutation_scale=4.8,
            color="#B9C5D0",
            linewidth=0.58,
            zorder=1,
        )
        ax.add_patch(artist)
        add_gid(artist, f"skip_L{encoder_index + 1}_to_D{decoder_index}")

        concat = Circle((start_x, start_y), 0.0080, facecolor=PAPER, edgecolor="#91A2B3", linewidth=0.7, zorder=12)
        ax.add_patch(concat)
        add_gid(concat, f"skip_concat_L{encoder_index + 1}")
        add_text(ax, start_x, start_y, "C", f"skip_concat_L{encoder_index + 1}_label", fontsize=4.7, weight="bold", color="#657789")

    add_text(
        ax,
        0.705,
        0.802,
        "level-aligned modality concat. + skip transfer",
        "skip_caption",
        fontsize=5.0,
        color="#7D8C9B",
    )


def draw_global_nucleus(ax) -> None:
    vertices = np.asarray(
        [
            (0.528, 0.625),
            (0.554, 0.715),
            (0.611, 0.715),
            (0.636, 0.625),
            (0.636, 0.405),
            (0.611, 0.315),
            (0.554, 0.315),
            (0.528, 0.405),
        ]
    )
    nucleus = Polygon(vertices, closed=True, facecolor=GLOBAL_GOLD_LIGHT, edgecolor=GLOBAL_GOLD, linewidth=1.2, zorder=10)
    ax.add_patch(nucleus)
    add_gid(nucleus, "cg_gfm_nucleus")

    input_ports_y = (0.650, 0.570, 0.490, 0.410)
    for (key, _, color), source_y, target_y in zip(MODALITIES, LANE_Y, input_ports_y):
        bezier_arrow(
            ax,
            [(0.497, source_y), (0.510, source_y), (0.518, target_y), (0.533, target_y)],
            f"{key}_L6_to_cg_gfm",
            color=color,
            linewidth=1.0,
            mutation_scale=4.7,
            zorder=8,
        )

    token_x = (0.556, 0.573, 0.590, 0.607)
    token_y = (0.605, 0.575, 0.545, 0.515)
    for row_index, (row_y, (_, _, color)) in enumerate(zip(token_y, MODALITIES)):
        for column_index, column_x in enumerate(token_x):
            token = Circle((column_x, row_y), 0.0030, facecolor=color, edgecolor="none", alpha=0.85, zorder=13)
            ax.add_patch(token)
            add_gid(token, f"cg_gfm_token_{row_index}_{column_index}")

    for edge_index, (source, target) in enumerate(((0, 15), (3, 12), (4, 11), (7, 8), (1, 14))):
        source_row, source_col = divmod(source, 4)
        target_row, target_col = divmod(target, 4)
        line = ax.plot(
            [token_x[source_col], token_x[target_col]],
            [token_y[source_row], token_y[target_row]],
            color=GLOBAL_GOLD,
            linewidth=0.4,
            alpha=0.45,
            zorder=11,
        )[0]
        add_gid(line, f"cg_gfm_token_edge_{edge_index}")

    add_text(ax, 0.582, 0.660, "CG-GFM", "cg_gfm_label", fontsize=7.2, weight="bold", color="#815B12")
    add_text(ax, 0.582, 0.465, "global token interaction", "cg_gfm_note_1", fontsize=5.0, color="#815B12")
    add_text(ax, 0.582, 0.440, "2 blocks · 8 heads", "cg_gfm_note_2", fontsize=4.7, color=MUTED)
    add_text(ax, 0.582, 0.350, "four streams → one fused latent", "cg_gfm_output_note", fontsize=4.8, color="#815B12", weight="bold")


def draw_decoder_tile(ax, x: float, index: int) -> tuple[float, float]:
    height = 0.034 + index * 0.008
    width = 0.021 + index * 0.001
    color_fraction = index / 5.0
    face = (
        0.96 - 0.12 * color_fraction,
        0.82 - 0.22 * color_fraction,
        0.72 - 0.26 * color_fraction,
    )
    rounded_box(
        ax,
        x - width / 2,
        0.520 - height / 2,
        width,
        height,
        f"decoder_D{index}",
        facecolor=face,
        edgecolor=DECODER_EDGE,
        linewidth=0.9,
        rounding=0.004,
        zorder=12,
    )
    add_text(ax, x, 0.520 - height / 2 - 0.026, f"D{index}", f"decoder_D{index}_label", fontsize=5.8, weight="bold", color=DECODER_EDGE)
    return width, height


def draw_decoder(ax) -> None:
    add_text(ax, 0.805, 0.742, "FUSED DECODER STREAM", "decoder_heading", fontsize=6.1, weight="bold", color=DECODER_EDGE)
    tile_sizes = [draw_decoder_tile(ax, x, index) for index, x in enumerate(DECODER_X)]
    for index in range(len(DECODER_X) - 1):
        width, _ = tile_sizes[index]
        next_width, _ = tile_sizes[index + 1]
        arrow(
            ax,
            (DECODER_X[index] + width / 2 + 0.003, 0.520),
            (DECODER_X[index + 1] - next_width / 2 - 0.003, 0.520),
            f"decoder_D{index}_to_D{index + 1}",
            color=DECODER_EDGE,
            linewidth=0.85,
            mutation_scale=5.0,
            zorder=9,
        )

    arrow(ax, (0.636, 0.520), (0.641, 0.520), "cg_gfm_to_D0", color=GLOBAL_GOLD, linewidth=1.0, mutation_scale=5.5, zorder=9)


def draw_frequency_route(ax, source_index: int, target_index: int, dip_y: float, number: int) -> None:
    source_x = DECODER_X[source_index]
    target_x = DECODER_X[target_index]
    start_y = 0.490 - source_index * 0.003
    end_y = 0.490 - target_index * 0.003
    points = [
        (source_x, start_y),
        (source_x + 0.040, dip_y),
        (target_x - 0.045, dip_y),
        (target_x, end_y),
    ]
    path = MplPath(points, [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    low = PathPatch(path, fill=False, color=FREQUENCY_LIGHT, linewidth=5.0, alpha=0.9, zorder=5, capstyle="round")
    ax.add_patch(low)
    add_gid(low, f"fdfm_D{source_index}_D{target_index}_low_frequency")

    high = FancyArrowPatch(
        path=path,
        arrowstyle="-|>",
        mutation_scale=6.0,
        color=FREQUENCY_RED,
        linewidth=0.95,
        linestyle=(0, (2.0, 1.4)),
        zorder=7,
    )
    ax.add_patch(high)
    add_gid(high, f"fdfm_D{source_index}_D{target_index}_high_frequency")

    marker_x = (source_x + target_x) / 2
    marker_y = dip_y + 0.012
    marker = Circle((marker_x, marker_y), 0.0090, facecolor=PAPER, edgecolor=FREQUENCY_RED, linewidth=0.8, zorder=14)
    ax.add_patch(marker)
    add_gid(marker, f"fdfm_route_{number}_marker")
    add_text(ax, marker_x, marker_y, str(number), f"fdfm_route_{number}_label", fontsize=5.0, color=FREQUENCY_RED, weight="bold")


def draw_frequency_guidance(ax) -> None:
    draw_frequency_route(ax, 0, 3, 0.390, 1)
    draw_frequency_route(ax, 1, 4, 0.340, 2)
    draw_frequency_route(ax, 2, 5, 0.290, 3)
    add_text(ax, 0.810, 0.235, "FDFM · CROSS-SCALE FREQUENCY GUIDANCE", "fdfm_heading", fontsize=5.8, color=FREQUENCY_RED, weight="bold")
    add_text(ax, 0.810, 0.210, "(1) D0→D3    (2) D1→D4    (3) D2→D5", "fdfm_mapping", fontsize=5.1, color="#8D5551")

    low_sample = ax.plot([0.695, 0.725], [0.175, 0.175], color=FREQUENCY_LIGHT, linewidth=5.0, solid_capstyle="round", zorder=5)[0]
    add_gid(low_sample, "fdfm_key_low_sample")
    high_sample = ax.plot([0.695, 0.725], [0.175, 0.175], color=FREQUENCY_RED, linewidth=0.95, linestyle=(0, (2.0, 1.4)), zorder=6)[0]
    add_gid(high_sample, "fdfm_key_high_sample")
    add_text(ax, 0.735, 0.175, "low-frequency semantic carrier + gated high-frequency detail", "fdfm_key", fontsize=4.7, color=MUTED, ha="left")


def draw_output(ax) -> None:
    arrow(ax, (0.959, 0.520), (0.970, 0.520), "D5_to_output_head", color=INK, linewidth=0.8, mutation_scale=5.0)
    head = Rectangle((0.971, 0.476), 0.012, 0.088, facecolor="#CDB6D8", edgecolor=OUTPUT_PURPLE, linewidth=1.0, zorder=12)
    ax.add_patch(head)
    add_gid(head, "output_head")
    add_text(ax, 0.977, 0.590, "1×1×1", "output_conv_label", fontsize=4.7, color=OUTPUT_PURPLE, weight="bold")
    arrow(ax, (0.984, 0.520), (0.995, 0.520), "output_to_segmentation", color=OUTPUT_PURPLE, linewidth=0.8, mutation_scale=5.0)
    add_text(ax, 0.986, 0.445, "4-class logits", "output_logits_label", fontsize=4.8, color=OUTPUT_PURPLE, ha="right")


def draw_method_ports(ax) -> None:
    rounded_box(
        ax,
        0.220,
        0.075,
        0.178,
        0.055,
        "training_port",
        facecolor="#F7F8FA",
        edgecolor="#A5AFB9",
        linewidth=0.7,
        rounding=0.010,
        zorder=8,
    )
    add_text(ax, 0.309, 0.108, "TRAINING PORT", "training_port_title", fontsize=4.8, color=MUTED, weight="bold")
    add_text(ax, 0.309, 0.087, "UAHL · Dice + focal + entropy", "training_port_note", fontsize=5.0, weight="bold")

    rounded_box(
        ax,
        0.445,
        0.075,
        0.190,
        0.055,
        "inference_port",
        facecolor="#F7F8FA",
        edgecolor="#A5AFB9",
        linewidth=0.7,
        rounding=0.010,
        zorder=8,
    )
    add_text(ax, 0.540, 0.108, "INFERENCE PORT", "inference_port_title", fontsize=4.8, color=MUTED, weight="bold")
    add_text(ax, 0.540, 0.087, "MC dropout · mean + uncertainty", "inference_port_note", fontsize=5.0, weight="bold")

    add_text(ax, 0.025, 0.105, "visual grammar", "visual_grammar_title", fontsize=4.8, color=MUTED, weight="bold", ha="left")
    line = ax.plot([0.025, 0.048], [0.080, 0.080], color=FUSION_GREEN, linewidth=1.5)[0]
    add_gid(line, "key_graph_bridge")
    add_text(ax, 0.053, 0.080, "graph bridge", "key_graph_bridge_label", fontsize=4.7, ha="left")
    line = ax.plot([0.115, 0.138], [0.080, 0.080], color=FREQUENCY_LIGHT, linewidth=5.0, solid_capstyle="round")[0]
    add_gid(line, "key_frequency_carrier")
    add_text(ax, 0.143, 0.080, "frequency route", "key_frequency_route_label", fontsize=4.7, ha="left")


def build_figure(assets: dict[str, np.ndarray]) -> Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )
    fig = plt.figure(
        figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH),
        facecolor=PAPER,
    )
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    draw_header(ax)
    draw_skip_routes(ax)
    draw_inputs(ax, assets)
    draw_shared_encoder(ax)
    draw_graph_bridges(ax)
    draw_global_nucleus(ax)
    draw_decoder(ax)
    draw_frequency_guidance(ax)
    draw_output(ax)
    draw_method_ports(ax)
    return fig


def flatten_rgb(path: Path, *, dpi: int | None = None) -> None:
    from PIL import Image

    with Image.open(path) as image:
        if image.mode != "RGB":
            rgb = Image.new("RGB", image.size, PAPER)
            if "A" in image.getbands():
                rgb.paste(image, mask=image.getchannel("A"))
            else:
                rgb.paste(image)
            if path.suffix.lower() in {".tif", ".tiff"}:
                rgb.save(path, compression="tiff_lzw", dpi=(dpi or 600, dpi or 600))
            else:
                rgb.save(path)


def export_figure(fig: Figure, output_dir: Path, stem: str, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "svg": output_dir / f"{stem}.svg",
        "pdf": output_dir / f"{stem}.pdf",
        "png": output_dir / f"{stem}.png",
        "tiff": output_dir / f"{stem}.tiff",
    }
    metadata = {
        "Title": "DG-CMFNet braided-stream architecture",
        "Description": "Four modality streams with graph bridges, global fusion and frequency guidance",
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
    flatten_rgb(paths["png"])
    flatten_rgb(paths["tiff"], dpi=dpi)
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
        default=repo_root / "Paper/figures/dgcmfnet_braided_stream",
    )
    parser.add_argument("--stem", default="dgcmfnet_braided_stream")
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
