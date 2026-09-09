#!/usr/bin/env python3
"""Draw DG-CMFNet as a scale-by-interaction atlas.

This deliberately avoids the familiar U-shaped block diagram. Four modality
streams travel left-to-right, local graph interaction is shown as cross-lane
weaving, the global bottleneck is a token-mixing lens, and decoder frequency
guidance is shown as long-range semantic arcs. The result is intended as a
publication-ready design exploration, not a replacement for model tests.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Rectangle,
)


ROOT = Path(__file__).resolve().parents[1]
ASSET_FILE = ROOT / "Paper" / "figures" / "assets" / "dgcmfnet_architecture_mri_slices.npz"
OUTPUT_DIR = ROOT / "Paper" / "figures" / "dgcmfnet_scale_granularity_atlas"
OUTPUT_STEM = OUTPUT_DIR / "dgcmfnet_scale_granularity_atlas"

WIDTH_MM = 183
HEIGHT_MM = 126

COLORS = {
    "ink": "#18212B",
    "muted": "#657384",
    "hairline": "#C8D1DB",
    "panel": "#F8FAFC",
    "transport": "#F2F5F8",
    "local": "#EEF7F2",
    "global": "#F4F1FA",
    "encoder": "#496A92",
    "encoder_soft": "#DCE7F2",
    "decoder": "#C9823A",
    "decoder_soft": "#F8E6CF",
    "fg": "#3F8A67",
    "fg_soft": "#DDF0E6",
    "cg": "#7663A5",
    "cg_soft": "#E8E2F4",
    "fdfm": "#D9574F",
    "fdfm_soft": "#F9E1DF",
    "white": "#FFFFFF",
    "black": "#090C10",
}

MODALITIES = (
    ("t1", "T1", "#5B83B4"),
    ("t1ce", "T1ce", "#C06482"),
    ("t2", "T2", "#4E9B91"),
    ("flair", "FLAIR", "#D19A4F"),
)

ENCODER = (
    ("L1", "8 × 128³", 0.220),
    ("L2", "16 × 64³", 0.278),
    ("L3", "32 × 32³", 0.336),
    ("L4", "64 × 16³", 0.394),
    ("L5", "128 × 8³", 0.452),
    ("L6", "256 × 4³", 0.510),
)

DECODER = (
    ("D1", "512 × 8³", 0.642),
    ("D2", "256 × 16³", 0.710),
    ("D3", "128 × 32³", 0.778),
    ("D4", "64 × 64³", 0.846),
    ("D5", "32 × 128³", 0.914),
)

TRACK_Y = (0.535, 0.552, 0.569, 0.586)
FLOW_Y = 0.560


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 6.5,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)


def add_gid(artist: mpl.artist.Artist, gid: str) -> None:
    artist.set_gid(gid)


def text(ax: plt.Axes, x: float, y: float, value: str, gid: str, **kwargs) -> None:
    defaults = {
        "ha": "center",
        "va": "center",
        "fontsize": 6.3,
        "color": COLORS["ink"],
        "zorder": 30,
    }
    defaults.update(kwargs)
    artist = ax.text(x, y, value, **defaults)
    add_gid(artist, gid)


def rounded_rect(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    gid: str,
    *,
    face: str,
    edge: str = "none",
    linewidth: float = 0.7,
    radius: float = 0.012,
    zorder: float = 1,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    add_gid(patch, gid)
    return patch


def bezier(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    gid: str,
    *,
    color: str,
    linewidth: float,
    alpha: float = 1.0,
    zorder: float = 5,
    arrow: bool = False,
    linestyle: str = "-",
) -> None:
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(points) - 1)
    path = MplPath(points, codes)
    if arrow:
        artist = FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            mutation_scale=6.5,
            linewidth=linewidth,
            color=color,
            alpha=alpha,
            linestyle=linestyle,
            zorder=zorder,
        )
    else:
        artist = PathPatch(
            path,
            facecolor="none",
            edgecolor=color,
            linewidth=linewidth,
            alpha=alpha,
            linestyle=linestyle,
            zorder=zorder,
        )
    ax.add_patch(artist)
    add_gid(artist, gid)


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    gid: str,
    *,
    color: str,
    linewidth: float = 0.9,
    mutation_scale: float = 6.5,
    zorder: float = 10,
) -> None:
    artist = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color=color,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(artist)
    add_gid(artist, gid)


def normalize_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=float)
    finite = image[np.isfinite(image)]
    if not finite.size:
        return np.zeros_like(image)
    lo, hi = np.percentile(finite, [1.0, 99.5])
    if hi <= lo:
        return np.zeros_like(image)
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0)


def load_assets() -> dict[str, np.ndarray]:
    if not ASSET_FILE.exists():
        raise FileNotFoundError(f"Missing MRI asset bundle: {ASSET_FILE}")
    loaded = np.load(ASSET_FILE)
    return {key: loaded[key] for key in loaded.files}


def draw_mri_inputs(ax: plt.Axes, assets: dict[str, np.ndarray]) -> None:
    text(ax, 0.050, 0.837, "REGISTERED INPUT", "inputs_heading", ha="left", fontsize=5.6, weight="bold", color=COLORS["muted"])
    tile_w = 0.043
    tile_h = 0.082
    x_positions = (0.050, 0.100)
    y_positions = (0.735, 0.635)
    placements = (
        (MODALITIES[0], x_positions[0], y_positions[0]),
        (MODALITIES[1], x_positions[1], y_positions[0]),
        (MODALITIES[2], x_positions[0], y_positions[1]),
        (MODALITIES[3], x_positions[1], y_positions[1]),
    )
    for (key, label, color), x, y in placements:
        image = normalize_image(assets[key])
        ax.imshow(
            image,
            cmap="gray",
            extent=(x, x + tile_w, y, y + tile_h),
            zorder=12,
            interpolation="bilinear",
            aspect="auto",
        )
        border = Rectangle((x, y), tile_w, tile_h, facecolor="none", edgecolor=color, linewidth=1.2, zorder=13)
        ax.add_patch(border)
        add_gid(border, f"input_{key}_border")
        text(ax, x + tile_w / 2, y - 0.012, label, f"input_{key}_label", fontsize=5.9, color=color, weight="bold")

    text(
        ax,
        0.096,
        0.603,
        "four co-registered\nMRI modalities",
        "input_note",
        fontsize=5.2,
        color=COLORS["muted"],
        linespacing=1.1,
    )

    # Route each image into its own stream; streams do not fuse here.
    sources = ((0.093, 0.776), (0.143, 0.776), (0.093, 0.676), (0.143, 0.676))
    for idx, ((_, _, color), source, target_y) in enumerate(zip(MODALITIES, sources, TRACK_Y)):
        bezier(
            ax,
            [source, (0.164, source[1]), (0.170, target_y), (0.195, target_y)],
            f"input_stream_{idx}",
            color=color,
            linewidth=1.35,
            zorder=9,
        )


def draw_scope_bands(ax: plt.Axes) -> None:
    rounded_rect(ax, 0.164, 0.690, 0.808, 0.188, "global_band", face=COLORS["global"], radius=0.009, zorder=0)
    rounded_rect(ax, 0.164, 0.485, 0.808, 0.195, "local_band", face=COLORS["local"], radius=0.009, zorder=0)
    rounded_rect(ax, 0.164, 0.278, 0.808, 0.197, "transport_band", face=COLORS["transport"], radius=0.009, zorder=0)

    # A compact vertical semantic axis defines the new visual grammar.
    arrow(ax, (0.177, 0.312), (0.177, 0.838), "scope_axis", color=COLORS["muted"], linewidth=0.65, mutation_scale=5.5, zorder=3)
    text(ax, 0.187, 0.815, "GLOBAL", "scope_global", ha="left", fontsize=5.2, weight="bold", color=COLORS["cg"])
    text(ax, 0.187, 0.640, "LOCAL", "scope_local", ha="left", fontsize=5.2, weight="bold", color=COLORS["fg"])
    text(ax, 0.187, 0.337, "TRANSPORT", "scope_transport", ha="left", fontsize=5.2, weight="bold", color=COLORS["muted"])
    text(
        ax,
        0.157,
        0.575,
        "interaction reach",
        "scope_axis_title",
        fontsize=5.0,
        color=COLORS["muted"],
        rotation=90,
    )


def stage_station(
    ax: plt.Axes,
    x: float,
    label: str,
    detail: str,
    gid: str,
    *,
    encoder: bool,
    stage_index: int,
) -> None:
    if encoder:
        # Increasing marker height hints at channel expansion without 3-D blocks.
        h = 0.054 + stage_index * 0.004
        w = 0.013 + stage_index * 0.001
        y = FLOW_Y - h / 2
        capsule = rounded_rect(
            ax,
            x - w / 2,
            y,
            w,
            h,
            f"{gid}_station",
            face=COLORS["encoder_soft"],
            edge=COLORS["encoder"],
            linewidth=0.9,
            radius=0.006,
            zorder=13,
        )
        for _, _, color in MODALITIES:
            capsule.set_edgecolor(COLORS["encoder"])
        # Four small lane pins make modality retention explicit.
        for idx, (_, _, color) in enumerate(MODALITIES):
            pin = Circle((x, TRACK_Y[idx]), 0.0041, facecolor=color, edgecolor="white", linewidth=0.45, zorder=16)
            ax.add_patch(pin)
            add_gid(pin, f"{gid}_modality_pin_{idx}")
        label_y = 0.507
        detail_y = 0.489
        label_color = COLORS["encoder"]
    else:
        # Decoder channels contract toward the output.
        h = 0.071 - stage_index * 0.005
        w = 0.019 - stage_index * 0.001
        y = FLOW_Y - h / 2
        rounded_rect(
            ax,
            x - w / 2,
            y,
            w,
            h,
            f"{gid}_station",
            face=COLORS["decoder_soft"],
            edge=COLORS["decoder"],
            linewidth=1.0,
            radius=0.006,
            zorder=13,
        )
        label_y = 0.507
        detail_y = 0.489
        label_color = COLORS["decoder"]

    text(ax, x, label_y, label, f"{gid}_label", fontsize=5.9, weight="bold", color=label_color)
    text(ax, x, detail_y, detail, f"{gid}_detail", fontsize=4.5, color=COLORS["muted"])


def draw_encoder_tracks(ax: plt.Axes) -> None:
    text(ax, 0.356, 0.623, "MODALITY-SPECIFIC FEATURE STREAMS", "encoder_heading", fontsize=5.5, weight="bold", color=COLORS["encoder"])
    text(ax, 0.356, 0.606, "same encoder design applied to each modality", "encoder_subheading", fontsize=4.8, color=COLORS["muted"])

    start_x = 0.195
    for idx, (_, _, color) in enumerate(MODALITIES):
        y = TRACK_Y[idx]
        line = ax.plot([start_x, ENCODER[-1][2]], [y, y], color=color, linewidth=1.35, zorder=8)[0]
        add_gid(line, f"encoder_stream_{idx}")

    for stage_idx, (label, detail, x) in enumerate(ENCODER):
        stage_station(ax, x, label, detail, f"encoder_{label}", encoder=True, stage_index=stage_idx)

    arrow(ax, (0.548, FLOW_Y), (0.565, FLOW_Y), "encoder_to_cg", color=COLORS["encoder"], linewidth=1.0, zorder=11)


def draw_fg_gim(ax: plt.Axes) -> None:
    active = ENCODER[2:5]
    for idx, (label, _, x) in enumerate(active, start=1):
        # Cross-lane threads read as a loom rather than a detached module box.
        for upper, lower in ((0, 2), (1, 3), (0, 3), (1, 2)):
            color = MODALITIES[upper][2]
            artist = ax.plot(
                [x - 0.010, x + 0.010],
                [TRACK_Y[upper], TRACK_Y[lower]],
                color=color,
                linewidth=0.65,
                alpha=0.68,
                zorder=14,
            )[0]
            add_gid(artist, f"fg_{label}_thread_{upper}_{lower}")

        arrow(ax, (x, 0.595), (x, 0.640), f"fg_{label}_lift", color=COLORS["fg"], linewidth=0.7, mutation_scale=5.2, zorder=12)
        rounded_rect(
            ax,
            x - 0.025,
            0.642,
            0.050,
            0.042,
            f"fg_{label}_pill",
            face=COLORS["fg_soft"],
            edge=COLORS["fg"],
            linewidth=0.9,
            radius=0.012,
            zorder=14,
        )
        text(ax, x, 0.663, f"FG · {idx}", f"fg_{label}_title", fontsize=5.0, weight="bold", color=COLORS["fg"])

    text(ax, 0.394, 0.719, "FG-GIM · pooled 8³ nodes · local 3³ graph", "fg_scope_note", fontsize=4.65, color=COLORS["fg"])


def draw_cg_gfm(ax: plt.Axes) -> None:
    x, y = 0.580, 0.560
    outer = Circle((x, y), 0.035, facecolor=COLORS["cg_soft"], edgecolor=COLORS["cg"], linewidth=1.25, zorder=15)
    ax.add_patch(outer)
    add_gid(outer, "cg_global_lens")

    # A 4 × 4 token mosaic inside the lens.
    cell = 0.0062
    x0 = x - 1.5 * cell
    y0 = y - 1.5 * cell
    for row in range(4):
        for col in range(4):
            color = MODALITIES[row][2]
            rect = Rectangle(
                (x0 + col * cell - cell / 2, y0 + row * cell - cell / 2),
                cell * 0.76,
                cell * 0.76,
                facecolor=color,
                edgecolor="none",
                alpha=0.88,
                zorder=17,
            )
            ax.add_patch(rect)
            add_gid(rect, f"cg_token_{row}_{col}")

    text(ax, x, 0.752, "CG-GFM", "cg_title", fontsize=6.2, weight="bold", color=COLORS["cg"])
    text(ax, x, 0.731, "global token mixing · 4 × 4³ tokens", "cg_subtitle", fontsize=4.65, color=COLORS["cg"])
    arrow(ax, (x, 0.690), (x, 0.603), "cg_scope_drop", color=COLORS["cg"], linewidth=0.8, mutation_scale=5.5, zorder=12)
    text(ax, x, 0.518, "D0", "cg_d0_label", fontsize=5.7, weight="bold", color=COLORS["cg"])
    text(ax, x, 0.499, "1024 × 4³", "cg_d0_detail", fontsize=4.25, color=COLORS["muted"])

    arrow(ax, (0.615, FLOW_Y), (0.632, FLOW_Y), "cg_to_decoder", color=COLORS["decoder"], linewidth=1.35, zorder=11)


def draw_decoder_path(ax: plt.Axes) -> None:
    text(ax, 0.781, 0.623, "FUSED DECODER STREAM", "decoder_heading", fontsize=5.5, weight="bold", color=COLORS["decoder"])
    main_line = ax.plot([0.615, 0.938], [FLOW_Y, FLOW_Y], color=COLORS["decoder"], linewidth=2.2, zorder=8)[0]
    add_gid(main_line, "decoder_main_stream")

    for stage_idx, (label, detail, x) in enumerate(DECODER):
        stage_station(ax, x, label, detail, f"decoder_{label}", encoder=False, stage_index=stage_idx)

    arrow(ax, (0.925, FLOW_Y), (0.947, FLOW_Y), "decoder_to_head", color=COLORS["decoder"], linewidth=1.1, zorder=11)


def draw_skip_rails(ax: plt.Axes) -> None:
    # Nested lower rails preserve exact U-Net correspondences without making
    # the whole composition U-shaped.
    pairs = list(zip(ENCODER[:5], reversed(DECODER)))
    rail_levels = (0.443, 0.417, 0.391, 0.365, 0.339)
    for idx, ((elabel, _, ex), (dlabel, _, dx), rail_y) in enumerate(zip((p[0] for p in pairs), (p[1] for p in pairs), rail_levels), start=1):
        start = (ex, TRACK_Y[0] - 0.008)
        end = (dx, FLOW_Y - 0.037)
        bezier(
            ax,
            [start, (ex, rail_y), (dx, rail_y), end],
            f"skip_{elabel}_to_{dlabel}",
            color="#9EADBC",
            linewidth=0.7,
            alpha=0.72,
            zorder=3,
            arrow=True,
        )
        concat = Circle((dx, FLOW_Y - 0.043), 0.008, facecolor="white", edgecolor="#8B9BAB", linewidth=0.65, zorder=12)
        ax.add_patch(concat)
        add_gid(concat, f"concat_{dlabel}")
        text(ax, dx, FLOW_Y - 0.043, "C", f"concat_{dlabel}_label", fontsize=4.6, weight="bold", color=COLORS["muted"], zorder=13)

    text(ax, 0.394, 0.309, "level-matched modality concatenation rails", "skip_rail_label", fontsize=5.0, color=COLORS["muted"])
    line = ax.plot([0.255, 0.285], [0.309, 0.309], color="#9EADBC", linewidth=0.8, alpha=0.8, zorder=4)[0]
    add_gid(line, "skip_rail_key")


def draw_fdfm_routes(ax: plt.Axes) -> None:
    sources = (0.580, DECODER[0][2], DECODER[1][2])
    targets = (DECODER[2][2], DECODER[3][2], DECODER[4][2])
    apexes = (0.775, 0.807, 0.839)
    labels = ("D0→D3", "D1→D4", "D2→D5")

    for idx, (sx, tx, apex_y, label) in enumerate(zip(sources, targets, apexes, labels), start=1):
        bezier(
            ax,
            [(sx, 0.598), (sx + 0.045, apex_y), (tx - 0.045, apex_y), (tx, 0.601)],
            f"fdfm_route_{idx}",
            color=COLORS["fdfm"],
            linewidth=1.15,
            alpha=0.92,
            zorder=7,
            arrow=True,
        )
        badge_x = (sx + tx) / 2
        badge_y = apex_y - 0.005
        badge = Circle((badge_x, badge_y), 0.010, facecolor=COLORS["white"], edgecolor=COLORS["fdfm"], linewidth=0.8, zorder=15)
        ax.add_patch(badge)
        add_gid(badge, f"fdfm_badge_{idx}")
        text(ax, badge_x, badge_y, str(idx), f"fdfm_badge_{idx}_label", fontsize=4.8, weight="bold", color=COLORS["fdfm"], zorder=16)
        text(ax, badge_x, badge_y - 0.022, label, f"fdfm_route_{idx}_label", fontsize=4.35, color=COLORS["fdfm"])

    text(ax, 0.770, 0.866, "FDFM · deep semantics → shallow detail", "fdfm_heading", fontsize=5.15, weight="bold", color=COLORS["fdfm"])


def draw_output(ax: plt.Axes, assets: dict[str, np.ndarray]) -> None:
    rounded_rect(
        ax,
        0.944,
        0.530,
        0.027,
        0.060,
        "output_head",
        face=COLORS["cg_soft"],
        edge=COLORS["cg"],
        linewidth=0.9,
        radius=0.004,
        zorder=13,
    )
    text(ax, 0.9575, 0.560, "1³", "output_head_label", fontsize=5.0, weight="bold", color=COLORS["cg"])
    arrow(ax, (0.972, FLOW_Y), (0.982, FLOW_Y), "head_to_prediction", color=COLORS["ink"], linewidth=0.8, mutation_scale=5.2, zorder=11)

    pred = np.asarray(assets["prediction"])
    ax.imshow(
        pred,
        cmap=mpl.colors.ListedColormap([COLORS["black"], "#4E79A7", "#F28E2B", "#E15759"]),
        vmin=0,
        vmax=3,
        extent=(0.983, 1.025, 0.520, 0.600),
        interpolation="nearest",
        zorder=12,
        aspect="auto",
    )
    border = Rectangle((0.983, 0.520), 0.042, 0.080, facecolor="none", edgecolor=COLORS["ink"], linewidth=0.7, zorder=13)
    ax.add_patch(border)
    add_gid(border, "prediction_border")
    text(ax, 1.004, 0.505, "4-class\nsegmentation", "prediction_label", fontsize=4.7, weight="bold", linespacing=1.05)


def lens_title(ax: plt.Axes, x: float, number: str, title_value: str, subtitle: str, color: str, gid: str) -> None:
    badge = Circle((x, 0.202), 0.010, facecolor=color, edgecolor="none", zorder=14)
    ax.add_patch(badge)
    add_gid(badge, f"{gid}_badge")
    text(ax, x, 0.202, number, f"{gid}_badge_label", fontsize=5.0, weight="bold", color="white", zorder=15)
    text(ax, x + 0.017, 0.206, title_value, f"{gid}_title", ha="left", fontsize=5.8, weight="bold", color=color)
    text(ax, x + 0.017, 0.187, subtitle, f"{gid}_subtitle", ha="left", fontsize=4.5, color=COLORS["muted"])


def draw_operator_lenses(ax: plt.Axes) -> None:
    # One continuous operator strip; dividers are quiet, so these read as
    # magnifications of the atlas rather than three disconnected panels.
    rounded_rect(ax, 0.032, 0.028, 0.956, 0.197, "operator_strip", face=COLORS["panel"], edge=COLORS["hairline"], linewidth=0.65, radius=0.012, zorder=0)
    for x in (0.350, 0.670):
        line = ax.plot([x, x], [0.052, 0.202], color=COLORS["hairline"], linewidth=0.55, zorder=2)[0]
        add_gid(line, f"operator_divider_{x}")

    lens_title(ax, 0.055, "1", "Local correspondence", "FG-GIM at L3–L5", COLORS["fg"], "lens_fg")
    # Four modality planes -> pooled graph -> residual reconstruction.
    for idx, (_, label, color) in enumerate(MODALITIES):
        y = 0.073 + idx * 0.019
        line = ax.plot([0.058, 0.105], [y, y], color=color, linewidth=2.0, zorder=8)[0]
        add_gid(line, f"lens_fg_modality_{idx}")
        text(ax, 0.050, y, label, f"lens_fg_modality_{idx}_label", ha="right", fontsize=4.3, color=color)
    arrow(ax, (0.110, 0.103), (0.137, 0.103), "lens_fg_to_pool", color=COLORS["fg"], linewidth=0.7, mutation_scale=5.0)
    rounded_rect(ax, 0.140, 0.077, 0.055, 0.052, "lens_fg_pool", face=COLORS["fg_soft"], edge=COLORS["fg"], linewidth=0.7, radius=0.005, zorder=6)
    text(ax, 0.1675, 0.103, "pool\n8³", "lens_fg_pool_label", fontsize=4.8, weight="bold", color=COLORS["fg"], linespacing=1.0)
    arrow(ax, (0.197, 0.103), (0.218, 0.103), "lens_fg_to_graph", color=COLORS["fg"], linewidth=0.7, mutation_scale=5.0)
    center = (0.248, 0.103)
    nodes = [(center[0], center[1]), (center[0] - 0.021, center[1] + 0.025), (center[0] + 0.021, center[1] + 0.025), (center[0] - 0.021, center[1] - 0.025), (center[0] + 0.021, center[1] - 0.025)]
    for i, (x, y) in enumerate(nodes):
        for j in range(i):
            link = ax.plot([x, nodes[j][0]], [y, nodes[j][1]], color=COLORS["fg"], linewidth=0.38, alpha=0.55, zorder=4)[0]
            add_gid(link, f"lens_fg_link_{i}_{j}")
        node = Circle((x, y), 0.0047, facecolor=MODALITIES[i % 4][2], edgecolor="white", linewidth=0.4, zorder=9)
        ax.add_patch(node)
        add_gid(node, f"lens_fg_node_{i}")
    arrow(ax, (0.277, 0.103), (0.302, 0.103), "lens_fg_to_residual", color=COLORS["fg"], linewidth=0.7, mutation_scale=5.0)
    residual_fg = Circle((0.322, 0.103), 0.010, facecolor="white", edgecolor=COLORS["fg"], linewidth=0.75, zorder=8)
    ax.add_patch(residual_fg)
    add_gid(residual_fg, "lens_fg_residual")
    text(ax, 0.322, 0.103, "+", "lens_fg_residual_label", fontsize=7.0, weight="bold", color=COLORS["fg"], zorder=9)
    text(ax, 0.195, 0.041, "4-head additive GAT · local 3³ neighbourhood\nraw feature + graph residual", "lens_fg_details", fontsize=3.9, color=COLORS["muted"], linespacing=1.08)

    lens_title(ax, 0.375, "2", "Global context", "CG-GFM at L6 / D0", COLORS["cg"], "lens_cg")
    # Colored modality tokens enter a global attention ring.
    for row, (_, _, color) in enumerate(MODALITIES):
        for col in range(5):
            rect = Rectangle((0.382 + col * 0.010, 0.079 + row * 0.015), 0.007, 0.009, facecolor=color, edgecolor="none", zorder=7)
            ax.add_patch(rect)
            add_gid(rect, f"lens_cg_input_token_{row}_{col}")
    arrow(ax, (0.438, 0.105), (0.467, 0.105), "lens_cg_to_mhsa", color=COLORS["cg"], linewidth=0.75, mutation_scale=5.0)
    ring = Circle((0.510, 0.105), 0.037, facecolor=COLORS["cg_soft"], edgecolor=COLORS["cg"], linewidth=0.9, zorder=6)
    ax.add_patch(ring)
    add_gid(ring, "lens_cg_attention_ring")
    text(ax, 0.510, 0.110, "MHSA", "lens_cg_mhsa", fontsize=5.1, weight="bold", color=COLORS["cg"])
    text(ax, 0.510, 0.091, "×2", "lens_cg_layers", fontsize=4.7, color=COLORS["cg"])
    arrow(ax, (0.548, 0.105), (0.576, 0.105), "lens_cg_to_fold", color=COLORS["cg"], linewidth=0.75, mutation_scale=5.0)
    rounded_rect(ax, 0.579, 0.080, 0.066, 0.050, "lens_cg_fold", face=COLORS["cg_soft"], edge=COLORS["cg"], linewidth=0.7, radius=0.005, zorder=6)
    text(ax, 0.612, 0.105, "split + fold\n+ residual", "lens_cg_fold_label", fontsize=4.6, weight="bold", color=COLORS["cg"], linespacing=1.0)
    text(ax, 0.510, 0.041, "1³ patches · 256-D tokens · 8 heads × 2\nsplit/fold + modality residual", "lens_cg_details", fontsize=3.9, color=COLORS["muted"], linespacing=1.08)

    lens_title(ax, 0.695, "3", "Semantic-to-detail guidance", "FDFM on decoder features", COLORS["fdfm"], "lens_fdfm")
    # Deep feature low-pass branch.
    text(ax, 0.700, 0.132, "deep", "lens_fdfm_deep_label", ha="left", fontsize=4.4, color=COLORS["cg"])
    wave_x = np.linspace(0.738, 0.784, 80)
    smooth_y = 0.133 + 0.008 * np.sin(np.linspace(0, 2 * np.pi, 80))
    line = ax.plot(wave_x, smooth_y, color=COLORS["cg"], linewidth=1.15, zorder=8)[0]
    add_gid(line, "lens_fdfm_deep_wave")
    arrow(ax, (0.790, 0.133), (0.816, 0.133), "lens_fdfm_deep_to_lowpass", color=COLORS["fdfm"], linewidth=0.7, mutation_scale=5.0)
    rounded_rect(ax, 0.819, 0.111, 0.055, 0.044, "lens_fdfm_lowpass", face=COLORS["fdfm_soft"], edge=COLORS["fdfm"], linewidth=0.65, radius=0.005, zorder=6)
    text(ax, 0.8465, 0.133, "AvgPool 3³", "lens_fdfm_lowpass_label", fontsize=4.3, weight="bold", color=COLORS["fdfm"])

    # Shallow feature high-pass branch.
    text(ax, 0.700, 0.081, "shallow", "lens_fdfm_shallow_label", ha="left", fontsize=4.4, color=COLORS["decoder"])
    jagged_y = 0.082 + 0.008 * np.sin(np.linspace(0, 8 * np.pi, 80))
    line = ax.plot(wave_x, jagged_y, color=COLORS["decoder"], linewidth=1.0, zorder=8)[0]
    add_gid(line, "lens_fdfm_shallow_wave")
    arrow(ax, (0.790, 0.082), (0.816, 0.082), "lens_fdfm_shallow_to_highpass", color=COLORS["fdfm"], linewidth=0.7, mutation_scale=5.0)
    rounded_rect(ax, 0.819, 0.060, 0.055, 0.044, "lens_fdfm_highpass", face=COLORS["fdfm_soft"], edge=COLORS["fdfm"], linewidth=0.65, radius=0.005, zorder=6)
    text(ax, 0.8465, 0.082, "high-pass", "lens_fdfm_highpass_label", fontsize=4.3, weight="bold", color=COLORS["fdfm"])

    arrow(ax, (0.876, 0.133), (0.906, 0.107), "lens_fdfm_gate_top", color=COLORS["fdfm"], linewidth=0.75, mutation_scale=5.0)
    arrow(ax, (0.876, 0.082), (0.906, 0.103), "lens_fdfm_gate_bottom", color=COLORS["fdfm"], linewidth=0.75, mutation_scale=5.0)
    gate = Circle((0.916, 0.105), 0.012, facecolor="white", edgecolor=COLORS["fdfm"], linewidth=0.8, zorder=8)
    ax.add_patch(gate)
    add_gid(gate, "lens_fdfm_gate")
    text(ax, 0.916, 0.105, "×", "lens_fdfm_gate_label", fontsize=6.2, weight="bold", color=COLORS["fdfm"])
    arrow(ax, (0.928, 0.105), (0.954, 0.105), "lens_fdfm_to_residual", color=COLORS["fdfm"], linewidth=0.75, mutation_scale=5.0)
    residual_fdfm = Circle((0.970, 0.105), 0.010, facecolor="white", edgecolor=COLORS["fdfm"], linewidth=0.75, zorder=8)
    ax.add_patch(residual_fdfm)
    add_gid(residual_fdfm, "lens_fdfm_residual")
    text(ax, 0.970, 0.105, "+", "lens_fdfm_residual_label", fontsize=7.0, weight="bold", color=COLORS["fdfm"], zorder=9)
    text(ax, 0.835, 0.041, "AvgPool 3³ · tanh semantic gate\nhigh-frequency boundary + residual", "lens_fdfm_details", fontsize=3.9, color=COLORS["muted"], linespacing=1.08)


def build_figure() -> plt.Figure:
    assets = load_assets()
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1.035)
    ax.set_ylim(0, 1)
    ax.set_aspect("auto")
    ax.set_axis_off()

    text(ax, 0.035, 0.965, "DG-CMFNet", "figure_title", ha="left", fontsize=11.5, weight="bold")
    text(
        ax,
        0.035,
        0.931,
        "A scale–granularity atlas of cross-modal fusion",
        "figure_subtitle",
        ha="left",
        fontsize=7.2,
        color=COLORS["muted"],
    )
    text(
        ax,
        0.998,
        0.952,
        "local correspondence  →  global context  →  frequency-guided detail",
        "figure_claim",
        ha="right",
        fontsize=5.4,
        color=COLORS["muted"],
    )

    rounded_rect(ax, 0.032, 0.252, 0.956, 0.642, "main_atlas_frame", face="white", edge=COLORS["hairline"], linewidth=0.7, radius=0.014, zorder=-2)
    draw_scope_bands(ax)
    draw_mri_inputs(ax, assets)
    draw_encoder_tracks(ax)
    draw_fg_gim(ax)
    draw_skip_rails(ax)
    draw_cg_gfm(ax)
    draw_decoder_path(ax)
    draw_fdfm_routes(ax)
    draw_output(ax, assets)
    draw_operator_lenses(ax)

    return fig


def save_figure(fig: plt.Figure) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=320, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTPUT_STEM.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.02)


def main() -> None:
    fig = build_figure()
    save_figure(fig)
    plt.close(fig)
    print(OUTPUT_STEM)


if __name__ == "__main__":
    main()
