#!/usr/bin/env python3
"""Draw an original metro-U DG-CMFNet architecture figure.

This version is intentionally independent of the MIA-style banded layout.  It
uses an open U-shaped narrative: four MRI modalities enter a weight-shared
encoder, L3-L5 receive FG-GIM refinement, CG-GFM forms the unified D0
bottleneck, the decoder rises along the opposite arm, and the output branches
to segmentation and MC-dropout uncertainty maps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

import draw_dgcmfnet_imagegen_vector as base
import draw_dgcmfnet_mia_layout as source


MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 190.0
FIGURE_HEIGHT_MM = 112.0
PREVIEW_WIDTH_PX = 2244

ENCODER = {
    "face": "#B8C3D2",
    "top": "#E8EDF4",
    "side": "#6D788A",
    "edge": "#253B5C",
}
DECODER = {
    "face": "#D39469",
    "top": "#F0C5A5",
    "side": "#8B563A",
    "edge": "#5D3828",
}
FG = {"face": "#B8DDA5", "edge": "#4E873B"}
CG = {"face": "#FFE7A6", "edge": "#B98512"}
FDFM = {"face": "#FFF2F0", "edge": "#F04C47"}
PURPLE = {"face": "#C39ACA", "top": "#E6CEE8", "side": "#805E87", "edge": "#4E3B66"}
INK = "#171A1F"
MUTED = "#66717C"

ENCODER_STAGES = (
    ("L1", 0.180, 0.790),
    ("L2", 0.270, 0.705),
    ("L3", 0.360, 0.620),
    ("L4", 0.450, 0.535),
    ("L5", 0.540, 0.450),
)
DECODER_STAGES = (
    ("D1", 0.720, 0.450),
    ("D2", 0.785, 0.535),
    ("D3", 0.845, 0.620),
    ("D4", 0.900, 0.705),
    ("D5", 0.945, 0.790),
)
BOTTLENECK = (0.630, 0.330)


def add_gid(artist, gid: str) -> None:
    base.add_gid(artist, gid)


def add_text(ax, x: float, y: float, text: str, gid: str, **kwargs) -> None:
    defaults = {
        "fontsize": 7.0,
        "ha": "center",
        "va": "center",
        "color": INK,
        "zorder": 30,
    }
    defaults.update(kwargs)
    base.add_text(ax, x, y, text, gid=gid, **defaults)


def straight_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    gid: str,
    *,
    color: str = INK,
    linewidth: float = 0.9,
    mutation_scale: float = 7.0,
    zorder: float = 9,
) -> None:
    arrow = FancyArrowPatch(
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
    ax.add_patch(arrow)
    add_gid(arrow, gid)


def polyline(ax, points: list[tuple[float, float]], gid: str, *, color: str = INK, linewidth: float = 0.8, linestyle="-", zorder=8) -> None:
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
        add_gid(artist, f"{gid}_segment_{index}")


def curved_arrow(
    ax,
    start: tuple[float, float],
    control_1: tuple[float, float],
    control_2: tuple[float, float],
    end: tuple[float, float],
    gid: str,
    *,
    color: str,
    linewidth: float,
    linestyle="-",
    mutation_scale: float = 6.5,
    zorder: float = 6,
) -> None:
    path = MplPath(
        [start, control_1, control_2, end],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    arrow = FancyArrowPatch(
        path=path,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(arrow)
    add_gid(arrow, gid)


def draw_slab(ax, x: float, y: float, label: str, family: dict[str, str], gid: str) -> None:
    source.draw_thin_slab(
        ax,
        x,
        y,
        gid=gid,
        face=family["face"],
        top_face=family["top"],
        side_face=family["side"],
        edge=family["edge"],
        width=0.011,
        height=0.061,
        depth=0.006,
    )
    # Encoder labels sit on the inner/right edge of the descending arm. Decoder
    # labels sit on the outer/right edge so they never compete with FDFM routes.
    label_dx = 0.016 if label.startswith("D") else 0.017
    add_text(
        ax,
        x + label_dx,
        y - 0.038,
        label,
        f"{gid}_label",
        fontsize=6.8,
        weight="bold",
        ha="left",
    )


def concat_node(ax, x: float, y: float, gid: str, radius: float = 0.008) -> None:
    ellipse = Ellipse(
        (x, y),
        width=2 * radius,
        height=2 * radius * FIGURE_WIDTH_MM / FIGURE_HEIGHT_MM,
        facecolor="white",
        edgecolor=INK,
        linewidth=0.8,
        zorder=16,
    )
    ax.add_patch(ellipse)
    add_gid(ellipse, f"{gid}_circle")
    add_text(ax, x, y, "C", f"{gid}_label", fontsize=6.0, weight="bold", zorder=17)


def rounded_box(ax, x: float, y: float, w: float, h: float, text: str, gid: str, face: str, edge: str, fontsize: float = 6.6) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.005,rounding_size=0.010",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.95,
        zorder=14,
    )
    ax.add_patch(patch)
    add_gid(patch, f"{gid}_box")
    add_text(ax, x + w / 2, y + h / 2, text, f"{gid}_label", fontsize=fontsize, weight="bold", linespacing=1.05, zorder=15)


def draw_inputs(ax, assets: dict[str, np.ndarray]) -> None:
    add_text(ax, 0.030, 0.955, "DG-CMFNet", "figure_title", fontsize=10.0, weight="bold", ha="left")
    add_text(
        ax,
        0.030,
        0.920,
        "Dual-granularity cross-modal fusion for 3D brain-tumour segmentation",
        "figure_subtitle",
        fontsize=6.2,
        color=MUTED,
        ha="left",
    )

    placements = (
        ("t1", "T1", 0.026, 0.785),
        ("t1ce", "T1ce", 0.078, 0.785),
        ("t2", "T2", 0.026, 0.690),
        ("flair", "FLAIR", 0.078, 0.690),
    )
    for key, label, x, y in placements:
        source.draw_mri_thumbnail(ax, assets[key], x, y, label, key)

    merge = Circle((0.142, 0.790), 0.0030, facecolor=INK, edgecolor="none", zorder=15)
    ax.add_patch(merge)
    add_gid(merge, "input_merge")
    routes = {
        "t1": [(0.066, 0.813), (0.120, 0.813), (0.139, 0.792)],
        "t1ce": [(0.118, 0.813), (0.139, 0.792)],
        "t2": [(0.066, 0.718), (0.115, 0.718), (0.139, 0.788)],
        "flair": [(0.118, 0.718), (0.139, 0.788)],
    }
    for key, points in routes.items():
        polyline(ax, points, f"input_{key}_route", color=source.MODALITY_COLORS[key], linewidth=1.0, zorder=10)
    straight_arrow(ax, (0.145, 0.790), (0.166, 0.790), "input_to_L1", linewidth=0.9)
    add_text(ax, 0.105, 0.635, "four registered MRI modalities", "input_description", fontsize=6.0, color=MUTED)


def draw_encoder(ax) -> None:
    add_text(ax, 0.350, 0.875, "Weight-shared encoder  ×4", "encoder_heading", fontsize=6.0, weight="bold", color="#58708B")

    for idx, (label, x, y) in enumerate(ENCODER_STAGES):
        draw_slab(ax, x, y, label, ENCODER, f"encoder_{label}")
        if idx < len(ENCODER_STAGES) - 1:
            _, nx, ny = ENCODER_STAGES[idx + 1]
            straight_arrow(ax, (x + 0.011, y - 0.010), (nx - 0.011, ny + 0.010), f"encoder_{label}_to_{ENCODER_STAGES[idx + 1][0]}", linewidth=0.85)

    # FG-GIM is configured at zero-based stages 2, 3 and 4: visual L3-L5.
    for label, x, y in ENCODER_STAGES[2:]:
        rounded_box(ax, x - 0.031, y - 0.095, 0.062, 0.028, "FG-GIM", f"fg_gim_{label}", FG["face"], FG["edge"], fontsize=6.1)
        straight_arrow(ax, (x, y - 0.032), (x, y - 0.063), f"{label}_to_fg_gim", color=FG["edge"], linewidth=0.75, mutation_scale=5.5)


def draw_bottleneck(ax) -> None:
    x, y = BOTTLENECK
    rounded_box(
        ax,
        x - 0.050,
        y - 0.042,
        0.100,
        0.084,
        "CG-GFM\nD0 bottleneck",
        "bottleneck",
        CG["face"],
        CG["edge"],
        fontsize=7.0,
    )
    concat_node(ax, x, y + 0.057, "bottleneck_concat", radius=0.007)
    straight_arrow(ax, (x, y + 0.048), (x, y + 0.043), "bottleneck_concat_to_hub", color=CG["edge"], mutation_scale=5.0)
    _, lx, ly = ENCODER_STAGES[-1]
    straight_arrow(ax, (lx + 0.010, ly - 0.012), (x - 0.047, y + 0.035), "L5_to_bottleneck", color=CG["edge"], linewidth=0.9)


def draw_decoder(ax) -> None:
    add_text(ax, 0.825, 0.875, "Shared decoder", "decoder_heading", fontsize=6.0, weight="bold", color="#89624D")

    bx, by = BOTTLENECK
    for idx, (label, x, y) in enumerate(DECODER_STAGES):
        concat_node(ax, x, y + 0.052, f"concat_{label}", radius=0.007)
        straight_arrow(ax, (x, y + 0.041), (x, y + 0.032), f"concat_{label}_to_stage", linewidth=0.7, mutation_scale=5.0)
        draw_slab(ax, x, y, label, DECODER, f"decoder_{label}")
        if idx == 0:
            straight_arrow(ax, (bx + 0.049, by + 0.030), (x - 0.011, y - 0.010), "bottleneck_to_D1", linewidth=0.9)
        else:
            _, px, py = DECODER_STAGES[idx - 1]
            straight_arrow(ax, (px + 0.011, py + 0.010), (x - 0.011, y - 0.010), f"decoder_{DECODER_STAGES[idx - 1][0]}_to_{label}", linewidth=0.85)

    # Shallow, level-aligned skip rails preserve the U-Net correspondence
    # without creating a second visual frame around the network.
    for idx, ((elabel, ex, ey), (dlabel, dx, dy)) in enumerate(zip(ENCODER_STAGES, reversed(DECODER_STAGES))):
        rail_y = ey + 0.052
        polyline(
            ax,
            [(ex, ey + 0.033), (ex, rail_y)],
            f"skip_{elabel}_stem",
            color="#CBD2DA" if idx < 2 else "#BEC7D1",
            linewidth=0.52,
            linestyle=(0, (2.4, 2.2)),
            zorder=4,
        )
        straight_arrow(
            ax,
            (ex, rail_y),
            (dx - 0.009, dy + 0.052),
            f"skip_{elabel}_to_{dlabel}",
            color="#CBD2DA" if idx < 2 else "#BEC7D1",
            linewidth=0.52,
            mutation_scale=4.6,
            zorder=4,
        )
    add_text(ax, 0.625, 0.853, "skip connections", "skip_connections_label", fontsize=5.2, color="#8C97A3")

    # FDFM paths occupy the inside of the decoder arm.
    fdfm_specs = (
        ((0.665, 0.347), (0.720, 0.380), (0.805, 0.535), (0.838, 0.610), "1", "fdfm_D0_D3", 0.776, 0.477),
        ((0.725, 0.438), (0.775, 0.480), (0.852, 0.620), (0.894, 0.694), "2", "fdfm_D1_D4", 0.833, 0.580),
        ((0.790, 0.523), (0.830, 0.565), (0.910, 0.715), (0.940, 0.779), "3", "fdfm_D2_D5", 0.893, 0.683),
    )
    for start, c1, c2, end, number, gid, mx, my in fdfm_specs:
        curved_arrow(ax, start, c1, c2, end, gid, color=FDFM["edge"], linewidth=0.95, mutation_scale=5.8, zorder=11)
        marker = Circle((mx, my), 0.0082, facecolor="white", edgecolor=FDFM["edge"], linewidth=0.8, zorder=18)
        ax.add_patch(marker)
        add_gid(marker, f"{gid}_marker")
        add_text(ax, mx, my, number, f"{gid}_marker_label", fontsize=5.1, weight="bold", color=FDFM["edge"], zorder=19)

    fdfm_key_bg = FancyBboxPatch(
        (0.710, 0.296),
        0.220,
        0.071,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor="white",
        edgecolor="none",
        zorder=10,
    )
    ax.add_patch(fdfm_key_bg)
    add_gid(fdfm_key_bg, "fdfm_key_background")
    add_text(ax, 0.820, 0.347, "FDFM cross-scale routes", "fdfm_key_heading", fontsize=5.8, weight="bold", color=FDFM["edge"])
    add_text(ax, 0.820, 0.323, "(1) D0→D3    (2) D1→D4    (3) D2→D5", "fdfm_key_routes", fontsize=5.3, color="#7F514F")


def draw_output_head(ax) -> tuple[float, float]:
    _, x, y = DECODER_STAGES[-1]
    output_x = 0.983
    source.draw_thin_slab(
        ax,
        output_x,
        y,
        gid="output_head",
        face=PURPLE["face"],
        top_face=PURPLE["top"],
        side_face=PURPLE["side"],
        edge=PURPLE["edge"],
        width=0.008,
        height=0.052,
        depth=0.004,
    )
    straight_arrow(ax, (x + 0.011, y), (output_x - 0.008, y), "D5_to_output_head", linewidth=0.85, mutation_scale=5.5)
    return output_x, y


def draw_outcomes(ax, assets: dict[str, np.ndarray], output: tuple[float, float], percentile: float) -> None:
    _ = output
    # Treat inference as a subordinate strip rather than wrapping the network
    # in a long connector. The shared purple encoding ties it to the output head.
    add_text(ax, 0.540, 0.205, "MC-dropout sampling", "inference_strip_heading", fontsize=6.0, weight="bold", color=PURPLE["edge"])
    straight_arrow(ax, (0.540, 0.193), (0.540, 0.184), "inference_heading_to_samples", color=PURPLE["edge"], linewidth=0.68, mutation_scale=5.0)

    offsets = ((0.000, 0.000), (0.005, 0.005), (0.010, 0.010))
    for index, (dx, dy) in enumerate(reversed(offsets), start=1):
        source.draw_segmentation_image(ax, assets["flair"], assets["prediction"], 0.515 + dx, 0.105 + dy, 0.047, 0.064, f"mc_sample_{index}")
    add_text(ax, 0.540, 0.078, "T stochastic passes", "mc_sampling_subtitle", fontsize=5.6, color=MUTED)

    split = Circle((0.590, 0.140), 0.0028, facecolor=INK, edgecolor="none", zorder=16)
    ax.add_patch(split)
    add_gid(split, "prediction_split")
    straight_arrow(ax, (0.568, 0.140), (0.587, 0.140), "mc_to_prediction_split", linewidth=0.8, mutation_scale=5.5)

    # Segmentation output.
    straight_arrow(ax, (0.593, 0.140), (0.625, 0.140), "split_to_segmentation", linewidth=0.8, mutation_scale=5.5)
    source.draw_segmentation_image(ax, assets["flair"], assets["prediction"], 0.630, 0.102, 0.055, 0.075, "mean_segmentation")
    add_text(ax, 0.658, 0.082, "Mean segmentation", "mean_segmentation_label", fontsize=5.8, weight="bold")

    # Uncertainty decomposition uses one branch node and two explicit outputs.
    polyline(ax, [(0.590, 0.140), (0.590, 0.225), (0.818, 0.225)], "split_to_uncertainty_route", linewidth=0.70, color="#56616C", zorder=8)
    uncertainty_split = Circle((0.818, 0.225), 0.0028, facecolor="#56616C", edgecolor="none", zorder=16)
    ax.add_patch(uncertainty_split)
    add_gid(uncertainty_split, "uncertainty_split")
    straight_arrow(ax, (0.814, 0.221), (0.768, 0.181), "uncertainty_to_epistemic", color="#56616C", linewidth=0.68, mutation_scale=5.0)
    straight_arrow(ax, (0.822, 0.221), (0.868, 0.181), "uncertainty_to_aleatoric", color="#56616C", linewidth=0.68, mutation_scale=5.0)
    roi = source.uncertainty_roi(assets)
    crop = source.square_crop_bounds(roi)
    source.draw_uncertainty_image(ax, assets["epistemic_uncertainty"], roi, crop, 0.735, 0.102, 0.065, 0.075, "epistemic_uncertainty", percentile, "#F05A28")
    source.draw_uncertainty_image(ax, assets["aleatoric_uncertainty"], roi, crop, 0.835, 0.102, 0.065, 0.075, "aleatoric_uncertainty", percentile, "#E31A1C")
    add_text(ax, 0.768, 0.082, "Epistemic", "epistemic_label", fontsize=5.8, weight="bold")
    add_text(ax, 0.868, 0.082, "Aleatoric", "aleatoric_label", fontsize=5.8, weight="bold")
    add_text(ax, 0.818, 0.252, "Voxel-wise uncertainty maps", "uncertainty_heading", fontsize=6.0, weight="bold")

    # Training objective is deliberately subordinate to the inference path.
    add_text(ax, 0.285, 0.190, "Training objective", "training_objective_heading", fontsize=6.2, weight="bold", color=MUTED)
    rounded_box(ax, 0.175, 0.105, 0.220, 0.055, "UAHL  =  Dice + λa Focal + λb Entropy", "uahl", "#FFF4F2", FDFM["edge"], fontsize=6.3)
    polyline(
        ax,
        [(0.395, 0.133), (0.435, 0.150), (0.435, 0.275), (0.600, 0.275)],
        "uahl_to_model",
        color="#CF9692",
        linewidth=0.58,
        linestyle=(0, (3, 2)),
        zorder=5,
    )
    straight_arrow(ax, (0.600, 0.275), (0.610, 0.285), "uahl_to_model_arrow", color="#CF9692", linewidth=0.58, mutation_scale=5.0, zorder=5)


def draw_key(ax) -> None:
    add_text(ax, 0.030, 0.295, "VISUAL KEY", "key_heading", fontsize=6.0, weight="bold", color=MUTED, ha="left")
    source.draw_thin_slab(ax, 0.038, 0.255, gid="key_encoder", face=ENCODER["face"], top_face=ENCODER["top"], side_face=ENCODER["side"], edge=ENCODER["edge"], width=0.006, height=0.033, depth=0.003)
    add_text(ax, 0.052, 0.255, "encoder feature", "key_encoder_label", fontsize=5.6, ha="left")
    source.draw_thin_slab(ax, 0.038, 0.210, gid="key_decoder", face=DECODER["face"], top_face=DECODER["top"], side_face=DECODER["side"], edge=DECODER["edge"], width=0.006, height=0.033, depth=0.003)
    add_text(ax, 0.052, 0.210, "decoder feature", "key_decoder_label", fontsize=5.6, ha="left")
    concat_node(ax, 0.038, 0.165, "key_concat", radius=0.005)
    add_text(ax, 0.052, 0.165, "channel concat.", "key_concat_description", fontsize=5.6, ha="left")
    source.draw_thin_slab(ax, 0.038, 0.120, gid="key_output", face=PURPLE["face"], top_face=PURPLE["top"], side_face=PURPLE["side"], edge=PURPLE["edge"], width=0.006, height=0.033, depth=0.003)
    add_text(ax, 0.052, 0.120, "1×1×1 Conv → Softmax", "key_output_label", fontsize=5.6, ha="left")


def build_figure(assets: dict[str, np.ndarray], uncertainty_percentile: float) -> Figure:
    base.configure_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    draw_inputs(ax, assets)
    draw_encoder(ax)
    draw_bottleneck(ax)
    draw_decoder(ax)
    output = draw_output_head(ax)
    draw_key(ax)
    draw_outcomes(ax, assets, output, uncertainty_percentile)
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
        "Title": "DG-CMFNet metro-U architecture",
        "Description": "Original multi-modal U-shaped architecture, fusion, decoding and uncertainty outputs",
        "Creator": "Python / Matplotlib",
    }
    fig.savefig(paths["svg"], format="svg", metadata=metadata)
    fig.savefig(paths["pdf"], format="pdf", metadata={"Title": metadata["Title"], "Subject": metadata["Description"], "Creator": metadata["Creator"]})
    preview_dpi = PREVIEW_WIDTH_PX / (FIGURE_WIDTH_MM / MM_PER_INCH)
    fig.savefig(paths["png"], format="png", dpi=preview_dpi)
    fig.savefig(paths["tiff"], format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    source.flatten_rgb(paths["png"])
    source.flatten_rgb(paths["tiff"])
    return list(paths.values())


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=repo_root / "Paper/figures/assets/dgcmfnet_architecture_mri_slices.npz")
    parser.add_argument(
        "--uncertainty-asset",
        type=Path,
        default=repo_root / "runs/brats2020_uncertainty_case050_case044_mc20_20260729/slices/BraTS20_Training_050_z062.npz",
    )
    parser.add_argument("--output-dir", type=Path, default=repo_root / "Paper/figures/dgcmfnet_metro_u")
    parser.add_argument("--stem", default="dgcmfnet_metro_u")
    parser.add_argument("--uncertainty-percentile", type=float, default=99.5)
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
    fig = build_figure(assets, args.uncertainty_percentile)
    for path in export_figure(fig, args.output_dir, args.stem, args.dpi):
        print(path)


if __name__ == "__main__":
    main()
