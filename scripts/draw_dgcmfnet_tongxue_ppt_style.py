#!/usr/bin/env python3
"""Draw DG-CMFNet in a compact Tongxue-Zhou/PPT-like journal style.

Figure contract
---------------
Core conclusion: DG-CMFNet combines local cross-modal graph interaction,
global bottleneck fusion, and deep-to-shallow frequency guidance in one
weight-shared multi-modal encoder-decoder.

Archetype: one architecture overview plus three standalone mechanism figures.
Export: editable SVG/PDF, PNG preview, and 600-dpi TIFF.

The script intentionally keeps the overall architecture and the three module
figures separate.  This mirrors the visual hierarchy used in the reference
papers and keeps each diagram readable at double-column width.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

import draw_dgcmfnet_mia_layout as mia
import draw_dgcmfnet_textured_architecture as arch
import draw_dgcmfnet_textured_modules as module_figures


MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 190.0
FIGURE_HEIGHT_MM = 131.0
MODULE_WIDTH_MM = 190.0
MODULE_HEIGHT_MM = 58.0


def configure() -> None:
    """Use a PPT-like serif face while preserving editable vector text."""
    mia.base.configure_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif", "serif"],
            "font.size": 7.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def draw_side_story(ax: plt.Axes) -> None:
    mia.base.add_text(
        ax,
        0.102,
        0.824,
        "Four MRI modalities\n"
        "One shared 3D encoder\n"
        "Local + global interaction",
        gid="story_encoder",
        fontsize=7.0,
        linespacing=1.20,
    )
    mia.side_arrow(ax, 0.102, 0.690, 0.650, "story_arrow_encoder_decoder")
    mia.base.add_text(
        ax,
        0.102,
        0.545,
        "Multi-scale concatenation\n"
        "One shared decoder\n"
        "Frequency guidance",
        gid="story_decoder",
        fontsize=7.0,
        linespacing=1.20,
    )
    mia.side_arrow(ax, 0.102, 0.425, 0.385, "story_arrow_decoder_uq")
    mia.base.add_text(
        ax,
        0.102,
        0.292,
        "MC dropout\n"
        "Voxel-wise uncertainty",
        gid="story_uq",
        fontsize=7.0,
        color=mia.ACCENT["muted"],
        linespacing=1.23,
    )


def _stage_stack(ax: plt.Axes, x: float, y: float, level: int, channels: int) -> None:
    mia.draw_modality_stack(ax, x - 0.019, y, gid=f"encoder_L{level}", scale=0.78)
    mia.base.add_text(
        ax,
        x,
        y - 0.043,
        f"L{level}  {channels}",
        gid=f"encoder_L{level}_label",
        fontsize=6.2,
        weight="bold",
        va="top",
    )


def _route_input(
    ax: plt.Axes,
    start: tuple[float, float],
    bend_x: float,
    target: tuple[float, float],
    *,
    color: str,
    gid: str,
) -> None:
    mia.line(
        ax,
        [start, (bend_x, start[1]), (bend_x, target[1])],
        gid=f"{gid}_route",
        color=color,
        linewidth=0.72,
        zorder=7,
    )
    mia.base.arrow(
        ax,
        (bend_x, target[1]),
        target,
        gid=f"{gid}_arrow",
        color=color,
        linewidth=0.72,
        mutation_scale=5.3,
        zorder=8,
    )


def draw_encoder_panel(ax: plt.Axes, assets: dict[str, np.ndarray]) -> None:
    """Draw four retained modality streams under one shared encoder."""
    mia.draw_mri_thumbnail(ax, assets["t1"], 0.218, 0.842, "T1", "t1")
    mia.draw_mri_thumbnail(ax, assets["t1ce"], 0.265, 0.842, "T1ce", "t1ce")
    mia.draw_mri_thumbnail(ax, assets["t2"], 0.218, 0.752, "T2", "t2")
    mia.draw_mri_thumbnail(ax, assets["flair"], 0.265, 0.752, "FLAIR", "flair")

    stage_y = 0.820
    channels = (8, 16, 32, 64, 128)
    for level, (x, ch) in enumerate(zip(mia.STAGE_X[:5], channels), start=1):
        _stage_stack(ax, x, stage_y, level, ch)

    # Four coloured routes enter four modality-specific tensors.  They share
    # encoder weights, but the tensors remain separate until level fusion.
    targets = (0.841, 0.827, 0.813, 0.799)
    input_routes = (
        ((0.258, 0.870), 0.318, targets[0], "t1"),
        ((0.305, 0.870), 0.326, targets[1], "t1ce"),
        ((0.258, 0.780), 0.334, targets[2], "t2"),
        ((0.305, 0.780), 0.342, targets[3], "flair"),
    )
    for start, bend_x, target_y, key in input_routes:
        _route_input(
            ax,
            start,
            bend_x,
            (mia.STAGE_X[0] - 0.024, target_y),
            color=mia.MODALITY_COLORS[key],
            gid=f"input_{key}_to_L1",
        )

    # The shared encoder is applied independently; the raw encoder path stays
    # intact while FG-GIM refines the selected skip tensors at L3-L5.
    for index in range(4):
        mia.base.arrow(
            ax,
            (mia.STAGE_X[index] + 0.025, stage_y),
            (mia.STAGE_X[index + 1] - 0.025, stage_y),
            gid=f"encoder_forward_L{index + 1}_to_L{index + 2}",
            color=mia.base.COLORS["outline"],
            linewidth=0.82,
            mutation_scale=6.5,
        )

    module_y = 0.713
    for level in (3, 4, 5):
        x = mia.STAGE_X[level - 1]
        mia.base.module_box(
            ax,
            x - 0.028,
            module_y,
            0.056,
            0.032,
            "FG-GIM",
            gid=f"fg_gim_L{level}",
            face=mia.ACCENT["green"],
            edge=mia.ACCENT["green_edge"],
            fontsize=6.5,
        )
        mia.base.arrow(
            ax,
            (x, stage_y - 0.031),
            (x, module_y + 0.019),
            gid=f"encoder_L{level}_to_fg_gim",
            color=mia.ACCENT["green_edge"],
            linewidth=0.72,
            mutation_scale=5.8,
        )

    # L6 is the four-modality bottleneck processed by CG-GFM.  The module
    # preserves four outputs, which are concatenated only at D0.
    x = mia.STAGE_X[-1]
    mia.base.module_box(
        ax,
        x - 0.036,
        stage_y - 0.022,
        0.072,
        0.044,
        "CG-GFM",
        gid="bottleneck_cg_gfm",
        face=mia.ACCENT["gold"],
        edge=mia.ACCENT["gold_edge"],
        fontsize=6.6,
    )
    mia.base.add_text(
        ax,
        x,
        stage_y - 0.044,
        "L6  256 × 4",
        gid="bottleneck_L6_label",
        fontsize=5.8,
        weight="bold",
        va="top",
    )
    mia.base.arrow(
        ax,
        (mia.STAGE_X[4] + 0.025, stage_y),
        (x - 0.039, stage_y),
        gid="encoder_L5_to_cg_gfm",
        color=mia.ACCENT["gold_edge"],
        linewidth=0.82,
        mutation_scale=6.4,
    )


def draw_skip_connections(ax: plt.Axes) -> None:
    source_y = {1: 0.790, 2: 0.790, 3: 0.713, 4: 0.713, 5: 0.713}
    for level, x in enumerate(mia.STAGE_X[:5], start=1):
        target_y = 0.620
        mia.line(
            ax,
            [(x, source_y[level]), (x, target_y + 0.011)],
            gid=f"skip_L{level}_to_D{6 - level}",
            color=mia.base.COLORS["outline"],
            linewidth=0.72,
            linestyle=(0, (3, 2)),
            zorder=5,
        )
        mia.base.arrow(
            ax,
            (x, target_y + 0.013),
            (x, target_y),
            gid=f"skip_L{level}_arrowhead",
            color=mia.base.COLORS["outline"],
            linewidth=0.70,
            mutation_scale=5.6,
            zorder=7,
        )

    x = mia.STAGE_X[-1]
    mia.line(
        ax,
        [(x, 0.797), (x, 0.632)],
        gid="cg_gfm_to_D0_concat",
        color=mia.ACCENT["gold_edge"],
        linewidth=0.78,
        zorder=5,
    )
    mia.base.arrow(
        ax,
        (x, 0.634),
        (x, 0.620),
        gid="cg_gfm_to_D0_concat_arrowhead",
        color=mia.ACCENT["gold_edge"],
        linewidth=0.76,
        mutation_scale=5.8,
        zorder=7,
    )


def build_overall(assets: dict[str, np.ndarray], uncertainty_percentile: float) -> Figure:
    configure()
    fig = plt.figure(figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, FIGURE_HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    mia.panel(ax, mia.PANEL_X, 0.685, mia.PANEL_W, 0.290, "a", "Encoders", mia.PANEL["encoder"], "panel_a")
    mia.panel(ax, mia.PANEL_X, 0.430, mia.PANEL_W, 0.245, "b", "Decoder", mia.PANEL["decoder"], "panel_b")
    mia.panel(
        ax,
        mia.PANEL_X,
        0.205,
        mia.PANEL_W,
        0.215,
        "c",
        "UQ",
        mia.PANEL["uq"],
        "panel_c",
        title_offset=0.008,
    )
    mia.panel(ax, mia.PANEL_X, 0.020, mia.PANEL_W, 0.175, "d", "Legend", mia.PANEL["legend"], "panel_d")

    draw_side_story(ax)
    draw_encoder_panel(ax, assets)
    draw_skip_connections(ax)
    decoder_output = mia.draw_decoder_panel(ax)
    mia.draw_uq_panel(ax, assets, decoder_output, uncertainty_percentile)
    mia.draw_legend_panel(ax)
    return fig


def _find_gid(fig: Figure, gid: str):
    for artist in fig.findobj():
        if artist.get_gid() == gid:
            return artist
    return None


def _style_module_figure(fig: Figure, short_title: str, context: str, prefix: str) -> Figure:
    fig.set_facecolor("white")
    ax = fig.axes[0]
    frame = _find_gid(fig, f"{prefix}_frame")
    if frame is not None:
        frame.set_facecolor("white")
        frame.set_linewidth(0.72)

    title = _find_gid(fig, f"{prefix}_title")
    if title is not None:
        title.set_text(short_title)
        title.set_fontsize(7.4)
        title.set_fontweight("bold")
    note = _find_gid(fig, f"{prefix}_context")
    if note is not None:
        note.set_text(context)
        note.set_fontsize(5.4)

    for artist in ax.texts:
        artist.set_fontfamily("serif")
    return fig


def build_fg_gim() -> Figure:
    configure()
    fig = module_figures.draw_fg_gim()
    _style_module_figure(
        fig,
        "FG-GIM",
        "L3–L5 · pooled grid 8³ · local 3³ graph · auxiliary fusion",
        "fg_gim",
    )
    ax = fig.axes[0]

    # The configured auxiliary path is concat(raw, refined) -> 1x1x1 Conv,
    # not element-wise addition.  Correct the legacy draft accordingly.
    symbol = _find_gid(fig, "fg_residual_add_symbol")
    if symbol is not None:
        symbol.set_text("C")
        symbol.set_fontsize(6.2)
    old_arrow = _find_gid(fig, "fg_add_to_output")
    if old_arrow is not None:
        old_arrow.remove()

    module_figures.module_cuboid(
        ax,
        0.866,
        0.505,
        0.028,
        0.125,
        "1³\nConv",
        "fg_aux_projection",
        front="#CBB9DD",
        top="#EEE6F6",
        side="#8E75AA",
        edge="#695293",
        fontsize=4.8,
    )
    arch.arrow(
        ax,
        (0.842, 0.505),
        (0.850, 0.505),
        "fg_concat_to_projection",
        color=arch.INK,
        linewidth=0.72,
        mutation_scale=4.8,
    )
    arch.arrow(
        ax,
        (0.884, 0.505),
        (0.892, 0.505),
        "fg_projection_to_output",
        color=arch.INK,
        linewidth=0.72,
        mutation_scale=4.8,
    )
    return fig


def build_cg_gfm() -> Figure:
    configure()
    fig = module_figures.draw_cg_gfm()
    return _style_module_figure(
        fig,
        "CG-GFM",
        "L6 · 256-D tokens · 8 heads · 2 Transformer blocks",
        "cg_gfm",
    )


def build_fdfm() -> Figure:
    configure()
    fig = module_figures.draw_fdfm()
    result = _style_module_figure(
        fig,
        "FDFM",
        "decoder feature guidance · D0→D3 · D1→D4 · D2→D5",
        "fdfm",
    )
    formula = _find_gid(fig, "fd_formula")
    if formula is not None:
        formula.set_fontsize(5.3)
    return result


def export(fig: Figure, output_dir: Path, stem: str, title: str, description: str, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.png",
        output_dir / f"{stem}.tiff",
    ]
    fig.savefig(
        paths[0],
        format="svg",
        metadata={"Title": title, "Description": description, "Creator": "Python / Matplotlib"},
    )
    fig.savefig(
        paths[1],
        format="pdf",
        metadata={"Title": title, "Subject": description, "Creator": "Python / Matplotlib"},
    )
    width_mm = FIGURE_WIDTH_MM if stem == "dgcmfnet_overall" else MODULE_WIDTH_MM
    preview_dpi = 2200 / (width_mm / MM_PER_INCH)
    fig.savefig(paths[2], format="png", dpi=preview_dpi)
    fig.savefig(paths[3], format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    mia.flatten_rgb(paths[2])
    mia.flatten_rgb(paths[3])
    return paths


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset",
        type=Path,
        default=repo_root / "Paper/figures/assets/dgcmfnet_architecture_mri_slices.npz",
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "Paper/figures/dgcmfnet_tongxue_ppt_style",
    )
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

    figures = (
        (
            "dgcmfnet_overall",
            "DG-CMFNet architecture",
            "Overall architecture with encoder fusion, frequency-guided decoder, and uncertainty quantification",
            build_overall(assets, args.uncertainty_percentile),
        ),
        (
            "fg_gim",
            "Fine-grained Graph Interaction Module",
            "Pooled local cross-modal graph interaction with auxiliary skip fusion",
            build_fg_gim(),
        ),
        (
            "cg_gfm",
            "Coarse-grained Global Fusion Module",
            "Global Transformer interaction over four modality bottleneck token sets",
            build_cg_gfm(),
        ),
        (
            "fdfm",
            "Frequency-decoupled Fusion Module",
            "Deep low-frequency semantics guide shallow high-frequency detail",
            build_fdfm(),
        ),
    )
    for stem, title, description, figure in figures:
        for path in export(figure, args.output_dir, stem, title, description, args.dpi):
            print(path)


if __name__ == "__main__":
    main()
