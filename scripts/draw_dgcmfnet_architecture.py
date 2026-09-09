"""Hand-draw the implementation-aligned DG-CMFNet overview figure.

The composition follows the panel-based visual language used by BUFNet Fig. 2
(warm encoder panel, cool decoder panel, separate uncertainty path, and an
explicit legend), while every module and connection follows this repository's
``configs/model.dgcmfnet_V2.toml`` and ``DGCMFNetV2`` implementation.

Only Matplotlib primitives are used so text and vector shapes remain editable
in the SVG and PDF exports.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-dgcmfnet-architecture"))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402


@dataclass(frozen=True)
class ArchitectureSpec:
    modalities: tuple[str, ...] = ("T1", "T1ce", "T2", "FLAIR")
    encoder_channels: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
    scales: tuple[str, ...] = ("1×", "1/2×", "1/4×", "1/8×", "1/16×", "1/32×")
    fg_gim_stages: tuple[int, ...] = (2, 3, 4)
    fg_gim_embed_dims: tuple[int, ...] = (64, 128, 256)
    cg_embed_dim: int = 256
    cg_heads: int = 8
    cg_layers: int = 2
    fdfm_mapping: tuple[tuple[int, int], ...] = ((0, 3), (1, 4), (2, 5))
    bottleneck_dropout: float = 0.2
    num_classes: int = 4


COLORS = {
    "ink": "#18242E",
    "muted": "#5C6872",
    "line": "#87939C",
    "warm_panel": "#FFF3CD",
    "cool_panel": "#E7F1FA",
    "uq_panel": "#F4F4F1",
    "white": "#FFFFFF",
    "feature": "#DCE6EF",
    "feature_top": "#F3F7FA",
    "feature_side": "#AAB8C5",
    "deep_feature": "#485868",
    "deep_side": "#253442",
    "upsample": "#D89569",
    "upsample_top": "#F2C5A8",
    "fg": "#A9D58B",
    "fg_edge": "#4D7B39",
    "cg": "#B7A5D8",
    "cg_edge": "#66528D",
    "fdfm": "#F5D978",
    "fdfm_edge": "#9A7717",
    "guidance": "#C94D42",
    "skip": "#334D65",
    "teal": "#4E8D91",
    "output": "#365F78",
    "seg_green": "#65A75D",
    "seg_red": "#D4554C",
    "seg_yellow": "#E1B94D",
}

MODALITY_COLORS = ("#D8764F", "#B34F6A", "#4B78B7", "#4A9691")


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.3,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def panel(ax: Axes, x: float, y: float, w: float, h: float, label: str, fill: str) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=COLORS["ink"], linewidth=0.9, zorder=0))
    ax.text(x + 0.007, y + h - 0.010, label, ha="left", va="top", fontsize=7.4, fontweight="bold", zorder=20)


def rounded_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 5.8,
    fontweight: str = "bold",
    linestyle: str = "-",
    linewidth: float = 0.75,
    radius: float = 0.006,
    text_color: str = COLORS["ink"],
    zorder: float = 5,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=text_color,
        linespacing=0.95,
        zorder=zorder + 1,
    )
    return patch


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = COLORS["ink"],
    linewidth: float = 0.75,
    linestyle: str = "-",
    mutation_scale: float = 6.5,
    connectionstyle: str = "arc3",
    zorder: float = 3,
) -> FancyArrowPatch:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=1.0,
        shrinkB=1.0,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def line(ax: Axes, points: Sequence[tuple[float, float]], *, color: str, linewidth: float = 0.75, linestyle: str = "-") -> None:
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=linewidth, linestyle=linestyle, zorder=2)


def slab(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = COLORS["feature"],
    edgecolor: str = COLORS["ink"],
    depth: float = 0.006,
    topcolor: str | None = None,
    sidecolor: str | None = None,
    linewidth: float = 0.55,
    zorder: float = 5,
) -> None:
    topcolor = topcolor or COLORS["feature_top"]
    sidecolor = sidecolor or COLORS["feature_side"]
    ax.add_patch(
        Polygon(
            [(x, y + h), (x + depth, y + h + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
            closed=True,
            facecolor=topcolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Polygon(
            [(x + w, y), (x + w + depth, y + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
            closed=True,
            facecolor=sidecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth, zorder=zorder + 0.1)
    )


def modality_feature_stack(ax: Axes, cx: float, cy: float, *, deep: bool = False) -> None:
    w, h = 0.0115, 0.058
    offsets = (0.0105, 0.0070, 0.0035, 0.0)
    for idx, offset in enumerate(offsets):
        base = COLORS["deep_feature"] if deep else COLORS["feature"]
        side = COLORS["deep_side"] if deep else COLORS["feature_side"]
        slab(
            ax,
            cx - w / 2 + offset,
            cy - h / 2 + offset * 0.45,
            w,
            h,
            facecolor=base,
            edgecolor=MODALITY_COLORS[idx],
            depth=0.0035,
            topcolor=COLORS["feature_top"] if not deep else "#687A8A",
            sidecolor=side,
            linewidth=0.65,
            zorder=5 + idx * 0.1,
        )


def decoder_feature(ax: Axes, cx: float, cy: float, *, deep: bool = False) -> None:
    if deep:
        slab(
            ax,
            cx - 0.008,
            cy - 0.034,
            0.016,
            0.068,
            facecolor=COLORS["deep_feature"],
            topcolor="#687A8A",
            sidecolor=COLORS["deep_side"],
            depth=0.005,
        )
    else:
        slab(ax, cx - 0.007, cy - 0.032, 0.014, 0.064, depth=0.0045)


def upsample_block(ax: Axes, cx: float, cy: float) -> None:
    slab(
        ax,
        cx - 0.007,
        cy - 0.034,
        0.014,
        0.068,
        facecolor=COLORS["upsample"],
        topcolor=COLORS["upsample_top"],
        sidecolor="#9A5C38",
        depth=0.0045,
    )


def concat_node(ax: Axes, x: float, y: float) -> None:
    """Draw an unambiguous concatenation operator.

    A letter C is used instead of a plus sign because the latter conventionally
    denotes element-wise summation in medical-imaging architecture diagrams.
    """
    ax.add_patch(Circle((x, y), 0.0072, facecolor=COLORS["white"], edgecolor=COLORS["ink"], linewidth=0.75, zorder=6))
    ax.text(x, y, "C", ha="center", va="center", fontsize=4.6, fontweight="bold", color=COLORS["ink"], zorder=7)


def segmentation_card(ax: Axes, x: float, y: float, w: float = 0.039, h: float = 0.064) -> None:
    slab(
        ax,
        x,
        y,
        w,
        h,
        facecolor="#202C33",
        topcolor="#4B5961",
        sidecolor="#121A1F",
        depth=0.005,
        linewidth=0.6,
    )
    ax.add_patch(Circle((x + 0.020, y + 0.032), 0.015, facecolor=COLORS["seg_green"], edgecolor="none", alpha=0.95, zorder=8))
    ax.add_patch(Circle((x + 0.024, y + 0.033), 0.009, facecolor=COLORS["seg_yellow"], edgecolor="none", alpha=0.98, zorder=9))
    ax.add_patch(Circle((x + 0.027, y + 0.035), 0.005, facecolor=COLORS["seg_red"], edgecolor="none", alpha=0.98, zorder=10))


def encoder_panel(ax: Axes, spec: ArchitectureSpec) -> list[tuple[float, float]]:
    x0, y0, w, h = 0.190, 0.620, 0.800, 0.350
    panel(ax, x0, y0, w, h, "(a) Multi-modal encoders", COLORS["warm_panel"])

    ax.text(0.211, 0.932, "MRI modalities", ha="left", va="center", fontsize=5.7, fontweight="bold")
    card_ys = (0.863, 0.816, 0.769, 0.722)
    for name, color, card_y in zip(spec.modalities, MODALITY_COLORS, card_ys):
        rounded_box(
            ax,
            0.208,
            card_y,
            0.055,
            0.029,
            name,
            facecolor=COLORS["white"],
            edgecolor=color,
            fontsize=5.8,
            text_color=color,
            radius=0.004,
        )
        arrow(ax, (0.265, card_y + 0.0145), (0.280, card_y + 0.0145), color=color, linewidth=0.65)
    line(ax, [(0.280, 0.736), (0.280, 0.878)], color=COLORS["line"], linewidth=0.7)
    arrow(ax, (0.280, 0.807), (0.300, 0.807), color=COLORS["ink"], linewidth=0.8)
    ax.text(0.242, 0.690, "shared weights\nparallel streams", ha="center", va="top", fontsize=4.9, color=COLORS["muted"])

    stage_x = [0.316, 0.405, 0.490, 0.590, 0.690, 0.790]
    stage_y = 0.807
    cg_x = 0.858

    # The six encoder levels form an uninterrupted feed-forward path. FG-GIM
    # refines only the L3-L5 tensors routed to the decoder skips; its outputs
    # are therefore drawn as side branches rather than inline encoder blocks.
    for stage_idx, current_stage_x in enumerate(stage_x):
        modality_feature_stack(ax, current_stage_x, stage_y, deep=stage_idx == len(stage_x) - 1)
        if stage_idx < len(stage_x) - 1:
            arrow(
                ax,
                (current_stage_x + 0.021, stage_y),
                (stage_x[stage_idx + 1] - 0.014, stage_y),
                color=COLORS["ink"],
            )

    fg_y = 0.714
    fg_sources: list[tuple[float, float]] = []
    for index, stage_idx in enumerate(spec.fg_gim_stages):
        module_x = stage_x[stage_idx]
        rounded_box(
            ax,
            module_x - 0.023,
            fg_y,
            0.046,
            0.042,
            "FG-GIM",
            facecolor=COLORS["fg"],
            edgecolor=COLORS["fg_edge"],
            fontsize=5.2,
        )
        arrow(
            ax,
            (module_x, stage_y - 0.038),
            (module_x, fg_y + 0.045),
            color=COLORS["fg_edge"],
            linewidth=0.7,
        )
        ax.text(
            module_x - 0.004,
            fg_y - 0.010,
            f"E={spec.fg_gim_embed_dims[index]}",
            ha="right",
            va="top",
            fontsize=4.5,
            color=COLORS["fg_edge"],
        )
        ax.text(
            module_x + 0.004,
            fg_y - 0.010,
            "raw+ref.→1³",
            ha="left",
            va="top",
            fontsize=4.3,
            color=COLORS["muted"],
        )
        fg_sources.append((module_x, fg_y - 0.003))

    rounded_box(
        ax,
        cg_x - 0.031,
        stage_y - 0.028,
        0.062,
        0.056,
        "CG-GFM",
        facecolor=COLORS["cg"],
        edgecolor=COLORS["cg_edge"],
        fontsize=5.7,
    )
    arrow(ax, (stage_x[-1] + 0.021, stage_y), (cg_x - 0.034, stage_y), color=COLORS["ink"])
    ax.text(
        cg_x,
        stage_y + 0.044,
        f"E={spec.cg_embed_dim} · {spec.cg_heads} heads · {spec.cg_layers} blocks",
        ha="center",
        va="bottom",
        fontsize=4.6,
        color=COLORS["cg_edge"],
    )

    label_y = 0.651
    for idx, (x, channels, scale) in enumerate(zip(stage_x, spec.encoder_channels, spec.scales)):
        ax.text(x + 0.004, label_y, f"E{idx + 1}\n{channels} ch · {scale}", ha="center", va="center", fontsize=4.8, linespacing=0.95)

    ax.text(
        0.505,
        0.936,
        "four colored planes = modality-specific features",
        ha="center",
        va="center",
        fontsize=5.0,
        color=COLORS["muted"],
    )
    ax.text(0.955, 0.683, "bottleneck", ha="right", va="center", fontsize=4.8, color=COLORS["muted"])

    # Encoder skip sources: E1/E2 are used directly, E3–E5 are routed after
    # FG-GIM refinement, and the bottleneck is routed after CG-GFM.
    direct_sources = [(stage_x[0], stage_y - 0.040), (stage_x[1], stage_y - 0.040)]
    return direct_sources + fg_sources + [(cg_x, stage_y - 0.035)]


def decoder_panel(
    ax: Axes,
    spec: ArchitectureSpec,
    skip_sources: list[tuple[float, float]],
) -> tuple[float, float]:
    x0, y0, w, h = 0.190, 0.345, 0.800, 0.267
    panel(ax, x0, y0, w, h, "(b) Shared frequency-guided decoder", COLORS["cool_panel"])
    ax.text(0.970, 0.589, "per-level modality concatenation", ha="right", va="top", fontsize=5.0, color=COLORS["muted"])

    # Decoder features are indexed deepest-to-shallowest, matching the code.
    # Align decoder stages with their encoder counterparts so skip paths stay
    # vertical and immediately readable, as in the reference figure.
    decoder_x = [0.858, 0.690, 0.590, 0.490, 0.405, 0.316]
    chain_y = 0.458
    concat_y = 0.545
    encoder_to_decoder = list(reversed(decoder_x))

    for idx, ((source_x, source_y), target_x) in enumerate(zip(skip_sources, encoder_to_decoder)):
        line(
            ax,
            [(source_x, source_y), (source_x, 0.602), (target_x, 0.568), (target_x, concat_y + 0.008)],
            color=COLORS["skip"],
            linewidth=0.68,
            linestyle=(0, (2.2, 1.8)),
        )
        arrow(ax, (target_x, concat_y + 0.010), (target_x, concat_y + 0.006), color=COLORS["skip"], linewidth=0.68)
        concat_node(ax, target_x, concat_y)
        arrow(ax, (target_x, concat_y - 0.008), (target_x, chain_y + 0.039), color=COLORS["skip"], linewidth=0.68)

    for idx, x in enumerate(decoder_x):
        decoder_feature(ax, x, chain_y, deep=idx == 0)
        ax.text(x, 0.501, f"D{idx}", ha="center", va="bottom", fontsize=4.7, fontweight="bold")

    for right_x, left_x in zip(decoder_x[:-1], decoder_x[1:]):
        up_x = (right_x + left_x) / 2
        arrow(ax, (right_x - 0.012, chain_y), (up_x + 0.010, chain_y), color=COLORS["ink"])
        upsample_block(ax, up_x, chain_y)
        arrow(ax, (up_x - 0.012, chain_y), (left_x + 0.012, chain_y), color=COLORS["ink"])

    # Frequency guidance follows the configured D0→D3, D1→D4, D2→D5 mapping.
    lanes = (0.364, 0.377, 0.390)
    for pair_idx, ((semantic_idx, boundary_idx), lane_y) in enumerate(zip(spec.fdfm_mapping, lanes), start=1):
        semantic_x = decoder_x[semantic_idx]
        boundary_x = decoder_x[boundary_idx]
        module_w, module_h = 0.052, 0.025
        module_x = boundary_x - module_w / 2
        module_y = 0.407
        rounded_box(
            ax,
            module_x,
            module_y,
            module_w,
            module_h,
            f"FDFM {pair_idx}",
            facecolor=COLORS["fdfm"],
            edgecolor=COLORS["fdfm_edge"],
            fontsize=4.6,
            radius=0.004,
        )
        line(
            ax,
            [(semantic_x, chain_y - 0.038), (semantic_x, lane_y), (boundary_x, lane_y), (boundary_x, module_y - 0.003)],
            color=COLORS["guidance"],
            linewidth=0.72,
        )
        arrow(ax, (boundary_x, module_y - 0.003), (boundary_x, module_y), color=COLORS["guidance"], linewidth=0.72)
        arrow(ax, (boundary_x, module_y + module_h), (boundary_x, chain_y - 0.038), color=COLORS["guidance"], linewidth=0.72)

    ax.text(
        0.965,
        0.353,
        "deep semantic → shallow structural guidance",
        ha="right",
        va="bottom",
        fontsize=4.7,
        color=COLORS["guidance"],
        bbox={"facecolor": COLORS["cool_panel"], "edgecolor": "none", "pad": 0.8},
        zorder=8,
    )

    rounded_box(
        ax,
        0.226,
        0.435,
        0.026,
        0.047,
        "1×1×1\nConv",
        facecolor=COLORS["white"],
        edgecolor=COLORS["output"],
        fontsize=4.4,
        radius=0.003,
    )
    arrow(ax, (decoder_x[-1] - 0.012, chain_y), (0.254, chain_y), color=COLORS["ink"])
    segmentation_card(ax, 0.198, 0.426, w=0.025, h=0.064)
    arrow(ax, (0.226, chain_y), (0.224, chain_y), color=COLORS["ink"])
    ax.text(0.211, 0.503, "Softmax", ha="center", va="bottom", fontsize=4.6, fontweight="bold")

    return 0.211, y0


def uncertainty_panel(ax: Axes, spec: ArchitectureSpec, output_x: float, decoder_bottom: float) -> None:
    x0, y0, w, h = 0.190, 0.154, 0.800, 0.183
    panel(ax, x0, y0, w, h, "(c) Uncertainty-aware optimization and inference", COLORS["uq_panel"])

    line(
        ax,
        [(output_x, decoder_bottom + 0.081), (output_x, 0.326), (0.590, 0.326)],
        color=COLORS["ink"],
        linewidth=0.72,
    )
    arrow(ax, (0.263, 0.326), (0.263, 0.261), color=COLORS["ink"], linewidth=0.72)
    arrow(ax, (0.590, 0.326), (0.590, 0.265), color=COLORS["ink"], linewidth=0.72)

    # Training branch.
    rounded_box(
        ax,
        0.211,
        0.183,
        0.333,
        0.112,
        "",
        facecolor=COLORS["white"],
        edgecolor=COLORS["line"],
        linestyle=(0, (3, 2)),
        linewidth=0.75,
        radius=0.003,
        zorder=1,
    )
    ax.text(
        0.221,
        0.283,
        "Training · UAHL supervision",
        ha="left",
        va="top",
        fontsize=5.6,
        fontweight="bold",
        zorder=7,
    )
    rounded_box(
        ax,
        0.231,
        0.224,
        0.065,
        0.034,
        "prediction",
        facecolor="#E6EEF3",
        edgecolor=COLORS["output"],
        fontsize=4.8,
        fontweight="normal",
        radius=0.004,
    )
    rounded_box(
        ax,
        0.231,
        0.187,
        0.065,
        0.027,
        "ground truth",
        facecolor="#F2E7E4",
        edgecolor=COLORS["guidance"],
        fontsize=4.6,
        fontweight="normal",
        radius=0.004,
    )
    rounded_box(
        ax,
        0.327,
        0.215,
        0.082,
        0.049,
        "UAHL",
        facecolor=COLORS["fdfm"],
        edgecolor=COLORS["fdfm_edge"],
        fontsize=6.0,
    )
    arrow(ax, (0.299, 0.240), (0.324, 0.240), color=COLORS["ink"])
    arrow(ax, (0.299, 0.201), (0.326, 0.221), color=COLORS["ink"], connectionstyle="arc3,rad=-0.18")
    ax.text(
        0.465,
        0.240,
        r"$\mathcal{L}_{\mathrm{Dice}} + \lambda_{\alpha}\mathcal{L}_{\mathrm{Focal}}$" "\n" r"$+\;\lambda_{\beta}\mathcal{L}_{\mathrm{Entropy}}$",
        ha="center",
        va="center",
        fontsize=5.4,
        color=COLORS["guidance"],
        linespacing=1.2,
        zorder=7,
    )

    # Inference branch.
    rounded_box(
        ax,
        0.556,
        0.183,
        0.416,
        0.112,
        "",
        facecolor=COLORS["white"],
        edgecolor=COLORS["line"],
        linestyle=(0, (3, 2)),
        linewidth=0.75,
        radius=0.003,
        zorder=1,
    )
    ax.text(
        0.566,
        0.283,
        f"Inference · MC dropout (bottleneck p={spec.bottleneck_dropout:.1f})",
        ha="left",
        va="top",
        fontsize=5.6,
        fontweight="bold",
        zorder=7,
    )
    # Offset slabs indicate repeated stochastic forward passes.
    for offset in (0.010, 0.007, 0.004, 0.001):
        slab(
            ax,
            0.572 + offset,
            0.210 + offset * 0.4,
            0.031,
            0.043,
            facecolor="#32424D",
            topcolor="#596974",
            sidecolor="#1D2930",
            depth=0.003,
            linewidth=0.45,
        )
    ax.text(
        0.590,
        0.234,
        "MC\n× $T$",
        ha="center",
        va="center",
        fontsize=4.7,
        fontweight="bold",
        color=COLORS["white"],
        linespacing=0.9,
        zorder=8,
    )
    rounded_box(
        ax,
        0.632,
        0.211,
        0.103,
        0.047,
        "aggregate\nstochastic outputs",
        facecolor="#E6EEF3",
        edgecolor=COLORS["output"],
        fontsize=4.6,
        fontweight="normal",
        radius=0.004,
    )
    arrow(ax, (0.617, 0.234), (0.629, 0.234), color=COLORS["ink"])

    output_boxes = [
        (0.765, 0.248, "mean prediction", COLORS["seg_green"]),
        (0.765, 0.218, r"expected entropy  $U_{ale}$", COLORS["seg_yellow"]),
        (0.765, 0.188, r"class variance  $U_{epi}$", COLORS["seg_red"]),
    ]
    for box_x, box_y, label, color in output_boxes:
        rounded_box(
            ax,
            box_x,
            box_y,
            0.190,
            0.023,
            label,
            facecolor="#F8FAFB",
            edgecolor=color,
            fontsize=4.5,
            fontweight="normal",
            radius=0.003,
        )

    branch_start = (0.738, 0.234)
    branch_targets = ((0.762, 0.2595), (0.762, 0.2295), (0.762, 0.1995))
    branch_radii = (-0.18, 0.0, 0.18)
    for target, radius in zip(branch_targets, branch_radii):
        arrow(
            ax,
            branch_start,
            target,
            color=COLORS["ink"],
            linewidth=0.65,
            mutation_scale=5.5,
            connectionstyle=f"arc3,rad={radius}",
        )


def legend_panel(ax: Axes) -> None:
    x0, y0, w, h = 0.190, 0.018, 0.800, 0.128
    panel(ax, x0, y0, w, h, "(d) Legend", COLORS["white"])

    # Row 1: operations and connection types.
    row1_y = 0.094
    slab(ax, 0.225, row1_y - 0.022, 0.010, 0.044, depth=0.004)
    ax.text(0.245, row1_y, "Conv3D → IN → LeakyReLU", ha="left", va="center", fontsize=4.9)
    slab(
        ax,
        0.405,
        row1_y - 0.022,
        0.010,
        0.044,
        facecolor=COLORS["deep_feature"],
        topcolor="#687A8A",
        sidecolor=COLORS["deep_side"],
        depth=0.004,
    )
    ax.text(0.425, row1_y, "stride-2 Conv3D / bottleneck", ha="left", va="center", fontsize=4.9)
    upsample_block(ax, 0.633, row1_y)
    ax.text(0.650, row1_y, "trilinear ↑ → Conv3D", ha="left", va="center", fontsize=4.9)
    line(ax, [(0.785, row1_y), (0.820, row1_y)], color=COLORS["skip"], linestyle=(0, (2, 1.8)), linewidth=0.8)
    ax.text(0.827, row1_y, "skip concat", ha="left", va="center", fontsize=4.9)
    concat_node(ax, 0.915, row1_y)
    ax.text(0.928, row1_y, "concat", ha="left", va="center", fontsize=4.9)

    # Row 2: named modules and frequency-guidance connection.
    row2_y = 0.047
    rounded_box(ax, 0.218, row2_y - 0.014, 0.052, 0.028, "FG-GIM", facecolor=COLORS["fg"], edgecolor=COLORS["fg_edge"], fontsize=4.8)
    ax.text(0.280, row2_y, "fine graph interaction", ha="left", va="center", fontsize=4.8)
    rounded_box(ax, 0.405, row2_y - 0.014, 0.052, 0.028, "CG-GFM", facecolor=COLORS["cg"], edgecolor=COLORS["cg_edge"], fontsize=4.8)
    ax.text(0.467, row2_y, "global fusion", ha="left", va="center", fontsize=4.8)
    rounded_box(ax, 0.567, row2_y - 0.014, 0.052, 0.028, "FDFM", facecolor=COLORS["fdfm"], edgecolor=COLORS["fdfm_edge"], fontsize=4.8)
    ax.text(0.629, row2_y, "frequency fusion", ha="left", va="center", fontsize=4.8)
    arrow(ax, (0.735, row2_y), (0.770, row2_y), color=COLORS["guidance"], linewidth=0.8)
    ax.text(0.778, row2_y, "semantic guidance", ha="left", va="center", fontsize=4.8)
    modality_feature_stack(ax, 0.900, row2_y + 0.007)
    ax.text(0.936, row2_y + 0.007, "4 modalities", ha="left", va="center", fontsize=4.8)


def side_narrative(ax: Axes) -> None:
    """Draw a compact numbered storyline beside the three main panels."""
    blocks = [
        (0.812, "1", COLORS["fg_edge"], "Weight-shared\nmodality encoder +\ndual-granularity\ncross-modal fusion"),
        (0.478, "2", COLORS["output"], "Single decoder with\nfrequency-decoupled\nsemantic guidance"),
        (0.242, "3", COLORS["guidance"], "UAHL optimization and\nMC-dropout uncertainty\nestimation"),
    ]
    for y, number, color, text_value in blocks:
        ax.text(0.078, y, text_value, ha="center", va="center", fontsize=6.8, fontweight="bold", linespacing=1.12)
        ax.add_patch(Circle((0.164, y), 0.0145, facecolor=color, edgecolor=COLORS["ink"], linewidth=0.65, zorder=8))
        ax.text(0.164, y, number, ha="center", va="center", fontsize=6.6, fontweight="bold", color=COLORS["white"], zorder=9)

    arrow(ax, (0.164, 0.790), (0.164, 0.503), color=COLORS["line"], linewidth=0.75, mutation_scale=7.0, zorder=2)
    arrow(ax, (0.164, 0.456), (0.164, 0.267), color=COLORS["line"], linewidth=0.75, mutation_scale=7.0, zorder=2)


def build_figure(spec: ArchitectureSpec) -> Figure:
    configure_matplotlib()
    fig = plt.figure(figsize=(7.2, 4.8), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    side_narrative(ax)
    skip_sources = encoder_panel(ax, spec)
    output_x, decoder_bottom = decoder_panel(ax, spec, skip_sources)
    uncertainty_panel(ax, spec, output_x, decoder_bottom)
    legend_panel(ax)
    return fig


def export_figure(fig: Figure, output_dir: Path, stem: str, dpi: int, preview_dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.tiff",
        output_dir / f"{stem}.png",
    ]
    fig.savefig(
        outputs[0],
        format="svg",
        metadata={
            "Title": "DG-CMFNet architecture",
            "Creator": "Matplotlib",
            "Description": "Implementation-aligned overview of DG-CMFNet",
        },
    )
    fig.savefig(
        outputs[1],
        format="pdf",
        metadata={
            "Title": "DG-CMFNet architecture",
            "Author": "DG-CMFNet project",
            "Subject": "Dual-granularity cross-modal fusion network for brain tumor segmentation",
            "Creator": "Matplotlib",
        },
    )
    fig.savefig(outputs[2], format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(outputs[3], format="png", dpi=preview_dpi)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("Paper/figures"))
    parser.add_argument("--stem", default="dgcmfnet_architecture_submission")
    parser.add_argument("--dpi", type=int, default=600, help="TIFF resolution")
    parser.add_argument("--preview-dpi", type=int, default=300, help="PNG preview resolution")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig = build_figure(ArchitectureSpec())
    outputs = export_figure(fig, args.output_dir, args.stem, args.dpi, args.preview_dpi)
    plt.close(fig)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
