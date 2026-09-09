#!/usr/bin/env python3
"""Draw a formula-faithful three-module DG-CMFNet methodology illustration.

The public-facing labels follow the requested GIM/GFM/FGFM abbreviations, while
the subtitles preserve the terminology currently used in ``Paper/main.tex``:
FG-GIM, CG-GFM, and FDFM.  All equations below are transcribed from that file.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-dgcmfnet-modules"))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402


INK = "#25313B"
MUTED = "#66737E"
LINE = "#8C99A3"
WHITE = "#FFFFFF"
BLUE = "#3A78B8"
BLUE_PALE = "#E9F3FC"
GREEN = "#4E8B58"
GREEN_PALE = "#EAF5E9"
PURPLE = "#7456A6"
PURPLE_PALE = "#F0EBF8"
AMBER = "#B87819"
AMBER_PALE = "#FFF3DB"
CORAL = "#C9584D"
CORAL_PALE = "#FBE9E6"

MODALITIES = (
    ("T1", "#4E91D9"),
    ("T1ce", "#68B86B"),
    ("T2", "#9A6AD6"),
    ("FLAIR", "#EF7F45"),
)


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "stixsans",
            "font.size": 9.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "savefig.facecolor": WHITE,
        }
    )


def rounded_box(
    ax: Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    face: str,
    edge: str,
    fontsize: float = 8.0,
    weight: str = "semibold",
    radius: float = 0.015,
    zorder: float = 5,
) -> FancyBboxPatch:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.1,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=INK,
        linespacing=1.05,
        zorder=zorder + 1,
    )
    return patch


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    width: float = 1.05,
    style: str = "-",
    connectionstyle: str = "arc3",
    zorder: float = 4,
) -> FancyArrowPatch:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=9.5,
        color=color,
        linewidth=width,
        linestyle=style,
        connectionstyle=connectionstyle,
        shrinkA=1.5,
        shrinkB=1.5,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def path_arrow(
    ax: Axes,
    points: list[tuple[float, float]],
    *,
    color: str,
    width: float = 1.0,
    style: str = "-",
) -> None:
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=width, linestyle=style, zorder=3)
    arrow(ax, points[-2], points[-1], color=color, width=width, style=style)


def operator(ax: Axes, center: tuple[float, float], symbol: str, *, color: str) -> None:
    x, y = center
    ax.add_patch(Circle((x, y), 0.027, facecolor=WHITE, edgecolor=color, linewidth=1.4, zorder=7))
    ax.text(x, y, symbol, ha="center", va="center", fontsize=13, fontweight="bold", color=color, zorder=8)


def tensor(ax: Axes, xy: tuple[float, float], *, color: str, label: str, small: bool = False) -> None:
    x, y = xy
    w, h = (0.055, 0.075) if small else (0.068, 0.092)
    for offset in (0.014, 0.007, 0.0):
        ax.add_patch(
            Rectangle(
                (x + offset, y + offset),
                w,
                h,
                facecolor=WHITE if offset else color,
                edgecolor=color,
                linewidth=0.9,
                alpha=1.0 if offset == 0 else 0.82,
                zorder=5 - int(offset * 100),
            )
        )
    ax.text(x + w / 2, y + h + 0.026, label, ha="center", va="bottom", fontsize=8.3, color=INK, zorder=9)


def token_row(ax: Axes, xy: tuple[float, float], color: str, count: int = 5) -> None:
    x, y = xy
    for idx in range(count):
        ax.add_patch(
            Rectangle(
                (x + idx * 0.023, y),
                0.017,
                0.030,
                facecolor=color,
                edgecolor=color,
                linewidth=0.7,
                zorder=6,
            )
        )
    ax.text(x + count * 0.023 + 0.003, y + 0.015, "...", ha="left", va="center", fontsize=9, color=MUTED)


def formula_card(
    ax: Axes,
    lines: list[str],
    *,
    edge: str,
    columns: int = 1,
    fontsize: float = 8.4,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (0.025, 0.025),
            0.950,
            0.265,
            boxstyle="round,pad=0.010,rounding_size=0.012",
            facecolor="#FDFEFE",
            edgecolor=edge,
            linewidth=1.0,
            zorder=1,
        )
    )
    ax.text(0.045, 0.273, "Equations", ha="left", va="top", fontsize=8.6, fontweight="bold", color=edge)
    if columns == 1:
        ys = list(reversed([0.050 + idx * (0.188 / max(1, len(lines) - 1)) for idx in range(len(lines))]))
        for y, value in zip(ys, lines):
            ax.text(0.050, y, value, ha="left", va="center", fontsize=fontsize, color=INK)
        return

    split = (len(lines) + 1) // 2
    groups = (lines[:split], lines[split:])
    for col, group in enumerate(groups):
        if not group:
            continue
        x = 0.050 + col * 0.475
        ys = list(reversed([0.060 + idx * (0.172 / max(1, len(group) - 1)) for idx in range(len(group))]))
        for y, value in zip(ys, group):
            ax.text(x, y, value, ha="left", va="center", fontsize=fontsize, color=INK)


def panel_header(ax: Axes, title: str, subtitle: str, *, color: str, pale: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0.006, 0.006),
            0.988,
            0.988,
            boxstyle="round,pad=0.003,rounding_size=0.018",
            facecolor=WHITE,
            edgecolor=color,
            linewidth=1.3,
            zorder=0,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.006, 0.908),
            0.988,
            0.086,
            boxstyle="round,pad=0.003,rounding_size=0.018",
            facecolor=pale,
            edgecolor=color,
            linewidth=1.3,
            zorder=1,
        )
    )
    ax.text(0.030, 0.959, title, ha="left", va="center", fontsize=11.0, fontweight="bold", color=color)
    ax.text(0.970, 0.951, subtitle, ha="right", va="center", fontsize=7.7, color=MUTED)


def draw_gim(ax: Axes) -> None:
    panel_header(ax, "(a) GIM", "Fine-grained Graph Interaction · FG-GIM", color=GREEN, pale=GREEN_PALE)

    xs = (0.055, 0.155, 0.255, 0.355)
    for x, (name, color) in zip(xs, MODALITIES):
        tensor(ax, (x, 0.760), color=color, label=name, small=True)
        arrow(ax, (x + 0.028, 0.758), (0.180, 0.694), color=color, width=0.8)

    rounded_box(ax, (0.110, 0.640), 0.205, 0.060, "Adaptive AvgPool\n+ Flatten", face=GREEN_PALE, edge=GREEN)
    arrow(ax, (0.318, 0.670), (0.375, 0.670), color=GREEN)
    rounded_box(ax, (0.382, 0.640), 0.120, 0.060, "Shared\nProjection W", face=BLUE_PALE, edge=BLUE)
    arrow(ax, (0.505, 0.670), (0.552, 0.670), color=GREEN)

    graph_nodes = (
        (0.585, 0.710, 0), (0.625, 0.745, 1), (0.675, 0.714, 2), (0.718, 0.748, 3),
        (0.590, 0.650, 2), (0.642, 0.665, 0), (0.695, 0.655, 1), (0.736, 0.690, 3),
    )
    edges = ((0, 1), (1, 2), (2, 3), (0, 4), (1, 5), (2, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7))
    for i, j in edges:
        x1, y1, _ = graph_nodes[i]
        x2, y2, _ = graph_nodes[j]
        ax.plot((x1, x2), (y1, y2), color=LINE, linewidth=0.8, zorder=3)
    for x, y, modality in graph_nodes:
        ax.add_patch(Circle((x, y), 0.013, facecolor=MODALITIES[modality][1], edgecolor=WHITE, linewidth=0.7, zorder=6))
    ax.add_patch(Circle((0.653, 0.690), 0.078, fill=False, edgecolor=GREEN, linewidth=1.1, linestyle="--", zorder=4))
    ax.text(0.653, 0.777, r"local $\mathcal{N}(i)$", ha="center", va="bottom", fontsize=7.8, color=GREEN)
    ax.text(0.657, 0.620, "sparse cross-modal graph", ha="center", va="top", fontsize=7.3, color=MUTED)

    arrow(ax, (0.754, 0.690), (0.802, 0.690), color=GREEN)
    rounded_box(ax, (0.808, 0.642), 0.142, 0.095, "4-head\nAdditive GAT", face=GREEN_PALE, edge=GREEN, fontsize=8.4)

    arrow(ax, (0.878, 0.638), (0.878, 0.576), color=GREEN)
    rounded_box(
        ax,
        (0.752, 0.498),
        0.220,
        0.080,
        "Split · Reshape · Upsample\n1×1×1 Conv",
        face=BLUE_PALE,
        edge=BLUE,
        fontsize=7.2,
    )
    operator(ax, (0.697, 0.538), "+", color=GREEN)
    arrow(ax, (0.740, 0.538), (0.726, 0.538), color=GREEN)

    tensor(ax, (0.575, 0.482), color="#86BE79", label=r"$\tilde{X}_m^l$", small=True)
    arrow(ax, (0.670, 0.538), (0.642, 0.528), color=GREEN)

    path_arrow(
        ax,
        [(0.073, 0.760), (0.073, 0.435), (0.697, 0.435), (0.697, 0.510)],
        color=LINE,
        width=0.9,
    )
    ax.text(0.350, 0.421, "raw modality feature residual", ha="center", va="top", fontsize=7.2, color=MUTED)
    ax.text(0.500, 0.340, "Fine-grained novelty: anatomically local message passing across modalities", ha="center", va="center", fontsize=8.1, fontweight="semibold", color=GREEN)

    formula_card(
        ax,
        [
            r"$h_{m,i}=Wz_{m,i}$",
            r"$e_{(m,i),(n,j)}=\mathrm{LeakyReLU}\!\left(\mathbf{a}^{\top}[h_{m,i}\Vert h_{n,j}]\right)$",
            r"$\alpha_{(m,i),(n,j)}=\dfrac{\exp(e_{(m,i),(n,j)})}{\sum_{(n',j')\in\mathcal{N}(i)}\exp(e_{(m,i),(n',j')})}$",
            r"$\hat z_{m,i}=\sum_{(n,j)\in\mathcal{N}(i)}\alpha_{(m,i),(n,j)}Wz_{n,j}$",
            r"$\tilde X_m^l=X_m^l+\psi(\hat Z_m^l)$",
        ],
        edge=GREEN,
        fontsize=7.8,
    )


def draw_gfm(ax: Axes) -> None:
    panel_header(ax, "(b) GFM", "Coarse-grained Global Fusion · CG-GFM", color=PURPLE, pale=PURPLE_PALE)

    ys = (0.815, 0.745, 0.675, 0.605)
    token_start = 0.355
    for y, (name, color) in zip(ys, MODALITIES):
        ax.add_patch(Rectangle((0.045, y - 0.022), 0.055, 0.044, facecolor=color, edgecolor=color, linewidth=0.9, zorder=6))
        ax.text(0.027, y, name, ha="left", va="center", fontsize=7.5, fontweight="semibold", color=INK)
        arrow(ax, (0.103, y), (0.145, y), color=color, width=0.8)
        rounded_box(ax, (0.150, y - 0.030), 0.160, 0.055, "PatchEmbed + $P_m$", face=WHITE, edge=color, fontsize=7.2)
        arrow(ax, (0.313, y), (token_start, y), color=color, width=0.8)
        token_row(ax, (token_start, y - 0.015), color, count=4)

    operator(ax, (0.490, 0.700), "C", color=PURPLE)
    for y, (_, color) in zip(ys, MODALITIES):
        arrow(ax, (0.460, y), (0.478, 0.700), color=color, width=0.7)
    ax.text(0.490, 0.755, "concatenate", ha="center", va="bottom", fontsize=7.4, color=MUTED)
    arrow(ax, (0.518, 0.700), (0.552, 0.700), color=PURPLE)

    rounded_box(ax, (0.558, 0.595), 0.245, 0.210, "Pre-LN Transformer ×2", face=PURPLE_PALE, edge=PURPLE, fontsize=9.0)
    rounded_box(ax, (0.582, 0.686), 0.082, 0.058, "LN", face=WHITE, edge=PURPLE, fontsize=8.0)
    arrow(ax, (0.667, 0.715), (0.690, 0.715), color=PURPLE, width=0.8)
    rounded_box(ax, (0.694, 0.686), 0.082, 0.058, "8-head\nMHSA", face=BLUE_PALE, edge=BLUE, fontsize=7.0)
    rounded_box(ax, (0.582, 0.616), 0.082, 0.052, "LN", face=WHITE, edge=PURPLE, fontsize=8.0)
    arrow(ax, (0.667, 0.642), (0.690, 0.642), color=PURPLE, width=0.8)
    rounded_box(ax, (0.694, 0.616), 0.082, 0.052, "MLP\n(GELU)", face=CORAL_PALE, edge=CORAL, fontsize=7.0)
    path_arrow(ax, [(0.574, 0.715), (0.574, 0.765), (0.787, 0.765), (0.787, 0.724)], color=LINE, width=0.75)
    path_arrow(ax, [(0.574, 0.642), (0.574, 0.585), (0.787, 0.585), (0.787, 0.633)], color=LINE, width=0.75)
    ax.text(0.680, 0.580, "residual add after each sub-layer", ha="center", va="top", fontsize=7.0, color=MUTED)

    arrow(ax, (0.806, 0.700), (0.842, 0.700), color=PURPLE)
    rounded_box(ax, (0.848, 0.640), 0.120, 0.120, "Split ×4\n+ Reshape", face=BLUE_PALE, edge=BLUE, fontsize=8.0)
    for idx, (_, color) in enumerate(MODALITIES):
        x = 0.758 + idx * 0.058
        ax.add_patch(Rectangle((x, 0.490), 0.042, 0.075, facecolor=color, edgecolor=color, linewidth=0.9, zorder=6))
        arrow(ax, (0.908, 0.638), (x + 0.021, 0.568), color=color, width=0.7)
    ax.text(0.866, 0.470, r"$\{T_m''\}_{m=1}^{M}$", ha="center", va="top", fontsize=8.2, color=MUTED)

    ax.text(0.500, 0.420, "Coarse-grained novelty: every token can attend globally across all modalities", ha="center", va="center", fontsize=8.1, fontweight="semibold", color=PURPLE)

    formula_card(
        ax,
        [
            r"$T_m=\mathrm{PatchEmbed}(\tilde X_m)+P_m$",
            r"$T=[T_1\Vert T_2\Vert\cdots\Vert T_M]$",
            r"$\mathrm{Attention}(Q,K,V)=\mathrm{Softmax}\!\left(\dfrac{QK^{\top}}{\sqrt{d}}\right)V$",
            r"$T'=\mathrm{MHSA}(\mathrm{LN}(T))+T$",
            r"$T''=\mathrm{MLP}(\mathrm{LN}(T'))+T'$",
        ],
        edge=PURPLE,
        fontsize=8.0,
    )


def draw_fgfm(ax: Axes) -> None:
    panel_header(ax, "(c) FGFM", "Frequency-guided Fusion · paper term: FDFM", color=AMBER, pale=AMBER_PALE)

    tensor(ax, (0.050, 0.750), color="#6C87A0", label=r"Deep $F_d^i$", small=False)
    arrow(ax, (0.132, 0.795), (0.190, 0.795), color=AMBER)
    rounded_box(ax, (0.196, 0.758), 0.105, 0.070, "AvgPool", face=AMBER_PALE, edge=AMBER)
    ax.text(0.248, 0.742, r"$F_d^{low}$", ha="center", va="top", fontsize=8.5, color=AMBER)
    arrow(ax, (0.304, 0.795), (0.348, 0.795), color=AMBER)
    rounded_box(ax, (0.354, 0.758), 0.105, 0.070, "3×3×3\nConv", face=CORAL_PALE, edge=CORAL)
    arrow(ax, (0.462, 0.795), (0.506, 0.795), color=CORAL)
    rounded_box(ax, (0.512, 0.758), 0.100, 0.070, "Align /\nUpsample", face=WHITE, edge=LINE, fontsize=7.3)
    arrow(ax, (0.615, 0.795), (0.659, 0.795), color=AMBER)
    rounded_box(ax, (0.665, 0.758), 0.085, 0.070, "tanh", face=AMBER_PALE, edge=AMBER)
    ax.text(0.708, 0.742, r"gate $G$", ha="center", va="top", fontsize=8.3, color=AMBER)

    tensor(ax, (0.050, 0.555), color="#61A5D8", label=r"Shallow $F_s^i$", small=False)
    arrow(ax, (0.132, 0.600), (0.190, 0.600), color=BLUE)
    rounded_box(ax, (0.196, 0.563), 0.105, 0.070, "AvgPool", face=BLUE_PALE, edge=BLUE)
    ax.text(0.248, 0.547, r"$F_s^{low}$", ha="center", va="top", fontsize=8.5, color=BLUE)

    operator(ax, (0.402, 0.600), "−", color=BLUE)
    arrow(ax, (0.304, 0.600), (0.374, 0.600), color=BLUE)
    path_arrow(ax, [(0.090, 0.553), (0.090, 0.505), (0.402, 0.505), (0.402, 0.572)], color=LINE, width=0.9)
    ax.text(0.407, 0.548, r"$F_s^{high}$", ha="left", va="center", fontsize=8.5, color=CORAL)

    operator(ax, (0.590, 0.600), r"$\odot$", color=CORAL)
    arrow(ax, (0.430, 0.600), (0.562, 0.600), color=CORAL)
    path_arrow(ax, [(0.708, 0.755), (0.708, 0.682), (0.590, 0.682), (0.590, 0.628)], color=AMBER, width=1.0)
    ax.text(0.620, 0.615, r"$\hat F_s$", ha="left", va="center", fontsize=8.5, color=CORAL)

    operator(ax, (0.785, 0.600), "+", color=AMBER)
    arrow(ax, (0.618, 0.600), (0.757, 0.600), color=CORAL)

    # Critical formula-faithful bypass: F_s^low, not raw F_s^i, enters the final addition.
    path_arrow(ax, [(0.248, 0.560), (0.248, 0.455), (0.785, 0.455), (0.785, 0.572)], color=BLUE, width=1.15)
    ax.text(0.505, 0.438, r"add back $F_s^{low}$", ha="center", va="top", fontsize=7.6, color=BLUE, fontweight="semibold")

    tensor(ax, (0.865, 0.555), color="#E9BC54", label=r"Refined $\tilde F_s$", small=False)
    arrow(ax, (0.813, 0.600), (0.862, 0.600), color=AMBER)
    ax.text(0.500, 0.365, "Frequency novelty: deep semantics modulate shallow boundary detail", ha="center", va="center", fontsize=8.1, fontweight="semibold", color=AMBER)

    formula_card(
        ax,
        [
            r"$F_d^{low}=\mathrm{AvgPool}(F_d^i)$",
            r"$F_s^{low}=\mathrm{AvgPool}(F_s^i)$",
            r"$F_s^{high}=F_s^i-F_s^{low}$",
            r"$G=\tanh(\mathrm{Conv}(F_d^{low}))$",
            r"$\hat F_s=F_s^{high}\odot G$",
            r"$\tilde F_s=F_s^{low}+\hat F_s$",
        ],
        edge=AMBER,
        columns=2,
        fontsize=8.3,
    )


def build_figure() -> Figure:
    configure()
    fig = plt.figure(figsize=(18.0, 8.3), facecolor=WHITE)
    grid = fig.add_gridspec(1, 3, left=0.012, right=0.988, bottom=0.022, top=0.978, wspace=0.022)
    axes = [fig.add_subplot(grid[0, idx]) for idx in range(3)]
    draw_gim(axes[0])
    draw_gfm(axes[1])
    draw_fgfm(axes[2])
    return fig


def export(fig: Figure, output_dir: Path, stem: str, *, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{stem}.svg",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.png",
        output_dir / f"{stem}.tiff",
    ]
    metadata = {
        "Title": "DG-CMFNet GIM, GFM, and FGFM methodology illustration",
        "Creator": "Matplotlib",
        "Description": "Formula-faithful three-module scientific illustration grounded in Paper/main.tex",
    }
    fig.savefig(outputs[0], format="svg", metadata=metadata)
    fig.savefig(outputs[1], format="pdf", metadata={"Title": metadata["Title"], "Creator": metadata["Creator"]})
    fig.savefig(outputs[2], format="png", dpi=300, facecolor=WHITE)
    fig.savefig(outputs[3], format="tiff", dpi=dpi, facecolor=WHITE, pil_kwargs={"compression": "tiff_lzw"})
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Paper/figures/dgcmfnet_three_modules"),
    )
    parser.add_argument("--stem", default="dgcmfnet_gim_gfm_fgfm_formula_faithful")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig = build_figure()
    outputs = export(fig, args.output_dir, args.stem, dpi=args.dpi)
    plt.close(fig)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
