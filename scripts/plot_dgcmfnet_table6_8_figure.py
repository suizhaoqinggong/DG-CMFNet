#!/usr/bin/env python3
"""Plot three server-verified DG-CMFNet figures corresponding to Tables 6--8."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib as mpl
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "Paper" / "source_data" / "dgcmfnet_table6_8_visualization.csv"
DEFAULT_OUTPUT_DIR = ROOT / "Paper" / "figures"

REGIONS = ("WT", "TC", "ET", "Mean")
NEUTRAL = "#93A4BA"
ACCENT = "#B94A48"
GRID = "#DCE2E8"
TEXT = "#20252B"
MUTED = "#69727D"
PENDING_FACE = "#F4F5F6"
PANEL_HEADING_Y = 1.06
FIGURE_GRID_LEFT = 0.095
FIGURE_GRID_RIGHT = 0.955
FIGURE_CONTENT_CENTER_X = 0.525


@dataclass(frozen=True)
class Record:
    analysis: str
    setting: str
    region: str
    dice_percent: Optional[float]
    hd_mm: Optional[float]
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def optional_float(value: str) -> Optional[float]:
    value = value.strip()
    return None if not value else float(value)


def read_records(path: Path) -> list[Record]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    records = [
        Record(
            analysis=row["analysis"],
            setting=row["setting"],
            region=row["region"],
            dice_percent=optional_float(row["dice_percent"]),
            hd_mm=optional_float(row["hd_mm"]),
            status=row["status"],
        )
        for row in rows
    ]
    expected = {
        (analysis, setting, region)
        for analysis, settings in {
            "fg_gim": ("C' = {32, 64, 128}", "C' = {64, 128, 256}"),
            "fdfm": ("Before fusion", "After fusion"),
            "loss": ("Dice only", "CE only", "Focal only", "UAHL"),
        }.items()
        for setting in settings
        for region in REGIONS
    }
    observed = {(record.analysis, record.setting, record.region) for record in records}
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(f"Unexpected source-data keys; missing={missing}, extra={extra}")
    return records


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def panel_label(ax: plt.Axes, label: str, *, y: float = PANEL_HEADING_Y) -> None:
    ax.text(
        -0.13,
        y,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=TEXT,
    )


def plot_dumbbell(
    ax: plt.Axes,
    *,
    records: list[Record],
    analysis: str,
    title: str,
    settings: tuple[str, str],
    display_settings: tuple[str, str],
    metric: str,
    show_regions: bool,
    show_legend: bool = False,
) -> None:
    if metric not in {"dice", "hd"}:
        raise ValueError(f"Unsupported metric: {metric}")
    lookup = {
        (record.setting, record.region): record
        for record in records
        if record.analysis == analysis
    }
    values: dict[str, list[float]] = {setting: [] for setting in settings}
    for setting in settings:
        for region in REGIONS:
            record = lookup[(setting, region)]
            value = record.dice_percent if metric == "dice" else record.hd_mm
            if value is None:
                raise ValueError(f"Missing {metric} value for {analysis}/{setting}/{region}")
            values[setting].append(value)

    y = np.arange(len(REGIONS))[::-1]
    if metric == "dice":
        xlim = (81.0, 90.2)
        xticks = (82, 84, 86, 88, 90)
        metric_label = "Dice score (%)  ↑"
        delta_unit = " pp"
        label_offset = 0.17
    else:
        xlim = (1.5, 5.6)
        xticks = (2, 3, 4, 5)
        metric_label = "HD (mm)  ↓"
        delta_unit = " mm"
        label_offset = 0.09
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.65, len(REGIONS) - 0.05)
    first = values[settings[0]]
    second = values[settings[1]]
    for row, ypos in enumerate(y):
        value_a = first[row]
        value_b = second[row]
        ax.hlines(ypos, xlim[0], xlim[1], color=GRID, linewidth=0.65, zorder=0)
        ax.plot([value_a, value_b], [ypos, ypos], color="#AEB7C1", linewidth=1.6, zorder=2)
        ax.scatter(value_a, ypos, s=25, marker="o", color=NEUTRAL, edgecolor="white", linewidth=0.5, zorder=3)
        ax.scatter(value_b, ypos, s=28, marker="D", color=ACCENT, edgecolor="white", linewidth=0.5, zorder=4)
        delta = value_b - value_a
        label_x = max(value_a, value_b) + label_offset
        ha = "left"
        if label_x > xlim[1] - 0.35:
            label_x = min(value_a, value_b) - label_offset
            ha = "right"
        ax.text(
            label_x,
            ypos,
            f"{delta:+.2f}{delta_unit}",
            ha=ha,
            va="center",
            fontsize=5.7,
            color=ACCENT if delta != 0 else MUTED,
        )

    if title:
        ax.text(
            0,
            1.18 if show_legend else PANEL_HEADING_Y,
            title,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
            ha="left",
            color=TEXT,
        )
    if show_legend:
        handles = [
            mpl.lines.Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color=NEUTRAL,
                label=display_settings[0],
                markersize=4.2,
            ),
            mpl.lines.Line2D(
                [],
                [],
                marker="D",
                linestyle="none",
                color=ACCENT,
                label=display_settings[1],
                markersize=4.0,
            ),
        ]
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=2,
            fontsize=5.4,
            handletextpad=0.35,
            columnspacing=0.9,
            borderaxespad=0,
        )
    ax.set_xlabel(metric_label, labelpad=5, color=TEXT)
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", length=2.5, width=0.6, color="#8D969F")
    ax.set_yticks(y)
    ax.set_yticklabels(REGIONS if show_regions else [])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#8D969F")


def plot_grouped_bars(
    ax: plt.Axes,
    *,
    records: list[Record],
    analysis: str,
    title: str,
    settings: tuple[str, str],
    display_settings: tuple[str, str],
    metric: str,
    show_regions: bool,
    show_legend: bool = False,
) -> None:
    if metric not in {"dice", "hd"}:
        raise ValueError(f"Unsupported metric: {metric}")
    lookup = {
        (record.setting, record.region): record
        for record in records
        if record.analysis == analysis
    }
    values: dict[str, list[float]] = {setting: [] for setting in settings}
    for setting in settings:
        for region in REGIONS:
            record = lookup[(setting, region)]
            value = record.dice_percent if metric == "dice" else record.hd_mm
            if value is None:
                raise ValueError(f"Missing {metric} value for {analysis}/{setting}/{region}")
            values[setting].append(value)

    y = np.arange(len(REGIONS))[::-1]
    bar_height = 0.28
    bar_offset = 0.16
    first = values[settings[0]]
    second = values[settings[1]]
    if metric == "dice":
        xlim = (0.0, 100.0)
        xticks = (0, 20, 40, 60, 80, 100)
        metric_label = "Dice score (%)  \u2191"
        delta_unit = " pp"
        value_offset = 1.2
    else:
        xlim = (0.0, 6.5)
        xticks = (0, 1, 2, 3, 4, 5, 6)
        metric_label = "HD (mm)  \u2193"
        delta_unit = " mm"
        value_offset = 0.08

    bars_a = ax.barh(
        y + bar_offset,
        first,
        height=bar_height,
        color=NEUTRAL,
        edgecolor="white",
        linewidth=0.5,
        label=display_settings[0],
        zorder=3,
    )
    bars_b = ax.barh(
        y - bar_offset,
        second,
        height=bar_height,
        color=ACCENT,
        edgecolor="white",
        linewidth=0.5,
        label=display_settings[1],
        zorder=3,
    )
    for bars in (bars_a, bars_b):
        for bar in bars:
            value = bar.get_width()
            ax.text(
                value - value_offset,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}",
                ha="right",
                va="center",
                fontsize=5.3,
                fontweight="bold",
                color="white",
            )

    heading_y = 1.18 if show_legend else PANEL_HEADING_Y
    if title:
        ax.text(
            0,
            heading_y,
            title,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
            ha="left",
            color=TEXT,
        )
    mean_index = REGIONS.index("Mean")
    mean_delta = second[mean_index] - first[mean_index]
    ax.text(
        1,
        heading_y,
        f"Mean \u0394 {mean_delta:+.2f}{delta_unit}",
        transform=ax.transAxes,
        fontsize=5.7,
        fontweight="bold",
        va="bottom",
        ha="right",
        color=ACCENT if mean_delta != 0 else MUTED,
    )
    if show_legend:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=2,
            fontsize=5.4,
            handlelength=1.2,
            handletextpad=0.45,
            columnspacing=0.9,
            borderaxespad=0,
        )
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.65, len(REGIONS) - 0.05)
    ax.set_xlabel(metric_label, labelpad=5, color=TEXT)
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", length=2.5, width=0.6, color="#8D969F")
    ax.set_yticks(y)
    ax.set_yticklabels(REGIONS if show_regions else [])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.grid(axis="x", color=GRID, linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#8D969F")


def loss_matrix(records: list[Record], metric: str) -> np.ma.MaskedArray:
    methods = ("Dice only", "CE only", "Focal only", "UAHL")
    lookup = {(record.setting, record.region): record for record in records if record.analysis == "loss"}
    values = np.full((len(methods), len(REGIONS)), np.nan, dtype=float)
    for row, method in enumerate(methods):
        for column, region in enumerate(REGIONS):
            record = lookup[(method, region)]
            value = record.dice_percent if metric == "dice" else record.hd_mm
            if value is not None:
                values[row, column] = value
    return np.ma.masked_invalid(values)


def plot_heatmap(
    ax: plt.Axes,
    values: np.ma.MaskedArray,
    *,
    title: str,
    cmap_name: str,
    value_format: str,
    show_methods: bool,
    metric_label: str,
) -> None:
    methods = ("Dice only", "CE only", "Focal only", "UAHL")
    finite = values.compressed()
    if finite.size == 0:
        raise ValueError("Heatmap contains no recorded values")
    span = max(float(finite.max() - finite.min()), 1e-6)
    norm = Normalize(vmin=float(finite.min() - 0.05 * span), vmax=float(finite.max() + 0.05 * span))
    cmap = mpl.colormaps[cmap_name].copy()
    cmap.set_bad(PENDING_FACE)
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            if np.ma.is_masked(value):
                rect = Rectangle(
                    (column - 0.5, row - 0.5),
                    1,
                    1,
                    facecolor=PENDING_FACE,
                    edgecolor="#C5CBD1",
                    hatch="////",
                    linewidth=0.5,
                )
                ax.add_patch(rect)
                ax.text(column, row, "—", ha="center", va="center", color=MUTED, fontsize=8)
            else:
                rgba = cmap(norm(float(value)))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = "white" if luminance < 0.53 else TEXT
                ax.text(
                    column,
                    row,
                    value_format.format(float(value)),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=6.4,
                    fontweight="bold" if methods[row] == "UAHL" else "normal",
                )

    ax.add_patch(
        Rectangle(
            (-0.5, len(methods) - 1.5),
            len(REGIONS),
            1,
            fill=False,
            edgecolor=ACCENT,
            linewidth=1.4,
            zorder=10,
            clip_on=False,
        )
    )
    if title:
        ax.text(
            0,
            PANEL_HEADING_Y,
            title,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
            ha="left",
            color=TEXT,
        )
    ax.set_xticks(np.arange(len(REGIONS)), REGIONS)
    ax.set_yticks(np.arange(len(methods)), methods if show_methods else [])
    ax.tick_params(axis="both", length=0, pad=4)
    ax.set_xticks(np.arange(-0.5, len(REGIONS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    colorbar = ax.figure.colorbar(image, ax=ax, orientation="horizontal", fraction=0.08, pad=0.22, aspect=24)
    colorbar.ax.tick_params(labelsize=5.5, length=2, pad=2)
    colorbar.set_label(metric_label, fontsize=6, labelpad=3, color=TEXT)
    colorbar.outline.set_linewidth(0.5)


def add_method_legend(figure: plt.Figure, display_settings: tuple[str, str]) -> None:
    handles = [
        mpl.lines.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=NEUTRAL,
            label=display_settings[0],
            markersize=4.5,
        ),
        mpl.lines.Line2D(
            [],
            [],
            marker="D",
            linestyle="none",
            color=ACCENT,
            label=display_settings[1],
            markersize=4.2,
        ),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(FIGURE_CONTENT_CENTER_X, 0.885),
        ncol=2,
        fontsize=6.2,
        handletextpad=0.35,
        columnspacing=1.2,
    )


def add_bar_legend(figure: plt.Figure, display_settings: tuple[str, str]) -> None:
    handles = [
        mpl.patches.Patch(facecolor=NEUTRAL, edgecolor="white", label=display_settings[0]),
        mpl.patches.Patch(facecolor=ACCENT, edgecolor="white", label=display_settings[1]),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(FIGURE_CONTENT_CENTER_X, 0.885),
        ncol=2,
        fontsize=6.2,
        handlelength=1.3,
        handletextpad=0.45,
        columnspacing=1.2,
    )


def build_comparison_figure(
    records: list[Record],
    *,
    analysis: str,
    settings: tuple[str, str],
    display_settings: tuple[str, str],
) -> plt.Figure:
    configure_style()
    figure = plt.figure(figsize=(7.2, 3.05), facecolor="white")
    grid = figure.add_gridspec(
        1,
        2,
        left=FIGURE_GRID_LEFT,
        right=FIGURE_GRID_RIGHT,
        top=0.735,
        bottom=0.245,
        wspace=0.29,
    )
    axes = [figure.add_subplot(grid[0, column]) for column in range(2)]
    add_method_legend(figure, display_settings)

    plot_dumbbell(
        axes[0],
        records=records,
        analysis=analysis,
        title="",
        settings=settings,
        display_settings=display_settings,
        metric="dice",
        show_regions=True,
    )
    plot_dumbbell(
        axes[1],
        records=records,
        analysis=analysis,
        title="",
        settings=settings,
        display_settings=display_settings,
        metric="hd",
        show_regions=False,
    )
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    return figure


def build_table6_figure(records: list[Record]) -> plt.Figure:
    return build_comparison_figure(
        records=records,
        analysis="fg_gim",
        settings=("C' = {32, 64, 128}", "C' = {64, 128, 256}"),
        display_settings=("C′: 32–64–128", "C′: 64–128–256"),
    )


def build_table7_figure(records: list[Record]) -> plt.Figure:
    configure_style()
    figure = plt.figure(figsize=(7.2, 3.05), facecolor="white")
    grid = figure.add_gridspec(
        1,
        2,
        left=FIGURE_GRID_LEFT,
        right=FIGURE_GRID_RIGHT,
        top=0.735,
        bottom=0.245,
        wspace=0.29,
    )
    axes = [figure.add_subplot(grid[0, column]) for column in range(2)]
    display_settings = ("Before fusion", "After fusion")
    add_bar_legend(figure, display_settings)

    plot_grouped_bars(
        axes[0],
        records=records,
        analysis="fdfm",
        title="",
        settings=("Before fusion", "After fusion"),
        display_settings=display_settings,
        metric="dice",
        show_regions=True,
    )
    plot_grouped_bars(
        axes[1],
        records=records,
        analysis="fdfm",
        title="",
        settings=("Before fusion", "After fusion"),
        display_settings=display_settings,
        metric="hd",
        show_regions=False,
    )
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    return figure


def build_table8_figure(records: list[Record]) -> plt.Figure:
    configure_style()
    figure = plt.figure(figsize=(7.2, 3.45), facecolor="white")
    grid = figure.add_gridspec(
        1,
        2,
        left=FIGURE_GRID_LEFT,
        right=FIGURE_GRID_RIGHT,
        top=0.795,
        bottom=0.205,
        wspace=0.29,
    )
    axes = [figure.add_subplot(grid[0, column]) for column in range(2)]

    plot_heatmap(
        axes[0],
        loss_matrix(records, "dice"),
        title="",
        cmap_name="Blues",
        value_format="{:.1f}",
        show_methods=True,
        metric_label="Dice score (%)  ↑",
    )
    plot_heatmap(
        axes[1],
        loss_matrix(records, "hd"),
        title="",
        cmap_name="Blues_r",
        value_format="{:.2f}",
        show_methods=False,
        metric_label="HD (mm)  ↓",
    )
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    return figure


def build_combined_figure(records: list[Record]) -> plt.Figure:
    configure_style()
    figure = plt.figure(figsize=(7.2, 7.0), facecolor="white")
    grid = figure.add_gridspec(
        3,
        2,
        left=FIGURE_GRID_LEFT,
        right=FIGURE_GRID_RIGHT,
        top=0.90,
        bottom=0.09,
        height_ratios=(1.0, 1.0, 1.18),
        hspace=0.72,
        wspace=0.29,
    )
    axes = [[figure.add_subplot(grid[row, column]) for column in range(2)] for row in range(3)]

    plot_dumbbell(
        axes[0][0],
        records=records,
        analysis="fg_gim",
        title="",
        settings=("C' = {32, 64, 128}", "C' = {64, 128, 256}"),
        display_settings=("C′: 32–64–128", "C′: 64–128–256"),
        metric="dice",
        show_regions=True,
        show_legend=True,
    )
    plot_dumbbell(
        axes[0][1],
        records=records,
        analysis="fg_gim",
        title="",
        settings=("C' = {32, 64, 128}", "C' = {64, 128, 256}"),
        display_settings=("C′: 32–64–128", "C′: 64–128–256"),
        metric="hd",
        show_regions=False,
        show_legend=True,
    )
    panel_label(axes[0][0], "a")

    plot_grouped_bars(
        axes[1][0],
        records=records,
        analysis="fdfm",
        title="",
        settings=("Before fusion", "After fusion"),
        display_settings=("Before fusion", "After fusion"),
        metric="dice",
        show_regions=True,
        show_legend=True,
    )
    plot_grouped_bars(
        axes[1][1],
        records=records,
        analysis="fdfm",
        title="",
        settings=("Before fusion", "After fusion"),
        display_settings=("Before fusion", "After fusion"),
        metric="hd",
        show_regions=False,
        show_legend=True,
    )
    panel_label(axes[1][0], "b")

    plot_heatmap(
        axes[2][0],
        loss_matrix(records, "dice"),
        title="",
        cmap_name="Blues",
        value_format="{:.1f}",
        show_methods=True,
        metric_label="Dice score (%)  ↑",
    )
    plot_heatmap(
        axes[2][1],
        loss_matrix(records, "hd"),
        title="",
        cmap_name="Blues_r",
        value_format="{:.2f}",
        show_methods=False,
        metric_label="HD (mm)  ↓",
    )
    panel_label(axes[2][0], "c")
    return figure


def save_figure(figure: plt.Figure, output: Path) -> list[Path]:
    output.parent.mkdir(parents=True, exist_ok=True)
    png_path = output.with_suffix(".png")
    svg_path = output.with_suffix(".svg")
    pdf_path = output.with_suffix(".pdf")
    tiff_path = output.with_suffix(".tiff")
    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(svg_path, facecolor="white")
    figure.savefig(pdf_path, facecolor="white")
    figure.savefig(tiff_path, dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    return [png_path, svg_path, pdf_path, tiff_path]


def write_qa_notes(output: Path, source: Path, table: str, conclusion: str) -> Path:
    path = output.with_name(output.name + "_qa.md")
    path.write_text(
        "\n".join(
            [
                f"# DG-CMFNet {table} visualization QA",
                "",
                "- Figure archetype: quantitative comparison.",
                f"- Core conclusion: {conclusion}",
                "- All panels use the same 74-case BraTS 2020 validation split (seed 37) and "
                "center-crop 128³ evaluation.",
                *(
                    [
                        "- Chart form: grouped horizontal bars from a zero baseline; labels show "
                        "the source-data means, without error bars because the plotting source "
                        "contains no uncertainty fields."
                    ]
                    if table == "Table 7"
                    else []
                ),
                "- The boundary metric is displayed consistently as HD throughout the figure "
                "and curated source data.",
                "- UAHL uses lambda_alpha=2 and lambda_beta=1.0 in the server-verified controlled evaluation.",
                "- No statistical significance is asserted and no uncertainty intervals are "
                "available in the source summary.",
                "- Train and validation identifier hashes were identical across the six compared training runs.",
                f"- Source data: {source.name}.",
                "- Exports: editable SVG/PDF, 300 dpi PNG, and 600 dpi LZW-compressed TIFF.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    records = read_records(source)
    figure_specs = (
        (
            "Table 6",
            output_dir / "dgcmfnet_table6_fg_gim",
            build_table6_figure(records),
            "the larger FG-GIM embedding improves aggregate Dice and HD under the matched protocol.",
        ),
        (
            "Table 7",
            output_dir / "dgcmfnet_table7_fdfm",
            build_table7_figure(records),
            "placing FDFM after fusion improves aggregate Dice and HD under the matched protocol.",
        ),
        (
            "Table 8",
            output_dir / "dgcmfnet_table8_loss",
            build_table8_figure(records),
            "UAHL provides the strongest aggregate Dice and HD among the evaluated losses.",
        ),
    )
    saved: list[Path] = []
    for table, output, figure, conclusion in figure_specs:
        saved.extend(save_figure(figure, output))
        plt.close(figure)
        saved.append(write_qa_notes(output, source, table, conclusion))
    combined_figure = build_combined_figure(records)
    saved.extend(save_figure(combined_figure, output_dir / "dgcmfnet_table6_8_visualization"))
    plt.close(combined_figure)
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
