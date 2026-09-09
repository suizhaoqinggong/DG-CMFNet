#!/usr/bin/env python3
"""Plot nested case-level quantile bands for the BraTS 2023 comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter
import numpy as np

import plot_brats2020_case_level_boxplots as boxplots
from plot_brats2023_case_level_boxplots import METHODS


QUANTILE_BANDS = (
    (0.05, 0.95, 0.20, 0.72),
    (0.125, 0.875, 0.38, 0.48),
    (0.25, 0.75, 0.58, 0.18),
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "Paper" / "source_data" / "brats2023_boxplot",
        help="Directory containing the per-method case-level CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "Paper" / "figures" / "brats2023_case_level_quantile_boxplots",
        help="Output path without a file extension.",
    )
    return parser.parse_args()


def mix_with_white(color: str, white_fraction: float) -> tuple[float, float, float]:
    rgb = np.asarray(mcolors.to_rgb(color))
    return tuple(rgb * (1.0 - white_fraction) + white_fraction)


def read_penalty_counts(data_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    required = ("wt_hd95", "tc_hd95", "et_hd95")
    for method in METHODS:
        path = data_dir / f"{method.key}.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = set(required) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path.name} is missing class-level HD95 columns: {sorted(missing)}")
            counts[method.key] = sum(
                any(float(row[column]) > 300.0 for column in required) for row in reader
            )
    return counts


def quantile_rows(
    data: dict[str, dict[str, np.ndarray]], penalty_counts: dict[str, int]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    quantiles = (0.05, 0.125, 0.25, 0.5, 0.75, 0.875, 0.95)
    names = ("p05", "p12_5", "p25", "median", "p75", "p87_5", "p95")
    for method in METHODS:
        for metric in ("mean_dice", "mean_hd95"):
            values = data[method.key][metric]
            row: dict[str, object] = {
                "method": method.label,
                "family": method.family,
                "metric": metric,
                "n": len(values),
                "mean": float(np.mean(values)),
            }
            row.update(
                {
                    name: float(value)
                    for name, value in zip(names, np.quantile(values, quantiles))
                }
            )
            row["empty_region_penalty_cases"] = penalty_counts[method.key]
            rows.append(row)
    return rows


def add_quantile_bands(
    ax: plt.Axes,
    data: dict[str, dict[str, np.ndarray]],
    metric: str,
    positions: np.ndarray,
) -> None:
    for method, position in zip(METHODS, positions):
        values = data[method.key][metric]
        face = boxplots.COLORS[method.family]
        edge = boxplots.EDGE_COLORS[method.family]
        for lower_q, upper_q, height, white_fraction in QUANTILE_BANDS:
            lower, upper = np.quantile(values, (lower_q, upper_q))
            ax.add_patch(
                Rectangle(
                    (lower, position - height / 2),
                    upper - lower,
                    height,
                    facecolor=mix_with_white(face, white_fraction),
                    edgecolor=edge,
                    linewidth=0.65,
                    zorder=2,
                )
            )

        median = float(np.median(values))
        mean = float(np.mean(values))
        ax.plot(
            [median, median],
            [position - 0.31, position + 0.31],
            color="#272727",
            linewidth=1.15,
            solid_capstyle="butt",
            zorder=4,
        )
        ax.plot(
            mean,
            position,
            marker="D",
            markerfacecolor="white",
            markeredgecolor="#272727",
            markeredgewidth=0.65,
            markersize=3.3,
            linestyle="none",
            zorder=5,
        )

    ax.set_yticks(positions)
    ax.set_yticklabels([method.label for method in METHODS])
    for tick, method in zip(ax.get_yticklabels(), METHODS):
        if method.family == "Ours":
            tick.set_color(boxplots.EDGE_COLORS["Ours"])
            tick.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=3, width=0.7)
    ax.xaxis.grid(True, color="#E6E6E6", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.set_ylim(0.3, len(METHODS) + 0.7)

    for index in range(1, len(METHODS)):
        if METHODS[index - 1].family != METHODS[index].family:
            boundary = (positions[index - 1] + positions[index]) / 2
            ax.axhline(boundary, color="#BEBEBE", linewidth=0.65)


def draw_figure(
    data: dict[str, dict[str, np.ndarray]],
    output: Path,
) -> list[Path]:
    positions = np.arange(len(METHODS), 0, -1)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 5.55), sharey=True)
    fig.subplots_adjust(left=0.175, right=0.975, bottom=0.115, top=0.825, wspace=0.17)

    add_quantile_bands(axes[0], data, "mean_dice", positions)
    axes[0].set_xlabel("Case-level mean Dice")
    axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    dice_p05 = min(float(np.quantile(data[m.key]["mean_dice"], 0.05)) for m in METHODS)
    axes[0].set_xlim(max(0.0, np.floor((dice_p05 - 0.02) / 0.05) * 0.05), 1.0)

    add_quantile_bands(axes[1], data, "mean_hd95", positions)
    axes[1].set_xlabel("Case-level mean HD95 (mm; log scale)")
    axes[1].set_xscale("log")
    hd_p05 = min(float(np.quantile(data[m.key]["mean_hd95"], 0.05)) for m in METHODS)
    hd_p95 = max(float(np.quantile(data[m.key]["mean_hd95"], 0.95)) for m in METHODS)
    axes[1].set_xlim(max(0.5, hd_p05 * 0.8), hd_p95 * 1.25)
    axes[1].xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[1].tick_params(axis="y", labelleft=False)

    for label, ax in zip(("a", "b"), axes):
        ax.text(
            0.012,
            0.988,
            label,
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.9},
            zorder=10,
        )

    fig.suptitle(
        "BraTS 2023 case-level performance quantiles",
        x=0.5,
        y=0.97,
        ha="center",
        fontsize=9.5,
        fontweight="bold",
    )
    legend_handles = [
        Patch(
            facecolor=boxplots.COLORS[family],
            edgecolor=boxplots.EDGE_COLORS[family],
            label=f"{family}-based",
        )
        for family in ("U-Net", "Transformer", "Mamba")
    ]
    legend_handles.extend(
        [
            Patch(
                facecolor=boxplots.COLORS["Ours"],
                edgecolor=boxplots.EDGE_COLORS["Ours"],
                linewidth=1.1,
                label="DG-CMFNet",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor="white",
                markeredgecolor="#272727",
                markersize=3.8,
                label="Mean",
            ),
        ]
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=5,
        columnspacing=1.1,
        handlelength=1.4,
        fontsize=6.7,
    )
    fig.text(
        0.5,
        0.875,
        "Nested bands: P5–P95, P12.5–P87.5 and P25–P75; vertical line, median; diamond, mean",
        ha="center",
        va="center",
        fontsize=6.4,
        color="#444444",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for extension, dpi in (("svg", 300), ("pdf", 300), ("tiff", 600), ("png", 300)):
        path = output.with_suffix(f".{extension}")
        fig.savefig(path, dpi=dpi, facecolor="white")
        saved.append(path)
    plt.close(fig)
    return saved


def main() -> None:
    args = parse_args()
    boxplots.METHODS = METHODS
    case_ids, data = boxplots.load_and_validate(args.data_dir)
    penalty_counts = read_penalty_counts(args.data_dir)
    boxplots.write_csv(
        args.output.with_name(args.output.name + "_quantiles.csv"),
        quantile_rows(data, penalty_counts),
    )
    saved = draw_figure(data, args.output)
    print(f"Validated {len(METHODS)} methods on {len(case_ids)} identical cases.")
    print(f"Empty-region penalty cases: {penalty_counts}")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
