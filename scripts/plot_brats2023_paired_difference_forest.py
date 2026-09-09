#!/usr/bin/env python3
"""Plot paired case-level improvements of DG-CMFNet over BraTS 2023 baselines."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.stats import wilcoxon

import plot_brats2020_case_level_boxplots as boxplots
from plot_brats2023_case_level_boxplots import METHODS


BASELINES = METHODS[:-1]
REQUIRED_COLUMNS = {"case_id", "mean_dice", "mean_hd95"}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "Paper" / "source_data" / "brats2023_forest_server",
        help="Directory containing server-exported per-case CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "Paper" / "figures" / "brats2023_paired_difference_forest",
        help="Output path without a file extension.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=20_000,
        help="Number of paired bootstrap resamples (default: 20,000).",
    )
    parser.add_argument("--seed", type=int, default=20260812, help="Bootstrap random seed.")
    return parser.parse_args()


def read_case_csv(path: Path) -> dict[str, dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing server source-data file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        rows: dict[str, dict[str, float]] = {}
        for row in reader:
            case_id = row["case_id"].strip()
            if not case_id or case_id in rows:
                raise ValueError(f"Invalid or duplicate case_id in {path.name}: {case_id!r}")
            rows[case_id] = {
                "mean_dice": float(row["mean_dice"]),
                "mean_hd95": float(row["mean_hd95"]),
            }
    return rows


def load_paired_data(data_dir: Path) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    raw = {method.key: read_case_csv(data_dir / f"{method.key}.csv") for method in METHODS}
    reference_ids = set(raw["dgcmfnet"])
    if not reference_ids:
        raise ValueError("Server source-data files contain no cases.")
    for method in METHODS:
        ids = set(raw[method.key])
        if ids != reference_ids:
            raise ValueError(
                f"Case mismatch for {method.label}: "
                f"missing={sorted(reference_ids - ids)[:5]}, extra={sorted(ids - reference_ids)[:5]}"
            )

    case_ids = sorted(reference_ids)
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for method in METHODS:
        aligned[method.key] = {
            metric: np.asarray([raw[method.key][case_id][metric] for case_id in case_ids])
            for metric in ("mean_dice", "mean_hd95")
        }
        for metric, values in aligned[method.key].items():
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite {metric} values for {method.label}.")
    return case_ids, aligned


def bootstrap_mean_ci(
    differences: np.ndarray,
    *,
    resamples: int,
    rng: np.random.Generator,
    chunk_size: int = 2_000,
) -> tuple[float, float]:
    if resamples < 1_000:
        raise ValueError("Use at least 1,000 bootstrap resamples for a stable interval.")
    estimates: list[np.ndarray] = []
    remaining = resamples
    while remaining:
        size = min(chunk_size, remaining)
        indices = rng.integers(0, len(differences), size=(size, len(differences)))
        estimates.append(differences[indices].mean(axis=1))
        remaining -= size
    lower, upper = np.quantile(np.concatenate(estimates), (0.025, 0.975))
    return float(lower), float(upper)


def holm_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def calculate_statistics(
    data: dict[str, dict[str, np.ndarray]],
    *,
    resamples: int,
    seed: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(seed)
    ours = data["dgcmfnet"]

    for metric in ("mean_dice", "mean_hd95"):
        metric_rows: list[dict[str, object]] = []
        raw_p_values: list[float] = []
        for method in BASELINES:
            # Both panels use a common direction: positive values favor DG-CMFNet.
            differences = (
                ours[metric] - data[method.key][metric]
                if metric == "mean_dice"
                else data[method.key][metric] - ours[metric]
            )
            ci_low, ci_high = bootstrap_mean_ci(
                differences,
                resamples=resamples,
                rng=rng,
            )
            test = wilcoxon(differences, alternative="two-sided", method="auto")
            p_raw = float(test.pvalue)
            row: dict[str, object] = {
                "metric": metric,
                "baseline": method.label,
                "family": method.family,
                "n_paired_cases": len(differences),
                "effect_direction": (
                    "DG-CMFNet minus baseline" if metric == "mean_dice" else "baseline minus DG-CMFNet"
                ),
                "mean_paired_difference": float(np.mean(differences)),
                "bootstrap_ci_95_low": ci_low,
                "bootstrap_ci_95_high": ci_high,
                "median_paired_difference": float(np.median(differences)),
                "dgcmfnet_win_rate": float(np.mean(differences > 0)),
                "tie_rate": float(np.mean(differences == 0)),
                "wilcoxon_statistic": float(test.statistic),
                "p_raw": p_raw,
                "bootstrap_resamples": resamples,
                "bootstrap_seed": seed,
            }
            metric_rows.append(row)
            raw_p_values.append(p_raw)

        for row, p_holm in zip(metric_rows, holm_adjust(raw_p_values)):
            row["p_holm"] = p_holm
            row["significant_holm_0.05"] = p_holm < 0.05
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def effect_text(row: dict[str, object], metric: str) -> str:
    estimate = float(row["mean_paired_difference"])
    low = float(row["bootstrap_ci_95_low"])
    high = float(row["bootstrap_ci_95_high"])
    if metric == "mean_dice":
        return f"{estimate * 100:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]"
    return f"{estimate:+.2f} [{low:+.2f}, {high:+.2f}]"


def draw_panel(
    ax: plt.Axes,
    rows: list[dict[str, object]],
    *,
    metric: str,
    positions: np.ndarray,
) -> None:
    estimates = np.asarray([float(row["mean_paired_difference"]) for row in rows])
    lows = np.asarray([float(row["bootstrap_ci_95_low"]) for row in rows])
    highs = np.asarray([float(row["bootstrap_ci_95_high"]) for row in rows])
    scale = 100.0 if metric == "mean_dice" else 1.0
    estimates *= scale
    lows *= scale
    highs *= scale

    extent = max(abs(float(lows.min())), abs(float(highs.max())))
    margin = max(extent * 0.18, 0.15 if metric == "mean_dice" else 0.2)
    x_min, x_max = -extent - margin, extent + margin
    ax.axvspan(0, x_max, color="#EDF6F0", zorder=0)
    ax.axvspan(x_min, 0, color="#F7EEEE", zorder=0)

    for row, method, position, estimate, low, high in zip(
        rows, BASELINES, positions, estimates, lows, highs
    ):
        color = boxplots.EDGE_COLORS[method.family]
        ci_excludes_zero = low > 0 or high < 0
        ax.plot([low, high], [position, position], color=color, linewidth=1.35, zorder=3)
        ax.plot([low, low], [position - 0.10, position + 0.10], color=color, linewidth=0.8, zorder=3)
        ax.plot([high, high], [position - 0.10, position + 0.10], color=color, linewidth=0.8, zorder=3)
        ax.scatter(
            estimate,
            position,
            s=31,
            marker="D",
            facecolor=color if ci_excludes_zero else "white",
            edgecolor=color,
            linewidth=0.9,
            zorder=4,
        )

    ax.axvline(0, color="#303030", linewidth=0.9, zorder=2)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.35, len(BASELINES) + 0.65)
    ax.set_yticks(positions)
    ax.set_yticklabels([method.label for method in BASELINES])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=3, width=0.7)
    ax.xaxis.grid(True, color="#DDDDDD", linewidth=0.5)
    ax.set_axisbelow(True)

    for index in range(1, len(BASELINES)):
        if BASELINES[index - 1].family != BASELINES[index].family:
            boundary = (positions[index - 1] + positions[index]) / 2
            ax.axhline(boundary, color="#BEBEBE", linewidth=0.65)

    if metric == "mean_dice":
        ax.set_xlabel("Paired improvement in mean Dice (percentage points)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+g}" if x else "0"))
    else:
        ax.set_xlabel("Paired reduction in mean HD (mm)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+g}" if x else "0"))

    ax.text(0.015, 1.015, "Favors baseline", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.2)
    ax.text(0.985, 1.015, "Favors DG-CMFNet", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2)


def draw_figure(rows: list[dict[str, object]], output: Path) -> list[Path]:
    positions = np.arange(len(BASELINES), 0, -1)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 5.25), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.125, top=0.82, wspace=0.15)

    dice_rows = [row for row in rows if row["metric"] == "mean_dice"]
    hd95_rows = [row for row in rows if row["metric"] == "mean_hd95"]
    draw_panel(axes[0], dice_rows, metric="mean_dice", positions=positions)
    draw_panel(axes[1], hd95_rows, metric="mean_hd95", positions=positions)
    axes[1].tick_params(axis="y", labelleft=False)

    for label, ax in zip(("a", "b"), axes):
        ax.text(
            0.012,
            0.985,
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
        "BraTS 2023 paired case-level improvement of DG-CMFNet",
        x=0.5,
        y=0.965,
        fontsize=9.5,
        fontweight="bold",
    )
    family_handles = [
        Patch(
            facecolor=boxplots.COLORS[family],
            edgecolor=boxplots.EDGE_COLORS[family],
            label=f"{family}-based",
        )
        for family in ("U-Net", "Transformer", "Mamba")
    ]
    family_handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="D",
                color="#555555",
                markerfacecolor="#555555",
                markersize=4,
                linewidth=1.2,
                label="Mean difference (95% CI)",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor="white",
                markeredgecolor="#555555",
                markersize=4,
                label="95% CI includes zero",
            ),
        ]
    )
    fig.legend(
        handles=family_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=5,
        columnspacing=0.9,
        handlelength=1.25,
        fontsize=6.2,
    )
    fig.text(
        0.5,
        0.855,
        "Points show paired mean differences across 254 cases; bars, paired bootstrap 95% CIs (20,000 resamples)",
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
    case_ids, data = load_paired_data(args.data_dir)
    rows = calculate_statistics(
        data,
        resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    stats_path = args.output.with_name(args.output.name + "_statistics.csv")
    write_csv(stats_path, rows)
    saved = draw_figure(rows, args.output)
    print(f"Validated {len(METHODS)} methods on {len(case_ids)} identical server cases.")
    print(f"Statistics: {stats_path}")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
