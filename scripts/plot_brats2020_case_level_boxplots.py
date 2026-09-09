#!/usr/bin/env python3
"""Create publication-ready case-level boxplots for the BraTS 2020 comparison."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter
import numpy as np
from scipy.stats import wilcoxon


# Keep text editable in the primary SVG export.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7.5
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["legend.frameon"] = False


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    family: str
    expected_dice_pct: float
    expected_hd95: float


METHODS = (
    Method("unet", "U-Net", "U-Net", 85.94, 4.26),
    Method("resunet", "ResU-Net", "U-Net", 86.28, 3.63),
    Method("attention_unet", "Attention U-Net", "U-Net", 84.25, 4.44),
    Method("vt_unet", "VT-UNet", "Transformer", 85.06, 3.19),
    Method("transbts", "TransBTS", "Transformer", 86.19, 3.30),
    Method("nestedformer", "NestedFormer", "Transformer", 86.44, 3.67),
    Method("segformer3d", "SegFormer3D", "Transformer", 82.81, 3.46),
    Method("slim_unetr", "Slim UNETR", "Transformer", 83.82, 3.51),
    Method("segmamba", "SegMamba", "Mamba", 86.12, 3.76),
    Method("segmamba_v2", "SegMamba-V2", "Mamba", 85.68, 4.44),
    Method("nnmamba", "nnMamba", "Mamba", 84.73, 4.25),
    Method("dgcmfnet", "DG-CMFNet (Ours)", "Ours", 86.83, 2.99),
)

COLORS = {
    "U-Net": "#D8E3F1",
    "Transformer": "#DAD6EB",
    "Mamba": "#CFE7E2",
    "Ours": "#E9AAA3",
}
EDGE_COLORS = {
    "U-Net": "#5C7391",
    "Transformer": "#6C638D",
    "Mamba": "#4F7D73",
    "Ours": "#B64342",
}
REQUIRED_COLUMNS = {"case_id", "mean_dice", "mean_hd95"}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "Paper" / "source_data" / "brats2020_boxplot",
        help="Directory containing one <method>.csv file per method.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "Paper" / "figures" / "brats2020_case_level_boxplots",
        help="Output path without a file extension.",
    )
    return parser.parse_args()


def read_case_data(path: Path) -> dict[str, dict[str, float]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing source-data file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        cases: dict[str, dict[str, float]] = {}
        for row in reader:
            case_id = row["case_id"].strip()
            if not case_id or case_id in cases:
                raise ValueError(f"Invalid or duplicate case_id in {path.name}: {case_id!r}")
            cases[case_id] = {
                "mean_dice": float(row["mean_dice"]),
                "mean_hd95": float(row["mean_hd95"]),
            }
    return cases


def read_summary_data(path: Path) -> dict[str, dict[str, float]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing source-data file: {path}")
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("cases")
    if not isinstance(rows, list):
        raise ValueError(f"{path.name} does not contain a case-level 'cases' list.")
    cases: dict[str, dict[str, float]] = {}
    for row in rows:
        missing = REQUIRED_COLUMNS - set(row)
        if missing:
            raise ValueError(f"{path.name} case entry is missing columns: {sorted(missing)}")
        case_id = str(row["case_id"]).strip()
        if not case_id or case_id in cases:
            raise ValueError(f"Invalid or duplicate case_id in {path.name}: {case_id!r}")
        cases[case_id] = {
            "mean_dice": float(row["mean_dice"]),
            "mean_hd95": float(row["mean_hd95"]),
        }
    return cases


def load_and_validate(data_dir: Path) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    raw: dict[str, dict[str, dict[str, float]]] = {}
    for method in METHODS:
        summary_path = data_dir / f"{method.key}.json"
        raw[method.key] = (
            read_summary_data(summary_path)
            if summary_path.exists()
            else read_case_data(data_dir / f"{method.key}.csv")
        )
    reference_ids = set(raw[METHODS[0].key])
    if not reference_ids:
        raise ValueError("Source-data files contain no cases.")
    for method in METHODS[1:]:
        ids = set(raw[method.key])
        if ids != reference_ids:
            missing = sorted(reference_ids - ids)
            extra = sorted(ids - reference_ids)
            raise ValueError(
                f"Case mismatch for {method.label}: missing={missing[:5]}, extra={extra[:5]}"
            )

    case_ids = sorted(reference_ids)
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for method in METHODS:
        dice = np.asarray([raw[method.key][case_id]["mean_dice"] for case_id in case_ids])
        hd95 = np.asarray([raw[method.key][case_id]["mean_hd95"] for case_id in case_ids])
        if not np.all(np.isfinite(dice)) or not np.all(np.isfinite(hd95)):
            raise ValueError(f"Non-finite values found for {method.label}.")
        if np.any((dice < 0) | (dice > 1)):
            raise ValueError(f"Dice values outside [0, 1] for {method.label}.")
        if np.any(hd95 <= 0):
            raise ValueError(f"HD95 values must be positive for the log-scale panel: {method.label}.")

        actual_dice_pct = float(dice.mean() * 100)
        actual_hd95 = float(hd95.mean())
        if round(actual_dice_pct, 2) != method.expected_dice_pct:
            raise ValueError(
                f"Mean Dice mismatch for {method.label}: expected "
                f"{method.expected_dice_pct:.2f}, got {actual_dice_pct:.4f}."
            )
        if round(actual_hd95, 2) != method.expected_hd95:
            raise ValueError(
                f"Mean HD95 mismatch for {method.label}: expected "
                f"{method.expected_hd95:.2f}, got {actual_hd95:.4f}."
            )
        aligned[method.key] = {"mean_dice": dice, "mean_hd95": hd95}
    return case_ids, aligned


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm family-wise error correction without an extra dependency."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def paired_statistics(data: dict[str, dict[str, np.ndarray]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    ours = data["dgcmfnet"]
    for metric in ("mean_dice", "mean_hd95"):
        pending: list[dict[str, object]] = []
        p_values: list[float] = []
        for method in METHODS[:-1]:
            baseline = data[method.key][metric]
            result = wilcoxon(ours[metric], baseline, alternative="two-sided", method="auto")
            row = {
                "metric": metric,
                "comparison": f"DG-CMFNet vs {method.label}",
                "n": len(baseline),
                "median_paired_difference": float(np.median(ours[metric] - baseline)),
                "wilcoxon_statistic": float(result.statistic),
                "p_raw": float(result.pvalue),
            }
            pending.append(row)
            p_values.append(float(result.pvalue))
        for row, p_holm in zip(pending, holm_adjust(p_values)):
            row["p_holm"] = p_holm
            row["significant_holm_0.05"] = p_holm < 0.05
            rows.append(row)
    return rows


def descriptive_statistics(data: dict[str, dict[str, np.ndarray]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for method in METHODS:
        for metric in ("mean_dice", "mean_hd95"):
            values = data[method.key][metric]
            rows.append(
                {
                    "method": method.label,
                    "family": method.family,
                    "metric": metric,
                    "n": len(values),
                    "mean": float(np.mean(values)),
                    "std_population": float(np.std(values, ddof=0)),
                    "median": float(np.median(values)),
                    "q1": float(np.quantile(values, 0.25)),
                    "q3": float(np.quantile(values, 0.75)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                }
            )
    return rows


def source_data_rows(
    case_ids: list[str], data: dict[str, dict[str, np.ndarray]]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for method in METHODS:
        for index, case_id in enumerate(case_ids):
            rows.append(
                {
                    "method": method.label,
                    "family": method.family,
                    "case_id": case_id,
                    "mean_dice": float(data[method.key]["mean_dice"][index]),
                    "mean_hd95_mm": float(data[method.key]["mean_hd95"][index]),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_boxplot(
    ax: plt.Axes,
    data: dict[str, dict[str, np.ndarray]],
    metric: str,
    positions: np.ndarray,
) -> None:
    arrays = [data[method.key][metric] for method in METHODS]
    boxplot = ax.boxplot(
        arrays,
        positions=positions,
        vert=False,
        widths=0.58,
        patch_artist=True,
        showmeans=True,
        showfliers=True,
        whis=1.5,
        medianprops={"color": "#272727", "linewidth": 1.15},
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "#272727",
            "markeredgewidth": 0.65,
            "markersize": 3.2,
        },
        whiskerprops={"color": "#767676", "linewidth": 0.75},
        capprops={"color": "#767676", "linewidth": 0.75},
        flierprops={
            "marker": "o",
            "markerfacecolor": "none",
            "markeredgecolor": "#767676",
            "markeredgewidth": 0.55,
            "markersize": 2.2,
            "alpha": 0.7,
        },
    )
    for method, box in zip(METHODS, boxplot["boxes"]):
        box.set_facecolor(COLORS[method.family])
        box.set_edgecolor(EDGE_COLORS[method.family])
        box.set_linewidth(1.15 if method.family == "Ours" else 0.8)

    ax.set_yticks(positions)
    ax.set_yticklabels([method.label for method in METHODS])
    for tick, method in zip(ax.get_yticklabels(), METHODS):
        if method.family == "Ours":
            tick.set_color(EDGE_COLORS["Ours"])
            tick.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=3, width=0.7)
    ax.xaxis.grid(True, color="#E6E6E6", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.set_ylim(0.3, len(METHODS) + 0.7)

    # Visually separate method families without hard-coding group sizes.
    for index in range(1, len(METHODS)):
        if METHODS[index - 1].family != METHODS[index].family:
            boundary = (positions[index - 1] + positions[index]) / 2
            ax.axhline(boundary, color="#BEBEBE", linewidth=0.65)


def draw_figure(
    data: dict[str, dict[str, np.ndarray]],
    output: Path,
    *,
    dataset_label: str = "BraTS 2020",
) -> list[Path]:
    positions = np.arange(len(METHODS), 0, -1)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 5.45), sharey=True)
    fig.subplots_adjust(left=0.175, right=0.985, bottom=0.105, top=0.865, wspace=0.16)

    add_boxplot(axes[0], data, "mean_dice", positions)
    axes[0].set_xlabel("Case-level mean Dice")
    axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    dice_min = min(float(data[m.key]["mean_dice"].min()) for m in METHODS)
    axes[0].set_xlim(max(0.0, np.floor((dice_min - 0.02) / 0.05) * 0.05), 1.0)

    add_boxplot(axes[1], data, "mean_hd95", positions)
    axes[1].set_xlabel("Case-level mean HD (mm; log scale)")
    axes[1].set_xscale("log")
    hd_min = min(float(data[m.key]["mean_hd95"].min()) for m in METHODS)
    hd_max = max(float(data[m.key]["mean_hd95"].max()) for m in METHODS)
    axes[1].set_xlim(max(0.5, hd_min * 0.8), hd_max * 1.25)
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
        f"{dataset_label} case-level performance distributions",
        x=0.5,
        y=0.965,
        ha="center",
        fontsize=9.5,
        fontweight="bold",
    )

    legend_handles = [
        Patch(
            facecolor=COLORS[family],
            edgecolor=EDGE_COLORS[family],
            label=f"{family}-based",
        )
        for family in ("U-Net", "Transformer", "Mamba")
    ]
    legend_handles.extend(
        [
            Patch(
                facecolor=COLORS["Ours"],
                edgecolor=EDGE_COLORS["Ours"],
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
        bbox_to_anchor=(0.5, 0.925),
        ncol=5,
        columnspacing=1.1,
        handlelength=1.4,
        fontsize=6.7,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for extension, dpi in (("svg", 300), ("pdf", 300), ("tiff", 600), ("png", 300)):
        path = output.with_suffix(f".{extension}")
        # Keep the fixed canvas so figure-centered titles and legends remain
        # centered after export; tight cropping is asymmetric because of the
        # long method labels on the left.
        fig.savefig(path, dpi=dpi, facecolor="white")
        saved.append(path)
    plt.close(fig)
    return saved


def main() -> None:
    args = parse_args()
    case_ids, data = load_and_validate(args.data_dir)
    write_csv(args.output.with_name(args.output.name + "_source_data.csv"), source_data_rows(case_ids, data))
    write_csv(args.output.with_name(args.output.name + "_summary.csv"), descriptive_statistics(data))
    write_csv(args.output.with_name(args.output.name + "_wilcoxon.csv"), paired_statistics(data))
    saved = draw_figure(data, args.output)
    print(f"Validated {len(METHODS)} methods on {len(case_ids)} identical cases.")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
