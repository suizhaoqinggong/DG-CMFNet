#!/usr/bin/env python3
"""Create publication-ready DG-CMFNet experiment figures from recorded BraTS 2020 results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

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
plt.rcParams["xtick.major.width"] = 0.7
plt.rcParams["ytick.major.width"] = 0.7
plt.rcParams["xtick.major.size"] = 3
plt.rcParams["ytick.major.size"] = 3


REGIONS = ("WT", "TC", "ET", "Mean")
REGION_KEYS = ("wt", "tc", "et", "mean")
REGION_COLORS = {
    "WT": "#3775BA",
    "TC": "#D6942A",
    "ET": "#4E8A64",
    "Mean": "#B64342",
}
REGION_MARKERS = {"WT": "o", "TC": "s", "ET": "^", "Mean": "D"}
COMPARISON_COLORS = {
    "wo_all": "#AEB7C8",
    "wo_cg_gfm": "#8798B7",
    "wo_fg_gim": "#647FA9",
    "wo_fdfm": "#3E679C",
    "ours_8667": "#B64342",
    "CE-only": "#A8A8A8",
    "Focal-only": "#7884B4",
    "Dice-only": "#0F4D92",
}
LOSS_MARKERS = {
    "CE-only": "o",
    "Focal-only": "s",
    "Dice-only": "D",
}
LABELS = {
    "wo_all": "Backbone (w/o all)",
    "wo_cg_gfm": "w/o CG-GFM",
    "wo_fg_gim": "w/o FG-GIM",
    "wo_fdfm": "w/o FDFM",
    "ours_8667": "DG-CMFNet",
    "CE-only": "CE only",
    "Focal-only": "Focal only",
    "Dice-only": "Dice only",
}
COMPONENT_ORDER = ("wo_all", "wo_cg_gfm", "wo_fg_gim", "wo_fdfm", "ours_8667")
LOSS_ORDER = ("CE-only", "Focal-only", "Dice-only")
EXPORT_FORMATS = ("svg", "pdf", "tiff", "png")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "Paper" / "source_data" / "dgcmfnet_line_plots",
        help="Directory containing the raw experiment summaries.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "Paper" / "figures" / "dgcmfnet_mixed_figures",
        help="Directory for figure exports and QA notes.",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing source-data file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Source-data file is empty: {path}")
    return rows


def read_json(path: Path) -> object:
    if not path.exists():
        raise FileNotFoundError(f"Missing source-data file: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing source-data file: {path}")
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected an object at {path}:{line_number}")
                rows.append(payload)
    if not rows:
        raise ValueError(f"Source-data file is empty: {path}")
    return rows


def validate_comparison_rows(rows: Sequence[Mapping[str, str]], expected: set[str]) -> None:
    found = {row["variant"] for row in rows}
    if found != expected:
        raise ValueError(f"Comparison variants differ from the expected set: {sorted(found)}")
    for row in rows:
        if int(row["num_cases"]) != 74:
            raise ValueError(f"Expected 74 evaluation cases for {row['variant']}")
        dice = np.asarray([float(row[f"{key}_dice_mean"]) for key in REGION_KEYS])
        hd95 = np.asarray([float(row[f"{key}_hd95_mean"]) for key in REGION_KEYS])
        if not np.all(np.isfinite(dice)) or np.any((dice < 0) | (dice > 1)):
            raise ValueError(f"Invalid Dice values for {row['variant']}")
        if not np.all(np.isfinite(hd95)) or np.any(hd95 <= 0):
            raise ValueError(f"Invalid HD95 values for {row['variant']}")
        if not np.isclose(dice[:3].mean(), dice[3], atol=2e-6):
            raise ValueError(f"Mean Dice is inconsistent for {row['variant']}")
        if not np.isclose(hd95[:3].mean(), hd95[3], atol=2e-6):
            raise ValueError(f"Mean HD95 is inconsistent for {row['variant']}")


def set_panel_label(ax: Axes, label: str, x: float = -0.14) -> None:
    ax.text(
        x,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def style_axis(ax: Axes, ylabel: str, xlabel: str | None = None) -> None:
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    ax.tick_params(direction="out", labelsize=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.45, alpha=0.7)


def padded_limits(values: Iterable[float], minimum_margin: float) -> tuple[float, float]:
    data = np.asarray(list(values), dtype=float)
    span = float(data.max() - data.min())
    margin = max(span * 0.14, minimum_margin)
    return float(data.min() - margin), float(data.max() + margin)


def save_figure(fig: Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for suffix in EXPORT_FORMATS:
        kwargs: dict[str, object] = {"bbox_inches": "tight", "facecolor": "white"}
        if suffix in {"tiff", "png"}:
            kwargs["dpi"] = 600 if suffix == "tiff" else 300
        if suffix == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(output_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def plot_component_heatmaps(rows: Sequence[Mapping[str, str]], output_base: Path) -> None:
    by_variant = {row["variant"]: row for row in rows}
    dice = np.asarray(
        [[100.0 * float(by_variant[variant][f"{key}_dice_mean"]) for key in REGION_KEYS] for variant in COMPONENT_ORDER]
    )
    hd95 = np.asarray(
        [[float(by_variant[variant][f"{key}_hd95_mean"]) for key in REGION_KEYS] for variant in COMPONENT_ORDER]
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
    specifications = (
        (axes[0], dice, "Blues", "Dice score (%)", "{:.1f}"),
        (axes[1], hd95, "Blues_r", r"HD95 (mm) $\downarrow$", "{:.2f}"),
    )

    for panel, (ax, matrix, cmap, title, value_format) in enumerate(specifications):
        norm = Normalize(vmin=float(matrix.min()), vmax=float(matrix.max()))
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix[row_index, column_index]
                red, green, blue, _ = image.cmap(image.norm(value))
                luminance = 0.299 * red + 0.587 * green + 0.114 * blue
                ax.text(
                    column_index,
                    row_index,
                    value_format.format(value),
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color="white" if luminance < 0.48 else "#272727",
                    fontweight="bold" if row_index == len(COMPONENT_ORDER) - 1 else "normal",
                )
        ax.add_patch(
            Rectangle(
                (-0.5, len(COMPONENT_ORDER) - 1.5),
                len(REGIONS),
                1,
                fill=False,
                edgecolor="#B64342",
                linewidth=1.4,
                clip_on=False,
            )
        )
        ax.set_xticks(np.arange(len(REGIONS)))
        ax.set_xticklabels(REGIONS)
        ax.set_yticks(np.arange(len(COMPONENT_ORDER)))
        ax.set_yticklabels([LABELS[variant] for variant in COMPONENT_ORDER] if panel == 0 else [])
        ax.tick_params(axis="both", length=0, labelsize=7)
        ax.set_title(title, fontsize=8, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.025)
        colorbar.ax.tick_params(labelsize=6, width=0.5, length=2)
        colorbar.outline.set_linewidth(0.5)
        set_panel_label(ax, "a" if panel == 0 else "b", x=-0.28 if panel == 0 else -0.08)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    save_figure(fig, output_base)


def plot_loss_grouped_dots(rows: Sequence[Mapping[str, str]], output_base: Path) -> None:
    by_variant = {row["variant"]: row for row in rows}
    x = np.arange(len(REGIONS))
    offsets = np.linspace(-0.16, 0.16, len(LOSS_ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)
    all_dice: list[float] = []
    all_hd95: list[float] = []

    dice_by_loss: dict[str, list[float]] = {}
    hd95_by_loss: dict[str, list[float]] = {}
    for variant in LOSS_ORDER:
        row = by_variant[variant]
        dice_by_loss[variant] = [100.0 * float(row[f"{key}_dice_mean"]) for key in REGION_KEYS]
        hd95_by_loss[variant] = [float(row[f"{key}_hd95_mean"]) for key in REGION_KEYS]
        all_dice.extend(dice_by_loss[variant])
        all_hd95.extend(hd95_by_loss[variant])

    for region_index in range(len(REGIONS)):
        axes[0].vlines(
            x[region_index],
            min(dice_by_loss[variant][region_index] for variant in LOSS_ORDER),
            max(dice_by_loss[variant][region_index] for variant in LOSS_ORDER),
            color="#D8D8D8",
            linewidth=1.0,
            zorder=1,
        )
        axes[1].vlines(
            x[region_index],
            min(hd95_by_loss[variant][region_index] for variant in LOSS_ORDER),
            max(hd95_by_loss[variant][region_index] for variant in LOSS_ORDER),
            color="#D8D8D8",
            linewidth=1.0,
            zorder=1,
        )

    for offset, variant in zip(offsets, LOSS_ORDER):
        scatter_kwargs = {
            "s": 28,
            "color": COMPARISON_COLORS[variant],
            "marker": LOSS_MARKERS[variant],
            "edgecolor": "white",
            "linewidth": 0.55,
            "label": LABELS[variant],
            "zorder": 3,
        }
        axes[0].scatter(x + offset, dice_by_loss[variant], **scatter_kwargs)
        axes[1].scatter(x + offset, hd95_by_loss[variant], **scatter_kwargs)

    for panel, ax in enumerate(axes):
        ax.set_xticks(x)
        ax.set_xticklabels(REGIONS)
        set_panel_label(ax, "a" if panel == 0 else "b")
    style_axis(axes[0], "Dice score (%)")
    style_axis(axes[1], r"HD95 (mm) $\downarrow$")
    axes[0].set_ylim(*padded_limits(all_dice, 0.8))
    hd95_limits = padded_limits(all_hd95, 0.35)
    axes[1].set_ylim(max(0.0, hd95_limits[0]), hd95_limits[1])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=3,
        columnspacing=1.4,
        handletextpad=0.4,
    )
    save_figure(fig, output_base)


def load_sensitivity(data_dir: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for alpha in (1, 2):
        payload = read_json(data_dir / "raw" / f"uahl_alpha{alpha}_beta_sweep.json")
        if not isinstance(payload, list):
            raise ValueError(f"UAHL alpha={alpha} sweep must contain a list")
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError(f"UAHL alpha={alpha} sweep contains a non-object entry")
            row = {str(key): float(value) for key, value in item.items() if key != "run_dir" and key != "checkpoint"}
            rows.append(row)
    expected = {(float(alpha), beta) for alpha in (1, 2) for beta in (0.05, 0.1, 0.5, 1.0)}
    found = {(row["lambda_alpha"], row["lambda_beta"]) for row in rows}
    if found != expected:
        raise ValueError(f"Incomplete UAHL sweep: {sorted(found)}")
    return rows


def plot_sensitivity(rows: Sequence[Mapping[str, float]], output_base: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True, sharey=True)
    beta_values = np.asarray([0.05, 0.1, 0.5, 1.0])
    x = np.arange(len(beta_values))
    metric_keys = {
        "WT": "dsc_wt_percent",
        "TC": "dsc_tc_percent",
        "ET": "dsc_et_percent",
        "Mean": "dsc_mean_percent",
    }
    all_values: list[float] = []
    for panel, alpha in enumerate((1.0, 2.0)):
        ax = axes[panel]
        alpha_rows = sorted(
            (row for row in rows if row["lambda_alpha"] == alpha),
            key=lambda row: row["lambda_beta"],
        )
        for region, metric_key in metric_keys.items():
            values = [row[metric_key] for row in alpha_rows]
            all_values.extend(values)
            ax.plot(
                x,
                values,
                color=REGION_COLORS[region],
                marker=REGION_MARKERS[region],
                linewidth=1.45 if region == "Mean" else 1.15,
                markersize=4.0,
                markeredgecolor="white",
                markeredgewidth=0.4,
                label=region,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(["0.05", "0.1", "0.5", "1.0"])
        style_axis(ax, "Validation Dice (%)" if panel == 0 else "", r"$\lambda_{\beta}$")
        ax.set_title(rf"$\lambda_{{\alpha}}={int(alpha)}$", fontsize=8, pad=5)
        set_panel_label(ax, "a" if panel == 0 else "b")
    axes[0].set_ylim(*padded_limits(all_values, 0.6))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=4,
        columnspacing=1.2,
        handlelength=1.7,
        handletextpad=0.4,
    )
    save_figure(fig, output_base)


def validate_training_rows(rows: Sequence[Mapping[str, object]], label: str) -> None:
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(1, 201)):
        raise ValueError(f"{label} must contain exactly epochs 1-200")
    for row in rows:
        val = row.get("val")
        if not isinstance(val, dict):
            raise ValueError(f"{label} epoch {row['epoch']} is missing validation metrics")
        for key in ("brats_dice_wt", "brats_dice_tc", "brats_dice_et", "brats_dice_mean"):
            value = float(val[key])
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {key} for {label} epoch {row['epoch']}")


def moving_average(values: Sequence[float], window: int = 7) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    radius = window // 2
    return np.asarray(
        [data[max(0, index - radius) : min(len(data), index + radius + 1)].mean() for index in range(len(data))]
    )


def plot_training_convergence(
    dgcmfnet_rows: Sequence[Mapping[str, object]],
    backbone_rows: Sequence[Mapping[str, object]],
    output_base: Path,
) -> None:
    methods = (
        ("Backbone (w/o all)", backbone_rows, "#7884B4"),
        ("DG-CMFNet", dgcmfnet_rows, "#B64342"),
    )
    panels = (("brats_dice_mean", "Mean validation Dice (%)"), ("brats_dice_et", "ET validation Dice (%)"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)
    epochs = np.arange(1, 201)

    for panel_index, (metric_key, ylabel) in enumerate(panels):
        ax = axes[panel_index]
        all_values: list[float] = []
        for label, rows, color in methods:
            raw = np.asarray([100.0 * float(row["val"][metric_key]) for row in rows])  # type: ignore[index]
            smooth = moving_average(raw)
            all_values.extend(raw.tolist())
            ax.plot(epochs, raw, color=color, linewidth=0.45, alpha=0.18)
            ax.plot(epochs, smooth, color=color, linewidth=1.55, label=label)
            best_index = int(np.argmax(raw))
            ax.scatter(
                epochs[best_index],
                raw[best_index],
                s=18,
                color=color,
                edgecolor="white",
                linewidth=0.55,
                zorder=5,
            )
        style_axis(ax, ylabel, "Epoch")
        ax.set_xlim(1, 200)
        ax.set_xticks([1, 50, 100, 150, 200])
        ax.set_ylim(*padded_limits(all_values, 1.0))
        set_panel_label(ax, "a" if panel_index == 0 else "b")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=2,
        columnspacing=1.5,
        handlelength=2.2,
    )
    save_figure(fig, output_base)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_comparison_source_data(
    path: Path,
    datasets: Sequence[tuple[str, Sequence[Mapping[str, str]]]],
) -> None:
    output_rows: list[dict[str, object]] = []
    for figure, rows in datasets:
        for row in rows:
            for region, key in zip(REGIONS, REGION_KEYS):
                output_rows.append(
                    {
                        "figure": figure,
                        "setting": LABELS[row["variant"]],
                        "region": region,
                        "dice_percent": 100.0 * float(row[f"{key}_dice_mean"]),
                        "hd95_mm": float(row[f"{key}_hd95_mean"]),
                        "n_cases": int(row["num_cases"]),
                        "checkpoint_epoch": int(row["checkpoint_epoch"]),
                    }
                )
    write_csv(
        path,
        ("figure", "setting", "region", "dice_percent", "hd95_mm", "n_cases", "checkpoint_epoch"),
        output_rows,
    )


def write_sensitivity_source_data(path: Path, rows: Sequence[Mapping[str, float]]) -> None:
    output_rows: list[dict[str, object]] = []
    metric_keys = {
        "WT": "dsc_wt_percent",
        "TC": "dsc_tc_percent",
        "ET": "dsc_et_percent",
        "Mean": "dsc_mean_percent",
    }
    for row in sorted(rows, key=lambda item: (item["lambda_alpha"], item["lambda_beta"])):
        for region, key in metric_keys.items():
            output_rows.append(
                {
                    "lambda_alpha": row["lambda_alpha"],
                    "lambda_beta": row["lambda_beta"],
                    "region": region,
                    "validation_dice_percent": row[key],
                    "best_epoch": int(row["best_epoch"]),
                }
            )
    write_csv(
        path,
        ("lambda_alpha", "lambda_beta", "region", "validation_dice_percent", "best_epoch"),
        output_rows,
    )


def write_training_source_data(
    path: Path,
    dgcmfnet_rows: Sequence[Mapping[str, object]],
    backbone_rows: Sequence[Mapping[str, object]],
) -> None:
    output_rows: list[dict[str, object]] = []
    for label, rows in (("DG-CMFNet", dgcmfnet_rows), ("Backbone (w/o all)", backbone_rows)):
        for row in rows:
            val = row["val"]
            output_rows.append(
                {
                    "method": label,
                    "epoch": int(row["epoch"]),
                    "val_dice_wt_percent": 100.0 * float(val["brats_dice_wt"]),  # type: ignore[index]
                    "val_dice_tc_percent": 100.0 * float(val["brats_dice_tc"]),  # type: ignore[index]
                    "val_dice_et_percent": 100.0 * float(val["brats_dice_et"]),  # type: ignore[index]
                    "val_dice_mean_percent": 100.0 * float(val["brats_dice_mean"]),  # type: ignore[index]
                }
            )
    write_csv(
        path,
        (
            "method",
            "epoch",
            "val_dice_wt_percent",
            "val_dice_tc_percent",
            "val_dice_et_percent",
            "val_dice_mean_percent",
        ),
        output_rows,
    )


def write_notes(output_dir: Path) -> None:
    notes = """# DG-CMFNet mixed-chart figure notes

- Dataset: BraTS 2020.
- Component ablation: paired heatmaps are used because the evidence is a setting-by-region matrix. Darker cells indicate better performance; the full model is outlined in red.
- Loss comparison: grouped dot-range plots are used because the loss functions are discrete, unordered categories and the available data contain no uncertainty intervals.
- Component and loss panels: 74 held-out cases; cells or points are case-mean DSC or HD95 summaries at the recorded best checkpoint.
- UAHL sensitivity panels: best validation DSC from one training run per hyperparameter setting; no error bars are available.
- Convergence panels: one 200-epoch training run per method on the same split. Thin lines are raw epoch values; thick lines are centered 7-epoch moving averages. Dots mark the raw best epoch.
- HD95 is in millimetres and lower is better. Dice is reported as a percentage and higher is better.
- No statistical significance is asserted by these figures. The single-run sensitivity and convergence panels do not estimate seed-to-seed variability.
- The loss comparison contains Dice-only, CE-only, and Focal-only because a matched final 74-case UAHL HD95 evaluation was not available in the source summary.
- Primary export: editable SVG. Secondary exports: PDF, 600 dpi TIFF, and 300 dpi PNG.
"""
    (output_dir / "README.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw_dir = args.data_dir / "raw"
    component_rows = read_csv_rows(raw_dir / "component_ablation.csv")
    loss_rows = read_csv_rows(raw_dir / "loss_ablation.csv")
    validate_comparison_rows(component_rows, set(COMPONENT_ORDER))
    validate_comparison_rows(loss_rows, set(LOSS_ORDER))

    sensitivity_rows = load_sensitivity(args.data_dir)
    dgcmfnet_rows = read_jsonl(raw_dir / "dgcmfnet_metrics.jsonl")
    backbone_rows = read_jsonl(raw_dir / "backbone_metrics.jsonl")
    validate_training_rows(dgcmfnet_rows, "DG-CMFNet")
    validate_training_rows(backbone_rows, "Backbone")

    plot_component_heatmaps(component_rows, args.output_dir / "dgcmfnet_component_ablation_heatmaps")
    plot_loss_grouped_dots(loss_rows, args.output_dir / "dgcmfnet_loss_ablation_grouped_dots")
    plot_sensitivity(sensitivity_rows, args.output_dir / "dgcmfnet_uahl_sensitivity_lines")
    plot_training_convergence(
        dgcmfnet_rows,
        backbone_rows,
        args.output_dir / "dgcmfnet_training_convergence_lines",
    )

    write_comparison_source_data(
        args.data_dir / "comparison_source_data.csv",
        (("component_ablation", component_rows), ("loss_ablation", loss_rows)),
    )
    write_sensitivity_source_data(args.data_dir / "uahl_sensitivity_source_data.csv", sensitivity_rows)
    write_training_source_data(
        args.data_dir / "training_convergence_source_data.csv",
        dgcmfnet_rows,
        backbone_rows,
    )
    write_notes(args.output_dir)
    print(f"Wrote four mixed-chart figure bundles to {args.output_dir}")


if __name__ == "__main__":
    main()
