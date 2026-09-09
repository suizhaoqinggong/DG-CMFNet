"""Assemble the Slicer captures into a publication-ready ablation image plate."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.patches import Circle, Patch
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "runs" / "slicer_ablation_qualitative"
CAPTURE_ROOT = ROOT / "screenshots"
INPUT_ROOT = ROOT / "inputs"
OUTPUT_ROOT = ROOT / "final"

CASES = [("049", 94), ("002", 68), ("091", 71)]
METHODS = [
    ("FLAIR", "FLAIR"),
    ("GT", "GT"),
    ("w/o all", "wo_all"),
    ("w/o FG-GIM", "wo_fg_gim"),
    ("w/o CG-GFM", "wo_cg_gfm"),
    ("w/o FDFM", "wo_fdfm"),
    ("Ours", "ours"),
]

DIFFERENCE_COLOR = "#1597C6"
DIFFERENCE_THRESHOLD = 30

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def centered_square(image: np.ndarray) -> np.ndarray:
    """Remove Slicer's horizontal letterboxing without resampling the pixels."""
    height, width = image.shape[:2]
    side = min(height, width)
    x0 = (width - side) // 2
    y0 = (height - side) // 2
    return image[y0 : y0 + side, x0 : x0 + side]


def difference_circles(
    reference: np.ndarray,
    prediction: np.ndarray,
    view: str,
    max_circles: int,
) -> list[tuple[float, float, float]]:
    """Locate a few salient GT--prediction disagreement hotspots.

    The Slicer captures are pixel-aligned and differ only in their label-map
    overlays. We therefore measure RGB disagreement directly in display
    space. Fragmented disagreement is summarized by one adaptive large circle;
    otherwise local-density peaks and non-maximum suppression select a small
    number of non-overlapping annotations.
    """
    reference_rgb = reference[..., :3].astype(np.float32, copy=False)
    prediction_rgb = prediction[..., :3].astype(np.float32, copy=False)
    delta = np.max(np.abs(reference_rgb - prediction_rgb), axis=2)
    if max(float(reference_rgb.max()), float(prediction_rgb.max())) <= 1.0:
        delta *= 255.0
    mask = delta > DIFFERENCE_THRESHOLD
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    if not np.any(mask):
        return []

    # Full panels need compact marks; zoom panels can carry slightly larger
    # circles while retaining a consistent apparent size in the final plate.
    radius = 44.0 if view == "full" else 62.0
    sigma = 13.0 if view == "full" else 20.0

    # When disagreement is fragmented across several substantive components,
    # a pair of small hotspot circles understates the extent of the mismatch.
    # Consolidate those components into one adaptive circle covering the main
    # disagreement field. Tiny anti-aliased fragments are excluded from the
    # fit, and the radius is capped so the annotation remains readable.
    components, component_count = ndimage.label(mask)
    component_sizes = ndimage.sum(
        mask,
        components,
        index=np.arange(1, component_count + 1),
    )
    minimum_salient_size = max(128.0, float(mask.sum()) * 0.02)
    salient_labels = np.flatnonzero(component_sizes >= minimum_salient_size) + 1
    if len(salient_labels) >= 3:
        salient_mask = np.isin(components, salient_labels)
        yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
        weights = np.where(salient_mask, delta, 0.0).astype(np.float64)
        weight_sum = float(weights.sum())
        if weight_sum > 0:
            center_x = float((weights * xx).sum() / weight_sum)
            center_y = float((weights * yy).sum() / weight_sum)
            y_coordinates, x_coordinates = np.where(salient_mask)
            distances = np.hypot(x_coordinates - center_x, y_coordinates - center_y)
            point_weights = delta[salient_mask].astype(np.float64)
            order = np.argsort(distances)
            cumulative = np.cumsum(point_weights[order])
            target = 0.82 * float(cumulative[-1])
            quantile_index = min(int(np.searchsorted(cumulative, target)), len(order) - 1)
            adaptive_radius = float(distances[order[quantile_index]]) + (
                14.0 if view == "full" else 22.0
            )
            adaptive_radius = float(
                np.clip(
                    adaptive_radius,
                    radius,
                    0.43 * min(mask.shape),
                )
            )
            return [(center_x, center_y, adaptive_radius)]

    score = ndimage.gaussian_filter(mask.astype(np.float32), sigma=sigma)
    circles: list[tuple[float, float, float]] = []
    first_peak: float | None = None
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]

    for _ in range(max_circles):
        flat_index = int(np.argmax(score))
        peak = float(score.flat[flat_index])
        if peak <= 0:
            break
        if first_peak is None:
            first_peak = peak
        elif peak < first_peak * 0.42:
            break

        y, x = np.unravel_index(flat_index, score.shape)
        # Recenter on the intensity-weighted disagreement within the circle.
        local = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
        weights = np.where(local & mask, delta, 0).astype(np.float64)
        weight_sum = float(weights.sum())
        if weight_sum:
            x = float((weights * xx).sum() / weight_sum)
            y = float((weights * yy).sum() / weight_sum)
        else:
            x, y = float(x), float(y)
        circles.append((x, y, radius))

        suppression_radius = radius * 2.25
        score[(xx - x) ** 2 + (yy - y) ** 2 <= suppression_radius**2] = -1.0

    return circles


def region_masks(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return labels > 0, np.logical_or(labels == 1, labels == 4), labels == 4


def dice(reference: np.ndarray, prediction: np.ndarray) -> float:
    denominator = reference.sum() + prediction.sum()
    return float(2 * np.logical_and(reference, prediction).sum() / denominator) if denominator else float("nan")


def slice_region_dice(case_id: str, method_key: str, axial_index: int) -> tuple[float, float, float] | None:
    if method_key in {"FLAIR", "GT"}:
        return None
    case_dir = INPUT_ROOT / case_id
    truth = np.asarray(nib.load(case_dir / "GT.nii.gz").dataobj, dtype=np.uint8)[:, :, axial_index]
    prediction_file = "ours_8667.nii.gz" if method_key == "ours" else f"{method_key}.nii.gz"
    prediction = np.asarray(nib.load(case_dir / prediction_file).dataobj, dtype=np.uint8)[:, :, axial_index]
    values = tuple(dice(a, b) * 100.0 for a, b in zip(region_masks(truth), region_masks(prediction)))
    return values


def slice_mean_dice(case_id: str, method_key: str, axial_index: int) -> float | None:
    values = slice_region_dice(case_id, method_key, axial_index)
    return float(np.nanmean(values)) if values is not None else None


def capture_path(case_id: str, axial_index: int, method_key: str, view: str) -> Path:
    return CAPTURE_ROOT / case_id / f"{case_id}_z{axial_index:03d}_{method_key}_{view}.png"


def build_figure() -> plt.Figure:
    fig = plt.figure(figsize=(7.2, 7.55), facecolor="white")
    grid = fig.add_gridspec(
        6,
        7,
        left=0.062,
        right=0.995,
        bottom=0.035,
        top=0.925,
        hspace=0.055,
        wspace=0.025,
        height_ratios=[1.0, 0.78, 1.0, 0.78, 1.0, 0.78],
    )

    axes: list[list[plt.Axes]] = []
    panel_letters = ["a", "b", "c"]
    for case_index, (number, axial_index) in enumerate(CASES):
        case_id = f"BraTS20_Training_{number}"
        full_row = 2 * case_index
        zoom_row = full_row + 1
        full_axes: list[plt.Axes] = []
        zoom_axes: list[plt.Axes] = []

        for column, (method_label, method_key) in enumerate(METHODS):
            full_ax = fig.add_subplot(grid[full_row, column])
            zoom_ax = fig.add_subplot(grid[zoom_row, column])
            full_axes.append(full_ax)
            zoom_axes.append(zoom_ax)

            for ax, view in ((full_ax, "full"), (zoom_ax, "zoom")):
                image = centered_square(plt.imread(capture_path(case_id, axial_index, method_key, view)))
                ax.imshow(image, interpolation="nearest")
                if view == "zoom" and method_key not in {"FLAIR", "GT"}:
                    gt_image = centered_square(plt.imread(capture_path(case_id, axial_index, "GT", view)))
                    max_circles = 1 if method_key == "ours" else 2
                    for x, y, radius in difference_circles(gt_image, image, view, max_circles):
                        ax.add_patch(
                            Circle(
                                (x, y),
                                radius,
                                fill=False,
                                edgecolor=DIFFERENCE_COLOR,
                                linewidth=1.05,
                                zorder=5,
                            )
                        )
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)

            if case_index == 0:
                color = "#174A7E" if method_key == "ours" else "#111111"
                full_ax.set_title(method_label, fontsize=7.2, fontweight="bold", color=color, pad=3.5)

            score = slice_mean_dice(case_id, method_key, axial_index)
            if score is not None:
                zoom_ax.text(
                    0.5,
                    -0.085,
                    f"{score:.1f}",
                    transform=zoom_ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=6.4,
                    fontweight="bold" if method_key == "ours" else "normal",
                    color="#174A7E" if method_key == "ours" else "#222222",
                    clip_on=False,
                )

            if method_key == "ours":
                for ax in (full_ax, zoom_ax):
                    for spine in ax.spines.values():
                        spine.set_visible(True)
                        spine.set_color("#174A7E")
                        spine.set_linewidth(0.9)

        full_axes[0].text(
            -0.46,
            1.03,
            panel_letters[case_index],
            transform=full_axes[0].transAxes,
            fontsize=9.5,
            fontweight="bold",
            va="top",
            ha="left",
        )
        full_axes[0].text(
            -0.15,
            0.5,
            f"Case {number}\nz = {axial_index}",
            transform=full_axes[0].transAxes,
            fontsize=6.7,
            fontweight="bold",
            rotation=90,
            va="center",
            ha="center",
        )
        zoom_axes[0].text(
            -0.15,
            0.5,
            "Zoom",
            transform=zoom_axes[0].transAxes,
            fontsize=6.2,
            rotation=90,
            va="center",
            ha="center",
            color="#444444",
        )
        if case_index == len(CASES) - 1:
            zoom_axes[0].text(
                0.5,
                -0.085,
                "Slice mean Dice (%)",
                transform=zoom_axes[0].transAxes,
                ha="center",
                va="top",
                fontsize=5.8,
                color="#444444",
                clip_on=False,
            )
        axes.extend([full_axes, zoom_axes])

    legend_handles = [
        Patch(facecolor="#4CFF1F", edgecolor="#333333", linewidth=0.35, label="Edema"),
        Patch(facecolor="#FFED1A", edgecolor="#333333", linewidth=0.35, label="Enhancing tumor"),
        Patch(facecolor="#F01F17", edgecolor="#333333", linewidth=0.35, label="Necrotic & non-enhancing tumor"),
        Patch(facecolor="none", edgecolor=DIFFERENCE_COLOR, linewidth=1.05, label="Difference from GT"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.986),
        ncol=4,
        frameon=False,
        handlelength=1.2,
        handleheight=1.0,
        columnspacing=1.25,
        fontsize=6.5,
    )
    return fig


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    figure = build_figure()
    stem = OUTPUT_ROOT / "brats2020_ablation_qualitative"
    figure.savefig(f"{stem}.png", dpi=300, facecolor="white")
    figure.savefig(f"{stem}.pdf", facecolor="white")
    figure.savefig(f"{stem}.svg", facecolor="white")
    figure.savefig(
        f"{stem}.tiff",
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(figure)

    with (OUTPUT_ROOT / "slice_dice_source_data.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["case_id", "axial_index_zero_based", "method", "WT_dice", "TC_dice", "ET_dice", "mean_dice"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for number, axial_index in CASES:
            case_id = f"BraTS20_Training_{number}"
            for method_label, method_key in METHODS:
                values = slice_region_dice(case_id, method_key, axial_index)
                if values is None:
                    continue
                writer.writerow(
                    {
                        "case_id": case_id,
                        "axial_index_zero_based": axial_index,
                        "method": method_label,
                        "WT_dice": values[0],
                        "TC_dice": values[1],
                        "ET_dice": values[2],
                        "mean_dice": float(np.nanmean(values)),
                    }
                )
    print(stem)


if __name__ == "__main__":
    main()
