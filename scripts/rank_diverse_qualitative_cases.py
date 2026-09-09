"""Rank qualitative-comparison slices with both performance advantage and spatially diverse errors."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_brats2020_sota_qualitative import (
    METHODS,
    CaseData,
    advantage_focus_bbox,
    disagreement_boxes,
    rank_slices,
)


DEFAULT_PREDICTION_ROOT = (
    REPO_ROOT / "runs" / "brats2020_sota_qualitative_20260730" / "remote_all_source_predictions"
)


@dataclass(frozen=True)
class DiverseCandidate:
    case_id: str
    z_index: int
    ours_mean: float
    best_baseline_mean: float
    margin_best: float
    selection_score: float
    annotation_count: int
    first_marker_center_spread: float
    first_marker_mean_iou: float


def load_case(prediction_root: Path, case_id: str) -> CaseData:
    with np.load(prediction_root / "ours" / f"{case_id}.npz") as data:
        flair = data["flair"].astype(np.float32)
        gt = data["gt"].astype(np.uint8)

    predictions: dict[str, np.ndarray] = {}
    volume_metrics: dict[str, dict[str, float]] = {}
    for _, method_key in METHODS:
        with np.load(prediction_root / method_key / f"{case_id}.npz") as data:
            candidate_gt = data["gt"].astype(np.uint8)
            if not np.array_equal(candidate_gt, gt):
                raise ValueError(f"GT mismatch for {case_id}, method={method_key}")
            predictions[method_key] = data["prediction"].astype(np.uint8)
            volume_metrics[method_key] = {
                "wt_dice": float(data["wt_dice"]),
                "tc_dice": float(data["tc_dice"]),
                "et_dice": float(data["et_dice"]),
                "mean_dice": float(data["mean_dice"]),
            }
    return CaseData(case_id, flair, gt, predictions, volume_metrics)


def box_iou(left: tuple[int, int, int, int], right: tuple[int, int, int, int]) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    intersection = max(x1 - x0, 0) * max(y1 - y0, 0)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / max(left_area + right_area - intersection, 1)


def annotation_diversity(case: CaseData, z_index: int) -> tuple[int, float, float]:
    y0, y1, x0, x1 = advantage_focus_bbox(case, z_index)
    gt_view = case.gt[z_index, y0:y1, x0:x1]
    first_boxes: list[tuple[int, int, int, int]] = []
    for _, method_key in METHODS:
        prediction_view = case.predictions[method_key][z_index, y0:y1, x0:x1]
        boxes = disagreement_boxes(gt_view, prediction_view)
        if boxes:
            first = boxes[0]
            first_boxes.append((first.x0, first.y0, first.x1, first.y1))

    if len(first_boxes) < 2:
        return len(first_boxes), 0.0, 0.0

    centers = np.asarray(
        [((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0) for box in first_boxes], dtype=float
    )
    differences = centers[:, None, :] - centers[None, :, :]
    pairwise_distances = np.sqrt(np.sum(differences**2, axis=-1))
    upper = np.triu_indices(len(first_boxes), k=1)
    diagonal = float(np.hypot(gt_view.shape[0], gt_view.shape[1]))
    center_spread = float(pairwise_distances[upper].mean() / max(diagonal, 1.0))
    mean_iou = float(
        np.mean([box_iou(first_boxes[left], first_boxes[right]) for left, right in zip(*upper)])
    )
    return len(first_boxes), center_spread, mean_iou


def rank_case(case: CaseData, limit: int) -> list[DiverseCandidate]:
    ranked: list[DiverseCandidate] = []
    for slice_candidate in rank_slices(case)[:limit]:
        annotation_count, center_spread, mean_iou = annotation_diversity(case, slice_candidate.z_index)
        ranked.append(
            DiverseCandidate(
                case_id=case.case_id,
                z_index=slice_candidate.z_index,
                ours_mean=slice_candidate.ours_mean,
                best_baseline_mean=slice_candidate.best_baseline_mean,
                margin_best=slice_candidate.margin_best,
                selection_score=slice_candidate.score,
                annotation_count=annotation_count,
                first_marker_center_spread=center_spread,
                first_marker_mean_iou=mean_iou,
            )
        )
    return ranked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, default=DEFAULT_PREDICTION_ROOT)
    parser.add_argument("--per-case", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prediction_root = args.prediction_root.expanduser().resolve()
    case_ids = sorted(path.stem for path in (prediction_root / "ours").glob("*.npz"))
    all_candidates = [candidate for case_id in case_ids for candidate in rank_case(load_case(prediction_root, case_id), args.per_case)]
    all_candidates.sort(
        key=lambda candidate: (
            -candidate.margin_best,
            -candidate.first_marker_center_spread,
            candidate.first_marker_mean_iou,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DiverseCandidate.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(candidate.__dict__ for candidate in all_candidates)

    for candidate in all_candidates[:12]:
        print(
            f"{candidate.case_id[-3:]} z={candidate.z_index:03d} "
            f"ours={candidate.ours_mean * 100:5.1f} margin={candidate.margin_best * 100:+4.1f} "
            f"spread={candidate.first_marker_center_spread:.3f} iou={candidate.first_marker_mean_iou:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
