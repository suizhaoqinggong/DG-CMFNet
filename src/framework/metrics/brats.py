"""BraTS composite-region metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

from framework.contracts.types import MetricResults, Predictions, Targets
from framework.metrics._helpers import scalar_metric_value

BRATS_REGIONS: dict[str, tuple[int, ...]] = {
    "wt": (1, 2, 3),
    "tc": (1, 3),
    "et": (3,),
}


def _torch_region_mask(labels: torch.Tensor, classes: tuple[int, ...]) -> torch.Tensor:
    mask = labels == classes[0]
    for class_id in classes[1:]:
        mask = mask | (labels == class_id)
    return mask


def _numpy_region_mask(labels: np.ndarray, classes: tuple[int, ...]) -> np.ndarray:
    mask = labels == classes[0]
    for class_id in classes[1:]:
        mask = mask | (labels == class_id)
    return mask


class BraTSRegionDiceMetric:
    """Dice for BraTS WT, TC, and ET composite regions."""

    name = "brats_dice"
    higher_is_better = True

    def __init__(self, smooth: float = 1e-6, **kwargs: Any) -> None:
        self.smooth = smooth
        self._intersection: torch.Tensor | None = None
        self._union: torch.Tensor | None = None

    def update(self, preds: Predictions, targets: Targets) -> None:
        preds = preds.detach()
        targets = targets.detach()
        pred_labels = torch.argmax(preds, dim=1)

        if self._intersection is None:
            self._intersection = torch.zeros(len(BRATS_REGIONS), device=preds.device)
            self._union = torch.zeros(len(BRATS_REGIONS), device=preds.device)

        assert self._union is not None

        for idx, classes in enumerate(BRATS_REGIONS.values()):
            pred_mask = _torch_region_mask(pred_labels, classes).float()
            target_mask = _torch_region_mask(targets, classes).float()
            self._intersection[idx] += (pred_mask * target_mask).sum()
            self._union[idx] += (pred_mask + target_mask).sum()

    def compute(self) -> MetricResults:
        if self._intersection is None or self._union is None:
            return {**{name: 0.0 for name in BRATS_REGIONS}, "mean": 0.0}

        dice = (2.0 * self._intersection + self.smooth) / (self._union + self.smooth)
        results: MetricResults = {
            name: scalar_metric_value(dice[idx])
            for idx, name in enumerate(BRATS_REGIONS)
        }
        results["mean"] = scalar_metric_value(dice.mean())
        return results

    def reset(self) -> None:
        self._intersection = None
        self._union = None


class BraTSRegionHausdorffMetric:
    """Symmetric Hausdorff distance for BraTS WT, TC, and ET regions."""

    name = "brats_hd"
    higher_is_better = False

    def __init__(self, spacing: tuple[float, float, float] | None = None, **kwargs: Any) -> None:
        self.spacing = spacing
        self._totals = {name: 0.0 for name in BRATS_REGIONS}
        self._counts = {name: 0 for name in BRATS_REGIONS}

    def update(self, preds: Predictions, targets: Targets) -> None:
        pred_labels = torch.argmax(preds.detach(), dim=1).cpu().numpy()
        target_labels = targets.detach().cpu().numpy()

        for pred_case, target_case in zip(pred_labels, target_labels):
            for name, classes in BRATS_REGIONS.items():
                pred_mask = _numpy_region_mask(pred_case, classes)
                target_mask = _numpy_region_mask(target_case, classes)
                self._totals[name] += _hausdorff_distance(pred_mask, target_mask, self.spacing)
                self._counts[name] += 1

    def compute(self) -> MetricResults:
        results: MetricResults = {}
        for name in BRATS_REGIONS:
            count = self._counts[name]
            results[name] = self._totals[name] / count if count else 0.0
        results["mean"] = sum(float(results[name]) for name in BRATS_REGIONS) / len(BRATS_REGIONS)
        return results

    def reset(self) -> None:
        self._totals = {name: 0.0 for name in BRATS_REGIONS}
        self._counts = {name: 0 for name in BRATS_REGIONS}


def _hausdorff_distance(
    pred_mask: np.ndarray,
    target_mask: np.ndarray,
    spacing: tuple[float, float, float] | None,
) -> float:
    pred_any = bool(pred_mask.any())
    target_any = bool(target_mask.any())
    if not pred_any and not target_any:
        return 0.0
    if pred_any != target_any:
        sampling = spacing or (1.0, 1.0, 1.0)
        return math.sqrt(sum(((size - 1) * step) ** 2 for size, step in zip(pred_mask.shape, sampling)))

    pred_surface = _surface(pred_mask)
    target_surface = _surface(target_mask)
    sampling = spacing or (1.0, 1.0, 1.0)
    pred_to_target = distance_transform_edt(~target_surface, sampling=sampling)[pred_surface]
    target_to_pred = distance_transform_edt(~pred_surface, sampling=sampling)[target_surface]
    return float(max(pred_to_target.max(initial=0.0), target_to_pred.max(initial=0.0)))


def _surface(mask: np.ndarray) -> np.ndarray:
    structure = np.ones((3, 3, 3), dtype=bool)
    eroded = binary_erosion(mask, structure=structure, border_value=0)
    return mask & ~eroded
