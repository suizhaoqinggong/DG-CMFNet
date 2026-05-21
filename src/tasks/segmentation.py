"""3D semantic segmentation task implementation."""

from __future__ import annotations

import torch

from framework.contracts.task import ProblemType, Task
from framework.contracts.types import Batch, LossValue, ModelOutput, Predictions, Targets
from framework.losses.uahl import UncertaintyAwareHybridLoss


class SegmentationTask(Task):
    """Multi-class 3D semantic segmentation task."""

    def __init__(
        self,
        num_classes: int,
        threshold: float = 0.5,
        loss: str = "uahl",
        loss_lambda_alpha: float = 1.0,
        loss_lambda_beta: float = 0.05,
        loss_gamma: float = 2.0,
        **kwargs: object,
    ) -> None:
        self.num_classes = num_classes
        self.threshold = threshold
        self.loss_name = loss

        if loss == "uahl":
            self.loss_fn = UncertaintyAwareHybridLoss(
                num_classes=num_classes,
                lambda_alpha=loss_lambda_alpha,
                lambda_beta=loss_lambda_beta,
                gamma=loss_gamma,
            )
        elif loss == "dice":
            # Simple Dice loss fallback
            from torch.nn import CrossEntropyLoss

            self.loss_fn = CrossEntropyLoss()
        elif loss == "ce":
            from torch.nn import CrossEntropyLoss

            self.loss_fn = CrossEntropyLoss()
        elif loss == "dc_and_ce":
            from framework.losses.dc_and_ce import DcAndCeLoss

            self.loss_fn = DcAndCeLoss()
        else:
            raise ValueError(f"Unknown segmentation loss: {loss}")

    def compute_loss(self, outputs: ModelOutput, batch: Batch) -> LossValue:
        targets = self.extract_targets(batch)
        if self.loss_name in ("ce", "dice"):
            # CrossEntropyLoss expects [B, C, ...] logits and [B, ...] targets
            return self.loss_fn(outputs, targets)
        return self.loss_fn(outputs, targets)

    def extract_targets(self, batch: Batch) -> Targets:
        return batch["label"]

    def postprocess_outputs(self, outputs: ModelOutput) -> Predictions:
        # Return class probabilities for metrics
        return torch.softmax(outputs, dim=1)

    def infer_problem_type(self) -> ProblemType:
        return "multiclass"
