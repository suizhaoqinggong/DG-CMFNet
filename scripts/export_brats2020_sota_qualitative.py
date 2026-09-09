"""Export center-crop BraTS 2020 predictions for qualitative SOTA comparison.

Each invocation loads one trained method, predicts only the requested validation
cases, and stores aligned FLAIR, ground-truth, and label volumes. Running one
method per process isolates optional upstream model packages from one another.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from framework.core.device import move_batch_to_device, resolve_device  # noqa: E402
from framework.registry.defaults import create_default_registries  # noqa: E402
from framework.registry.factories import build_component_bundle, load_toml  # noqa: E402

METHOD_RUNS = {
    "baseline_wo_all": "runs/brats2020-ablation-wo_all_dgcmfnet_V2_20260705_153417",
    "dgcmfnet_ablation": "runs/brats2020-segmentation_dgcmfnet_V2_20260628_151652",
    "ours": "runs/brats2020-uahl-alpha2-beta_1p0_dgcmfnet_V2_20260724_194845",
    "unet": "runs/brats2020-slicewise-2d-paper-unet_unet_2d_20260712_133856",
    "resunet": "runs/brats2020-slicewise-2d-resunet_resunet_2d_20260712_105756",
    "attention_unet": "runs/brats2020-attention_unet_original_bce_focal_attention_unet_20260709_165541",
    "nnunet": "runs/brats2020-nnunet_original_dc_ce_nnunet_20260709_035901",
    "vtunet": "runs/brats2020-vtunet_original_dc_ce_vtunet_20260709_065712",
    "transbts": "runs/brats2020-transbts_original_softmax_dice_transbts_20260710_074009",
    "nestedformer": "runs/brats2020-nestedformer_original_sigmoid_region_dice_nestedformer_20260710_103805",
    "nnformer": "runs/brats2020-nnformer_original_dc_ce_nnformer_20260709_015531",
    "segformer3d": "runs/brats2020-segformer3d_original_region_dice_segformer3d_20260709_000117",
    "slim_unetr": "runs/brats2020-slim_unetr_original_focal_dice_slim_unetr_20260710_151322",
    "segmamba": "runs/brats2020-segmentation_segmamba_20260714_224040",
    "segmamba_v2": "runs/brats2020-segmentation_segmamba_v2_20260715_154844",
    "nnmamba": "runs/brats2020-segmentation_nnmamba_20260717_130153",
}

DEFAULT_CASES = [
    "BraTS20_Training_005",
    "BraTS20_Training_014",
    "BraTS20_Training_037",
    "BraTS20_Training_042",
    "BraTS20_Training_056",
    "BraTS20_Training_091",
]


def region_masks(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return BraTS whole-tumor, tumor-core, and enhancing-tumor masks."""
    return labels > 0, np.logical_or(labels == 1, labels == 3), labels == 3


def dice(reference: np.ndarray, prediction: np.ndarray) -> float:
    denominator = int(reference.sum()) + int(prediction.sum())
    if denominator == 0:
        return float("nan")
    intersection = int(np.logical_and(reference, prediction).sum())
    return float(2.0 * intersection / denominator)


def region_dice(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    values = [
        dice(reference_mask, prediction_mask)
        for reference_mask, prediction_mask in zip(region_masks(reference), region_masks(prediction))
    ]
    return {
        "wt_dice": values[0],
        "tc_dice": values[1],
        "et_dice": values[2],
        "mean_dice": float(np.nanmean(values)),
    }


def select_batch(batch: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    index_tensor = torch.as_tensor(indices, dtype=torch.long)
    return {
        "signal": batch["signal"].index_select(0, index_tensor),
        "label": batch["label"].index_select(0, index_tensor),
        "id": [batch["id"][index] for index in indices],
        "meta": [batch["meta"][index] for index in indices],
    }


def to_zyx(array: np.ndarray) -> np.ndarray:
    """Convert the adapter's X-Z-Y tensor order back to Z-Y-X for display."""
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D array, got {array.shape}")
    return np.transpose(array, (1, 2, 0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=sorted(METHOD_RUNS))
    parser.add_argument("--case", action="append", dest="cases", help="Validation case ID; may be repeated")
    parser.add_argument("--all-cases", action="store_true", help="Evaluate the complete validation split")
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Write metrics without saving prediction volumes",
    )
    parser.add_argument(
        "--output-root",
        default="runs/brats2020_sota_qualitative_20260730",
        help="Root directory for prediction exports",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast for this method")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.all_cases and args.cases:
        raise ValueError("--all-cases and --case are mutually exclusive")
    requested_cases = None if args.all_cases else args.cases or DEFAULT_CASES
    target_cases = set(requested_cases) if requested_cases is not None else None
    run_dir = REPO_ROOT / METHOD_RUNS[args.method]
    config = load_toml(run_dir / "experiment.snapshot.toml")
    bundle = build_component_bundle(config, create_default_registries())

    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    bundle.model.load_state_dict(payload["state_dict"])
    device = resolve_device(args.device)
    bundle.model.to(device).eval()

    output_root = REPO_ROOT / args.output_root
    method_dir = output_root / "source_predictions" / args.method
    method_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    found: set[str] = set()

    with torch.inference_mode():
        for batch in bundle.val_loader:
            selected_indices = (
                list(range(len(batch["id"])))
                if target_cases is None
                else [
                    index
                    for index, case_id in enumerate(batch["id"])
                    if str(case_id) in target_cases
                ]
            )
            if not selected_indices:
                continue

            selected = select_batch(batch, selected_indices)
            selected = move_batch_to_device(selected, device)
            with torch.autocast(device_type=device.type, enabled=bool(args.amp)):
                outputs = bundle.model(selected)
                probabilities = bundle.task.postprocess_outputs(outputs)

            predicted_labels = torch.argmax(probabilities, dim=1).detach().cpu().numpy()
            target_labels = selected["label"].detach().cpu().numpy()
            signals = selected["signal"].detach().cpu().numpy()

            for index, case_id_raw in enumerate(selected["id"]):
                case_id = str(case_id_raw)
                prediction_zyx = to_zyx(predicted_labels[index]).astype(np.uint8)
                target_zyx = to_zyx(target_labels[index]).astype(np.uint8)
                flair_zyx = to_zyx(signals[index, 3]).astype(np.float32)
                metrics = region_dice(target_zyx, prediction_zyx)
                if not args.metrics_only:
                    np.savez_compressed(
                        method_dir / f"{case_id}.npz",
                        flair=flair_zyx,
                        gt=target_zyx,
                        prediction=prediction_zyx,
                        wt_dice=np.float32(metrics["wt_dice"]),
                        tc_dice=np.float32(metrics["tc_dice"]),
                        et_dice=np.float32(metrics["et_dice"]),
                        mean_dice=np.float32(metrics["mean_dice"]),
                    )
                rows.append({"case_id": case_id, "method": args.method, **metrics})
                found.add(case_id)
                print(
                    f"{args.method:12s} {case_id}: "
                    f"mean={metrics['mean_dice']:.4f} WT={metrics['wt_dice']:.4f} "
                    f"TC={metrics['tc_dice']:.4f} ET={metrics['et_dice']:.4f}",
                    flush=True,
                )

            if target_cases is not None and found == target_cases:
                break

    if target_cases is not None:
        missing = sorted(target_cases - found)
        if missing:
            raise RuntimeError(f"Requested cases were not found in the validation split: {missing}")

    metrics_filename = "metrics_all_cases.csv" if args.all_cases else "metrics.csv"
    with (method_dir / metrics_filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["case_id", "method", "wt_dice", "tc_dice", "et_dice", "mean_dice"],
        )
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["case_id"]))

    metadata = {
        "method": args.method,
        "run_dir": str(run_dir.relative_to(REPO_ROOT)),
        "checkpoint": str(checkpoint_path.relative_to(REPO_ROOT)),
        "checkpoint_epoch": payload.get("epoch"),
        "cases": requested_cases or "all validation cases",
        "evaluation": "training-validation center crop",
        "crop_size": config.get("data", {}).get("crop_size", [128, 128, 128]),
        "amp": bool(args.amp),
        "label_mapping": {
            "0": "background",
            "1": "NCR/NET",
            "2": "edema",
            "3": "enhancing tumor",
        },
    }
    metadata_filename = "metadata_all_cases.json" if args.all_cases else "metadata.json"
    (method_dir / metadata_filename).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(found)} cases to {method_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
