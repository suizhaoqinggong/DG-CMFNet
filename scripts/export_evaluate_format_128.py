#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from validate_full_volume import (  # noqa: E402
    build_component_bundle,
    create_default_registries,
    load_preprocessed_case,
    load_toml,
    resolve_device,
    resolve_split_ids,
    sliding_window_predict,
)

VARIANTS = [
    ("ours_8667", "runs/brats2020-segmentation_dgcmfnet_V2_20260628_151652"),
    ("wo_fg_gim", "runs/brats2020-ablation-wo_fg_gim_dgcmfnet_V2_20260705_182259"),
    ("wo_cg_gfm", "runs/brats2020-ablation-wo_cg_gfm_dgcmfnet_V2_20260705_213957"),
    ("wo_fdfm", "runs/brats2020-ablation-wo_fdfm_dgcmfnet_V2_20260706_022732"),
    ("wo_all", "runs/brats2020-ablation-wo_all_dgcmfnet_V2_20260705_153417"),
]

OUT_ROOT = Path("runs/evaluate_py_format_128_20260708_gpu1")
WINDOW_SIZE = (128, 128, 128)
OVERLAP = 0.5
SPLIT = "val"


def to_evaluate_labels(labels: np.ndarray) -> np.ndarray:
    out = labels.astype(np.uint8, copy=True)
    out[out == 3] = 4
    return out


def get_whole_tumor_mask(data: np.ndarray) -> np.ndarray:
    return data > 0


def get_tumor_core_mask(data: np.ndarray) -> np.ndarray:
    return np.logical_or(data == 1, data == 4)


def get_enhancing_tumor_mask(data: np.ndarray) -> np.ndarray:
    return data == 4


def dice_coefficient(truth: np.ndarray, prediction: np.ndarray) -> float:
    return float(2 * np.sum(truth * prediction) / (np.sum(truth) + np.sum(prediction)))


def surface_distances(result: np.ndarray, reference: np.ndarray, voxelspacing=None, connectivity: int = 1) -> np.ndarray:
    result = np.atleast_1d(result.astype(bool))
    reference = np.atleast_1d(reference.astype(bool))
    footprint = generate_binary_structure(result.ndim, connectivity)
    if np.count_nonzero(result) == 0:
        raise RuntimeError("The first supplied array does not contain any binary object.")
    if np.count_nonzero(reference) == 0:
        raise RuntimeError("The second supplied array does not contain any binary object.")
    result_border = result ^ binary_erosion(result, structure=footprint, iterations=1)
    reference_border = reference ^ binary_erosion(reference, structure=footprint, iterations=1)
    dt = distance_transform_edt(~reference_border, sampling=voxelspacing)
    return dt[result_border]


def hd95(result: np.ndarray, reference: np.ndarray, voxelspacing=None, connectivity: int = 1) -> float:
    hd1 = surface_distances(result, reference, voxelspacing, connectivity)
    hd2 = surface_distances(reference, result, voxelspacing, connectivity)
    return float(np.percentile(np.hstack((hd1, hd2)), 95))


def safe_metric(fn, truth_mask: np.ndarray, pred_mask: np.ndarray) -> float:
    try:
        return float(fn(truth_mask, pred_mask))
    except Exception:
        return float("nan")


def summarize(rows: list[dict[str, float | str]]) -> dict[str, float]:
    keys = [
        "WholeTumor_dice",
        "TumorCore_dice",
        "EnhancingTumor_dice",
        "mean_dice",
        "WholeTumor_hd95",
        "TumorCore_hd95",
        "EnhancingTumor_hd95",
        "mean_hd95",
    ]
    summary: dict[str, float] = {}
    for key in keys:
        values = np.array([float(row[key]) for row in rows], dtype=np.float64)
        values = values[~np.isnan(values)]
        summary[f"{key}_mean"] = float(values.mean()) if values.size else float("nan")
        summary[f"{key}_std"] = float(values.std(ddof=0)) if values.size else float("nan")
    return summary


def write_csv(path: Path, rows: list[dict[str, float | str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_existing_rows(path: Path) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            converted: dict[str, float | str] = {"case_id": row["case_id"]}
            for key, value in row.items():
                if key == "case_id":
                    continue
                converted[key] = float(value) if value not in ("", "nan", "NaN") else float("nan")
            rows.append(converted)
    return rows


def run_variant(variant: str, run_dir_str: str) -> None:
    run_dir = Path(run_dir_str)
    config_path = run_dir / "experiment.snapshot.toml"
    config = load_toml(config_path)
    bundle = build_component_bundle(config, create_default_registries())
    checkpoint = run_dir / "checkpoints" / "best.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    bundle.model.load_state_dict(payload["state_dict"])
    device = resolve_device("cuda:0")
    bundle.model.to(device)
    bundle.model.eval()

    data_cfg = config.get("data", {})
    preprocessed_dir = Path(data_cfg.get("preprocessed_dir") or data_cfg["root_dir"])
    data_format = str(data_cfg.get("data_format", "npz")).lower()
    num_classes = int(config.get("model", {}).get("num_classes", len(config["experiment"]["class_names"])))
    case_ids = resolve_split_ids(bundle, run_dir, SPLIT)

    out_dir = OUT_ROOT / variant
    pred_root = out_dir / "prediction"
    rows: list[dict[str, float | str]] = []
    mask_fns = [
        ("WholeTumor", get_whole_tumor_mask),
        ("TumorCore", get_tumor_core_mask),
        ("EnhancingTumor", get_enhancing_tumor_mask),
    ]

    per_case_path = out_dir / "evaluate_py_per_case.csv"
    if per_case_path.exists():
        existing_rows = read_existing_rows(per_case_path)
        existing_ids = {str(row["case_id"]) for row in existing_rows}
        if len(existing_rows) == len(case_ids) and set(case_ids).issubset(existing_ids):
            rows = existing_rows
            print(f"RESUME {variant}: found complete {per_case_path}, skipping inference", flush=True)
            write_variant_outputs(out_dir, pred_root, rows, variant, run_dir, checkpoint, payload, len(case_ids))
            return

    print(f"START {variant}: {len(case_ids)} cases, run_dir={run_dir}", flush=True)
    for idx, case_id in enumerate(case_ids, start=1):
        volume, target, _spacing = load_preprocessed_case(preprocessed_dir, case_id, data_format=data_format)
        pred = sliding_window_predict(
            bundle.model,
            volume,
            device=device,
            num_classes=num_classes,
            window_size=WINDOW_SIZE,
            overlap=OVERLAP,
            amp=True,
            window_batch_size=1,
        )
        pred_eval = to_evaluate_labels(pred.numpy())
        truth_eval = to_evaluate_labels(target)

        case_dir = pred_root / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        affine = np.eye(4, dtype=np.float64)
        nib.save(nib.Nifti1Image(truth_eval.astype(np.uint8), affine), case_dir / "truth.nii.gz")
        nib.save(nib.Nifti1Image(pred_eval.astype(np.uint8), affine), case_dir / "prediction.nii.gz")

        row: dict[str, float | str] = {"case_id": case_id}
        dice_values = []
        hd95_values = []
        for name, mask_fn in mask_fns:
            truth_mask = mask_fn(truth_eval)
            pred_mask = mask_fn(pred_eval)
            dice = safe_metric(dice_coefficient, truth_mask, pred_mask)
            hd = safe_metric(hd95, pred_mask, truth_mask)
            row[f"{name}_dice"] = dice
            row[f"{name}_hd95"] = hd
            dice_values.append(dice)
            hd95_values.append(hd)
        row["mean_dice"] = float(np.nanmean(dice_values))
        row["mean_hd95"] = float(np.nanmean(hd95_values))
        rows.append(row)
        print(
            f"[{idx:3d}/{len(case_ids):3d}] {case_id} "
            f"mean_dice={row['mean_dice']:.4f} mean_hd95={row['mean_hd95']:.2f}",
            flush=True,
        )

    write_variant_outputs(out_dir, pred_root, rows, variant, run_dir, checkpoint, payload, len(case_ids))


def write_variant_outputs(
    out_dir: Path,
    pred_root: Path,
    rows: list[dict[str, float | str]],
    variant: str,
    run_dir: Path,
    checkpoint: Path,
    payload: dict,
    num_cases: int,
) -> None:
    fields = [
        "case_id",
        "WholeTumor_dice",
        "TumorCore_dice",
        "EnhancingTumor_dice",
        "mean_dice",
        "WholeTumor_hd95",
        "TumorCore_hd95",
        "EnhancingTumor_hd95",
        "mean_hd95",
    ]
    write_csv(out_dir / "evaluate_py_per_case.csv", rows, fields)
    write_csv(
        out_dir / "dice.csv",
        rows,
        ["case_id", "WholeTumor_dice", "TumorCore_dice", "EnhancingTumor_dice", "mean_dice"],
    )
    write_csv(
        out_dir / "hd95.csv",
        rows,
        ["case_id", "WholeTumor_hd95", "TumorCore_hd95", "EnhancingTumor_hd95", "mean_hd95"],
    )

    summary = summarize(rows)
    metadata = {
        "variant": variant,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": payload.get("epoch"),
        "split": SPLIT,
        "num_cases": num_cases,
        "window_size": list(WINDOW_SIZE),
        "overlap": OVERLAP,
        "label_format": "evaluate.py BraTS labels: 0,1,2,4",
        "prediction_root": str(pred_root),
        "hd95_voxelspacing": None,
        "empty_mask_policy": "NaN on evaluate.py RuntimeError",
    }
    (out_dir / "summary.json").write_text(json.dumps({"metadata": metadata, "summary": summary}, indent=2))
    print(
        f"DONE {variant}: mean Dice {summary['mean_dice_mean']:.4f} +/- {summary['mean_dice_std']:.4f}; "
        f"mean HD95 {summary['mean_hd95_mean']:.2f} +/- {summary['mean_hd95_std']:.2f}",
        flush=True,
    )


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for variant, run_dir in VARIANTS:
        run_variant(variant, run_dir)
    print(f"All outputs saved to: {OUT_ROOT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
