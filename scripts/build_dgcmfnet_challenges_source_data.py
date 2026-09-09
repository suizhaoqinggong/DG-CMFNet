#!/usr/bin/env python3
"""Assemble the 2-D source arrays used by the DG-CMFNet challenge figure.

The script intentionally stores only selected public BraTS 2020 slices rather
than copying complete subject volumes into the manuscript source tree.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import nibabel as nib
import numpy as np


MODALITY_FILES = {
    "t1": "BraTS20_Training_044_0000.nii.gz",
    "t1ce": "BraTS20_Training_044_0001.nii.gz",
    "t2": "BraTS20_Training_044_0002.nii.gz",
    "flair": "BraTS20_Training_044_0003.nii.gz",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case044-nifti-dir",
        type=Path,
        required=True,
        help="Directory containing the four nnU-Net BraTS20 case-044 modalities and label.",
    )
    parser.add_argument("--case044-npz", type=Path, required=True)
    parser.add_argument("--case050-npz", type=Path, required=True)
    parser.add_argument("--case098-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_axial(path: Path, z_index: int) -> np.ndarray:
    volume = np.asanyarray(nib.load(str(path)).dataobj)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3-D NIfTI volume: {path}")
    if not 0 <= z_index < volume.shape[2]:
        raise ValueError(f"z={z_index} outside {path.name} with shape {volume.shape}")
    return np.asarray(volume[:, :, z_index], dtype=np.float32)


def add_npz_case(payload: Dict[str, np.ndarray], prefix: str, path: Path) -> None:
    with np.load(path) as data:
        required = {
            "flair",
            "target",
            "brain_mask",
            "ours__pred",
            "ours__error_map",
            "ours__aleatoric_uncertainty",
            "ours__epistemic_uncertainty",
        }
        missing = required.difference(data.files)
        if missing:
            raise KeyError(f"{path} missing arrays: {sorted(missing)}")
        for key in required:
            payload[f"{prefix}_{key}"] = np.asarray(data[key])


def main() -> None:
    args = parse_args()
    z_index = 120
    payload: Dict[str, np.ndarray] = {}

    for modality, filename in MODALITY_FILES.items():
        payload[f"case044_{modality}"] = load_axial(args.case044_nifti_dir / filename, z_index)

    label_path = args.case044_nifti_dir / "BraTS20_Training_044.nii.gz"
    payload["case044_target"] = load_axial(label_path, z_index).astype(np.uint8)
    payload["case044_brain_mask"] = np.any(
        np.stack([payload[f"case044_{m}"] != 0 for m in MODALITY_FILES], axis=0), axis=0
    ).astype(np.uint8)

    # The stored inference slices include the model-derived uncertainty maps
    # required by the reliability panel.
    add_npz_case(payload, "case044_model", args.case044_npz)
    add_npz_case(payload, "case050", args.case050_npz)
    add_npz_case(payload, "case098", args.case098_npz)

    payload["case044_slice"] = np.asarray(z_index, dtype=np.int16)
    payload["case050_slice"] = np.asarray(62, dtype=np.int16)
    payload["case098_slice"] = np.asarray(99, dtype=np.int16)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)

    manifest = {
        "dataset": "BraTS 2020 training set",
        "licence": "CC BY-SA 4.0 (as recorded in the local nnU-Net dataset metadata)",
        "subjects": {
            "case044": {"slice": 120, "use": ["four MRI modalities", "small-lesion example"]},
            "case050": {"slice": 62, "use": ["large irregular-lesion example"]},
            "case098": {"slice": 99, "use": ["diffuse lesion", "uncertainty example"]},
        },
        "display_processing": (
            "Each MRI slice is independently clipped to the 1st-99th percentile within its brain mask "
            "and linearly scaled to [0, 1]. No spatial or lesion-label edits are applied."
        ),
        "uncertainty": (
            "The reliability panel uses the stored DG-CMFNet prediction together with aleatoric and epistemic "
            "uncertainty arrays for case 098; the uncertainty maps are model-derived rather than ground-truth labels."
        ),
    }
    manifest_path = args.output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
