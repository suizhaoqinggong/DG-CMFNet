#!/usr/bin/env python3
"""Assemble the source arrays for the DG-CMFNet challenges figure (v2, iso-cube style).

Only compact orthoslice extracts of three public BraTS 2020 subjects are stored,
keeping the manuscript source tree free of full subject volumes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import nibabel as nib
import numpy as np

CASES = ("044", "050", "098")
MODALITIES = ("t1", "t1ce", "t2", "flair")

# Display slices, chosen through each subject's tumor centroid.
AXIAL_Z = {"044": 98, "050": 66, "098": 99}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with BraTS20_Training_<id>_<mod>.nii files")
    parser.add_argument(
        "--prior-source",
        type=Path,
        required=True,
        help="v1 challenges source npz providing the case-098 uncertainty maps",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_volume(path: Path) -> np.ndarray:
    volume = np.asanyarray(nib.load(str(path)).dataobj)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3-D NIfTI volume: {path}")
    return np.asarray(volume, dtype=np.float32)


def load_case(data_dir: Path, case: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    volumes = {mod: load_volume(data_dir / f"BraTS20_Training_{case}_{mod}.nii") for mod in MODALITIES}
    shapes = {volume.shape for volume in volumes.values()}
    if len(shapes) != 1:
        raise ValueError(f"Case {case} modality shapes disagree: {shapes}")
    seg = load_volume(data_dir / f"BraTS20_Training_{case}_seg.nii")
    # Remap BraTS label 4 (enhancing) onto the manuscript's label 3 slot.
    seg = np.where(seg == 4, 3, seg).astype(np.uint8)
    unexpected = set(np.unique(seg)) - {0, 1, 2, 3}
    if unexpected:
        raise ValueError(f"Case {case} has unexpected labels: {sorted(unexpected)}")
    return volumes, seg


def add_plane(payload: Dict[str, np.ndarray], prefix: str, plane: str, volumes: Dict[str, np.ndarray], seg: np.ndarray, index: int) -> None:
    for mod, volume in volumes.items():
        if plane == "axial":
            sl = volume[:, :, index]
        elif plane == "coronal":
            sl = volume[:, index, :]
        elif plane == "sagittal":
            sl = volume[index, :, :]
        else:
            raise ValueError(plane)
        payload[f"{prefix}_{mod}_{plane}"] = np.ascontiguousarray(sl, dtype=np.float32)
    if plane == "axial":
        seg_sl = seg[:, :, index]
    elif plane == "coronal":
        seg_sl = seg[:, index, :]
    else:
        seg_sl = seg[index, :, :]
    payload[f"{prefix}_seg_{plane}"] = np.ascontiguousarray(seg_sl)
    brain = np.zeros(seg_sl.shape, dtype=np.uint8)
    for mod, volume in volumes.items():
        sl = volume[:, :, index] if plane == "axial" else volume[:, index, :] if plane == "coronal" else volume[index, :, :]
        brain |= (sl > 0).astype(np.uint8)
    payload[f"{prefix}_brain_{plane}"] = brain


def main() -> None:
    args = parse_args()
    payload: Dict[str, np.ndarray] = {}

    for case in CASES:
        volumes, seg = load_case(args.data_dir, case)
        tumor = np.argwhere(seg > 0)
        if tumor.size == 0:
            raise ValueError(f"Case {case} has no tumor labels")
        center = tumor.mean(axis=0).round().astype(int)
        prefix = f"case{case}"
        payload[f"{prefix}_center"] = center

        # Case 044 feeds the four-modality correlation panel; cases 050/098
        # feed the subregion and reliability panels. Store all three planes.
        planes = ("axial", "coronal", "sagittal")
        for plane in planes:
            index = {"axial": AXIAL_Z[case], "coronal": int(center[1]), "sagittal": int(center[0])}[plane]
            add_plane(payload, prefix, plane, volumes, seg, index)
            payload[f"{prefix}_{plane}_index"] = np.asarray(index, dtype=np.int16)

    with np.load(args.prior_source) as prior:
        required = {
            "case098_ours__aleatoric_uncertainty": "case098_aleatoric_uncertainty",
            "case098_ours__epistemic_uncertainty": "case098_epistemic_uncertainty",
        }
        for src, dst in required.items():
            if src not in prior.files:
                raise KeyError(f"{args.prior_source} lacks {src}")
            payload[dst] = np.asarray(prior[src], dtype=np.float32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)

    manifest = {
        "dataset": "BraTS 2020 training set",
        "licence": "CC BY-SA 4.0",
        "subjects": {
            "case044": {
                "planes": {"axial": AXIAL_Z["044"], "coronal": "tumor-centroid row", "sagittal": "tumor-centroid column"},
                "use": ["four-modality correlation cubes (Challenge 1)"],
            },
            "case050": {
                "planes": {"axial": AXIAL_Z["050"], "coronal": "tumor-centroid row", "sagittal": "tumor-centroid column"},
                "use": ["alternate large irregular-lesion subject (not displayed)"],
            },
            "case098": {
                "planes": {"axial": AXIAL_Z["098"], "coronal": "tumor-centroid row", "sagittal": "tumor-centroid column"},
                "use": ["per-subregion heterogeneity cubes and the boundary/uncertainty panel"],
            },
        },
        "labels": {"1": "NCR/NET", "2": "edema", "3": "enhancing tumor (BraTS label 4 remapped)"},
        "display_processing": (
            "Each MRI plane is independently clipped to the 1st-99th percentile within its brain mask "
            "and linearly scaled to [0, 1] at drawing time. No spatial or label edits are applied."
        ),
        "uncertainty": (
            "The reliability panel reuses the DG-CMFNet aleatoric uncertainty map stored with the v1 "
            "challenges source data; it is an illustrative model-derived map, not a ground-truth label."
        ),
    }
    manifest_path = args.output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
