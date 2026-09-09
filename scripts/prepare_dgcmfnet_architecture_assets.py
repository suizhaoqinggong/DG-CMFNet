#!/usr/bin/env python3
"""Prepare representative MRI slices for the DG-CMFNet architecture figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

MODALITY_SUFFIXES = {
    "t1": "_t1.nii.gz",
    "t1ce": "_t1ce.nii.gz",
    "t2": "_t2.nii.gz",
    "flair": "_flair.nii.gz",
}


def find_single(case_dir: Path, suffix: str) -> Path:
    matches = sorted(case_dir.glob(f"*{suffix}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one '*{suffix}' file in {case_dir}, found {len(matches)}")
    return matches[0]


def robust_normalize(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    foreground = image[np.isfinite(image) & (image != 0)]
    if foreground.size == 0:
        return np.zeros_like(image, dtype=np.float32)
    low, high = np.percentile(foreground, (1.0, 99.5))
    if high <= low:
        return np.zeros_like(image, dtype=np.float32)
    normalized = np.clip((image - low) / (high - low), 0.0, 1.0)
    normalized[~np.isfinite(normalized)] = 0.0
    return normalized.astype(np.float32)


def square_crop(arrays: list[np.ndarray], foreground: np.ndarray, padding: int = 8) -> list[np.ndarray]:
    coords = np.argwhere(foreground)
    if coords.size == 0:
        return arrays
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    y0 = max(0, int(y0) - padding)
    x0 = max(0, int(x0) - padding)
    y1 = min(foreground.shape[0], int(y1) + padding)
    x1 = min(foreground.shape[1], int(x1) + padding)
    cropped = [array[y0:y1, x0:x1] for array in arrays]
    side = max(cropped[0].shape)
    squared: list[np.ndarray] = []
    for array in cropped:
        pad_y = side - array.shape[0]
        pad_x = side - array.shape[1]
        squared.append(
            np.pad(
                array,
                ((pad_y // 2, pad_y - pad_y // 2), (pad_x // 2, pad_x - pad_x // 2)),
                mode="constant",
            )
        )
    return squared


def prepare(case_dir: Path, output: Path) -> None:
    volumes = {
        name: np.asarray(nib.load(find_single(case_dir, suffix)).dataobj)
        for name, suffix in MODALITY_SUFFIXES.items()
    }
    prediction = np.asarray(nib.load(find_single(case_dir, "_pred_seg.nii.gz")).dataobj)
    ground_truth = np.asarray(nib.load(find_single(case_dir, "_gt_seg.nii.gz")).dataobj)

    # The exported case is stored as [axial slice, height, width]. Select the
    # axial section containing the largest labelled tumour area.
    slice_index = int((ground_truth > 0).sum(axis=(1, 2)).argmax())
    images = [np.rot90(volumes[name][slice_index, :, :]) for name in MODALITY_SUFFIXES]
    pred_slice = np.rot90(prediction[slice_index, :, :]).astype(np.uint8)
    gt_slice = np.rot90(ground_truth[slice_index, :, :]).astype(np.uint8)

    normalized = [robust_normalize(image) for image in images]
    foreground = np.logical_or.reduce([image > 0.025 for image in normalized])
    cropped = square_crop([*normalized, pred_slice, gt_slice], foreground)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        t1=cropped[0].astype(np.float32),
        t1ce=cropped[1].astype(np.float32),
        t2=cropped[2].astype(np.float32),
        flair=cropped[3].astype(np.float32),
        prediction=cropped[4].astype(np.uint8),
        ground_truth=cropped[5].astype(np.uint8),
        slice_index=np.asarray(slice_index, dtype=np.int16),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path, help="Directory containing one multimodal BraTS case")
    parser.add_argument("output", type=Path, help="Output .npz asset")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare(args.case_dir.expanduser().resolve(), args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
