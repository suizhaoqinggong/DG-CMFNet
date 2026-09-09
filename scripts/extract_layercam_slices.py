#!/usr/bin/env python3
"""Extract selected axial LayerCAM slices from 3D case archives."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_case_slice(value: str) -> tuple[str, int]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("case slice must be CASE_ID=Z_INDEX")
    case_id, z_index = value.rsplit("=", maxsplit=1)
    return case_id.strip(), int(z_index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-slice", action="append", type=parse_case_slice, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case_id, z_index in args.case_slice:
        input_path = args.input_dir / "cases" / f"{case_id}.npz"
        with np.load(input_path) as data:
            if not 0 <= z_index < data["target"].shape[0]:
                raise IndexError(f"{case_id}: z={z_index} is outside the volume")
            np.savez_compressed(
                args.output_dir / f"{case_id}_z{z_index}.npz",
                flair=data["flair"][z_index],
                target=data["target"][z_index],
                prediction=data["prediction"][z_index],
                brain_mask=data["brain_mask"][z_index],
                layercam=data["layercam"][:, z_index],
                layer_names=data["layer_names"],
                target_score=data["target_score"],
                z_index=np.int32(z_index),
            )
        print(args.output_dir / f"{case_id}_z{z_index}.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
