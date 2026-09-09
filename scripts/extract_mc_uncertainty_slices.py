#!/usr/bin/env python3
"""Extract display slices from full-volume MC uncertainty exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_case_slice(spec: str) -> tuple[str, int]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError("case slice must use CASE_ID=Z_INDEX")
    case_id, index_text = spec.rsplit("=", maxsplit=1)
    try:
        axial_index = int(index_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("slice index must be an integer") from exc
    return case_id, axial_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract selected axial slices from MC uncertainty volumes.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--case-slice",
        action="append",
        type=parse_case_slice,
        required=True,
        metavar="CASE_ID=Z_INDEX",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((input_dir / "manifest.json").read_text())
    method_labels = [str(method["label"]) for method in source_manifest["methods"]]
    slice_records: list[dict[str, Any]] = []

    for case_id, axial_index in args.case_slice:
        with np.load(input_dir / "cases" / f"{case_id}.npz") as case_data:
            # Full-volume inference uses the framework's [W, D, H] model order.
            # The axial z index is therefore dimension 1, yielding a [W, H]
            # display slice that matches the 240x240 Slicer exports.
            depth = int(case_data["flair"].shape[1])
            if axial_index < 0 or axial_index >= depth:
                raise IndexError(f"{case_id}: axial index {axial_index} is outside [0, {depth})")
            arrays: dict[str, np.ndarray] = {
                "flair": case_data["flair"][:, axial_index, :].astype(np.float32),
                "target": case_data["target"][:, axial_index, :].astype(np.uint8),
                "brain_mask": case_data["brain_mask"][:, axial_index, :].astype(np.uint8),
            }

        for method_label in method_labels:
            with np.load(input_dir / "methods" / method_label / f"{case_id}.npz") as method_data:
                arrays[f"{method_label}__pred"] = method_data["pred"][:, axial_index, :].astype(np.uint8)
                arrays[f"{method_label}__error_map"] = method_data["error_map"][:, axial_index, :].astype(np.uint8)
                arrays[f"{method_label}__aleatoric_uncertainty"] = method_data["aleatoric_uncertainty"][
                    :, axial_index, :
                ].astype(np.float32)
                arrays[f"{method_label}__epistemic_uncertainty"] = method_data["epistemic_uncertainty"][
                    :, axial_index, :
                ].astype(np.float32)

        output_path = output_dir / f"{case_id}_z{axial_index:03d}.npz"
        np.savez_compressed(output_path, **arrays)
        slice_records.append(
            {
                "case_id": case_id,
                "axial_index": axial_index,
                "file": output_path.name,
                "shape_hw": list(arrays["flair"].shape),
            }
        )
        print(output_path, flush=True)

    slice_manifest = {
        "source": source_manifest,
        "method_labels": method_labels,
        "slices": slice_records,
    }
    (output_dir / "slices_manifest.json").write_text(json.dumps(slice_manifest, indent=2, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
