#!/usr/bin/env python3
"""Merge selected slice exports that share one MC-inference contract."""

from __future__ import annotations

import argparse
import json
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any


def parse_selection(spec: str) -> tuple[str, int]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError("selection must use CASE_ID=Z_INDEX")
    case_id, index_text = spec.rsplit("=", maxsplit=1)
    try:
        return case_id, int(index_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("slice index must be an integer") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--select", type=parse_selection, action="append", required=True, metavar="CASE_ID=Z_INDEX")
    return parser.parse_args()


def inference_signature(source: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "definitions",
        "mc_samples",
        "mc_seed",
        "mc_dropout_p_override",
        "window_size",
        "window_batch_size",
        "overlap",
        "amp",
    )
    return {key: source.get(key) for key in keys}


def merge_method_metadata(target: dict[str, Any], source: dict[str, Any]) -> None:
    target_by_label = {str(method["label"]): method for method in target["methods"]}
    source_by_label = {str(method["label"]): method for method in source["methods"]}
    if set(target_by_label) != set(source_by_label):
        raise ValueError("Method labels differ across slice exports")

    for label, source_method in source_by_label.items():
        target_method = target_by_label[label]
        for key in ("run_dir", "checkpoint", "checkpoint_epoch", "active_dropout_modules"):
            if target_method.get(key) != source_method.get(key):
                raise ValueError(f"Method metadata differs for {label}: {key}")
        existing_cases = {str(case["case_id"]) for case in target_method["cases"]}
        target_method["cases"].extend(
            deepcopy(case) for case in source_method["cases"] if str(case["case_id"]) not in existing_cases
        )


def main() -> int:
    args = parse_args()
    input_dirs = [path.expanduser().resolve() for path in args.input_dir]
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifests = [json.loads((path / "slices_manifest.json").read_text()) for path in input_dirs]
    method_labels = manifests[0]["method_labels"]
    merged_source = deepcopy(manifests[0]["source"])
    signature = inference_signature(merged_source)
    for manifest in manifests[1:]:
        if manifest["method_labels"] != method_labels:
            raise ValueError("Method ordering differs across slice exports")
        if inference_signature(manifest["source"]) != signature:
            raise ValueError("MC-inference contracts differ across slice exports")
        merge_method_metadata(merged_source, manifest["source"])

    available: dict[tuple[str, int], tuple[Path, dict[str, Any]]] = {}
    for input_dir, manifest in zip(input_dirs, manifests):
        for record in manifest["slices"]:
            key = (str(record["case_id"]), int(record["axial_index"]))
            available[key] = (input_dir / str(record["file"]), record)

    merged_records: list[dict[str, Any]] = []
    for selection in args.select:
        if selection not in available:
            raise KeyError(f"Selected slice is unavailable: {selection[0]}={selection[1]}")
        source_path, record = available[selection]
        destination = output_dir / source_path.name
        shutil.copy2(source_path, destination)
        merged_records.append({**record, "file": destination.name})

    selected_cases = {case_id for case_id, _ in args.select}
    merged_source["cases"] = [case_id for case_id in merged_source.get("cases", []) if case_id in selected_cases]
    for method in merged_source["methods"]:
        method["cases"] = [case for case in method["cases"] if str(case["case_id"]) in selected_cases]

    output_manifest = {
        "source": merged_source,
        "method_labels": method_labels,
        "slices": merged_records,
    }
    (output_dir / "slices_manifest.json").write_text(json.dumps(output_manifest, indent=2, allow_nan=True))
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
