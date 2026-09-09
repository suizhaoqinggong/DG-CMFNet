#!/usr/bin/env python3
"""Validate DG-CMFNet Nature-vector structure, semantics, fonts, and raster exports."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from PIL import Image

from dgcmfnet_nature_vector_contract import (
    FDFM_HEIGHT_MM,
    FIGURE_WIDTH_MM,
    MODULE_HEIGHT_MM,
    OVERALL_HEIGHT_MM,
    PNG_DPI,
    TIFF_DPI,
    ArchitectureSpec,
    load_architecture_spec,
)

SVG_NS = "http://www.w3.org/2000/svg"
REQUIRED_STEMS = (
    "01_dgcmfnet_overall",
    "02_fg_gim",
    "03_cg_gfm",
    "04_fdfm",
)


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def require(self, condition: bool, message: str) -> None:
        if not condition:
            self.errors.append(message)

    def merge(self, other: "ValidationReport") -> None:
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.notes.extend(other.notes)


def _tag_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _svg_inventory(path: Path) -> tuple[ET.Element, dict[str, int], list[str], str]:
    root = ET.parse(path).getroot()
    counts: dict[str, int] = {}
    ids: list[str] = []
    for element in root.iter():
        tag = _tag_name(element)
        counts[tag] = counts.get(tag, 0) + 1
        gid = element.attrib.get("id")
        if gid:
            ids.append(gid)
    text = " ".join(part.strip() for part in root.itertext() if part.strip())
    return root, counts, ids, text


def _has_prefix(ids: Iterable[str], prefix: str) -> bool:
    return any(value == prefix or value.startswith(prefix + "_") for value in ids)


def _validate_svg(path: Path, stem: str, spec: ArchitectureSpec) -> ValidationReport:
    report = ValidationReport()
    try:
        _, counts, ids, text = _svg_inventory(path)
    except (ET.ParseError, OSError) as exc:
        report.errors.append(f"{path.name}: invalid SVG XML: {exc}")
        return report

    duplicates = sorted({value for value in ids if ids.count(value) > 1})
    report.require(not duplicates, f"{path.name}: duplicate SVG IDs: {duplicates}")
    report.require(counts.get("text", 0) >= 10, f"{path.name}: missing live SVG text")
    vector_count = sum(counts.get(tag, 0) for tag in ("path", "rect", "polygon", "circle", "ellipse", "line"))
    report.require(vector_count >= 20, f"{path.name}: insufficient vector primitives ({vector_count})")

    image_count = counts.get("image", 0)
    if stem == "01_dgcmfnet_overall":
        report.require(image_count == 5, f"{path.name}: expected 5 independent thumbnail images, got {image_count}")
    else:
        report.require(image_count == 0, f"{path.name}: module SVG must contain zero raster images, got {image_count}")

    if stem == "01_dgcmfnet_overall":
        required_exact = {
            "nature_figure_title",
            "output_logits_conv_box",
            "output_logits_label",
            "cg_gfm_L6_box",
        }
        for key in spec.modality_names:
            normalized = key.lower()
            required_exact.add(f"modality_lane_{normalized}")
            required_exact.add(f"cg_refined_{normalized}")
        required_prefixes = {
            *(f"encoder_{key}_L{level}" for key in ("t1", "t1ce", "t2", "flair") for level in range(1, 7)),
            *(f"fg_gim_L{level}" for level in (3, 4, 5)),
            *(f"fg_aux_concat_L{level}" for level in (3, 4, 5)),
            *(f"fg_aux_conv_L{level}" for level in (3, 4, 5)),
            *(f"modality_concat_L{level}" for level in range(1, 7)),
            *(f"decoder_D{level}" for level in range(6)),
            "fdfm_route_D0_D3",
            "fdfm_route_D1_D4",
            "fdfm_route_D2_D5",
        }
        for required in sorted(required_exact):
            report.require(required in ids, f"{path.name}: missing semantic ID {required}")
        for required in sorted(required_prefixes):
            report.require(_has_prefix(ids, required), f"{path.name}: missing semantic ID prefix {required}")
        report.require("Softmax" not in text, f"{path.name}: Softmax must not be an architecture block")
        report.require(not any("output_softmax" in value for value in ids), f"{path.name}: output_softmax ID is forbidden")
        report.require(
            not any(value.startswith("fg_") and "_to_encoder_L" in value for value in ids),
            f"{path.name}: FG-GIM must not propagate into later encoder levels",
        )
        for label in spec.fdfm_mapping_labels:
            report.require(label in text, f"{path.name}: missing FDFM mapping label {label}")
        report.require(f"{spec.num_classes}-class logits" in text, f"{path.name}: missing logits label")

    elif stem == "02_fg_gim":
        required = (
            "fgs_input_projection",
            "fgs_output_projection",
            "fgs_aux_fusion",
            "fgs_sparse_graph",
            "fgs_attention_formula",
            "fgs_residual_add_T1",
            "fgs_residual_add_T1ce",
            "fgs_residual_add_T2",
            "fgs_residual_add_FLAIR",
        )
        for prefix in required:
            report.require(_has_prefix(ids, prefix), f"{path.name}: missing semantic ID prefix {prefix}")
        for token in (spec.fg_pool_label, spec.fg_window_label, f"{spec.fg_gim_num_heads}-head", "C′ → C"):
            report.require(token in text, f"{path.name}: missing FG-GIM label {token}")

    elif stem == "03_cg_gfm":
        required = (
            "cgs_positional_encoding",
            "cgs_transformer_block_1",
            "cgs_transformer_block_2",
            "cgs_residual_add_T1",
            "cgs_residual_add_T1ce",
            "cgs_residual_add_T2",
            "cgs_residual_add_FLAIR",
        )
        for prefix in required:
            report.require(_has_prefix(ids, prefix), f"{path.name}: missing semantic ID prefix {prefix}")
        for token in (
            f"[4N × {spec.cg_gfm_embed_dim}]",
            f"{spec.cg_gfm_num_heads}-head",
            f"Blocks {spec.cg_gfm_num_layers}",
            f"Patch {spec.cg_patch_label}",
        ):
            report.require(token in text, f"{path.name}: missing CG-GFM label {token}")

    elif stem == "04_fdfm":
        required = (
            "fds_deep_pad",
            "fds_deep_pool",
            "fds_shallow_pad",
            "fds_shallow_pool",
            "fds_tanh",
            "fds_multiply",
            "fds_output_add",
            "fds_mapping_note",
        )
        for prefix in required:
            report.require(_has_prefix(ids, prefix), f"{path.name}: missing semantic ID prefix {prefix}")
        for token in spec.fdfm_mapping_labels:
            report.require(token in text, f"{path.name}: missing FDFM mapping label {token}")
        for forbidden in ("sigmoid", "FFT", "DCT", "Sobel"):
            report.require(forbidden not in text, f"{path.name}: unsupported operator label {forbidden}")

    report.notes.append(
        f"{path.name}: text={counts.get('text', 0)}, vectors={vector_count}, images={image_count}, ids={len(ids)}"
    )
    return report


def _expected_pixels(width_mm: float, height_mm: float, dpi: int) -> tuple[int, int]:
    return round(width_mm / 25.4 * dpi), round(height_mm / 25.4 * dpi)


def _close_pixels(actual: tuple[int, int], expected: tuple[int, int], tolerance: int = 3) -> bool:
    return all(abs(a - e) <= tolerance for a, e in zip(actual, expected))


def _validate_raster(path: Path, *, width_mm: float, height_mm: float, dpi: int, tiff: bool) -> ValidationReport:
    report = ValidationReport()
    try:
        with Image.open(path) as image:
            actual_size = image.size
            expected_size = _expected_pixels(width_mm, height_mm, dpi)
            report.require(
                _close_pixels(actual_size, expected_size),
                f"{path.name}: expected about {expected_size} px, got {actual_size}",
            )
            report.require(image.mode == "RGB", f"{path.name}: expected RGB mode, got {image.mode}")
            actual_dpi = image.info.get("dpi")
            if actual_dpi:
                report.require(
                    all(abs(float(value) - dpi) <= 1.5 for value in actual_dpi[:2]),
                    f"{path.name}: expected {dpi} dpi, got {actual_dpi}",
                )
            else:
                report.warnings.append(f"{path.name}: no DPI metadata found")
            if tiff:
                compression = image.tag_v2.get(259)
                if isinstance(compression, tuple) and compression:
                    compression = compression[0]
                report.require(compression == 5, f"{path.name}: expected TIFF LZW compression tag 5, got {compression}")
    except OSError as exc:
        report.errors.append(f"{path.name}: cannot open raster: {exc}")
    return report


def _validate_pdf_fonts(path: Path) -> ValidationReport:
    report = ValidationReport()
    executable = shutil.which("pdffonts")
    if executable is None:
        report.warnings.append(f"{path.name}: pdffonts unavailable; skipped font embedding check")
        return report
    completed = subprocess.run(
        [executable, str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        report.errors.append(f"{path.name}: pdffonts failed: {completed.stderr.strip()}")
        return report
    output = completed.stdout
    report.require("Type 3" not in output, f"{path.name}: contains Type 3 fonts")
    report.require(
        "TrueType" in output or "CID TrueType" in output,
        f"{path.name}: no embedded TrueType/CID TrueType font reported",
    )
    return report


def validate_bundle(output_dir: Path, spec: ArchitectureSpec) -> ValidationReport:
    report = ValidationReport()
    heights = {
        "01_dgcmfnet_overall": OVERALL_HEIGHT_MM,
        "02_fg_gim": MODULE_HEIGHT_MM,
        "03_cg_gfm": MODULE_HEIGHT_MM,
        "04_fdfm": FDFM_HEIGHT_MM,
    }
    for stem in REQUIRED_STEMS:
        paths = {suffix: output_dir / f"{stem}.{suffix}" for suffix in ("svg", "pdf", "png", "tiff")}
        for path in paths.values():
            report.require(path.is_file(), f"missing output: {path}")
        if not all(path.is_file() for path in paths.values()):
            continue
        report.merge(_validate_svg(paths["svg"], stem, spec))
        report.merge(_validate_pdf_fonts(paths["pdf"]))
        report.merge(
            _validate_raster(
                paths["png"],
                width_mm=FIGURE_WIDTH_MM,
                height_mm=heights[stem],
                dpi=PNG_DPI,
                tiff=False,
            )
        )
        report.merge(
            _validate_raster(
                paths["tiff"],
                width_mm=FIGURE_WIDTH_MM,
                height_mm=heights[stem],
                dpi=TIFF_DPI,
                tiff=True,
            )
        )
    return report


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=repo / "configs/model.dgcmfnet_V2.toml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = load_architecture_spec(args.config)
    report = validate_bundle(args.output_dir, spec)
    for note in report.notes:
        print(f"PASS: {note}")
    for warning in report.warnings:
        print(f"WARN: {warning}")
    for error in report.errors:
        print(f"FAIL: {error}")
    if report.errors:
        raise SystemExit(1)
    print(f"Validated {len(REQUIRED_STEMS)} DG-CMFNet Nature-vector figures")


if __name__ == "__main__":
    main()
