#!/usr/bin/env python3
"""Wrap PNG files in same-size SVG containers without altering image pixels."""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import struct
from pathlib import Path
from typing import Optional

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DATA_URI_PATTERN = re.compile(rb'href="data:image/png;base64,([A-Za-z0-9+/=]+)"')


def png_dimensions(data: bytes) -> tuple[int, int]:
    """Return the width and height stored in a PNG IHDR chunk."""
    if len(data) < 24 or data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ValueError("Input is not a valid PNG with an IHDR chunk")
    return struct.unpack(">II", data[16:24])


def source_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def svg_document(png_data: bytes, width: int, height: int, digest: str) -> bytes:
    payload = base64.b64encode(png_data).decode("ascii")
    document = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{width}px"
     height="{height}px"
     viewBox="0 0 {width} {height}"
     preserveAspectRatio="xMidYMid meet"
     role="img"
     data-source-sha256="{digest}">
  <metadata>Lossless PNG-in-SVG wrapper; source SHA-256: {digest}</metadata>
  <image id="source-raster"
         x="0"
         y="0"
         width="{width}"
         height="{height}"
         preserveAspectRatio="none"
         image-rendering="auto"
         href="data:image/png;base64,{payload}" />
</svg>
"""
    return document.encode("utf-8")


def extract_embedded_png(svg_data: bytes) -> bytes:
    match = DATA_URI_PATTERN.search(svg_data)
    if match is None:
        raise ValueError("SVG does not contain the expected embedded PNG data URI")
    return base64.b64decode(match.group(1), validate=True)


def convert(png_path: Path, output_path: Optional[Path] = None) -> Path:
    png_data = png_path.read_bytes()
    width, height = png_dimensions(png_data)
    digest = source_sha256(png_data)
    destination = output_path or png_path.with_suffix(".svg")
    destination.write_bytes(svg_document(png_data, width, height, digest))
    verify_pair(png_path, destination)
    return destination


def verify_pair(png_path: Path, svg_path: Path) -> None:
    png_data = png_path.read_bytes()
    svg_data = svg_path.read_bytes()
    embedded_png = extract_embedded_png(svg_data)
    if embedded_png != png_data:
        raise ValueError(f"Embedded PNG bytes differ from source: {svg_path}")

    width, height = png_dimensions(png_data)
    required_geometry = (
        f'width="{width}px"'.encode(),
        f'height="{height}px"'.encode(),
        f'viewBox="0 0 {width} {height}"'.encode(),
        f'width="{width}"'.encode(),
        f'height="{height}"'.encode(),
    )
    for marker in required_geometry:
        if marker not in svg_data:
            raise ValueError(f"Missing SVG geometry marker {marker!r}: {svg_path}")

    source_digest = source_sha256(png_data)
    embedded_digest = source_sha256(embedded_png)
    if source_digest != embedded_digest:
        raise ValueError(f"SHA-256 mismatch: {svg_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed PNG files into same-size SVG containers and verify byte identity."
    )
    parser.add_argument("png", nargs="+", type=Path, help="PNG file(s) to convert")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing same-stem SVG files without rewriting them",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for png_path in args.png:
        svg_path = png_path.with_suffix(".svg")
        if args.verify_only:
            verify_pair(png_path, svg_path)
            action = "verified"
        else:
            svg_path = convert(png_path)
            action = "created"
        width, height = png_dimensions(png_path.read_bytes())
        digest = source_sha256(png_path.read_bytes())
        print(f"{action}: {svg_path} ({width}x{height}, sha256={digest})")


if __name__ == "__main__":
    main()
