#!/usr/bin/env python3
"""Clean and upscale the four DG-CMFNet schematic PNGs deterministically."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

DEFAULT_SCALE = 3
TIMES_ITALIC = Path("/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf")
TIMES_REGULAR = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")


def clean_near_white(image: Image.Image) -> Image.Image:
    """Normalize low-chroma near-white pixels while preserving colored artwork."""
    array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    channel_min = array.min(axis=2)
    channel_max = array.max(axis=2)
    channel_spread = channel_max.astype(np.int16) - channel_min.astype(np.int16)

    neutral_candidate = (channel_min >= 235) & (channel_spread <= 15)
    border_seed = np.zeros(neutral_candidate.shape, dtype=bool)
    border_seed[0, :] = neutral_candidate[0, :]
    border_seed[-1, :] = neutral_candidate[-1, :]
    border_seed[:, 0] = neutral_candidate[:, 0]
    border_seed[:, -1] = neutral_candidate[:, -1]
    exterior_background = ndimage.binary_propagation(
        border_seed,
        mask=neutral_candidate,
    )
    array[exterior_background] = 255
    return Image.fromarray(array)


def draw_stage_label(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    index: int,
    scale: int,
    main_font: ImageFont.FreeTypeFont,
    subscript_font: ImageFont.FreeTypeFont,
) -> None:
    main_width = draw.textlength("D", font=main_font)
    subscript_width = draw.textlength(str(index), font=subscript_font)
    overlap = 1.5 * scale
    total_width = main_width + subscript_width - overlap
    start_x = center[0] * scale - total_width / 2
    baseline_y = (center[1] + 10) * scale

    draw.text((start_x, baseline_y), "D", font=main_font, fill="black", anchor="ls")
    draw.text(
        (start_x + main_width - overlap, baseline_y + 7 * scale),
        str(index),
        font=subscript_font,
        fill="black",
        anchor="ls",
    )


def draw_mapping_label(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    source_index: int,
    target_index: int,
    scale: int,
    symbol_font: ImageFont.FreeTypeFont,
    main_font: ImageFont.FreeTypeFont,
    subscript_font: ImageFont.FreeTypeFont,
) -> None:
    symbol_parts = ("(", "D", str(source_index), "→", "D", str(target_index), ")")
    widths = (
        draw.textlength(symbol_parts[0], font=symbol_font),
        draw.textlength(symbol_parts[1], font=main_font),
        draw.textlength(symbol_parts[2], font=subscript_font),
        draw.textlength(symbol_parts[3], font=symbol_font) + 5 * scale,
        draw.textlength(symbol_parts[4], font=main_font),
        draw.textlength(symbol_parts[5], font=subscript_font),
        draw.textlength(symbol_parts[6], font=symbol_font),
    )
    overlaps = (0, 0, 1.0 * scale, 0, 0, 1.0 * scale, 0)
    total_width = sum(widths) - sum(overlaps)
    cursor_x = center[0] * scale - total_width / 2
    baseline_y = (center[1] + 7) * scale

    draw.text((cursor_x, baseline_y), "(", font=symbol_font, fill="black", anchor="ls")
    cursor_x += widths[0]
    draw.text((cursor_x, baseline_y), "D", font=main_font, fill="black", anchor="ls")
    cursor_x += widths[1] - overlaps[2]
    draw.text(
        (cursor_x, baseline_y + 6 * scale),
        str(source_index),
        font=subscript_font,
        fill="black",
        anchor="ls",
    )
    cursor_x += widths[2]
    draw.text((cursor_x, baseline_y), "→", font=symbol_font, fill="black", anchor="ls")
    cursor_x += widths[3]
    draw.text((cursor_x, baseline_y), "D", font=main_font, fill="black", anchor="ls")
    cursor_x += widths[4] - overlaps[5]
    draw.text(
        (cursor_x, baseline_y + 6 * scale),
        str(target_index),
        font=subscript_font,
        fill="black",
        anchor="ls",
    )
    cursor_x += widths[5]
    draw.text((cursor_x, baseline_y), ")", font=symbol_font, fill="black", anchor="ls")


def redraw_fdfm_inset_labels(image: Image.Image, scale: int) -> Image.Image:
    """Redraw the small decoder-stage labels in the FDFM inset at native high resolution."""
    if not TIMES_ITALIC.exists() or not TIMES_REGULAR.exists():
        raise FileNotFoundError("Required Times New Roman fonts were not found")

    draw = ImageDraw.Draw(image)
    label_font = ImageFont.truetype(str(TIMES_ITALIC), 31 * scale)
    label_subscript_font = ImageFont.truetype(str(TIMES_ITALIC), 19 * scale)
    mapping_symbol_font = ImageFont.truetype(str(TIMES_REGULAR), 24 * scale)
    mapping_main_font = ImageFont.truetype(str(TIMES_ITALIC), 24 * scale)
    mapping_subscript_font = ImageFont.truetype(str(TIMES_ITALIC), 15 * scale)

    label_centers = {
        0: (137, 770),
        3: (250, 770),
        1: (361, 770),
        4: (475, 770),
        2: (586, 770),
        5: (700, 770),
    }
    mapping_centers = {
        (0, 3): (194, 807),
        (1, 4): (418, 807),
        (2, 5): (643, 807),
    }

    for center_x, center_y in label_centers.values():
        draw.rectangle(
            (
                (center_x - 38) * scale,
                (center_y - 25) * scale,
                (center_x + 38) * scale,
                (center_y + 24) * scale,
            ),
            fill="white",
        )

    for center_x, center_y in mapping_centers.values():
        draw.rectangle(
            (
                (center_x - 73) * scale,
                (center_y - 18) * scale,
                (center_x + 73) * scale,
                (center_y + 18) * scale,
            ),
            fill="white",
        )

    for index, center in label_centers.items():
        draw_stage_label(
            draw=draw,
            center=center,
            index=index,
            scale=scale,
            main_font=label_font,
            subscript_font=label_subscript_font,
        )
    for (source_index, target_index), center in mapping_centers.items():
        draw_mapping_label(
            draw=draw,
            center=center,
            source_index=source_index,
            target_index=target_index,
            scale=scale,
            symbol_font=mapping_symbol_font,
            main_font=mapping_main_font,
            subscript_font=mapping_subscript_font,
        )
    return image


def process_image(source: Path, destination: Path, scale: int, redraw_fdfm: bool) -> None:
    original = Image.open(source).convert("RGB")
    cleaned = clean_near_white(original)
    upscaled = cleaned.resize(
        (cleaned.width * scale, cleaned.height * scale),
        resample=Image.Resampling.LANCZOS,
    )
    upscaled = upscaled.filter(
        ImageFilter.UnsharpMask(radius=1.1, percent=115, threshold=2)
    )
    upscaled = clean_near_white(upscaled)
    if redraw_fdfm:
        upscaled = redraw_fdfm_inset_labels(upscaled, scale)

    destination.parent.mkdir(parents=True, exist_ok=True)
    upscaled.save(destination, format="PNG", optimize=True, compress_level=7, dpi=(600, 600))

    print(
        f"created: {destination} "
        f"({original.width}x{original.height} -> {upscaled.width}x{upscaled.height}, 600 dpi)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean the background and create high-resolution DG-CMFNet PNGs."
    )
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--scale", type=int, default=DEFAULT_SCALE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.scale < 2:
        raise ValueError("scale must be at least 2")

    filenames = (
        "01_dgcmfnet_overall.png",
        "02_fg_gim.png",
        "03_cg_gfm.png",
        "04_fdfm.png",
    )
    for filename in filenames:
        process_image(
            source=args.source_dir / filename,
            destination=args.output_dir / filename,
            scale=args.scale,
            redraw_fdfm=filename == "04_fdfm.png",
        )


if __name__ == "__main__":
    main()
