#!/usr/bin/env python3
"""Apply deterministic, code-grounded corrections to the DG-CMFNet GIM figures."""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCALE = 3
DPI = (600, 600)
TIMES = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
TIMES_BOLD = Path("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf")
TIMES_ITALIC = Path("/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf")


def s(value: float) -> int:
    """Scale a coordinate from the original raster to the 3x working raster."""
    return round(value * SCALE)


def font(path: Path, size: float) -> ImageFont.FreeTypeFont:
    if not path.exists():
        raise FileNotFoundError(f"Required font was not found: {path}")
    return ImageFont.truetype(str(path), s(size))


def draw_centered_multiline(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    text_font: ImageFont.FreeTypeFont,
    *,
    fill: str = "black",
    spacing: float = 2.0,
) -> None:
    center = (s(xy[0]), s(xy[1]))
    bbox = draw.multiline_textbbox(
        (0, 0), text, font=text_font, align="center", spacing=s(spacing)
    )
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    draw.multiline_text(
        (center[0] - width / 2, center[1] - height / 2 - bbox[1]),
        text,
        font=text_font,
        fill=fill,
        align="center",
        spacing=s(spacing),
    )


def dashed_segment(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    dash: float = 4.2,
    gap: float = 3.2,
    width: float = 1.15,
    fill: str = "#222222",
) -> None:
    x0, y0 = start
    x1, y1 = end
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length == 0:
        return
    ux = dx / length
    uy = dy / length
    position = 0.0
    while position < length:
        finish = min(position + dash, length)
        draw.line(
            (
                s(x0 + ux * position),
                s(y0 + uy * position),
                s(x0 + ux * finish),
                s(y0 + uy * finish),
            ),
            fill=fill,
            width=s(width),
        )
        position += dash + gap


def dashed_polygon(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    *,
    width: float = 1.15,
    fill: str = "#222222",
) -> None:
    for start, end in zip(points, points[1:] + points[:1]):
        dashed_segment(draw, start, end, width=width, fill=fill)


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    width: float = 1.35,
    head_length: float = 7.0,
    head_width: float = 5.0,
    fill: str = "#111111",
) -> None:
    x0, y0 = start
    x1, y1 = end
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length == 0:
        return
    ux = dx / length
    uy = dy / length
    base_x = x1 - ux * head_length
    base_y = y1 - uy * head_length
    draw.line((s(x0), s(y0), s(base_x), s(base_y)), fill=fill, width=s(width))
    px = -uy * head_width / 2
    py = ux * head_width / 2
    draw.polygon(
        [
            (s(x1), s(y1)),
            (s(base_x + px), s(base_y + py)),
            (s(base_x - px), s(base_y - py)),
        ],
        fill=fill,
    )


def add_encoder_downsampling(image: Image.Image) -> Image.Image:
    """Keep GIM in the main path while restoring all following downsampling symbols."""
    draw = ImageDraw.Draw(image)
    row_centers = (197.0, 262.0, 326.0, 390.0)
    gaps = (
        # GIM right, next tensor left, icon left, icon right
        (792.0, 843.0, 804.0, 827.0),
        (1010.0, 1058.0, 1021.0, 1043.0),
        (1209.0, 1247.0, 1216.0, 1235.0),
    )

    for gim_right, next_left, icon_left, icon_right in gaps:
        for cy in row_centers:
            draw.rectangle(
                (s(gim_right + 1), s(cy - 20), s(next_left - 1), s(cy + 20)),
                fill="white",
            )
            line_end = icon_left - 2.0
            draw.line(
                (s(gim_right), s(cy), s(line_end), s(cy)),
                fill="#111111",
                width=s(1.25),
            )
            dashed_polygon(
                draw,
                [
                    (icon_left, cy - 17.0),
                    (icon_right, cy - 10.5),
                    (icon_right, cy + 10.5),
                    (icon_left, cy + 17.0),
                ],
            )
            arrow(
                draw,
                (icon_right + 2.0, cy),
                (next_left - 1.0, cy),
                head_length=min(6.0, max(4.0, next_left - icon_right - 3.0)),
                head_width=4.8,
            )
    return image


def draw_rounded_box(
    draw: ImageDraw.ImageDraw,
    bounds: tuple[float, float, float, float],
    text: str,
    *,
    face: str,
    edge: str,
    text_font: ImageFont.FreeTypeFont,
    radius: float = 8.0,
    line_width: float = 1.15,
) -> None:
    x0, y0, x1, y1 = bounds
    draw.rounded_rectangle(
        (s(x0), s(y0), s(x1), s(y1)),
        radius=s(radius),
        fill=face,
        outline=edge,
        width=s(line_width),
    )
    draw_centered_multiline(
        draw,
        ((x0 + x1) / 2, (y0 + y1) / 2),
        text,
        text_font,
        spacing=1.5,
    )


def draw_feature_tensor(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    *,
    face: str,
    edge: str,
) -> None:
    """Draw a compact three-face feature tensor matching the existing diagram language."""
    width = 55.0
    height = 48.0
    depth = 8.0
    for offset in (7.0, 3.5, 0.0):
        x0 = x + offset
        y0 = y - height / 2 - offset * 0.45
        draw.rectangle(
            (s(x0), s(y0), s(x0 + width), s(y0 + height)),
            fill=face,
            outline=edge,
            width=s(1.0),
        )
    draw.polygon(
        [
            (s(x), s(y - height / 2)),
            (s(x + depth), s(y - height / 2 - depth * 0.45)),
            (s(x + width + depth), s(y - height / 2 - depth * 0.45)),
            (s(x + width), s(y - height / 2)),
        ],
        fill=face,
        outline=edge,
    )


def draw_skip_label(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    baseline_y: float,
) -> None:
    main = font(TIMES_ITALIC, 20)
    script = font(TIMES_ITALIC, 11.5)
    main_width = draw.textlength("X", font=main)
    sub_width = draw.textlength("m,skip", font=script)
    total_width = main_width + sub_width - s(1.0)
    start_x = s(center_x) - total_width / 2
    baseline = s(baseline_y)
    draw.text((start_x, baseline), "X", font=main, fill="black", anchor="ls")
    draw.text(
        (start_x + main_width - s(1.0), baseline - s(10.0)),
        "l",
        font=script,
        fill="black",
        anchor="ls",
    )
    draw.text(
        (start_x + main_width - s(1.0), baseline + s(5.0)),
        "m,skip",
        font=script,
        fill="black",
        anchor="ls",
    )


def revise_gim_panel(image: Image.Image) -> Image.Image:
    """Clarify stage-specific resize semantics and append auxiliary skip fusion."""
    original_width, original_height = image.size
    target_width = s(2220)
    if original_width != s(1700) or original_height != s(925):
        raise ValueError(
            f"Unexpected FG-GIM source size: {image.size}; expected {(s(1700), s(925))}"
        )

    revised = Image.new("RGB", (target_width, original_height), "white")
    revised.paste(image, (0, 0))
    draw = ImageDraw.Draw(revised)

    header_font = font(TIMES_BOLD, 18)
    note_font = font(TIMES, 10.5)
    box_font = font(TIMES_BOLD, 12.5)
    fusion_font = font(TIMES_BOLD, 11.5)

    # Replace the step-6 heading without touching either dotted column divider.
    draw.rectangle((s(1322), s(42), s(1515), s(151)), fill="white")
    draw_centered_multiline(
        draw,
        (1418.5, 79),
        "6. Reshape, Resize\n& Conv",
        header_font,
        spacing=3,
    )
    draw_centered_multiline(
        draw,
        (1418.5, 130),
        "L3: ×4   ·   L4: ×2   ·   L5: ×1",
        note_font,
    )

    # Rewrite each interpolation box with the exact stage-size semantics.
    resize_boxes = (
        (1354.0, 187.0, 1421.0, 244.0),
        (1354.0, 322.0, 1421.0, 381.0),
        (1354.0, 461.0, 1421.0, 517.0),
        (1354.0, 603.0, 1421.0, 659.0),
    )
    for x0, y0, x1, y1 in resize_boxes:
        draw.rounded_rectangle(
            (s(x0 + 4), s(y0 + 4), s(x1 - 4), s(y1 - 4)),
            radius=s(6),
            fill="#EDF5FB",
        )
        draw_centered_multiline(
            draw,
            ((x0 + x1) / 2, (y0 + y1) / 2),
            "Trilinear\nresize to\nstage size",
            box_font,
            spacing=0.5,
        )

    # Add the code-grounded auxiliary skip fusion as a new eighth column.
    divider_x = 1691.0
    for y0 in range(78, 672, 13):
        draw.line(
            (s(divider_x), s(y0), s(divider_x), s(min(y0 + 6, 672))),
            fill="#BDBDBD",
            width=s(0.8),
        )
    draw_centered_multiline(
        draw,
        (1940, 70),
        "8. Auxiliary Skip Fusion",
        header_font,
    )
    draw_centered_multiline(
        draw,
        (1940, 104),
        "enabled at L3–L5",
        note_font,
        fill="#4F6E45",
    )

    row_centers = (216.0, 351.0, 489.0, 627.0)
    colors = (
        ("#E3F0FC", "#2C5F9B"),
        ("#FFE4D5", "#CC6728"),
        ("#E3F1D9", "#4C7E3C"),
        ("#E9DDF8", "#7A50A8"),
    )
    for cy, (face, edge) in zip(row_centers, colors):
        arrow(draw, (1665, cy), (1730, cy), head_length=7, head_width=5)
        draw_rounded_box(
            draw,
            (1732, cy - 34, 1845, cy + 34),
            "Concat\nraw + refined",
            face="#F0F6EC",
            edge="#6D8B61",
            text_font=fusion_font,
        )
        arrow(draw, (1847, cy), (1870, cy), head_length=6, head_width=4.5)
        draw_rounded_box(
            draw,
            (1872, cy - 34, 2045, cy + 34),
            "1×1×1 Conv\n+ BN + ReLU",
            face="#F3EAF8",
            edge="#86649A",
            text_font=fusion_font,
        )
        arrow(draw, (2047, cy), (2075, cy), head_length=6, head_width=4.5)
        draw_feature_tensor(draw, 2077, cy, face=face, edge=edge)
        draw_skip_label(draw, 2110, cy + 53)

    return revised


def save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True, compress_level=7, dpi=DPI)
    print(f"created: {path} ({image.width}x{image.height}, 600 dpi)")


def copy_unchanged(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    print(f"copied unchanged: {destination}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Correct GIM placement details in the high-resolution DG-CMFNet figures."
    )
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overall = Image.open(args.source_dir / "01_dgcmfnet_overall.png").convert("RGB")
    gim = Image.open(args.source_dir / "02_fg_gim.png").convert("RGB")

    save_png(
        add_encoder_downsampling(overall),
        args.output_dir / "01_dgcmfnet_overall.png",
    )
    save_png(
        revise_gim_panel(gim),
        args.output_dir / "02_fg_gim.png",
    )
    for filename in ("03_cg_gfm.png", "04_fdfm.png"):
        copy_unchanged(args.source_dir / filename, args.output_dir / filename)


if __name__ == "__main__":
    main()
