"""Compact the existing BraTS qualitative SVG without rescaling image panels.

This is a deterministic fallback for layout-only revisions when the complete
set of cached prediction volumes is unavailable. It preserves the square MRI
panels and editable SVG text, moves the four image rows closer together, and
re-exports the compact plate through Python.
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
from pathlib import Path

import fitz
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = (
    REPO_ROOT
    / "runs"
    / "brats2020_sota_qualitative_20260730"
    / "final"
    / "brats2020_sota_qualitative_comparison.svg"
)
DEFAULT_OUTPUT = DEFAULT_SOURCE.with_name("brats2020_sota_qualitative_comparison_compact.svg")

ROW_TRANSLATIONS = {
    "case_1_full": -20.0,
    "case_1_zoom": -53.0,
    "case_2_full": -87.0,
    "case_2_zoom": -120.0,
}
OUTPUT_HEIGHT_PT = 218.0
DIFFERENCE_PATH_PATTERN = re.compile(
    r'<path d="(?P<path>[^\"]+)"\s+'
    r'clip-path="url\(#(?P<clip>[^)]+)\)" '
    r'style="(?P<style>fill: none; stroke: #149bc6; stroke-width: 0\.85;[^\"]*)"/>'
)
# Full-width horizontal bands from the original 518.4 x 360 pt PDF. The bands
# retain the legend, titles, row labels, image panels, zoom scores, and bottom
# metric label while removing only the empty vertical intervals between them.
PDF_BANDS = (
    (0.0, 25.0),
    (55.0, 107.0),
    (133.0, 181.0),
    (211.0, 255.0),
    (281.0, 330.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def circle_geometry(path_data: str) -> tuple[float, float, float]:
    values = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", path_data)]
    x_values = values[0::2]
    y_values = values[1::2]
    center_x = 0.5 * (min(x_values) + max(x_values))
    center_y = 0.5 * (min(y_values) + max(y_values))
    radius = 0.25 * ((max(x_values) - min(x_values)) + (max(y_values) - min(y_values)))
    return center_x, center_y, radius


def enclosing_circle(circles: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    if len(circles) != 2:
        center_x = 0.5 * (
            min(x - radius for x, _y, radius in circles)
            + max(x + radius for x, _y, radius in circles)
        )
        center_y = 0.5 * (
            min(y - radius for _x, y, radius in circles)
            + max(y + radius for _x, y, radius in circles)
        )
        radius = max(math.hypot(x - center_x, y - center_y) + r for x, y, r in circles)
        return center_x, center_y, radius

    (x1, y1, r1), (x2, y2, r2) = circles
    distance = math.hypot(x2 - x1, y2 - y1)
    if distance + min(r1, r2) <= max(r1, r2):
        return (x1, y1, r1) if r1 >= r2 else (x2, y2, r2)
    radius = 0.5 * (distance + r1 + r2)
    fraction = (radius - r1) / max(distance, 1e-9)
    return x1 + fraction * (x2 - x1), y1 + fraction * (y2 - y1), radius


def circle_path(center_x: float, center_y: float, radius: float) -> str:
    control = radius * 0.5522847498
    return "\n".join(
        [
            f"M {center_x:.6f} {center_y - radius:.6f}",
            (
                f"C {center_x + control:.6f} {center_y - radius:.6f} "
                f"{center_x + radius:.6f} {center_y - control:.6f} "
                f"{center_x + radius:.6f} {center_y:.6f}"
            ),
            (
                f"C {center_x + radius:.6f} {center_y + control:.6f} "
                f"{center_x + control:.6f} {center_y + radius:.6f} "
                f"{center_x:.6f} {center_y + radius:.6f}"
            ),
            (
                f"C {center_x - control:.6f} {center_y + radius:.6f} "
                f"{center_x - radius:.6f} {center_y + control:.6f} "
                f"{center_x - radius:.6f} {center_y:.6f}"
            ),
            (
                f"C {center_x - radius:.6f} {center_y - control:.6f} "
                f"{center_x - control:.6f} {center_y - radius:.6f} "
                f"{center_x:.6f} {center_y - radius:.6f}"
            ),
            "z",
        ]
    )


def consolidate_difference_circles(source: str) -> str:
    matches = list(DIFFERENCE_PATH_PATTERN.finditer(source))
    by_clip: dict[str, list[re.Match[str]]] = {}
    for match in matches:
        by_clip.setdefault(match.group("clip"), []).append(match)

    replacements: list[tuple[int, int, str]] = []
    for clip_id, clip_matches in by_clip.items():
        if len(clip_matches) < 2:
            continue
        center_x, center_y, radius = enclosing_circle(
            [circle_geometry(match.group("path")) for match in clip_matches]
        )
        rectangle = clip_rectangle(source, clip_id)
        margin = 0.45
        radius = min(radius, 0.5 * rectangle.width - margin, 0.5 * rectangle.height - margin)
        center_x = float(np_clip(center_x, rectangle.x0 + radius + margin, rectangle.x1 - radius - margin))
        center_y = float(np_clip(center_y, rectangle.y0 + radius + margin, rectangle.y1 - radius - margin))
        first = clip_matches[0]
        replacement = (
            f'<path d="{circle_path(center_x, center_y, radius)}" '
            f'clip-path="url(#{clip_id})" style="{first.group("style")}"/>'
        )
        replacements.append((first.start(), first.end(), replacement))
        replacements.extend((match.start(), match.end(), "") for match in clip_matches[1:])

    for start, end, replacement in sorted(replacements, reverse=True):
        source = source[:start] + replacement + source[end:]
    return source


def clip_rectangle(source: str, clip_id: str) -> fitz.Rect:
    pattern = re.compile(
        rf'<clipPath id="{re.escape(clip_id)}">\s*'
        r'<rect x="([^\"]+)" y="([^\"]+)" width="([^\"]+)" height="([^\"]+)"'
    )
    match = pattern.search(source)
    if match is None:
        raise ValueError(f"Missing clip rectangle {clip_id}")
    x, y, width, height = (float(value) for value in match.groups())
    return fitz.Rect(x, y, x + width, y + height)


def circle_consolidations(source: str) -> list[tuple[fitz.Rect, float, float, float]]:
    by_clip: dict[str, list[re.Match[str]]] = {}
    for match in DIFFERENCE_PATH_PATTERN.finditer(source):
        by_clip.setdefault(match.group("clip"), []).append(match)

    consolidations = []
    for clip_id, clip_matches in by_clip.items():
        if len(clip_matches) < 2:
            continue
        rectangle = clip_rectangle(source, clip_id)
        center_x, center_y, radius = enclosing_circle(
            [circle_geometry(match.group("path")) for match in clip_matches]
        )
        margin = 0.45
        radius = min(radius, 0.5 * rectangle.width - margin, 0.5 * rectangle.height - margin)
        center_x = float(np_clip(center_x, rectangle.x0 + radius + margin, rectangle.x1 - radius - margin))
        center_y = float(np_clip(center_y, rectangle.y0 + radius + margin, rectangle.y1 - radius - margin))
        consolidations.append((rectangle, center_x, center_y, radius))
    return consolidations


def np_clip(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def refresh_source_exports(source: Path, original_svg: str) -> None:
    pdf_path = source.with_suffix(".pdf")
    document = fitz.open(pdf_path)
    page = document[0]
    image_placements: list[tuple[fitz.Rect, int]] = []
    for image_info in page.get_images(full=True):
        xref = int(image_info[0])
        image_placements.extend((rectangle, xref) for rectangle in page.get_image_rects(xref))

    for rectangle, center_x, center_y, radius in circle_consolidations(original_svg):
        image_rectangle, image_xref = min(
            image_placements,
            key=lambda placement: sum(
                abs(a - b)
                for a, b in zip(
                    (placement[0].x0, placement[0].y0, placement[0].x1, placement[0].y1),
                    (rectangle.x0, rectangle.y0, rectangle.x1, rectangle.y1),
                )
            ),
        )
        mismatch = max(
            abs(image_rectangle.x0 - rectangle.x0),
            abs(image_rectangle.y0 - rectangle.y0),
            abs(image_rectangle.x1 - rectangle.x1),
            abs(image_rectangle.y1 - rectangle.y1),
        )
        if mismatch > 1.2:
            raise ValueError(f"Could not match source image for {rectangle}")
        image_bytes = document.extract_image(image_xref)["image"]
        page.insert_image(image_rectangle, stream=image_bytes, overlay=True)
        page.draw_circle(
            fitz.Point(center_x, center_y),
            radius,
            color=(20 / 255, 155 / 255, 198 / 255),
            width=0.85,
            overlay=True,
        )

    temporary_pdf = pdf_path.with_name(f"{pdf_path.stem}.circle-update.tmp.pdf")
    document.save(temporary_pdf, garbage=4, deflate=True)
    document.close()
    shutil.move(temporary_pdf, pdf_path)
    render_raster(pdf_path, source.with_suffix(".png"), 300)
    render_raster(pdf_path, source.with_suffix(".tiff"), 600, tiff=True)


def translation_for_axis(axis_index: int) -> float:
    if axis_index <= 28:
        return ROW_TRANSLATIONS["case_1_full" if axis_index % 2 else "case_1_zoom"]
    return ROW_TRANSLATIONS["case_2_full" if axis_index % 2 else "case_2_zoom"]


def compact_svg(source: str) -> str:
    compact = source.replace(
        'height="360pt" viewBox="0 0 518.4 360"',
        f'height="{OUTPUT_HEIGHT_PT:g}pt" viewBox="0 0 518.4 {OUTPUT_HEIGHT_PT:g}"',
        1,
    )
    compact = compact.replace(
        "M 0 360 \nL 518.4 360 \nL 518.4 0",
        f"M 0 {OUTPUT_HEIGHT_PT:g} \nL 518.4 {OUTPUT_HEIGHT_PT:g} \nL 518.4 0",
        1,
    )
    compact = compact.replace('x="16.687339"', 'x="4"')
    compact = compact.replace("translate(25.335184 ", "translate(18.5 ")
    compact = compact.replace("translate(31.884127 ", "translate(25.5 ")
    for axis_index in range(1, 57):
        opening = f'<g id="axes_{axis_index}">'
        translated = (
            f'<g id="axes_{axis_index}" '
            f'transform="translate(0 {translation_for_axis(axis_index):g})">'
        )
        if opening not in compact:
            raise ValueError(f"Missing {opening} in source SVG")
        compact = compact.replace(opening, translated, 1)
    return compact


def compact_pdf(source: Path, output: Path) -> None:
    source_document = fitz.open(source)
    source_page = source_document[0]
    width = source_page.rect.width
    compact_height = sum(y1 - y0 for y0, y1 in PDF_BANDS)
    output_document = fitz.open()
    output_page = output_document.new_page(width=width, height=compact_height)
    target_y = 0.0
    for band_index, (y0, y1) in enumerate(PDF_BANDS):
        band_height = y1 - y0
        clip_x0 = 32.5 if band_index in {1, 3} else 0.0
        output_page.show_pdf_page(
            fitz.Rect(clip_x0, target_y, width, target_y + band_height),
            source_document,
            0,
            clip=fitz.Rect(clip_x0, y0, width, y1),
        )
        target_y += band_height

    # The source plate placed panel letters and vertical case labels in the
    # same narrow gutter. Clear only that white gutter and redraw them in
    # separate x lanes; image panels begin at x=32.659 pt and are untouched.
    label_rows = (
        (fitz.Rect(0.0, 25.0, 32.5, 77.0), "a", "037", "61", 40.0, 74.0, 70.0),
        (fitz.Rect(0.0, 125.0, 32.5, 169.0), "b", "091", "68", 140.0, 166.0, 162.0),
    )
    for _gutter, letter, case_number, z_index, letter_y, case_y, z_y in label_rows:
        output_page.insert_text(
            (4.0, letter_y),
            letter,
            fontname="hebo",
            fontsize=9.0,
            color=(0.0, 0.0, 0.0),
            overlay=True,
        )
        output_page.insert_text(
            (18.5, case_y),
            f"Case {case_number}",
            fontname="hebo",
            fontsize=6.2,
            rotate=90,
            color=(0.0, 0.0, 0.0),
            overlay=True,
        )
        output_page.insert_text(
            (25.5, z_y),
            f"z = {z_index}",
            fontname="hebo",
            fontsize=6.2,
            rotate=90,
            color=(0.0, 0.0, 0.0),
            overlay=True,
        )
    output_document.save(output)
    output_document.close()
    source_document.close()


def render_raster(pdf: Path, output: Path, dpi: int, *, tiff: bool = False) -> None:
    document = fitz.open(pdf)
    page = document[0]
    pixmap = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    if tiff:
        image.save(output, dpi=(dpi, dpi), compression="tiff_lzw")
    else:
        image.save(output, dpi=(dpi, dpi))
    document.close()


def main() -> int:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    source_svg = source.read_text(encoding="utf-8")
    compact = compact_svg(source_svg)
    output.write_text(compact, encoding="utf-8")
    stem = output.with_suffix("")

    pdf_output = stem.with_suffix(".pdf")
    compact_pdf(source.with_suffix(".pdf"), pdf_output)
    render_raster(pdf_output, stem.with_suffix(".png"), 300)
    render_raster(pdf_output, stem.with_suffix(".tiff"), 600, tiff=True)
    stem.with_name(f"{stem.name}_qa_notes").with_suffix(".md").write_text(
        "\n".join(
            [
                "# Compact qualitative comparison QA",
                "",
                "- Layout-only revision assembled from the existing vector PDF.",
                "- The four full/zoom image rows were translated without rescaling, stretching, or mask editing.",
                "- Only empty vertical intervals between rows were removed.",
                "- Panel letters and vertical case labels were redrawn in separate gutter lanes to prevent overlap.",
                "- Every prediction panel uses up to two largest valid label-disagreement markers; compact "
                "non-edge components use circles and other components use boxes. FLAIR and GT remain unmarked.",
                "- Source-data tables record annotation geometry, disagreement counts, and error types.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
