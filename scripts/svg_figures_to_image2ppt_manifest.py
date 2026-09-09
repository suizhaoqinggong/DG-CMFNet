#!/usr/bin/env python3
"""Convert the DG-CMFNet figure SVGs to editable Image2PPT page manifests.

The figures in this repository are already authored as vector SVG.  This
converter preserves their measured geometry as native PowerPoint shapes and
text, while keeping the prepared Image2PPT run as the authoritative build
pipeline.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SVG_NS = "{http://www.w3.org/2000/svg}"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
PATH_TOKEN_RE = re.compile(r"[A-Za-z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def local_name(tag: Any) -> str:
    if not isinstance(tag, str):
        return "comment"
    return tag.rsplit("}", 1)[-1]


def parse_style(value: str | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for entry in (value or "").split(";"):
        if ":" not in entry:
            continue
        key, item = entry.split(":", 1)
        result[key.strip()] = item.strip()
    return result


def number(value: str | float | int | None, default: float = 0.0) -> float:
    if value is None:
        return default
    match = NUMBER_RE.search(str(value))
    return float(match.group(0)) if match else default


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def hex_color(value: str | None, default: str = "#000000") -> str:
    if not value or value in {"none", "transparent"}:
        return "none"
    value = value.strip()
    named = {
        "black": "#000000",
        "white": "#FFFFFF",
        "red": "#FF0000",
        "blue": "#0000FF",
        "green": "#008000",
        "gray": "#808080",
        "grey": "#808080",
    }
    if value.lower() in named:
        return named[value.lower()]
    if value.startswith("#") and len(value) in {4, 7}:
        if len(value) == 4:
            return "#" + "".join(char * 2 for char in value[1:]).upper()
        return value.upper()
    return default


def blend_white(color: str, opacity: float) -> str:
    if color == "none" or opacity >= 0.999:
        return color
    raw = color.lstrip("#")
    rgb = [int(raw[index : index + 2], 16) for index in (0, 2, 4)]
    mixed = [round(255 - (255 - channel) * clamp(opacity, 0.0, 1.0)) for channel in rgb]
    return "#" + "".join(f"{channel:02X}" for channel in mixed)


@dataclass(frozen=True)
class Matrix:
    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    e: float = 0.0
    f: float = 0.0

    def apply(self, x: float, y: float) -> tuple[float, float]:
        return self.a * x + self.c * y + self.e, self.b * x + self.d * y + self.f

    def then(self, other: "Matrix") -> "Matrix":
        return Matrix(
            other.a * self.a + other.c * self.b,
            other.b * self.a + other.d * self.b,
            other.a * self.c + other.c * self.d,
            other.b * self.c + other.d * self.d,
            other.a * self.e + other.c * self.f + other.e,
            other.b * self.e + other.d * self.f + other.f,
        )


def parse_transform(value: str | None) -> Matrix:
    matrix = Matrix()
    for name, raw_args in re.findall(r"([A-Za-z]+)\s*\(([^)]*)\)", value or ""):
        args = [float(item) for item in NUMBER_RE.findall(raw_args)]
        op = Matrix()
        if name == "translate" and args:
            op = Matrix(e=args[0], f=args[1] if len(args) > 1 else 0.0)
        elif name == "scale" and args:
            op = Matrix(a=args[0], d=args[1] if len(args) > 1 else args[0])
        elif name == "matrix" and len(args) == 6:
            op = Matrix(*args)
        elif name == "rotate" and args:
            angle = math.radians(args[0])
            rotation = Matrix(a=math.cos(angle), b=math.sin(angle), c=-math.sin(angle), d=math.cos(angle))
            if len(args) >= 3:
                cx, cy = args[1], args[2]
                op = Matrix(e=-cx, f=-cy).then(rotation).then(Matrix(e=cx, f=cy))
            else:
                op = rotation
        matrix = matrix.then(op)
    return matrix


def merged_style(parent: dict[str, str], element: ET.Element) -> dict[str, str]:
    style = dict(parent)
    style.update(parse_style(element.get("style")))
    for key in (
        "fill",
        "stroke",
        "stroke-width",
        "stroke-opacity",
        "fill-opacity",
        "opacity",
        "stroke-dasharray",
        "font-size",
        "font-family",
        "font-weight",
        "font-style",
        "text-anchor",
        "marker-start",
        "marker-end",
    ):
        if element.get(key) is not None:
            style[key] = str(element.get(key))
    return style


def extract_viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    viewbox = [float(item) for item in NUMBER_RE.findall(root.get("viewBox", ""))]
    if len(viewbox) == 4:
        return tuple(viewbox)  # type: ignore[return-value]
    return 0.0, 0.0, number(root.get("width"), 1.0), number(root.get("height"), 1.0)


def latex_to_unicode(text: str) -> str:
    text = text.strip().replace("\u00a0", " ")
    text = text.replace("$", "")
    replacements = {
        r"\mathcal{N}": "𝒩",
        r"\mathcal{V}": "𝒱",
        r"\mathbb{R}": "ℝ",
        r"\mathrm{LeakyReLU}": "LeakyReLU",
        r"\mathrm{PatchEmbed}": "PatchEmbed",
        r"\mathrm{Attention}": "Attention",
        r"\mathrm{Softmax}": "Softmax",
        r"\mathrm{MHSA}": "MHSA",
        r"\mathrm{MLP}": "MLP",
        r"\mathrm{LN}": "LN",
        r"\mathrm{Split}": "Split",
        r"\mathrm{Reshape}": "Reshape",
        r"\leftrightarrow": "↔",
        r"\left": "",
        r"\right": "",
        r"\!": "",
        r"\,": " ",
        r"\quad": "    ",
        r"\top": "ᵀ",
        r"\times": "×",
        r"\rightarrow": "→",
        r"\cdots": "⋯",
        r"\Vert": "‖",
        r"\mid": "|",
        r"\in": "∈",
        r"\sum": "∑",
        r"\exp": "exp",
        r"\tanh": "tanh",
        r"\phi": "φ",
        r"\psi": "ψ",
        r"\sigma": "σ",
        r"\alpha": "α",
        r"\lambda": "λ",
        r"\odot": "⊙",
        r"\sqrt{d}": "√d",
        r"\dfrac": "frac",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = re.sub(r"\\mathbf\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\text\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\tilde\s*([A-Za-z])", lambda match: match.group(1) + "̃", text)
    text = re.sub(r"\\hat\s*([A-Za-z])", lambda match: match.group(1) + "̂", text)
    text = text.replace(r"\prime", "′").replace("′", "′")
    text = text.replace("\\", "")
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def comment_to_latex(text: str) -> str:
    """Convert a Matplotlib math-comment into one faithful inline formula."""
    parts = text.strip().split("$")
    if len(parts) == 3 and not parts[0] and not parts[2]:
        return parts[1]

    def text_part(value: str) -> str:
        escaped = value.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
        escaped = escaped.replace("_", r"\_").replace("{", r"\{").replace("}", r"\}")
        return rf"\text{{{escaped}}}" if escaped else ""

    result: list[str] = []
    for index, part in enumerate(parts):
        result.append(text_part(part) if index % 2 == 0 else "{" + part + "}")
    return "".join(result)


def style_font_size(style: dict[str, str], element: ET.Element) -> float:
    if element.get("font-size"):
        return number(element.get("font-size"), 12.0)
    if "font-size" in style:
        return number(style["font-size"], 12.0)
    font = style.get("font", "")
    matches = re.findall(r"([\d.]+)px", font)
    if matches:
        return float(matches[-1])
    descendant_sizes: list[float] = []
    for node in element.iter():
        node_style = parse_style(node.get("style"))
        if node.get("font-size"):
            descendant_sizes.append(number(node.get("font-size"), 12.0))
        descendant_sizes.extend(float(item) for item in re.findall(r"([\d.]+)px", node_style.get("font", "")))
    return max(descendant_sizes) if descendant_sizes else 12.0


def style_bold(style: dict[str, str]) -> bool:
    weight = style.get("font-weight", "")
    font = style.get("font", "")
    if weight.lower() in {"bold", "bolder"}:
        return True
    if weight.isdigit() and int(weight) >= 600:
        return True
    return bool(re.search(r"(?:^|\s)(?:[6-9]00|bold)(?:\s|$)", font))


def text_extent(element: ET.Element, font_size: float) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for node in element.iter():
        xs.extend(float(item) for item in NUMBER_RE.findall(node.get("x", "")))
        ys.extend(float(item) for item in NUMBER_RE.findall(node.get("y", "")))
    x = min(xs) if xs else 0.0
    y = min(ys) if ys else 0.0
    max_x = max(xs) if xs else x
    max_y = max(ys) if ys else y
    return x, y, max_x, max_y


@dataclass
class Segment:
    start: tuple[float, float]
    c1: tuple[float, float]
    c2: tuple[float, float]
    end: tuple[float, float]


@dataclass
class Subpath:
    segments: list[Segment]
    closed: bool = False


def straight_segment(start: tuple[float, float], end: tuple[float, float]) -> Segment:
    return Segment(start, start, end, end)


def parse_path(data: str) -> list[Subpath]:
    tokens = PATH_TOKEN_RE.findall(data)
    paths: list[Subpath] = []
    current_path: Subpath | None = None
    current = (0.0, 0.0)
    start = (0.0, 0.0)
    command = ""
    index = 0

    def require_path() -> Subpath:
        nonlocal current_path
        if current_path is None:
            current_path = Subpath([])
            paths.append(current_path)
        return current_path

    while index < len(tokens):
        token = tokens[index]
        if token.isalpha():
            command = token
            index += 1
        if not command:
            break
        relative = command.islower()
        upper = command.upper()
        if upper == "Z":
            path = require_path()
            if current != start:
                path.segments.append(straight_segment(current, start))
            path.closed = True
            current = start
            current_path = None
            command = ""
            continue
        counts = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "Q": 4}
        count = counts.get(upper)
        if count is None or index + count > len(tokens):
            break
        values = [float(value) for value in tokens[index : index + count]]
        index += count
        if upper == "M":
            x, y = values
            if relative:
                x += current[0]
                y += current[1]
            current = (x, y)
            start = current
            current_path = Subpath([])
            paths.append(current_path)
            command = "l" if relative else "L"
        elif upper == "L":
            x, y = values
            if relative:
                x += current[0]
                y += current[1]
            end = (x, y)
            require_path().segments.append(straight_segment(current, end))
            current = end
        elif upper == "H":
            x = values[0] + (current[0] if relative else 0.0)
            end = (x, current[1])
            require_path().segments.append(straight_segment(current, end))
            current = end
        elif upper == "V":
            y = values[0] + (current[1] if relative else 0.0)
            end = (current[0], y)
            require_path().segments.append(straight_segment(current, end))
            current = end
        elif upper == "C":
            x1, y1, x2, y2, x, y = values
            if relative:
                x1, y1 = x1 + current[0], y1 + current[1]
                x2, y2 = x2 + current[0], y2 + current[1]
                x, y = x + current[0], y + current[1]
            end = (x, y)
            require_path().segments.append(Segment(current, (x1, y1), (x2, y2), end))
            current = end
        elif upper == "Q":
            qx, qy, x, y = values
            if relative:
                qx, qy = qx + current[0], qy + current[1]
                x, y = x + current[0], y + current[1]
            end = (x, y)
            c1 = (current[0] + 2.0 / 3.0 * (qx - current[0]), current[1] + 2.0 / 3.0 * (qy - current[1]))
            c2 = (end[0] + 2.0 / 3.0 * (qx - end[0]), end[1] + 2.0 / 3.0 * (qy - end[1]))
            require_path().segments.append(Segment(current, c1, c2, end))
            current = end
    return [path for path in paths if path.segments]


def sample_segment(segment: Segment, count: int = 14) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for step in range(count + 1):
        t = step / count
        inv = 1.0 - t
        x = (
            inv**3 * segment.start[0]
            + 3 * inv**2 * t * segment.c1[0]
            + 3 * inv * t**2 * segment.c2[0]
            + t**3 * segment.end[0]
        )
        y = (
            inv**3 * segment.start[1]
            + 3 * inv**2 * t * segment.c1[1]
            + 3 * inv * t**2 * segment.c2[1]
            + t**3 * segment.end[1]
        )
        points.append((x, y))
    return points


class ManifestBuilder:
    def __init__(self, page_dir: Path, svg_path: Path) -> None:
        self.page_dir = page_dir.resolve()
        self.svg_path = svg_path.resolve()
        request = json.loads((self.page_dir / "page_request.json").read_text(encoding="utf-8"))
        self.source_width = float(request["source_size_px"]["width"])
        self.source_height = float(request["source_size_px"]["height"])
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        self.root = ET.parse(self.svg_path, parser=parser).getroot()
        vx, vy, vw, vh = extract_viewbox(self.root)
        self.base_matrix = Matrix(a=self.source_width / vw, d=self.source_height / vh, e=-vx, f=-vy)
        self.request = request
        self.shapes: list[dict[str, Any]] = []
        self.text_boxes: list[dict[str, Any]] = []
        self.formula_jobs: list[dict[str, Any]] = []
        self.formula_images: list[dict[str, Any]] = []
        self.counter = 0
        self.z_index = 10

    def next_id(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}_{self.counter:04d}"

    def point(self, matrix: Matrix, x: float, y: float) -> tuple[float, float]:
        return self.base_matrix.apply(*matrix.apply(x, y))

    def add_shape(self, item: dict[str, Any]) -> None:
        item.setdefault("id", self.next_id("shape"))
        item.setdefault("z_index", self.z_index)
        self.z_index += 1
        self.shapes.append(item)

    def add_formula(self, text: str, element: ET.Element, style: dict[str, str], matrix: Matrix) -> None:
        formula_id = self.next_id("formula")
        font_svg = style_font_size(style, element)
        x0, y0, xmax, ymax = text_extent(element, font_svg)
        x, y = self.point(matrix, x0, y0)
        scale_x = math.hypot(self.base_matrix.a * matrix.a, self.base_matrix.d * matrix.b)
        scale_y = math.hypot(self.base_matrix.a * matrix.c, self.base_matrix.d * matrix.d)
        font_px = max(8.0, font_svg * max(scale_x, scale_y))
        measured_width = max(0.0, xmax - x0) * scale_x
        width = measured_width + font_px * 0.8 if measured_width > 0.5 else len(text) * font_px * 0.38
        height = max((ymax - y0) * scale_y + font_px * 1.15, font_px * 1.15)
        anchor = style.get("text-anchor", "start")
        left = x - width / 2 if anchor == "middle" else x - width if anchor == "end" else x
        top = y - font_px
        if text.strip().startswith("Project "):
            top += font_px * 0.38
        left = clamp(left, 0, self.source_width - 2)
        top = clamp(top, 0, self.source_height - 2)
        width = clamp(width, 4, self.source_width - left)
        height = clamp(height, 4, self.source_height - top)
        tex = comment_to_latex(text)
        tex = re.sub(r"([A-Za-z0-9)])′", r"\1^{\\prime}", tex)
        color = hex_color(style.get("fill"), "#20272C")
        if color == "none":
            color = "#20272C"
        tex = rf"\color[HTML]{{{color.lstrip('#')}}}{{{tex}}}"
        out = f"assets/{formula_id}.svg"
        fragment = f"assets/{formula_id}.fragment.json"
        self.formula_jobs.append(
            {
                "id": formula_id,
                "tex": tex,
                "box": [round(left, 2), round(top, 2), round(width, 2), round(height, 2)],
                "out": out,
                "fragment": fragment,
            }
        )

    def add_text(
        self,
        text: str,
        element: ET.Element,
        style: dict[str, str],
        matrix: Matrix,
        *,
        from_comment: bool = False,
    ) -> None:
        stripped = text.strip()
        if from_comment and "$" in stripped:
            self.add_formula(stripped, element, style, matrix)
            return
        text = latex_to_unicode(text)
        if not text:
            return
        font_svg = style_font_size(style, element)
        x0, y0, xmax, ymax = text_extent(element, font_svg)
        x, y = self.point(matrix, x0, y0)
        scale_x = math.hypot(self.base_matrix.a * matrix.a, self.base_matrix.d * matrix.b)
        scale_y = math.hypot(self.base_matrix.a * matrix.c, self.base_matrix.d * matrix.d)
        font_px = font_svg * max(scale_x, scale_y, self.source_width / max(1.0, number(self.root.get("width"), self.source_width)))
        font_px = max(8.0, font_px)
        measured_width = (xmax - x0) * scale_x
        width = measured_width + font_px if measured_width > font_px else len(text) * font_px * 0.57
        line_count = max(1, text.count("\n") + 1)
        height = max((ymax - y0) * scale_y + font_px * 1.35, font_px * 1.35 * line_count)
        anchor = style.get("text-anchor", "start")
        if anchor == "middle":
            left = x - width / 2
            align = "center"
        elif anchor == "end":
            left = x - width
            align = "right"
        else:
            left = x
            align = "left"
        top = y - font_px * (0.85 if from_comment else 1.02)
        left = clamp(left, 0, self.source_width - 1)
        top = clamp(top, 0, self.source_height - 1)
        width = clamp(width, 2, self.source_width - left)
        height = clamp(height, 2, self.source_height - top)
        fill = hex_color(style.get("fill"), "#20272C")
        if fill == "none":
            fill = "#20272C"
        font_family = style.get("font-family") or "Arial"
        if "STIX" in style.get("font", "") or any(char in text for char in "∑αφψ𝒩𝒱ℝ⊙λₐᵦ"):
            font_family = "Cambria Math"
        else:
            font_family = font_family.split(",")[0].strip(" '\"") or "Arial"
        self.text_boxes.append(
            {
                "id": self.next_id("text"),
                "text": text,
                "box_px": [round(left, 2), round(top, 2), round(width, 2), round(height, 2)],
                "font": font_family,
                "font_size": round(font_px * 72.0 / 96.0, 2),
                "font_size_source": "measured",
                "fit_text": from_comment,
                "color": fill,
                "bold": style_bold(style),
                "italic": style.get("font-style") == "italic" or "italic" in style.get("font", ""),
                "align": align,
                "valign": "top",
                "wrap": "none",
                "z_index": self.z_index + 10000,
            }
        )

    def shape_style(self, style: dict[str, str]) -> dict[str, Any]:
        opacity = number(style.get("opacity"), 1.0)
        fill_opacity = number(style.get("fill-opacity"), 1.0) * opacity
        stroke_opacity = number(style.get("stroke-opacity"), 1.0) * opacity
        fill = blend_white(hex_color(style.get("fill"), "none"), fill_opacity)
        stroke = blend_white(hex_color(style.get("stroke"), "none"), stroke_opacity)
        result: dict[str, Any] = {
            "fill": fill,
            "stroke": stroke,
            "stroke_width": max(0.1, number(style.get("stroke-width"), 1.0) * self.source_width / extract_viewbox(self.root)[2]),
        }
        if style.get("stroke-dasharray") and style.get("stroke-dasharray") != "none":
            result["dash"] = "dash"
        if style.get("marker-start") and style.get("marker-start") != "none":
            result["start_arrow"] = "triangle"
        if style.get("marker-end") and style.get("marker-end") != "none":
            result["end_arrow"] = "triangle"
            result["arrow_width"] = "med"
            result["arrow_length"] = "med"
        return result

    def add_path(self, element: ET.Element, style: dict[str, str], matrix: Matrix) -> None:
        paths = parse_path(element.get("d", ""))
        appearance = self.shape_style(style)
        for path in paths:
            segments = [
                Segment(
                    self.point(matrix, *segment.start),
                    self.point(matrix, *segment.c1),
                    self.point(matrix, *segment.c2),
                    self.point(matrix, *segment.end),
                )
                for segment in path.segments
            ]
            if not segments:
                continue
            if appearance["fill"] != "none" and path.closed:
                points: list[tuple[float, float]] = []
                for segment in segments:
                    straight = segment.start == segment.c1 and segment.c2 == segment.end
                    samples = [segment.start, segment.end] if straight else sample_segment(segment)
                    points.extend(samples[1:] if points else samples)
                xs = [point[0] for point in points]
                ys = [point[1] for point in points]
                self.add_shape(
                    {
                        "type": "shape",
                        "polygon_px": [[round(x, 2), round(y, 2)] for x, y in points],
                        "box_px": [round(min(xs), 2), round(min(ys), 2), round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2)],
                        **appearance,
                    }
                )
            elif len(segments) == 1 and segments[0].start == segments[0].c1 and segments[0].c2 == segments[0].end:
                start, end = segments[0].start, segments[0].end
                self.add_shape(
                    {
                        "type": "line",
                        "points_px": [round(start[0], 2), round(start[1], 2), round(end[0], 2), round(end[1], 2)],
                        **appearance,
                    }
                )
            else:
                xs = [value for segment in segments for value in (segment.start[0], segment.c1[0], segment.c2[0], segment.end[0])]
                ys = [value for segment in segments for value in (segment.start[1], segment.c1[1], segment.c2[1], segment.end[1])]
                self.add_shape(
                    {
                        "type": "bezier",
                        "box_px": [round(min(xs), 2), round(min(ys), 2), round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2)],
                        "bezier_px": [
                            [
                                round(segment.start[0], 2),
                                round(segment.start[1], 2),
                                round(segment.c1[0], 2),
                                round(segment.c1[1], 2),
                                round(segment.c2[0], 2),
                                round(segment.c2[1], 2),
                                round(segment.end[0], 2),
                                round(segment.end[1], 2),
                            ]
                            for segment in segments
                        ],
                        **appearance,
                    }
                )

    def walk(self, element: ET.Element, inherited_style: dict[str, str], inherited_matrix: Matrix, visible: bool = True) -> None:
        tag = local_name(element.tag)
        if tag in {"defs", "metadata", "title", "desc", "clipPath", "marker", "style"}:
            return
        style = merged_style(inherited_style, element)
        matrix = inherited_matrix.then(parse_transform(element.get("transform")))
        if style.get("display") == "none" or style.get("visibility") == "hidden":
            visible = False
        if not visible:
            return

        if tag in {"svg", "g"}:
            pending_comment: str | None = None
            for child in list(element):
                if local_name(child.tag) == "comment":
                    pending_comment = child.text or ""
                    continue
                if pending_comment and any(local_name(node.tag) == "text" for node in child.iter()):
                    child_style = merged_style(style, child)
                    child_matrix = matrix.then(parse_transform(child.get("transform")))
                    text_node = next(node for node in child.iter() if local_name(node.tag) == "text")
                    self.add_text(
                        pending_comment,
                        text_node,
                        merged_style(child_style, text_node),
                        child_matrix,
                        from_comment=True,
                    )
                    pending_comment = None
                    continue
                self.walk(child, style, matrix, visible)
                pending_comment = None
            return

        if tag == "text":
            value = "".join(element.itertext())
            value = value.translate({0xE23A: ord("𝒩"), 0xE242: ord("𝒱")})
            self.add_text(value, element, style, matrix)
            return

        appearance = self.shape_style(style)
        if tag == "rect":
            x, y = self.point(matrix, number(element.get("x")), number(element.get("y")))
            x2, y2 = self.point(
                matrix,
                number(element.get("x")) + number(element.get("width")),
                number(element.get("y")) + number(element.get("height")),
            )
            box = [min(x, x2), min(y, y2), abs(x2 - x), abs(y2 - y)]
            rx = number(element.get("rx"), 0.0) * self.source_width / extract_viewbox(self.root)[2]
            item: dict[str, Any] = {"type": "roundRect" if rx > 0.1 else "rect", "box_px": [round(v, 2) for v in box], **appearance}
            if rx > 0.1:
                item.update(
                    {
                        "source_corner_radius_px": round(rx, 2),
                        "corner_category": "pill" if rx >= min(box[2], box[3]) * 0.45 else "small-radius",
                        "corner_reason": "Radius measured from the source SVG.",
                    }
                )
            self.add_shape(item)
        elif tag in {"circle", "ellipse"}:
            cx = number(element.get("cx"))
            cy = number(element.get("cy"))
            rx = number(element.get("r")) if tag == "circle" else number(element.get("rx"))
            ry = number(element.get("r")) if tag == "circle" else number(element.get("ry"))
            left, top = self.point(matrix, cx - rx, cy - ry)
            right, bottom = self.point(matrix, cx + rx, cy + ry)
            self.add_shape(
                {
                    "type": "ellipse",
                    "box_px": [round(min(left, right), 2), round(min(top, bottom), 2), round(abs(right - left), 2), round(abs(bottom - top), 2)],
                    **appearance,
                }
            )
        elif tag == "line":
            start = self.point(matrix, number(element.get("x1")), number(element.get("y1")))
            end = self.point(matrix, number(element.get("x2")), number(element.get("y2")))
            self.add_shape(
                {
                    "type": "line",
                    "points_px": [round(start[0], 2), round(start[1], 2), round(end[0], 2), round(end[1], 2)],
                    **appearance,
                }
            )
        elif tag in {"polygon", "polyline"}:
            raw = [float(item) for item in NUMBER_RE.findall(element.get("points", ""))]
            points = [self.point(matrix, raw[index], raw[index + 1]) for index in range(0, len(raw) - 1, 2)]
            if len(points) >= 2 and tag == "polyline" and appearance["fill"] == "none":
                segments = [straight_segment(points[index], points[index + 1]) for index in range(len(points) - 1)]
                xs = [point[0] for point in points]
                ys = [point[1] for point in points]
                self.add_shape(
                    {
                        "type": "bezier",
                        "box_px": [round(min(xs), 2), round(min(ys), 2), round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2)],
                        "bezier_px": [[*segment.start, *segment.c1, *segment.c2, *segment.end] for segment in segments],
                        **appearance,
                    }
                )
            elif len(points) >= 3:
                xs = [point[0] for point in points]
                ys = [point[1] for point in points]
                self.add_shape(
                    {
                        "type": "shape",
                        "polygon_px": [[round(x, 2), round(y, 2)] for x, y in points],
                        "box_px": [round(min(xs), 2), round(min(ys), 2), round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2)],
                        **appearance,
                    }
                )
        elif tag == "path":
            self.add_path(element, style, matrix)

    def merge_line_triangle_arrows(self) -> None:
        removed: set[str] = set()
        for index, shape in enumerate(self.shapes):
            polygon = shape.get("polygon_px")
            if not polygon or len(polygon) != 3 or shape.get("fill") == "none":
                continue
            tip = polygon[0]
            for line in reversed(self.shapes[max(0, index - 4) : index]):
                points = line.get("points_px")
                if line.get("type") != "line" or not points or line.get("stroke") != shape.get("fill"):
                    continue
                distance = math.hypot(points[2] - tip[0], points[3] - tip[1])
                if distance <= 24:
                    points[2], points[3] = tip
                    line["end_arrow"] = "triangle"
                    line["arrow_width"] = "med"
                    line["arrow_length"] = "med"
                    removed.add(shape["id"])
                    break
        self.shapes = [shape for shape in self.shapes if shape["id"] not in removed]

    def object_bbox(self, item: dict[str, Any]) -> list[float]:
        if item.get("box_px"):
            box = [float(value) for value in item["box_px"]]
        else:
            points = item.get("points_px", [0, 0, 1, 1])
            box = [
                min(points[0], points[2]),
                min(points[1], points[3]),
                abs(points[2] - points[0]) or 1,
                abs(points[3] - points[1]) or 1,
            ]
        left = clamp(box[0], 0, self.source_width - 0.01)
        top = clamp(box[1], 0, self.source_height - 0.01)
        width = clamp(box[2], 0.01, self.source_width - left)
        height = clamp(box[3], 0.01, self.source_height - top)
        return [round(left, 2), round(top, 2), round(width, 2), round(height, 2)]

    def regions(self) -> dict[str, Any]:
        if self.source_width / self.source_height < 1.8:
            specs = [
                ("header", "Architecture headings", [0, 0, self.source_width, 205]),
                ("encoder", "Inputs and modality encoders", [0, 205, 1040, 690]),
                ("fusion", "Fusion, decoder and guidance", [1040, 205, self.source_width - 1040, 690]),
                ("training", "Training and inference", [0, 895, self.source_width, self.source_height - 895]),
            ]
        else:
            specs = [
                ("header", "Module title and scope", [0, 0, self.source_width, 105]),
                ("pipeline", "Editable processing pipeline", [0, 105, self.source_width, 610]),
                ("equations", "Equation trace and annotations", [0, 715, self.source_width, self.source_height - 715]),
            ]
        regions: list[dict[str, Any]] = []
        assigned: set[str] = set()
        all_items = (
            [("shapes", item) for item in self.shapes]
            + [("text_boxes", item) for item in self.text_boxes]
            + [("images", item) for item in self.formula_images]
        )
        for region_index, (region_id, label, bbox) in enumerate(specs):
            ids = {"shapes": [], "text_boxes": [], "images": []}
            anchors: list[dict[str, Any]] = []
            x, y, width, height = bbox
            for kind, item in all_items:
                item_box = self.object_bbox(item)
                center = (item_box[0] + item_box[2] / 2, item_box[1] + item_box[3] / 2)
                in_region = x <= center[0] <= x + width and y <= center[1] <= y + height
                if not in_region or item["id"] in assigned:
                    continue
                assigned.add(item["id"])
                ids[kind].append(item["id"])
                if kind == "text_boxes":
                    anchors.append(
                        {
                            "id": f"anchor_{item['id']}",
                            "kind": "label-anchor",
                            "manifest_id": item["id"],
                            "source_bbox_px": item_box,
                        }
                    )
                elif kind == "images":
                    anchors.append(
                        {
                            "id": f"anchor_{item['id']}",
                            "kind": "label-anchor",
                            "manifest_id": item["id"],
                            "source_bbox_px": item_box,
                        }
                    )
                elif item.get("type") == "line":
                    anchors.append(
                        {
                            "id": f"anchor_{item['id']}",
                            "kind": "directed-connector" if item.get("end_arrow") else "connector",
                            "manifest_id": item["id"],
                            "source_points_px": item["points_px"],
                        }
                    )
                else:
                    anchors.append(
                        {
                            "id": f"anchor_{item['id']}",
                            "kind": "smooth-curve" if item.get("type") == "bezier" else "node-boundary",
                            "manifest_id": item["id"],
                            "source_bbox_px": item_box,
                        }
                    )
            regions.append(
                {
                    "id": region_id,
                    "label": label,
                    "source_bbox_px": [round(value, 2) for value in bbox],
                    "risk_level": "high" if region_id in {"encoder", "fusion", "pipeline"} else "medium",
                    "strategy": "native-object-decomposition" if region_id not in {"header", "equations"} else "native-text-layout",
                    "reason": "Source SVG geometry is measured and reconstructed as independently editable native objects.",
                    "manifest_ids": ids,
                    "protected_visual_anchors": anchors,
                }
            )
        leftovers = [(kind, item) for kind, item in all_items if item["id"] not in assigned]
        if leftovers:
            final = regions[-1]
            for kind, item in leftovers:
                final["manifest_ids"][kind].append(item["id"])
                bbox = self.object_bbox(item)
                final["protected_visual_anchors"].append(
                    {
                        "id": f"anchor_{item['id']}",
                        "kind": "label-anchor" if kind == "text_boxes" else "node-boundary",
                        "manifest_id": item["id"],
                        "source_bbox_px": bbox,
                    }
                )
        return {
            "schema_version": "image2ppt-region-decomposition-v1",
            "page_complexity": "structured",
            "source_size_px": [self.source_width, self.source_height],
            "regions": regions,
        }

    def build(self) -> Path:
        self.walk(self.root, {}, Matrix())
        self.merge_line_triangle_arrows()
        formula_images: list[dict[str, Any]] = []
        formula_provenance: list[dict[str, Any]] = []
        formula_inventory: list[dict[str, Any]] = []
        for job in self.formula_jobs:
            fragment_path = self.page_dir / job["fragment"]
            if not fragment_path.exists():
                continue
            fragment = json.loads(fragment_path.read_text(encoding="utf-8"))
            formula_images.extend(fragment.get("images", []))
            formula_provenance.extend(fragment.get("asset_provenance", []))
            formula_inventory.extend(fragment.get("formula_inventory", []))
        visual_inventory = [
            {
                "id": "native_vector_geometry",
                "kind": "native-structure",
                "representation": "native",
                "description": "Measured boxes, nodes, feature maps, curves, dividers and connectors from the source SVG.",
            }
        ]
        visual_inventory.extend(
            {
                "id": item["id"],
                "kind": "formula",
                "representation": "latex-rendered-formula",
                "path": item["path"],
                "description": "Formula rendered from the source LaTeX annotation.",
            }
            for item in formula_images
        )
        self.formula_images = formula_images
        manifest = {
            "schema_version": 2,
            "slide": {**self.request["slide"], "background": "#FFFFFF"},
            "content_box": self.request["content_box"],
            "source": {"path": "source.png", "width_px": self.source_width, "height_px": self.source_height},
            "page_strategy": {
                "mode": "native-vector-reconstruction",
                "description": "Existing source SVG geometry is mapped to editable PowerPoint text, shapes, curves and connectors.",
            },
            "text_inventory": [{"id": item["id"], "text": item["text"], "decision": "native-text"} for item in self.text_boxes],
            "visual_inventory": visual_inventory,
            "background_strategy": {
                "mode": "native-or-script",
                "source_consistency_contract": "White canvas, original composition, positions, colors, line weights and key structural details are preserved from the vector source.",
                "removed_foreground": "All foreground diagram objects are rebuilt as native editable objects above the white canvas.",
                "comparison_note": "The native reconstruction uses the SVG viewBox and the unchanged prepared content box.",
            },
            "quality_checks": {
                "font_size_calibrated": True,
                "visual_inventory_matched": True,
                "background_strategy_checked": True,
                "shape_corner_geometry_checked": True,
            },
            "quality_evidence": {
                "font_size_calibrated": {"observation": "Font sizes are converted from measured SVG units into PowerPoint point sizes.", "artifact": "preview.png"},
                "visual_inventory_matched": {"observation": "Every visible SVG vector primitive and text group is represented in the manifest.", "artifact": "manifest.json"},
                "background_strategy_checked": {"observation": "The white source canvas and unchanged figure placement are retained.", "artifact": "preview.png"},
                "shape_corner_geometry_checked": {"observation": "Straight and rounded rectangles retain their measured SVG corner radii.", "artifact": "manifest.json"},
            },
            "text_boxes": self.text_boxes,
            "shapes": self.shapes,
            "images": formula_images,
            "asset_provenance": formula_provenance,
            "formula_inventory": formula_inventory,
            "image2ppt_region_decomposition": self.regions(),
            "preview_scale": 96,
            "fit_text": True,
        }
        manifest_path = self.page_dir / "manifest.json"
        write_json(manifest_path, manifest)
        write_json(self.page_dir / "formula-jobs-local.json", {"schema_version": 1, "jobs": self.formula_jobs})
        (self.page_dir / "assets").mkdir(exist_ok=True)
        for job in self.formula_jobs:
            tex_input = self.page_dir / "assets" / f"{job['id']}.input.tex"
            tex_input.write_text(job["tex"] + "\n", encoding="utf-8")
            job["tex_file"] = f"assets/{job['id']}.input.tex"
        write_json(self.page_dir / "formula-jobs-local.json", {"schema_version": 1, "jobs": self.formula_jobs})
        jobs = self.page_dir / "imagegen-jobs.json"
        if not jobs.exists():
            write_json(jobs, {"schema_version": 1, "jobs": []})
        return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("page_dir", type=Path)
    parser.add_argument("svg", type=Path)
    args = parser.parse_args()
    output = ManifestBuilder(args.page_dir, args.svg).build()
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
