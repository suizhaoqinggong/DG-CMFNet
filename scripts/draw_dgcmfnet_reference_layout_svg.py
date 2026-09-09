"""Draw the DG-CMFNet overview figure as a print-ready SVG (horizontal layout).

Layout follows the authors' reference sketch:
(a) top panel - fully horizontal left-to-right flow:
    multi-modal inputs | 4 modality-specific encoder streams (L1-L6, isometric
    blocks shrinking with resolution) with dashed level gridlines | FG-GIM
    capsules + C (concat) junctions under columns L3-L5 | CG-GFM global token
    interaction at the bottleneck -> C -> 1x1x1 conv | shared decoder row
    D0-D5 with FDFM deep-to-shallow dashed guidance above and long curved
    multi-modal skip-fusion lines below.
(b) bottom panel - training (UAHL) and inference (MC dropout) strip.

Content verified against src/models/dgcmfnet.py, configs/model.dgcmfnet_V2.toml
and src/framework/losses/uahl.py:
- encoder channels 8/16/32/64/128 + bottleneck 256 (base_ch=8), resolution x1..x1/32
- FG-GIM on stages L3/L4/L5 (channels 32/64/128), skip fusion = concat
- CG-GFM on bottleneck tokens, then concat + 1x1x1 conv into the shared decoder
- decoder pairs D0->D3, D1->D4, D2->D5 receive FDFM guidance
- UAHL: L = L_Dice + lambda_alpha * L_Focal + lambda_beta * L_Ent
"""

from __future__ import annotations

import io
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl

from dgcmfnet_figure_style import MODALITY_COLORS, MODALITY_PALES, PALETTE, SVG_FONT_STACK

W, H = 1920, 1120
WIDTH_MM = 183.0
DPI = 600
FONT = SVG_FONT_STACK
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["pdf.fonttype"] = 42
INK = PALETTE["ink"]
MUTED = PALETTE["muted"]
LINE = PALETTE["line"]
CURVE = MUTED
FDF = PALETTE["amber"]
FG = PALETTE["green"]
LOSS = PALETTE["coral"]
CG = PALETTE["purple"]

MODS = {
    "T1": {"stroke": MODALITY_COLORS["T1"], "front": MODALITY_PALES["T1"], "top": "#C9DDE8", "bar": MODALITY_COLORS["T1"]},
    "T1ce": {"stroke": MODALITY_COLORS["T1ce"], "front": MODALITY_PALES["T1ce"], "top": "#D3E1D0", "bar": MODALITY_COLORS["T1ce"]},
    "T2": {"stroke": MODALITY_COLORS["T2"], "front": MODALITY_PALES["T2"], "top": "#D9D2E6", "bar": MODALITY_COLORS["T2"]},
    "FLAIR": {"stroke": MODALITY_COLORS["FLAIR"], "front": MODALITY_PALES["FLAIR"], "top": "#EAD5C5", "bar": MODALITY_COLORS["FLAIR"]},
}
MOD_ORDER = ["T1", "T1ce", "T2", "FLAIR"]
DEC = {"stroke": "#55636F", "front": "#F0F3F5", "top": "#D7DEE3"}

STREAM_Y = [262, 386, 510, 634]
PANEL_X0, PANEL_X1, PANEL_H = 240, 920, 96
# Encoder and decoder use the same 30 px visible edge-to-edge spacing. The
# centres account for each cuboid's right-side depth, so the actual exterior
# gap rather than merely the front-face gap stays constant across all stages.
LEVELS_X = [371, 471, 564, 650, 729, 801]
BLOCK_W = [64, 58, 52, 46, 40, 34]
BLOCK_H = [56, 50, 44, 38, 32, 28]
BLOCK_D = [9, 8, 7, 6, 5, 4]
# Decoder blocks mirror L6→L1. Their variable pitch gives every primary
# inter-block arrow the same 30 px visible gap used by the encoder.
DEC_X = [1324, 1395, 1473, 1558, 1650, 1749]
DEC_W = [34, 40, 46, 52, 58, 64]
DEC_H = [28, 32, 38, 44, 50, 56]
DEC_Y = 470
# Concatenation nodes share aligned baselines; five dedicated routing lanes
# separate the reversed L1→D5 ... L5→D1 skip mapping.
SRC_C_Y = [748, 748, 748, 748, 748]
DEC_C_Y = {1: 610, 2: 610, 3: 610, 4: 610, 5: 610}

# Publication export contract. Direct SVG serialization keeps every <text>
# element editable; these keys mirror the standard Matplotlib settings so the
# repository's backend-agnostic figure preflight can audit the same guarantees.
EXPORT_CONTRACT = {
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "fontsize": 5.0,
    "dpi": DPI,
    "width_mm": WIDTH_MM,
}


def _mix(hex_color: str, factor: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    if factor >= 0:
        r, g, b = (round(c + (255 - c) * factor) for c in (r, g, b))
    else:
        r, g, b = (round(c * (1 + factor)) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


class Fig:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 20,
        fill: str = INK,
        weight: str = "normal",
        style: str = "normal",
        anchor: str = "middle",
    ) -> None:
        self.add(
            f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" font-style="{style}" text-anchor="{anchor}">{s}</text>'
        )

    def rich(
        self,
        x: float,
        y: float,
        pieces: list[tuple[str, str]],
        size: float = 21,
        fill: str = INK,
        anchor: str = "middle",
    ) -> None:
        out = []
        for txt, st in pieces:
            d = ""
            if st == "sub":
                d = f' baseline-shift="sub" font-size="{size * 0.72:.0f}"'
            elif st == "sup":
                d = f' baseline-shift="super" font-size="{size * 0.7:.0f}"'
            elif st == "i":
                d = ' font-style="italic"'
            out.append(f"<tspan{d}>{txt}</tspan>")
        self.add(
            f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}">{"".join(out)}</text>'
        )

    def iso(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        stroke: str,
        front: str,
        top: str,
        depth: float,
    ) -> None:
        x, y = cx - w / 2, cy - h / 2
        dy = depth * 0.55
        front_lo = _mix(front, -0.055)
        top_hi = _mix(top, 0.34)
        side_hi = _mix(front, -0.075)

        # A small vector-only cast shadow keeps the cuboids tactile while
        # remaining reliable in SVG, PDF and TIFF export (no filter effects).
        self.add(
            f'<rect x="{x + 2.7}" y="{y + 3.6}" width="{w + depth * 0.35}" height="{h + 1.2}" '
            'rx="2.5" fill="#1C2633" opacity="0.075"/>'
        )
        self.add(
            f'<path d="M{x},{y} L{x + depth},{y - dy} L{x + w + depth},{y - dy} L{x + w},{y} Z" '
            f'fill="{top_hi}" stroke="{stroke}" stroke-width="1.5"/>'
        )
        self.add(
            f'<path d="M{x + w},{y} L{x + w + depth},{y - dy} L{x + w + depth},{y - dy + h} '
            f'L{x + w},{y + h} Z" fill="{side_hi}" stroke="{stroke}" stroke-width="1.5"/>'
        )
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{front}" '
            f'stroke="{stroke}" stroke-width="1.8"/>'
        )
        # Broad translucent sheen gives the front face a restrained satin
        # finish without relying on renderer-sensitive SVG gradients.
        self.add(
            f'<path d="M{x + 1.4},{y + 1.4} H{x + w - 1.4} V{y + h * 0.34} '
            f'L{x + 1.4},{y + h * 0.52} Z" fill="#FFFFFF" opacity="0.27"/>'
        )
        self.add(
            f'<path d="M{x + 1.4},{y + h * 0.78} L{x + w - 1.4},{y + h * 0.66} '
            f'V{y + h - 1.4} H{x + 1.4} Z" fill="{front_lo}" opacity="0.20"/>'
        )
        # Fine highlight and base shade add material definition at print size.
        self.add(
            f'<line x1="{x + 2.2}" y1="{y + 2.2}" x2="{x + w - 2.2}" y2="{y + 2.2}" '
            'stroke="#FFFFFF" stroke-width="1.15" stroke-linecap="round" opacity="0.74"/>'
        )
        self.add(
            f'<line x1="{x + 2.2}" y1="{y + h - 1.4}" x2="{x + w - 2.2}" y2="{y + h - 1.4}" '
            f'stroke="{_mix(stroke, -0.12)}" stroke-width="0.8" stroke-linecap="round" opacity="0.22"/>'
        )

    def arrow(self, x1: float, y1: float, x2: float, y2: float, marker: str = "ab", width: float = 2.2, color: str = INK) -> None:
        size = 8.5 if marker == "ac" else 8.0
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length <= 0:
            raise ValueError("Arrow endpoints must be distinct")
        ux, uy = dx / length, dy / length
        shaft_x, shaft_y = x2 - ux * size * 0.82, y2 - uy * size * 0.82
        self.add(
            f'<line x1="{x1}" y1="{y1}" x2="{shaft_x}" y2="{shaft_y}" '
            f'stroke="{color}" stroke-width="{width}"/>'
        )
        self.arrowhead(x1, y1, x2, y2, color=color, size=size)

    def arrowhead(self, x1: float, y1: float, x2: float, y2: float, color: str = INK, size: float = 8.0) -> None:
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length <= 0:
            raise ValueError("Arrowhead direction must be non-zero")
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        bx, by = x2 - ux * size, y2 - uy * size
        half = size * 0.55
        points = f"{x2},{y2} {bx + px * half},{by + py * half} {bx - px * half},{by - py * half}"
        self.add(f'<polygon points="{points}" fill="{color}"/>')

    def c_circle(self, x: float, y: float, r: float = 15.0) -> None:
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#FFFFFF" stroke="{INK}" stroke-width="2.2"/>')
        self.text(x, y + 6, "C", 18.5, INK, weight="bold")

    def open_circle(self, x: float, y: float, color: str = FDF) -> None:
        self.add(f'<circle cx="{x}" cy="{y}" r="5" fill="#FFFFFF" stroke="{color}" stroke-width="2"/>')

    def mri_thumb(self, x: float, y: float, w: float, h: float, mod: str | None = None) -> None:
        """Dark stylised MRI slice; optional modality-specific highlight."""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#16181C"/>')
        cx, cy = x + w / 2, y + h / 2
        rx, ry = w * 0.33, h * 0.36
        self.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="none" stroke="#565B63" stroke-width="2"/>')
        self.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx * 0.82}" ry="{ry * 0.82}" fill="#9BA0A8"/>')
        self.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx * 0.34}" ry="{ry * 0.2}" fill="#7A7F88"/>')
        self.add(f'<path d="M{cx - rx * 0.5},{cy - ry * 0.35} q{rx * 0.25},{-ry * 0.18} {rx * 0.5},{-ry * 0.04}" fill="none" stroke="#7A7F88" stroke-width="1.4"/>')
        self.add(f'<path d="M{cx - rx * 0.45},{cy + ry * 0.3} q{rx * 0.3},{-ry * 0.12} {rx * 0.55},{ry * 0.02}" fill="none" stroke="#7A7F88" stroke-width="1.4"/>')
        if mod == "T1ce":
            self.add(f'<circle cx="{cx + rx * 0.28}" cy="{cy - ry * 0.05}" r="4.5" fill="#E8EAEE"/>')
        elif mod == "FLAIR":
            self.add(f'<ellipse cx="{cx + rx * 0.3}" cy="{cy - ry * 0.1}" rx="{rx * 0.3}" ry="{ry * 0.22}" fill="#C9CDD4" opacity="0.85"/>')
        elif mod == "T2":
            self.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx * 0.82}" ry="{ry * 0.82}" fill="#A7ACB4"/>')

    def mask_thumb(self, x: float, y: float, w: float, h: float, solid: bool) -> None:
        self.mri_thumb(x, y, w, h)
        cx, cy = x + w / 2, y + h / 2
        if solid:
            self.add(f'<path d="M{cx + 2},{cy - 12} q10,-2 13,7 q3,9 -6,13 q-11,3 -14,-6 q-2,-10 7,-14 Z" fill="#3FA34D" opacity="0.9"/>')
        else:
            self.add(f'<path d="M{cx + 2},{cy - 12} q10,-2 13,7 q3,9 -6,13 q-11,3 -14,-6 q-2,-10 7,-14 Z" fill="#3FA34D" fill-opacity="0.25" stroke="#3FA34D" stroke-width="2.2"/>')

    def map_thumb(self, x: float, y: float, w: float, h: float, warm: bool) -> None:
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#0A0A0A"/>')
        cx, cy = x + w / 2, y + h / 2
        pts = [(-12, -8, 2.4), (2, -14, 1.8), (10, -2, 2.8), (-4, 4, 1.6), (14, 10, 2.0), (-14, 10, 1.7), (0, 14, 2.2)]
        for dx, dy, r in pts:
            color = "#F2A93B" if warm else "#E6E9EE"
            self.add(f'<circle cx="{cx + dx}" cy="{cy + dy}" r="{r}" fill="{color}" opacity="0.95"/>')
        self.add(f'<path d="M{cx + 4},{cy - 6} q7,-1 9,5 q2,6 -4,9 q-8,2 -10,-4 q-1,-7 5,-10 Z" fill="none" stroke="{"#E4572E" if warm else "#FFFFFF"}" stroke-width="1.6"/>')

    def error_thumb(self, x: float, y: float, w: float, h: float) -> None:
        """Schematic categorical segmentation-error map."""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#0A0A0A"/>')
        cx, cy = x + w / 2, y + h / 2
        self.add(
            f'<path d="M{cx - 16},{cy + 6} q5,-16 18,-13 q13,3 10,16 q-4,13 -18,11 q-12,-2 -10,-14 Z" '
            'fill="none" stroke="#31C5D7" stroke-width="1.8"/>'
        )
        errors = [(-11, -4, "#E45756"), (-4, 7, "#E45756"), (7, -8, "#42B7C8"), (13, 3, "#42B7C8")]
        for dx, dy, color in errors:
            self.add(f'<circle cx="{cx + dx}" cy="{cy + dy}" r="3.2" fill="{color}" opacity="0.95"/>')


fig = Fig()
fig.add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')
fig.add(
    '<defs>'
    f'<marker id="ab" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
    f'<marker id="ac" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{FDF}"/></marker>'
    "</defs>"
)

# ============================ panel (a) =====================================
fig.text(40, 54, "(a) DG-CMFNet architecture", 30, INK, weight="bold", anchor="start")
fig.add(f'<line x1="40" y1="72" x2="1880" y2="72" stroke="{INK}" stroke-width="2.2"/>')

# zone titles
fig.text(120, 102, "Multi-modal inputs", 25, INK, weight="bold")
fig.text((PANEL_X0 + PANEL_X1) / 2, 102, "Modality-specific encoders ×4", 25, INK, weight="bold")
fig.text(1120, 102, "Cross-modal fusion", 25, INK, weight="bold")
fig.text(1540, 102, "Shared decoder", 25, INK, weight="bold")

# level scale
for i, lx in enumerate(LEVELS_X):
    fig.text(lx, 148, f"L{i + 1}", 21, INK, weight="bold")
fig.arrow(339, 166, 840, 166, width=2.4)
fig.text(589, 192, "spatial resolution ↓ · channels ↑", 18.5, MUTED, style="italic")

# FDFM title
fig.text(1540, 218, "FDFM: deep-to-shallow guidance", 21, FDF, weight="bold")

# -- input thumbnails + labels ----------------------------------------------
for k, (name, cy) in enumerate(zip(MOD_ORDER, STREAM_Y)):
    fig.mri_thumb(56, cy - 48, 80, 96, mod=name)
    fig.text(196, cy + 7, name, 21, INK, weight="bold", anchor="end")
    fig.arrow(212, cy, 232, cy, width=2.4)

# -- stream panels -----------------------------------------------------------
for name, cy in zip(MOD_ORDER, STREAM_Y):
    m = MODS[name]
    fig.add(
        f'<rect x="{PANEL_X0}" y="{cy - PANEL_H / 2}" width="{PANEL_X1 - PANEL_X0}" height="{PANEL_H}" rx="14" '
        f'fill="{m["stroke"]}" fill-opacity="0.055" stroke="{LINE}" stroke-width="1.5"/>'
    )

# -- dashed level gridlines ---------------------------------------------------
for lx in LEVELS_X:
    fig.add(f'<line x1="{lx}" y1="208" x2="{lx}" y2="696" stroke="{LINE}" stroke-width="1.2" stroke-dasharray="5 6"/>')

# -- modality bars at stream entrances ---------------------------------------
for name, cy in zip(MOD_ORDER, STREAM_Y):
    fig.add(f'<rect x="246" y="{cy - 32}" width="7" height="64" rx="3.5" fill="{MODS[name]["bar"]}"/>')

# -- encoder blocks -----------------------------------------------------------
for name, cy in zip(MOD_ORDER, STREAM_Y):
    m = MODS[name]
    for i, lx in enumerate(LEVELS_X):
        fig.iso(lx, cy, BLOCK_W[i], BLOCK_H[i], m["stroke"], m["front"], m["top"], BLOCK_D[i])

# -- column connectors, FG-GIM pills, C junctions -----------------------------
for i in range(5):
    lx = LEVELS_X[i]
    fig.add(
        f'<line x1="{lx}" y1="682" x2="{lx}" y2="{SRC_C_Y[i] - 15}" '
        f'stroke="{INK}" stroke-width="1.8"/>'
    )
for i in (2, 3, 4):
    lx = LEVELS_X[i]
    fig.add(
        f'<rect x="{lx - 35}" y="685" width="70" height="42" rx="18" fill="#FFFFFF" '
        f'stroke="{FG}" stroke-width="2.6"/>'
    )
    fig.text(lx, 712, "FG-GIM", 17.5, FG, weight="bold")
for i in range(5):
    fig.c_circle(LEVELS_X[i], SRC_C_Y[i])

# -- multi-modal skip fusion lines --------------------------------------------
# L1->D5, L2->D4, L3->D3, L4->D2, L5->D1. Each route consists only of
# vertical and horizontal segments, producing two crisp 90-degree turns.
pairs = [(0, 5), (1, 4), (2, 3), (3, 2), (4, 1)]
route_y = [858, 836, 814, 792, 770]
for i, (src, dst) in enumerate(pairs):
    x0 = LEVELS_X[src]
    x1 = DEC_X[dst]
    y0 = SRC_C_Y[src] + 15
    y1 = DEC_C_Y[dst] + 15
    fig.add(
        f'<path d="M{x0},{y0} V{route_y[i]} H{x1} V{y1}" fill="none" stroke="{CURVE}" '
        'stroke-width="1.7" stroke-linejoin="miter"/>'
    )
fig.text(1060, 672, "Multi-modal skip fusion", 20, INK, weight="bold")

# -- CG-GFM bottleneck fusion --------------------------------------------------
fig.add(f'<rect x="950" y="340" width="160" height="280" rx="26" fill="{PALETTE["purple_pale"]}" stroke="{CG}" stroke-width="2.6"/>')
fig.text(1030, 462, "CG-GFM", 27, CG, weight="bold")
fig.text(1030, 494, "global token", 19, CG)
fig.text(1030, 518, "interaction", 19, CG)

for name, cy in zip(MOD_ORDER, STREAM_Y):
    fig.arrow(828, cy, 944, cy, width=2.2)
    # small refined bottleneck block per modality
    m = MODS[name]
    fig.iso(1140, cy, 26, 20, m["stroke"], m["front"], m["top"], 4)
    fig.arrow(1114, cy, 1123, cy, width=2.0)
    fig.add(f'<line x1="1155" y1="{cy}" x2="1166" y2="480" stroke="{INK}" stroke-width="1.8"/>')
fig.c_circle(1180, 480)

fig.add(f'<rect x="1205" y="452" width="84" height="56" rx="8" fill="#FFFFFF" stroke="{INK}" stroke-width="2.2"/>')
fig.text(1247, 486, "1×1×1", 18.5, INK)
fig.text(1247, 504, "Conv", 18.5, INK)

# -- shared decoder row --------------------------------------------------------
for i, dx in enumerate(DEC_X):
    fig.iso(dx, DEC_Y, DEC_W[i], DEC_H[i], DEC["stroke"], DEC["front"], DEC["top"], 4 + i)
for i in range(5):
    x0 = DEC_X[i] + DEC_W[i] / 2 + 4 + i
    x1 = DEC_X[i + 1] - DEC_W[i + 1] / 2 - 2
    fig.arrow(x0, DEC_Y, x1, DEC_Y, width=2.2)
for i, dx in enumerate(DEC_X):
    fig.text(dx, 402, f"D{i}", 20, INK, weight="bold")

# conv -> D0 arrow (conv box right edge 1289, D0 left edge 1307)
fig.arrow(1289, 480, 1305, 480, width=2.2)

# -- FDFM elbows ---------------------------------------------------------------
elbows = [(0, 3, 246), (1, 4, 280), (2, 5, 314)]
for deep, shallow, hy in elbows:
    xd, xs = DEC_X[deep], DEC_X[shallow]
    source_top = DEC_Y - DEC_H[deep] / 2
    target_top = DEC_Y - DEC_H[shallow] / 2
    fig.add(
        f'<path d="M{xd},{source_top} V{hy} H{xs} V{target_top}" fill="none" '
        f'stroke="{FDF}" stroke-width="2.2" stroke-dasharray="8 5" '
        'stroke-linejoin="miter" marker-end="url(#ac)"/>'
    )
    fig.open_circle(xd, source_top)

# -- prediction -----------------------------------------------------------------
fig.arrow(DEC_X[5] + DEC_W[5] / 2 + 9, DEC_Y, 1800, DEC_Y, width=2.2)
fig.mask_thumb(1802, 429, 70, 82, solid=True)
fig.text(1870, 420, "Prediction", 18, INK, weight="bold", anchor="end")

# ============================ panel (b) ======================================
fig.add(f'<rect x="40" y="900" width="1840" height="185" rx="18" fill="#F7F8FA" stroke="{LINE}" stroke-width="2"/>')
fig.text(66, 944, "(b) Training and inference", 26, INK, weight="bold", anchor="start")
fig.add(f'<line x1="1010" y1="922" x2="1010" y2="1062" stroke="{LINE}" stroke-width="2"/>')

# training half
fig.text(84, 1002, "Training", 22, INK, weight="bold", anchor="start")
fig.mask_thumb(170, 958, 84, 96, solid=False)
fig.text(212, 1074, "prediction", 18.5, MUTED)
fig.text(286, 1014, "+", 32, INK, weight="bold")
fig.mask_thumb(320, 958, 84, 96, solid=True)
fig.text(362, 1074, "ground truth", 18.5, MUTED)
fig.arrow(418, 1006, 468, 1006, width=2.4)
fig.add(f'<rect x="480" y="930" width="470" height="128" rx="14" fill="{PALETTE["coral_pale"]}" stroke="{LOSS}" stroke-width="2.2" stroke-dasharray="9 6"/>')
fig.text(715, 972, "Uncertainty-aware hybrid loss", 21, LOSS, weight="bold")
fig.text(715, 1018, "L = L_Dice + λₐ L_Focal + λᵦ L_Ent", 21, INK, style="italic")

# inference half: one stochastic model output branches into two explicit
# solution groups. Tumor localization makes the segmentation and residual
# error visible, while prediction confidence separates data-driven
# (aleatoric) from model-driven (epistemic) uncertainty.
fig.text(1034, 1002, "Inference", 22, INK, weight="bold", anchor="start")
fig.add(f'<rect x="1132" y="946" width="154" height="114" rx="12" fill="#FFFFFF" stroke="{INK}" stroke-width="2.2"/>')
fig.text(1209, 996, "DG-CMFNet", 20, INK, weight="bold")
fig.text(1209, 1026, "MC dropout ×T", 18.5, MUTED)

# Primary outcome: accurate tumor localization.
fig.add(f'<rect x="1332" y="925" width="250" height="145" rx="16" fill="{PALETTE["amber_pale"]}" stroke="{MODALITY_COLORS["FLAIR"]}" stroke-width="2.2"/>')
fig.text(1395, 950, "Prediction", 18.5, INK, weight="bold")
fig.text(1519, 950, "Error map†", 18.5, INK, weight="bold")
fig.mask_thumb(1362, 958, 66, 78, solid=True)
fig.error_thumb(1486, 958, 66, 78)
fig.text(1457, 1060, "Tumor localization", 18.5, MODALITY_COLORS["FLAIR"], weight="bold")

# Reliability outcome: decomposed prediction confidence.
fig.add(f'<rect x="1600" y="925" width="270" height="145" rx="16" fill="{PALETTE["green_pale"]}" stroke="{MODALITY_COLORS["T1ce"]}" stroke-width="2.2"/>')
fig.text(1667, 950, "Aleatoric", 18.5, INK, weight="bold")
fig.text(1803, 950, "Epistemic", 18.5, INK, weight="bold")
fig.map_thumb(1634, 958, 66, 78, warm=True)
fig.map_thumb(1770, 958, 66, 78, warm=False)
fig.text(1735, 1060, "Prediction confidence", 18.5, MODALITY_COLORS["T1ce"], weight="bold")

# Shared inference output branches into the two solution groups.
fig.add(f'<line x1="1288" y1="1003" x2="1314" y2="1003" stroke="{INK}" stroke-width="2.2"/>')
fig.add(f'<circle cx="1314" cy="1003" r="4.5" fill="{INK}"/>')
fig.arrow(1314, 1003, 1328, 1003, width=2.2)
fig.add('<path d="M1314,1003 V908 H1588 V1003 H1586" fill="none" stroke="#5A5F66" stroke-width="1.7"/>')
fig.arrowhead(1586, 1003, 1594, 1003, color="#5A5F66", size=8.0)

fig.text(1870, 885, "C = concatenation", 18.5, MUTED, anchor="end", style="italic")

# decoder-side C junctions (drawn after curves so circles sit on top)
for dst in range(1, 6):
    target_y = DEC_Y + DEC_H[dst] / 2 + 2
    fig.arrow(
        DEC_X[dst],
        DEC_C_Y[dst] - 15,
        DEC_X[dst],
        target_y,
        width=1.8,
    )
for dst in range(1, 6):
    fig.c_circle(DEC_X[dst], DEC_C_Y[dst])

svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
    f'viewBox="0 0 {W} {H}">' + "".join(fig.parts) + "</svg>"
)
ET.fromstring(svg)

out = Path(__file__).resolve().parents[1] / "Paper" / "figures" / "dgcmfnet_unified_v1" / "00_architecture.svg"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(svg, encoding="utf-8")
print(f"wrote {out} ({len(svg)} bytes)")


def export_companions(svg_text: str, svg_path: Path) -> None:
    """Export a Python-rendered preview, physical-size PDF and 600-dpi TIFF."""
    import fitz
    from PIL import Image

    svg_doc = fitz.open(stream=svg_text.encode("utf-8"), filetype="svg")

    preview = svg_doc[0].get_pixmap(matrix=fitz.Matrix(1.0, 1.0), alpha=False)
    preview_path = svg_path.with_suffix(".png")
    preview.save(preview_path)

    width_mm = EXPORT_CONTRACT["width_mm"]
    raster_dpi = EXPORT_CONTRACT["dpi"]
    width_pt = width_mm / 25.4 * 72.0
    height_pt = width_pt * H / W
    source_pdf = fitz.open("pdf", svg_doc.convert_to_pdf())
    pdf_doc = fitz.open()
    page = pdf_doc.new_page(width=width_pt, height=height_pt)
    page.show_pdf_page(page.rect, source_pdf, 0)
    pdf_path = svg_path.with_suffix(".pdf")
    pdf_doc.save(pdf_path)
    pdf_doc.close()
    source_pdf.close()

    scale_600 = (width_mm / 25.4 * raster_dpi) / W
    print_pix = svg_doc[0].get_pixmap(matrix=fitz.Matrix(scale_600, scale_600), alpha=False)
    with Image.open(io.BytesIO(print_pix.tobytes("png"))) as image:
        tiff_path = svg_path.with_suffix(".tiff")
        image.convert("RGB").save(tiff_path, dpi=(raster_dpi, raster_dpi), compression="tiff_lzw")

    svg_doc.close()
    print(f"wrote {preview_path}")
    print(f"wrote {pdf_path}")
    print(f"wrote {tiff_path}")


export_companions(svg, out)
