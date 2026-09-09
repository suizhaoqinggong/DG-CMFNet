"""Draw the DG-CMFNet overview architecture as a print-ready SVG.

Style follows conventions common in Medical Image Analysis (Elsevier) papers:
full-width U-shaped data flow, isometric feature-map blocks sized by
resolution/channels, pastel fills with darker strokes colour-coded per
operation, fixed modality colours, dashed guidance paths, an in-figure
legend, and training/inference details kept in a footnote.

Geometry/content follow Paper/architecture_figure_spec.md, which was checked
against src/models/dgcmfnet.py and configs/model.dgcmfnet_V2.toml:
- 4 modality-specific encoders (base_ch=8: 8/16/32/64/128, bottleneck 256)
- FG-GIM on encoder stages l3/l4/l5 (channels 32/64/128)
- CG-GFM on the bottleneck, then concat + 1x1x1 conv
- shared 6-stage decoder with concat skip fusion
- FDFM frequency guidance on deep->shallow decoder pairs (D6->D3, D5->D2, D4->D1)
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

W, H = 1920, 1200

# ---------------------------------------------------------------------------
# Palette (colour-blind-safe, print-safe; from Paper/architecture_figure_spec.md)
# ---------------------------------------------------------------------------
ENC_FILL, ENC_STROKE = "#D9E6F5", "#4C72B0"
DEC_FILL, DEC_STROKE = "#DDEFDB", "#55A868"
FGG_FILL, FGG_STROKE = "#F6DBDC", "#C44E52"
CGF_FILL, CGF_STROKE = "#E6DFF2", "#8172B3"
FDF_FILL, FDF_STROKE = "#DCF0F5", "#3E93B4"
BAND_FILL, BAND_STROKE = "#F7F7F7", "#B8B8B8"
INK = "#333333"
MUTED = "#777777"

MODALITIES = [
    ("T1", "#B8B8B8", "#8F8F8F"),
    ("T1ce", "#F0C96A", "#C1942E"),
    ("T2", "#9BBED9", "#5F8AB5"),
    ("FLAIR", "#D9A0C0", "#B06A92"),
]

FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
ROWS = [200, 340, 480, 620, 760, 900]  # y centres of the 6 hierarchy levels
ENC_CX = [440, 600, 760, 920]  # x centres of the 4 encoder columns
ENC_W = [124, 114, 104, 94, 84, 76]  # block front widths per level (resolution)
ENC_CH = [8, 16, 32, 64, 128, 256]
ENC_RES = ["×1", "×1/2", "×1/4", "×1/8", "×1/16", "×1/32"]
DEPTH_BY_CH = {8: 6, 16: 8, 32: 10, 64: 12, 128: 14, 256: 17}

BAND_X0, BAND_X1 = 336, 1004
BAND_H = 106
BLOCK_H = 86
ISO_DY = 6  # vertical offset of the isometric top face

DEC_CX = 1370
DEC_W = {"F0": 90, "F1": 100, "F2": 112, "F3": 126, "F4": 142, "F5": 160}
DEC_CH = {"F0": 256, "F1": 128, "F2": 64, "F3": 32, "F4": 16, "F5": 8}
DEC_RES = {"F0": "×1/32", "F1": "×1/16", "F2": "×1/8", "F3": "×1/4", "F4": "×1/2", "F5": "×1"}
DEC_ROW = {"F0": 5, "F1": 4, "F2": 3, "F3": 2, "F4": 1, "F5": 0}  # index into ROWS


def _shade(hex_color: str, factor: float) -> str:
    """Lighten (factor > 0) or darken (factor < 0) a hex colour."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    if factor >= 0:
        r, g, b = (round(c + (255 - c) * factor) for c in (r, g, b))
    else:
        r, g, b = (round(c * (1 + factor)) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


class Figure:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    # -- primitives --------------------------------------------------------
    def iso_block(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        fill: str,
        stroke: str,
        depth: float,
        rx: float = 3.0,
    ) -> None:
        x, y = cx - w / 2, cy - h / 2
        dx, dy = depth, ISO_DY * depth / 10.0
        top = f"M{x},{y} L{x + dx},{y - dy} L{x + w + dx},{y - dy} L{x + w},{y} Z"
        side = f"M{x + w},{y} L{x + w + dx},{y - dy} L{x + w + dx},{y - dy + h} L{x + w},{y + h} Z"
        self.add(
            f'<path d="{top}" fill="{_shade(fill, 0.18)}" stroke="{stroke}" stroke-width="1.4"/>'
        )
        self.add(
            f'<path d="{side}" fill="{_shade(fill, -0.14)}" stroke="{stroke}" stroke-width="1.4"/>'
        )
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>'
        )

    def band(
        self,
        cy: float,
        fill: str,
        stroke: str,
        fill_opacity: float,
        stroke_width: float = 2.0,
    ) -> None:
        self.add(
            f'<rect x="{BAND_X0}" y="{cy - BAND_H / 2}" width="{BAND_X1 - BAND_X0}" '
            f'height="{BAND_H}" rx="26" fill="{fill}" fill-opacity="{fill_opacity}" '
            f'stroke="{stroke}" stroke-width="{stroke_width}"/>'
        )

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = INK,
        width: float = 2.0,
        marker: str = "ab",
        dash: str | None = None,
    ) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{width}"{d} marker-end="url(#{marker})"/>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = INK,
        width: float = 2.0,
        dash: str | None = None,
    ) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{d}/>')

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 17,
        fill: str = INK,
        weight: str = "normal",
        style: str = "normal",
        anchor: str = "middle",
        halo: bool = False,
        spacing: str | None = None,
    ) -> None:
        extra = ""
        if halo:
            extra = ' paint-order="stroke" stroke="#FFFFFF" stroke-width="5" stroke-linejoin="round"'
        if spacing:
            extra += f' letter-spacing="{spacing}"'
        self.add(
            f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" font-style="{style}" text-anchor="{anchor}"{extra}>{content}</text>'
        )

    def rich(
        self,
        x: float,
        y: float,
        pieces: list[tuple[str, str]],
        size: float = 19,
        fill: str = "#1F6E86",
        anchor: str = "start",
    ) -> None:
        """pieces: list of (text, style) with style in {'', 'i', 'sub', 'sup'}."""
        out: list[str] = []
        dy = 0.0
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

    def capsule_label(self, x: float, cy: float, label: str, color: str) -> None:
        self.add(
            f'<text x="{x}" y="{cy}" font-family="{FONT}" font-size="23" font-weight="bold" '
            f'fill="{color}" text-anchor="middle" transform="rotate(-90 {x} {cy})">{label}</text>'
        )

    def concat_sq(self, x: float, cy: float, size: float = 8.0) -> None:
        self.add(
            f'<rect x="{x - size / 2}" y="{cy - size / 2}" width="{size}" height="{size}" '
            f'fill="{INK}"/>'
        )

    def open_circle(self, x: float, y: float, color: str = FDF_STROKE) -> None:
        self.add(f'<circle cx="{x}" cy="{y}" r="4.2" fill="#FFFFFF" stroke="{color}" stroke-width="2"/>')

    def graph_glyph(self, cx: float, cy: float) -> None:
        pts = [(cx - 16, cy - 13), (cx + 16, cy - 13), (cx - 16, cy + 13), (cx + 16, cy + 13)]
        for i in range(4):
            for j in range(i + 1, 4):
                self.line(pts[i][0], pts[i][1], pts[j][0], pts[j][1], "#AAAAAA", 1.2)
        for (px, py), (_, _, dark) in zip(pts, MODALITIES):
            self.add(f'<circle cx="{px}" cy="{py}" r="5.5" fill="{dark}"/>')

    def brain_slice(self, cx: float, cy: float, rx: float, ry: float, detail: bool) -> None:
        self.add(
            f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="#F4F4F4" stroke="#9A9A9A" stroke-width="1.4"/>'
        )
        if detail:
            self.add(
                f'<path d="M{cx - rx * 0.7},{cy - ry * 0.35} q{rx * 0.35},{-ry * 0.25} {rx * 0.7},{-ry * 0.05}" '
                f'fill="none" stroke="#B5B5B5" stroke-width="1.3"/>'
            )
            self.add(
                f'<path d="M{cx - rx * 0.65},{cy + ry * 0.1} q{rx * 0.4},{-ry * 0.15} {rx * 0.75},{ry * 0.05}" '
                f'fill="none" stroke="#B5B5B5" stroke-width="1.3"/>'
            )
            self.add(
                f'<path d="M{cx - rx * 0.5},{cy + ry * 0.45} q{rx * 0.35},{-ry * 0.1} {rx * 0.6},{ry * 0.05}" '
                f'fill="none" stroke="#C4C4C4" stroke-width="1.2"/>'
            )
            self.add(
                f'<path d="M{cx - rx * 0.12},{cy - ry * 0.12} q{rx * 0.16},{-ry * 0.16} {rx * 0.34},{-ry * 0.06} '
                f'q{rx * 0.12},{ry * 0.1} {-rx * 0.02},{ry * 0.2} q{-rx * 0.18},{ry * 0.08} {-rx * 0.3},{-ry * 0.04} Z" '
                f'fill="#E8E8E8" stroke="#ADADAD" stroke-width="1"/>'
            )

    def seg_slice(self, x: float, y: float, w: float, h: float) -> None:
        """Stylised axial slice with BraTS sub-region colours."""
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#FFFFFF" '
            f'stroke="#8F8F8F" stroke-width="2"/>'
        )
        cx, cy = x + w / 2, y + h / 2
        rx, ry = w * 0.36, h * 0.38
        self.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="#EFEFEF" stroke="#9A9A9A" stroke-width="1.3"/>')
        # nested tumour regions: WT (outer) > ED > ET (core)
        self.add(f'<ellipse cx="{cx + rx * 0.18}" cy="{cy - ry * 0.05}" rx="{rx * 0.52}" ry="{ry * 0.5}" fill="#9DB8E8" opacity="0.95"/>')
        self.add(f'<ellipse cx="{cx + rx * 0.2}" cy="{cy - ry * 0.02}" rx="{rx * 0.36}" ry="{ry * 0.35}" fill="#C7D96B"/>')
        self.add(f'<ellipse cx="{cx + rx * 0.22}" cy="{cy}" rx="{rx * 0.18}" ry="{ry * 0.18}" fill="#F2D24B"/>')


# ---------------------------------------------------------------------------
# Build the figure
# ---------------------------------------------------------------------------
fig = Figure()

# header -------------------------------------------------------------------
fig.add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>')

defs = ['<defs>']
arrow_colors = {"ab": INK, "ac": FDF_STROKE}
for name, _, dark in zip(["at0", "at1", "at2", "at3"], MODALITIES, [m[2] for m in MODALITIES]):
    arrow_colors[name] = dark
for mid, color in arrow_colors.items():
    defs.append(
        f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="6.5" '
        f'markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>'
    )
defs.append("</defs>")
fig.add("".join(defs))

# -- inputs ----------------------------------------------------------------
fig.text(120, 30, "Multi-modal MRI", 19, "#444444", weight="bold")
deck = [(56 + 12 * i, 40 + 12 * i) for i in range(4)]  # back -> front
for i, (sx, sy) in enumerate(deck[:-1]):
    name, color, _ = MODALITIES[i]
    fig.add(
        f'<rect x="{sx}" y="{sy}" width="92" height="112" rx="5" fill="#FFFFFF" '
        f'stroke="{color}" stroke-width="2.2"/>'
    )
    fig.brain_slice(sx + 46, sy + 56, 30, 40, detail=False)
fx, fy = deck[-1]
fig.add(
    f'<rect x="{fx}" y="{fy}" width="92" height="112" rx="5" fill="#FFFFFF" '
    f'stroke="{MODALITIES[3][1]}" stroke-width="2.6"/>'
)
fig.brain_slice(fx + 46, fy + 56, 32, 42, detail=True)
fig.add(
    f'<ellipse cx="{fx + 56}" cy="{fy + 46}" rx="7" ry="8" fill="#FDF6F9" stroke="{MODALITIES[3][2]}" stroke-width="1.2"/>'
)

# modality bus: one trunk from the deck, colour-coded drops into each encoder
fig.line(184, 132, 922, 132, INK, 2.0)
for k, (cx, (name, color, dark)) in enumerate(zip(ENC_CX, MODALITIES)):
    fig.text(cx, 124, name, 18, dark, weight="bold")
    fig.add(f'<circle cx="{cx}" cy="132" r="4" fill="{dark}"/>')
    fig.add(f'<line x1="{cx}" y1="132" x2="{cx}" y2="{ROWS[0] - 43 - 4}" stroke="{dark}" stroke-width="2.4" marker-end="url(#at{k})"/>')

# -- encoder columns -------------------------------------------------------
fig.text(680, 82, "Modality-specific Encoders ×4", 26, "#2F2F2F", weight="bold")
fig.text(1370, 82, "Shared Decoder", 26, "#2F2F2F", weight="bold")

# bands are drawn first so the feature blocks stay on top of the tint
# levels 1-2: plain skip fusion (concat); levels 3-5: FG-GIM; bottleneck: CG-GFM
for r in (0, 1):
    fig.band(ROWS[r], BAND_FILL, BAND_STROKE, 0.9, 1.4)
for r, tag in ((2, "ℓ3"), (3, "ℓ4"), (4, "ℓ5")):
    fig.band(ROWS[r], FGG_FILL, FGG_STROKE, 0.68, 2.2)
fig.band(ROWS[5], CGF_FILL, CGF_STROKE, 0.68, 2.2)

for r, cy in enumerate(ROWS):
    for c, cx in enumerate(ENC_CX):
        detailed = c == 0
        fig.iso_block(cx, cy, ENC_W[r], BLOCK_H, ENC_FILL, ENC_STROKE, DEPTH_BY_CH[ENC_CH[r]])
        if detailed:
            fig.text(cx, cy - 8, str(ENC_CH[r]), 24, "#2B2B2B", weight="bold")
            if r == 0:
                fig.text(cx, cy + 20, "DoubleConv", 15, "#5A6B80")
                fig.text(cx, cy + 36, ENC_RES[r], 14, MUTED, style="italic")
            else:
                fig.text(cx, cy + 24, ENC_RES[r], 14, MUTED, style="italic")
        else:
            fig.text(cx, cy + 4, str(ENC_CH[r]), 22, "#3D3D3D", weight="bold")
    if r < 5:
        for cx in ENC_CX:
            fig.arrow(cx, cy + BLOCK_H / 2, cx, ROWS[r + 1] - BLOCK_H / 2 - ISO_DY, INK, 2.0)
        if r == 0:
            fig.text(452, (ROWS[0] + ROWS[1]) / 2 + 5, "MaxPool 2×2×2", 15, MUTED, anchor="start", style="italic")

# band labels and cross-modal graph glyphs sit above the blocks
for r, tag in ((2, "ℓ3"), (3, "ℓ4"), (4, "ℓ5")):
    fig.capsule_label(BAND_X0 + 20, ROWS[r], f"FG-GIM {tag}", FGG_STROKE)
    fig.graph_glyph(680, ROWS[r])
fig.capsule_label(BAND_X0 + 20, ROWS[5], "CG-GFM", CGF_STROKE)

# dropout note under the first-column bottleneck
fig.text(440, ROWS[5] + BLOCK_H / 2 + 22, "Dropout3d p=0.2 (MC)", 15, MUTED, style="italic")

fig.rich(
    680,
    ROWS[2] + BAND_H / 2 + 20,
    [
        ("residual: ", "i"),
        ("X", "i"),
        ("out", "sub"),
        (" = X + ψ(Z)", "i"),
    ],
    size=16,
    fill="#6F6F6F",
    anchor="middle",
)
fig.text(680, ROWS[5] + BAND_H / 2 + 22, "patch-token transformer ×2", 15, MUTED, style="italic")

# -- skip fusion lines into the shared decoder ------------------------------
dec_left = {k: DEC_CX - DEC_W[k] / 2 for k in DEC_W}
fig.text(1042, ROWS[0] - 12, "concat", 16, MUTED, anchor="start", style="italic")
for r in range(5):
    key = f"F{5 - r}"
    fig.line(BAND_X1, ROWS[r], dec_left[key] - 2, ROWS[r], INK, 2.0)
    fig.concat_sq(1022, ROWS[r])
    fig.add(
        f'<line x1="{BAND_X1}" y1="{ROWS[r]}" x2="{dec_left[key] - 2}" y2="{ROWS[r]}" stroke="{INK}" '
        f'stroke-width="2" marker-end="url(#ab)"/>'
    )

# -- bottleneck: CG-GFM -> concat -> 1x1x1 conv -> decoder ------------------
fig.line(BAND_X1, ROWS[5], 1030, ROWS[5], INK, 2.0)
fig.concat_sq(1040, ROWS[5], 9.0)
fig.line(1050, ROWS[5], 1082, ROWS[5], INK, 2.0)
fig.add(
    f'<path d="M1082,{ROWS[5] - 22} L1192,{ROWS[5] - 22} L1170,{ROWS[5] + 22} L1104,{ROWS[5] + 22} Z" '
    f'fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>'
)
fig.text(1137, ROWS[5] + 5, "1×1×1 Conv", 16, "#2B2B2B")
fig.add(
    f'<line x1="1192" y1="{ROWS[5]}" x2="{dec_left["F0"] - 2}" y2="{ROWS[5]}" stroke="{INK}" '
    f'stroke-width="2" marker-end="url(#ab)"/>'
)

# -- shared decoder ---------------------------------------------------------
for key, r in DEC_ROW.items():
    cy = ROWS[r]
    fig.iso_block(DEC_CX, cy, DEC_W[key], BLOCK_H, DEC_FILL, DEC_STROKE, DEPTH_BY_CH[DEC_CH[key]])
    fig.text(DEC_CX, cy - 6, str(DEC_CH[key]), 24, "#2B2B2B", weight="bold")
    fig.text(DEC_CX, cy + 22, f"D{r + 1} · {DEC_RES[key]}", 14, MUTED, style="italic")
for r in range(5, 0, -1):
    fig.arrow(DEC_CX, ROWS[r] - BLOCK_H / 2, DEC_CX, ROWS[r - 1] + BLOCK_H / 2 + ISO_DY, INK, 2.0)
fig.text(1396, (ROWS[5] + ROWS[4]) / 2 + 6, "Up", 17, "#3E6B41", anchor="start", weight="bold")

# -- FDFM arcs (deep -> shallow decoder stages) ------------------------------
arc_defs = [
    ("F0", "F3", 1490),
    ("F1", "F4", 1548),
    ("F2", "F5", 1606),
]
for deep, shallow, bulge in arc_defs:
    x1 = DEC_CX + DEC_W[deep] / 2 + 2
    y1 = ROWS[DEC_ROW[deep]] - 20
    x2 = DEC_CX + DEC_W[shallow] / 2 + 2
    y2 = ROWS[DEC_ROW[shallow]] - 20
    # stop short of the shallow endpoint so the arrowhead reads as direction
    xe = x2 - 11 if x2 > bulge else x2 + 11
    fig.add(
        f'<path d="M{x1},{y1} C{bulge},{y1} {bulge},{y2} {xe},{y2}" fill="none" '
        f'stroke="{FDF_STROKE}" stroke-width="2.2" stroke-dasharray="8 5" marker-end="url(#ac)"/>'
    )
    fig.open_circle(x1, y1)
    fig.open_circle(x2, y2)
    mx = (x1 + 3 * bulge + 3 * bulge + x2) / 8
    my = (y1 + y2) / 2
    fig.add(
        f'<rect x="{mx - 40}" y="{my - 16}" width="80" height="32" rx="16" fill="{FDF_FILL}" '
        f'stroke="{FDF_STROKE}" stroke-width="1.8"/>'
    )
    fig.text(mx, my + 5, "FDFM", 15, "#1F6E86", weight="bold")

fig.rich(
    1370,
    1006,
    [
        ("F", "i"),
        ("s", "sub"),
        (" = F", "i"),
        ("s", "sub"),
        ("low", "sup"),
        (" + (F", "i"),
        ("s", "sub"),
        (" − F", "i"),
        ("s", "sub"),
        ("low", "sup"),
        (") ⊙ tanh(Conv(F", "i"),
        ("d", "sub"),
        ("low", "sup"),
        ("))", ""),
    ],
    size=19,
    fill="#2A7A92",
    anchor="middle",
)
fig.text(1370, 1032, "applied to decoder pairs (D6→D3), (D5→D2), (D4→D1)", 15, MUTED, style="italic")

# -- output head ------------------------------------------------------------
oy = ROWS[0]
fig.line(DEC_CX + DEC_W["F5"] / 2, oy, 1488, oy, INK, 2.0)
fig.add(
    f'<rect x="1488" y="{oy - 30}" width="122" height="60" rx="6" fill="#FFFFFF" stroke="{INK}" stroke-width="1.8"/>'
)
fig.text(1549, oy - 4, "1×1×1 Conv", 16, "#2B2B2B")
fig.text(1549, oy + 18, "Softmax", 15, MUTED)
fig.add(
    f'<line x1="1610" y1="{oy}" x2="1626" y2="{oy}" stroke="{INK}" stroke-width="2" marker-end="url(#ab)"/>'
)
fig.seg_slice(1632, oy - 66, 124, 132)
fig.text(1694, oy + 86, "Segmentation", 16, "#444444", weight="bold")

# class colour chips
chips = [("WT", "#9DB8E8"), ("TC", "#C7D96B"), ("ET", "#F2D24B")]
cx0 = 1596
for name, color in chips:
    fig.add(f'<rect x="{cx0}" y="{oy + 100}" width="18" height="18" rx="3" fill="{color}" stroke="#8F8F8F" stroke-width="1"/>')
    fig.text(cx0 + 26, oy + 114, name, 15, "#444444", anchor="start")
    cx0 += 66

# -- legend -----------------------------------------------------------------
lx0, ly0, lx1, ly1 = 1598, 924, 1900, 1158
fig.add(
    f'<rect x="{lx0}" y="{ly0}" width="{lx1 - lx0}" height="{ly1 - ly0}" rx="8" fill="#FFFFFF" '
    f'stroke="#CCCCCC" stroke-width="1.5"/>'
)
fig.text(lx0 + 16, ly0 + 30, "Legend", 21, "#2F2F2F", weight="bold")
rows_y = [ly0 + 62 + 26 * i for i in range(7)]
sx = lx0 + 16
tx = lx0 + 58

# encoder block swatch
fig.iso_block(sx + 16, rows_y[0] - 5, 34, 18, ENC_FILL, ENC_STROKE, 5)
fig.text(tx, rows_y[0], "Encoder DoubleConv", 16.5, "#2F2F2F", anchor="start")
# decoder block swatch
fig.iso_block(sx + 16, rows_y[1] - 5, 34, 18, DEC_FILL, DEC_STROKE, 5)
fig.text(tx, rows_y[1], "Decoder Up (ConvT↑ + concat)", 16.5, "#2F2F2F", anchor="start")
# FG-GIM swatch
fig.add(f'<rect x="{sx}" y="{rows_y[2] - 11}" width="34" height="20" rx="10" fill="{FGG_FILL}" stroke="{FGG_STROKE}" stroke-width="1.8"/>')
fig.text(tx, rows_y[2], "FG-GIM (graph attention)", 16.5, "#2F2F2F", anchor="start")
# CG-GFM swatch
fig.add(f'<rect x="{sx}" y="{rows_y[3] - 11}" width="34" height="20" rx="10" fill="{CGF_FILL}" stroke="{CGF_STROKE}" stroke-width="1.8"/>')
fig.text(tx, rows_y[3], "CG-GFM (transformer fusion)", 16.5, "#2F2F2F", anchor="start")
# FDFM swatch
fig.add(
    f'<line x1="{sx}" y1="{rows_y[4] - 1}" x2="{sx + 26}" y2="{rows_y[4] - 1}" stroke="{FDF_STROKE}" '
    f'stroke-width="2.2" stroke-dasharray="7 4" marker-end="url(#ac)"/>'
)
fig.open_circle(sx, rows_y[4] - 1)
fig.open_circle(sx + 34, rows_y[4] - 1)
fig.text(tx, rows_y[4], "FDFM (frequency guidance)", 16.5, "#2F2F2F", anchor="start")
# skip fusion swatch
fig.add(f'<rect x="{sx}" y="{rows_y[5] - 11}" width="34" height="20" rx="8" fill="{BAND_FILL}" stroke="{BAND_STROKE}" stroke-width="1.4"/>')
fig.text(tx, rows_y[5], "Skip fusion (concat)", 16.5, "#2F2F2F", anchor="start")
# concat swatch
fig.add(f'<rect x="{sx + 12}" y="{rows_y[6] - 8}" width="12" height="12" fill="{INK}"/>')
fig.text(tx, rows_y[6], "Feature concat", 16.5, "#2F2F2F", anchor="start")

# -- footnote ---------------------------------------------------------------
fig.text(40, 1160, "Training: uncertainty-aware hybrid loss (Dice + focal + uncertainty regularization).", 17, MUTED, anchor="start", style="italic")
fig.text(40, 1184, "Inference: MC-Dropout — T stochastic forward passes produce voxel-wise uncertainty maps.", 17, MUTED, anchor="start", style="italic")

# ---------------------------------------------------------------------------
svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
    f'viewBox="0 0 {W} {H}">' + "".join(fig.parts) + "</svg>"
)
ET.fromstring(svg)  # well-formedness check

out = Path(__file__).resolve().parents[1] / "Paper" / "figures" / "dgcmfnet_architecture_mia.svg"
out.write_text(svg, encoding="utf-8")
print(f"wrote {out} ({len(svg)} bytes)")
