"""Draw the FDFM detail figure (Paper/architecture_figure_spec.md §3 + §0 styles).

Outputs:
  Paper/figures/fdfm_detail.pdf          vector, for LaTeX \includegraphics
  Paper/figures/fdfm_detail_preview.png  300 dpi preview
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Rectangle,
)

plt.rcParams.update(
    {
        "font.family": ["Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
    }
)

TEAL_FILL, TEAL_EDGE = "#DCF0F5", "#64B5CD"
DEEP_FILL, DEEP_EDGE = "#DCD9EE", "#6A5FA0"
SHAL_FILL, SHAL_EDGE = "#DCEAF7", "#4C72B0"
POOL_FILL, POOL_EDGE = "#FBE3CF", "#DD8452"
OUT_FILL, OUT_EDGE = "#DEF0DA", "#55A868"
HIGH_C = "#DD8452"
LOW_C = "#4C72B0"
GRAY_TXT = "#777777"
BLACK = "#222222"

FS_BLOCK = 13
FS_SUB = 11
FS_GLYPH = 16


def rounded_box(ax, x, y, w, h, fc, ec, lw=1.6, r=0.9, z=3):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=z,
        )
    )


def arrow(ax, p0, p1, color=BLACK, lw=1.3, style="-|>", ms=13, z=4):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=style,
            mutation_scale=ms,
            color=color,
            linewidth=lw,
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=z,
        )
    )


def plain_line(ax, p0, p1, color=BLACK, lw=1.3, z=4):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw,
            solid_capstyle="round", zorder=z)


def glyph_circle(ax, cx, cy, sym, r=1.55, fs=FS_GLYPH):
    ax.add_patch(
        Circle((cx, cy), r, facecolor="white", edgecolor=BLACK,
               linewidth=1.5, zorder=6)
    )
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fs, zorder=7)


def wave(ax, x0, x1, yc, amp, cycles, color, lw=1.9, alpha=1.0, phase=0.0, z=5):
    xs = np.linspace(x0, x1, 400)
    ys = yc + amp * np.sin(2 * np.pi * cycles * (xs - x0) / (x1 - x0) + phase)
    ax.plot(xs, ys, color=color, lw=lw, alpha=alpha,
            solid_capstyle="round", zorder=z)


def tex(ax, x, y, s, size=FS_BLOCK, color=BLACK, weight="bold",
        style="normal", ha="center", z=8):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color,
            fontweight=weight, fontstyle=style, zorder=z)


def pool_cube(ax, cx, cy):
    rounded_box(ax, cx - 2.6, cy - 2.6, 5.2, 5.2, POOL_FILL, POOL_EDGE,
                lw=1.4, r=0.5, z=3)
    ax.add_patch(
        Rectangle((cx - 1.05, cy - 1.05), 2.1, 2.1, facecolor="white",
                  edgecolor=BLACK, lw=1.1, zorder=5)
    )


FIG_W = 13.4
fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 44 / 100))
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.set_axis_off()
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)

# ====================== TOP LANE: deep feature -> gate map =================
rounded_box(ax, 3, 31, 11, 12, DEEP_FILL, DEEP_EDGE)
rng = np.random.default_rng(7)
for _ in range(4):
    cx, cy = rng.uniform(4.8, 12.2), rng.uniform(32.8, 41.2)
    ax.add_patch(
        Ellipse((cx, cy), rng.uniform(3, 5.4), rng.uniform(2, 3.4),
                facecolor=DEEP_EDGE, alpha=0.18, lw=0, zorder=4)
    )
tex(ax, 8.5, 37, r"$F_d^{\,i}$")
tex(ax, 8.5, 33.6, "deep decoder\nfeature", FS_SUB - 1, GRAY_TXT, "normal")

arrow(ax, (14, 37), (16.2, 37))
pool_cube(ax, 19.2, 37)
tex(ax, 19.2, 32.6, "$\\mathrm{AvgPool}$\n$k{=}3^3$, $s{=}1$", FS_SUB - 1.5,
    GRAY_TXT, "normal")
arrow(ax, (22.2, 37), (24.6, 37))

rounded_box(ax, 24.8, 33.4, 8.6, 7.2, "#EDF3FA", TEAL_EDGE, lw=1.4)
ax.add_patch(Ellipse((29.1, 37), 5.4, 3.4, facecolor=TEAL_EDGE, alpha=0.30,
                     lw=0, zorder=4))
tex(ax, 29.1, 35.2, r"$F_d^{\mathrm{low}}$", FS_SUB + 1)

arrow(ax, (33.4, 37), (35.8, 37))
ax.fill([36.0, 41.4, 36.0], [33.6, 37, 40.4], facecolor="#F2F2F2",
        edgecolor=BLACK, lw=1.5, zorder=3)
tex(ax, 38.8, 41.6, "$\\mathrm{Conv}\\,(1{\\times}1{\\times}1)$", FS_SUB - 1,
    GRAY_TXT, "normal")

arrow(ax, (41.4, 37), (43.8, 37))
bar_x, bar_y, bar_w, bar_h = 44.0, 35.2, 14.0, 3.6
cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "coldwarm", ["#4C72B0", "#FFFFFF", HIGH_C]
)
grad = np.linspace(0, 1, 512).reshape(1, -1)
ax.imshow(grad, extent=(bar_x, bar_x + bar_w, bar_y, bar_y + bar_h),
          aspect="auto", cmap=cmap, vmin=0, vmax=1, zorder=3,
          interpolation="bilinear")
bar_frame = FancyBboxPatch((bar_x, bar_y), bar_w, bar_h,
                           boxstyle="round,pad=0,rounding_size=0.6",
                           facecolor="none", edgecolor=BLACK, lw=1.4, zorder=4)
ax.add_patch(bar_frame)
tex(ax, bar_x + bar_w / 2, 41.4, "$\\mathrm{tanh}$", FS_SUB + 1)
tex(ax, bar_x - 0.9, 37, "\u22121", FS_SUB - 1.5, GRAY_TXT, "normal", ha="right")
tex(ax, bar_x + bar_w + 0.9, 37, "+1", FS_SUB - 1.5, GRAY_TXT, "normal", ha="left")

arrow(ax, (58.9, 37), (61.0, 37))
gx, gy, gw, gh = 61.2, 33.4, 10.2, 7.2
rounded_box(ax, gx, gy, gw, gh, TEAL_FILL, TEAL_EDGE)
field = (np.cos(np.linspace(0, 6, 160)[None, :] * 1.7)
         * np.sin(np.linspace(0, 4, 90)[:, None] * 2.3))
ax.imshow(field, extent=(gx + 0.7, gx + gw - 0.7, gy + 0.7, gy + gh - 0.7),
          aspect="auto", cmap=cmap, vmin=-1, vmax=1, zorder=4,
          interpolation="bicubic", alpha=0.85)
tex(ax, gx + gw / 2, 42.0, r"$G$", FS_SUB + 1)
tex(ax, gx + gw / 2, gy - 1.5, "spatial-adaptive gate", FS_SUB - 1.5, GRAY_TXT,
    "normal")

# ================ MIDDLE: gate drop hops over the low backbone =============
DROP_X = 66.3
plain_line(ax, (DROP_X, 33.2), (DROP_X, 21.05))
plain_line(ax, (DROP_X, 18.95), (DROP_X, 12.35))
ax.add_patch(Arc((DROP_X, 20.0), 1.3, 2.1, angle=0, theta1=-90, theta2=90,
                 color=BLACK, lw=1.3, zorder=4))
ODOT = (DROP_X, 10.8)
glyph_circle(ax, *ODOT, "\u00d7")

# ===================== BOTTOM LANE: shallow decomposition ==================
sx, sy, sw, sh = 3, 8.5, 11, 12
rounded_box(ax, sx, sy, sw, sh, SHAL_FILL, SHAL_EDGE)
th = np.linspace(0, 2.9 * np.pi, 120)
for scale, shift in [(1.0, 0.0), (0.62, 1.9)]:
    xs_stroke = sx + 2.6 + scale * th / (2.9 * np.pi) * 5.8
    ys_stroke = sy + sh / 2 + shift + 1.7 * np.sin(th + shift * 2) * scale
    ax.plot(xs_stroke, ys_stroke, color=SHAL_EDGE, lw=1.3, alpha=0.9, zorder=4)
tex(ax, 8.5, 17.4, r"$F_s^{\,i}$")
tex(ax, 8.5, 10.6, "shallow decoder\nfeature", FS_SUB - 1, GRAY_TXT, "normal")

J1 = (16.4, 14.5)
arrow(ax, (14, 14.5), J1, style="-")
ax.add_patch(Circle(J1, 0.42, color=BLACK, zorder=6))

arrow(ax, J1, (19.0, 16.9), style="-")
pool_cube(ax, 19.7, 19.7)
J2 = (25.6, 19.7)
arrow(ax, (22.3, 19.7), J2)
ax.add_patch(Circle(J2, 0.42, color=BLACK, zorder=6))

wave(ax, 26.6, 45.5, 20.2, 1.15, 3.2, LOW_C)
tex(ax, 33.0, 23.2, r"$F_s^{\mathrm{low}}$", FS_SUB + 1, LOW_C)
OPLUS = (80.0, 20.2)
plain_line(ax, (45.5, 20.2), (OPLUS[0] - 1.75, OPLUS[1]))

SUB = (29.6, 9.4)
arrow(ax, J2, SUB)
glyph_circle(ax, *SUB, "\u2212")

hx0, hx1 = 31.7, 62.0
xs_h = np.linspace(hx0, hx1, 700)
carrier = np.sign(np.sin(xs_h * 2.6)) * 0.85 + 0.22 * np.sin(xs_h * 9.1)
ripple = 9.4 + carrier
tail = slice(-26, None)
blend = np.linspace(1, 0, ripple[tail].size)
ripple[tail] = 9.4 + (ripple[tail] - 9.4) * blend
ax.plot(xs_h[:-14], ripple[:-14], color=HIGH_C, lw=1.9,
        solid_capstyle="round", zorder=5)
tex(ax, 41.5, 6.2, r"$F_s^{\mathrm{high}}$", FS_SUB + 1, HIGH_C)
arrow(ax, (hx1 + 0.2, 9.4), (ODOT[0] - 1.85, ODOT[1]))

curve = FancyArrowPatch(
    (ODOT[0] + 1.75, ODOT[1]),
    (OPLUS[0] - 1.3, OPLUS[1] - 1.75),
    connectionstyle="arc3,rad=-0.28",
    arrowstyle="-|>",
    mutation_scale=13,
    color=BLACK,
    lw=1.3,
    zorder=4,
    shrinkA=1.5,
    shrinkB=1.5,
)
ax.add_patch(curve)
tex(ax, 73.8, 13.8, r"$\hat F_s$", FS_SUB + 1)

mw_x0, mw_x1 = 4.2, 12.6
tex(ax, 8.4, 30.3, "frequency intuition:", FS_SUB - 2.2, GRAY_TXT, "normal",
    "italic")
wave(ax, mw_x0, mw_x1, 27.9, 0.62, 1.2, LOW_C, lw=1.4)
wave(ax, mw_x0, mw_x1, 25.0, 0.62, 0.9, LOW_C, lw=1.4, alpha=0.8)
tex(ax, mw_x0 - 1.6, 25.0, "=", FS_SUB + 1, GRAY_TXT, "normal")
wave(ax, mw_x0, mw_x1, 22.4, 0.38, 5.5, HIGH_C, lw=1.4, phase=np.pi / 2)
tex(ax, mw_x0 - 1.6, 22.4, "+", FS_SUB + 1, GRAY_TXT, "normal")

# ================================= OUTPUT ==================================
ox, oy, ow, oh = 86.5, 14.2, 10.5, 12.0
rounded_box(ax, ox, oy, ow, oh, OUT_FILL, OUT_EDGE)
tex(ax, ox + ow / 2, 20.9, r"$\tilde F_s^{\,i}$", FS_BLOCK + 1)
tex(ax, ox + ow / 2, 17.0, "refined shallow\nfeature", FS_SUB - 1, GRAY_TXT,
    "normal")
arrow(ax, (OPLUS[0] + 1.75, OPLUS[1]), (ox - 0.15, 20.2))

note_x = ox + ow / 2
arrow(ax, (note_x, oy - 1.5), (note_x, oy - 4.2), color=TEAL_EDGE, lw=1.1)
tex(ax, note_x, 8.2, "returned to the paired", FS_SUB - 1, TEAL_EDGE, "normal")
tex(ax, note_x, 6.5, "decoder stage (see overview)", FS_SUB - 1, TEAL_EDGE,
    "normal")

foot = (r"$F_d^{\mathrm{low}}=\mathrm{AvgPool}(F_d^{\,i})$ ;   "
        r"$F_s^{\mathrm{low}}=\mathrm{AvgPool}(F_s^{\,i})$ ;   "
        r"$F_s^{\mathrm{high}}=F_s-F_s^{\mathrm{low}}$ ;   "
        r"$G=\tanh(\mathrm{Conv}(F_d^{\mathrm{low}}))$ ;   "
        r"$\tilde F_s=F_s^{\mathrm{low}}+(F_s^{\mathrm{high}}\odot G)$")
ax.text(50, 2.6, foot, ha="center", va="center", fontsize=12.2,
        style="italic", color=GRAY_TXT)
pair = ("Applied to each shallow\u2013deep decoder pair: "
        "$(F_3,F_6)$, $(F_2,F_5)$, $(F_1,F_4)$.")
ax.text(50, 0.8, pair, ha="center", va="center", fontsize=12.0,
        style="italic", color=GRAY_TXT)

out_dir = Path("/Users/azure/DG-CMFNet/Paper/figures")
fig.savefig(out_dir / "fdfm_detail.pdf")
fig.savefig(out_dir / "fdfm_detail_preview.png", dpi=300)
print("saved:", out_dir / "fdfm_detail.pdf")
