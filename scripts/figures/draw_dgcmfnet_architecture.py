"""Draw the DG-CMFNet overview architecture figure (spec §1 + §0 styles).

Ground truth: src/models/dgcmfnet.py + configs/model.dgcmfnet_V2.toml
  - FG-GIM at encoder stages 3-5 only (fg_gim_stages=[2,3,4]), residual re-add
  - CG-GFM at bottleneck; concat + 1x1x1 conv fusion
  - shared decoder: 5 Up blocks over 6 hierarchical features
  - FDFM: decoder_feature position, pairs [[0,3],[1,4],[2,5]] (deep -> shallow)
  - skip_fusion="concat"

Outputs:
  Paper/figures/dgcmfnet_architecture.pdf          vector for \includegraphics
  Paper/figures/dgcmfnet_architecture_preview.png  300 dpi preview
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon

plt.rcParams.update(
    {
        "font.family": ["Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
    }
)

ENC_FILL, ENC_EDGE = "#D9E6F5", "#4C72B0"
DEC_FILL, DEC_EDGE = "#DDEFDB", "#55A868"
POOL_EDGE = "#DD8452"
FG_FILL, FG_EDGE = "#F6DBDC", "#C44E52"
CG_FILL, CG_EDGE = "#E6DFF2", "#8172B3"
FD_FILL, FD_EDGE = "#DCF0F5", "#64B5CD"
GRAY_TXT = "#777777"
BLACK = "#222222"
SLATE = "#555555"
RES_GRAY = "#999999"
MOD_COLORS = ["#B8B8B8", "#F0C96A", "#9BBED9", "#D9A0C0"]
MOD_NAMES = ["T1", "T1ce", "T2", "FLAIR"]

FS_BLOCK = 12.5
FS_SUB = 10


def rbox(ax, x, y, w, h, fc, ec, lw=1.5, r=0.8, z=3, alpha=1.0):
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
            alpha=alpha,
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


def seg(ax, pts, color=BLACK, lw=1.2, z=4, ls="-", alpha=1.0):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, linestyle=ls, alpha=alpha,
            solid_capstyle="round")


def tex(ax, x, y, s, size=FS_BLOCK, color=BLACK, weight="bold",
        style="normal", ha="center", z=8, rotation=0):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color,
            fontweight=weight, fontstyle=style, rotation=rotation, zorder=z)


def oplus(ax, cx, cy, r=1.5, fs=14):
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=BLACK,
                        linewidth=1.4, zorder=6))
    ax.text(cx, cy, "+", ha="center", va="center", fontsize=fs, zorder=7)


FIG_W = 13.4
fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 70 / 200))
ax.set_xlim(0, 200)
ax.set_ylim(-0.5, 69.5)
ax.set_axis_off()
fig.subplots_adjust(left=0.003, right=0.997, top=0.997, bottom=0.003)

# ============================= ZONE 1: inputs ==============================
tex(ax, 10.5, 62.5, "MULTI-MODAL INPUTS", FS_SUB - 0.5, GRAY_TXT)
for i in range(4):
    x0 = 4.0 + i * 2.3
    y0 = 44.0 - i * 2.1
    rbox(ax, x0, y0, 9.5, 12.5, MOD_COLORS[i], BLACK, lw=1.1, r=1.0, z=2 + i)
tex(ax, 12.2, 45.6, MOD_NAMES[3], 9, BLACK)
for ci, (mc, mn) in enumerate(zip(MOD_COLORS, MOD_NAMES)):
    yy = 22.5 - ci * 3.1
    rbox(ax, 4.5, yy, 2.6, 2.3, mc, BLACK, lw=0.8, r=0.35, z=4)
    tex(ax, 8.1, yy + 1.15, mn, FS_SUB - 1.5, BLACK, "normal", ha="left")
tex(ax, 11.5, 8.6, "$4\\times(1{\\times}D{\\times}H{\\times}W)$", FS_SUB - 1,
    GRAY_TXT, "normal")

COL_CX = [26.0, 40.0, 54.0, 68.0]
S_TOPS = [52.0, 43.0, 34.0, 25.0, 16.0]
S_H = 6.0
S_WIDTHS = [9.5, 8.6, 7.8, 7.0, 6.4]
B_BOT, B_H = 5.0, 5.0

for cx in COL_CX:
    seg(ax, [(15.6, 38.0), (cx, S_TOPS[0] + 2.4)], SLATE, 0.9, z=1, alpha=0.45)

tex(ax, 47.0, 66.0, "MODALITY-SPECIFIC ENCODERS  $\\times$4", FS_SUB,
    GRAY_TXT)
tex(ax, 126.0, 63.0, "SHARED U-SHAPED DECODER", FS_SUB, GRAY_TXT)

stage_mid = [yt - S_H / 2 for yt in S_TOPS]
for si, (yt, wd) in enumerate(zip(S_TOPS, S_WIDTHS)):
    if si < 4:
        nxt = S_TOPS[si + 1]
        seg(ax, [(COL_CX[0], yt - S_H), (COL_CX[0], nxt + 0.5)],
            POOL_EDGE, 1.3)
        ax.add_patch(Polygon([(COL_CX[0] - 1.7, nxt + 2.9),
                              (COL_CX[0] + 1.7, nxt + 2.9),
                              (COL_CX[0], nxt + 1.1)],
                             closed=True, facecolor="#FBE3CF",
                             edgecolor=POOL_EDGE, lw=1.2, zorder=4))

for ci, cx in enumerate(COL_CX):
    for si, (yt, wd) in enumerate(zip(S_TOPS, S_WIDTHS)):
        rbox(ax, cx - wd / 2, yt - S_H, wd, S_H, ENC_FILL, ENC_EDGE,
             lw=1.4, z=3)
        if ci == 0 and si == 0:
            ax.add_patch(FancyBboxPatch((cx - wd / 2 + 1.2, yt - S_H + 1.4),
                                        2.5, 2.2, boxstyle="round,pad=0,"
                                        "rounding_size=0.3",
                                        facecolor="#FFFFFF",
                                        edgecolor=ENC_EDGE, lw=1.0, zorder=5))
            ax.add_patch(FancyBboxPatch((cx + wd / 2 - 3.7, yt - S_H + 1.4),
                                        2.5, 2.2, boxstyle="round,pad=0,"
                                        "rounding_size=0.3",
                                        facecolor="#FFFFFF",
                                        edgecolor=ENC_EDGE, lw=1.0, zorder=5))
            seg(ax, [(cx - 0.6, yt - S_H / 2), (cx + 0.55, yt - S_H / 2)],
                ENC_EDGE, 1.0, z=5)
            tex(ax, cx - wd / 2 + 2.45, yt - S_H / 2 - 0.05,
                "3$\\times$3$^{2}$", 7.5, BLACK, "normal")
            tex(ax, cx, yt - S_H - 2.6, "pool", 8, GRAY_TXT, "normal",
                "italic")
    rbox(ax, cx - 3.4, B_BOT, 6.8, B_H, ENC_FILL, ENC_EDGE, lw=1.5, z=3)
    seg(ax, [(cx, S_TOPS[4] - S_H), (cx, B_BOT + B_H + 0.4)], POOL_EDGE, 1.3)
    if ci == 0:
        tex(ax, cx, B_BOT + B_H / 2, "bottleneck", 9, BLACK)
        rbox(ax, cx + 3.9, B_BOT + 0.6, 5.4, 3.8, "#FFFFFF", GRAY_TXT,
             lw=0.9, r=0.4, z=4)
        tex(ax, cx + 6.6, B_BOT + 2.5, "$p{=}0.2$", 8.5, GRAY_TXT, "normal")
tex(ax, 32.6, B_BOT - 1.7, "Drop3d (MC @ eval)", 8.5, GRAY_TXT, "normal")

# ------------------- FG-GIM capsules (stages 3-5) + residual ---------------
capsule_cfg = [
    ("FG-GIM $\\ell_3$", stage_mid[2]),
    ("FG-GIM $\\ell_4$", stage_mid[3]),
    ("FG-GIM $\\ell_5$", stage_mid[4]),
]
STRIP_X, STRIP_W = 87.5, 4.4
EXIT_X = 79.8
for li, (lab, my) in enumerate(capsule_cfg):
    rbox(ax, 18.0, my - 2.6, 54.5, 5.2, FG_FILL, FG_EDGE, lw=1.8, r=2.2,
         z=2, alpha=0.92)
    tex(ax, 22.6, my, lab, FS_BLOCK - 0.5, FG_EDGE)
    arrow(ax, (72.5, my), (76.4, my), lw=1.2)
    oplus(ax, EXIT_X, my)
    arrow(ax, (EXIT_X + 1.7, my), (STRIP_X - 0.4, my), lw=1.1, style="-|>",
          ms=9)
tex(ax, 93.2, 28.6,
    r"$\tilde X = X + \psi(\hat Z)$", 9.5, "#888888", "normal", ha="left")

rbox(ax, 18.0, B_BOT - 0.6, 54.5, B_H + 1.2, CG_FILL, CG_EDGE, lw=1.8,
     r=2.2, z=2, alpha=0.92)
tex(ax, 71.5, B_BOT + B_H / 2, "CG-GFM", FS_BLOCK, CG_EDGE, ha="right")

arrow(ax, (72.5, B_BOT + B_H / 2), (76.0, B_BOT + B_H / 2), lw=1.4)
ax.add_patch(FancyBboxPatch((76.3, B_BOT + B_H / 2 - 1.15), 2.3, 2.3,
                            boxstyle="square,pad=0", facecolor=BLACK,
                            edgecolor=BLACK, zorder=5))
tex(ax, 77.45, B_BOT + B_H / 2 - 3.1, "[ concat ]", FS_SUB - 1.5, GRAY_TXT,
    "normal")
ax.fill([83.4, 88.4, 83.4], [B_BOT - 0.4, B_BOT + B_H / 2, B_BOT + B_H + 0.4],
        facecolor="#F2F2F2", edgecolor=BLACK, lw=1.4, zorder=4)
tex(ax, 86.6, B_BOT + B_H + 1.8, "1$\\times$1$\\times$1 Conv", FS_SUB - 1.5,
    GRAY_TXT, "normal")

# --------------------------- skip fusion strip -----------------------------
rbox(ax, STRIP_X, stage_mid[4] - 2.2, STRIP_W,
     stage_mid[0] - stage_mid[4] + 4.4, "#F2F2F2", SLATE, lw=1.3, r=1.0, z=2)
tex(ax, STRIP_X + STRIP_W / 2, (stage_mid[0] + stage_mid[4]) / 2,
    "Skip Fusion (concat)", FS_SUB - 1, BLACK, "bold", rotation=90)
for my in stage_mid:
    ax.add_patch(Circle((STRIP_X - 0.1, my), 0.55, facecolor="white",
                        edgecolor=BLACK, lw=1.0, zorder=5))

# =============== ZONE 3: shared decoder (5 Up + head) ======================
DEC_CX = 112.0
UP_BOTS = [7.0, 15.0, 23.0, 31.0, 39.0]
UP_H, W_B, W_T = 5.5, 7.0, 10.5
JOIN_Y = [b + 1.6 for b in UP_BOTS]
TOP_YS = [b + UP_H for b in UP_BOTS]

arrow(ax, (88.8, B_BOT + B_H / 2), (98.0, B_BOT + B_H / 2), lw=1.4)
arrow(ax, (98.0, B_BOT + B_H / 2), (DEC_CX, UP_BOTS[0]), lw=1.4)

for ui, (yb, jy) in enumerate(zip(UP_BOTS, JOIN_Y)):
    ax.add_patch(Polygon([(DEC_CX - W_B / 2, yb), (DEC_CX + W_B / 2, yb),
                          (DEC_CX + W_T / 2, yb + UP_H),
                          (DEC_CX - W_T / 2, yb + UP_H)],
                         closed=True, facecolor=DEC_FILL, edgecolor=DEC_EDGE,
                         lw=1.5, zorder=3))
    tex(ax, DEC_CX, yb + UP_H / 2, f"Up$_{{{ui + 1}}}$", FS_BLOCK - 0.5)
    if ui < len(UP_BOTS) - 1:
        arrow(ax, (DEC_CX, yb + UP_H), (DEC_CX, UP_BOTS[ui + 1]), lw=1.4)

for my, jy in zip(stage_mid, reversed(JOIN_Y)):
    seg(ax, [(STRIP_X + STRIP_W, my), (103.5, my)], BLACK, 1.1, z=2)
    arrow(ax, (103.5, my), (DEC_CX - 3.6, jy), lw=1.1, ms=9)

# ------------------------------ FDFM arcs ---------------------------------
deep_ports = [TOP_YS[0], TOP_YS[1], TOP_YS[2]]
shallow_ports = [TOP_YS[3], TOP_YS[4], 48.6]
bulge_x = [131.0, 136.5, 142.0]
arc_pts = list(zip(deep_ports, shallow_ports))

for bi, ((ys_, ye_), bx_) in enumerate(zip(arc_pts, bulge_x)):
    t = np.linspace(0, 1, 140)
    p0 = np.array([DEC_CX + 3.2, ys_])
    pc = np.array([bx_, (ys_ + ye_) / 2 + 3.0])
    p3 = np.array([DEC_CX + 3.2, ye_])
    bez = ((1 - t)[:, None] ** 2 * p0 + (2 * (1 - t) * t)[:, None] * pc
           + (t[:, None] ** 2) * p3)
    seg(ax, list(map(tuple, bez)), FD_EDGE, 1.5, z=3, ls=(0, (4, 2.2)))
    pill_w, pill_h = 8.6, 3.4
    apex_x, apex_y = bez[:, 0].max(), pc[1]
    rbox(ax, bx_ - pill_w / 2, apex_y - pill_h / 2, pill_w, pill_h,
         FD_FILL, FD_EDGE, lw=1.3, r=1.2, z=4)
    tex(ax, bx_, apex_y, "FDFM", FS_SUB - 0.5, "#3A8CA0")
    for pp in (p0, p3):
        ax.add_patch(Circle(tuple(pp), 0.62, facecolor="white",
                            edgecolor=FD_EDGE, lw=1.3, zorder=5))

tex(ax, 148.5, 57.5, "FDFM $\\times$3", FS_SUB + 0.5, "#3A8CA0")
tex(ax, 133.5, 5.2,
    r"pairs $(F_6\!\to\!F_3)\,(F_5\!\to\!F_2)\,(F_4\!\to\!F_1)$", FS_SUB - 1.5,
    "#888888", "normal")

# ------------------------------- head + output -----------------------------
HEAD_Y = 49.5
arrow(ax, (DEC_CX, TOP_YS[4]), (DEC_CX, HEAD_Y + 2.2), lw=1.4)
ax.fill([DEC_CX - 2.6, DEC_CX + 2.6, DEC_CX - 2.6],
        [HEAD_Y, HEAD_Y + 3.4, HEAD_Y + 6.8], facecolor="#F2F2F2",
        edgecolor=BLACK, lw=1.4, zorder=4)
tex(ax, DEC_CX + 8.6, HEAD_Y + 3.4, "1$\\times$1$\\times$1", FS_SUB - 1.5,
    GRAY_TXT, "normal")
rbox(ax, DEC_CX - 4.4, HEAD_Y + 8.4, 8.8, 3.2, "#FFFFFF", BLACK, lw=1.3,
     r=0.6)
tex(ax, DEC_CX, HEAD_Y + 10.0, "Softmax", FS_SUB)

SEG_X, SEG_Y = 158.0, 38.0
arrow(ax, (DEC_CX + 2.2, HEAD_Y + 8.6), (SEG_X - 8.2, SEG_Y + 6.5), lw=1.4)
ell_kw = dict(zorder=3, ec=BLACK)
for rad, fc, lwv in [(8.6, "#F3F3F3", 1.2), (7.3, "#9EC5CF", 1.1),
                     (5.2, "#E9896B", 1.1), (3.1, "#FFD34E", 1.1)]:
    ax.add_patch(Ellipse((SEG_X, SEG_Y), rad, rad * 1.22, facecolor=fc,
                         lw=lwv, **ell_kw))
tex(ax, SEG_X, SEG_Y + 12.6, "Segmentation", FS_SUB + 0.5, GRAY_TXT)

leg_items = [("WT", "#9EC5CF"), ("TC", "#E9896B"), ("ET", "#FFD34E")]
for li, (lab, lc) in enumerate(leg_items):
    xx = SEG_X - 8.0 + li * 6.2
    yy = 22.0
    rbox(ax, xx, yy, 2.3, 2.1, lc, BLACK, lw=0.8, r=0.3, z=4)
    tex(ax, xx + 3.3, yy + 1.05, lab, FS_SUB - 1.5, BLACK, "normal", ha="left")

ax.text(100, 0.6,
        "Trained with UAHL (Dice + Focal + Uncertainty reg.)   "
        "\u00b7   MC-Dropout ($p{=}0.2$) applied at inference",
        ha="center", va="center", fontsize=9.5, style="italic", color=GRAY_TXT)

out_dir = Path("/Users/azure/DG-CMFNet/Paper/figures")
fig.savefig(out_dir / "dgcmfnet_architecture.pdf")
fig.savefig(out_dir / "dgcmfnet_architecture_preview.png", dpi=300)
print("saved:", out_dir / "dgcmfnet_architecture.pdf")
