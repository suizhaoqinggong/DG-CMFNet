"""Draw the FG-GIM detail figure (Paper/architecture_figure_spec.md §2 + §0 styles).

Outputs:
  Paper/figures/fg_gim_detail.pdf          vector, for LaTeX \includegraphics
  Paper/figures/fg_gim_detail_preview.png  300 dpi preview
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch

plt.rcParams.update(
    {
        "font.family": ["Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
    }
)

RED_FILL, RED_EDGE = "#F6DBDC", "#C44E52"
GRAY_TXT = "#777777"
BLACK = "#222222"
SLATE = "#555555"
MOD_COLORS = ["#B8B8B8", "#F0C96A", "#9BBED9", "#D9A0C0"]

FS_BLOCK = 13
FS_SUB = 11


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


def arrow(ax, p0, p1, color=BLACK, lw=1.4, style="-|>", ms=14, z=4):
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


def plain_line(ax, pts, color=BLACK, lw=1.3, z=4, alpha=1.0):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, alpha=alpha,
            solid_capstyle="round", zorder=z)


def tex(ax, x, y, s, size=FS_BLOCK, color=BLACK, weight="bold",
        style="normal", ha="center", z=8, rotation=0):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color,
            fontweight=weight, fontstyle=style, rotation=rotation, zorder=z)


def glyph_circle(ax, cx, cy, sym, r=1.7, fs=17, ec=BLACK):
    ax.add_patch(
        Circle((cx, cy), r, facecolor="white", edgecolor=ec,
               linewidth=1.6, zorder=6)
    )
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fs, zorder=7)


FIG_W = 13.4
fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 36 / 101))
ax.set_xlim(0, 101)
ax.set_ylim(-0.5, 35.5)
ax.set_axis_off()
fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)

CY_PANEL = 18.5

# ------------------------------- P1: input feature stack -------------------
tex(ax, 7.0, 33.2, "INPUT", 10.5, GRAY_TXT)
for i, mc in enumerate(MOD_COLORS):
    y_top = 28.4 - i * 5.4
    rounded_box(ax, 3.5, y_top - 4.6, 7, 4.6, mc, BLACK, lw=1.1, r=0.45, z=3,
                )
tex(ax, 7.0, 5.4, "$X_m^{\\ell}$", FS_BLOCK + 1)
tex(ax, 12.9, 17.0, "$\\in \\mathbb{R}^{C_\\ell \\times H' W' D'}$", FS_SUB,
    GRAY_TXT, "normal", rotation=90)
arrow(ax, (11.3, CY_PANEL), (14.6, CY_PANEL))

# ------------------------------- P2: adaptive pooling -> node grids --------
tex(ax, 26.0, 33.2, "ADAPTIVE AVG-POOL", 10.5, GRAY_TXT)
grid_centers = [(23.0, 29.0), (30.0, 29.0), (23.0, 21.5), (30.0, 21.5)]
for gc, mc in zip(grid_centers, MOD_COLORS):
    gx, gy = gc
    for ix in range(3):
        for iy in range(3):
            ax.add_patch(
                Circle((gx + (ix - 1) * 1.05, gy + (iy - 1) * 1.05), 0.40,
                       facecolor="white", edgecolor=mc, linewidth=1.7,
                       zorder=4)
            )
tex(ax, 26.5, 17.2, r"$\phi(X_m^{\ell}) = Z_m \in \mathbb{R}^{N\times C_\ell}$",
    FS_SUB, GRAY_TXT, "normal")
arrow(ax, (37.4, CY_PANEL), (40.0, CY_PANEL))

# ------------------------------- P3: sparse cross-modal graph --------------
tex(ax, 54.5, 33.2, "SPARSE CROSS-MODAL GRAPH  $\\mathcal{G}(\\mathcal{V},\\mathcal{E})$",
    10.5, GRAY_TXT)
row_y = [27.0, 20.6, 14.2, 7.8]
node_x = [43.5 + k * 2.6 for k in range(5)]
HILITE_K = 3

for yi, ry in enumerate(row_y):
    mc = MOD_COLORS[yi]
    for a, b in [(0, 1), (2, 3)]:
        plain_line(ax, [(node_x[a], ry), (node_x[b], ry)], SLATE, lw=1.0,
                   alpha=0.5, z=3)
for k in range(5):
    emphasize = (k == HILITE_K)
    for yi in range(3):
        col = RED_EDGE if emphasize else SLATE
        lwv = 2.4 if emphasize else 1.4
        alph = 0.95 if emphasize else 0.85
        if emphasize:
            ax.plot([node_x[k], node_x[k]], [row_y[yi], row_y[yi + 1]],
                    color=col, lw=lwv + 2.6, alpha=0.18,
                    solid_capstyle="round", zorder=3)
        plain_line(ax, [(node_x[k], row_y[yi]), (node_x[k], row_y[yi + 1])],
                   col, lw=lwv, alpha=alph, z=4)

for yi, ry in enumerate(row_y):
    for k, nx in enumerate(node_x):
        mc = MOD_COLORS[yi]
        filled = (k == HILITE_K and yi == 1)
        ax.add_patch(
            Circle((nx, ry), 0.52 if not filled else 0.62,
                   facecolor=(BLACK if filled else mc),
                   edgecolor=BLACK, linewidth=1.0, zorder=5)
        )

LEX, LEY, LRX, LRY = node_x[HILITE_K], row_y[1], 63.6, 17.4
LR = 4.6
for dx_sign in (-0.8, 0.8):
    dy_sign = 0.8 * dx_sign / abs(dx_sign)
    plain_line(ax, [
        (LEX + dx_sign * 0.7, LEY + dy_sign),
        (LRX - np.sign(LRX - LEX) * LR * 0.94, LRY + dy_sign * 1.6),
    ], SLATE, lw=0.9, alpha=0.8, z=2)
ax.add_patch(Ellipse((LRX, LRY), 2 * LR, 2 * LR, facecolor="#FDFDFD",
                     edgecolor=SLATE, lw=1.2, zorder=5))

rng = np.random.default_rng(11)
angles = np.array([90, 145, 200, 250, 310, 20, 340]) * np.pi / 180
weights = np.array([2.7, 1.8, 1.1, 0.8, 2.0, 1.4, 0.9])
for ang, wgt, mc in zip(angles, weights,
                        [MOD_COLORS[2], MOD_COLORS[0], MOD_COLORS[3],
                         MOD_COLORS[1], MOD_COLORS[3], MOD_COLORS[0],
                         MOD_COLORS[2]]):
    rr = LR * 0.66
    nb_x = LRX + rr * np.cos(ang)
    nb_y = LRY + rr * np.sin(ang)
    ax.plot([LRX, nb_x], [LRY, nb_y], color=RED_EDGE, lw=wgt,
            alpha=0.55 + 0.09 * wgt, solid_capstyle="round", zorder=6)
    ax.add_patch(Circle((nb_x, nb_y), 0.50, facecolor=mc, edgecolor=BLACK,
                        linewidth=0.9, zorder=7))
ax.add_patch(Circle((LRX, LRY), 0.66, facecolor=BLACK, edgecolor=BLACK,
                    zorder=8))
tex(ax, LRX, LRY + 6.1, r"$e_{ij}=\mathrm{LeakyReLU}\!\left(\mathbf{a}^{\top}[h_i \,\|\, h_j]\right)$",
    FS_SUB - 0.5, BLACK, "normal")
tex(ax, LRX, LRY - 6.3, r"$\alpha_{ij}=\mathrm{softmax}_{j\in\mathcal{N}(i)}\,(e_{ij})$",
    FS_SUB - 0.5, BLACK, "normal")

for lx in (46.2,):
    ax.add_patch(Circle((lx, 2.1), 0.44, facecolor=MOD_COLORS[1],
                        edgecolor=BLACK, lw=0.8, zorder=5))
tex(ax, 49.2, 2.1, r"node $z_{m,i}$", 10.5, GRAY_TXT, "normal", ha="left")
plain_line(ax, [(54.6, 2.1), (57.0, 2.1)], SLATE, lw=1.0, alpha=0.6)
tex(ax, 58.0, 2.1, "within-modal", 10.5, GRAY_TXT, "normal", ha="left")
plain_line(ax, [(64.6, 2.1), (67.0, 2.1)], RED_EDGE, lw=2.2)
tex(ax, 68.0, 2.1, "cross-modal", 10.5, GRAY_TXT, "normal", ha="left")
arrow(ax, (69.3, CY_PANEL), (72.6, CY_PANEL))

# ------------------------------- P4: GAT aggregation -----------------------
tex(ax, 80.0, 33.2, "GAT AGGREGATION", 10.5, GRAY_TXT)
rounded_box(ax, 74.0, 24.0, 12.0, 3.4, "#EFEFEF", BLACK, lw=1.2, r=0.5)
tex(ax, 80.0, 25.7, r"$h = W z$", FS_SUB + 1)
rounded_box(ax, 74.0, 19.0, 12.0, 3.4, RED_FILL, RED_EDGE, lw=1.2, r=0.5)
tex(ax, 79.0, 20.7, "multi-head", FS_SUB)
for i in range(4):
    yy = 19.7 + i * 0.68
    ax.plot([84.6, 85.6], [yy, yy], color=RED_EDGE, lw=1.5,
            solid_capstyle="round", zorder=5)
rounded_box(ax, 74.0, 14.0, 12.0, 3.4, "#EFEFEF", BLACK, lw=1.2, r=0.5)
tex(ax, 80.0, 15.7, r"$\hat z_i=\sum_j \alpha_{ij}\, h_j$", FS_SUB + 1)
rounded_box(ax, 74.0, 8.8, 12.0, 3.4, "#FFFFFF", BLACK, lw=1.0, r=0.5)
tex(ax, 80.0, 10.5, "+ modality embedding\n· relation bias", FS_SUB - 2.2,
    GRAY_TXT, "normal")
arrow(ax, (86.6, 20.7), (89.4, 20.7))

# ------------------------------- P5: reconstruction + residual -------------
tex(ax, 94.5, 33.2, r"$\psi$ RECONSTRUCTION", 10.5, GRAY_TXT)
steps = [r"out\_proj $C'\!\to\!C$", "reshape", r"trilinear $\uparrow$",
         r"$1{\times}1{\times}1$ Conv(+IN)"]
step_y = [26.6, 23.0, 19.4, 15.8]
for s, yy in zip(steps, step_y):
    rounded_box(ax, 89.6, yy - 1.5, 9.8, 3.0, "#EFEFEF", BLACK, lw=1.1,
                r=0.45)
    tex(ax, 94.5, yy, s, FS_SUB - 0.5)
for i in range(len(step_y) - 1):
    arrow(ax, (94.5, step_y[i] - 1.6), (94.5, step_y[i + 1] + 1.7), lw=1.1,
          ms=10)
OPLUS = (94.5, 10.2)
arrow(ax, (94.5, 14.1), (OPLUS[0], OPLUS[1] + 1.8), lw=1.1, ms=10)
glyph_circle(ax, *OPLUS, "+")

res_pts_t = np.linspace(0, 1, 160)
p0 = (11.6, 7.2)
c1, c2 = (34.0, -1.6), (78.0, -1.6)
p3 = (OPLUS[0] - 1.85, OPLUS[1])
bez = ((1 - res_pts_t)[:, None] ** 3 * p0
       + 3 * ((1 - res_pts_t) * res_pts_t ** 2)[:, None] * np.array(c1)
       + 3 * ((1 - res_pts_t) ** 2 * res_pts_t)[:, None] * np.array(c2)
       + (res_pts_t[:, None] ** 3) * p3)
ax.plot(bez[:, 0], bez[:, 1], color="#999999", lw=1.3, alpha=0.9,
        solid_capstyle="round", zorder=2)
ax.annotate("", xy=p3, xytext=(bez[-2, 0], bez[-2, 1]),
            arrowprops=dict(arrowstyle="-|>", color="#999999", lw=1.3,
                            mutation_scale=13), zorder=2)
tex(ax, 28.5, 2.7,
    r"residual path: $\tilde X_m^{\ell} = X_m^{\ell} + \psi(\hat Z_m^{\ell})$",
    FS_SUB - 0.5, "#888888", "normal")

out_sq = [92.6, 96.4]
for cx_off, mc in enumerate(MOD_COLORS):
    rounded_box(ax, out_sq[0] + (cx_off % 2) * 2.4,
                out_sq[1] + (cx_off // 2) * 2.4, 2.1, 2.1, mc, BLACK,
                lw=0.8, r=0.3, z=4)
tex(ax, 96.4, 5.4, r"$\tilde X_m^{\ell}$", FS_SUB + 1.5)
arrow(ax, (OPLUS[0] + 1.85, OPLUS[1]), (92.6, 6.2), lw=1.1, ms=10)

# --------------------------------------------------------------- save ------
out_dir = Path("/Users/azure/DG-CMFNet/Paper/figures")
fig.savefig(out_dir / "fg_gim_detail.pdf")
fig.savefig(out_dir / "fg_gim_detail_preview.png", dpi=300)
print("saved:", out_dir / "fg_gim_detail.pdf")
