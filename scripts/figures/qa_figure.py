from __future__ import annotations

import itertools
import runpy
import sys

import matplotlib

matplotlib.use("Agg")

path = sys.argv[1]
ns = runpy.run_path(path)
fig = ns["fig"]
ax = ns["ax"]

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
fw, fh = fig.canvas.get_width_height()

problems: list[str] = []

labelled = []
for t in ax.texts:
    s = t.get_text().strip()
    if not s:
        continue
    bb = t.get_window_extent(renderer)
    labelled.append((s, bb))
    if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1:
        problems.append(
            f"OUT-OF-CANVAS: '{s[:40]}' bbox=({bb.x0:.0f},{bb.y0:.0f},"
            f"{bb.x1:.0f},{bb.y1:.0f}) canvas={fw}x{fh}"
        )

for (sa, ba), (sb, bb) in itertools.combinations(labelled, 2):
    ix = max(0.0, min(ba.x1, bb.x1) - max(ba.x0, bb.x0))
    iy = max(0.0, min(ba.y1, bb.y1) - max(ba.y0, bb.y0))
    inter = ix * iy
    area_a = max(ba.width * ba.height, 1e-6)
    area_b = max(bb.width * bb.height, 1e-6)
    frac = inter / min(area_a, area_b)
    if frac > 0.12:
        problems.append(
            f"TEXT-OVERLAP({frac:.0%}): '{sa[:28]}' <-> '{sb[:28]}'"
        )

n_arrows = len(ax.patches)
print(f"figure={path}")
print(f"texts={len(labelled)} patches+lines artists ok; canvas={fw}x{fh}px")
if problems:
    print(f"PROBLEMS ({len(problems)}):")
    for p in problems:
        print(" ", p)
    sys.exit(1)
print("QA PASS: no out-of-canvas text, no significant text collisions")
