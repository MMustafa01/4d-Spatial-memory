#!/usr/bin/env python3
"""Recall vs processed frames for fixed strides, uniform fractional rates and the window oracle.

  python3 analysis/plot_recall.py analysis/results/b   ->  analysis/results/b/recall_vs_frames.png
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = Path(sys.argv[1])
rows = list(csv.DictReader(open(d / "recall_curve.csv")))
S = json.load(open(d / "summary.json"))
tot = S["processed_frames"]
get = lambda m: sorted(((float(r["frames"]) / tot * 100, float(r["recall"]) * 100, r["param"])
                        for r in rows if r["method"] == m))

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE = "#257de0", "#f47230"          # reference palette slots 1, 2
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
ax.grid(color=GRID, lw=1)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

orc = get("oracle_min_windows")
uni = get("uniform")
stp = get("stride")
ax.plot(*zip(*[(x, y) for x, y, _ in uni]), color=ORANGE, lw=2, solid_capstyle="round",
        label="uniform rate (fractional stride)")
ax.plot(*zip(*[(x, y) for x, y, _ in orc]), color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1.5,
        label="oracle: fewest 1-s windows")
ax.scatter([x for x, _, _ in stp], [y for _, y, _ in stp], s=36, color=INK2, edgecolor="white",
           linewidth=1.5, zorder=3, label="integer stride k")
for x, y, k in stp:
    if k in ("1", "2", "3", "5", "10"):
        ax.annotate(f"k={k}", (x, y), xytext=(5, -11), textcoords="offset points", color=INK2, fontsize=8)
ax.axhline(S["target_recall"] * 100, color=INK2, lw=1, ls=(0, (1, 2)))
o, u = S["oracle"], S["best_uniform"]
ax.annotate(f"95% recall: oracle {o['frames']/tot*100:.0f}% of frames,\nuniform {u['frames']/tot*100:.0f}%",
            (o["frames"] / tot * 100, 95), xytext=(8, -42), textcoords="offset points", color=INK, fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlabel(f"frames processed, % of the reference run's {tot} processed frames")
ax.set_ylabel("object recall vs reference run, %")
ax.set_xlim(0, 103)
ax.set_ylim(0, 102)
ax.legend(frameon=False, loc="lower right", labelcolor=INK)
ax.set_title("CODa seq 0: recall vs compute (offline simulator, optimistic: tracker continuity kept)",
             fontsize=9.5, color=INK, loc="left")
fig.tight_layout()
fig.savefig(d / "recall_vs_frames.png")
print(d / "recall_vs_frames.png")
