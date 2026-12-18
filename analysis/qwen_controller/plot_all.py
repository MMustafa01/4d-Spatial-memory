#!/usr/bin/env python3
"""Two-panel recall-vs-frames figure from evaluate.py's curves.csv: Qwen prompts (left), rule gates (right).

Uniform, random and oracle are drawn in grey in both panels as references. Usage:
  python3 plot_all.py <curves.csv> <out prefix>     (writes <prefix>.png and <prefix>.pdf)
"""
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REF = [("random", "Random", dict(color="#ababab", lw=1.6)),
       ("uniform", "Uniform (evenly spread)", dict(color="#6b6b6b", lw=1.6)),
       ("oracle", "Oracle (knows the future)", dict(color="#2b2b2b", lw=1.8, ls="--", marker="o", ms=3.5))]
PANELS = [
    ("Qwen3.5-4B", [("qwen", "v1: images + motion", dict(color="#257de0", lw=2)),
                    ("qwen_strict", "v2: v1, one-word answer", dict(color="#f47230", lw=2)),
                    ("qwen_map", "v3: v1 + map counts", dict(color="#00b894", lw=2))]),
    ("Rules (no model)", [("motion", "Motion (turn rate)", dict(color="#f2a600", lw=2)),
                          ("img_diff", "Image difference", dict(color="#ee7fac", lw=2)),
                          ("hist_diff", "Histogram difference", dict(color="#008a17", lw=2)),
                          ("map_view", "Map: known in view", dict(color="#6a4ce2", lw=2)),
                          ("map_near", "Map: known within 10 m", dict(color="#ec4647", lw=2)),
                          ("combo", "Histogram + map", dict(color="#008a17", lw=2, ls=":"))]),
]


def main():
    src, prefix = sys.argv[1], sys.argv[2]
    cur = defaultdict(lambda: ([], []))
    for r in csv.DictReader(open(src)):
        cur[r["policy"]][0].append(float(r["frames"]))
        cur[r["policy"]][1].append(100 * float(r["recall"]))
    xmax = max(max(f) for k, (f, _) in cur.items() if k != "oracle")
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True)
    for ax, (title, series) in zip(axes, PANELS):
        for k, lab, st in REF + series:
            if k in cur:
                ax.plot(*cur[k], label=lab, **st)
        for y in (90, 95):
            ax.axhline(y, color="#d0d0d0", lw=0.7, zorder=0)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 101)
        ax.grid(axis="y", color="#eeeeee", lw=0.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(f"frames processed (of {int(xmax)})")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.2)
    axes[0].set_ylabel("recall of reference objects (%)")
    fig.suptitle("CODa seq 0: window skip/process policies (offline simulator, optimistic)", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{prefix}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
