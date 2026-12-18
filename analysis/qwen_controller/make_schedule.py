#!/usr/bin/env python3
"""Turn a set of 1-s windows (e.g. the oracle's) into a frame schedule for a real DAAAM run.

Input: a CSV with a 'window' column (analysis/results/b/oracle_windows_95.csv) and the sequence's
frame timestamps (overview frames.csv; the same timestamps DAAAM's bag carries in its headers).
Output: CSV t_start,t_end (CODa time, seconds), adjacent windows merged. A frame is processed if
t_start <= stamp < t_end for some row; interval edges lie halfway between frames, so rounding in
the ROS header cannot move a frame across an edge.
Read by overrides/daaam_node.py when DAAAM_SCHEDULE points to the file (run.sh: SCHEDULE=...).
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--frames-csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window-frames", type=int, default=10)
    a = p.parse_args()
    t = np.genfromtxt(a.frames_csv, delimiter=",", names=True)["t"]
    n, W = len(t), a.window_frames
    wins = sorted({int(r["window"]) for r in csv.DictReader(open(a.windows))})
    mid = np.r_[t[0] - 0.05, (t[:-1] + t[1:]) / 2, t[-1] + 0.05]      # edge k lies before frame k
    rows = []
    for w in wins:
        s, e = w * W, min((w + 1) * W, n)
        if rows and abs(rows[-1][1] - mid[s]) < 1e-9:
            rows[-1][1] = mid[e]
        else:
            rows.append([mid[s], mid[e]])
    frames = sum(int(((t >= s) & (t < e)).sum()) for s, e in rows)
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t_start", "t_end"])
        for s, e in rows:
            wr.writerow([f"{s:.6f}", f"{e:.6f}"])
    print(f"{len(wins)} windows -> {len(rows)} intervals, {frames} of {n} camera frames ({frames / n:.1%}) -> {a.out}")


if __name__ == "__main__":
    main()
