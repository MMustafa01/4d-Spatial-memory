#!/usr/bin/env python3
"""A. Pose-only screen of CODa sequences: where could a perception controller save compute?

Per 1-s window (default 10 frames, the controller's decision step) and per sequence:
  stopped     window speed < --stop-speed (net x-y displacement over the window / its duration)
  turning     |window yaw rate| > --turn-rate (unwrapped yaw change over the window / duration)
  revisit     share of poses within --revisit-radius m (x-y) and --revisit-heading deg of a pose of
              the same sequence more than --revisit-gap s earlier
  overlap     share of poses within the same radius/heading of any pose of the previous sequence at
              the same location (CODa locations.json, Speedway ignored; same location set preferred,
              else any shared location), and of any earlier sequence.
              Only for sequences with dense_global poses (8, 14, 15 have none: n/a).
  novel       window is moving (not stopped) and less than half its poses are revisits

Writes to --out:
  windows/seq<n>.csv   one row per window (for picking segments, c_segments.py)
  summary.csv, summary.md   one row per sequence

Example (laptop, overview frames.csv as pose source; seq 20 needs raw poses via --poses-dir):
  python3 analysis/a_pose_screen.py --overview-dir ../overview --out analysis/results/a
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from coda_common import (QA_SEQS, heading_diff, load_poses, main_location, frame_location)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--poses-dir", type=Path, help="CODa poses/ folder (dense_global/<n>.txt, dense/<n>.txt)")
    p.add_argument("--overview-dir", type=Path, help="folder with seq<n>/frames.csv from sequence_overview.py")
    p.add_argument("--seqs", default="0,3,4,6,16,21,22",
                   help="default: the OC-NaVQA sequences; e.g. 0-22 for all")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window-frames", type=int, default=10)
    p.add_argument("--stop-speed", type=float, default=0.1, help="m/s")
    p.add_argument("--turn-rate", type=float, default=20.0, help="deg/s")
    p.add_argument("--revisit-radius", type=float, default=3.0, help="m")
    p.add_argument("--revisit-heading", type=float, default=45.0, help="deg")
    p.add_argument("--revisit-gap", type=float, default=60.0, help="s")
    p.add_argument("--novel-max-revisit", type=float, default=0.5,
                   help="a moving window is 'novel' if its revisit share is below this")
    return p.parse_args()


def parse_seqs(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def near_mask(xy, yaw, tree_xy, ref_yaw, radius, max_dh, ref_t=None, t=None, gap=None):
    """Per pose: is there a reference pose within radius and heading max_dh (and >= gap s earlier)?"""
    hit = np.zeros(len(xy), bool)
    for i, nb in enumerate(tree_xy.query_ball_point(xy, r=radius)):
        if not nb:
            continue
        nb = np.asarray(nb)
        if gap is not None:
            nb = nb[t[i] - ref_t[nb] > gap]
            if nb.size == 0:
                continue
        hit[i] = bool((heading_diff(ref_yaw[nb], yaw[i]) < max_dh).any())
    return hit


def windows(P, W):
    """Window table: first/last frame, speed, yaw rate."""
    n = len(P["t"])
    starts = np.arange(0, n, W)
    rows = []
    for a in starts:
        b = min(a + W, n) - 1
        if b <= a:
            continue
        dt = P["t"][b] - P["t"][a]
        if dt <= 0:
            continue
        rows.append((a, b, np.linalg.norm(P["xy"][b] - P["xy"][a]) / dt,
                     (P["yaw"][b] - P["yaw"][a]) / dt))
    return rows


def main():
    a = parse_args()
    (a.out / "windows").mkdir(parents=True, exist_ok=True)
    seqs = parse_seqs(a.seqs)
    poses, trees, missing = {}, {}, []
    for s in seqs:
        try:
            poses[s] = load_poses(s, a.poses_dir, a.overview_dir)
            trees[s] = cKDTree(poses[s]["xy"])
        except FileNotFoundError:
            missing.append(s)
    locs = {s: set(main_location(s).split("+")) for s in seqs}

    summary = []
    for s in sorted(poses):
        P = poses[s]
        n = len(P["t"])
        yaw_wrapped = P["yaw"] % 360.0
        rev = near_mask(P["xy"], yaw_wrapped, trees[s], yaw_wrapped, a.revisit_radius,
                        a.revisit_heading, ref_t=P["t"], t=P["t"], gap=a.revisit_gap)
        # previous sequence at an overlapping location, and all earlier sequences (aligned poses only)
        prev = None
        ov_prev = ov_any = None
        if P["aligned"]:
            earlier = [q for q in sorted(poses) if q < s and poses[q]["aligned"]]
            # prefer the same location set (e.g. Guad), else any shared location (e.g. Guad+GDC)
            same = [q for q in earlier if locs[q] == locs[s]] or \
                   [q for q in earlier if locs[q] & locs[s] - {"Speedway"}]
            prev = same[-1] if same else None
            if prev is not None:
                Q = poses[prev]
                ov_prev = near_mask(P["xy"], yaw_wrapped, trees[prev], Q["yaw"] % 360.0,
                                    a.revisit_radius, a.revisit_heading)
            if earlier:
                ov_any = np.zeros(n, bool)
                for q in earlier:
                    ov_any |= near_mask(P["xy"], yaw_wrapped, trees[q], poses[q]["yaw"] % 360.0,
                                        a.revisit_radius, a.revisit_heading)
        floc = frame_location(s, n)

        W = windows(P, a.window_frames)
        rows = []
        for w, (f0, f1, v, yr) in enumerate(W):
            sl = slice(f0, f1 + 1)
            r = dict(window=w, frame_start=f0, frame_end=f1,
                     t_rel_s=round(P["t"][f0] - P["t"][0], 2), location=floc[f0],
                     speed_mps=round(v, 3), yaw_rate_dps=round(yr, 2),
                     stopped=int(v < a.stop_speed), turning=int(abs(yr) > a.turn_rate),
                     revisit_frac=round(rev[sl].mean(), 2),
                     overlap_prev_frac="" if ov_prev is None else round(ov_prev[sl].mean(), 2))
            r["novel"] = int(not r["stopped"] and r["revisit_frac"] < a.novel_max_revisit)
            rows.append(r)
        with open(a.out / "windows" / f"seq{s}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)

        pct = lambda x: round(100.0 * float(np.mean(x)), 1)
        summary.append(dict(
            seq=s, location=main_location(s), qa="yes" if s in QA_SEQS else "no",
            frames=n, minutes=round((P["t"][-1] - P["t"][0]) / 60, 1),
            poses="dense_global" if P["aligned"] else "dense (unaligned)",
            stopped_pct=pct([r["stopped"] for r in rows]),
            turning_pct=pct([r["turning"] for r in rows]),
            revisit_pct=pct(rev),
            novel_pct=pct([r["novel"] for r in rows]),
            prev_same_loc=prev if prev is not None else "",
            overlap_prev_pct=pct(ov_prev) if ov_prev is not None else "",
            overlap_any_earlier_pct=pct(ov_any) if ov_any is not None else ""))
        print(summary[-1], flush=True)

    with open(a.out / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)
    cols = list(summary[0])
    with open(a.out / "summary.md", "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in summary:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
        f.write(f"\nParameters: {vars(a)}\nMissing poses: {missing}\n")
    if missing:
        print("missing poses for", missing)


if __name__ == "__main__":
    main()
