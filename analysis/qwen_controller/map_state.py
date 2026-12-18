#!/usr/bin/env python3
"""Map-state features per 1-s window from one DAAAM run (seq 0), appended to a scores CSV.

For window w (decision at its first frame, time t_w), the map holds the objects first observed before
t_w (causal: nothing from the future). Object positions: DAAAM's background objects in the run's
dsg.json (final positions), linked by semantic label to corrections.yaml for their first observation.
Robot pose: overview frames.csv (checked 18 Dec: identical to the DSG's agent keyframes, 0 m / 0 deg).

Two variants, both fixed before looking at any result:
  known_in_view   known objects within --view-range m and |bearing| <= --half-fov deg of the heading
  known_nearby    known objects within --near-range m in any direction (does not depend on bearing)
Gate scores: fewer known objects -> higher score (process). Columns added: known_in_view, known_nearby,
map_view_score (= -known_in_view), map_near_score (= -known_nearby), combo_score (mean of the
percentile ranks of hist_diff and map_view_score; no fitting).

Caveat found while building this: at 3-8 m many observations of an object lie behind the robot,
so DAAAM's object positions are only a rough guide for near objects (far ones lie in front, as expected).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--dsg", type=Path, required=True)
    p.add_argument("--corrections", type=Path, required=True)
    p.add_argument("--frames-csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window-frames", type=int, default=10)
    p.add_argument("--view-range", type=float, default=20.0, help="DAAAM depth_ub on CODa")
    p.add_argument("--half-fov", type=float, default=45.0)
    p.add_argument("--near-range", type=float, default=10.0)
    return p.parse_args()


def pct_rank(x):
    r = np.argsort(np.argsort(x, kind="stable")).astype(float)
    return r / (len(x) - 1)


def main():
    a = parse_args()
    d = json.load(open(a.dsg))
    c = yaml.load(open(a.corrections), Loader=yaml.CSafeLoader)
    first = {e["label"]: float(e["temporal_history"]["first_observed"]) for e in c["label_names"]}
    objs = [n["attributes"] for n in d["nodes"] if str(n.get("layer")) == "2" and str(n.get("partition")) == "2"]
    P = np.array([o["position"][:2] for o in objs])
    T = np.array([first[o["semantic_label"]] for o in objs])
    f = np.genfromtxt(a.frames_csv, delimiter=",", names=True)
    t, X, Y, yaw = f["t"], f["x"], f["y"], np.radians(f["yaw_deg"])

    rows = list(csv.DictReader(open(a.scores)))
    for r in rows:
        i = int(r["frame"])
        known = T < t[i]
        dx, dy = P[known, 0] - X[i], P[known, 1] - Y[i]
        dist = np.hypot(dx, dy)
        bear = np.degrees((np.arctan2(dy, dx) - yaw[i] + np.pi) % (2 * np.pi) - np.pi)
        r["known_in_view"] = int(((dist <= a.view_range) & (np.abs(bear) <= a.half_fov)).sum())
        r["known_nearby"] = int((dist <= a.near_range).sum())
        r["map_view_score"] = -r["known_in_view"]
        r["map_near_score"] = -r["known_nearby"]
    hist = np.array([float(r["hist_diff"]) for r in rows])
    mv = np.array([float(r["map_view_score"]) for r in rows])
    combo = (pct_rank(hist) + pct_rank(mv)) / 2
    for r, s in zip(rows, combo):
        r["combo_score"] = round(float(s), 5)
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    kv = np.array([r["known_in_view"] for r in rows])
    kn = np.array([r["known_nearby"] for r in rows])
    print(f"{len(objs)} objects; known_in_view median {np.median(kv)} (max {kv.max()}), "
          f"known_nearby median {np.median(kn)} (max {kn.max()}); wrote {a.out}")


if __name__ == "__main__":
    main()
