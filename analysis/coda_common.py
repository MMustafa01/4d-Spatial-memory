"""Shared helpers for the controller-headroom analysis (analysis/*.py).

Pose sources, in order of preference for a sequence <n>:
  1. <poses-dir>/dense_global/<n>.txt   raw CODa file, lines "t x y z qw qx qy qz" (one per cam frame)
  2. <poses-dir>/dense/<n>.txt          same format; per-sequence frame, NOT aligned across sequences
  3. <overview-dir>/seq<n>/frames.csv   written by scripts/sequence_overview.py from (1), or (2) if
                                         (1) is missing; columns frame,t,x,y,z,yaw_deg,... (1 mm, 0.1 deg)
CODa has no dense_global poses for sequences 8, 14, 15 (the UNB routes); the overview jobs fell back
to dense for those (checked in the job logs, 15 Dec 2026). They are marked aligned=False.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NO_DENSE_GLOBAL = {8, 14, 15}           # CODa ships only dense poses for these
QA_SEQS = {0, 3, 4, 6, 16, 21, 22}      # OC-NaVQA (DAAAM data/oc-navqa_data.csv), 30 questions each


def load_poses(seq, poses_dir=None, overview_dir=None):
    """Return dict with t [s], xy [m] (N,2), yaw [deg, unwrapped], source, aligned."""
    seq = int(seq)
    if poses_dir is not None:
        for kind in ("dense_global", "dense"):
            f = Path(poses_dir) / kind / f"{seq}.txt"
            if f.exists():
                P = np.loadtxt(f)
                qw, qx, qy, qz = P[:, 4], P[:, 5], P[:, 6], P[:, 7]
                yaw = np.degrees(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2)))
                return dict(t=P[:, 0], xy=P[:, 1:3], yaw=np.degrees(np.unwrap(np.radians(yaw))),
                            source=str(f), aligned=(kind == "dense_global"))
    if overview_dir is not None:
        f = Path(overview_dir) / f"seq{seq}" / "frames.csv"
        if f.exists():
            d = np.genfromtxt(f, delimiter=",", names=True)
            return dict(t=d["t"], xy=np.c_[d["x"], d["y"]],
                        yaw=np.degrees(np.unwrap(np.radians(d["yaw_deg"]))),
                        source=str(f), aligned=seq not in NO_DENSE_GLOBAL)
    raise FileNotFoundError(f"no poses for sequence {seq}")


def coda_locations():
    """{seq: [(name, start_frame, end_frame_exclusive or None), ...]} from CODa's locations.json."""
    raw = json.load(open(HERE / "meta" / "coda_locations.json"))
    out = {}
    for s, locs in raw.items():
        out[int(s)] = [(name, a, None if b == -1 else b) for name, rngs in locs.items() for a, b in rngs]
    return out


def main_location(seq):
    """Non-Speedway location(s) of a sequence, e.g. 'GDC' or 'Guad+GDC' (Speedway if nothing else)."""
    names = []
    for name, _, _ in sorted(coda_locations()[int(seq)], key=lambda r: r[1]):
        if name != "Speedway" and name not in names:
            names.append(name)
    return "+".join(names) or "Speedway"


def frame_location(seq, n_frames):
    """Per-frame location name."""
    lab = np.array(["?"] * n_frames, dtype=object)
    for name, a, b in coda_locations()[int(seq)]:
        lab[a:(n_frames if b is None else b)] = name
    return lab


def heading_diff(a, b):
    """Absolute heading difference in degrees, in [0, 180]."""
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


def window_index(n_frames, window_frames):
    return np.arange(n_frames) // window_frames
