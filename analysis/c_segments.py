#!/usr/bin/env python3
"""C. Candidate short segments (3-5 min) for fast development runs.

Wanted: stretches that mix calm windows (nothing new: stopped, or revisiting) with bursts (fast turns,
entering new ground), because only then can a per-window controller beat a fixed stride.

Per 1-s window from a_pose_screen.py (results/a/windows/seq<n>.csv):
  calm   stopped, or revisit_frac >= --calm-revisit (already-seen view), and not turning
  burst  turning, or a calm -> moving-novel transition (start of new ground after a calm stretch)
Per candidate segment (length --minutes, start every --step-s seconds):
  calm_share, burst_count, and contrast = min(calm_share, 1 - calm_share) * bursts per minute.
Picks the best non-overlapping segment(s) per sequence. For sequences with a DAAAM run
(--new-objects seq:path), also reports new objects and the share of zero-new-object windows inside
the segment, and the correlation of each pose signal with new objects per window (is the proxy any good?).

Writes --out/segments.csv (all candidates' best picks) and prints the picks.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--windows-dir", type=Path, required=True, help="results/a/windows")
    p.add_argument("--seqs", default="0,3,4,6,16,21,22")
    p.add_argument("--minutes", type=float, default=4.0)
    p.add_argument("--step-s", type=float, default=30.0)
    p.add_argument("--per-seq", type=int, default=2, help="non-overlapping picks per sequence")
    p.add_argument("--calm-revisit", type=float, default=0.5)
    p.add_argument("--new-objects", action="append", default=[],
                   help="seq:path to new_objects_per_window.csv from b_seq0_headroom.py (repeatable)")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def load_csv(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([r[k] for r in rows]) if k == "location" else
            np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows]) for k in rows[0]}


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    newobj = {}
    for spec in a.new_objects:
        s, _, path = spec.partition(":")
        newobj[int(s)] = load_csv(Path(path))["new_objects"]

    picks = []
    for s in [int(x) for x in a.seqs.split(",")]:
        d = load_csv(a.windows_dir / f"seq{s}.csv")
        n = len(d["window"])
        calm = ((d["stopped"] == 1) | (d["revisit_frac"] >= a.calm_revisit)) & (d["turning"] == 0)
        moving_novel = (d["novel"] == 1) & (d["turning"] == 0)
        burst = (d["turning"] == 1) | (moving_novel & np.r_[False, calm[:-1]])
        if s in newobj:
            no = newobj[s][:n]
            for name, sig in (("turning", d["turning"]), ("stopped", d["stopped"]),
                              ("revisit_frac", d["revisit_frac"]), ("speed", d["speed_mps"]),
                              ("|yaw_rate|", np.abs(d["yaw_rate_dps"])), ("burst", burst)):
                r = np.corrcoef(sig[: len(no)], no)[0, 1]
                print(f"seq {s}: corr(new objects per window, {name}) = {r:+.2f}")
        L = int(round(a.minutes * 60))           # windows are 1 s
        cands = []
        for st in range(0, n - L + 1, int(a.step_s)):
            sl = slice(st, st + L)
            cs = calm[sl].mean()
            bpm = burst[sl].sum() / a.minutes
            c = dict(seq=s, start_s=float(d["t_rel_s"][st]), end_s=float(d["t_rel_s"][st + L - 1] + 1),
                     frame_start=int(d["frame_start"][st]), frame_end=int(d["frame_end"][st + L - 1]),
                     locations="/".join(dict.fromkeys(d["location"][sl])),
                     calm_share=round(cs, 2), bursts_per_min=round(bpm, 1),
                     turning_share=round(d["turning"][sl].mean(), 2),
                     stopped_share=round(d["stopped"][sl].mean(), 2),
                     revisit_share=round(np.nanmean(d["revisit_frac"][sl]), 2),
                     contrast=round(min(cs, 1 - cs) * bpm, 2))
            if s in newobj:
                no = newobj[s][sl]
                c |= dict(new_objects=int(no.sum()), zero_new_share=round((no == 0).mean(), 2),
                          new_cv=round(no.std() / max(no.mean(), 1e-9), 2))
            cands.append(c)
        cands.sort(key=lambda c: -c["contrast"])
        chosen = []
        for c in cands:
            if all(c["end_s"] <= q["start_s"] or c["start_s"] >= q["end_s"] for q in chosen):
                chosen.append(c)
            if len(chosen) == a.per_seq:
                break
        picks += chosen
        for c in chosen:
            print(c)

    keys = sorted({k for c in picks for k in c}, key=lambda k: list(picks[0]).index(k)
                  if k in picks[0] else 99)
    with open(a.out / "segments.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(picks)


if __name__ == "__main__":
    main()
