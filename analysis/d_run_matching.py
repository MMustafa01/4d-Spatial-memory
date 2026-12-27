#!/usr/bin/env python3
"""D. Match the objects of two DAAAM runs on the same bag, per window of sequence time.

Use: run-to-run agreement of DAAAM at 1x (noise check, lookup-table plan step 1), and later each sweep
run against the reference run (step 3). Reads only each run's DAAAM output dsg.json
(output/coda/out_*/dsg.json; hydra/*/dsg.json has no captions and is refused).

Objects: layer-2 nodes in partition 0 (Khronos objects) and partition 2 (DAAAM background objects) that
have a caption (metadata.description) and at least --min-obs observations
(metadata.temporal_history.observation_count). Position: node attribute `position` (world frame).
First seen: metadata.temporal_history.first_observed (bag time, s). Both object kinds carry it; the
node attribute first_observed_ns is empty for background objects, so it is not used.

Matching: one-to-one, over the whole run (not per window, so an object first seen a little later in one
run still matches): the largest number of pairs closer than --max-dist, then the smallest total
centroid distance (scipy linear_sum_assignment with a large cost for farther pairs).

Windows are in sequence time, not DAAAM's caption window: DAAAM counts its 120-frame caption window in
processed frames (frame_count in orchestrator.process_frame), which at 1x spans a different stretch of
the sequence in every run and every configuration. Window w covers [t0 + w*W, t0 + (w+1)*W). An object
belongs to the window of its first observation in the run taken as reference. t0 is the CODa timestamp
of --start-frame (with --seq and --overview-dir or --poses-dir), or --t0, else the earliest first
observation in the two runs.

Per window: reference objects, matched, recall = matched / reference, in both directions (A as
reference, then B). Go/no-go (lookup plan): median per-window recall A->B over windows with at least
--min-ref reference objects, against --go-threshold.

Checks printed with the result: recall per object kind (Khronos objects get their position from Hydra's
reconstruction, background objects from DAAAM's mask centroid, and the split between them moves with
how many frames Hydra integrated); caption word overlap of matched pairs against random pairs; and,
with --seq, the share of objects in front of / behind the robot at their closest observation, with a
warning above 10 % behind (run 29561311's background objects: 22 %, i.e. wrong positions).

Caveats: recall here is agreement between two runs, not correctness. Positions come from one median
depth per mask, so the same object can sit more than a metre apart in two runs. Calibration, 26 Dec
2026 (seq 0 queue-fix runs, 1x vs 0.5x): share of matched pairs with > 20 % caption words in common is
80 % under 0.25 m, 57 % at 0.5-1 m, 41 % at 1.5-2 m, 28 % at 2-3 m; recall was 71 % at 1 m and 87 % at
2 m. So the 1 m default keeps mostly true matches but understates agreement: read the --dist-sweep
line next to the go/no-go. A window with few reference objects has a noisy recall (see n_ref).

Range-dependent tolerance (default with --seq, 27 Dec 2026): a pair matches if its distance is at most
min(--max-dist-cap, --max-dist + --range-slope * r), r = mean of the two objects' range from the robot at
their closest observation. Why: in two seq 3 split runs at 0.25x (29724030/31, 99 % shared frames), recall
at 1 m fell with range (0.91 within 3 m, 0.78 at 10-20 m, 0.66 beyond 20 m); the 90th percentile of the
pair distance was 0.85 m at 0-3 m, 1.2 m at 3-6 m, 1.6-1.9 m beyond 6 m (seq 0 1x vs 0.5x: 1.4-2.2 m).
1 m + 0.05 r, capped at 2 m, follows that roughly. The slope was read off that same pair, so check it on
an independent pair before trusting a go. --range-slope 0 gives the fixed --max-dist.

Writes to --out: windows.csv, pairs.csv, summary.json (and prints the summary).
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from coda_common import load_poses

PARTITIONS = {"all": (0, 2), "khronos": (0,), "background": (2,)}
PART_NAME = {0: "khronos", 2: "background"}
FAR = 1e6   # cost of a pair beyond --max-dist; larger than any sum of real distances
STOP = set("the and with its has have are for from that this which into onto over under near".split())


def words(s):
    return {w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOP}


def caption_agreement(desc_a, desc_b, ia, ib, seed=0):
    """Median word-set Jaccard of matched captions, against randomly paired captions of the same runs.
    A sanity check that matches are the same objects, not a metric: DAM words the same object
    differently from different views."""
    if len(ia) == 0:
        return None
    wa, wb = [words(s) for s in desc_a], [words(s) for s in desc_b]
    jac = lambda x, y: len(x & y) / max(1, len(x | y))
    rnd = np.random.default_rng(seed).permutation(len(wb))[:len(ia)] if len(wb) >= len(ia) else \
        np.random.default_rng(seed).integers(0, len(wb), len(ia))
    return dict(matched_median=round(float(np.median([jac(wa[i], wb[j]) for i, j in zip(ia, ib)])), 3),
                random_median=round(float(np.median([jac(wa[i], wb[j]) for i, j in zip(ia, rnd)])), 3))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-a", type=Path, required=True, help="dsg.json, or a run/output folder holding one")
    p.add_argument("--run-b", type=Path, required=True, help="dsg.json, or a run/output folder holding one")
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window-s", type=float, default=12.0, help="window length; 12 s = 120 camera frames")
    p.add_argument("--max-dist", type=float, default=1.0, help="m, largest centroid distance of a match")
    p.add_argument("--range-slope", type=float, default=0.05, help="m of tolerance per m of range from the "
                   "robot (needs --seq); 0 = fixed --max-dist")
    p.add_argument("--max-dist-cap", type=float, default=2.0, help="m, largest tolerance with --range-slope")
    p.add_argument("--dist-sweep", default="0.25,0.5,1,2,3", help="m, thresholds for the sensitivity lines")
    p.add_argument("--min-obs", type=int, default=8, help="DAAAM min_obs_per_track")
    p.add_argument("--objects", choices=sorted(PARTITIONS), default="all")
    p.add_argument("--min-ref", type=int, default=3, help="windows with fewer reference objects are "
                   "listed but left out of the per-window statistics")
    p.add_argument("--go-threshold", type=float, default=0.9)
    p.add_argument("--seq", type=int, help="CODa sequence, for t0 from its timestamps")
    p.add_argument("--start-frame", type=int, default=0, help="first CODa frame of the bag (seq 3 split: 9400)")
    p.add_argument("--overview-dir", type=Path)
    p.add_argument("--poses-dir", type=Path)
    p.add_argument("--t0", type=float, help="window origin in bag time [s]; overrides --seq")
    return p.parse_args()


def find_dsg(path):
    path = Path(path)
    if path.is_file():
        found = [path]
    else:
        found = [path / "dsg.json"] if (path / "dsg.json").is_file() else \
            sorted(f for f in path.rglob("out_*/dsg.json") if "hydra" not in f.parts)
    if len(found) != 1:
        raise SystemExit(f"{path}: expected one DAAAM dsg.json, found {[str(f) for f in found]}")
    if "hydra" in found[0].parts:
        raise SystemExit(f"{found[0]}: Hydra's dsg.json has no captions; use output/coda/out_*/dsg.json")
    return found[0]


def load_objects(path, min_obs, which):
    d = json.load(open(path))
    keep, skipped = [], Counter()
    for n in d["nodes"]:
        if n.get("layer") != 2 or n.get("partition") not in PARTITIONS[which]:
            continue
        a = n["attributes"]
        md = a.get("metadata") or {}
        th = md.get("temporal_history") or {}
        if not md.get("description"):
            skipped["no caption"] += 1
        elif "first_observed" not in th:
            skipped["no temporal_history"] += 1
        elif th.get("observation_count", len(th.get("timestamps", []))) < min_obs:
            skipped[f"fewer than {min_obs} observations"] += 1
        else:
            keep.append(dict(id=n["id"], partition=n["partition"], label=a["semantic_label"],
                             pos=a["position"], first=th["first_observed"],
                             n_obs=th.get("observation_count", len(th["timestamps"])),
                             ts=np.asarray(th.get("timestamps", [th["first_observed"]]), float),
                             desc=md["description"]))
    if not keep:
        raise SystemExit(f"{path}: no captioned objects (is this DAAAM's dsg.json?)")
    return dict(path=str(path), n=len(keep), skipped=dict(skipped),
                id=np.array([o["id"] for o in keep]), partition=np.array([o["partition"] for o in keep]),
                pos=np.array([o["pos"] for o in keep], float), first=np.array([o["first"] for o in keep]),
                ts=[o["ts"] for o in keep], desc=[o["desc"] for o in keep])


def closest_obs(O, P):
    """Per object: range [m] and bearing [deg, 0 = straight ahead] from the robot at its closest observation."""
    t, xy, yaw = P["t"], P["xy"], np.radians(P["yaw"])
    rng, bear = np.zeros(O["n"]), np.zeros(O["n"])
    for k in range(O["n"]):
        i = np.clip(np.searchsorted(t, O["ts"][k]), 0, len(t) - 1)
        d = O["pos"][k, :2] - xy[i]
        r = np.hypot(d[:, 0], d[:, 1])
        j = np.argmin(r)
        rng[k] = r[j]
        bear[k] = np.abs(np.degrees(np.angle(np.exp(1j * (np.arctan2(d[j, 1], d[j, 0]) - yaw[i[j]])))))
    return rng, bear


def position_check(O, P):
    """Share of objects in front of / behind the robot at their closest observation (CODa cam0 looks
    forward). Found 26 Dec 2026: run 29561311 (seq 0, 1x, no queue fix) has 22 % of its background
    objects behind the robot, against 0-1 % for Khronos objects and for the queue-fix run, so its
    background positions are wrong and centroid matching against it measures that, not run-to-run noise."""
    _, b = closest_obs(O, P)
    front, behind = b < 60, b > 120
    return {PART_NAME[p]: dict(objects=int((O["partition"] == p).sum()),
                               in_front=round(float(front[O["partition"] == p].mean()), 3),
                               behind=round(float(behind[O["partition"] == p].mean()), 3))
            for p in np.unique(O["partition"])}


def match(D, max_dist):
    """max_dist: a number, or a matrix of per-pair tolerances shaped like D."""
    r, c = linear_sum_assignment(np.where(D <= max_dist, D, FAR))
    ok = D[r, c] <= np.broadcast_to(max_dist, D.shape)[r, c]
    return r[ok], c[ok]


def window_stats(win_ref, matched, n_win, min_ref):
    n = np.bincount(win_ref, minlength=n_win)
    m = np.bincount(win_ref, weights=matched, minlength=n_win).astype(int)
    rec = np.divide(m, n, out=np.full(n_win, np.nan), where=n > 0)
    use = n >= min_ref
    r = rec[use]
    stats = dict(windows_used=int(use.sum()), windows_total=int((n > 0).sum()),
                 median=float(np.median(r)) if r.size else None,
                 p25=float(np.percentile(r, 25)) if r.size else None,
                 min=float(r.min()) if r.size else None)
    return n, m, rec, stats


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    A = load_objects(find_dsg(a.run_a), a.min_obs, a.objects)
    B = load_objects(find_dsg(a.run_b), a.min_obs, a.objects)

    P = load_poses(a.seq, a.poses_dir, a.overview_dir) if a.seq is not None else None
    pos_check = {a.label_a: position_check(A, P), a.label_b: position_check(B, P)} if P is not None else None
    if a.t0 is not None:
        t0, t0_src = a.t0, "--t0"
    elif P is not None:
        t0, t0_src = float(P["t"][a.start_frame]), f"seq {a.seq} frame {a.start_frame} timestamp"
    else:
        t0, t0_src = float(min(A["first"].min(), B["first"].min())), "earliest first observation (no --seq/--t0)"
    W = a.window_s
    win_a = np.floor((A["first"] - t0) / W).astype(int)
    win_b = np.floor((B["first"] - t0) / W).astype(int)
    if min(win_a.min(), win_b.min()) < 0:
        raise SystemExit(f"objects first seen before t0 ({t0_src}): wrong --seq/--start-frame/--t0?")
    n_win = int(max(win_a.max(), win_b.max())) + 1

    D = cdist(A["pos"], B["pos"])
    if P is not None and a.range_slope > 0:
        rA, rB = closest_obs(A, P)[0], closest_obs(B, P)[0]
        T = np.minimum(a.max_dist_cap, a.max_dist + a.range_slope * (rA[:, None] + rB[None, :]) / 2)
        tol_txt = f"min({a.max_dist_cap:g}, {a.max_dist:g} + {a.range_slope:g} * range) m"
    else:
        if a.range_slope > 0:
            print("range-dependent tolerance needs --seq; using the fixed --max-dist")
        T, tol_txt = a.max_dist, f"{a.max_dist:g} m"
    ia, ib = match(D, T)
    matched_a = np.zeros(A["n"], bool); matched_a[ia] = True
    matched_b = np.zeros(B["n"], bool); matched_b[ib] = True
    nA, mA, recA, stA = window_stats(win_a, matched_a, n_win, a.min_ref)
    nB, mB, recB, stB = window_stats(win_b, matched_b, n_win, a.min_ref)
    near_ab = (D <= T).sum(1)   # objects of B near each object of A (fragmentation, not 1:1)
    near_ba = (D <= T).sum(0)

    with open(a.out / "windows.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "t_start_s", "t_end_s", f"n_{a.label_a}", f"matched_{a.label_a}",
                     f"recall_{a.label_a}_in_{a.label_b}", f"n_{a.label_b}", f"matched_{a.label_b}",
                     f"recall_{a.label_b}_in_{a.label_a}", f"used_min_ref_{a.min_ref}"])
        for w in range(n_win):
            wr.writerow([w, round(w * W, 2), round((w + 1) * W, 2), nA[w], mA[w],
                         "" if np.isnan(recA[w]) else round(recA[w], 4), nB[w], mB[w],
                         "" if np.isnan(recB[w]) else round(recB[w], 4), int(nA[w] >= a.min_ref)])
    with open(a.out / "pairs.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id_a", "id_b", "dist_m", "first_a_rel_s", "first_b_rel_s", "window_a", "window_b",
                     "partition_a", "partition_b", "desc_a", "desc_b"])
        for i, j in sorted(zip(ia, ib), key=lambda p: A["first"][p[0]]):
            wr.writerow([A["id"][i], B["id"][j], round(D[i, j], 3), round(A["first"][i] - t0, 2),
                         round(B["first"][j] - t0, 2), win_a[i], win_b[j], A["partition"][i],
                         B["partition"][j], A["desc"][i][:100], B["desc"][j][:100]])

    sweep = []
    for th in [float(x) for x in a.dist_sweep.split(",")]:
        sa, sb = match(D, th)
        ma = np.zeros(A["n"], bool); ma[sa] = True
        sweep.append(dict(max_dist=th, recall_a_in_b=round(float(ma.mean()), 4),
                          median_window_recall_a_in_b=window_stats(win_a, ma, n_win, a.min_ref)[3]["median"]))
    dt = B["first"][ib] - A["first"][ia]
    go = stA["median"] is not None and stA["median"] >= a.go_threshold
    # Khronos objects take their position from Hydra's reconstruction, background objects (filtered by
    # Hydra) from DAAAM's mask centroid; the split moves with how many frames Hydra integrated.
    by_part = {PART_NAME[p]: dict(objects_a=int((A["partition"] == p).sum()),
                                  objects_b=int((B["partition"] == p).sum()),
                                  recall_a_in_b=round(float(matched_a[A["partition"] == p].mean()), 4)
                                  if (A["partition"] == p).any() else None)
               for p in PARTITIONS[a.objects]}
    captions = caption_agreement(A["desc"], B["desc"], ia, ib)
    summary = dict(
        run_a=dict(label=a.label_a, dsg=A["path"], objects=A["n"], skipped=A["skipped"]),
        run_b=dict(label=a.label_b, dsg=B["path"], objects=B["n"], skipped=B["skipped"]),
        settings=dict(window_s=W, tolerance=tol_txt, max_dist_m=a.max_dist, range_slope=a.range_slope,
                      max_dist_cap_m=a.max_dist_cap, min_obs=a.min_obs, objects=a.objects,
                      min_ref=a.min_ref, t0=t0, t0_source=t0_src, windows=n_win),
        matched_pairs=int(len(ia)),
        recall_a_in_b=round(float(matched_a.mean()), 4), recall_b_in_a=round(float(matched_b.mean()), 4),
        per_window_a_in_b=stA, per_window_b_in_a=stB,
        match_distance_m=dict(median=round(float(np.median(D[ia, ib])), 3),
                              p90=round(float(np.percentile(D[ia, ib], 90)), 3)) if len(ia) else None,
        first_seen_shift_s=dict(median_abs=round(float(np.median(np.abs(dt))), 2),
                                share_other_window=round(float(np.mean(win_a[ia] != win_b[ib])), 4))
        if len(ia) else None,
        by_partition=by_part,
        caption_jaccard=captions,
        position_check=pos_check,
        b_objects_near_matched_a=round(float(near_ab[matched_a].mean()), 3) if matched_a.any() else None,
        a_objects_near_matched_b=round(float(near_ba[matched_b].mean()), 3) if matched_b.any() else None,
        dist_sweep=sweep,
        go_no_go=dict(threshold=a.go_threshold, median_window_recall_a_in_b=stA["median"],
                      verdict="go" if go else "no-go"),
    )
    json.dump(summary, open(a.out / "summary.json", "w"), indent=2)

    print(f"{a.label_a}: {A['n']} objects {A['skipped']}\n{a.label_b}: {B['n']} objects {B['skipped']}")
    print(f"t0: {t0_src}; {n_win} windows of {W:g} s; match <= {tol_txt}: {len(ia)} pairs, "
          f"median distance {summary['match_distance_m']['median'] if len(ia) else '-'} m")
    for lab, rec, st in ((f"{a.label_a} in {a.label_b}", summary["recall_a_in_b"], stA),
                         (f"{a.label_b} in {a.label_a}", summary["recall_b_in_a"], stB)):
        print(f"recall {lab}: overall {rec:.3f}; per window (n_ref >= {a.min_ref}, {st['windows_used']}/"
              f"{st['windows_total']} windows) median {st['median']}, p25 {st['p25']}, min {st['min']}")
    if len(ia):
        print(f"first seen in the other run: median |shift| {summary['first_seen_shift_s']['median_abs']} s, "
              f"{summary['first_seen_shift_s']['share_other_window']:.1%} of pairs in another window")
    print("by object kind:", "; ".join(f"{k} {v['objects_a']}/{v['objects_b']} objects, recall {v['recall_a_in_b']}"
                                       for k, v in by_part.items()))
    if captions:
        print(f"caption word overlap (Jaccard) of matched pairs: median {captions['matched_median']} "
              f"vs {captions['random_median']} for random pairs")
    print("distance sweep (fixed tolerance):", ", ".join(f"{s['max_dist']:g} m -> {s['recall_a_in_b']:.3f} "
                                       f"(window median {s['median_window_recall_a_in_b']})" for s in sweep))
    bad = []
    if pos_check:
        for run, parts in pos_check.items():
            print(f"position check {run}: " + "; ".join(f"{k} {v['in_front']:.0%} in front, {v['behind']:.0%} behind"
                                                       for k, v in parts.items()))
            bad += [f"{run} {k}" for k, v in parts.items() if v["behind"] > 0.10]
    else:
        print("position check skipped (needs --seq with --overview-dir or --poses-dir)")
    print(f"go/no-go: median per-window recall {stA['median']} vs {a.go_threshold} -> {summary['go_no_go']['verdict']}")
    if bad:
        print(f"WARNING: more than 10 % of objects behind the robot in {', '.join(bad)}: positions look wrong, "
              "so low recall may come from them; rerun with --objects khronos or fix the run first")
    print(f"wrote {a.out}/windows.csv, pairs.csv, summary.json")


if __name__ == "__main__":
    main()
