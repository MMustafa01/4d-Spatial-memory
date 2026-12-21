#!/usr/bin/env python3
"""B. Headroom of a per-window perception controller on one DAAAM run (CODa seq 0 reference run).

Reads only DAAAM outputs: corrections.yaml (per-track temporal_history: frame_ids, timestamps) and the
sequence's pose timestamps (to map observation timestamps to CODa frame indices and 1-s windows).

Reference objects: tracks with a caption (name != 'unknown') and >= --min-obs observations, i.e. the
objects the full run kept. "Processed frames" are the frames with at least one track observation:
at 1x playback DAAAM keeps up with only part of the camera stream, so the reference is itself subsampled
and every frame count here is in processed frames of the reference run.

Offline simulator: a set of processed frames is chosen; an object survives if at least --min-obs of its
observations fall in chosen frames. Recall = surviving / reference objects.
  stride k   every k-th processed frame (mean over the k start offsets)
  uniform q  share q of processed frames, evenly spread (fractional stride 1/q); the fixed-rate baseline
             for the headroom number, since integer strides jump from 100% to 50% of frames
  oracle     fewest 1-s windows (all processed frames inside a chosen window) reaching a recall target;
             exact integer program (scipy milp / HiGHS)
The simulator is optimistic: skipping frames in a real run breaks Bot-SORT's track continuity
(track_buffer, ReID), so tracks fragment and fewer reach min_obs than here.

Writes to --out: new_objects_per_window.csv, recall_curve.csv, oracle_windows_95.csv, summary.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack, hstack, identity

from coda_common import load_poses


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-out", type=Path, required=True, help="DAAAM output dir with corrections.yaml")
    p.add_argument("--seq", type=int, default=0)
    p.add_argument("--poses-dir", type=Path)
    p.add_argument("--overview-dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window-frames", type=int, default=10)
    p.add_argument("--min-obs", type=int, default=8, help="DAAAM min_obs_per_track")
    p.add_argument("--max-stride", type=int, default=10)
    p.add_argument("--uniform-rates", default="0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,1.0",
                   help="fractional uniform subsampling (keep this share of processed frames, evenly spread)")
    p.add_argument("--target", type=float, default=0.95)
    p.add_argument("--curve-targets", default="0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.98,1.0")
    p.add_argument("--time-limit", type=float, default=120.0, help="s per integer program")
    return p.parse_args()


def load_tracks(run_out, t_frames):
    c = yaml.load(open(run_out / "corrections.yaml"), Loader=yaml.CSafeLoader)
    tracks = []
    for e in c["label_names"]:
        ts = np.asarray(e["temporal_history"]["timestamps"], float)
        idx = np.searchsorted(t_frames, ts)
        idx = np.clip(idx, 0, len(t_frames) - 1)
        left = np.clip(idx - 1, 0, None)
        idx = np.where(np.abs(t_frames[left] - ts) < np.abs(t_frames[idx] - ts), left, idx)
        err = np.abs(t_frames[idx] - ts).max()
        assert err < 1e-3, f"observation timestamp not a camera frame (off by {err:.4f} s)"
        tracks.append(dict(label=e["label"], named=e["name"] != "unknown", frames=np.unique(idx)))
    return tracks


def recall(chosen_mask, ref, min_obs):
    return float(np.mean([chosen_mask[o["frames"]].sum() >= min_obs for o in ref]))


def oracle(C, cost, n_req, time_limit):
    """min cost.x  s.t.  C y-rows: sum_w C[o,w] x_w >= m * y_o ; sum y >= n_req ; x, y binary.
    C is (objects x windows) already capped at m and scaled: C[o,w]/m. Returns chosen windows."""
    n_o, n_w = C.shape
    A1 = hstack([C, -identity(n_o)])                     # C x - y >= 0
    A2 = hstack([csr_matrix((1, n_w)), csr_matrix(np.ones((1, n_o)))])
    A = vstack([A1, A2]).tocsr()
    lb = np.r_[np.zeros(n_o), n_req]
    ub = np.r_[np.full(n_o, np.inf), np.inf]
    res = milp(c=np.r_[cost, np.zeros(n_o)], constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(n_w + n_o), bounds=Bounds(0, 1),
               options=dict(time_limit=time_limit, mip_rel_gap=1e-4))
    if res.x is None:
        raise RuntimeError(res.message)
    gap = getattr(res, "mip_gap", float("nan"))
    return np.flatnonzero(res.x[:n_w] > 0.5), res.status, gap


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    P = load_poses(a.seq, a.poses_dir, a.overview_dir)
    t = P["t"]
    n_frames = len(t)
    W = a.window_frames
    n_win = (n_frames + W - 1) // W
    tracks = load_tracks(a.run_out, t)
    processed = np.zeros(n_frames, bool)
    for o in tracks:
        processed[o["frames"]] = True
    ref = [o for o in tracks if o["named"] and len(o["frames"]) >= a.min_obs]
    named_short = sum(o["named"] and len(o["frames"]) < a.min_obs for o in tracks)
    print(f"{n_frames} frames, {processed.sum()} processed, {len(tracks)} tracks, "
          f"{len(ref)} reference objects ({named_short} captioned with < {a.min_obs} obs left out)")

    # --- new objects per window (first observation of each reference object)
    win_of = np.arange(n_frames) // W
    first_win = np.array([win_of[o["frames"][0]] for o in ref])
    new = np.bincount(first_win, minlength=n_win)
    proc_per_win = np.bincount(win_of, weights=processed, minlength=n_win).astype(int)
    with open(a.out / "new_objects_per_window.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "t_rel_s", "processed_frames", "new_objects"])
        for w in range(n_win):
            wr.writerow([w, round(t[min(w * W, n_frames - 1)] - t[0], 2), proc_per_win[w], new[w]])
    srt = np.sort(new)[::-1]
    gini = 1 - 2 * np.sum(np.cumsum(np.sort(new)) / new.sum()) / n_win + 1 / n_win
    burst = dict(
        windows=int(n_win), windows_with_processing=int((proc_per_win > 0).sum()),
        new_mean=round(float(new.mean()), 2), new_std=round(float(new.std()), 2),
        new_cv=round(float(new.std() / new.mean()), 2), new_max=int(new.max()), gini=round(float(gini), 3),
        zero_share_all=round(float((new == 0).mean()), 3),
        zero_share_processed=round(float((new[proc_per_win > 0] == 0).mean()), 3),
        top10pct_windows_share_of_new=round(float(srt[: max(1, n_win // 10)].sum() / new.sum()), 3))
    print("new objects per window:", burst)

    # --- strides over processed frames
    proc_idx = np.flatnonzero(processed)
    curve = []
    for k in range(1, a.max_stride + 1):
        recs, costs = [], []
        for off in range(k):
            m = np.zeros(n_frames, bool)
            m[proc_idx[off::k]] = True
            recs.append(recall(m, ref, a.min_obs))
            costs.append(m.sum())
        curve.append(dict(method="stride", param=k, frames=float(np.mean(costs)),
                          recall=float(np.mean(recs)), recall_min=float(np.min(recs))))
        print(curve[-1])

    for q in [float(x) for x in a.uniform_rates.split(",")]:
        j = np.arange(len(proc_idx))
        keep = np.floor((j + 1) * q) > np.floor(j * q)
        m = np.zeros(n_frames, bool)
        m[proc_idx[keep]] = True
        curve.append(dict(method="uniform", param=q, frames=float(m.sum()), recall=recall(m, ref, a.min_obs)))
        print(curve[-1])

    # --- oracle over windows
    rows, cols, vals = [], [], []
    for i, o in enumerate(ref):
        w, cnt = np.unique(win_of[o["frames"]], return_counts=True)
        rows += [i] * len(w)
        cols += list(w)
        vals += list(np.minimum(cnt, a.min_obs) / a.min_obs)
    C = csr_matrix((vals, (rows, cols)), shape=(len(ref), n_win))
    targets = sorted({float(x) for x in a.curve_targets.split(",")} | {a.target})
    oracle95 = None
    for tgt in targets:
        n_req = int(np.ceil(tgt * len(ref) - 1e-9))
        for obj in ("windows", "frames") if tgt == a.target else ("windows",):
            cost = np.ones(n_win) if obj == "windows" else proc_per_win.astype(float)
            chosen, status, gap = oracle(C, cost, n_req, a.time_limit)
            m = np.isin(win_of, chosen) & processed
            r = dict(method=f"oracle_min_{obj}", param=tgt, frames=float(m.sum()), windows=len(chosen),
                     recall=recall(m, ref, a.min_obs), solver_status=int(status),
                     mip_gap=float(gap) if gap is not None else None)
            curve.append(r)
            print(r, flush=True)
            if tgt == a.target and obj == "windows":
                oracle95 = r
                with open(a.out / "oracle_windows_95.csv", "w", newline="") as f:
                    wr = csv.writer(f)
                    wr.writerow(["window", "t_rel_s"])
                    for w in chosen:
                        wr.writerow([w, round(t[w * W] - t[0], 2)])

    with open(a.out / "recall_curve.csv", "w", newline="") as f:
        keys = ["method", "param", "frames", "windows", "recall", "recall_min", "solver_status", "mip_gap"]
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(curve)

    ok = [c for c in curve if c["method"] == "stride" and c["recall"] >= a.target]
    best = max(ok, key=lambda c: c["param"])
    okq = [c for c in curve if c["method"] == "uniform" and c["recall"] >= a.target]
    bestq = min(okq, key=lambda c: c["frames"])
    summary = dict(
        run_out=str(a.run_out), pose_source=P["source"], frames=n_frames,
        processed_frames=int(processed.sum()), tracks=len(tracks), reference_objects=len(ref),
        captioned_below_min_obs=int(named_short), new_objects_per_window=burst,
        target_recall=a.target, best_stride=best, best_uniform=bestq, oracle=oracle95,
        headroom_vs_stride_frames_saved=round(1 - oracle95["frames"] / best["frames"], 3),
        headroom_vs_uniform_frames_saved=round(1 - oracle95["frames"] / bestq["frames"], 3),
        uniform_over_oracle_frames=round(bestq["frames"] / oracle95["frames"], 2),
        note="optimistic: the simulator keeps track identities across skipped frames")
    json.dump(summary, open(a.out / "summary.json", "w"), indent=2)
    print(json.dumps({k: summary[k] for k in ("best_stride", "best_uniform", "oracle",
                                                    "headroom_vs_stride_frames_saved",
                                                    "headroom_vs_uniform_frames_saved")}, indent=1))


if __name__ == "__main__":
    main()
