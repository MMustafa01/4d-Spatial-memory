#!/usr/bin/env python3
"""Compare window-level skip/process policies on one DAAAM run with the offline simulator (seq 0).

Inputs: score_windows.py's scores.csv, the run's corrections.yaml (same as b_seq0_headroom.py), the
sequence poses (overview frames.csv) and B's recall_curve.csv (oracle points).

Policies with a score (Qwen p_yes, image difference, histogram difference, turn rate) are swept over
their threshold: process the top-k windows by score, k = 1..n. Uniform = k evenly spread windows;
random = k random windows (mean of --draws). Cost = processed frames of the reference run inside the
chosen windows. Recall as in b_seq0_headroom.py (object survives with >= min_obs observations).
Ranking quality vs labels (window brings >= 1 new reference object): ROC-AUC and average precision.

Writes to --out: curves.csv, table.csv, summary.json, recall_vs_frames.{png,pdf}
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coda_common import load_poses                      # noqa: E402
from b_seq0_headroom import load_tracks                  # noqa: E402

SCORES = [("qwen", "p_yes", "Qwen3.5-4B (prompt v1)"),
          ("qwen_strict", "p_yes_strict", "Qwen3.5-4B (prompt v2, one word)"),
          ("qwen_map", "p_yes_map", "Qwen3.5-4B (prompt v3, + map counts)"), ("img_diff", "img_diff", "Image difference"),
          ("hist_diff", "hist_diff", "Histogram difference"),
          ("map_view", "map_view_score", "Map state: known objects in view"),
          ("map_near", "map_near_score", "Map state: known objects within 10 m"),
          ("combo", "combo_score", "Histogram + map state (rank mean)"), ("motion", "ang", "Motion gate (turn rate)")]
COLORS = {"qwen": "#257de0", "qwen_strict": "#6a4ce2", "qwen_map": "#0e3d7e", "img_diff": "#f47230", "hist_diff": "#00b894", "motion": "#f2a600",
          "map_view": "#008a17", "map_near": "#ec4647", "combo": "#ee7fac", "uniform": "#6b6b6b", "random": "#ababab", "oracle": "#2b2b2b"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--run-out", type=Path, required=True)
    p.add_argument("--overview-dir", type=Path, required=True)
    p.add_argument("--b-results", type=Path, required=True)
    p.add_argument("--timing", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seq", type=int, default=0)
    p.add_argument("--window-frames", type=int, default=10)
    p.add_argument("--min-obs", type=int, default=8)
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--targets", default="0.9,0.95")
    p.add_argument("--on-time", type=int, default=1,
                   help="windows processed per pick (a pick of window w also processes w+1..w+on_time-1); "
                        "exploratory, added 18 Dec after the oracle was seen to pick runs of ~2 windows")
    p.add_argument("--frontend-ms", type=float, default=96.1, help="FastSAM 26.5 + tracker 69.6 ms (A40, run 29561311)")
    return p.parse_args()


def auc(score, y):
    r = np.argsort(np.argsort(score, kind="stable")) + 1.0
    # average ranks for ties
    for v in np.unique(score):
        m = score == v
        r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def avg_precision(score, y):
    o = np.argsort(-score, kind="stable")
    hits = y[o].astype(float)
    prec = np.cumsum(hits) / np.arange(1, len(y) + 1)
    return float((prec * hits).sum() / hits.sum())


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.scores)))
    S = {k: np.array([float(r[col]) if r.get(col) not in (None, "", "nan") else np.nan for r in rows])
         for k, col, _ in SCORES}
    t = load_poses(a.seq, overview_dir=a.overview_dir)["t"]
    n_frames, W = len(t), a.window_frames
    n_win = (n_frames + W - 1) // W
    assert len(rows) == n_win, f"{len(rows)} scored windows, expected {n_win}"
    tracks = load_tracks(a.run_out, t)
    processed = np.zeros(n_frames, bool)
    for o in tracks:
        processed[o["frames"]] = True
    ref = [o for o in tracks if o["named"] and len(o["frames"]) >= a.min_obs]
    win_of = np.arange(n_frames) // W
    # obs[o, w] = observations of object o in window w (capped at min_obs is not needed: sum then compare)
    obs = np.zeros((len(ref), n_win), np.int32)
    for i, o in enumerate(ref):
        np.add.at(obs[i], win_of[o["frames"]], 1)
    cost_w = np.bincount(win_of, weights=processed, minlength=n_win)
    new = np.zeros(n_win, int)
    np.add.at(new, [win_of[o["frames"][0]] for o in ref], 1)
    y = new > 0
    print(f"{len(ref)} reference objects, {n_win} windows, {y.sum()} positive, {int(processed.sum())} processed frames")

    def evaluate(order):
        """recall and frames for each prefix of the window order (k = 1..n); with --on-time > 1 each pick
        also processes the following windows."""
        if a.on_time == 1:
            cum = np.cumsum(obs[:, order], axis=1)             # objects x k
            return np.cumsum(cost_w[order]), (cum >= a.min_obs).mean(axis=0)
        chosen = np.zeros(n_win, bool)
        cnt = np.zeros(len(ref), np.int32)
        fr, rec, f = [], [], 0.0
        for w in order:
            for v in range(w, min(w + a.on_time, n_win)):
                if not chosen[v]:
                    chosen[v] = True
                    cnt += obs[:, v]
                    f += cost_w[v]
            fr.append(f)
            rec.append((cnt >= a.min_obs).mean())
        return np.array(fr), np.array(rec)

    rng = np.random.default_rng(0)
    curves = {}
    for k, _, _ in SCORES:
        s = S[k]
        if np.isnan(s).all():
            continue
        s = np.nan_to_num(s, nan=-np.inf) + 1e-9 * rng.random(n_win)   # random tie-break
        curves[k] = evaluate(np.argsort(-s, kind="stable"))
    fr_r, rec_r = [], []
    for _ in range(a.draws):
        f, r = evaluate(rng.permutation(n_win))
        fr_r.append(f), rec_r.append(r)
    curves["random"] = (np.mean(fr_r, 0), np.mean(rec_r, 0))
    fu, ru = [], []
    for k in range(1, n_win // a.on_time + 1):                       # k evenly spread picks
        sel = np.unique(np.floor((np.arange(k) + 0.5) * n_win / k).astype(int))
        sel = np.unique(np.clip(sel[:, None] + np.arange(a.on_time)[None], 0, n_win - 1))
        fu.append(cost_w[sel].sum())
        ru.append(((obs[:, sel].sum(1)) >= a.min_obs).mean())
    curves["uniform"] = (np.array(fu), np.array(ru))
    orc = [r for r in csv.DictReader(open(a.b_results / "recall_curve.csv")) if r["method"] == "oracle_min_windows"]
    curves["oracle"] = (np.array([float(r["frames"]) for r in orc]), np.array([float(r["recall"]) for r in orc]))

    targets = [float(x) for x in a.targets.split(",")]
    names = {k: n for k, _, n in SCORES} | {"uniform": "Uniform (evenly spread windows)", "random": "Random",
                                            "oracle": "Oracle (knows the future)"}
    table = []
    for k in ["uniform", "random", "motion", "img_diff", "hist_diff", "map_view", "map_near", "combo", "qwen", "qwen_strict", "qwen_map", "oracle"]:
        if k not in curves:
            continue
        f, r = curves[k]
        row = dict(policy=names[k])
        if k in S and not np.isnan(S[k]).all():
            row["roc_auc"] = round(auc(np.nan_to_num(S[k], nan=-1e9), y), 3)
            row["avg_precision"] = round(avg_precision(np.nan_to_num(S[k], nan=-1e9), y), 3)
        elif k == "random":
            row["roc_auc"], row["avg_precision"] = 0.5, round(float(y.mean()), 3)
        for tg in targets:
            ok = np.flatnonzero(r >= tg - 1e-9)
            row[f"frames_at_{int(round(tg * 100))}"] = int(round(f[ok].min())) if len(ok) else None
        table.append(row)
    keys = ["policy", "roc_auc", "avg_precision"] + [f"frames_at_{int(round(tg * 100))}" for tg in targets]
    with open(a.out / "table.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(table)
    with open(a.out / "curves.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["policy", "frames", "recall"])
        for k, (f, r) in curves.items():
            for fi, ri in zip(f, r):
                wr.writerow([k, round(float(fi), 1), round(float(ri), 4)])

    summary = dict(on_time=a.on_time, reference_objects=len(ref), windows=n_win, positive_windows=int(y.sum()),
                   processed_frames=int(processed.sum()), mean_processed_frames_per_window=float(cost_w.mean()),
                   table=table)
    if a.timing and a.timing.exists():
        tm = json.load(open(a.timing))
        saved_ms = cost_w.mean() * a.frontend_ms                # front-end GPU time saved by skipping one window
        summary.update(timing=tm, frontend_ms_per_frame=a.frontend_ms, saved_ms_per_skipped_window=saved_ms,
                       breakeven_skip_share=tm["single_call_ms_mean"] / saved_ms)
    if "p_yes_strict" in rows[0]:
        summary["qwen_strict_p_yes_mean"] = float(np.nanmean(S["qwen_strict"]))
        summary["qwen_strict_answer_yes_share"] = float(np.mean([r["answer_strict"].strip().lower() == "yes" for r in rows]))
    if (S["qwen"] == S["qwen"]).any():
        summary["qwen_answer_yes_share"] = float(np.mean([r.get("answer", "").strip().lower().startswith("yes")
                                                          for r in rows]))
        summary["qwen_p_yes_mean"] = float(np.nanmean(S["qwen"]))
    json.dump(summary, open(a.out / "summary.json", "w"), indent=1)
    for row in table:
        print(row)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    style = {"uniform": dict(lw=2), "random": dict(lw=2), "oracle": dict(lw=2, ls="--", marker="o", ms=4)}
    for k in ["random", "uniform", "motion", "img_diff", "qwen_strict", "qwen", "map_near", "hist_diff", "map_view", "combo", "oracle"]:
        if k not in curves:
            continue
        f, r = curves[k]
        ax.plot(f, 100 * r, color=COLORS[k], label=names[k], **style.get(k, dict(lw=2)))
    for tg in targets:
        ax.axhline(100 * tg, color="#d0d0d0", lw=0.8, zorder=0)
    ax.set_xlabel("frames processed (of the reference run's %d)" % int(processed.sum()))
    ax.set_ylabel("recall of reference objects (%)")
    ax.set_ylim(0, 101)
    ax.set_xlim(0, processed.sum())
    ax.grid(axis="y", color="#eeeeee", lw=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("CODa seq 0: window skip/process policies (offline simulator, optimistic)"
                 + (f", on-time {a.on_time} windows" if a.on_time > 1 else ""), fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"recall_vs_frames.{ext}", dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
