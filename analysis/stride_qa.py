#!/usr/bin/env python3
"""Does DAAAM answer worse on every 2nd / 4th frame? Paired comparison of OC-NaVQA results, question by question.

  python3 analysis/stride_qa.py <runs dir> [--stride 2 4] [--test <run dir> ...]

<runs dir> holds the run folders ($WS/runs on Marvin, or a copy of their eval_gpt-5.6-luna/oc_navqa/). The baseline
(every frame, FFS depth, original CODa poses) is fixed below by job number; stride runs are found by their folder
name (*_seq<N>_ffsrect_stride<K>_noros_<job>, scripts/submit_stride.sh). --test compares any other run folders.

Per question the 3 seeds are averaged first, because the seeds of one map are not independent questions. Scores:
  yes/no   share of correct answers
  <10 m    share of position answers within 10 m (the mean error in metres hangs on a few outliers)
  median   median position error, m (shown, not used in the rule)
The interval is a 95 % bootstrap over questions, paired. Rule, written on 30 Dec 2026 before any scaled stride run
existed: a stride is GOOD ENOUGH if, for yes/no and for <10 m, the drop from the baseline is under 10 points AND the
interval excludes a drop of 20 points or more. It is WORSE if one of the two intervals lies wholly below 0.
Anything else is UNDECIDED. Why 10 points: on seq 3, 7 of 42 yes/no answers flip between two baseline runs with
identical input, so smaller differences are within what the captioner's randomness does.
Simulated with the question-level noise of those two runs (24 questions) and all 7 sequences: no true change -> GOOD
ENOUGH in 95 % of the cases; a true drop of 5 points -> WORSE in 65 %, of 10 points or more -> WORSE in all.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

BASELINE = {0: 29736356, 3: 29745736, 4: 29745732, 6: 29745734, 16: 29760873, 21: 29760871, 22: 29760875}
MARGIN, WORST = 10, 20      # points
NEAR_M = 10.0


def load(run_dir, model="gpt-5.6-luna"):
    """question id -> {type: 'binary'|'position', score: mean over seeds, err: median error in m}"""
    files = sorted(Path(run_dir).glob(f"eval_{model}/oc_navqa/navqa_eval_seq_*.json"))
    seeds = {}
    for f in files:                     # a rerun of a seed replaces the older file
        seeds[re.match(r"navqa_eval_seq_\d+_(\d+)_", f.name)[1]] = json.load(open(f))["responses"]
    got = {}
    for responses in seeds.values():
        for r in responses:
            e = r.get("error") or {}
            if r["type"] == "binary":       # no answer counts as wrong
                got.setdefault(r["id"], ("binary", []))[1].append(float(e.get("binary_iscorrect") or 0))
            elif r["type"] == "position":
                d = e.get("position_error")
                got.setdefault(r["id"], ("position", []))[1].append(np.inf if d is None else float(d))
    out = {}
    for q, (kind, v) in got.items():
        score = np.mean(v) if kind == "binary" else np.mean(np.array(v) < NEAR_M)
        out[q] = dict(type=kind, score=float(score), err=float(np.median(v)), n=len(v))
    return out, len(seeds)


def paired(base, test, kind, rng, n_boot=10000):
    q = sorted(k for k in base if k in test and base[k]["type"] == kind)
    if not q:
        return None
    b, t = (np.array([x[k]["score"] for k in q]) * 100 for x in (base, test))
    boot = (t - b)[rng.integers(0, len(q), (n_boot, len(q)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    r = dict(n=len(q), base=b.mean(), test=t.mean(), diff=(t - b).mean(), lo=lo, hi=hi,
             better=int((t > b).sum()), worse=int((t < b).sum()))
    if kind == "position":
        r.update(med_base=np.median([base[k]["err"] for k in q]), med_test=np.median([test[k]["err"] for k in q]))
    return r


def verdict(rows):
    rows = [r for r in rows if r]
    if any(r["hi"] < 0 for r in rows):
        return "WORSE"
    if len(rows) == 2 and all(r["diff"] > -MARGIN and r["lo"] > -WORST for r in rows):
        return "GOOD ENOUGH"
    return "UNDECIDED"


def report(title, pairs):
    """pairs: [(label, base, test)]; prints one line per pair and the pooled result."""
    rng = np.random.default_rng(0)
    print(f"\n## {title}\n")
    print("| seq | yes/no (n) | diff | <10 m (n) | diff | median error m |")
    print("|---|---|---|---|---|---|")
    pool_b, pool_t = {}, {}
    for label, b, t in pairs:
        missing = set(b) ^ set(t)
        if missing:
            print(f"WARNING seq {label}: {len(missing)} questions are in only one of the two runs", file=sys.stderr)
        pool_b.update({(label, k): v for k, v in b.items()})
        pool_t.update({(label, k): v for k, v in t.items()})
        line(label, paired(b, t, "binary", rng), paired(b, t, "position", rng))
    y, p = paired(pool_b, pool_t, "binary", rng), paired(pool_b, pool_t, "position", rng)
    line("**all**", y, p, ci=True)
    for name, r in (("yes/no", y), ("<10 m", p)):
        if r:
            print(f"\n{name}: {r['worse']} questions worse, {r['better']} better, {r['n'] - r['worse'] - r['better']} equal")
    print(f"\n**{verdict([y, p])}** ({len(pairs)} sequences)")
    return y, p


def line(label, y, p, ci=False):
    def cell(r):
        if not r:
            return "- | -"
        c = f" [{r['lo']:+.0f}, {r['hi']:+.0f}]" if ci else ""
        return f"{r['base']:.0f} -> {r['test']:.0f} % ({r['n']}) | {r['diff']:+.0f}{c}"
    med = f"{p['med_base']:.1f} -> {p['med_test']:.1f}" if p else "-"
    print(f"| {label} | {cell(y)} | {cell(p)} | {med} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--stride", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--test", type=Path, nargs="+", help="compare these run folders with the baseline instead")
    a = ap.parse_args()
    base = {}
    for s, job in BASELINE.items():
        d = list(a.runs.glob(f"*_noros_{job}"))
        if d:
            base[s] = load(d[0])[0]
    groups = [("given runs", a.test)] if a.test else \
             [(f"stride {k}", sorted(a.runs.glob(f"*_ffsrect_stride{k}_noros_*"))) for k in a.stride]
    for title, dirs in groups:
        pairs = {}
        for d in dirs:                                  # sorted by date: the newest run of a sequence wins
            s = int(re.search(r"_seq(\d+)", d.name)[1])
            res, n = load(d)
            if res and s in base:
                pairs[s] = (s, base[s], res)
                if n != 3:
                    print(f"WARNING {d.name}: {n} seeds", file=sys.stderr)
        if pairs:
            report(title, [pairs[s] for s in sorted(pairs)])
        else:
            print(f"\n## {title}: no scored runs yet")


if __name__ == "__main__":
    main()
