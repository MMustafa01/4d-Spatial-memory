#!/usr/bin/env python3
"""Key numbers of one DAAAM run folder (either runner), for comparing runs side by side.

  python3 scripts/run_summary.py <run_dir> [<run_dir> ...]     # one column per run

Reads what reference_run.sbatch / scripts/docker/run.sh leave behind (standard library only):
  frames      DAAAM: `process_frame` count in performance_statistics.csv
              Hydra: rows of Hydra's active_window_all timing CSV (one per integrated frame)
              input: frames played (provenance/play_range.json: PLAY_FRAMES and EGG runs), otherwise
              images in <CODA_ROOT>/2d_rect/cam0/<seq> (provenance/data_paths.txt)
  lag         output/label_lag.csv: label arrival (sim time) minus camera stamp
  per stage   mean / p95 ms of the main operations in performance_statistics.csv
  GPU         gpu.csv: mean utilisation and peak memory while the GPU was in use (>0 MiB)
  objects     dsg.json (DAAAM output): layer 2, partition 0 (objects) and 2 (background)
  machine     provenance/machine.txt (Docker runner) or the GPU in gpu.csv's context

Timings from different machines are not comparable; the machine row says where each ran.
"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path

STAGES = ["process_frame", "segment_frame", "update_tracks", "process_tracks", "create_output_images"]


def first(paths):
    paths = sorted(paths)
    return paths[0] if paths else None


def perf_stats(run):
    f = first(run.glob("output/**/performance_statistics.csv"))
    if not f:
        return {}
    return {r["operation"]: r for r in csv.DictReader(open(f))}


def hydra_frames(run):
    # One row per integrated frame in active_window_{all,update_map,...}_timing_raw.csv; NOT in
    # active_window_extract_object (only frames that extracted objects: 827 vs 1104 on seq 3, gib087).
    for name in ("active_window_all_timing_raw.csv", "active_window_update_map_timing_raw.csv"):
        f = first(run.glob(f"hydra/**/{name}"))
        if f:
            break
    else:
        return None
    with open(f) as fh:
        return sum(1 for _ in fh) - 1


def input_frames(run):
    played = run / "provenance" / "play_range.json"
    if played.exists():
        return json.loads(played.read_text())["frames"]
    paths = run / "provenance" / "data_paths.txt"
    seq = re.search(r"_seq(\d+)", run.name)
    if not paths.exists() or not seq:
        return None
    root = dict(l.strip().split("=", 1) for l in open(paths) if "=" in l).get("CODA_ROOT")
    d = Path(root or "") / "2d_rect" / "cam0" / seq.group(1)
    return sum(1 for _ in d.glob("*.png")) if d.is_dir() else None


def lag(run):
    f = first(run.glob("output/**/label_lag.csv"))
    if not f:
        return None
    rows = list(csv.DictReader(open(f)))
    v = sorted((int(r["recv_sim_ns"]) - int(r["stamp_ns"])) * 1e-9 for r in rows)
    if not v:
        return None
    return {"n": len(v), "mean": statistics.fmean(v), "p95": v[int(0.95 * (len(v) - 1))], "max": v[-1]}


def gpu(run):
    f = run / "gpu.csv"
    if not f.exists():
        return None
    util, mem = [], []
    for r in csv.reader(open(f)):
        try:
            u, m = float(r[1].split()[0]), float(r[2].split()[0])
        except (IndexError, ValueError):   # header, or "[N/A]"
            continue
        if m > 0:
            util.append(u)
            mem.append(m)
    if not util:
        return None
    return {"util": statistics.fmean(util), "mem_gb": max(mem) / 1024, "busy_s": len(util)}


def objects(run):
    f = first(p for p in run.glob("output/**/dsg.json") if p.stat().st_size > 0)
    if not f:
        return None
    nodes = json.load(open(f)).get("nodes", [])
    count = lambda part: sum(1 for n in nodes if n.get("layer") == 2 and n.get("partition") == part)
    return {"objects": count(0), "background": count(2)}


def machine(run):
    m = run / "provenance" / "machine.txt"
    if m.exists():
        info = dict(l.split(":", 1) for l in open(m) if ":" in l)
        return f"{info.get('host', '?').strip()}, {info.get('gpu', '?').split(',')[0].strip()}"
    return "Marvin (Slurm), see the job log" if re.search(r"_\d{8}$", run.name) else "?"


def summary(run):
    p = perf_stats(run)
    n_in = input_frames(run)
    n_daaam = int(p["process_frame"]["count"]) if "process_frame" in p else None
    pct = lambda n: f"{n} ({n / n_in:.0%})" if n is not None and n_in else str(n)
    rows = {
        "machine": machine(run),
        "input frames": str(n_in),
        "DAAAM frames": pct(n_daaam),
        "Hydra frames": pct(hydra_frames(run)),
    }
    L = lag(run)
    rows["label lag s (mean/p95/max)"] = f"{L['mean']:.1f} / {L['p95']:.1f} / {L['max']:.1f}" if L else "-"
    for s in STAGES:
        if s in p:
            rows[f"{s} ms (mean/p95)"] = f"{float(p[s]['mean_ms']):.1f} / {float(p[s]['p95_ms']):.1f}"
    G = gpu(run)
    rows["GPU util % / peak GB"] = f"{G['util']:.0f} / {G['mem_gb']:.1f}" if G else "-"
    O = objects(run)
    rows["objects + background"] = f"{O['objects']} + {O['background']} = {O['objects'] + O['background']}" if O else "-"
    return rows


def main():
    runs = [Path(a) for a in sys.argv[1:]]
    if not runs:
        sys.exit(__doc__)
    cols = [summary(r) for r in runs]
    keys = list(dict.fromkeys(k for c in cols for k in c))
    w0 = max(map(len, keys))
    heads = [r.name for r in runs]
    ws = [max(len(h), *(len(c.get(k, "-")) for k in keys)) for h, c in zip(heads, cols)]
    print(" " * w0 + "  " + "  ".join(h.ljust(w) for h, w in zip(heads, ws)))
    for k in keys:
        print(k.ljust(w0) + "  " + "  ".join(c.get(k, "-").ljust(w) for c, w in zip(cols, ws)))


if __name__ == "__main__":
    main()
