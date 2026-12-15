#!/usr/bin/env python3
"""OC-NaVQA questions for a frame segment of one CODa sequence, re-timed so they can be asked at the
segment's end.

A question is kept if ALL of its evidence lies inside the segment. Evidence times come from the
annotation CSV's "Timestamp with answer" (US Pacific clock time, h:mm:ss; several for durations); for
position questions they were checked against the JSON's timestamp_with_answer (15 Dec 2026, seq 3: equal).

Questions asked after the segment ends are moved to the segment's last frame:
  current_time, end_time        -> segment end (epoch s)
  "The current time is X seconds from start and you are located at [x, y, z]" prefix
                                -> X = new current_time - start_time (same convention as the original:
                                   start_time is the question's context start); location = dense_global
                                   pose at first frame + X (the original prefixes match this to 0.14 m median)
  time answers ("N minutes ago")-> recomputed from the evidence time implied by the original answer
Questions asked inside the segment are left unchanged. Wording that may change meaning when the
context starts at the segment start ("first", "last", "ever", "how many", "total", ...) is flagged.

Output (--out): segment_questions.json (same format as human_qa_fullseq_v2_seconds.json, for
eval_navqa_segment.py), segment_questions.csv (one row per question, for checking by hand).

  python3 analysis/qa_segment.py --seq 3 --frames 9400-11799 --out analysis/results/seq3_segment \\
      --daaam-data ../dev/DAAAM/data --overview-dir ../overview
"""
import argparse
import csv
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

PACIFIC = timezone(timedelta(hours=-8))         # CODa was recorded in January/February (PST)
PREFIX = re.compile(r"current time is ([\d.]+) seconds from start and you are located at \[([^\]]+)\]")
FLAG_WORDS = re.compile(r"\b(first|last|ever|again|total|how many|before|earlier|previous)\b", re.I)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", required=True, type=int)
    p.add_argument("--frames", required=True, help="A-B inclusive (CODa frame numbers)")
    p.add_argument("--daaam-data", required=True, type=Path, help="DAAAM repo data/ folder")
    p.add_argument("--poses-file", type=Path, help="raw CODa poses/dense_global/<seq>.txt")
    p.add_argument("--overview-dir", type=Path, help="else: overview/seq<n>/frames.csv (t,x,y,z)")
    p.add_argument("--out", required=True, type=Path)
    return p.parse_args()


def load_txyz(a):
    if a.poses_file:
        P = np.loadtxt(a.poses_file)
        return P[:, 0], P[:, 1:4]
    F = np.genfromtxt(a.overview_dir / f"seq{a.seq}" / "frames.csv", delimiter=",", names=True)
    return F["t"], np.c_[F["x"], F["y"], F["z"]]


def clock_to_epoch(hms, t0):
    """'7:59:00' (Pacific, 12-h or 24-h) on the recording day -> epoch seconds."""
    day = datetime.fromtimestamp(t0, PACIFIC).date()
    h, m, s = (int(x) for x in hms.split(":"))
    e = datetime(day.year, day.month, day.day, h, m, s, tzinfo=PACIFIC).timestamp()
    return e + 12 * 3600 if e < t0 - 5 else e


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.frames.split("-"))
    t, xyz = load_txyz(a)
    t0, t_lo, t_hi = t[0], t[lo], t[hi]
    frame_at = lambda e: int(np.argmin(np.abs(t - e)))

    rows = list(csv.reader(open(a.daaam_data / "oc-navqa_data.csv", encoding="utf-8")))
    head, rows = rows[0], [r for r in rows[1:] if r and r[1].strip() == str(a.seq)]
    assert head[0] == "UUID" and head[3].startswith("Timestamp"), f"unexpected CSV header {head[:4]}"
    qfile = a.daaam_data / "oc-navqa" / "questions" / str(a.seq) / "human_qa_fullseq_v2_seconds.json"
    qjson = json.load(open(qfile))
    samples = {s["id"]: s for s in qjson["data"]}

    kept, table = [], []
    for r in rows:
        uid, question, ev_text, qtype = r[0], r[2], r[3], r[4].strip()
        ev = [clock_to_epoch(x.strip(), t0) for x in ev_text.split(",") if x.strip()]
        s = json.loads(json.dumps(samples[uid]))
        if "timestamp_with_answer" in s.get("answers", {}):
            assert abs(s["answers"]["timestamp_with_answer"] - ev[0]) < 1.5, f"{uid}: CSV/JSON evidence differ"
        inside = bool(ev) and min(ev) >= t_lo and max(ev) <= t_hi + 0.05
        row = dict(id=uid, type=qtype, question=question, evidence_frames=" ".join(str(frame_at(e)) for e in ev),
                   asked_frame_orig=frame_at(s["current_time"]), kept=int(inside))
        if not inside:
            table.append(row)
            continue
        clamped = s["current_time"] > t_hi
        row["clamped"] = int(clamped)
        if clamped:
            new_t = float(t_hi)
            X = new_t - s["start_time"]
            loc = xyz[frame_at(t0 + X)]
            m = PREFIX.search(s["question"])
            assert m, f"{uid}: no time/location prefix"
            s["question"] = (s["question"][:m.start()] +
                             f"current time is {X:.2f} seconds from start and you are located at "
                             f"[{loc[0]:.2f}, {loc[1]:.2f}, {loc[2]:.2f}]" + s["question"][m.end():])
            if s["type"] == "time":
                ev_epoch = s["current_time"] - 60.0 * float(s["answers"]["time"])
                mins = round((new_t - ev_epoch) / 60.0, 2)
                row["answer_orig"] = s["answers"]["text"][0]
                s["answers"] = {"text": [f"{mins} minutes ago"], "time": mins}
            s["current_time"] = new_t
            s["end_time"] = min(s["end_time"], new_t)
            s["length"] = new_t - s["start_time"]
        row["asked_frame_new"] = frame_at(s["current_time"])
        row["answer"] = json.dumps(s["answers"])
        row["flag"] = ",".join(sorted({w.lower() for w in FLAG_WORDS.findall(question)}))
        kept.append(s)
        table.append(row)

    out = dict(qjson, data=kept, segment=dict(sequence=a.seq, coda_frames=[lo, hi], time_range=[t_lo, t_hi],
                                              source=str(qfile.resolve())))
    json.dump(out, open(a.out / "segment_questions.json", "w"), indent=2)
    keys = ["id", "kept", "type", "evidence_frames", "asked_frame_orig", "clamped", "asked_frame_new",
            "flag", "question", "answer", "answer_orig"]
    table.sort(key=lambda r: (-r["kept"], int(r["evidence_frames"].split()[0]) if r["evidence_frames"] else 0))
    with open(a.out / "segment_questions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    print(f"seq {a.seq} frames {lo}-{hi} ({t_lo - t0:.1f}-{t_hi - t0:.1f} s): kept {len(kept)} of {len(rows)} "
          f"questions, {sum(r.get('clamped', 0) for r in table)} re-timed to the segment end")
    for r in table:
        if r["kept"]:
            print(f"  ev {r['evidence_frames']:>11} asked {r['asked_frame_orig']:>5}->{r['asked_frame_new']:>5} "
                  f"{r['type']:8} {r['flag'] or '-':6} {r['question'][:60]}")


if __name__ == "__main__":
    main()
