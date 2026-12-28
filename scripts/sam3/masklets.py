#!/usr/bin/env python3
"""Offline SAM 3.1 masklet test on a CODa frame range (front-end models check, priority 1, 28 Dec 2026).

Runs SAM 3.1 (facebookresearch/sam3, multiplex video predictor) on a block of CODa cam0 images with one
text prompt per class (scripts/sam3/coda_classes.txt). SAM 3.1 takes one text prompt per session state:
add_prompt resets the state, so N classes = N forward passes over the frames. For each class it writes
the masklets (per frame: object ids, scores, boxes, RLE masks) and the cost (time per frame, peak GPU
memory, objects per frame, frames at the object cap). Nothing of DAAAM is run or changed.

    python3 masklets.py --frames-dir $CODA_ROOT/2d_rect/cam0/3 --first 0 --count 300 \
        --classes coda_classes.txt --out <dir> [--max-objects 64]

Output in --out:
    masklets/<prompt>.jsonl.gz   one line per frame: frame, source, obj_ids, probs, boxes_xywh, rle
    passes.csv                   one row per class pass (written after each class, so a timeout keeps data)
    per_frame_cost.csv           one row per (class, frame): ms, objects
    summary.json                 totals, written after each class
"""
import argparse
import csv
import gzip
import json
import os
import re
import sys
import tempfile
import time

import numpy as np
import torch


def frame_number(name):
    m = re.search(r"(\d+)\.(png|jpg|jpeg)$", name, re.I)
    return int(m.group(1)) if m else None


def link_frames(frames_dir, first, count, tmp):
    """SAM 3 sorts frames by int(file stem); CODa names are 2d_rect_cam0_<seq>_<frame>.png. Build
    00000.png ... symlinks for frames first .. first+count-1."""
    by_num = {}
    for n in os.listdir(frames_dir):
        k = frame_number(n)
        if k is not None:
            by_num[k] = n
    wanted = list(range(first, first + count))
    missing = [k for k in wanted if k not in by_num]
    if missing:
        sys.exit(f"ERROR: {len(missing)} frames missing in {frames_dir}, first {missing[:5]}")
    for i, k in enumerate(wanted):
        name = by_num[k]
        os.symlink(os.path.abspath(os.path.join(frames_dir, name)), os.path.join(tmp, f"{i:05d}{os.path.splitext(name)[1]}"))
    return wanted


def read_classes(path):
    out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        coda, _, prompt = line.partition("|")
        out.append((coda.strip(), (prompt or coda).strip()))
    return out


def rle(masks):
    from pycocotools import mask as mask_utils
    if len(masks) == 0:
        return []
    enc = mask_utils.encode(np.asfortranarray(masks.transpose(1, 2, 0).astype(np.uint8)))
    return [{"size": e["size"], "counts": e["counts"].decode("ascii")} for e in enc]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-objects", type=int, default=64, help="SAM 3.1 default is 16")
    ap.add_argument("--multiplex-count", type=int, default=16)
    ap.add_argument("--prob-thresh", type=float, default=0.5, help="SAM 3.1 default output threshold")
    ap.add_argument("--only", nargs="*", help="run only these prompts")
    ap.add_argument("--no-masks", action="store_true", help="skip writing RLE masks")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "masklets"), exist_ok=True)
    classes = read_classes(a.classes)
    if a.only:
        classes = [c for c in classes if c[1] in a.only]
    tmp = tempfile.mkdtemp(prefix="sam3_frames_", dir=os.environ.get("TMPDIR", "/tmp"))
    sources = link_frames(a.frames_dir, a.first, a.count, tmp)

    from sam3.model_builder import build_sam3_predictor
    import sam3

    t0 = time.time()
    pred = build_sam3_predictor(
        version="sam3.1", compile=False, use_fa3=False,
        max_num_objects=a.max_objects, multiplex_count=a.multiplex_count,
        session_expiration_sec=7 * 24 * 3600, default_output_prob_thresh=a.prob_thresh,
    )
    build_s = time.time() - t0
    # Upstream bug at 8a0d491 (job 29737543, 28 Dec): Sam3BasePredictor.start_session always passes
    # offload_state_to_cpu, which the multiplex model's init_state does not take. Drop arguments
    # init_state does not accept; start_session itself runs unchanged.
    import inspect
    _init_state = pred.model.init_state
    _params = inspect.signature(_init_state).parameters
    pred.model.init_state = lambda **kw: _init_state(**{k: v for k, v in kw.items() if k in _params})
    t0 = time.time()
    sid = pred.handle_request({"type": "start_session", "resource_path": tmp})["session_id"]
    torch.cuda.synchronize()
    session_s = time.time() - t0
    print(f"model built in {build_s:.1f} s, session (load {len(sources)} frames) {session_s:.1f} s", flush=True)

    summary = {
        "frames_dir": a.frames_dir, "first": a.first, "count": a.count,
        "max_objects": a.max_objects, "multiplex_count": a.multiplex_count, "prob_thresh": a.prob_thresh,
        "sam3_file": sam3.__file__, "gpu": torch.cuda.get_device_name(0),
        "build_s": build_s, "session_s": session_s, "classes": {},
    }
    pf = open(os.path.join(a.out, "passes.csv"), "w", newline="")
    pw = csv.writer(pf)
    pw.writerow(["coda_class", "prompt", "frames", "prompt_s", "propagate_s", "ms_per_frame_mean",
                 "ms_per_frame_median", "peak_gpu_gb", "unique_objects", "mean_objects_per_frame",
                 "max_objects_per_frame", "frames_at_cap", "frames_with_objects"])
    ff = open(os.path.join(a.out, "per_frame_cost.csv"), "w", newline="")
    fw = csv.writer(ff)
    fw.writerow(["prompt", "frame", "source", "ms", "objects"])

    all_start = time.time()
    for coda, prompt in classes:
        try:
            pred.handle_request({"type": "reset_session", "session_id": sid})
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": prompt})
            torch.cuda.synchronize()
            prompt_s = time.time() - t0
            ms, nobj, ids = [], [], set()
            fname = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")
            out = gzip.open(os.path.join(a.out, "masklets", f"{fname}.jsonl.gz"), "wt")
            t_prop = time.time()
            t_last = t_prop
            for r in pred.handle_stream_request({
                    "type": "propagate_in_video", "session_id": sid, "propagation_direction": "forward",
                    "start_frame_index": 0, "output_prob_thresh": a.prob_thresh}):
                torch.cuda.synchronize()
                now = time.time()
                dt = (now - t_last) * 1000.0
                t_last = now
                i, o = r["frame_index"], r["outputs"]
                oid = np.asarray(o["out_obj_ids"]).tolist()
                ids.update(oid)
                ms.append(dt)
                nobj.append(len(oid))
                fw.writerow([prompt, i, sources[i], f"{dt:.1f}", len(oid)])
                out.write(json.dumps({
                    "frame": i, "source": sources[i], "obj_ids": oid,
                    "probs": np.round(np.asarray(o["out_probs"], dtype=float), 4).tolist(),
                    "boxes_xywh": np.round(np.asarray(o["out_boxes_xywh"], dtype=float), 5).tolist(),
                    "rle": [] if a.no_masks else rle(np.asarray(o["out_binary_masks"])),
                }) + "\n")
            out.close()
            prop_s = time.time() - t_prop
            peak = torch.cuda.max_memory_allocated() / 1e9
            nobj_a = np.array(nobj) if nobj else np.zeros(1)
            row = dict(
                coda_class=coda, prompt=prompt, frames=len(ms), prompt_s=round(prompt_s, 2),
                propagate_s=round(prop_s, 1),
                ms_per_frame_mean=round(float(np.mean(ms)), 1) if ms else None,
                ms_per_frame_median=round(float(np.median(ms)), 1) if ms else None,
                peak_gpu_gb=round(peak, 2), unique_objects=len(ids),
                mean_objects_per_frame=round(float(nobj_a.mean()), 2),
                max_objects_per_frame=int(nobj_a.max()),
                frames_at_cap=int((nobj_a >= a.max_objects).sum()),
                frames_with_objects=int((nobj_a > 0).sum()),
            )
            pw.writerow(list(row.values()))
            pf.flush()
            ff.flush()
            summary["classes"][prompt] = row
            done = list(summary["classes"].values())
            summary["classes_done"] = len(done)
            summary["total_s"] = round(time.time() - all_start, 1)
            summary["all_classes_ms_per_frame"] = round(
                sum(c["prompt_s"] * 1000 + c["propagate_s"] * 1000 for c in done) / max(1, a.count), 1)
            summary["peak_gpu_gb_max"] = max(c["peak_gpu_gb"] for c in done)
            json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
            print(f"{prompt:22s} {row['propagate_s']:7.1f} s  {row['ms_per_frame_median']} ms/frame  "
                  f"objs {row['unique_objects']:3d} (max/frame {row['max_objects_per_frame']}, at cap "
                  f"{row['frames_at_cap']})  peak {peak:.1f} GB", flush=True)
        except Exception as e:  # keep the other classes; the error is in summary.json
            import traceback
            traceback.print_exc()
            summary.setdefault("errors", {})[prompt] = f"{type(e).__name__}: {e}"
            json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    pred.handle_request({"type": "close_session", "session_id": sid})
    if not summary["classes"]:
        sys.exit(f"ERROR: every class failed: {summary.get('errors')}")
    print(f"DONE {len(summary['classes'])}/{len(classes)} classes in {summary.get('total_s')} s; all classes together "
          f"{summary.get('all_classes_ms_per_frame')} ms per frame", flush=True)


if __name__ == "__main__":
    main()
