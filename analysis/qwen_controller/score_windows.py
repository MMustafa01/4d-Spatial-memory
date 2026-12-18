#!/usr/bin/env python3
"""Offline skip/process scores for 1-s windows of a CODa sequence: Qwen3.5-4B (vLLM) + cheap image features.

Runs inside the vllm/vllm-openai image on one GPU. Inputs are the sequence's overview video
(scripts/sequence_overview.py: every 2nd cam0 frame, 480 px wide, text overlay top-left, map inset on
the right) and its frames.csv (speed, turn rate, revisit flag per frame).

Decision for window w (frames 10w .. 10w+9) is made at its first frame, before any segmentation, from
  image 1  frame 10(w-1)   what the camera saw 1 s earlier
  image 2  frame 10w       current view
  text     speed [m/s], turn rate [deg/s], revisit flag (pose-based, causal)
The model answers yes (process) / no (skip) in one token, thinking off; the score is
P(yes) / (P(yes) + P(no)) from the first-token log-probabilities.

Cheap features written alongside (no model): mean absolute grey-level difference between the two
images at 64x48, and a colour-histogram distance. They are the "three-line rule" baselines.

Outputs (--out): scores.csv (window, p_yes, answer, img_diff, hist_diff, speed, ang), timing.json.
"""
import argparse
import base64
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

PROMPT = (
    "You control the perception front end (object segmenter + tracker) of a robot that builds a map of "
    "objects while it walks around a university campus. The front end runs on 1-second windows. "
    "Processing a window costs GPU time; skipping it saves that time, but objects seen only in that "
    "window are missed.\n"
    "Image 1: camera view 1 second ago. Image 2: current camera view.\n"
    "Robot speed: {v:.1f} m/s. Turn rate: {a:.0f} deg/s. {rev}\n"
    "Will the camera see objects in the next second that it has not already seen in the last seconds "
    "(new objects entering the view, a new room or street, people, signs, furniture)? "
    "Answer with one word: yes (process the window) or no (skip it)."
)
# v2 (18 Dec, after the 20-window test showed first tokens "Based"/"To" with only 20-40 % of the
# probability on yes/no): same question, stricter answer format. Chosen before looking at any labels.
# v3 (18 Dec, afternoon): v1 plus the map-state counts from map_state.py (causal: objects first seen before
# the window). Wording fixed before any v3 score was seen.
MAP_LINE = ("Objects already in the robot's map: {kv} within 20 m in the camera's viewing direction, "
            "{kn} within 10 m around the robot. Objects already in the map do not need to be processed again.\n")
STRICT_SUFFIX = "\nReply with exactly one word, yes or no, and nothing else."


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--frames-csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--window-frames", type=int, default=10)
    p.add_argument("--video-stride", type=int, default=2, help="data frames per video frame")
    p.add_argument("--crop-top", type=int, default=86, help="rows of text overlay to cut")
    p.add_argument("--gpu-mem", type=float, default=0.5)
    p.add_argument("--max-seqs", type=int, default=256, help="vLLM max_num_seqs; lower it when --gpu-mem is small")
    p.add_argument("--latency-samples", type=int, default=60)
    p.add_argument("--limit", type=int, default=0, help="score only the first N windows (debug)")
    p.add_argument("--no-model", action="store_true", help="features only")
    p.add_argument("--map-csv", type=Path, help="scores CSV with known_in_view, known_nearby per window (v3)")
    p.add_argument("--strict", action="store_true", help="append STRICT_SUFFIX to the prompt (v2)")
    return p.parse_args()


def read_video(path, crop_top):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        cam_w = im.shape[1] - im.shape[0]                 # map inset on the right is square (width = height)
        frames.append(im[crop_top:, :cam_w])
    return frames


def b64jpg(im):
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = np.genfromtxt(a.frames_csv, delimiter=",", names=True)
    n_frames = len(d)
    W = a.window_frames
    n_win = (n_frames + W - 1) // W
    vid = read_video(a.video, a.crop_top)
    print(f"{n_frames} frames, {n_win} windows, {len(vid)} video frames {vid[0].shape}", flush=True)
    cv2.imwrite(str(a.out / "example_crop.jpg"), vid[len(vid) // 2])

    def vframe(f):
        return vid[min(f // a.video_stride, len(vid) - 1)]

    rows = []
    for w in range(n_win):
        f_now, f_prev = w * W, max(0, (w - 1) * W)
        i1, i2 = vframe(f_prev), vframe(f_now)
        g1 = cv2.resize(cv2.cvtColor(i1, cv2.COLOR_BGR2GRAY), (64, 48)).astype(float)
        g2 = cv2.resize(cv2.cvtColor(i2, cv2.COLOR_BGR2GRAY), (64, 48)).astype(float)
        h1 = cv2.calcHist([i1], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
        h2 = cv2.calcHist([i2], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
        rows.append(dict(window=w, frame=f_now, speed=float(d["speed_mps"][f_now]),
                         ang=abs(float(d["ang_speed_dps"][f_now])), revisit=int(d["revisit_of"][f_now] >= 0),
                         img_diff=float(np.abs(g1 - g2).mean()),
                         hist_diff=float(cv2.compareHist(h1.astype(np.float32), h2.astype(np.float32),
                                                         cv2.HISTCMP_BHATTACHARYYA))))
    if a.limit:
        rows = rows[: a.limit]

    timing = {}
    if not a.no_model:
        from vllm import LLM, SamplingParams
        t0 = time.time()
        llm = LLM(model=a.model, max_model_len=4096, gpu_memory_utilization=a.gpu_mem, max_num_seqs=a.max_seqs,
                  limit_mm_per_prompt={"image": 2}, seed=0)
        timing["load_s"] = time.time() - t0
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        tok = llm.get_tokenizer()
        mapc = None
        if a.map_csv:
            mapc = {int(m["window"]): (int(m["known_in_view"]), int(m["known_nearby"]))
                    for m in csv.DictReader(open(a.map_csv))}

        def conv(r):
            f_now, f_prev = r["frame"], max(0, r["frame"] - W)
            rev = "The robot is revisiting a place it passed before." if r["revisit"] else ""
            if mapc is not None:
                kv, kn = mapc[r["window"]]
                rev = (rev + "\n" if rev else "") + MAP_LINE.format(kv=kv, kn=kn).rstrip("\n")
            return [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": b64jpg(vframe(f_prev))}},
                {"type": "image_url", "image_url": {"url": b64jpg(vframe(f_now))}},
                {"type": "text", "text": PROMPT.format(v=r["speed"], a=r["ang"], rev=rev) + (STRICT_SUFFIX if a.strict else "")}]}]

        def score(out):
            lp = out.outputs[0].logprobs[0]
            py = pn = 0.0
            for tid, l in lp.items():
                s = tok.decode([tid]).strip().lower()
                if s == "yes":
                    py += np.exp(l.logprob)
                elif s == "no":
                    pn += np.exp(l.logprob)
            return (py / (py + pn) if py + pn > 0 else float("nan")), out.outputs[0].text, py + pn

        kw = dict(chat_template_kwargs={"enable_thinking": False})
        convs = [conv(r) for r in rows]
        t0 = time.time()
        outs = llm.chat(convs, sp, use_tqdm=True, **kw)
        timing["batched_total_s"] = time.time() - t0
        timing["batched_per_window_ms"] = 1000 * timing["batched_total_s"] / len(rows)
        for r, o in zip(rows, outs):
            r["p_yes"], r["answer"], r["p_mass"] = score(o)
        # sequential single calls = what a deployed controller pays per decision
        lat = []
        idx = np.linspace(0, len(rows) - 1, min(a.latency_samples, len(rows))).astype(int)
        llm.chat([convs[0]], sp, use_tqdm=False, **kw)      # warm-up
        for i in idx:
            t0 = time.time()
            llm.chat([convs[i]], sp, use_tqdm=False, **kw)
            lat.append(1000 * (time.time() - t0))
        timing.update(single_call_ms_mean=float(np.mean(lat)), single_call_ms_p50=float(np.median(lat)),
                      single_call_ms_p95=float(np.percentile(lat, 95)), single_call_n=len(lat),
                      gpu=__import__("torch").cuda.get_device_name(0), model=a.model,
                      image_px=list(vid[0].shape[:2]))
        print(json.dumps(timing, indent=1), flush=True)
        json.dump(dict(prompt=PROMPT + (STRICT_SUFFIX if a.strict else ""),
                       map_line=MAP_LINE if a.map_csv else None, example=convs[len(convs) // 2][0]["content"][2]["text"]), open(a.out / "prompt.json", "w"), indent=1)

    keys = ["window", "frame", "speed", "ang", "revisit", "img_diff", "hist_diff", "p_yes", "answer", "p_mass"]
    with open(a.out / "scores.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    json.dump(timing, open(a.out / "timing.json", "w"), indent=1)
    print("done", len(rows), "windows", flush=True)


if __name__ == "__main__":
    main()
