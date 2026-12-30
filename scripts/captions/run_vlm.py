#!/usr/bin/env python3
"""Caption test, step 4: captions from a general vision-language model behind an OpenAI-compatible server (vLLM).

  OPENAI_BASE_URL=... OPENAI_API_KEY=... python3 run_vlm.py <set folder> --model qwen3.8-27b-fp8 [--conditions ...]

Conditions, each written to captions/qwen_<condition>.json:
  crop    only the enlarged crop, object outlined in red
  full    the whole image with the outline, then the crop
  multi   full, plus the crop from up to 4 other moments (those of the 8 context images where the object is largest)
crop against full shows what the surroundings add, full against multi what more views add. Temperature 0, no thinking.
"""
import argparse
import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from openai import OpenAI

from views import crop_view, full_view

INTRO = {
    "crop": "The image shows part of a photo taken by a mobile robot. One object is outlined in red.",
    "full": "Image 1 is a photo taken by a mobile robot. One object is outlined in red. Image 2 shows the same object enlarged.",
    "multi": "Image 1 is a photo taken by a mobile robot. One object is outlined in red. Image 2 shows the same object enlarged. "
             "The other images show it at other moments of the drive; there the outline comes from a tracker and can be wrong.",
}
TASK = ("Describe the outlined object in one or two sentences. Start with what it is, then its colour, material and state. "
        "Use the surroundings to work out what it is, but describe only the outlined object, not the red line. "
        "Quote text on it only if you can read it; if it is not readable, say so. Do not guess a brand or a wording.")


def views(d, item, condition, extra=4):
    img, mask = cv2.imread(str(d / "full.png")), cv2.imread(str(d / "mask.png"), cv2.IMREAD_GRAYSCALE)
    out = [crop_view(img, mask)] if condition == "crop" else [full_view(img, mask), crop_view(img, mask)]
    if condition == "multi":
        others = []
        for k in range(len(item["ctx_frames"])):
            m = cv2.imread(str(d / "ctx_mask" / f"{k}.png"), cv2.IMREAD_GRAYSCALE)
            if k != item["key_idx"] and (m > 0).sum() >= 50:
                others.append(((m > 0).sum(), k, m))
        best = sorted(sorted(others, key=lambda o: -o[0])[:extra], key=lambda o: o[1])      # largest, in order of time
        out += [crop_view(cv2.imread(str(d / "ctx" / f"{k}.jpg")), m) for _, k, m in best]
    return out


def request(images, condition):
    content = [dict(type="text", text=INTRO[condition])]
    for im in images:
        png = base64.b64encode(cv2.imencode(".png", im)[1].tobytes()).decode()
        content.append(dict(type="image_url", image_url=dict(url=f"data:image/png;base64,{png}")))
    return [dict(role="user", content=content + [dict(type="text", text=TASK)])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--conditions", nargs="+", choices=list(INTRO), default=list(INTRO))
    p.add_argument("--parallel", type=int, default=8, help="requests at the same time")
    a = p.parse_args()
    items = json.loads((a.set / "items.json").read_text())
    client = OpenAI(timeout=300)
    (a.set / "captions").mkdir(exist_ok=True)
    for condition in a.conditions:
        def one(it):
            msgs = request(views(a.set / "items" / it["key"], it, condition), condition)
            r = client.chat.completions.create(model=a.model, messages=msgs, temperature=0, max_tokens=250)
            text = (r.choices[0].message.content or "").strip()
            if not text:
                raise RuntimeError(f"{it['key']}: empty answer ({r.choices[0].finish_reason})")
            return it["key"], text, r.usage.prompt_tokens, r.usage.completion_tokens
        one(items[0])                                   # fail early, and warm up before the clock starts
        t = time.time()
        with ThreadPoolExecutor(a.parallel) as pool:
            got = list(pool.map(one, items))
        s = (time.time() - t) / len(got)
        (a.set / "captions" / f"qwen_{condition}.json").write_text(json.dumps(dict(
            name=f"qwen_{condition}", about=f"{a.model}, temperature 0, {a.parallel} requests in parallel", seconds_per_caption=s,
            tokens_in=sum(g[2] for g in got) / len(got), tokens_out=sum(g[3] for g in got) / len(got),
            prompt=[INTRO[condition], TASK], captions={g[0]: g[1] for g in got}), indent=1))
        print(f"qwen_{condition}: {len(got)} captions, {s:.2f} s each with {a.parallel} in parallel, "
              f"{sum(g[2] for g in got) / len(got):.0f} tokens in, {sum(g[3] for g in got) / len(got):.0f} out", flush=True)


if __name__ == "__main__":
    main()
