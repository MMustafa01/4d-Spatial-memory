#!/usr/bin/env python3
"""Caption test, step 3 (GPU): NVIDIA's Describe Anything models.

  python3 run_dam.py <set folder> image    -> captions/dam_again_0.json, _1, _2
  python3 run_dam.py <set folder> video    -> captions/dam_video.json

image: DAM-3B exactly as DAAAM calls it (same class, prompt and sampling settings), three times. DAAAM samples its
  captions, so a second try alone turns some wrong captions right. Any other model has to beat this, not the saved caption.
video: DAM-3B-Video, the version of the same model made for 8 images of a video, on the 8 context images with the
  SAM 2.1 masks of track_context.py; prompt and settings of its authors' example.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from daaam.query_manager.dam import DAMAgentPanoptic

SAMPLES = 3
VIDEO_QUERY = ("Video: " + "<image>" * 8 + "\nGiven the video in the form of a sequence of frames above, describe the "
               "object in the masked region in the video in detail.")


def save(folder, name, captions, seconds, about):
    (folder / "captions").mkdir(exist_ok=True)
    (folder / "captions" / f"{name}.json").write_text(json.dumps(
        dict(name=name, about=about, seconds_per_caption=seconds / len(captions), captions=captions), indent=1))
    print(f"{name}: {len(captions)} captions, {seconds / len(captions):.2f} s each", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path)
    p.add_argument("model", choices=["image", "video"])
    a = p.parse_args()
    items = json.loads((a.set / "items.json").read_text())
    path = "nvidia/DAM-3B" if a.model == "image" else "nvidia/DAM-3B-Video"
    dam = DAMAgentPanoptic(model_path=path, conv_mode="v1", prompt_mode="focal_prompt")
    dam.dam_model.to("cuda")
    load = lambda f, mode: Image.open(f).convert(mode)
    if a.model == "image":
        for s in range(SAMPLES):
            torch.manual_seed(s)
            got, t = {}, time.time()
            for it in items:            # settings: daaam/grounding/workers/dam_grounding.py
                d = a.set / "items" / it["key"]
                got[it["key"]] = dam.query_multi_image_multi_mask(
                    [(load(d / "full.png", "RGB"), [load(d / "mask.png", "L")])],
                    query="Describe what you see in this region.", temperature=0.2, top_p=0.9, max_new_tokens=196)[0][0].strip()
            save(a.set, f"dam_again_{s}", got, time.time() - t, f"{path}, DAAAM's call, seed {s}")
        return
    torch.manual_seed(0)
    got, t = {}, time.time()
    for it in items:
        d, n = a.set / "items" / it["key"], len(it["ctx_frames"])
        masks = [load(d / "ctx_mask" / f"{k}.png", "L") for k in range(n)]
        # The model cannot take an image without a mask: use the nearest image that has one instead.
        have = [k for k in range(n) if masks[k].getbbox()]
        use = [min(have, key=lambda h: (abs(h - k), h)) for k in range(n)]
        got[it["key"]] = dam.dam_model.get_description(
            [load(d / "ctx" / f"{k}.jpg", "RGB") for k in use], [masks[k] for k in use], VIDEO_QUERY,
            streaming=False, temperature=0.2, top_p=0.5, num_beams=1, max_new_tokens=512).strip()
    save(a.set, "dam_video", got, time.time() - t, f"{path}, 8 images, SAM 2.1 masks")


if __name__ == "__main__":
    main()
