#!/usr/bin/env python3
"""Caption test, step 2 (GPU): follow each object through its 8 context images with SAM 2.1.

  python3 track_context.py <set folder> --checkpoint sam2.1_hiera_base_plus.pt

Starts from DAAAM's own mask in the key image and tracks forwards and backwards. Writes items/<key>/ctx_mask/<k>.png
(0/255; empty where SAM 2.1 does not find the object). The key image keeps DAAAM's mask.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path)
    p.add_argument("--checkpoint", required=True)
    a = p.parse_args()
    items = json.loads((a.set / "items.json").read_text())
    sam = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_b+.yaml", a.checkpoint, device="cuda")
    seconds, found = [], 0
    for it in items:
        d = a.set / "items" / it["key"]
        key = cv2.imread(str(d / "mask.png"), cv2.IMREAD_GRAYSCALE) > 0
        masks = {}
        t = time.time()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = sam.init_state(video_path=str(d / "ctx"))
            sam.add_new_mask(state, frame_idx=it["key_idx"], obj_id=1, mask=torch.from_numpy(key))
            for reverse in (False, True):
                for k, _, logits in sam.propagate_in_video(state, start_frame_idx=it["key_idx"], reverse=reverse):
                    masks[k] = (logits[0, 0] > 0).cpu().numpy()
            sam.reset_state(state)
        seconds.append(time.time() - t)
        masks[it["key_idx"]] = key
        (d / "ctx_mask").mkdir(exist_ok=True)
        for k in range(len(it["ctx_frames"])):
            m = masks.get(k, np.zeros_like(key))
            found += bool(m.any())
            cv2.imwrite(str(d / "ctx_mask" / f"{k}.png"), m.astype(np.uint8) * 255)
    print(f"{len(items)} objects, found in {found / len(items):.1f} of {len(items[0]['ctx_frames'])} images on average, "
          f"{np.mean(seconds[1:] or seconds):.2f} s per object")


if __name__ == "__main__":
    main()
