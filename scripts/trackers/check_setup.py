#!/usr/bin/env python3
"""Checks for slurm/tracker_setup.sbatch, on a CPU node inside the DAAAM image: do the packages, weights and box labels
work with the real clip? Everything track_compare.py needs except the GPU parts (FastSAM, BoT-SORT, tracking itself).

  python3 check_setup.py $CODA_ROOT $BOXES $SAM_CHECKPOINT --seq 4 --first 6630 --count 400
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import track_compare as t

p = argparse.ArgumentParser()
p.add_argument("coda_root")
p.add_argument("boxes")
p.add_argument("sam_checkpoint")
p.add_argument("--seq", default="4")
p.add_argument("--first", type=int, default=6630)
p.add_argument("--count", type=int, default=400)
a = p.parse_args()

missing = [f for f in range(a.first, a.first + a.count)
           if not (Path(a.boxes) / f"3d_bbox_os1_{a.seq}_{f}.json").exists()]
print(f"box labels: {a.count - len(missing)}/{a.count} frames of the clip")
assert not missing, f"no box labels for frames {missing[:5]} ..."

# A few frames spread over the clip: image, depth, pose and boxes must fit together.
seen = {}
for first in np.linspace(a.first, a.first + a.count - 2, 5).astype(int):
    clip = t.Clip(a.coda_root, a.seq, int(first), 2)
    n = len(json.loads((Path(a.boxes) / f"3d_bbox_os1_{a.seq}_{first}.json").read_text())["3dbbox"])
    objects, _ = t.load_boxes(a.boxes, a.seq, clip, 20.0, 400)
    print(f"  frame {first}: {n} boxes, {len(objects[0])} visible within 20 m: "
          f"{ {k: len(v) for k, v in objects[0].items()} } pixels")
    seen.update(objects[0])
assert seen, "no annotated object is visible in any checked frame: boxes, depth and calibration do not fit together?"

import timm
net = timm.create_model("vit_small_plus_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0).eval()
with torch.inference_mode():
    f = net.forward_intermediates(torch.zeros(1, 3, 160, 192), indices=1, norm=True, intermediates_only=True)[0]
print(f"DINOv3 loaded, features {tuple(f.shape)}")
assert f.shape[-2:] == (10, 12)

import sam2
import sam1k.api
import sam1k.sam2_window                                        # noqa: F401
from sam2.build_sam import build_sam2_video_predictor
print("sam2", sam2.__file__, "| sam1k", sam1k.__file__)
m = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_b+.yaml", a.sam_checkpoint, device="cpu",
                               apply_postprocessing=False, hydra_overrides_extra=["++model.non_overlap_masks=false"])
print(f"SAM 2.1 B+ loaded, {sum(x.numel() for x in m.parameters()) / 1e6:.0f} M parameters")
print("CHECKS PASSED")
