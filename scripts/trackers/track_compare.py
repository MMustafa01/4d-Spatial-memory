#!/usr/bin/env python3
"""Offline comparison of trackers for DAAAM's front end on a CODa clip (29 Dec 2026; SAM 3.1 and BoT-SORT without
ReID added 31 Dec; new scores 1 Jan 2027, so id scores of the first trial, job 29789151, are not comparable).

Question: can FastSAM run on keyframes only, with a cheaper or better tracker carrying the masks in between,
instead of FastSAM + BoT-SORT on every frame? TRACKGRAPH (arXiv 2609.31005) does this with DINOv3 features at a fixed
interval on static indoor scenes; here on CODa, with moving objects. DAAAM itself is not run or changed: its FastSAM
and BoT-SORT services are called with its own config, nothing is captioned and no map is built.

Methods (--methods), all fed by the same FastSAM masks:
  botsort   DAAAM's tracker: FastSAM and BoT-SORT on every frame (the reference)
  botsort_noreid   the same without the CLIP appearance features (with_reid: false), so boxes and motion only
  warp      no network: masks moved with the known poses and depth, assuming a static scene (CPU, numpy)
  dino      masks carried by DINOv3 patch similarity (TRACKGRAPH's idea; it does not publish the settings of this
            step, so the ones of DINO's video segmentation test are used)
  sam1k     SAM 2.1 B+ with SAM1K's windowed attention, prompted with the FastSAM masks
  sam21     the same weights without windows = the official SAM 2.1 tracker (optional, slower)
  sam31     SAM 3.1's own multi-object tracker (Object Multiplex), prompted with the FastSAM masks; no text prompt, its
            detector is not run
  vimo      VimoTracker-Fast (CompVis, arXiv 2612.13468): 512 points placed inside the FastSAM masks are followed, and
            every mask moves with its points (point_masks.py); float16, compiled
  vimo_1024 the same with 1,024 points; vimo_fp32: 512 points in float32 and not compiled, to check the accuracy of
            float16 (its time does not count)
All but the two botsort methods run at every keyframe interval in --intervals. At a keyframe the carried masks are
matched with the new FastSAM masks (track_core.run_keyframed).

  python3 track_compare.py $CODA_ROOT --seq 4 --first 6630 --count 400 --boxes $BOXES --out DIR \\
      --sam-checkpoint sam2.1_hiera_base_plus.pt

$CODA_ROOT is a folder as DAAAM reads it (2d_rect, 3d_raw_estimated, calibrations with the _undist files, poses,
timestamps), --boxes the folder with CODa's 3d_bbox_os1_<seq>_<frame>.json files. Without --boxes there are no
identity scores. Needs the DAAAM image; dino: timm; sam1k, sam21: the sam1k and sam2 packages; sam31: the sam3
package and its checkpoint in the Hugging Face cache (slurm/sam3_setup.sbatch on feature/sam3-masklets); vimo: the
vimo package and $VIMO_WEIGHTS (scripts/trackers/get_vimo.sh).

Output in --out (written after every run, so a timeout keeps the finished ones):
  results.csv     one row per method and interval:
      ms_per_frame = segment_ms (FastSAM, spread over all frames) + track_ms (tracker and keyframe matching)
      peak_gpu_gb: PyTorch only; what runs in TensorRT (FastSAM, BoT-SORT's CLIP) is not in it
      cmc_ms (botsort methods): the part of track_ms that BoT-SORT spends on estimating the camera motion
      seg_recall, seg_iou: share of FastSAM's masks that some track covers with IoU >= 0.5, and the mean best IoU.
          Only frames between keyframes count for the keyframe methods, all frames for the botsort methods
      held_recall, new_share (keyframe methods): seg_recall without the masks that are new, i.e. less than half in the
          picture at the last keyframe (known from pose and depth), so nothing could have been carried; and their share
      passed_on (botsort methods): tracks / FastSAM masks. BoT-SORT carries nothing, it only drops masks
      for all / moving / static annotated objects (moving: of a class that can move, and ends > 1 m from its start).
      A track is a part of an object if --part-share of its pixels are on it, and an object can have several parts:
          cover        share of the object's visible pixels under its parts
          cover_kept   the same --id-gap frames later, counting only parts that had the same number on it before
          id_kept, id_jumped, id_drifted, id_gone: what became of the parts after --id-gap frames: still on the object,
                       on another object, in the image but on no object, no longer there. Look at cover too: a method
                       that holds few parts can still keep those few
      The row "fastsam" has the cover of FastSAM's own masks on every frame: the most a tracker can reach
  per_frame.csv   costs and track count per frame          objects.csv   the sums per annotated object
  overlaps.csv    pixels of every track on every object, to compute the scores again with other thresholds
  overlay_<frame>.jpg   the same frame for every method    settings.json
  parts_<frame>.jpg     left the visible pixels of the objects, right FastSAM's masks with their share on an object:
                        coloured = part, grey = not
  points.csv (vimo methods)   per frame and track: its area in the keyframe, points placed, points visible, and how the
                        mask was moved (affine, similar, shift, none)
  saved/ (--save-labels)   images, label maps and points of every frame, for visualize.py
Image loading is not timed. The first use of each model is a warm-up and not timed either.
"""
import argparse
import csv
import dataclasses
import gc
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track_core as tc

DEV = "cuda" if torch.cuda.is_available() else "cpu"
GROUPS = ("all", "moving", "static")
SCORES = ("objects", "cover", "cover_kept", "outlines", "id_kept", "id_jumped", "id_drifted", "id_gone")


def clock():
    if DEV == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


# ---------------------------------------------------------------- data

class Clip:
    """Frames first .. first+count-1 of a CODa folder, read with DAAAM's own loader and kept in memory."""

    def __init__(self, root, seq, first, count):
        from daaam.datasets import CodaDataset
        ds = CodaDataset(Path(root), sequence=seq, compute_velocities=False)
        if first + count > len(ds):
            sys.exit(f"ERROR: sequence {seq} has {len(ds)} frames, asked for {first}..{first + count - 1}")
        # The loader goes by position in the sorted list; make sure that is the CODa frame number.
        self.paths = ds.image_paths["cam0"][first:first + count]
        numbers = [int(p.stem.rsplit("_", 1)[1]) for p in self.paths]
        if numbers != list(range(first, first + count)):
            sys.exit(f"ERROR: image {first} in the list is CODa frame {numbers[0]}; frames missing in the folder?")
        self.first, self.K = first, np.asarray(ds.calibrations["cam0"]["intrinsics"], float)
        self.T_cam_os1 = np.asarray(ds.os1_to_cam_transforms["cam0"], float)
        self.rgb, self.depth, self.T_world_cam, self.T_world_os1 = [], [], [], []
        for i in range(first, first + count):
            f = ds[i]
            if f.depth_image is None or f.transform is None:
                sys.exit(f"ERROR: no depth or pose for frame {i}")
            if f.depth_image.shape != f.rgb_image.shape[:2]:
                sys.exit(f"ERROR: depth {f.depth_image.shape} and image {f.rgb_image.shape[:2]} differ in size")
            self.rgb.append(f.rgb_image)
            self.depth.append(f.depth_image)
            self.T_world_cam.append(tc.pose7_to_matrix(f.transform))
            xyz, quat = ds.get_raw_os1_pose(i)
            self.T_world_os1.append(tc.pose7_to_matrix(np.concatenate([xyz, quat])))

    def __len__(self):
        return len(self.rgb)


def load_boxes(folder, seq, clip, max_range, min_pixels):
    """Visible pixels of every annotated object per clip frame (None: frame not annotated), and the moving ones."""
    objects, path, cls = [], {}, {}
    for t in range(len(clip)):
        f = Path(folder) / f"3d_bbox_os1_{seq}_{clip.first + t}.json"
        if not f.exists():
            objects.append(None)
            continue
        seen = {}
        for b in json.loads(f.read_text())["3dbbox"]:
            centre = clip.T_world_os1[t] @ [b["cX"], b["cY"], b["cZ"], 1.0]
            path.setdefault(b["instanceId"], []).append(centre[:3])
            cls[b["instanceId"]] = b["classId"]
            px = tc.box_pixels(b, clip.depth[t], clip.K, clip.T_cam_os1, max_range)
            if px is not None and len(px) >= min_pixels:
                seen[b["instanceId"]] = px
        objects.append(seen)
    if all(o is None for o in objects):
        sys.exit(f"ERROR: no 3d_bbox_os1_{seq}_<frame>.json for this clip in {folder}")
    return objects, {k for k, p in path.items() if tc.moves(cls[k], p)}


class Segments:
    """FastSAM masks of every clip frame, computed once with DAAAM's service and timed one by one."""

    def __init__(self, clip, cfg):
        from daaam.segmentation import SegmentationService
        service = SegmentationService(cfg.segmentation)
        service.warmup()
        service.segment(clip.rgb[0])
        self.shape, self.dets, self.packed, self.ms, self.lab = clip.rgb[0].shape[:2], [], [], [], []
        for img in clip.rgb:
            t = clock()
            dets, masks = service.segment(img)
            self.ms.append((clock() - t) * 1000)
            masks = np.array(masks, bool).reshape(-1, *self.shape)
            self.dets.append(np.asarray(dets, np.float32).reshape(-1, 6))
            self.packed.append(np.packbits(masks.reshape(len(masks), -1), axis=1))
            self.lab.append(tc.paint(masks, range(1, len(masks) + 1), self.shape).astype(np.uint16))
        self.clip, self.seen = clip, {}
        if not sum(len(d) for d in self.dets):      # the service logs errors and returns nothing instead of raising
            sys.exit("ERROR: FastSAM found nothing in the whole clip; see its log lines above")

    def masks(self, t):
        n = self.shape[0] * self.shape[1]
        return np.unpackbits(self.packed[t], axis=1, count=n).astype(bool).reshape(-1, *self.shape)

    def known(self, k, t):
        """Share of each mask of frame t (by its id in lab[t]) that was in the picture of keyframe k already."""
        if (k, t) not in self.seen:
            c, lab = self.clip, self.lab[t].ravel()
            seen = tc.seen_before(c.depth[t], c.K, np.linalg.inv(c.T_world_cam[k]) @ c.T_world_cam[t])
            self.seen[k, t] = np.bincount(lab, weights=seen.ravel()) / np.maximum(np.bincount(lab), 1)
        return self.seen[k, t]


# ---------------------------------------------------------------- propagation: call(k0, k1, lab) -> labs, ms

class Warp:
    def __init__(self, clip, a):
        self.clip, self.step = clip, a.warp_step

    def __call__(self, k0, k1, lab):
        c, labs, ms = self.clip, [], []
        for t in range(k0 + 1, k1 + 1):
            t0 = time.perf_counter()
            T = np.linalg.inv(c.T_world_cam[k0]) @ c.T_world_cam[t]
            labs.append(tc.warp_labels(lab, c.depth[k0], c.depth[t], c.K, T, step=self.step))
            ms.append((time.perf_counter() - t0) * 1000)
        return labs, ms


class Dino:
    """Every patch takes the labels of its most similar patches in the keyframe and the last few frames."""
    PATCH = 16

    def __init__(self, clip, a):
        import timm
        self.clip, self.context, self.radius = clip, a.dino_context, a.dino_radius
        self.topk, self.temp = a.dino_topk, a.dino_temperature
        self.net = timm.create_model(a.dino_model, pretrained=not a.dino_random, num_classes=0).to(DEV).eval()
        self.H, self.W = clip.rgb[0].shape[:2]
        s = a.dino_size / min(self.H, self.W)
        self.h, self.w = (round(x * s / self.PATCH) for x in (self.H, self.W))     # patches
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV)[:, None, None]
        y, x = torch.meshgrid(torch.arange(self.h), torch.arange(self.w), indexing="ij")
        y, x = y.flatten(), x.flatten()
        self.far = (((y[:, None] - y[None]).abs() > self.radius) | ((x[:, None] - x[None]).abs() > self.radius)).to(DEV)
        self.patch_of = (torch.arange(self.H)[:, None] * self.h // self.H * self.w
                         + torch.arange(self.W)[None] * self.w // self.W).to(DEV)

    def features(self, img):
        x = cv2.resize(img, (self.w * self.PATCH, self.h * self.PATCH), interpolation=cv2.INTER_AREA)
        x = (torch.from_numpy(x).to(DEV).permute(2, 0, 1).float() / 255 - self.mean) / self.std
        with torch.autocast(DEV, dtype=torch.bfloat16):
            f = self.net.forward_intermediates(x[None], indices=1, norm=True, intermediates_only=True)[0][0]
        return torch.nn.functional.normalize(f.float().flatten(1).T, dim=1)      # [patches, channels]

    @torch.inference_mode()
    def __call__(self, k0, k1, lab):
        t0 = clock()
        ids, idx = tc.compact(lab)
        m, n = len(ids), self.h * self.w
        # Share of every label in every patch. TRACKGRAPH gives a patch to one mask only; shares keep thin objects.
        flat = self.patch_of.flatten() * m + torch.from_numpy(idx.ravel()).to(DEV)
        y = torch.bincount(flat, minlength=n * m).reshape(n, m).float()
        refs = [(self.features(self.clip.rgb[k0]), y / y.sum(1, keepdim=True))]
        ids_t = torch.from_numpy(ids.astype(np.int32)).to(DEV)
        labs, ms = [], []
        for t in range(k0 + 1, k1 + 1):
            f = self.features(self.clip.rgb[t])
            sim = torch.cat([(f @ r.T).masked_fill(self.far, float("-inf")) for r, _ in refs], 1)
            top, at = sim.topk(self.topk, 1)
            y = (torch.cat([l for _, l in refs])[at] * (top / self.temp).softmax(1)[..., None]).sum(1)
            up = torch.nn.functional.interpolate(y.T.reshape(1, m, self.h, self.w), (self.H, self.W), mode="bilinear")
            labs.append(ids_t[up[0].argmax(0)].cpu().numpy())
            refs = refs[:1] + (refs[1:] + [(f, y)])[-self.context:]
            t1 = clock()
            ms.append((t1 - t0) * 1000)              # the keyframe's own features count for the first frame
            t0 = t1
        return labs, ms


class Sam:
    """SAM 2.1 through SAM1K's tracker. It takes prompts in the first frame only, so every keyframe starts anew."""

    def __init__(self, clip, a, **options):
        import sam1k.api
        self.api, self.clip = sam1k.api, clip
        self.model = sam1k.api.SAM1K.from_pretrained("sam2.1", a.sam_checkpoint, **options)

    def __call__(self, k0, k1, lab):
        ids = [int(i) for i in np.unique(lab) if i > 0]
        if not ids:
            return [np.zeros_like(lab)] * (k1 - k0), [0.0] * (k1 - k0)
        tmp = tempfile.mkdtemp(prefix="sam_frames_")
        try:
            for j, p in enumerate(self.clip.paths[k0:k1 + 1]):      # SAM 2 lists *.jpg but opens them by content
                os.symlink(os.path.abspath(p), os.path.join(tmp, f"{j:05d}.jpg"))
            labs, ms, m = [], [], self.model
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                # Body of SAM1K.track, split so that reading the images is not timed.
                state = m.model.init_state(video_path=tmp, offload_video_to_cpu=False)
                H, W = state["video_height"], state["video_width"]
                t0 = clock()
                prompt = torch.as_tensor(lab.astype(np.int64)).cuda()
                ids_t = torch.as_tensor(ids, device="cuda")
                spent = 0.0
                for j, lr in m.tracker.track(state["images"], (H, W), masks=self.api.LabelMasks(prompt, ids)):
                    out = m.labels(lr, ids_t, H, W).cpu().numpy().astype(np.int32) if j else None
                    t1 = clock()
                    spent += (t1 - t0) * 1000
                    if j:
                        labs.append(out)
                        ms.append(spent)             # the prompt frame counts for the first frame after it
                        spent = 0.0
                    t0 = t1
            return labs, ms
        finally:
            shutil.rmtree(tmp)


class Sam31:
    """SAM 3.1's multi-object tracker, started from the keyframe's masks; every keyframe starts anew, as in Sam.

    SAM 3.1's public API takes text or points only. Its text detector hands masks to the tracker with add_new_masks
    (Sam3MultiplexBase._tracker_add_new_objects, facebookresearch/sam3 @ 8a0d491); this class does the same with the
    given masks. The image encoder runs once per frame and the detector never. Resizing the image is timed.
    """
    SIZE = 1008

    def __init__(self, clip, a):
        from sam3.model_builder import build_sam3_predictor
        self.clip = clip
        # Same options as in scripts/sam3/masklets.py (feature/sam3-masklets), which ran on Marvin.
        model = build_sam3_predictor(version="sam3.1", compile=False, use_fa3=False).model
        self.tracker, self.encoder = model.tracker, model.detector.backbone.vision_backbone
        # The tracker's constructor switches on bfloat16 autocast for the whole process and leaves it on; switch it off,
        # or the methods after this one would run with it.
        self.tracker.bf16_context.__exit__(None, None, None)
        del model                                    # text encoder and detector are not needed
        gc.collect()
        torch.cuda.empty_cache()
        if not a.sam31_eager:                        # SAM1K compiles its image encoder the same way
            self.encoder.forward = torch.compile(self.encoder.forward, mode="max-autotune-no-cudagraphs")

    def features(self, img):
        """The tracker's input for one frame, as Sam3MultiplexBase.run_backbone_and_detection builds it."""
        from sam3.model.data_misc import NestedTensor
        x = torch.from_numpy(img).to(DEV).permute(2, 0, 1)[None].float() / 255
        x = torch.nn.functional.interpolate(x, (self.SIZE, self.SIZE), mode="bilinear", antialias=True) * 2 - 1
        _, _, inter, inter_pos, prop, prop_pos = self.encoder(x, need_sam3_out=False)
        out = {}
        for key, maps, pos, decoder in (("interactive", inter, inter_pos, self.tracker.interactive_sam_mask_decoder),
                                        ("sam2_backbone_out", prop, prop_pos, self.tracker.sam_mask_decoder)):
            f = [decoder.conv_s0(maps[0].tensors), decoder.conv_s1(maps[1].tensors), maps[2].tensors]
            out[key] = dict(vision_features=f[-1], vision_mask=None, vision_pos_enc=pos,
                            backbone_fpn=[NestedTensor(m, None) for m in f])
        return x, out

    def __call__(self, k0, k1, lab):
        ids = [int(i) for i in np.unique(lab) if i > 0]
        if not ids:
            return [np.zeros_like(lab)] * (k1 - k0), [0.0] * (k1 - k0)
        labs, ms, tr = [], [], self.tracker
        with torch.inference_mode(), torch.autocast(DEV, dtype=torch.bfloat16):
            t0 = clock()
            ids_t = torch.as_tensor(ids, device=DEV)
            masks = (torch.as_tensor(lab, device=DEV)[None] == ids_t[:, None, None]).float()
            masks = torch.nn.functional.interpolate(masks[None], (tr.input_mask_size,) * 2, mode="bilinear")[0] > 0.5
            cache = {0: self.features(self.clip.rgb[k0])}
            state = tr.init_state(video_height=lab.shape[0], video_width=lab.shape[1], num_frames=k1 - k0 + 1,
                                  cached_features=cache)
            tr.add_new_masks(inference_state=state, frame_idx=0, obj_ids=ids, masks=masks, add_mask_to_memory=True)
            tr.propagate_in_video_preflight(state, run_mem_encoder=True)
            for j in range(1, k1 - k0 + 1):
                cache.pop(j - 1)
                cache[j] = self.features(self.clip.rgb[k0 + j])
                (_, got, _, logits, _), = tr.propagate_in_video(state, start_frame_idx=j, max_frame_num_to_track=0,
                                                                reverse=False, tqdm_disable=True)
                assert got == ids, "SAM 3.1 changed the order of the objects"
                best, at = logits[:, 0].max(0)       # one object per pixel, 0 where no object is positive
                labs.append(torch.where(best > 0, ids_t[at], 0).cpu().numpy().astype(np.int32))
                t1 = clock()
                ms.append((t1 - t0) * 1000)          # the keyframe's features and prompt count for the first frame
                t0 = t1
        return labs, ms


class Vimo:
    """VimoTracker-Fast: follows points placed in the keyframe's masks, and every mask moves with its points.

    The model sees one frame at a time, at 256 x 256, and carries a state from frame to frame. It takes points only
    with its first frame, so every keyframe starts anew, as in Sam. The loop is FastTracker._track of vimo-tracker
    @ 6116265, opened up to get each frame's result and time. Resizing the image is timed."""
    SIZE = 256

    def __init__(self, clip, a, points=512, half=True, compiled=True):
        import point_masks
        from vimo import load
        from vimo.tracker import resize
        self.pm, self.resize, self.clip, self.points, self.half = point_masks, resize, clip, points, half
        self.model = load("fast", device=DEV, compile=compiled).model
        H, W = clip.rgb[0].shape[:2]
        self.scale = np.array([self.SIZE / W, self.SIZE / H], np.float32)
        self.log = []                                # one dict per carried frame, for points.csv and visualize.py

    def follow(self, img, state, query=None):
        """One frame: points (x, y) in image pixels, whether each is visible, and the new state."""
        x = self.resize(torch.from_numpy(img).to(DEV)[None].float(), (self.SIZE, self.SIZE)) / 127.5 - 1
        yx, _, visible, state = self.model(x[None], query_points=query, state=state)
        return yx[0, 0].float().flip(-1).cpu().numpy() / self.scale, (visible[0, 0, :, 0] > 0).cpu().numpy(), state

    @torch.no_grad()
    def __call__(self, k0, k1, lab):
        labs, ms = [], []
        with torch.autocast(DEV, dtype=torch.float16, enabled=self.half and DEV == "cuda"):
            t0 = clock()
            start, owner = self.pm.place_points(lab, self.points)
            masks = self.pm.Masks(lab)
            yx = torch.from_numpy((start * self.scale)[:, ::-1].copy()).to(DEV)
            query = torch.cat([torch.zeros_like(yx[:, :1]), yx], 1)[None]          # (frame 0, y, x)
            _, _, state = self.follow(self.clip.rgb[k0], None, query)
            for t in range(k0 + 1, k1 + 1):
                m0 = clock()
                now, visible, state = self.follow(self.clip.rgb[t], state)
                m1 = clock()
                moved, rows = masks.move(start, now, visible, owner)
                labs.append(moved)
                t1 = clock()
                ms.append((t1 - t0) * 1000)          # placing the points counts for the first frame after the keyframe
                self.log.append(dict(keyframe=k0, frame=t, start=start, now=now, visible=visible, owner=owner,
                                     rows=rows, model_ms=(m1 - m0) * 1000))
                t0 = clock()
        return labs, ms


PROPAGATORS = dict(warp=Warp, dino=Dino, sam1k=Sam, sam21=lambda clip, a: Sam(clip, a, classes=[64]), sam31=Sam31,
                   vimo=Vimo, vimo_1024=lambda clip, a: Vimo(clip, a, points=1024),
                   vimo_fp32=lambda clip, a: Vimo(clip, a, half=False, compiled=False))
BOTSORT = dict(botsort=True, botsort_noreid=False)      # FastSAM on every frame; value: with_reid


# ---------------------------------------------------------------- runs

def run_botsort(clip, seg, cfg, with_reid, on_frame):
    from daaam.tracking import TrackingService
    tracker = TrackingService(dataclasses.replace(cfg.tracking, with_reid=with_reid))
    tracker.warmup()
    cmc, estimate, spent = tracker.tracker.tracker.cmc, tracker.tracker.tracker.cmc.apply, []

    def timed(*args, **kw):                          # runs on the CPU, so the GPU needs no synchronisation
        t0 = time.perf_counter()
        out = estimate(*args, **kw)
        spent.append((time.perf_counter() - t0) * 1000)
        return out
    cmc.apply = timed
    for t, img in enumerate(clip.rgb):
        spent.clear()
        t0 = clock()
        tracks = tracker.update(seg.dets[t], img)
        ms = (clock() - t0) * 1000
        tracks = [(int(x[4]), int(x[7])) for x in tracks if 0 <= int(x[7]) < len(seg.dets[t])]
        masks = seg.masks(t)
        lab = tc.paint([masks[m] for _, m in tracks], [i for i, _ in tracks], seg.shape)
        on_frame(t, lab, False, seg.ms[t], ms, sum(spent))


class Recorder:
    """Scores one run frame by frame, so that no label maps have to be kept."""

    def __init__(self, seg, objects, parts, keep, carries, save=False):
        self.save, self.labels = save, []
        self.seg, self.objects, self.keep, self.parts, self.carries = seg, objects, set(keep), parts, carries
        self.frames, self.kept, self.n, self.key = [], {}, np.zeros(5), 0

    def __call__(self, t, lab, key, seg_ms, track_ms, cmc_ms=None):
        self.frames.append((t, int(key), round(seg_ms, 2), round(track_ms, 2), len(np.unique(lab[lab > 0])),
                            len(self.seg.dets[t]), cmc_ms))
        if key:
            self.key = t
        else:
            ids, best = tc.segment_matches(lab, self.seg.lab[t])
            old = self.seg.known(self.key, t)[ids] >= 0.5 if self.carries else np.zeros(len(ids), bool)
            self.n += len(ids), (best >= 0.5).sum(), best.sum(), old.sum(), (best[old] >= 0.5).sum()
        if self.objects and self.objects[t] is not None:
            self.parts.add(t, lab, self.objects[t])
        if t in self.keep:
            self.kept[t] = lab.astype(np.int32)
        if self.save:
            self.labels.append(lab.astype(np.uint16))

    def row(self, moving):
        f = np.array([x[:6] for x in self.frames], float)
        n, held, iou, old, old_held = self.n
        out = dict(ms_per_frame=(f[:, 2] + f[:, 3]).mean(), segment_ms=f[:, 2].mean(), track_ms=f[:, 3].mean(),
                   track_ms_median=np.median(f[:, 3]), track_ms_p90=np.percentile(f[:, 3], 90),
                   cmc_ms=None if self.carries else np.mean([x[6] for x in self.frames]),
                   tracks_per_frame=f[:, 4].mean(), seg_recall=held / n if n else None, seg_iou=iou / n if n else None,
                   held_recall=old_held / old if old else None,
                   new_share=1 - old / n if self.carries and n else None,
                   passed_on=None if self.carries else f[:, 4].sum() / f[:, 5].sum())
        return dict(out, **group_scores(self.parts, moving)) if self.objects else out


def group_scores(parts, moving):
    every, out = {r[1] for r in parts.table}, {}
    for g, names in zip(GROUPS, (every, every & moving, every - moving)):
        s = parts.summary(names)
        out.update({f"{g}_{k}": s[k] for k in SCORES})
    return out


def overlay(img, lab, text, width=612):
    ids = np.unique(lab)                             # 0: left as it is, -1: grey
    colour = np.array([[128] * 3 if i < 0 else np.random.default_rng(int(i)).integers(40, 256, 3) for i in ids],
                      np.uint8)
    paint = colour[np.searchsorted(ids, lab)]
    out = np.where(lab[..., None] != 0, (0.45 * img + 0.55 * paint).astype(np.uint8), img)
    out = cv2.resize(out, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (0, 0), (width, 26), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_overlays(out, clip, seg, panels, keep):
    for t in keep:
        tiles = [overlay(clip.rgb[t], seg.lab[t].astype(np.int32), "FastSAM on this frame (colours = no identity)")]
        tiles += [overlay(clip.rgb[t], kept[t], name) for name, kept in panels.items() if t in kept]
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(str(out / f"overlay_{clip.first + t}.jpg"), grid[..., ::-1])


def write_parts(out, clip, seg, objects, parts, keep):
    """Check of --part-share: the visible pixels of the objects next to FastSAM's masks."""
    for t in keep:
        if objects[t] is None:
            continue
        img, names = clip.rgb[t], sorted(objects[t])
        boxes = np.zeros(img.shape[:2], np.int32)
        for i, k in enumerate(names, 1):
            boxes.ravel()[objects[t][k]] = i
        lab, shown, text = seg.lab[t], np.zeros(img.shape[:2], np.int32), []
        part_of = {m: k for k, (_, own) in parts.parts().get(t, {}).items() for m in own}
        for _, k, _, m, on, area in (r for r in parts.table if r[0] == t and r[3] and r[4] >= 0.3 * r[5]):
            if part_of.get(m, k) == k:
                shown[lab == m] = names.index(k) + 1 if m in part_of else -1
                text.append((lab == m, f"{100 * on / area:.0f}"))
        tiles = [overlay(img, boxes, "objects (3D boxes + depth)"), overlay(img, shown, "FastSAM masks, % on object")]
        scale = tiles[0].shape[1] / img.shape[1]
        for mask, label in [(boxes == i, k) for i, k in enumerate(names, 1)]:
            put(tiles[0], mask, label, scale)
        for mask, label in text:
            put(tiles[1], mask, label, scale)
        cv2.imwrite(str(out / f"parts_{clip.first + t}.jpg"), np.hstack(tiles)[..., ::-1])


def put(tile, mask, label, scale):
    if mask.any():
        y, x = (np.median(c) * scale for c in np.nonzero(mask))
        cv2.putText(tile, label, (int(x) - 12, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)


def save_clip(out, clip, seg, objects):
    """Images, FastSAM's masks and the annotated objects of every frame, for visualize.py."""
    out.mkdir(exist_ok=True)
    for t, img in enumerate(clip.rgb):
        cv2.imwrite(str(out / f"{clip.first + t}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    np.savez_compressed(out / "labels_fastsam_1.npz", labels=np.stack(seg.lab))
    if objects:
        names = sorted({k for o in objects if o for k in o})
        maps = np.zeros((len(clip), *seg.shape), np.uint16)
        for t, o in enumerate(objects):
            for k, px in (o or {}).items():
                maps[t].ravel()[px] = names.index(k) + 1
        np.savez_compressed(out / "objects.npz", labels=maps, names=names)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in reversed(rows) for k in r))     # the last row has all columns in order
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coda_root")
    p.add_argument("--seq", default="4")
    p.add_argument("--first", type=int, default=6630)
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--boxes", help="folder with 3d_bbox_os1_<seq>_<frame>.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--config", help="DAAAM pipeline config (default: DAAAM's config/pipeline_config_coda.yaml)")
    p.add_argument("--methods", nargs="+", default=["botsort", "botsort_noreid", "warp", "dino", "sam1k", "sam31"],
                   choices=[*BOTSORT, *PROPAGATORS])
    p.add_argument("--intervals", nargs="+", type=int, default=[6, 12, 24])
    p.add_argument("--match-iou", type=float, default=0.3, help="carried mask = new mask at a keyframe")
    p.add_argument("--part-share", type=float, default=0.7, help="a track is a part of an object if this share of "
                   "its pixels is on the object")
    p.add_argument("--min-part", type=int, default=100, help="smallest part of an object in pixels")
    p.add_argument("--id-gap", type=int, default=12, help="frames after which a part must still have its number")
    p.add_argument("--max-range", type=float, default=20.0, help="annotated objects up to this distance (m)")
    p.add_argument("--min-pixels", type=int, default=400, help="smallest visible part of an annotated object; "
                   "400 is DAAAM's own smallest mask on CODa")
    p.add_argument("--warp-step", type=int, default=2)
    p.add_argument("--dino-model", default="vit_small_plus_patch16_dinov3.lvd1689m", help="timm name")
    p.add_argument("--dino-size", type=int, default=720, help="short image side, as in TRACKGRAPH")
    p.add_argument("--dino-context", type=int, default=7, help="previous frames used besides the keyframe")
    p.add_argument("--dino-radius", type=int, default=12, help="search window in patches")
    p.add_argument("--dino-topk", type=int, default=5)
    p.add_argument("--dino-temperature", type=float, default=0.1)
    p.add_argument("--dino-random", action="store_true", help="untrained weights, for tests only")
    p.add_argument("--sam-checkpoint", help="sam2.1_hiera_base_plus.pt")
    p.add_argument("--sam31-eager", action="store_true", help="do not compile SAM 3.1's image encoder (slower)")
    p.add_argument("--overlay-interval", type=int, default=12, help="interval shown in the overlays")
    p.add_argument("--overlays", type=int, default=6, help="number of overlay frames")
    p.add_argument("--save-labels", action="store_true", help="keep every frame's label maps and points (short clips)")
    a = p.parse_args(argv)
    if min(a.intervals) < 2:
        p.error("--intervals must be >= 2 (1 is FastSAM on every frame)")
    if {"sam1k", "sam21"} & set(a.methods) and not (a.sam_checkpoint and Path(a.sam_checkpoint).is_file()):
        p.error("sam1k and sam21 need --sam-checkpoint FILE")
    return a


def main(argv=None):
    a = parse_args(argv)
    from daaam import ROOT_DIR
    from daaam.config import PipelineConfig
    a.config = a.config or str(Path(ROOT_DIR) / "config/pipeline_config_coda.yaml")
    cfg = PipelineConfig.from_yaml(a.config, validate_files=False)
    a.out.mkdir(parents=True, exist_ok=True)

    clip = Clip(a.coda_root, a.seq, a.first, a.count)
    objects, moving = load_boxes(a.boxes, a.seq, clip, a.max_range, a.min_pixels) if a.boxes else (None, set())
    if objects:
        seen = {k for o in objects if o for k in o}
        print(f"{sum(o is not None for o in objects)}/{len(clip)} frames annotated, {len(seen)} objects visible, "
              f"moving: {sorted(seen & moving)}", flush=True)
    seg = Segments(clip, cfg)
    print(f"FastSAM: {np.median(seg.ms):.1f} ms median, {np.mean([len(d) for d in seg.dets]):.1f} masks per frame",
          flush=True)
    settings = dict(vars(a), out=str(a.out), device=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
                    torch=torch.__version__, moving=sorted(moving), errors={})
    # Overlays from the end of a keyframe interval, where carried masks are oldest.
    gap = a.overlay_interval
    ends = list(range(gap - 1, len(clip), gap))
    keep = sorted({ends[i] for i in np.linspace(0, len(ends) - 1, min(a.overlays, len(ends))).round().astype(int)}) \
        if ends else []

    if a.save_labels:
        save_clip(a.out / "saved", clip, seg, objects)
    results, frames, per_object, raw, points, panels = [], [], [], [], [], {}

    def add_raw(method, interval, parts):
        raw.extend(dict(zip(("method", "interval", *parts.FIELDS), (method, interval, clip.first + r[0], *r[1:])))
                   for r in parts.table)
    new_parts = lambda: tc.PartScore(a.part_share, a.id_gap, a.min_part)
    if objects:                                      # FastSAM's own masks: the cover no tracker can exceed
        own = new_parts()
        for t, o in enumerate(objects):
            if o is not None:
                own.add(t, seg.lab[t], o)
        s = group_scores(own, moving)
        results.append(dict(method="fastsam", interval=1, frames=len(clip),
                            **{f"{g}_{k}": s[f"{g}_{k}"] for g in GROUPS for k in ("objects", "cover")}))
        add_raw("fastsam", 1, own)
        write_parts(a.out, clip, seg, objects, own, keep)
        print(f"FastSAM's own masks cover {s['all_cover']:.2f} of the objects' pixels", flush=True)
    for method in a.methods:
        try:
            if DEV == "cuda":
                torch.cuda.empty_cache()
            carry = None
            if method not in BOTSORT:
                carry = PROPAGATORS[method](clip, a)
                first = tc.paint(seg.masks(0), range(1, len(seg.dets[0]) + 1), seg.shape)
                carry(0, min(max(a.intervals), len(clip) - 1), first)              # warm-up
            for interval in [1] if carry is None else a.intervals:
                if DEV == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                rec = Recorder(seg, objects, new_parts(), keep if interval in (1, gap) else [], carry is not None,
                               a.save_labels)
                log = getattr(carry, "log", [])
                log.clear()                          # of the warm-up or the last interval
                if carry is None:
                    run_botsort(clip, seg, cfg, BOTSORT[method], rec)
                else:
                    tc.run_keyframed(len(clip), interval, lambda t: (seg.masks(t), seg.ms[t]), carry, a.match_iou,
                                     rec, clock)
                row = dict(method=method, interval=interval, frames=len(rec.frames), **rec.row(moving))
                if log:
                    row["model_ms"] = float(np.mean([x["model_ms"] for x in log]))
                    points += [dict(method=method, interval=interval, frame=clip.first + x["frame"],
                                    keyframe=clip.first + x["keyframe"], track=i, area=area, points=n, visible=v,
                                    moved=kind) for x in log for i, area, n, v, kind in x["rows"]]
                    write_csv(a.out / "points.csv", points)
                if a.save_labels:
                    name = f"{method}_{interval}.npz"
                    np.savez_compressed(a.out / "saved" / f"labels_{name}", labels=np.stack(rec.labels))
                    if log:
                        np.savez_compressed(a.out / "saved" / f"points_{name}", **{
                            k: np.stack([x[k] for x in log])
                            for k in ("keyframe", "frame", "start", "now", "visible", "owner")})
                row["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else None
                results.append(row)
                frames += [dict(method=method, interval=interval, frame=clip.first + t, keyframe=k, segment_ms=s,
                                track_ms=m, tracks=n, fastsam_masks=d, cmc_ms=c)
                           for t, k, s, m, n, d, c in rec.frames]
                per_object += [dict(method=method, interval=interval, object=k, moving=int(k in moving), **r)
                               for k, r in rec.parts.rows().items()]
                add_raw(method, interval, rec.parts)
                if rec.kept:
                    panels[method if interval == 1 else f"{method}, FastSAM every {interval} frames"] = rec.kept
                write_csv(a.out / "results.csv", results)
                write_csv(a.out / "per_frame.csv", frames)
                if per_object:
                    write_csv(a.out / "objects.csv", per_object)
                    write_csv(a.out / "overlaps.csv", raw)
                write_overlays(a.out, clip, seg, panels, keep)
                show = lambda k: "-" if row.get(k) is None else f"{row[k]:.2f}"
                print(f"{method:14s} every {interval:2d}: {row['ms_per_frame']:6.1f} ms/frame (tracker "
                      f"{row['track_ms']:6.1f}, median {row['track_ms_median']:6.1f}, camera motion {show('cmc_ms')}, "
                      f"point model {show('model_ms')})  "
                      f"seg_recall {show('seg_recall')}  held {show('held_recall')}  new {show('new_share')}  "
                      f"passed on {show('passed_on')}  cover {show('all_cover')}  cover_kept {show('all_cover_kept')}  "
                      f"id_kept all {show('all_id_kept')} moving {show('moving_id_kept')} "
                      f"static {show('static_id_kept')}  jumped {show('all_id_jumped')}", flush=True)
            del carry
        except Exception as e:                       # keep the other methods; the exit code reports it
            traceback.print_exc()
            settings["errors"][method] = f"{type(e).__name__}: {e}"
        (a.out / "settings.json").write_text(json.dumps(settings, indent=1, default=str))
    if settings["errors"]:
        sys.exit(f"ERROR in {settings['errors']}")
    print(f"DONE: {a.out}", flush=True)


if __name__ == "__main__":
    main()
