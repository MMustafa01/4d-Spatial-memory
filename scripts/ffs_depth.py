#!/usr/bin/env python3
"""Stereo depth for whole CODa sequences with Fast-FoundationStereo (FFS), one pass at full size.

Same model settings, focal length and baseline as "FFS full" in scripts/ffs_depth_test.py. Reads the
images either from one of TACC's small zips (JPEG) or from a CODa folder (PNG). Loading and saving run
in the background, so the GPU doesn't wait for them.

  depth  <out>/cam0/<seq>/depth_cam0_<seq>_<frame>.png, uint16, mm: the layout and names of DAAAM-ROS's
         depth_source folders. Existing files are kept, so a rerun continues.
         <out>/INFO_seq<seq>.txt is written once every frame has depth.
  check  FFS on the same frames as JPEG (zip) and as the original PNG (folder); exits with 3 if they
         differ by more than the limits, so a job can stop before computing whole sequences.

Run inside the DAAAM image on a GPU: slurm/ffs_depth.sbatch.
"""
import argparse
import os
import sys
import threading
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from ffs_depth_test import FFS


class Zip:
    """A small CODa zip. Every thread opens it once for itself."""
    def __init__(self, path, seq):
        self.path, self.seq, self.local = path, seq, threading.local()
        names = zipfile.ZipFile(path).namelist()
        self.names = {c: {int(n.rsplit("_", 1)[1].split(".")[0]): n for n in names
                          if n.startswith(f"2d_rect/{c}/{seq}/") and n.endswith((".jpg", ".png"))} for c in ("cam0", "cam1")}

    def read(self, name):
        if not hasattr(self.local, "z"):
            self.local.z = zipfile.ZipFile(self.path)
        return self.local.z.read(name)

    def image(self, cam, f):
        return cv2.imdecode(np.frombuffer(self.read(self.names[cam][f]), np.uint8), cv2.IMREAD_COLOR)

    def calib(self, name):
        return yaml.safe_load(self.read(f"calibrations/{self.seq}/{name}"))


class Folder:
    def __init__(self, root, seq):
        self.root, self.seq = Path(root), seq
        self.names = {c: {int(p.stem.rsplit("_", 1)[1]): p for p in (self.root / f"2d_rect/{c}/{seq}").glob("*.png")}
                      for c in ("cam0", "cam1")}

    def image(self, cam, f):
        return cv2.imread(str(self.names[cam][f]))

    def calib(self, name):
        return yaml.safe_load((self.root / "calibrations" / self.seq / name).read_text())


def fx_baseline(src):
    fx = src.calib("calib_cam0_intrinsics.yaml")["projection_matrix"]["data"][0]
    return fx, float(np.linalg.norm(src.calib("calib_cam0_to_cam1.yaml")["extrinsic_matrix"]["T"]))


def load(src, f):
    pair = src.image("cam0", f), src.image("cam1", f)
    if pair[0] is None or pair[1] is None:
        raise RuntimeError(f"frame {f}: image can't be decoded")
    return pair


def to_mm(disp, fb):
    depth = np.zeros_like(disp)
    depth[disp > 0] = fb / disp[disp > 0]
    return np.clip(depth * 1000, 0, 65535).astype(np.uint16)


def save(path, mm):
    # Written under another name first: a job that is killed can't leave half a depth map behind.
    tmp = path.with_name(f".{path.name}")
    ok, buf = cv2.imencode(".png", mm)
    if not ok:
        raise RuntimeError(f"{path}: PNG encoding failed")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, path)


def run_depth(a, src, model):
    frames, right = sorted(src.names["cam0"]), set(src.names["cam1"])
    if not frames or frames != list(range(len(frames))) or not right.issuperset(frames):
        sys.exit(f"ERROR: seq {a.seq}: cam0 and cam1 don't both have frames 0..N-1 "
                 f"({len(frames)} and {len(right)} images)")
    if len(right) > len(frames):     # seq 21: 13 more, named by raw timestamp instead of frame number
        print(f"seq {a.seq}: ignoring {len(right) - len(frames)} cam1 images without a cam0 frame")
    out = a.out / "cam0" / a.seq
    out.mkdir(parents=True, exist_ok=True)
    target = lambda f: out / f"depth_cam0_{a.seq}_{f}.png"
    todo = [f for f in frames if not target(f).exists()]
    fx, base = fx_baseline(src)
    print(f"seq {a.seq}: {len(frames)} frames, {len(todo)} to do, fx {fx:.2f}, baseline {base:.4f} m", flush=True)
    start = time.time()
    with ThreadPoolExecutor(a.workers) as loaders, ThreadPoolExecutor(a.workers) as savers:
        loading, saving, rest = deque(), deque(), iter(todo)
        for k in range(len(todo)):
            while len(loading) < 2 * a.workers and (f := next(rest, None)) is not None:
                loading.append((f, loaders.submit(load, src, f)))
            f, job = loading.popleft()
            left, right = job.result()
            saving.append(savers.submit(save, target(f), to_mm(model.disparity(left, right, "full"), fx * base)))
            while len(saving) > 4 * a.workers or (saving and saving[0].done()):
                saving.popleft().result()
            if (k + 1) % 500 == 0:
                s = (time.time() - start) / (k + 1)
                print(f"  {k + 1}/{len(todo)}  {s:.3f} s/frame  {s * (len(todo) - k - 1) / 60:.0f} min left", flush=True)
        for job in saving:
            job.result()
    n = sum(target(f).exists() for f in frames)
    print(f"seq {a.seq}: {n} of {len(frames)} depth maps, {(time.time() - start) / 60:.0f} min", flush=True)
    if n != len(frames):
        sys.exit("ERROR: depth incomplete; rerun to continue")
    (a.out / f"INFO_seq{a.seq}.txt").write_text(
        f"method:     Fast-FoundationStereo, one pass at full size, {model.iters} refinement steps\n"
        f"built:      {time.strftime('%Y-%m-%dT%H:%M:%S%z')} (job {os.environ.get('SLURM_JOB_ID', '-')})\n"
        f"gpu:        {model.torch.cuda.get_device_name(0)}\n"
        f"code:       {a.provenance}\n"
        f"images:     {a.images}\n"
        f"fx, base:   {fx} px, {base} m\n"
        f"frames:     {n} of {len(frames)}\n")


def run_check(a, jpg, model):
    png = Folder(a.png_root, a.seq)
    frames = np.array(sorted(set(png.names["cam0"]) & set(png.names["cam1"]) & set(jpg.names["cam0"])))
    frames = frames[np.linspace(0, len(frames) - 1, a.frames).round().astype(int)]
    fx, base = fx_baseline(jpg)
    fs = lambda f: cv2.imread(str(a.fs_depth / f"depth_cam0_{a.seq}_{f - a.fs_offset}.png"), cv2.IMREAD_UNCHANGED)
    diff = {"JPEG vs PNG": [], "PNG vs FS": [], "JPEG vs FS": []}
    psnr = []
    for f in map(int, frames):
        p, j = load(png, f), load(jpg, f)
        psnr.append(cv2.PSNR(p[0], j[0]))
        dp, dj = (to_mm(model.disparity(*x, "full"), fx * base).astype(np.float32) / 1000 for x in (p, j))
        ds = fs(f).astype(np.float32) / 1000
        for name, est, ref in (("JPEG vs PNG", dj, dp), ("PNG vs FS", dp, ds), ("JPEG vs FS", dj, ds)):
            m = (ref > 1) & (ref < 20)
            e = (est[m] - ref[m]) / ref[m]
            diff[name].append((np.median(abs(e)), np.median(e), (abs(e) > .10).mean()))
    print(f"check: {len(frames)} frames of seq {a.seq} ({frames[0]}-{frames[-1]}), JPEG against PNG image: PSNR {np.median(psnr):.1f} dB")
    print("  FFS depth, pixels at 1-20 m, median over frames (worst frame): median difference | bias | more than 10 % apart")
    for name, v in diff.items():
        m, w = np.median(v, axis=0), np.max(np.abs(v), axis=0)
        print(f"  {name:<12} {m[0]:.2%} ({w[0]:.2%}) | {m[1]:+.2%} | {m[2]:.1%} ({w[2]:.1%})")
    m = np.median(diff["JPEG vs PNG"], axis=0)
    ok = m[0] <= a.max_median and m[2] <= a.max_off10
    print(f"  limits: {a.max_median:.0%} median, {a.max_off10:.0%} more than 10 % apart -> {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        sys.exit(3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["depth", "check"])
    p.add_argument("--seq", required=True)
    p.add_argument("--images", type=Path, required=True, help="small zip, or CODa folder with 2d_rect/ and calibrations/")
    p.add_argument("--ffs", type=Path, required=True, help="Fast-FoundationStereo checkout")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--provenance", default="")
    p.add_argument("--out", type=Path, help="depth: output folder")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--png-root", type=Path, help="check: CODa folder with the original PNGs")
    p.add_argument("--fs-depth", type=Path, help="check: folder with FoundationStereo's depth of these frames")
    p.add_argument("--fs-offset", type=int, default=0, help="check: frame number minus number in --fs-depth")
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--max-median", type=float, default=0.01)
    p.add_argument("--max-off10", type=float, default=0.05)
    a = p.parse_args()
    src = Zip(a.images, a.seq) if a.images.suffix == ".zip" else Folder(a.images, a.seq)
    model = FFS(a.ffs, a.ckpt)
    (run_depth if a.mode == "depth" else run_check)(a, src, model)


if __name__ == "__main__":
    main()
