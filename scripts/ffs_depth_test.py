#!/usr/bin/env python3
"""Fast-FoundationStereo (FFS) against FoundationStereo on a few frames of one CODa sequence.

Both are compared with the LiDAR scan of the same frame (3d_comp in CODa's full zip), and with each
other. FoundationStereo's depth is read from <coda-root>/3d_raw_estimated (made by
slurm/depth_foundationstereo.sbatch); FFS runs here, with the same images, focal length and baseline
(depth = fx * |T| / disparity, as in FoundationStereo's scripts/run_coda_depth_estimation.py).

FFS settings compared:
  full   one pass at 1224x1024, 8 refinement steps (the authors' most accurate published setting)
  hiera  a half-size pass, then a full-size one: how FoundationStereo runs on these images
  half   one pass at half size, depth enlarged again (the authors advise widths below 1000 px)

LiDAR points are projected with CODa's own os1 -> rectified cam0 matrix. Points hidden from the camera
by something nearer are dropped. Calibration and timing errors hit both methods alike, so compare the
methods; the LiDAR numbers are not a pure depth error.

Output: summary.txt, points.csv (one row per frame, method, range), view_<frame>.png, depth/<setting>/.
Run inside the DAAAM image on a GPU: slurm/ffs_test.sbatch.
"""
import argparse
import csv
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

RANGES = [(1, 5), (5, 10), (10, 20), (20, 40)]   # metres; DAAAM uses depth up to 20 m on CODa


def load_calib(root, seq):
    c = Path(root) / "calibrations" / str(seq)
    read = lambda n: yaml.safe_load((c / n).read_text())
    fx = read("calib_cam0_intrinsics.yaml")["projection_matrix"]["data"][0]
    base = float(np.linalg.norm(read("calib_cam0_to_cam1.yaml")["extrinsic_matrix"]["T"]))
    P = np.array(read("calib_os1_to_cam0.yaml")["projection_matrix"]["data"]).reshape(3, 4)
    return fx, base, P


def lidar_depth(points, P, h, w, cell=8):
    """LiDAR points (N,4) -> pixel columns, rows, depths of the points cam0 can see."""
    xyz = points[:, :3]
    xyz = xyz[np.linalg.norm(xyz, axis=1) > 0.5]          # no return = 0,0,0
    p = xyz @ P[:, :3].T + P[:, 3]
    p = p[p[:, 2] > 0.5]
    u, v, z = np.round(p[:, 0] / p[:, 2]), np.round(p[:, 1] / p[:, 2]), p[:, 2]
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[ok].astype(int), v[ok].astype(int), z[ok]
    near = np.full((h // cell + 1, w // cell + 1), np.inf, np.float32)
    np.minimum.at(near, (v // cell, u // cell), z)
    near = cv2.erode(near, np.ones((5, 5), np.uint8))      # nearest point within about 2 cells
    vis = z <= near[v // cell, u // cell] * 1.10 + 0.2
    return u[vis], v[vis], z[vis]


def range_stats(est, ref):
    """Relative error of est against ref, both in metres, for one set of points."""
    valid = est > 0
    e = (est[valid] - ref[valid]) / ref[valid]
    if len(e) == 0:
        return dict(n=len(ref), missing=1.0, median_abs=np.nan, bias=np.nan, off10=np.nan, off25=np.nan)
    return dict(n=len(ref), missing=1 - valid.mean(), median_abs=np.median(abs(e)), bias=np.median(e),
                off10=(abs(e) > .10).mean(), off25=(abs(e) > .25).mean())


class FFS:
    def __init__(self, repo, ckpt, iters=8, max_disp=192):
        import torch
        sys.path.insert(0, str(repo))
        from core.utils.utils import InputPadder
        from Utils import AMP_DTYPE, set_seed
        self.torch, self.Padder, self.dtype, self.iters = torch, InputPadder, AMP_DTYPE, iters
        set_seed(0)
        torch.autograd.set_grad_enabled(False)
        self.model = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model.args.valid_iters = iters
        self.model.args.max_disp = max_disp
        self.model.cuda().eval()

    def disparity(self, left, right, setting):
        """BGR images -> disparity in full-size pixels at the input size."""
        t = self.torch
        h, w = left.shape[:2]
        s = 0.5 if setting == "half" else 1.0
        if s != 1:
            left, right = (cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for i in (left, right))
        a, b = (t.as_tensor(i[..., ::-1].copy()).cuda().float()[None].permute(0, 3, 1, 2) for i in (left, right))
        pad = self.Padder(a.shape, divis_by=32, force_square=False)
        a, b = pad.pad(a, b)
        with t.amp.autocast("cuda", enabled=True, dtype=self.dtype):
            if setting == "hiera":
                d = self.model.run_hierachical(a, b, iters=self.iters, test_mode=True, small_ratio=0.5)
            else:
                d = self.model.forward(a, b, iters=self.iters, test_mode=True, optimize_build_volume="pytorch1")
        d = pad.unpad(d.float()).cpu().numpy().reshape(left.shape[:2]).clip(0, None)
        return d if s == 1 else cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST) / s


def picture(path, left, depths, lidar):
    """Left image with LiDAR points on top of one depth image per method (red = near, blue = 20 m)."""
    def colour(d):
        c = cv2.applyColorMap((255 * (1 - np.clip(d / 20, 0, 1))).astype(np.uint8), cv2.COLORMAP_TURBO)
        c[d <= 0] = 0
        return c
    img = left.copy()
    u, v, z = lidar
    for x, y, c in zip(u, v, colour(z.astype(np.float32)[:, None])[:, 0]):
        cv2.circle(img, (int(x), int(y)), 2, tuple(int(k) for k in c), -1)
    tiles = [("image + LiDAR", img)] + [(n, colour(d)) for n, d in depths.items()]
    out = []
    for name, t in tiles:
        t = cv2.resize(t, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        cv2.putText(t, name, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 5)
        cv2.putText(t, name, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        out.append(t)
    cv2.imwrite(str(path), np.hstack(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coda-root", type=Path, required=True)
    p.add_argument("--seq", default="0")
    p.add_argument("--lidar-zip", type=Path, required=True, help="CODa's full zip of the sequence")
    p.add_argument("--ffs", type=Path, required=True, help="Fast-FoundationStereo checkout")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--settings", nargs="+", default=["full", "hiera", "half"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    seq = a.seq
    img = lambda cam, f: a.coda_root / f"2d_rect/{cam}/{seq}/2d_rect_{cam}_{seq}_{f}.png"
    ref = lambda f: a.coda_root / f"3d_raw_estimated/cam0/{seq}/depth_cam0_{seq}_{f}.png"
    total = len(list((a.coda_root / f"3d_raw_estimated/cam0/{seq}").glob("*.png")))
    frames = np.unique(np.linspace(0, total - 1, a.frames).round().astype(int))
    fx, base, P = load_calib(a.coda_root, seq)
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.settings:
        (a.out / "depth" / s).mkdir(parents=True, exist_ok=True)

    model = FFS(a.ffs, a.ckpt)
    t = model.torch
    print(f"seq {seq}: {len(frames)} of {total} frames, fx {fx:.2f}, baseline {base:.4f} m, {t.cuda.get_device_name(0)}")
    print(f"checkpoint {a.ckpt}")

    # The first calls compile; keep them out of the timings.
    L, R = cv2.imread(str(img("cam0", frames[0]))), cv2.imread(str(img("cam1", frames[0])))
    peak = {}
    for s in a.settings:
        t0 = time.time()
        for _ in range(3):
            model.disparity(L, R, s)
        t.cuda.reset_peak_memory_stats()
        model.disparity(L, R, s)
        peak[s] = t.cuda.max_memory_allocated() / 1e9
        print(f"warm-up {s}: {time.time() - t0:.1f} s")

    zf = zipfile.ZipFile(a.lidar_zip)
    rows, pooled, agree = [], {}, {s: [] for s in a.settings}
    sec = {k: [] for k in ["load", "save", *a.settings]}
    for f in frames:
        t0 = time.time()
        L, R = cv2.imread(str(img("cam0", f))), cv2.imread(str(img("cam1", f)))
        sec["load"].append(time.time() - t0)
        depths = {"FoundationStereo": cv2.imread(str(ref(f)), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000}
        for s in a.settings:
            t0 = time.time()
            d = model.disparity(L, R, s)               # ends with the copy to the CPU, so the GPU is done
            sec[s].append(time.time() - t0)
            t0 = time.time()
            depth = np.zeros_like(d)
            depth[d > 0] = fx * base / d[d > 0]
            mm = np.clip(depth * 1000, 0, 65535).astype(np.uint16)
            cv2.imwrite(str(a.out / "depth" / s / ref(f).name), mm)
            sec["save"].append(time.time() - t0)
            depths[f"FFS {s}"] = mm.astype(np.float32) / 1000
        pts = np.frombuffer(zf.read(f"3d_comp/os1/{seq}/3d_comp_os1_{seq}_{f}.bin"), np.float32).reshape(-1, 4)
        u, v, z = lidar_depth(pts, P, *L.shape[:2])
        for name, d in depths.items():
            for lo, hi in RANGES:
                m = (z >= lo) & (z < hi)
                if m.sum() < 20:
                    continue
                est = d[v[m], u[m]]
                pooled.setdefault((name, lo, hi), []).append((est, z[m]))
                rows.append(dict(frame=f, method=name, range=f"{lo}-{hi}", **range_stats(est, z[m])))
        old = depths["FoundationStereo"]
        m = (old > 1) & (old < 20)
        for s in a.settings:
            e = (depths[f"FFS {s}"][m] - old[m]) / old[m]
            agree[s].append((np.median(abs(e)), np.median(e), (abs(e) > .10).mean()))
        if f in frames[::max(1, len(frames) // 6)]:
            picture(a.out / f"view_{f:05d}.png", L, depths, (u, v, z))

    with open(a.out / "points.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    out = [f"{len(frames)} frames of CODa seq {seq}, {t.cuda.get_device_name(0)}", "",
           "Against LiDAR (all points of all frames): median error, bias (+ = too far), share more than 10 % / 25 % off, no depth",
           f"{'range':>8} {'method':<18} {'points':>8} {'median':>7} {'bias':>7} {'>10%':>6} {'>25%':>6} {'none':>6}"]
    for lo, hi in RANGES:
        for name in ["FoundationStereo", *(f"FFS {s}" for s in a.settings)]:
            if (name, lo, hi) not in pooled:
                continue
            e, r = (np.concatenate(x) for x in zip(*pooled[name, lo, hi]))
            q = range_stats(e, r)
            out.append(f"{f'{lo}-{hi} m':>8} {name:<18} {q['n']:>8} {q['median_abs']:>7.1%} {q['bias']:>+7.1%} "
                       f"{q['off10']:>6.1%} {q['off25']:>6.1%} {q['missing']:>6.1%}")
        out.append("")
    out += ["Against FoundationStereo, every pixel it puts at 1-20 m (median over frames):"]
    for s in a.settings:
        x = np.median(np.array(agree[s]), axis=0)
        out.append(f"  FFS {s:<6} median difference {x[0]:.1%}, bias {x[1]:+.1%}, more than 10 % apart {x[2]:.1%}")
    out += ["", "Time per frame (median, after warm-up) and peak GPU memory:"]
    io = np.median(sec["load"]) + np.median(sec["save"])
    out += [f"  FFS {s:<6} {np.median(sec[s]) * 1000:6.0f} ms on the GPU, {(np.median(sec[s]) + io) * 1000:6.0f} ms with loading and saving, {peak[s]:.1f} GB"
            for s in a.settings]
    out += [f"  load {np.median(sec['load']) * 1000:.0f} ms, save {np.median(sec['save']) * 1000:.0f} ms"]
    (a.out / "summary.txt").write_text("\n".join(out) + "\n")
    print("\n" + "\n".join(out))


if __name__ == "__main__":
    main()
