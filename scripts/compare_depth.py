#!/usr/bin/env python3
"""Compare Fast-FoundationStereo (FFS) depth with FoundationStereo (FS) depth on every frame of a CODa sequence.

Per frame: every pixel that FS puts at 1-40 m, by range; and, with --lidar-zip, both methods against the LiDAR
scan of the same frame. No GPU. LiDAR points are chosen as in ffs_depth_test.py (same caveats: calibration and
timing errors hit both methods alike, so compare the methods).

Output: summary.txt, frames.csv (one row per frame), over_time.png, worst_<frame>.png (the frames that differ
most, at least 100 frames apart). Run it with slurm/compare_depth.sbatch.
"""
import argparse
import csv
import os
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from ffs_depth_test import RANGES, lidar_depth, load_calib, picture

EDGES = np.linspace(-1, 1, 4001)     # relative error in steps of 0.05 %; larger errors go in the outer bins
MID = (EDGES[:-1] + EDGES[1:]) / 2
G = {}


def hist(e):
    return np.histogram(np.clip(e, -1, 1), EDGES)[0]


def quantile(values, counts, q):
    if counts.sum() == 0:
        return np.nan
    order = np.argsort(values)
    c = np.cumsum(counts[order])
    return values[order][np.searchsorted(c, q * c[-1])]


def stats(h):
    """Median size of the error, 90th percentile, bias, share above 10 % and 25 %, from a histogram."""
    n = max(h.sum(), 1)
    return (quantile(abs(MID), h, .5), quantile(abs(MID), h, .9), quantile(MID, h, .5),
            h[abs(MID) > .10].sum() / n, h[abs(MID) > .25].sum() / n)


def init(a):
    cv2.setNumThreads(1)
    G["a"] = a
    G["P"] = load_calib(a.coda_root, a.seq)[2]
    G["zip"] = zipfile.ZipFile(a.lidar_zip) if a.lidar_zip else None


def load(folder, f):
    p = Path(folder) / "cam0" / G["a"].seq / f"depth_cam0_{G['a'].seq}_{f}.png"
    d = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if d is None or d.dtype != np.uint16:
        raise SystemExit(f"ERROR: cannot read {p} as 16-bit depth")
    return d.astype(np.float32) / 1000


def scan(f):
    seq = G["a"].seq
    raw = G["zip"].read(f"3d_comp/os1/{seq}/3d_comp_os1_{seq}_{f}.bin")
    return np.frombuffer(raw, np.float32).reshape(-1, 4)


def frame(f):
    fs, ffs = load(G["a"].fs, f), load(G["a"].ffs, f)
    if fs.shape != ffs.shape:
        raise SystemExit(f"ERROR: frame {f}: sizes differ, {fs.shape} and {ffs.shape}")
    out = dict(frame=f, fs_none=(fs <= 0).mean(), ffs_none=(ffs <= 0).mean(),
               pix=np.zeros((len(RANGES), len(MID)), np.int64), lost=np.zeros(len(RANGES), np.int64),
               lidar=np.zeros((2, len(RANGES), len(MID)), np.int64), has_lidar=False)
    for k, (lo, hi) in enumerate(RANGES):
        m = (fs >= lo) & (fs < hi)
        both = m & (ffs > 0)
        out["lost"][k] = m.sum() - both.sum()
        out["pix"][k] = hist((ffs[both] - fs[both]) / fs[both])
    if G["zip"]:
        try:
            pts = scan(f)
        except KeyError:
            return out
        out["has_lidar"] = True
        u, v, z = lidar_depth(pts, G["P"], *fs.shape)
        for j, d in enumerate((fs, ffs)):
            for k, (lo, hi) in enumerate(RANGES):
                m = (z >= lo) & (z < hi)
                e = d[v[m], u[m]]
                ok = e > 0
                out["lidar"][j, k] = hist((e[ok] - z[m][ok]) / z[m][ok])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coda-root", type=Path, required=True, help="images and calibrations")
    p.add_argument("--seq", default="0")
    p.add_argument("--fs", type=Path, required=True, help="folder holding FoundationStereo's cam0/<seq>/")
    p.add_argument("--ffs", type=Path, required=True, help="folder holding FFS's cam0/<seq>/")
    p.add_argument("--lidar-zip", type=Path, help="CODa's full zip of the sequence")
    p.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--worst", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    listed = lambda d: {int(x.stem.rsplit("_", 1)[1]) for x in (d / "cam0" / a.seq).glob("depth_*.png")}
    A, B = listed(a.fs), listed(a.ffs)
    frames = sorted(A & B)
    if not frames:
        raise SystemExit("ERROR: no frame has both depths")
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"seq {a.seq}: {len(frames)} frames with both depths; only FS {len(A - B)}, only FFS {len(B - A)}", flush=True)

    pix = np.zeros((len(RANGES), len(MID)), np.int64)
    lost = np.zeros(len(RANGES), np.int64)
    lid = np.zeros((2, len(RANGES), len(MID)), np.int64)
    rows, scans, t0 = [], 0, time.time()
    near = [k for k, r in enumerate(RANGES) if r[1] <= 20]          # DAAAM uses depth up to 20 m on CODa
    with Pool(a.workers, init, (a,)) as pool:
        for n, r in enumerate(pool.imap(frame, frames, chunksize=8), 1):
            pix += r["pix"]
            lost += r["lost"]
            lid += r["lidar"]
            scans += r["has_lidar"]
            s = stats(r["pix"][near].sum(0))
            row = dict(frame=r["frame"], median_diff=s[0], p90_diff=s[1], bias=s[2], off10=s[3], off25=s[4],
                       fs_none=r["fs_none"], ffs_none=r["ffs_none"])
            for j, name in enumerate(("fs", "ffs")):
                h = r["lidar"][j][near].sum(0)
                row[f"{name}_lidar_median"], row[f"{name}_lidar_off10"] = \
                    (stats(h)[0], stats(h)[3]) if h.sum() else (np.nan, np.nan)
            rows.append(row)
            if n % 1000 == 0:
                print(f"  {n}/{len(frames)}, {(time.time() - t0) / n:.3f} s/frame", flush=True)

    with open(a.out / "frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    col = lambda k: np.array([r[k] for r in rows], float)
    head = f"{'range':>9} {{}} {'median':>7} {'90th':>7} {'bias':>7} {'>10%':>6} {'>25%':>6}"
    line = lambda s: f"{s[0]:>7.2%} {s[1]:>7.2%} {s[2]:>+7.2%} {s[3]:>6.1%} {s[4]:>6.1%}"
    out = [f"CODa seq {a.seq}: {len(frames)} frames", f"FS : {a.fs}", f"FFS: {a.ffs}", "",
           "FFS against FS, every pixel, by FS depth (bias: + = FFS farther)",
           head.format(f"{'pixels':>8}") + f" {'FFS none':>8}"]
    for name, ks in [*((f"{lo}-{hi} m", [k]) for k, (lo, hi) in enumerate(RANGES)), ("1-20 m", near)]:
        h, gone = pix[ks].sum(0), lost[ks].sum()
        out.append(f"{name:>9} {h.sum() / 1e6:>7.0f}M {line(stats(h))} {gone / max(h.sum() + gone, 1):>8.2%}")
    off, med = col("off10"), col("median_diff")
    out += ["", "Per frame, 1-20 m: how many frames differ a lot"]
    out += [f"  more than {q:.0%} of the pixels over 10 % apart: {(off > q).sum()} frames" for q in (.05, .10, .20, .30)]
    out += [f"  median difference of a frame: middle frame {np.nanmedian(med):.2%}, worst frame {np.nanmax(med):.2%}"]
    if scans:
        out += ["", f"Against LiDAR, {scans} frames", head.format(f"{'method':<6} {'points':>8}")]
        for k, (lo, hi) in enumerate(RANGES):
            for j, name in enumerate(("FS", "FFS")):
                out.append(f"{f'{lo}-{hi} m':>9} {name:<6} {lid[j, k].sum() / 1e6:>7.2f}M {line(stats(lid[j, k]))}")
        x, y = col("fs_lidar_off10"), col("ffs_lidar_off10")
        out += [f"  frames where FFS has over 5 points more of its LiDAR points >10 % off than FS: {(y - x > .05).sum()};"
                f" the other way round: {(x - y > .05).sum()}"]

    # The frames that differ most
    worst = []
    for i in np.argsort(-np.nan_to_num(off)):
        if len(worst) < a.worst and all(abs(frames[i] - w) >= 100 for w in worst):
            worst.append(frames[i])
    init(a)
    out += ["", "Most different frames (share of pixels over 10 % apart; LiDAR points >10 % off, FS / FFS):"]
    for f in worst:
        r = rows[frames.index(f)]
        out.append(f"  {f}: {r['off10']:.1%}; {r['fs_lidar_off10']:.1%} / {r['ffs_lidar_off10']:.1%}")
        left = cv2.imread(str(a.coda_root / f"2d_rect/cam0/{a.seq}/2d_rect_cam0_{a.seq}_{f}.png"))
        fs, ffs = load(a.fs, f), load(a.ffs, f)
        try:
            pts = lidar_depth(scan(f), G["P"], *fs.shape) if G["zip"] else ([], [], np.zeros(0))
        except KeyError:
            pts = ([], [], np.zeros(0))
        if left is not None:
            if len(pts[2]) == 0:
                pts = (np.array([0]), np.array([0]), np.array([20.]))
            picture(a.out / f"worst_{f:05d}.png", left, {"FS": fs, "FFS": ffs}, pts)
    (a.out / "summary.txt").write_text("\n".join(out) + "\n")
    print("\n" + "\n".join(out))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2 if scans else 1, 1, figsize=(11, 6 if scans else 3.2), sharex=True, squeeze=False)
    ax[0, 0].plot(frames, 100 * off, lw=.7, color="#2a78d6")
    ax[0, 0].set_ylabel("pixels >10 % apart (%)")
    ax[0, 0].set_title(f"CODa seq {a.seq}, 1-20 m: FFS against FS", loc="left")
    if scans:
        ax[1, 0].plot(frames, 100 * col("fs_lidar_off10"), lw=.7, color="#898781", label="FS")
        ax[1, 0].plot(frames, 100 * col("ffs_lidar_off10"), lw=.7, color="#2a78d6", label="FFS")
        ax[1, 0].set_ylabel("LiDAR points >10 % off (%)")
        ax[1, 0].legend(frameon=False)
    for x in ax[:, 0]:
        x.set_ylim(bottom=0)
        x.spines[["top", "right"]].set_visible(False)
    ax[-1, 0].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(a.out / "over_time.png", dpi=140)


if __name__ == "__main__":
    main()
