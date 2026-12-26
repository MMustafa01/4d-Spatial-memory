#!/usr/bin/env python3
"""Overview of one CODa sequence, for choosing short segments for quick experiments.

Runs inside the DAAAM image (numpy, scipy, opencv, matplotlib); see slurm/sequence_overview.sbatch.
Reads only cam0 images, poses/dense_global (fallback dense) and timestamps, like DAAAM-ROS's
CODa dataloader. The cam0 folder may be thinned (e.g. only even frames, from
coda_remote_extract.py --every 2): only frames used by the video and contact sheet need images.
Writes to --out:

  overview.mp4     cam0 video with frame number, time, speed, turn rate and a trajectory inset
  trajectory.png   top-down path coloured by frame, labels every --label-every frames, revisits
  signals.png      speed, angular speed and revisits over frame index
  contact_sheet.png  one thumbnail every --sheet-every frames
  frames.csv       per frame: t, x, y, z, yaw, speed, angular speed, revisit_of

Pose lines are "timestamp x y z qw qx qy qz" (one per image frame), the os1 LiDAR pose in
the world frame. A frame counts as a revisit if an earlier frame at least --revisit-gap-s
seconds before it lies within --revisit-radius-m metres (in x-y); revisit_of is the closest such frame.
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coda-root", required=True, type=Path)
    p.add_argument("--seq", default="0")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--video-stride", type=int, default=2, help="use every N-th frame in the video")
    p.add_argument("--video-fps", type=float, default=15.0, help="output fps (10 Hz data, stride 2, 15 fps = 3x speed)")
    p.add_argument("--video-width", type=int, default=480)
    p.add_argument("--label-every", type=int, default=500)
    p.add_argument("--sheet-every", type=int, default=200)
    p.add_argument("--revisit-radius-m", type=float, default=3.0)
    p.add_argument("--revisit-gap-s", type=float, default=60.0)
    p.add_argument("--smooth", type=int, default=5, help="moving-average window (frames) for speed/turn rate")
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def smooth(x, w):
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def load_motion(root, seq, smooth_w):
    pose_file = root / "poses" / "dense_global" / f"{seq}.txt"
    if not pose_file.exists():
        pose_file = root / "poses" / "dense" / f"{seq}.txt"
    P = np.loadtxt(pose_file)                       # t x y z qw qx qy qz
    t, xyz = P[:, 0], P[:, 1:4]
    rot = Rotation.from_quat(P[:, [5, 6, 7, 4]])    # scipy wants x y z w
    yaw = rot.as_euler("zyx")[:, 0]
    dt = np.diff(t)
    dt[dt <= 0] = np.median(dt)
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / dt
    # angular speed = magnitude of the relative rotation between consecutive frames
    ang = np.degrees((rot[:-1].inv() * rot[1:]).magnitude()) / dt
    speed, ang = np.r_[speed[0], speed], np.r_[ang[0], ang]   # frame 0 has no predecessor
    return pose_file, t, xyz, yaw, smooth(speed, smooth_w), smooth(ang, smooth_w)


def find_revisits(t, xyz, radius, gap):
    """For each frame, the closest (x-y) frame >= gap seconds earlier within radius, else -1."""
    tree = cKDTree(xyz[:, :2])
    revisit_of = np.full(len(t), -1)
    for i, nbrs in enumerate(tree.query_ball_point(xyz[:, :2], r=radius)):
        earlier = [j for j in nbrs if t[i] - t[j] >= gap]
        if earlier:
            d = np.linalg.norm(xyz[earlier, :2] - xyz[i, :2], axis=1)
            revisit_of[i] = earlier[int(np.argmin(d))]
    return revisit_of


def segments(mask):
    """[(start, end_inclusive), ...] of runs where mask is True."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def read_small(args):
    path, width = args
    if path is None:                                       # frame not extracted
        return None
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)   # decodes at half size: faster
    if img is None:
        return None
    if img.shape[1] < width:                               # small originals (EGG): no enlarging
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    h = int(round(img.shape[0] * width / img.shape[1]))
    return cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)


def plot_trajectory(out, xyz, revisit_of, label_every):
    fig, ax = plt.subplots(figsize=(10, 10))
    n = len(xyz)
    sc = ax.scatter(xyz[:, 0], xyz[:, 1], c=np.arange(n), cmap="viridis", s=2)
    rv = revisit_of >= 0
    ax.scatter(xyz[rv, 0], xyz[rv, 1], facecolors="none", edgecolors="red", s=18, linewidths=0.5,
               label="revisit (an earlier frame passed within the radius)")
    for i in range(0, n, label_every):
        ax.annotate(str(i), xyz[i, :2], fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax.plot(*xyz[i, :2], "k.", ms=4)
    ax.plot(*xyz[0, :2], "g^", ms=10, label="start")
    ax.plot(*xyz[-1, :2], "rs", ms=10, label="end")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.colorbar(sc, ax=ax, label="frame index", shrink=0.7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_signals(out, t, speed, ang, revisit_of, label_every):
    n = len(t)
    f = np.arange(n)
    fig, axes = plt.subplots(3, 1, figsize=(16, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 1]})
    axes[0].plot(f, speed, lw=0.8)
    axes[0].set_ylabel("speed [m/s]")
    axes[1].plot(f, ang, lw=0.8, color="tab:orange")
    axes[1].set_ylabel("angular speed [deg/s]")
    axes[2].fill_between(f, 0, (revisit_of >= 0).astype(float), step="mid", color="red", alpha=0.6)
    axes[2].set_ylabel("revisit")
    axes[2].set_yticks([])
    axes[2].set_xlabel("frame index")
    for ax in axes:
        ax.set_xticks(np.arange(0, n, label_every))
        ax.grid(alpha=0.3)
        ax.set_xlim(0, n - 1)
    sec = axes[0].secondary_xaxis("top", functions=(lambda x: x / 10.0 / 60.0, lambda m: m * 600.0))
    sec.set_xlabel("minutes (10 Hz)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def contact_sheet(out, images, n, every, pool):
    idx = list(range(0, n, every))
    thumbs = pool.map(read_small, [(images.get(i), 306) for i in idx])
    th, tw = next(im for im in thumbs if im is not None).shape[:2]
    cols = 7
    rows = (len(idx) + cols - 1) // cols
    sheet = np.full((rows * (th + 4), cols * (tw + 4), 3), 255, np.uint8)
    for k, (i, im) in enumerate(zip(idx, thumbs)):
        r, c = divmod(k, cols)
        y, x = r * (th + 4), c * (tw + 4)
        if im is not None:
            sheet[y:y + th, x:x + tw] = im
        cv2.putText(sheet, f"{i}", (x + 6, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(sheet, f"{i}", (x + 6, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(out), sheet)


def make_video(out, images, t, xyz, yaw, speed, ang, revisit_of, a, pool, text=None, pieces=None):
    """text(i): [(line, BGR colour, font scale), ...] for frame i; default: frame, time, speed, revisit.
    pieces: [(first, end_exclusive), ...], stretches of the path not joined by a line; default: one."""
    def default_text(i):
        m, s = divmod(t[i] - t[0], 60)
        lines = [f"frame {i}   {int(m):02d}:{s:04.1f}", f"{speed[i]:.1f} m/s   {ang[i]:.0f} deg/s"]
        lines = [(x, (255, 255, 255), 0.65) for x in lines]
        if revisit_of[i] >= 0:
            lines.append((f"REVISIT of frame {revisit_of[i]}", (0, 0, 255), 0.65))
        return lines
    text = text or default_text
    pieces = pieces or [(0, len(t))]
    frames = list(range(0, len(t), a.video_stride))
    first = read_small((images[min(images)], a.video_width))
    H, W = first.shape[:2]
    S = H                                              # square trajectory inset, same height
    lo, hi = xyz[:, :2].min(0), xyz[:, :2].max(0)
    scale = (S - 20) / max(hi - lo)
    def px(p):
        q = (p - lo) * scale + 10
        return np.c_[q[:, 0], S - q[:, 1]].astype(np.int32)
    path = px(xyz[:, :2])
    base = np.full((S, S, 3), 30, np.uint8)
    for s, e in pieces:
        cv2.polylines(base, [path[s:e]], False, (90, 90, 90), 1, cv2.LINE_AA)

    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), a.video_fps, (W + S, H))
    jobs = [(images.get(i), a.video_width) for i in frames]
    for i, img in zip(frames, pool.imap(read_small, jobs, chunksize=8)):
        canvas = np.zeros((H, W + S, 3), np.uint8)
        if img is not None:
            canvas[:, :W] = img[:H, :W]
        inset = base.copy()
        s = max(s for s, _ in pieces if s <= i)
        cv2.polylines(inset, [path[s: i + 1]], False, (0, 200, 255), 2, cv2.LINE_AA)
        p = tuple(int(v) for v in path[i])
        tip = (int(p[0] + 15 * np.cos(yaw[i])), int(p[1] - 15 * np.sin(yaw[i])))
        cv2.arrowedLine(inset, p, tip, (0, 0, 255), 2, tipLength=0.4)
        canvas[:, W:] = inset
        y = 0
        for txt, col, size in text(i):
            y += int(40 * size)
            cv2.putText(canvas, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4)
            cv2.putText(canvas, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, size, col, 2 if size > 0.6 else 1)
        vw.write(canvas)
    vw.release()
    return len(frames)


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    img_dir = a.coda_root / "2d_rect" / "cam0" / a.seq
    # frame index -> path; file names end in _<frame>.png, frame = row in the pose file
    images = {int(p.stem.split("_")[-1]): p for p in img_dir.glob("*.png")}
    pose_file, t, xyz, yaw, speed, ang = load_motion(a.coda_root, a.seq, a.smooth)
    assert images and max(images) < len(t), f"image frames up to {max(images, default=None)}, {len(t)} poses"
    needed = set(range(0, len(t), a.video_stride)) | set(range(0, len(t), a.sheet_every))
    missing = sorted(needed - images.keys())
    print(f"{len(images)} cam0 images for {len(t)} poses; {len(missing)} frames needed but missing"
          + (f" (first: {missing[:5]})" if missing else ""))
    assert len(missing) <= 0.01 * len(needed), "too many missing images (wrong --video-stride for a thinned folder?)"
    revisit_of = find_revisits(t, xyz, a.revisit_radius_m, a.revisit_gap_s)
    print(f"{len(t)} frames, {t[-1] - t[0]:.0f} s, poses from {pose_file}")
    print(f"path length {np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)):.0f} m, "
          f"median speed {np.median(speed):.2f} m/s")

    with open(a.out / "frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "x", "y", "z", "yaw_deg", "speed_mps", "ang_speed_dps", "revisit_of"])
        for i in range(len(t)):
            w.writerow([i, f"{t[i]:.6f}", *(f"{v:.3f}" for v in xyz[i]), f"{np.degrees(yaw[i]):.1f}",
                        f"{speed[i]:.3f}", f"{ang[i]:.2f}", revisit_of[i]])

    segs = [(s, e) for s, e in segments(revisit_of >= 0) if e - s >= 20]
    print(f"revisit segments (>= 2 s, radius {a.revisit_radius_m} m, gap {a.revisit_gap_s} s):")
    for s, e in segs:
        print(f"  frames {s:5d}-{e:5d}  ({(e - s + 1) / 10:.0f} s), earlier visit around frames "
              f"{revisit_of[s:e + 1].min()}-{revisit_of[s:e + 1].max()}")

    plot_trajectory(a.out / "trajectory.png", xyz, revisit_of, a.label_every)
    plot_signals(a.out / "signals.png", t, speed, ang, revisit_of, a.label_every)
    with Pool(a.workers) as pool:
        contact_sheet(a.out / "contact_sheet.png", images, len(t), a.sheet_every, pool)
        n = make_video(a.out / "overview.mp4", images, t, xyz, yaw, speed, ang, revisit_of, a, pool)
    print(f"video: {n} frames at {a.video_fps} fps = {n / a.video_fps / 60:.1f} min "
          f"({a.video_stride * a.video_fps / 10:.0f}x real time)")


if __name__ == "__main__":
    main()
