#!/usr/bin/env python3
"""Overview of the EGG recordings, for choosing frame ranges (counterpart of sequence_overview.py for CODa).

Runs inside the DAAAM image; see scripts/docker/egg_overview.sh. Frame numbers are those of the EGG bag
(egg_to_bag.py, all seven recordings in a row, 0-13530), so they can be given to PLAY_FRAMES. Writes to --out:

  overview.mp4       colour video with bag frame, recording, Helsinki time, speed, turn rate, the event going on
                     (EGG's own annotation) and a trajectory inset
  trajectory.png     one top-down path per recording on EGG's map
  signals.png        speed, turn rate, events and revisits over the bag frame
  contact_sheet.png  one thumbnail every --sheet-every frames
  frames.csv         per frame: recording, its frame number there, Helsinki time, pose, speed, turn rate, revisit_of
  events.csv         the 35 annotated events with their bag frames
  summary.txt        length, path, share of time standing still and revisits per recording; cuts

A cut is a jump of the camera between two frames (> 0.3 m or > 15 deg in 0.2 s; the robot drives 0.2 m/s and turns
12 deg/s). EGG's time stamps run on at 0.2 s across them, so the time that is missing there is unknown.

A frame counts as a revisit if an earlier recording has a frame within --revisit-radius-m metres (x-y) that looks in
the same direction to within --revisit-angle degrees; revisit_of is the closest one. CODa's rule (3 m, any direction)
would mark almost everything here: the robot stays within a few metres and mostly turns on the spot.
"""
import argparse
import csv
import textwrap
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from egg_to_bag import load
from sequence_overview import contact_sheet, make_video, segments, smooth

HELSINKI = timezone(timedelta(hours=3))        # 30 Aug 2025, summer time
WHITE, RED, YELLOW = (255, 255, 255), (0, 0, 255), (0, 255, 255)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--egg", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--batches", default="1,2,3,4,5,6,7", help="frame numbers fit the bag only with all seven")
    p.add_argument("--video-stride", type=int, default=1, help="use every N-th frame in the video")
    p.add_argument("--video-fps", type=float, default=15.0, help="output fps (5 Hz data, 15 fps = 3x speed)")
    p.add_argument("--video-width", type=int, default=640)
    p.add_argument("--sheet-every", type=int, default=100)
    p.add_argument("--revisit-radius-m", type=float, default=0.5)
    p.add_argument("--revisit-angle", type=float, default=30.0)
    p.add_argument("--smooth", type=int, default=5, help="moving-average window (frames) for speed/turn rate")
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def motion(t, xyz, rot, pieces, w):
    """Speed [m/s] and turn rate [deg/s], each recording on its own."""
    speed, ang = np.zeros(len(t)), np.zeros(len(t))
    for s, e in pieces:
        dt = np.diff(t[s:e])
        v = np.linalg.norm(np.diff(xyz[s:e], axis=0), axis=1) / dt
        a = np.degrees((rot[s:e - 1].inv() * rot[s + 1:e]).magnitude()) / dt
        speed[s:e], ang[s:e] = smooth(np.r_[v[0], v], w), smooth(np.r_[a[0], a], w)
    return speed, ang


def find_cuts(xyz, rot, pieces):
    """[(first frame after the jump, metres, degrees)]"""
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    turn = np.degrees((rot[:-1].inv() * rot[1:]).magnitude())
    starts = {s for s, _ in pieces}
    return [(i + 1, step[i], turn[i]) for i in np.flatnonzero((step > 0.3) | (turn > 15)) if i + 1 not in starts]


def find_revisits(xyz, yaw, pieces, radius, angle):
    revisit_of = np.full(len(xyz), -1)
    for s, e in pieces[1:]:
        tree = cKDTree(xyz[:s, :2])
        for i, near in zip(range(s, e), tree.query_ball_point(xyz[s:e, :2], r=radius)):
            near = np.array(near, dtype=int)
            turn = np.abs((yaw[near] - yaw[i] + np.pi) % (2 * np.pi) - np.pi)
            near = near[turn <= np.radians(angle)]
            if len(near):
                revisit_of[i] = near[np.argmin(np.linalg.norm(xyz[near, :2] - xyz[i, :2], axis=1))]
    return revisit_of


def load_events(egg, rows):
    """[(first bag frame, last bag frame, recording, location, description)]; EGG's from_frame/to_frame are the
    recording's own frame numbers."""
    index = {(r[0], r[1]): i for i, r in enumerate(rows)}
    events = []
    for b in sorted({r[0] for r in rows}):
        for f in sorted((egg / f"batch_{b}").glob("event_*_gt.yaml")):
            d = yaml.safe_load(f.read_text())
            hits = [index[b, k] for k in range(d["from_frame"], d["to_frame"] + 1) if (b, k) in index]
            if not hits:
                raise SystemExit(f"ERROR: no frames with pose for {f}")
            events.append((hits[0], hits[-1], b, d["location"], d["event_description"].strip()))
    return sorted(events)


def load_map(pcd):
    with open(pcd) as f:
        for line in f:
            if line.startswith("DATA"):
                assert line.split()[1] == "ascii", f"{pcd} is not an ASCII PCD"
                return np.loadtxt(f, usecols=(0, 1, 2))


def plot_trajectory(out, xyz, yaw, pieces, names, cloud):
    # A slice of the map between knee and head height shows walls and furniture, not floor and ceiling.
    cloud = cloud[(cloud[:, 2] > 0.4) & (cloud[:, 2] < 1.8)]
    lo, hi = xyz[:, :2].min(0) - 3, xyz[:, :2].max(0) + 3
    fig, axes = plt.subplots(2, 4, figsize=(20, 11), sharex=True, sharey=True)
    for ax, (s, e), name in zip(axes.flat, pieces, names):
        ax.plot(cloud[:, 0], cloud[:, 1], ".", color="0.75", ms=0.6)
        sc = ax.scatter(xyz[s:e, 0], xyz[s:e, 1], c=np.arange(s, e), cmap="viridis", s=8, zorder=3)
        k = np.arange(s, e, 50)
        ax.quiver(xyz[k, 0], xyz[k, 1], np.cos(yaw[k]), np.sin(yaw[k]), k, cmap="viridis", scale=14, width=0.004, zorder=2)
        ax.plot(*xyz[s, :2], "g^", ms=9, zorder=4)
        ax.plot(*xyz[e - 1, :2], "rs", ms=7, zorder=4)
        ax.set_title(name, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.grid(alpha=0.3)
        fig.colorbar(sc, ax=ax, shrink=0.7)
    for ax in axes.flat[len(pieces):]:
        ax.axis("off")
        ax.text(0.05, 0.95, "green triangle: start, red square: end\narrows: viewing direction, every 10 s\n"
                "colour: bag frame\ngrey: EGG's map, 0.4-1.8 m above the floor\naxes in metres",
                va="top", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_signals(out, speed, ang, revisit_of, pieces, names, events, cuts):
    n = len(speed)
    f = np.arange(n)
    fig, axes = plt.subplots(4, 1, figsize=(20, 9), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1, 1]})
    axes[0].plot(f, speed, lw=0.8)
    axes[0].set_ylabel("speed [m/s]")
    axes[1].plot(f, ang, lw=0.8, color="tab:orange")
    axes[1].set_ylabel("turn rate [deg/s]")
    for s, e, *_ in events:
        axes[2].axvspan(s, e, color="tab:green", alpha=0.6)
    axes[2].set_ylabel("event")
    axes[3].fill_between(f, 0, (revisit_of >= 0).astype(float), step="mid", color="red", alpha=0.6)
    axes[3].set_ylabel("revisit")
    axes[3].set_xlabel("bag frame (5 Hz)")
    for ax in axes[2:]:
        ax.set_yticks([])
    for ax in axes:
        ax.set_xticks(np.arange(0, n, 500))
        ax.grid(alpha=0.3)
        ax.set_xlim(0, n - 1)
        for s, _ in pieces[1:]:
            ax.axvline(s, color="k", lw=1)
        for i, *_ in cuts:
            ax.axvline(i, color="tab:purple", lw=1, ls="--")
    axes[0].plot([], [], color="tab:purple", ls="--", label="cut inside a recording")
    axes[0].legend(loc="upper left", fontsize=8)
    # One frame at a cut would set the scale of the whole plot.
    axes[0].set_ylim(-0.02, 0.4)
    axes[1].set_ylim(-1, 25)
    for (s, _), name in zip(pieces, names):
        axes[0].annotate(name.replace(", ", "\n"), (s, 1.02), xycoords=("data", "axes fraction"), fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = load(a.egg, [int(b) for b in a.batches.split(",")])        # same frames in the same order as the bag
    batch = np.array([r[0] for r in rows])
    t = np.array([r[2] for r in rows]) * 1e-9
    xyz = np.array([r[3][0] for r in rows], dtype=float)
    rot = Rotation.from_quat(np.array([r[3][1] for r in rows], dtype=float))
    view = rot.apply([0.0, 0.0, 1.0])                                  # optical axis in the map
    yaw = np.arctan2(view[:, 1], view[:, 0])
    clock = [datetime.fromtimestamp(x, HELSINKI) for x in t]

    starts = [0, *(np.flatnonzero(np.diff(batch)) + 1).tolist(), len(rows)]
    pieces = list(zip(starts[:-1], starts[1:]))
    names = [f"recording {batch[s]}, frames {s}-{e - 1}, {clock[s]:%H:%M}-{clock[e - 1]:%H:%M}" for s, e in pieces]
    speed, ang = motion(t, xyz, rot, pieces, a.smooth)
    revisit_of = find_revisits(xyz, yaw, pieces, a.revisit_radius_m, a.revisit_angle)
    events = load_events(a.egg, rows)
    cuts = find_cuts(xyz, rot, pieces)

    with open(a.out / "frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "recording", "recording_frame", "helsinki_time", "t", "x", "y", "z", "yaw_deg", "speed_mps",
                    "turn_rate_dps", "revisit_of"])
        for i, r in enumerate(rows):
            w.writerow([i, r[0], r[1], f"{clock[i]:%H:%M:%S}", f"{t[i]:.3f}", *(f"{v:.3f}" for v in xyz[i]),
                        f"{np.degrees(yaw[i]):.1f}", f"{speed[i]:.3f}", f"{ang[i]:.2f}", revisit_of[i]])
    with open(a.out / "events.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["first_frame", "last_frame", "recording", "from", "to", "location", "description"])
        w.writerows([s, e, b, f"{clock[s]:%H:%M:%S}", f"{clock[e]:%H:%M:%S}", loc, txt] for s, e, b, loc, txt in events)

    lines = []
    for (s, e), name in zip(pieces, names):
        path = np.linalg.norm(np.diff(xyz[s:e], axis=0), axis=1).sum()
        still = np.mean((speed[s:e] < 0.05) & (ang[s:e] < 2))
        lines.append(f"{name}: {(t[e - 1] - t[s]) / 60:.1f} min, path {path:.0f} m, standing still {still:.0%}, "
                     f"revisit {np.mean(revisit_of[s:e] >= 0):.0%}, {sum(x[2] == batch[s] for x in events)} events")
    lines.append(f"standing still: < 0.05 m/s and < 2 deg/s; revisit: an earlier recording within {a.revisit_radius_m} m "
                 f"and {a.revisit_angle:.0f} deg")
    lines += [f"cut before frame {i} (recording {batch[i]}): camera jumps {m:.1f} m, {d:.0f} deg" for i, m, d in cuts]
    (a.out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    plot_trajectory(a.out / "trajectory.png", xyz, yaw, pieces, names, load_map(a.egg / "map_cloud.pcd"))
    plot_signals(a.out / "signals.png", speed, ang, revisit_of, pieces, names, events, cuts)

    def text(i):
        out = [(f"frame {i}   rec {batch[i]}   {clock[i]:%H:%M:%S}", WHITE, 0.65),
               (f"{speed[i]:.1f} m/s   {ang[i]:.0f} deg/s", WHITE, 0.65)]
        if revisit_of[i] >= 0:
            j = revisit_of[i]
            out.append((f"REVISIT of frame {j} (rec {batch[j]})", RED, 0.65))
        for s, e, *_, txt in events:
            if s <= i <= e:
                out += [(x, YELLOW, 0.5) for x in textwrap.wrap("EVENT: " + txt, 68)]
        return out

    images = {i: r[4] for i, r in enumerate(rows)}
    with Pool(a.workers) as pool:
        contact_sheet(a.out / "contact_sheet.png", images, len(rows), a.sheet_every, pool)
        n = make_video(a.out / "overview.mp4", images, t, xyz, yaw, speed, ang, revisit_of, a, pool, text, pieces)
    print(f"video: {n} frames at {a.video_fps:g} fps = {n / a.video_fps / 60:.1f} min "
          f"({a.video_stride * a.video_fps / 5:.0f}x real time)")


if __name__ == "__main__":
    main()
