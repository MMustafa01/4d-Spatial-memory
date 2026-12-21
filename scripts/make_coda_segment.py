#!/usr/bin/env python3
"""Build a CODa folder for a frame range of one sequence that DAAAM-ROS loads as a complete sequence.

Why: DAAAM-ROS's coda_loader finds images and depth by their POSITION in the sorted file list
(image_paths[i]), timestamps by line number, and poses by nearest timestamp. Its start_frame/end_frame
launch args are buggy (it caps the frame count at end-start, then compares start+i against that cap).
So instead of range args we give it a folder in which the segment IS the sequence:

  <out>/2d_rect/cam{0,1}/<seq>/2d_rect_cam<k>_<seq>_<i>.png   i = 0..N-1, hard links to frames A..B
  <out>/timestamps/<seq>.txt        lines A..B of the original file (original epoch times)
  <out>/poses/dense_global/<seq>.txt   full original file (poses are matched by timestamp)
  <out>/calibrations/<seq>/            copy
  <out>/SEGMENT_INFO.txt               sequence, frame offset, range, source, repo commit

Timestamps stay the original ones, so poses, QA times and the trajectory are unchanged; only frame
numbers shift by the offset (DAAAM frame i = CODa frame A + i).

  python3 scripts/make_coda_segment.py --src $WS/data/coda/seq3_raw --seq 3 --frames 9400-11799 \\
      --out $WS/data/coda/segments/seq3_9400_11799
"""
import argparse
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, type=Path, help="extracted CODa tree (2d_rect, poses, ...)")
    p.add_argument("--seq", required=True)
    p.add_argument("--frames", required=True, help="A-B, inclusive")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cams", default="cam0,cam1")
    p.add_argument("--copy", action="store_true", help="copy images instead of hard-linking them")
    return p.parse_args()


def main():
    a = parse_args()
    lo, hi = (int(x) for x in a.frames.split("-"))
    n = hi - lo + 1
    seq = a.seq
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty; refusing to overwrite")

    ts_all = np.loadtxt(a.src / "timestamps" / f"{seq}.txt", ndmin=1)
    assert hi < len(ts_all), f"frame {hi} beyond {len(ts_all)} timestamps"
    ts = ts_all[lo:hi + 1]
    pose_file = a.src / "poses" / "dense_global" / f"{seq}.txt"
    poses = np.loadtxt(pose_file)
    # every segment timestamp must have a pose at (almost) the same time, as the loader assumes
    j = np.clip(np.searchsorted(poses[:, 0], ts), 1, len(poses) - 1)
    err = np.minimum(np.abs(poses[j, 0] - ts), np.abs(poses[j - 1, 0] - ts))
    assert err.max() < 1e-3, f"timestamp without pose (max diff {err.max():.4f} s)"

    # check every input before writing anything, so a failure leaves no half-built folder
    pat = re.compile(rf"_{re.escape(seq)}_(\d+)\.png$")
    cam_files = {}
    for cam in a.cams.split(","):
        src_dir = a.src / "2d_rect" / cam / seq
        files = {int(m.group(1)): f for f in src_dir.iterdir() if (m := pat.search(f.name))}
        missing = [k for k in range(lo, hi + 1) if k not in files]
        assert not missing, f"{cam}: {len(missing)} frames missing, first {missing[:5]}"
        cam_files[cam] = files
    assert (a.src / "calibrations" / seq).is_dir(), "calibrations missing"

    for cam, files in cam_files.items():
        dst_dir = a.out / "2d_rect" / cam / seq
        dst_dir.mkdir(parents=True)
        for k in range(lo, hi + 1):
            dst = dst_dir / f"2d_rect_{cam}_{seq}_{k - lo}.png"
            (shutil.copy2 if a.copy else os.link)(files[k], dst)
        got = len(list(dst_dir.glob("*.png")))
        assert got == n, f"{cam}: {got} images written, expected {n}"

    (a.out / "timestamps").mkdir(parents=True)
    np.savetxt(a.out / "timestamps" / f"{seq}.txt", ts, fmt="%.6f")
    (a.out / "poses" / "dense_global").mkdir(parents=True)
    shutil.copy2(pose_file, a.out / "poses" / "dense_global" / f"{seq}.txt")
    shutil.copytree(a.src / "calibrations" / seq, a.out / "calibrations" / seq)

    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = "?"
    info = (f"sequence:      {seq}\n"
            f"coda_frames:   {lo}-{hi} (inclusive), {n} frames\n"
            f"frame_offset:  {lo}   (DAAAM frame i = CODa frame {lo} + i)\n"
            f"time_range:    {ts[0]:.6f} - {ts[-1]:.6f} (epoch s, original CODa timestamps)\n"
            f"cameras:       {a.cams} ({'copied' if a.copy else 'hard links'})\n"
            f"source:        {a.src.resolve()}\n"
            f"poses:         {pose_file.name} from dense_global (full file)\n"
            f"built:         {datetime.now(timezone.utc).isoformat(timespec='seconds')} "
            f"by make_coda_segment.py @ {commit}\n")
    (a.out / "SEGMENT_INFO.txt").write_text(info)
    print(info, end="")


if __name__ == "__main__":
    main()
