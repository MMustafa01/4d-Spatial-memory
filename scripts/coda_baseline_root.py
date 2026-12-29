#!/usr/bin/env python3
"""CODa folder for the baseline runs: whole sequence, FFS depth, camera values that fit the rectified images.

  build      make the folder that DAAAM-ROS's coda_loader reads as one CODa sequence
  check-bag  compare a finished bag with that folder: camera values, camera position on the robot, frame count

Three things the plain CODa files get wrong for DAAAM-ROS (no change to DAAAM needed):
  * Calibration. The images in 2d_rect/ are rectified, but CODa's camera_matrix and os1->cam0 transform are those
    of the raw camera. The loader prefers calib_cam0_undist_intrinsics.yaml and calib_os1_to_cam0_undist.yaml and,
    as CODa ships neither, fell back to the raw values (all our bags before 27 Dec 2026): focal length ~5 % too
    small, view tilted by 1-1.5 degrees. Both files are written here from CODa's own numbers:
      camera matrix = left 3x3 of cam0's projection_matrix, no distortion
      transform     = rectification_matrix x (os1->cam0)
    and checked: their product must equal the projection_matrix in CODa's calib_os1_to_cam0.yaml.
  * Poses. poses/dense_global/<seq>.txt in the small CODa_vslam zips is another version than in the original
    sequences/<seq>.zip: up to 12.6 m apart (seq 6), and the OC-NaVQA positions fit the original (28 Dec 2026).
    A small zip is therefore only accepted together with --poses, the file from the original zip:
      coda_remote_extract.py --seq <N> --include '^poses/dense_global/<N>\\.txt$'
  * Depth. The loader only knows the folder name 3d_raw_estimated, so that is a link to the FFS depth.

The loader pairs images, depth and timestamps by position in the sorted list, so build stops unless all three
have the frames 0..N-1. The images of the small zips are JPEGs; they are stored under the .png names the loader
looks for (OpenCV goes by content). Only cam0 is needed for the bag. Run by slurm/baseline_bag.sbatch.
"""
import argparse
import os
import shutil
import sqlite3
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml


def frame_no(name):
    return int(name.rsplit("_", 1)[1].split(".")[0])


def mat(d, key, shape):
    return np.array(d[key]["data"], float).reshape(shape)


def rectified(intr, os1):
    """(3x3 camera matrix, 4x4 os1->cam0) for the rectified images, checked against CODa's own projection."""
    K = mat(intr, "projection_matrix", (3, 4))[:, :3]
    R = np.eye(4)
    R[:3, :3] = mat(intr, "rectification_matrix", (3, 3))
    T = R @ mat(os1, "extrinsic_matrix", (4, 4))
    err = abs(K @ T[:3] - mat(os1, "projection_matrix", (3, 4))).max()
    if err > 1e-6:
        raise SystemExit(f"ERROR: rectified calibration differs from CODa's projection matrix by {err:.3g}")
    return K, T


def write_calibration(folder):
    intr = yaml.safe_load((folder / "calib_cam0_intrinsics.yaml").read_text())
    K, T = rectified(intr, yaml.safe_load((folder / "calib_os1_to_cam0.yaml").read_text()))
    note = "# Written by scripts/coda_baseline_root.py from CODa's files, for the rectified images in 2d_rect/\n"
    flat = lambda m: [float(x) for x in m.ravel()]
    (folder / "calib_cam0_undist_intrinsics.yaml").write_text(note + yaml.safe_dump(dict(
        image_width=intr["image_width"], image_height=intr["image_height"], distortion_model="plumb_bob",
        camera_matrix=dict(rows=3, cols=3, data=flat(K)),
        distortion_coefficients=dict(rows=1, cols=5, data=[0.0] * 5))))
    (folder / "calib_os1_to_cam0_undist.yaml").write_text(note + yaml.safe_dump(dict(
        extrinsic_matrix=dict(rows=4, cols=4, data=flat(T)))))
    return mat(intr, "camera_matrix", (3, 3)), K


def unpack(path, seq, out, workers):
    """cam0 images -> <out>/2d_rect/cam0/<seq>/*.png; text files -> <out>. Complete files are kept."""
    local, imgs = threading.local(), out / "2d_rect/cam0" / seq
    imgs.mkdir(parents=True, exist_ok=True)

    def copy(info, dest):
        if dest.exists() and dest.stat().st_size == info.file_size:
            return
        if not hasattr(local, "z"):
            local.z = zipfile.ZipFile(path)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(local.z.read(info))          # read() checks the CRC
        tmp.replace(dest)

    with zipfile.ZipFile(path) as z:
        jobs = []
        for i in z.infolist():
            n = i.filename
            if n.startswith(f"2d_rect/cam0/{seq}/") and n.endswith((".jpg", ".png")):
                jobs.append((i, imgs / (Path(n).stem + ".png")))
            elif n.startswith(f"calibrations/{seq}/") and n.endswith(".yaml") or \
                    n == f"timestamps/{seq}.txt":
                (out / n).parent.mkdir(parents=True, exist_ok=True)
                jobs.append((i, out / n))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: copy(*j), jobs))


def link(target, name):
    name.parent.mkdir(parents=True, exist_ok=True)
    if name.is_symlink() and os.readlink(name) == str(target):
        return
    name.symlink_to(target)      # fails if something else is there


def build(a):
    out, seq, src = a.out, a.seq, a.images.resolve()
    info = out / "FOLDER_INFO.txt"
    if info.exists():
        print(f"{out} is complete:\n{info.read_text()}")
        return
    if src.is_file() and not a.poses:
        raise SystemExit("ERROR: the poses in the small zips are not CODa's original ones; give --poses")
    out.mkdir(parents=True, exist_ok=True)
    pose_file = out / "poses/dense_global" / f"{seq}.txt"
    if src.is_file():
        unpack(src, seq, out, a.workers)
    else:
        link(src / "2d_rect/cam0" / seq, out / "2d_rect/cam0" / seq)
        for n in (f"timestamps/{seq}.txt", f"poses/dense_global/{seq}.txt"):
            (out / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / n, out / n)
        (out / "calibrations" / seq).mkdir(parents=True, exist_ok=True)
        for f in (src / "calibrations" / seq).glob("*.yaml"):
            shutil.copyfile(f, out / "calibrations" / seq / f.name)
    if a.poses:
        pose_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.poses, pose_file)
    link(a.ffs.resolve(), out / "3d_raw_estimated")

    ts = np.loadtxt(out / "timestamps" / f"{seq}.txt", ndmin=1)
    poses = np.loadtxt(pose_file)
    want = set(range(len(ts)))
    for what, d in (("images", "2d_rect"), ("depth maps", "3d_raw_estimated")):
        have = [frame_no(p.name) for p in (out / d / "cam0" / seq).glob("*.png")]
        if set(have) != want or len(have) != len(want):
            raise SystemExit(f"ERROR: {len(have)} {what} for {len(ts)} timestamps; missing {sorted(want - set(have))[:5]}")
    gap = np.array([abs(poses[:, 0] - t).min() for t in ts])
    raw, K = write_calibration(out / "calibrations" / seq)
    text = (f"CODa sequence {seq}, whole: {len(ts)} frames, cam0\nimages:      {src}\ndepth:       {a.ffs.resolve()}\n"
            f"calibration: rectified, fx {K[0, 0]:.2f} (raw camera: {raw[0, 0]:.2f}), checked against CODa's projection matrix\n"
            f"poses:       dense_global from {(a.poses or src).resolve()}; {(gap > 1e-3).sum()} frames without a pose at their time (largest gap {gap.max():.3f} s)\n")
    info.write_text(text)
    print(text)


def check_bag(a):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo
    from tf2_msgs.msg import TFMessage
    seq, calib = a.seq, a.out / "calibrations" / a.seq
    frames = len(np.loadtxt(a.out / "timestamps" / f"{seq}.txt", ndmin=1))
    K, T = rectified(*(yaml.safe_load((calib / n).read_text()) for n in ("calib_cam0_intrinsics.yaml", "calib_os1_to_cam0.yaml")))
    meta = yaml.safe_load((a.bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    count = {t["topic_metadata"]["name"]: t["message_count"] for t in meta["topics_with_message_count"]}
    db = sqlite3.connect(f"file:{(a.bag / meta['relative_file_paths'][0]).resolve()}?mode=ro&immutable=1", uri=True)
    ids = {n: i for i, n in db.execute("select id, name from topics")}
    first = lambda t: db.execute("select data from messages where topic_id=? limit 1", (ids[t],)).fetchone()[0]

    msg = deserialize_message(first("/cam0/camera_info"), CameraInfo)
    # The dataloader scales to the target width and cuts the height evenly at top and bottom.
    intr = yaml.safe_load((calib / "calib_cam0_intrinsics.yaml").read_text())
    s = msg.width / intr["image_width"]
    want = np.array([K[0, 0] * s, K[1, 1] * s, K[0, 2] * s, K[1, 2] * s - (intr["image_height"] * s - msg.height) / 2])
    got = np.array([msg.k[0], msg.k[4], msg.k[2], msg.k[5]])
    print(f"camera {msg.width}x{msg.height}: fx fy cx cy = {got.round(2)}, expected {want.round(2)}")

    tf = [t for t in deserialize_message(first("/tf_static"), TFMessage).transforms if "cam0" in t.child_frame_id][0]
    q, p = tf.transform.rotation, tf.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    inv = np.linalg.inv(T)
    turn = np.degrees(np.arccos(np.clip((np.trace(R.T @ inv[:3, :3]) - 1) / 2, -1, 1)))
    shift = np.linalg.norm(np.array([p.x, p.y, p.z]) - inv[:3, 3])
    print(f"camera on the robot: {turn:.3f} degrees and {shift * 1000:.1f} mm from the expected position")
    n = {t: count.get(f"/cam0/{t}", 0) for t in ("rgb_image", "depth_image", "camera_info")}
    print(f"messages {n}, frames in the sequence {frames}")
    if abs(got - want).max() > 1.0 or turn > 0.1 or shift > 0.005 or min(n.values()) < frames - 2:
        raise SystemExit("ERROR: the bag does not match the folder")
    print("bag OK")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["build", "check-bag"])
    p.add_argument("--seq", required=True)
    p.add_argument("--out", required=True, type=Path, help="the folder to build, or the one the bag was made from")
    p.add_argument("--images", type=Path, help="small CODa zip, or an extracted CODa folder (then linked)")
    p.add_argument("--poses", type=Path, help="dense_global file of the original sequences/<seq>.zip; needed with a small zip")
    p.add_argument("--ffs", type=Path, help="folder holding cam0/<seq>/ of the FFS depth")
    p.add_argument("--bag", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    build(a) if a.mode == "build" else check_bag(a)


if __name__ == "__main__":
    main()
