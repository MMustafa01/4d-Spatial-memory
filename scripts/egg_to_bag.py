#!/usr/bin/env python3
"""EGG dataset (scripts/docker/download_egg.sh) -> one ROS 2 bag for DAAAM-ROS's hm3d_daaam_hydra.launch.yaml.

  python3 scripts/egg_to_bag.py --egg $WS/data/egg --out $WS/data/egg_bag            # all seven recordings
  python3 scripts/egg_to_bag.py --egg $WS/data/egg --out <bag> --batches 1,2         # some of them

EGG is seven recordings of one day (8:21 to 20:32 in Helsinki) in one map frame, and its questions are about the whole
day, so all recordings go into one bag. The hours between them are cut to --gap seconds; otherwise playback
would last 12 h. <out>/time_map.csv gives the real time of every frame, needed to score the time questions.
The default gap of 15 s is longer than the 10 s window in which Khronos still adds to an object
(clio_dataset_khronos.yaml, temporal_window), so nothing is tracked from one recording into the next.

Conventions, checked on 26 Dec 2026 against EGG's map_cloud.pcd (depth points of all seven recordings land on it,
median 3-7 cm): camera_odom = [position, quaternion xyzw] of the camera's optical frame in the map; depth is in
metres and aligned with the colour image. The first frames of most recordings have no pose and are left out.
Intrinsics: configs/camera/astra2.yaml of github.com/aalto-intelligent-robotics/EGG.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import serialize_message
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata
from sensor_msgs.msg import CameraInfo
from tf2_msgs.msg import TFMessage

W, H = 800, 600
FX, FY, CX, CY = 693.0248413085938, 693.1998291015625, 409.78826904296875, 300.501953125
FRAME, WORLD = "forward", "world"          # frame and topic names of the hm3d launch file
RGB, DEPTH, INFO = "/forward/color/image_raw", "/forward/depth/image_rect_raw", "/forward/camera_info"
TOPICS = {"/tf": "tf2_msgs/msg/TFMessage", INFO: "sensor_msgs/msg/CameraInfo",
          RGB: "sensor_msgs/msg/Image", DEPTH: "sensor_msgs/msg/Image"}


def load(egg, batches):
    """[(batch, frame, real time in ns, pose, colour file, depth file)] in time order, frames without pose left out."""
    rows, no_pose = [], 0
    for b in batches:
        folder = egg / f"batch_{b}"
        for k, x in json.loads((folder / "image_odometry_data.json").read_text()).items():
            if x["camera_odom"] is None:
                no_pose += 1
                continue
            # The JSON holds the authors' own absolute paths; only the file names are valid here.
            rows.append((b, int(k), int(x["timestamp"]), x["camera_odom"],
                         folder / "color" / Path(x["color_image"]).name, folder / "depth" / Path(x["depth_image"]).name))
    rows.sort(key=lambda r: r[2])
    missing = [f for r in rows for f in r[4:] if not f.is_file()]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} files missing, e.g. {missing[0]}; is the download complete?")
    print(f"{len(rows)} frames from recordings {batches}; {no_pose} without pose left out")
    return rows


def bag_times(real, gap_ns):
    """Real times with every pause longer than gap_ns shortened to gap_ns; the first frame keeps its real time."""
    step = np.minimum(np.diff(real), gap_ns)
    return np.concatenate([[real[0]], real[0] + np.cumsum(step)]).astype(np.int64)


def messages(bridge, stamp, pose, rgb_file, depth_file):
    rgb = cv2.imread(str(rgb_file), cv2.IMREAD_COLOR)
    depth = np.load(depth_file)
    if rgb is None or rgb.shape != (H, W, 3) or depth.shape != (H, W):
        raise SystemExit(f"ERROR: unreadable or unexpected size: {rgb_file}, {depth_file}")
    mm = np.nan_to_num(depth * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
    mm = np.where((mm > 0) & (mm < 65535), np.rint(mm), 0).astype(np.uint16)

    tf = TransformStamped()
    tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, WORLD, FRAME
    t, r = tf.transform.translation, tf.transform.rotation
    (t.x, t.y, t.z), (r.x, r.y, r.z, r.w) = map(float, pose[0]), map(float, pose[1])

    info = CameraInfo(width=W, height=H, distortion_model="plumb_bob", d=[0.0] * 5,
                      k=[FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0], r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                      p=[FX, 0.0, CX, 0.0, 0.0, FY, CY, 0.0, 0.0, 0.0, 1.0, 0.0])
    images = bridge.cv2_to_imgmsg(rgb, encoding="bgr8"), bridge.cv2_to_imgmsg(mm, encoding="16UC1")
    for m in (info, *images):
        m.header.stamp, m.header.frame_id = stamp, FRAME
    # Pose first: it has to be there when the images of the same moment arrive.
    return [("/tf", TFMessage(transforms=[tf])), (INFO, info), (RGB, images[0]), (DEPTH, images[1])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--egg", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="bag folder, must not exist")
    p.add_argument("--batches", default="1,2,3,4,5,6,7")
    p.add_argument("--gap", type=float, default=15.0, help="longest pause kept, in seconds")
    a = p.parse_args()

    if a.out.exists():
        raise SystemExit(f"ERROR: {a.out} exists")
    rows = load(a.egg, [int(b) for b in a.batches.split(",")])
    times = bag_times(np.array([r[2] for r in rows], dtype=np.int64), int(a.gap * 1e9))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    writer, bridge = SequentialWriter(), CvBridge()
    writer.open(StorageOptions(uri=str(a.out), storage_id="sqlite3"),
                ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    for i, (name, kind) in enumerate(TOPICS.items()):
        writer.create_topic(TopicMetadata(id=i, name=name, type=kind, serialization_format="cdr"))
    for i, (row, t) in enumerate(zip(rows, times.tolist()), 1):
        stamp = Time(sec=t // 10**9, nanosec=t % 10**9)
        for topic, msg in messages(bridge, stamp, *row[3:]):
            writer.write(topic, serialize_message(msg), t)
        if i % 1000 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)} frames", flush=True)
    del writer                              # closes the bag and writes metadata.yaml

    with open(a.out / "time_map.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bag_ns", "real_ns", "batch", "frame"])
        w.writerows((t, r[2], r[0], r[1]) for r, t in zip(rows, times.tolist()))
    print(f"{a.out}: {(times[-1] - times[0]) / 6e10:.1f} min of playback")


if __name__ == "__main__":
    main()
