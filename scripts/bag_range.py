#!/usr/bin/env python3
"""Play only frames A-B of a whole-sequence bag (PLAY_FRAMES in reference_run_inner.sh).

  python3 bag_range.py find BAG --topic /cam0/rgb_image [--frames A-B] [--timestamps FILE] --out play_range.json
  python3 bag_range.py tf-static BAG

find       Frame N = the N-th image of the bag, counted from 0; A and B are both played. Writes the range to a JSON
           file and prints "START_OFFSET UNTIL_NSEC" for `ros2 bag play --start-offset ... --playback-until-nsec ...`.
           Both lie halfway between two frames, so rounding cannot lose or add one. Without --frames: the whole bag.
           --timestamps: CODa's timestamps/<seq>.txt (line N = frame N); stops if the bag's frame numbers differ.
tf-static  The bag holds /tf_static once, at its first frame, so playback from a later frame never sends it. This
           publishes it (latched) until stopped. Prints "ready" once it is out.

Message times stay the original ones, so question files made for the same frames still fit.
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import yaml


def open_bag(bag):
    info = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    if info["storage_identifier"] != "sqlite3" or info.get("compression_mode"):
        sys.exit(f"ERROR: {bag} is not an uncompressed sqlite3 bag")
    dbs = [sqlite3.connect(f"file:{bag / f}?mode=ro", uri=True) for f in info["relative_file_paths"]]
    return info, dbs


def rows(dbs, topic, column):
    for db in dbs:
        yield from (r[0] for r in db.execute(
            f"SELECT m.{column} FROM messages m JOIN topics t ON m.topic_id = t.id WHERE t.name = ? ORDER BY m.timestamp",
            (topic,)))


def find(a):
    info, dbs = open_bag(a.bag)
    stamps = sorted(rows(dbs, a.topic, "timestamp"))
    n = len(stamps)
    if n < 2:
        sys.exit(f"ERROR: {n} messages on {a.topic} in {a.bag}")
    lo, hi = (int(x) for x in a.frames.split("-")) if a.frames else (0, n - 1)
    if not 0 <= lo <= hi < n:
        sys.exit(f"ERROR: frames {lo}-{hi} are outside the bag (0-{n - 1})")
    if a.timestamps:
        t = [float(x) for x in a.timestamps.read_text().split()]
        if len(t) < n:
            sys.exit(f"ERROR: the bag has {n} frames, {a.timestamps} only {len(t)}")
        for k in (lo, hi):
            if abs(t[k] - stamps[k] * 1e-9) > 1e-3:
                sys.exit(f"ERROR: frame {k} is at {stamps[k] * 1e-9:.3f} s in the bag, {t[k]:.3f} s in {a.timestamps}")

    first = info["starting_time"]["nanoseconds_since_epoch"]
    start = (stamps[lo - 1] + stamps[lo]) // 2 if lo else first
    until = (stamps[hi] + stamps[hi + 1]) // 2 if hi < n - 1 else stamps[hi] + 50_000_000
    a.out.write_text(json.dumps({
        "bag": str(a.bag), "topic": a.topic, "bag_frames": n, "first_frame": lo, "last_frame": hi, "frames": hi - lo + 1,
        "first_stamp_ns": stamps[lo], "last_stamp_ns": stamps[hi], "seconds": round((stamps[hi] - stamps[lo]) * 1e-9, 3),
    }, indent=1) + "\n")
    print(f"{(start - first) * 1e-9:.9f} {until}")


def tf_static(a):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage

    _, dbs = open_bag(a.bag)
    latest = {}
    for data in rows(dbs, "/tf_static", "data"):
        for t in deserialize_message(data, TFMessage).transforms:
            latest[t.child_frame_id] = t
    rclpy.init()
    node = rclpy.create_node("tf_static_from_bag")
    pub = node.create_publisher(TFMessage, "/tf_static", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    if latest:
        pub.publish(TFMessage(transforms=list(latest.values())))
    print(f"ready: {len(latest)} static transforms", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("bag", type=Path)
    f.add_argument("--topic", required=True)
    f.add_argument("--frames", help="A-B, inclusive")
    f.add_argument("--timestamps", type=Path)
    f.add_argument("--out", required=True, type=Path)
    sub.add_parser("tf-static").add_argument("bag", type=Path)
    a = p.parse_args()
    {"find": find, "tf-static": tf_static}[a.cmd](a)


if __name__ == "__main__":
    main()
