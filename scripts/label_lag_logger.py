#!/usr/bin/env python3
"""Log DAAAM's lag behind the camera, one CSV row per published label image.

Runs inside the image next to the launch (started by reference_run_inner.sh).
Subscribes to DAAAM's label image without deserialising it (raw=True) and reads
only header.stamp from the CDR bytes, so the cost is one memcpy per frame.

Columns: recv_sim_ns (sim clock when the label arrived), stamp_ns (the camera
frame's stamp, copied from the RGB image by DAAAM), wall_ns.
lag = recv_sim_ns - stamp_ns: how far DAAAM is behind the bag. Hydra drops a
frame when this exceeds its queue (queue_size frames / camera rate).

Usage: python3 label_lag_logger.py OUT.csv [topic]
"""
import struct
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class LagLogger(Node):
    def __init__(self, out_path, topic):
        super().__init__("label_lag_logger",
                         parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.f = open(out_path, "w", buffering=1)
        self.f.write("recv_sim_ns,stamp_ns,wall_ns\n")
        qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)  # best effort lost large frames in a local test
        self.create_subscription(Image, topic, self.cb, qos, raw=True)
        self.n = 0

    def cb(self, data: bytes):
        # CDR: 4-byte encapsulation header, then std_msgs/Header.stamp (int32 sec, uint32 nanosec).
        endian = "<" if data[1] == 1 else ">"
        sec, nsec = struct.unpack_from(endian + "iI", data, 4)
        now = self.get_clock().now().nanoseconds
        self.f.write(f"{now},{sec * 1_000_000_000 + nsec},{time.time_ns()}\n")
        self.n += 1


def main():
    out = sys.argv[1]
    topic = sys.argv[2] if len(sys.argv) > 2 else "/segmentation/image_raw"
    rclpy.init()
    node = LagLogger(out, topic)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.f.close()
        print(f"label_lag_logger: {node.n} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
