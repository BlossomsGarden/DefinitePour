"""Isolate the unrectified left-wrist ROS reader and vision RPC from WAM control."""

from __future__ import annotations

import json
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from liquid_image import Box, prepare_left, validate_box
from liquid_profile import CupProfile
from liquid_service import LiquidConnection

Sample = tuple[int, list[list[float]], float | None]
MAX_AGE_NS = 200_000_000


def decode_frame(data: bytes, roi: Box) -> tuple[int, bytes] | None:
    """Convert a fresh FixedYUYVImage CDR packet to source nanoseconds and upright RGB bytes."""
    import cv2
    import numpy as np

    if len(data) != 12 + 1920 * 1536 * 2 or data[:4] != b"\x00\x01\x00\x00":
        raise ValueError("Unexpected S2 FixedYUYVImage layout")
    seconds, nanos = struct.unpack_from("<iI", data, 4)
    if seconds <= 0 or nanos >= 1_000_000_000:
        raise ValueError("Invalid wrist timestamp")
    stamp = seconds * 1_000_000_000 + nanos
    if not 0 <= time.time_ns() - stamp <= MAX_AGE_NS:
        return None
    pixels = np.frombuffer(data, dtype=np.uint8, offset=12).reshape(1536, 1920, 2)
    return stamp, prepare_left(cv2.cvtColor(pixels, cv2.COLOR_YUV2BGR_YUYV), roi).tobytes()


def _serve(pipe: socket.socket, port: int, roi: Box, profile: CupProfile) -> None:
    import cv2
    import rclpy
    from fixed_image_msgs.msg import FixedYUYVImage
    from liquid_geometry import RingEstimator
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    cv2.setNumThreads(1)
    validate_box(roi)
    estimator = RingEstimator(profile, roi)
    pipe.setblocking(False)
    rclpy.init(args=[])
    node = rclpy.create_node("milk_v2_left_liquid", enable_rosout=False)
    try:
        with LiquidConnection(port, timeout=1.0) as connection:
            connection.check()

            def receive(data: bytes) -> None:
                sample = decode_frame(data, roi)
                if sample is None:
                    return
                stamp, rgb = sample
                points = connection.predict(rgb, stamp)
                height_mm = estimator.measure(points)
                try:
                    pipe.send(json.dumps([stamp, points, height_mm], allow_nan=False).encode())
                except BlockingIOError as error:
                    raise RuntimeError("Liquid observation queue overflow") from error

            node.create_subscription(
                FixedYUYVImage,
                "/camera_fisheye_lefthand_up/image",
                receive,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
                raw=True,
            )
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


class WristStream:
    """Drain a private datagram socket without waiting for the camera or network."""

    def __init__(self, pipe: socket.socket, process: subprocess.Popen) -> None:
        self.pipe = pipe
        self.process = process
        self.stamp = 0

    def drain(self) -> list[Sample]:
        """Keep capture evidence in arrival order, including rejected observations.

        Only fresh, increasing timestamps update the watchdog high-water mark.
        Invalid packets interrupt a crossing even when followed by a valid one.
        """
        if self.process.poll() is not None:
            raise RuntimeError("Left wrist inference worker exited")
        samples = []
        while True:
            try:
                packet = self.pipe.recv(4096)
            except BlockingIOError:
                return samples
            stamp, points, height_mm = json.loads(packet)
            if stamp > self.stamp and 0 <= time.time_ns() - stamp <= MAX_AGE_NS:
                self.stamp = stamp
            else:
                height_mm = None
            samples.append((stamp, points, height_mm))


@contextmanager
def open_wrist(port: int, roi: Box, profile: CupProfile) -> Iterator[WristStream]:
    """Require a fresh vision round trip before reset and reap the private child on all exits."""
    validate_box(roi)
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with reader, writer:
        reader.setblocking(False)
        command = [sys.executable, str(Path(__file__).resolve()), str(writer.fileno()), str(port), *map(str, roi)]
        command.append(json.dumps(asdict(profile), allow_nan=False))
        with subprocess.Popen(command, pass_fds=(writer.fileno(),), stdin=subprocess.DEVNULL) as process:
            writer.close()
            try:
                stream = WristStream(reader, process)
                deadline = time.monotonic() + 12.0
                while True:
                    stream.drain()
                    if stream.stamp:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("No left wrist prediction within the 200 ms capture-to-client budget")
                    time.sleep(0.01)
                print(f"[LIQUID] Fresh left wrist prediction; native upright ROI={roi}", flush=True)
                yield stream
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as endpoint:
        _serve(endpoint, int(sys.argv[2]), tuple(map(int, sys.argv[3:7])), CupProfile(**json.loads(sys.argv[7])))
