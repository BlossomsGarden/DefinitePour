"""Serve DINOv3 S2 liquid points on a local endpoint.

Run `python liquid_service.py --weights DIR --port 8032` on the inference host.
Only the server loads NumPy and the detector. Each prediction carries one
upright, cropped 512 x 512 RGB frame and its original acquisition timestamp.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
from collections.abc import Callable
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING

if __package__:
    from .liquid_weights import MODEL_ID
else:
    from liquid_weights import MODEL_ID

if TYPE_CHECKING:
    import numpy as np

_HOST = "127.0.0.1"
_VERSION = "s2-liquid-v1"
_CHECK = f"/{_VERSION}/check"
_PREDICT = f"/{_VERSION}/predict"
_SHAPE = (512, 512, 3)
_FRAME_BYTES = math.prod(_SHAPE)
_MAX_REPLY = 4096
_MAX_STAMP = (1 << 63) - 1


def _validate_stamp(stamp_ns: int) -> None:
    if type(stamp_ns) is not int or not 0 < stamp_ns <= _MAX_STAMP:
        raise ValueError("Expected a positive int64 stamp_ns")


def _points(rows: object) -> list[list[float]]:
    if not isinstance(rows, list) or len(rows) != 7:
        raise ValueError("Expected seven liquid points")
    points = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 3 or any(type(value) not in (int, float) for value in row):
            raise ValueError("Expected numeric liquid point triples")
        horizontal, vertical, visibility = row
        if not (0 <= horizontal <= 511 and 0 <= vertical <= 511 and 0 <= visibility <= 1):
            raise ValueError("Liquid point outside image or probability range")
        points.append([float(value) for value in row])
    return points


class LiquidConnection:
    """Synchronous, single-caller connection to a local liquid inference port.

    Args:
        port: Loopback TCP port used by the local inference service.
        timeout: Positive socket timeout in seconds for blocking operations.

    Construction, context entry and input validation perform no I/O. Predictions
    reuse HTTP/1.1 with one frame per request. Transport and response errors
    close the connection and propagate without replaying the frame.
    """

    def __init__(self, port: int, timeout: float) -> None:
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid liquid service port")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Expected a positive finite timeout")
        self._connection = HTTPConnection(_HOST, port, timeout=timeout)

    def __enter__(self) -> LiquidConnection:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._connection.close()

    def check(self) -> None:
        """Check the warmed service version and readiness, raising on failure."""
        self._request(None, None)

    def predict(self, rgb: bytes, stamp_ns: int) -> list[list[float]]:
        """Send one uncompressed HWC uint8 RGB frame and verify the echoed stamp.

        Args:
            rgb: Exactly 512 x 512 x 3 bytes in row-major order.
            stamp_ns: Positive signed 64-bit acquisition time in nanoseconds.

        Returns:
            Seven [x, y, visibility] rows in detector order and ROI pixels.

        Raises:
            ValueError: Invalid input, protocol metadata or point values.
            OSError: Connection failure or socket timeout.
            http.client.HTTPException: Malformed or incomplete HTTP response.
        """
        if not isinstance(rgb, bytes) or len(rgb) != _FRAME_BYTES:
            raise ValueError(f"Expected {_FRAME_BYTES} raw RGB bytes")
        _validate_stamp(stamp_ns)
        return self._request(rgb, stamp_ns)

    def _request(self, rgb: bytes | None, stamp_ns: int | None) -> list[list[float]]:
        try:
            if rgb is None:
                self._connection.request("GET", _CHECK, headers={"Connection": "close"})
            else:
                headers = {"Content-Type": "application/octet-stream", "X-Stamp-Ns": str(stamp_ns)}
                self._connection.request("POST", _PREDICT, body=rgb, headers=headers)
            with self._connection.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"Liquid service returned HTTP {response.status}")
                length = response.getheader("Content-Length", "")
                if (
                    response.getheader("Content-Type") != "application/json"
                    or response.getheader("Transfer-Encoding") is not None
                    or response.getheader("Content-Encoding") is not None
                    or not length.isascii()
                    or not length.isdecimal()
                    or not 0 < int(length) <= _MAX_REPLY
                ):
                    raise ValueError("Invalid liquid response headers")
                result = json.loads(response.read().decode("utf-8"))
            if not isinstance(result, dict) or result.get("version") != _VERSION:
                raise ValueError("Unexpected liquid service version")
            if result.get("model") != MODEL_ID:
                raise ValueError("Unexpected liquid model or weight digest")
            if rgb is None:
                if result.get("ready") is not True:
                    raise ValueError("Liquid service is not ready")
                return []
            stamp = result.get("stamp_ns")
            if type(stamp) is not int or stamp != stamp_ns:
                raise ValueError("Liquid response stamp_ns mismatch")
            return _points(result.get("points"))
        except Exception:
            self._connection.close()
            raise


class _LiquidServer(ThreadingHTTPServer):
    """Warm up before binding and serialize inference across HTTP connections."""

    def __init__(self, port: int, predict_rgb: Callable[[np.ndarray], np.ndarray]) -> None:
        import numpy as np

        self._predict_rgb = predict_rgb
        self._lock = threading.Lock()
        self.infer(np.zeros(_SHAPE, dtype=np.uint8))
        super().__init__((_HOST, port), _Handler)

    def infer(self, rgb: np.ndarray) -> list[list[float]]:
        """Run one 512-square RGB image and validate the seven output triples."""
        with self._lock:
            return _points(self._predict_rgb(rgb).tolist())


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 30
    server: _LiquidServer

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Suppress per-frame access logs."""

    def _reply(self, **fields: object) -> None:
        body = json.dumps({"version": _VERSION, "model": MODEL_ID, **fields}, allow_nan=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _valid_body(self, size: int) -> bool:
        lengths = self.headers.get_all("Content-Length", [])
        return (
            "Transfer-Encoding" not in self.headers
            and "Content-Encoding" not in self.headers
            and (lengths == [str(size)] or (size == 0 and not lengths))
        )

    def do_GET(self) -> None:
        """Report readiness for this protocol version."""
        if self.path != _CHECK:
            self.send_error(404)
        elif not self._valid_body(0):
            self.send_error(400)
        else:
            self._reply(ready=True)

    def do_POST(self) -> None:
        """Accept one fixed-size raw RGB frame and echo its capture timestamp."""
        import numpy as np

        if self.path != _PREDICT:
            self.send_error(404)
            return
        if not self._valid_body(_FRAME_BYTES) or self.headers.get_all("Content-Type") != ["application/octet-stream"]:
            self.send_error(400, "Expected a fixed-size raw RGB frame")
            return
        stamps = self.headers.get_all("X-Stamp-Ns", [])
        try:
            if len(stamps) != 1 or not stamps[0].isascii() or not stamps[0].isdecimal() or len(stamps[0]) > 19:
                raise ValueError("Invalid stamp header")
            stamp_ns = int(stamps[0])
            _validate_stamp(stamp_ns)
        except ValueError:
            self.send_error(400, "Invalid stamp_ns")
            return
        frame = bytearray(_FRAME_BYTES)
        if self.rfile.readinto(frame) != _FRAME_BYTES:
            self.send_error(400, "Truncated RGB frame")
            return
        try:
            points = self.server.infer(np.frombuffer(frame, dtype=np.uint8).reshape(_SHAPE))
        except Exception:
            self.send_error(500, "Liquid inference failed")
            return
        self._reply(stamp_ns=stamp_ns, points=points)


def main() -> None:
    """Load the local S2 model, validate warmup and serve loopback requests."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8032)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Expected a valid TCP port")

    if __package__:
        from .liquid_detector import LiquidDetector
    else:
        from liquid_detector import LiquidDetector

    detector = LiquidDetector(args.weights, args.device)
    with _LiquidServer(args.port, detector.predict_rgb) as server:
        print(f"Liquid inference ready on {_HOST}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
