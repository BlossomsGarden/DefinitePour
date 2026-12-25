"""Exercise the loopback liquid protocol with synthetic RGB and a CPU stub."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection

import numpy as np
import pytest

from deploy.add_milk_v2 import liquid_service as service

_RGB = bytes(range(256)) * 3072
_STAMP = 1_777_777_777_123_456_789
_POINTS = np.array([[index, 511 - index, index / 6] for index in range(7)], dtype=np.float32)


@contextmanager
def _serve(predict_rgb: Callable[[np.ndarray], np.ndarray]) -> Iterator[int]:
    with service._LiquidServer(0, predict_rgb) as server:
        assert server.server_address[0] == "127.0.0.1"
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()


def test_check_and_predict_preserve_raw_rgb_and_point_order() -> None:
    """Check warmup, health, nanosecond precision and repeated frame delivery."""
    frames = []

    def predict_rgb(image: np.ndarray) -> np.ndarray:
        assert image.shape == (512, 512, 3)
        assert image.dtype == np.uint8
        frames.append(image.tobytes())
        return _POINTS

    with _serve(predict_rgb) as port, service.LiquidConnection(port, 2) as client:
        assert client.check() is None
        assert frames == [bytes(len(_RGB))]
        assert client.predict(_RGB, _STAMP) == _POINTS.tolist()
        assert client.predict(_RGB[::-1], _STAMP + 1) == _POINTS.tolist()
        assert frames[1:] == [_RGB, _RGB[::-1]]


def test_invalid_warmup_never_binds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Require a valid seven-point warmup before opening the listening socket."""
    monkeypatch.setattr(service._LiquidServer, "server_bind", lambda self: pytest.fail("bound before warmup"))
    with pytest.raises(ValueError, match="seven"):
        service._LiquidServer(0, lambda image: np.zeros((6, 3)))


def test_invalid_frames_and_stamps_fail_before_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Construction, context entry and local validation must be network-free."""
    monkeypatch.setattr(HTTPConnection, "connect", lambda self: pytest.fail("unexpected connection"))
    with service.LiquidConnection(8032, 1) as client:
        for frame in (_RGB[:-1], _RGB + b"x", bytearray(_RGB)):
            with pytest.raises(ValueError, match="RGB"):
                client.predict(frame, _STAMP)
        for stamp in (True, 0, -1, 1.5, "1", 2**63):
            with pytest.raises(ValueError, match="stamp_ns"):
                client.predict(_RGB, stamp)


def test_check_timeout() -> None:
    """Propagate a socket timeout from a silent forwarded endpoint."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with service.LiquidConnection(listener.getsockname()[1], 0.1) as client:
            with pytest.raises(TimeoutError):
                client.check()


def test_bad_wire_requests_never_reach_inference() -> None:
    """Reject unknown paths, ambiguous lengths, invalid stamps and truncated data."""
    calls = []

    def predict_rgb(image: np.ndarray) -> np.ndarray:
        calls.append(image.shape)
        return _POINTS

    size = f"Content-Length: {len(_RGB)}"
    stamp = f"X-Stamp-Ns: {_STAMP}"
    path = "/s2-liquid-v1/predict"
    requests = [
        ("/s2-liquid-v2/predict", [size, stamp], 404),
        ("/control", [size, stamp], 404),
        (path, [stamp], 400),
        (path, [size, size, stamp], 400),
        (path, [size, stamp, "Transfer-Encoding: chunked"], 400),
        (path, ["Content-Length: 3", stamp], 400),
        (path, [f"Content-Length: {len(_RGB) + 1}", stamp], 400),
        (path, [size], 400),
        (path, [size, stamp, stamp], 400),
        (path, [size, "X-Stamp-Ns: 0"], 400),
        (path, [size, "X-Stamp-Ns: 1.5"], 400),
    ]
    with _serve(predict_rgb) as port:
        for target, headers, expected in requests:
            lines = [f"POST {target} HTTP/1.1", "Host: localhost", "Content-Type: application/octet-stream", *headers]
            with socket.create_connection(("127.0.0.1", port), timeout=2) as peer:
                peer.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
                with peer.makefile("rb") as stream:
                    assert int(stream.readline().split()[1]) == expected
                    assert b"Connection: close" in stream.read()
        with socket.create_connection(("127.0.0.1", port), timeout=2) as peer:
            lines = [f"POST {path} HTTP/1.1", "Host: localhost", "Content-Type: application/octet-stream", size, stamp]
            peer.sendall(("\r\n".join(lines) + "\r\n\r\nRGB").encode("ascii"))
            peer.shutdown(socket.SHUT_WR)
            with peer.makefile("rb") as stream:
                assert int(stream.readline().split()[1]) == 400
    assert len(calls) == 1


def _override_reply(monkeypatch: pytest.MonkeyPatch, override: dict) -> None:
    reply = service._Handler._reply

    def malformed(handler: service._Handler, **fields: object) -> None:
        reply(handler, **(fields | override))

    monkeypatch.setattr(service._Handler, "_reply", malformed)


@pytest.mark.parametrize(
    "override", [{"version": "s2-liquid-v2"}, {"model": "wrong"}, {"ready": 1}, {"padding": "x" * 4096}]
)
def test_check_rejects_incompatible_service(monkeypatch: pytest.MonkeyPatch, override: dict) -> None:
    """Require a bounded response with the expected version and explicit readiness."""
    _override_reply(monkeypatch, override)
    with _serve(lambda image: _POINTS) as port, service.LiquidConnection(port, 2) as client:
        with pytest.raises(ValueError):
            client.check()


@pytest.mark.parametrize(
    "override",
    [
        {"version": "s2-liquid-v2"},
        {"stamp_ns": _STAMP + 1},
        {"stamp_ns": True},
        {"points": [[1, 2, 0.5]] * 6},
        {"points": [[1, 2]] * 7},
        {"points": [[True, 2, 0.5]] * 7},
        {"points": [[512, 2, 0.5]] * 7},
        {"points": [[1, -1, 0.5]] * 7},
        {"points": [[1, 2, 1.01]] * 7},
    ],
)
def test_reject_malformed_reply(monkeypatch: pytest.MonkeyPatch, override: dict) -> None:
    """Verify the client independently checks the service response."""
    _override_reply(monkeypatch, override)
    with _serve(lambda image: _POINTS) as port, service.LiquidConnection(port, 2) as client:
        with pytest.raises(ValueError):
            client.predict(_RGB, _STAMP)


def test_inference_failure_drops_frame_and_allows_next_request() -> None:
    """A failed or nonfinite prediction must never return stale points or retry."""
    outputs = iter([_POINTS, RuntimeError("model failed"), np.full((7, 3), np.nan), _POINTS])

    def predict_rgb(image: np.ndarray) -> np.ndarray:
        output = next(outputs)
        if isinstance(output, Exception):
            raise output
        return output

    with _serve(predict_rgb) as port, service.LiquidConnection(port, 2) as client:
        for stamp in (1, 2):
            with pytest.raises(ValueError, match="HTTP 500"):
                client.predict(_RGB, stamp)
        assert client.predict(_RGB, 3) == _POINTS.tolist()


def test_concurrent_clients_serialize_detector_calls() -> None:
    """Keep the model exclusive even when several forwarded clients are active."""
    active = threading.Lock()
    start = threading.Barrier(3, timeout=3)

    def predict_rgb(image: np.ndarray) -> np.ndarray:
        assert active.acquire(blocking=False), "overlapping detector calls"
        try:
            time.sleep(0.03)
            return _POINTS
        finally:
            active.release()

    def request(stamp: int) -> list[list[float]]:
        with service.LiquidConnection(port, 3) as client:
            start.wait()
            return client.predict(_RGB, stamp)

    with _serve(predict_rgb) as port, ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(request, [1, 2, 3])) == [_POINTS.tolist()] * 3
