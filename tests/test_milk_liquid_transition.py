"""Check liquid-mode input, frame freshness and native action fencing without ROS."""

import importlib
import json
import socket
import struct
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy/add_milk_v2"


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Give each test its own clock, simulated fresh wrist and native scheduler."""
    monkeypatch.syspath_prepend(str(DEPLOY))
    module = importlib.import_module("liquid_transition")
    clock = SimpleNamespace(ns=10**10)
    clock.time_ns = lambda: clock.ns
    clock.monotonic = lambda: clock.ns / 1e9
    monkeypatch.setattr(module, "time", clock)
    stream = SimpleNamespace(stamp=clock.ns, drain=Mock(return_value=[]))
    return SimpleNamespace(
        controller=module.LiquidTransition(stream, SimpleNamespace(target_mm=59.182, heights_mm=(0, 121)), 60.0),
        scheduler=SimpleNamespace(active=False, completed=False, step=0, generation=2),
        stream=stream,
        clock=clock,
    )


@pytest.mark.parametrize("execute", [True, False])
def test_native_event(runtime: SimpleNamespace, execute: bool) -> None:
    """Block manual toggles and pre-motion evidence, then emit n only once."""
    scheduler = runtime.scheduler
    scheduler.active = not execute
    poll = runtime.controller.poll
    event = poll("s", scheduler, execute=execute, accepted=False)
    assert event == ("s" if execute else None)
    scheduler.active = True
    for key in ("s", "1", "2", "n"):
        assert poll(key, scheduler, execute=execute, accepted=False) is None
    scheduler.step = 1
    assert poll(None, scheduler, execute=execute, accepted=True) is None
    events = []
    for ratio in [0.35, 0.42, 0.5, 0.51, 0.52, 0.54, 0.55, 0.56]:
        runtime.clock.ns += 40_000_000
        points = [
            [150, 80, 1],
            [350, 80, 1],
            [250, 100, 1],
            [160, 280, 1],
            [340, 280, 1],
            [250, 300, 1],
            [250, 300 - ratio * 200, 1],
        ]
        runtime.stream.drain.return_value = [(runtime.clock.ns, points, ratio * 121)]
        events.append(poll("s", scheduler, execute=execute, accepted=True))
    assert events == [None] * 6 + ["n", None]
    assert poll("q", scheduler, execute=execute, accepted=True) == "q"


@pytest.mark.parametrize("middle", [None, 60.0])
def test_queued_evidence(runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, middle: float | None) -> None:
    """An invalid frame before a fresh frame in the same poll must break the five-frame run."""
    camera = importlib.import_module("liquid_camera")
    monkeypatch.setattr(camera, "time", runtime.clock)
    points = [[150, 80, 1], [350, 80, 1], [250, 100, 1], [160, 280, 1], [340, 280, 1], [250, 300, 1], [250, 200, 1]]
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with reader, writer:
        reader.setblocking(False)
        process = Mock()
        process.poll.return_value = None
        runtime.controller.stream = camera.WristStream(reader, process)
        runtime.scheduler.active = True
        runtime.scheduler.step = 1
        poll = runtime.controller.poll
        writer.send(json.dumps([runtime.clock.ns, points, 50.0]).encode())
        assert poll(None, runtime.scheduler, execute=False, accepted=False) is None
        assert poll(None, runtime.scheduler, execute=False, accepted=True) is None
        events = []
        for batch in ([50, 50], [60, 60, 60], [middle, 60], [60]):
            for height in batch:
                runtime.clock.ns += 40_000_000
                writer.send(json.dumps([runtime.clock.ns, points, height]).encode())
            events.append(poll(None, runtime.scheduler, execute=False, accepted=True))
        assert events == ([None] * 4 if middle is None else [None, None, "n", None])


def test_freshness_and_pause(runtime: SimpleNamespace) -> None:
    """A stale start, camera stall or native pause cannot start or restart POUR."""
    scheduler = runtime.scheduler
    poll = runtime.controller.poll
    runtime.clock.ns += 201_000_000
    assert poll("s", scheduler, execute=True, accepted=False) is None
    runtime.stream.stamp = runtime.clock.ns
    assert poll("s", scheduler, execute=True, accepted=False) == "s"
    scheduler.active = True
    runtime.clock.ns += 501_000_000
    with pytest.raises(TimeoutError):
        poll("s", scheduler, execute=True, accepted=True)
    scheduler.active = False
    assert poll("s", scheduler, execute=True, accepted=True) == "q"


def test_delayed_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    """Suppress even a 100 Hz target extracted just before the prompt change."""
    monkeypatch.syspath_prepend(str(DEPLOY))
    module = importlib.import_module("liquid_transition")

    class Native:
        def __init__(self, *, publish_fn):
            self.send = publish_fn

        def step_once(self, now):
            return now

        def reset(self):
            pass

    published = []
    worker = module.guarded_upsampler(Native)(publish_fn=published.append)
    stale = worker.step_once(1.0)
    worker.reset()
    worker.send(stale)
    worker.send(worker.step_once(2.0))
    assert published == [2.0]


def test_wrist_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read fresh little-endian YUYV and reject stale or replayed source timestamps."""
    monkeypatch.syspath_prepend(str(DEPLOY))
    camera = importlib.import_module("liquid_camera")
    monkeypatch.setattr(camera, "time", SimpleNamespace(time_ns=lambda: 10**10))
    packet = struct.pack("<4siI", b"\x00\x01\x00\x00", 10, 0) + bytes(1920 * 1536 * 2)
    stamp, pixels = camera.decode_frame(packet, (320, 585, 910, 910))
    assert stamp == 10**10 and len(pixels) == 512 * 512 * 3
    with pytest.raises(ValueError):
        camera.decode_frame(packet[:-1], (0, 0, 512, 512))
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with reader, writer:
        reader.setblocking(False)
        process = Mock()
        process.poll.return_value = None
        stream = camera.WristStream(reader, process)
        for age, expected in (
            (205_000_000, (stamp - 205_000_000, [], None)),
            (100_000_000, (stamp - 100_000_000, [], 35.0)),
            (0, (stamp, [], 35.0)),
            (0, (stamp, [], None)),
        ):
            writer.send(json.dumps([stamp - age, [], 35.0]).encode())
            assert stream.drain() == [expected]
        assert stream.stamp == stamp
        for height in (None, 60.0):
            writer.send(json.dumps([stamp, [], height]).encode())
        assert stream.drain() == [(stamp, [], None), (stamp, [], None)]
        process.poll.return_value = 1
        with pytest.raises(RuntimeError, match="exited"):
            stream.drain()
