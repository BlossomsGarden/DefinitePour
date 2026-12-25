"""Authorize one native WiTac next-prompt transition on fresh wrist evidence."""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from liquid_gate import LiquidGate

if TYPE_CHECKING:
    from liquid_camera import WristStream
    from liquid_profile import CupProfile


_REVIEWED = {
    "client.py": "4773c13b25fb6870854b7ecca806b3d1da0e79e85e8c1a12c5a6c551bf36ec9e",
    "wire.py": "77dc9e72e56791f19efe25f08228591b0aa23ebb1c5b6be209a4de6b40e191f9",
    "core.py": "f458bf103e70b1036a51ef6a99822277d48d452c89c465c0e56835fd4adc9b02",
    "robots/s2_sharpa58.py": "afe7cde333a542627326b83c068045f1db9b8e865a8d88f1067cb4a54c83db2a",
}


def check_installed(root: Path) -> None:
    """Reject unreviewed native stage, scheduling, wire or publisher code before reset."""
    for relative, expected in _REVIEWED.items():
        path = root / "src" / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Review the changed S2 client before using liquid mode: {path}")


def guarded_upsampler(base: type) -> type:
    """Fence the gap between native step_once and the physical arm publish callback."""

    class GuardedUpsampler(base):
        def __init__(self, *, publish_fn: Any, **kwargs: Any) -> None:
            self._fence = threading.Lock()
            self._epoch = 0
            self._sample = threading.local()

            def publish_current(target: Any) -> None:
                with self._fence:
                    if getattr(self._sample, "epoch", None) == self._epoch:
                        publish_fn(target)

            super().__init__(publish_fn=publish_current, **kwargs)

        def step_once(self, now: float) -> Any:
            """Tag each interpolated target on its native producer thread."""
            with self._fence:
                self._sample.epoch = self._epoch
                return super().step_once(now)

        def reset(self) -> None:
            """Invalidate even a target already extracted by the 100 Hz worker."""
            with self._fence:
                self._epoch += 1
                super().reset()

    return GuardedUpsampler


class LiquidTransition:
    """Convert a single accepted crossing into the installed client's native n branch.

    Only the control loop calls poll. A new controller is required after quit,
    completion, teleoperation or a fault. No background thread can resume motion.
    """

    def __init__(self, stream: WristStream, profile: CupProfile, max_pour_seconds: float) -> None:
        self.stream = stream
        self.gate = LiquidGate(profile.target_mm, profile.heights_mm[-1])
        self.profile = profile
        self.max_pour_seconds = max_pour_seconds
        self.started = False
        self.requested = False
        self._accepted_ns: int | None = None
        self._generation: int | None = None
        self._started_at = 0.0
        self._fresh_at = 0.0
        self._reported_at = 0.0
        self._announced = False

    def poll(self, key: str | None, scheduler: Any, *, execute: bool, accepted: bool) -> str | None:
        """Return start once, quit, or a single n; never toggle pause or restart on a fault."""
        if key == "q":
            return "q"
        if not self._announced:
            print("[LIQUID] s starts once; automatic STOP only. q quits. Manual toggles disabled.", flush=True)
            self._announced = True
        if self.started and not scheduler.active:
            print("[LIQUID] Native pause: ending this run without automatic resume.", flush=True)
            return "q"
        if self.requested:
            return None
        previous_stamp = self.stream.stamp
        samples = self.stream.drain()
        now = time.monotonic()
        if self.stream.stamp > previous_stamp:
            self._fresh_at = now
        if not self.started:
            if execute and (key != "s" or scheduler.active):
                return None
            if not 0 <= time.time_ns() - self.stream.stamp <= 200_000_000:
                if not execute:
                    raise TimeoutError("Liquid dry-run needs a fresh wrist frame at startup")
                print("[LIQUID] No fresh camera result. Start refused.", flush=True)
                return None
            self.started = True
            self._started_at = now
            self._fresh_at = now
            return "s" if execute else None
        if now - self._fresh_at > 0.5 or now - self._started_at >= self.max_pour_seconds:
            raise TimeoutError("Liquid stream stalled or POUR exceeded its time budget; inspect before restarting")
        if not accepted or scheduler.step < 1 or scheduler.completed:
            return None
        if self._accepted_ns is None:
            self._accepted_ns = time.time_ns()
            self._generation = scheduler.generation
        if scheduler.generation != self._generation:
            raise RuntimeError("POUR generation changed without a liquid transition")
        for stamp, points, height_mm in samples:
            if stamp <= self._accepted_ns:
                continue
            fired = self.gate.observe(points, stamp, time.time_ns(), height_mm)
            if fired or now - self._reported_at >= 0.5:
                self._reported_at = now
                height = self.gate.height_mm
                reading = (
                    "invalid" if height is None else f"{height:.3f} delta_mm={height - self.profile.target_mm:+.3f}"
                )
                print(
                    f"[LIQUID] stamp_ns={stamp} target_mm={self.profile.target_mm:.3f} "
                    f"height_mm={reading} crossing={fired}",
                    flush=True,
                )
            if fired:
                self.requested = True
                return "n"
        return None
