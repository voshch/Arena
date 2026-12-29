"""Clocks a test moves, so a wait on a product limit costs no real time."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import pytest


class Clock:
    """Stands in for the `time` of the code under test, its monotonic clock moved or held by the test."""

    def __init__(self) -> None:
        self.ahead = 0.0
        self._held: float | None = None

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)

    def monotonic(self) -> float:
        return time.monotonic() + self.ahead if self._held is None else self._held

    def advance(self, seconds: float) -> None:
        if self._held is None:
            self.ahead += seconds
        else:
            self._held += seconds

    def hold(self) -> None:
        self._held = self.monotonic()

    def release(self) -> None:
        """Let a held clock run on from where it stands."""
        assert self._held is not None
        self.ahead, self._held = self._held - time.monotonic(), None

    async def run_until(self, done: Callable[[], bool], step: float, every: float = 0.05, patience: float = 60.0) -> None:
        """Advance by `step` every `every` real seconds until `done`, failing after `patience` real seconds."""
        deadline = time.monotonic() + patience
        while not done():
            assert time.monotonic() < deadline, f"not done after {patience} s"
            await asyncio.sleep(every)
            self.advance(step)


def skew_wall_time(monkeypatch: pytest.MonkeyPatch, node_class: type, clock: Clock) -> None:
    """Put `wall_time` of every `node_class` node ahead by what `clock` was advanced."""
    from arena_rclpy_mixins.Time import Time

    real = node_class.wall_time
    monkeypatch.setattr(node_class, "wall_time", property(lambda node: real.__get__(node) + Time.from_float(clock.ahead)))
