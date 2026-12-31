"""The runtime's readiness over a physics simulator and a renderer."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("arena_runtime.arena_runtime_node")

from rcl_interfaces.msg import Log  # noqa: E402

from arena_runtime.arena_runtime_node import _LifecycleLiveness  # noqa: E402
from arena_runtime.sim.dummy_simulator import DummyHost  # noqa: E402
from arena_runtime.testing.env_host import NodeLog, arena_on_dummy  # noqa: E402


class _LateRenderer(DummyHost):
    """A renderer whose services are reachable only once `up` is set."""

    slow_start = "It fills its caches."

    def __init__(self) -> None:
        super().__init__()
        self.up = asyncio.Event()

    async def ensure_ready(self) -> None:
        await self.up.wait()


class _Steps:
    """A clock that moves on by a fixed step each time it is read."""

    def __init__(self, step: float) -> None:
        self._step = step
        self._now = 0.0

    def __call__(self) -> float:
        self._now += self._step
        return self._now


def test_the_runtime_is_ready_only_once_its_renderer_is_reachable() -> None:
    async def main() -> tuple[bool, bool]:
        async with arena_on_dummy(on_taken=pytest.skip) as rig:
            renderer = _LateRenderer()
            ready = asyncio.ensure_future(_LifecycleLiveness(rig.arena, DummyHost(), renderer).ensure_ready())
            await asyncio.sleep(0.2)
            early = ready.done()
            renderer.up.set()
            await asyncio.wait_for(ready, 5.0)
            return early, ready.done()

    assert asyncio.run(main()) == (False, True)


def test_a_renderer_that_never_comes_is_named_while_waiting_and_ends_the_wait_at_its_limit() -> None:
    async def main() -> list[str]:
        async with arena_on_dummy(on_taken=pytest.skip) as rig:
            log = NodeLog(rig.probe, rig.arena)
            with pytest.raises(RuntimeError, match="the renderer did not offer its services within 100 s"):
                await _LifecycleLiveness(rig.arena, DummyHost(), _LateRenderer(), render_limit=100.0, render_notice=0.01, clock=_Steps(10.0)).ensure_ready()
            await log.settle()
            return [line for line in log.lines(Log.WARN) if line.startswith("waiting for the renderer")]

    assert asyncio.run(main()) == [f"waiting for the renderer, {seconds} s so far. It fills its caches." for seconds in (20, 40, 60, 80, 100)]
