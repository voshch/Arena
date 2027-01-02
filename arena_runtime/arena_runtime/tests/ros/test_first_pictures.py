"""The wait for the pictures a renderer draws of what a reset spawned."""

from __future__ import annotations

import asyncio
import contextlib
import typing
from collections.abc import AsyncIterator

import pytest

pytest.importorskip("rclpy")

from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.spin import create_executor
from arena_rclpy_mixins.Time import Time
from arena_runtime_msgs.msg import LockstepChannel
from sensor_msgs.msg import LaserScan

from arena_runtime.sim.render import first_pictures
from arena_runtime.testing.env_host import stop_executor

_TICK = 0.02


class _HeldSim:
    """A held clock that moves by one tick per step, and a lidar that sends a scan of each time it is told to draw."""

    def __init__(self, node: ArenaMixinNode, topic: str) -> None:
        self._node = node
        self._scans = node.create_publisher(LaserScan, topic, 10)
        self.steps = 0
        self.draws = True
        self.refusals = 0

    def draw(self, at: Time) -> None:
        scan = LaserScan()
        scan.header.stamp = at.to_msg()
        self._scans.publish(scan)

    async def step(self, timeout: float) -> bool:
        del timeout
        if self.refusals:
            self.refusals -= 1
            return False
        self.steps += 1
        self._node.note_sim_time(self._node.sim_time + Time.from_float(_TICK))
        if self.draws:
            self.draw(self._node.sim_time)
        return True


@contextlib.asynccontextmanager
async def _held(name: str) -> AsyncIterator[tuple[ArenaMixinNode, _HeldSim, LockstepChannel]]:
    executor = create_executor()
    node = ArenaMixinNode(name, namespace=f"/{name}")
    node.event_loop = asyncio.get_running_loop()
    executor.add_node(node)
    spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
    node.note_sim_time(Time.from_float(5.0))
    topic = f"/{name}/lidar"
    try:
        yield node, _HeldSim(node, topic), LockstepChannel(name="render", topic=topic, type="sensor_msgs/msg/LaserScan", period_s=0.1, hard=True)
    finally:
        await stop_executor(executor, spin)


def _run(body: typing.Callable[[], typing.Coroutine[typing.Any, typing.Any, None]]) -> None:
    async def limited() -> None:
        await asyncio.wait_for(body(), 60.0)

    asyncio.run(limited())


def test_a_picture_from_after_the_call_ends_the_wait_within_one_period() -> None:
    async def body() -> None:
        async with _held("picture_drawn") as (node, sim, channel):
            sim.refusals = 2
            assert await first_pictures(node, [channel], sim.step, 30.0) == set()
            assert 1 <= sim.steps <= 5

    _run(body)


def test_a_renderer_that_still_loads_is_waited_for_without_moving_the_sim_on() -> None:
    async def body() -> None:
        async with _held("picture_late") as (node, sim, channel):
            sim.draws = False
            waiting = asyncio.ensure_future(first_pictures(node, [channel], sim.step, 30.0))
            while sim.steps < 5:
                await asyncio.sleep(0.01)
            sim.draw(Time.from_float(5.0))
            await asyncio.sleep(0.3)
            assert not waiting.done() and sim.steps == 5
            sim.draw(node.sim_time)
            assert await waiting == set()
            assert sim.steps == 5

    _run(body)


def test_a_sensor_that_stays_silent_is_named_at_the_limit() -> None:
    async def body() -> None:
        async with _held("picture_silent") as (node, sim, channel):
            sim.draws = False
            assert await first_pictures(node, [channel], sim.step, 1.0) == {channel.topic}

    _run(body)
