from __future__ import annotations

import asyncio
import time
import typing
import uuid

import pytest

pytest.importorskip("arena_runtime.sim.gazebo_simulator.gazebo_simulator")
world_stats_pb2 = pytest.importorskip("gz.msgs10.world_stats_pb2")
gz_transport = pytest.importorskip("gz.transport13")
ros_gz_interfaces = pytest.importorskip("ros_gz_interfaces.srv")

from arena_bringup.constants import SimSimulator  # noqa: E402
from arena_rclpy_mixins import ArenaMixinNode  # noqa: E402
from arena_rclpy_mixins.spin import create_executor  # noqa: E402
from arena_rclpy_mixins.Time import Time  # noqa: E402
from arena_runtime.sim import LifecycleRegistry  # noqa: E402
from arena_runtime.sim.gazebo_simulator.gazebo_simulator import GazeboHost  # noqa: E402

STATS_TOPIC = "/world/default/stats"
DISCOVERY_TIMEOUT = 20.0


@pytest.fixture(autouse=True)
def own_gz_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GZ_PARTITION", f"step_batches_{uuid.uuid4().hex}")


def _stats(*, paused: bool, sim: float) -> world_stats_pb2.WorldStatistics:
    msg = world_stats_pb2.WorldStatistics(paused=paused)
    msg.sim_time.sec = int(sim)
    msg.sim_time.nsec = round((sim - int(sim)) * 1e9)
    return msg


class _Gz:
    """The simulator side: world statistics on the gz topic and the ControlWorld service."""

    def __init__(self, node: ArenaMixinNode, *, sim: float, paused: bool, pauses_at: float = float("inf"), ticking: bool = True) -> None:
        self.sim = sim
        self.paused = paused
        self.pauses_at = pauses_at
        self.ticking = ticking
        self.unpauses = 0
        self._publisher = gz_transport.Node().advertise(STATS_TOPIC, world_stats_pb2.WorldStatistics)
        node.create_service(ros_gz_interfaces.ControlWorld, "/world/default/control", self._control)

    def _control(self, request: ros_gz_interfaces.ControlWorld.Request, response: ros_gz_interfaces.ControlWorld.Response) -> ros_gz_interfaces.ControlWorld.Response:
        self.paused = request.world_control.pause
        self.unpauses += not request.world_control.pause
        response.success = True
        return response

    def publish(self) -> None:
        if self.ticking and not self.paused:
            self.sim += 0.2
            if self.sim >= self.pauses_at:
                self.paused, self.pauses_at = True, float("inf")
        self._publisher.publish(_stats(paused=self.paused, sim=self.sim))

    async def publish_for(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.publish()
            await asyncio.sleep(0.01)

    async def finish_batch(self, at: float) -> None:
        await asyncio.sleep(0.3)
        self.paused, self.sim = False, at - 0.01
        await asyncio.sleep(0.3)
        self.paused, self.sim = True, at


async def _on_gz(body: typing.Callable[[GazeboHost, _Gz], typing.Awaitable[None]], **world: typing.Any) -> None:
    executor = create_executor()
    node = ArenaMixinNode(f"gazebo_batches_{uuid.uuid4().hex[:8]}")
    executor.add_node(node)
    spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
    try:
        gz = _Gz(node, **world)
        host = await LifecycleRegistry.get(SimSimulator.GAZEBO, node=node)
        assert isinstance(host, GazeboHost)
        await body(host, gz)
    finally:
        executor.shutdown()
        await spin
        node.destroy_node()


async def _wait_for_batch(host: GazeboHost, gz: _Gz) -> float:
    publishing = asyncio.ensure_future(gz.publish_for(30.0))
    finishing = asyncio.ensure_future(gz.finish_batch(2.0))
    start = time.monotonic()
    try:
        await asyncio.wait_for(host._await_batches_done(Time.from_float(1.98)), 20.0)
        return time.monotonic() - start
    finally:
        publishing.cancel()
        await finishing


def _waits_for_the_batch(*, paused_before: bool) -> None:
    async def body(host: GazeboHost, gz: _Gz) -> None:
        elapsed = await _wait_for_batch(host, gz)
        assert 0.6 <= elapsed < 5.0

    asyncio.run(_on_gz(body, sim=1.0, paused=paused_before, ticking=False))


def test_waits_until_gz_paused_past_the_target_after_its_batch():
    _waits_for_the_batch(paused_before=False)


def test_a_paused_report_from_before_the_target_does_not_count():
    _waits_for_the_batch(paused_before=True)


async def _free_run(host: GazeboHost, gz: _Gz, *, later_control: bool) -> None:
    assert await host.pause()
    if later_control:
        assert await host.pause()
    gz.paused = False
    guard = asyncio.ensure_future(host._keep_free_running(1))
    await gz.publish_for(1.5)
    assert guard.done()
    await guard


def test_a_world_that_pauses_itself_after_an_unpause_runs_again():
    async def body(host: GazeboHost, gz: _Gz) -> None:
        await _free_run(host, gz, later_control=False)
        assert not gz.paused
        assert gz.sim > 1.0
        assert gz.unpauses == 1

    asyncio.run(_on_gz(body, sim=0.0, paused=False, pauses_at=1.0))


def test_a_world_paused_by_a_later_control_stays_paused():
    async def body(host: GazeboHost, gz: _Gz) -> None:
        await _free_run(host, gz, later_control=True)
        assert gz.paused
        assert gz.unpauses == 0

    asyncio.run(_on_gz(body, sim=0.0, paused=False, pauses_at=1.0))
