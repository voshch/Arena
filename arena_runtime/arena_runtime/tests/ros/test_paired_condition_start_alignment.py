from __future__ import annotations

import asyncio
import contextlib
import math
import uuid
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("tf2_ros")
pytest.importorskip("arena_humansim")
pytest.importorskip("arena_humansim_msgs.msg")

import tf2_ros
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.params import MODE_SUBSYSTEM
from arena_humansim_msgs.srv import RemoveAgents
from arena_rclpy_mixins.Async import AsyncNode
from arena_rclpy_mixins.ServiceNamespace import ServiceNamespace
from arena_rclpy_mixins.shared import Namespace
from arena_runtime.acoustics.noop import NoopAcousticsSimulator
from arena_runtime.env.constants.rng import EpisodeRng
from arena_runtime.env.realizer import Realizer
from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator
from arena_runtime.shared import DynamicObstacle, Pose, Position
from arena_runtime.sim.dummy_simulator import DummySimulator
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock

_TEST_SEED = 42
_ENGINE_DT_S = 0.05
_NS_PER_S = 1_000_000_000
_DT_NS = round(_ENGINE_DT_S * _NS_PER_S)
_PRE_START_TICKS = 10
_ZERO_TOL_M = 0.0


class _HarnessNode(ServiceNamespace, AsyncNode):
    def __init__(self, name: str, namespace: str, seed: int) -> None:
        super().__init__(name, namespace=namespace)
        self.tf_buffer = tf2_ros.Buffer()
        rng = EpisodeRng()
        rng.reseed(seed)
        self.conf = SimpleNamespace(General=SimpleNamespace(RNG=rng))
        self.failures: list[tuple[str, bool]] = []

    def fail_episode(self, reason: str, *, fatal: bool = False) -> None:
        self.failures.append((reason, fatal))


def _sample_obstacles() -> list[DynamicObstacle]:
    ped1 = DynamicObstacle(
        name="ped_1",
        model="arenian",
        pose=Pose(Position(x=0.0, y=0.0)),
        velocity=1.2,
        waypoints=[Position(x=0.0, y=0.0), Position(x=10.0, y=0.0)],
    )
    ped1.sim_path = "ped_1"
    ped2 = DynamicObstacle(
        name="ped_2",
        model="arenian",
        pose=Pose(Position(x=2.0, y=1.0)),
        velocity=0.8,
        waypoints=[Position(x=2.0, y=1.0), Position(x=2.0, y=10.0)],
    )
    ped2.sim_path = "ped_2"
    return [ped1, ped2]


def _agent_positions(mgr: AgentManager) -> dict[str, tuple[float, float]]:
    positions: dict[str, tuple[float, float]] = {}
    for idx, aid in enumerate(mgr._pool.agent_ids[: mgr._pool.n]):
        agent = mgr._agents.get(int(aid))
        if agent is not None:
            key = agent.params.name or str(aid)
            positions[key] = (float(mgr._pool.pos[idx, 0]), float(mgr._pool.pos[idx, 1]))
    return positions


async def _spawn_and_maybe_tick(robots_visible: bool, seed: int, pre_start_ticks: int) -> tuple[int, dict[str, tuple[float, float]]]:
    suffix = f"p_{uuid.uuid4().hex[:8]}"
    ns = Namespace(f"/test/{suffix}")
    node = _HarnessNode(f"paired_node_{suffix}", str(ns), seed)
    mgr = AgentManager(
        namespace=node.get_fully_qualified_name(),
        parameter_overrides=[
            Parameter("mode", value=MODE_SUBSYSTEM),
            Parameter("publish_markers", value=0),
            Parameter("use_sim_time", value=False),
        ],
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(mgr)

    async def spin_mgr() -> None:
        while True:
            executor.spin_once(timeout_sec=0.01)
            await asyncio.sleep(0.005)

    spin_task = asyncio.create_task(spin_mgr())
    try:
        realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix=""))
        sim = DummySimulator(node=node, namespace=ns, realizer=realizer)
        acoustics = NoopAcousticsSimulator(node=node, namespace=ns)
        human = ArenaHumanSimulator(
            node=node,
            namespace=ns,
            simulator=sim,
            realizer=realizer,
            acoustics=acoustics,
            robots_visible=robots_visible,
        )
        await human.setup()
        await human.pause()

        # Episode 0 reset sequence: unuse_obstacles -> _remove_pedestrians_impl -> spawn_dynamic_obstacles
        await human.unuse_obstacles()
        engine_seed = int(mgr.get_parameter("seed").value)
        await human.spawn_dynamic_obstacles(_sample_obstacles())

        for tick in range(pre_start_ticks):
            msg = Clock()
            ns_total = 10 * _NS_PER_S + tick * _DT_NS
            msg.clock.sec, msg.clock.nanosec = divmod(ns_total, _NS_PER_S)
            mgr._subsystem_timer_callback(msg)

        return engine_seed, _agent_positions(mgr)
    finally:
        spin_task.cancel()
        await asyncio.gather(spin_task, return_exceptions=True)
        mgr.destroy_node()
        node.destroy_node()


def test_paired_condition_seed_and_spawn_positions_match_before_clock() -> None:
    seed_vis, pos_vis = asyncio.run(_spawn_and_maybe_tick(True, _TEST_SEED, pre_start_ticks=0))
    seed_bli, pos_bli = asyncio.run(_spawn_and_maybe_tick(False, _TEST_SEED, pre_start_ticks=0))
    assert seed_vis == seed_bli
    assert pos_vis.keys() == pos_bli.keys()
    max_dp = max(math.hypot(pos_vis[k][0] - pos_bli[k][0], pos_vis[k][1] - pos_bli[k][1]) for k in pos_vis)
    assert max_dp == _ZERO_TOL_M


def test_paired_condition_matches_at_start_despite_asymmetric_pre_start_ticks() -> None:
    async def scenario() -> None:
        _, pos_vis = await _spawn_and_maybe_tick(True, _TEST_SEED, pre_start_ticks=_PRE_START_TICKS)
        _, pos_bli = await _spawn_and_maybe_tick(False, _TEST_SEED, pre_start_ticks=2)
        max_dp = max(math.hypot(pos_vis[k][0] - pos_bli[k][0], pos_vis[k][1] - pos_bli[k][1]) for k in pos_vis)
        assert max_dp == _ZERO_TOL_M, f"paired start diff was {max_dp:.3f} m"

    asyncio.run(scenario())


def test_subsequent_episode_reset_rearms_clock_hold() -> None:
    async def scenario() -> None:
        suffix = f"r_{uuid.uuid4().hex[:8]}"
        ns = Namespace(f"/test/{suffix}")
        node = _HarnessNode(f"rearm_node_{suffix}", str(ns), _TEST_SEED)
        mgr = AgentManager(
            namespace=node.get_fully_qualified_name(),
            parameter_overrides=[
                Parameter("mode", value=MODE_SUBSYSTEM),
                Parameter("publish_markers", value=0),
                Parameter("use_sim_time", value=False),
            ],
        )
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        executor.add_node(mgr)

        async def spin_mgr() -> None:
            while True:
                executor.spin_once(timeout_sec=0.01)
                await asyncio.sleep(0.005)

        spin_task = asyncio.create_task(spin_mgr())
        try:
            realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix=""))
            sim = DummySimulator(node=node, namespace=ns, realizer=realizer)
            acoustics = NoopAcousticsSimulator(node=node, namespace=ns)
            human = ArenaHumanSimulator(
                node=node,
                namespace=ns,
                simulator=sim,
                realizer=realizer,
                acoustics=acoustics,
                robots_visible=True,
            )
            await human.setup()

            # Episode 0: reset, unpause, advance clock so pedestrians walk
            await human.pause()
            await human.unuse_obstacles()
            await human.spawn_dynamic_obstacles(_sample_obstacles())
            await human.unpause()
            for tick in range(5):
                msg = Clock()
                ns_total = 10 * _NS_PER_S + tick * _DT_NS
                msg.clock.sec, msg.clock.nanosec = divmod(ns_total, _NS_PER_S)
                mgr._subsystem_timer_callback(msg)
            assert mgr._tick_count > 0

            # Episode 1: reset must re-arm clock hold so pre-start ticks do not move pedestrians
            await human.pause()
            await human.unuse_obstacles()
            await human.spawn_dynamic_obstacles(_sample_obstacles())
            pos_spawn = _agent_positions(mgr)
            for tick in range(_PRE_START_TICKS):
                msg = Clock()
                ns_total = 20 * _NS_PER_S + tick * _DT_NS
                msg.clock.sec, msg.clock.nanosec = divmod(ns_total, _NS_PER_S)
                mgr._subsystem_timer_callback(msg)
            pos_after = _agent_positions(mgr)
            max_drift = max(math.hypot(pos_after[k][0] - pos_spawn[k][0], pos_after[k][1] - pos_spawn[k][1]) for k in pos_spawn)
            assert max_drift == _ZERO_TOL_M, f"episode 1 drifted {max_drift:.3f} m while paused"
        finally:
            spin_task.cancel()
            await asyncio.gather(spin_task, return_exceptions=True)
            mgr.destroy_node()
            node.destroy_node()

    asyncio.run(scenario())


@contextlib.asynccontextmanager
async def _held_episode(remove_timeout: float | None = None) -> AsyncIterator[tuple[_HarnessNode, AgentManager, ArenaHumanSimulator]]:
    """A crowd spawned behind a held engine clock, optionally with a RemoveAgents reply that comes too late."""
    suffix = f"h_{uuid.uuid4().hex[:8]}"
    ns = Namespace(f"/test/{suffix}")
    node = _HarnessNode(f"held_node_{suffix}", str(ns), _TEST_SEED)
    mgr = AgentManager(
        namespace=node.get_fully_qualified_name(),
        parameter_overrides=[
            Parameter("mode", value=MODE_SUBSYSTEM),
            Parameter("publish_markers", value=0),
            Parameter("use_sim_time", value=False),
        ],
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(mgr)

    async def spin() -> None:
        while True:
            executor.spin_once(timeout_sec=0.01)
            await asyncio.sleep(0.005)

    spin_task = asyncio.create_task(spin())
    try:
        realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix=""))
        sim = DummySimulator(node=node, namespace=ns, realizer=realizer)
        acoustics = NoopAcousticsSimulator(node=node, namespace=ns)
        human = ArenaHumanSimulator(node=node, namespace=ns, simulator=sim, realizer=realizer, acoustics=acoustics, robots_visible=True)
        await human.setup()
        await human.pause()
        if remove_timeout is not None:
            human._remove_client = node.create_client_wrapper(RemoveAgents, node.service_namespace(human.SERVICE_REMOVE_AGENTS), timeout=remove_timeout)
            await human._remove_client.ensure()
        await human.unuse_obstacles()
        async with asyncio.timeout(10.0):
            while not mgr._clock_held:
                await asyncio.sleep(0.01)
        await human.spawn_dynamic_obstacles(_sample_obstacles())
        yield node, mgr, human
        await human.pause()
    finally:
        spin_task.cancel()
        await asyncio.gather(spin_task, return_exceptions=True)
        mgr.destroy_node()
        node.destroy_node()


def test_a_refused_clock_start_ends_the_episode_fatal() -> None:
    async def scenario() -> None:
        async with _held_episode() as (node, mgr, human):
            ahead = node.sim_time.to_msg()
            ahead.sec += 100
            mgr._subsystem_timer_callback(Clock(clock=ahead))
            await human.unpause()
            assert mgr._clock_held
            assert len(node.failures) == 1
            reason, fatal = node.failures[0]
            assert "pedestrian clock did not start" in reason
            assert fatal

    asyncio.run(scenario())


def test_a_lost_remove_agents_reply_still_starts_the_clock() -> None:
    async def scenario() -> None:
        async with _held_episode(remove_timeout=0.001) as (node, mgr, human):
            await human.unpause()
            assert not mgr._clock_held
            assert node.failures == []

    asyncio.run(scenario())


def test_a_clock_that_already_runs_does_not_fail_the_episode() -> None:
    async def scenario() -> None:
        async with _held_episode() as (node, mgr, human):
            mgr.set_parameters([Parameter("start_on_request", value=False)])
            assert not mgr._clock_held
            await human.unpause()
            assert node.failures == []

    asyncio.run(scenario())
