"""DrlAdapter parks the planner while a phase holds at its goal and resumes it when the robot leaves."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_planners")

from planner_rig import PlannerRig, planner_robot

TIMEOUT = 30.0
GOAL = (6.0, 2.0)
AWAY = (1.0, 2.0)


async def _until(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def _holding_goto(tmp_path: object, *, edge: bool = True) -> AsyncIterator[PlannerRig]:
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

    from arena_runtime.env.adapters import ResetContext

    async with planner_robot(tmp_path / "planner", {"rate_hz": 10.0}, edge=edge) as rig:
        await rig.env.hold("drl hold")
        await asyncio.sleep(0.3)
        try:
            rig.manager.runner.submit([GoToPhase(pose=Pose(Position(*GOAL), Orientation.identity()), tolerance_radius=0.5, tolerance_angle=0.0, hold_time=5.0)])
            await asyncio.wait_for(rig.manager.reset(ResetContext(rng=rig.env.conf.General.RNG.stream("robot-adapter", "jackal"), start_pose=None, episode_index=0)), TIMEOUT)
            yield rig
        finally:
            await rig.env.release("drl hold")


async def _tick(rig: PlannerRig, at: tuple[float, float]) -> None:
    from arena_simulation_setup.shared.judge import Sample

    await asyncio.wait_for(rig.manager.tick(Sample(t=time.monotonic(), robots={"jackal": (at[0], at[1], 0.0)}, field=lambda e, f: None), {}), TIMEOUT)
    await asyncio.sleep(0.15)


def _count(rig: PlannerRig, name: str) -> int:
    return len([event for event, _ in rig.events if event == name])


def test_hold_parks_once_and_leaving_the_tolerance_redispatches(tmp_path: object, rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with _holding_goto(tmp_path) as rig:
            await _tick(rig, AWAY)
            await _until(lambda: _count(rig, "goal") == 1, "the first goal")
            assert _count(rig, "cancel") == 0

            for _ in range(4):
                await _tick(rig, GOAL)
            assert _count(rig, "cancel") == 1
            assert _count(rig, "goal") == 1

            for _ in range(4):
                await _tick(rig, AWAY)
            await _until(lambda: _count(rig, "goal") == 2, "the redispatched goal")
            assert _count(rig, "cancel") == 1

    asyncio.run(scenario())


def test_tick_before_the_edge_node_exists_does_nothing(tmp_path: object, rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with _holding_goto(tmp_path, edge=False) as rig:
            await _tick(rig, AWAY)
            await _until(lambda: _count(rig, "goal") == 1, "the first goal")
            for _ in range(4):
                await _tick(rig, GOAL)
            for _ in range(4):
                await _tick(rig, AWAY)
            assert _count(rig, "goal") == 1
            assert rig.events == [("goal", pytest.approx(rig.events[0][1]))]

    asyncio.run(scenario())


def test_an_input_the_planner_gave_up_on_faults_the_episode(tmp_path: object, rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime.env.stream_watch import Now

    async def scenario() -> None:
        async with _holding_goto(tmp_path) as rig:
            edge = rig.adapter._edge_node
            assert edge is not None
            assert rig.adapter.fault(Now.of(rig.env), 10.0) is None
            edge.lost_inputs = frozenset({"odom", "scan"})
            assert rig.adapter.fault(Now.of(rig.env), 10.0) == "its planner gets no odom, scan samples any more"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("manifest", "stands"),
    [
        ({"depends": {"global_plan": True}}, True),
        ({"observations": {"datasources": {"goal_pose": {"type": "geometry_msgs/PoseStamped", "params": {"topic": "goal_pose"}}}}}, True),
        ({"observations": {"datasources": {"laser_scan": {"type": "sensor_msgs/LaserScan", "params": {"topic": "scan"}}}}}, False),
    ],
)
def test_a_planner_that_needs_a_goal_stands_until_a_phase_sends_one(tmp_path: object, rclpy_context: object, fake_task_layer: object, manifest: dict, stands: bool) -> None:
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

    from arena_runtime.env.adapters import ResetContext

    async def scenario() -> None:
        async with planner_robot(tmp_path / "planner", {"rate_hz": 10.0, **manifest}) as rig:
            await rig.env.hold("drl hold")
            await asyncio.sleep(0.3)
            try:
                start, goal = (Pose(Position(*at), Orientation.identity()) for at in (AWAY, GOAL))
                rig.manager.runner.submit([GoToPhase(pose=start, tolerance_radius=0.5, tolerance_angle=0.0, dispatch=False), GoToPhase(pose=goal, tolerance_radius=0.5, tolerance_angle=0.0)])
                await asyncio.wait_for(rig.manager.reset(ResetContext(rng=rig.env.conf.General.RNG.stream("robot-adapter", "jackal"), start_pose=None, episode_index=0)), TIMEOUT)
                assert rig.events[-1][0] == ("cancel" if stands else "reset")
                for _ in range(2):
                    await _tick(rig, AWAY)
                await _until(lambda: _count(rig, "goal") == 1, "the goal of the second phase")
                assert [event for event, _ in rig.events if event in ("reset", "goal")][-2:] == ["reset", "goal"]
            finally:
                await rig.env.release("drl hold")

    asyncio.run(scenario())


def _plan_server(rig: PlannerRig) -> object:
    from rclpy.lifecycle import LifecycleNode

    server = LifecycleNode("planner_server", namespace=str(rig.manager.namespace))
    rig.env.executor.add_node(server)
    return server


def test_a_robot_is_ready_once_its_plan_server_is_active(tmp_path: object, rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with planner_robot(tmp_path / "planner", {"depends": {"global_plan": True}}) as rig:
            server = _plan_server(rig)
            try:
                ready = asyncio.ensure_future(rig.adapter.on_controllers_active(rig.manager))
                server.trigger_configure()
                await asyncio.sleep(1.0)
                assert not ready.done()
                server.trigger_activate()
                await asyncio.wait_for(ready, TIMEOUT)
            finally:
                rig.env.executor.remove_node(server)
                server.destroy_node()

    asyncio.run(scenario())


def test_a_plan_server_that_never_gets_active_fails_the_robot(tmp_path: object, rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with planner_robot(tmp_path / "planner", {"depends": {"global_plan": True}}, params={"task.episode.timeout.robot_ready": 2.0}) as rig:
            with pytest.raises(RuntimeError, match="planner_server of its planner 'stub' is not active after 2s"):
                await asyncio.wait_for(rig.adapter.on_controllers_active(rig.manager), TIMEOUT)

    asyncio.run(scenario())


def test_a_planner_without_a_global_plan_waits_for_no_plan_server(tmp_path: object, rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with planner_robot(tmp_path / "planner", {"rate_hz": 10.0}) as rig:
            await asyncio.wait_for(rig.adapter.on_controllers_active(rig.manager), 1.0)

    asyncio.run(scenario())
