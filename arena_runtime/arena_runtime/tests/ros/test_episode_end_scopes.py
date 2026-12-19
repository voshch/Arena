from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable, Mapping

import pytest
import shapely

pytest.importorskip("rclpy")
pytest.importorskip("arena_runtime_msgs.msg")

TIMEOUT = 60.0
KITCHEN = {"kitchen": shapely.Polygon([(0, 0), (0, 4), (4, 4), (4, 0)])}


async def _until(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def _running_episode(fake_task_layer: object, overrides: Mapping[str, object] | None = None, *, robot: bool = False) -> AsyncIterator[tuple[object, object, asyncio.Task]]:
    from arena_runtime.testing.env_host import episode_on_dummy, spawn_robot

    async with episode_on_dummy({"robot.mobile_adapter": "none", **(overrides or {})}, on_taken=pytest.skip) as (env, rig):
        manager = await spawn_robot(env, rig, "jackal", "jackal_0") if robot else None
        before = len(fake_task_layer.task.ticks)
        episode = asyncio.create_task(env._run_episode())
        try:
            await _until(lambda: len(fake_task_layer.task.ticks) > before, "the episode running")
            yield env, manager, episode
        finally:
            fake_task_layer.task.finished = True
            if not episode.done():
                await asyncio.wait_for(episode, TIMEOUT)


def _judged_outside_the_kitchen(manager: object) -> None:
    from arena_simulation_setup.shared.conditions import EpisodeCondition
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

    manager.set_episode_conditions([EpisodeCondition(op="eventually", p="robot in kitchen")])
    manager.runner.submit([GoToPhase(pose=Pose(Position(12.0, 1.0), Orientation.identity()), tolerance_radius=0.5, tolerance_angle=0.0, hold_time=0.0)])
    manager.runner.step(Sample(t=0.0, robots={"jackal_0": (12.0, 3.0, 0.0)}, field=lambda e, f: None), KITCHEN, None, (0, None))


def test_fail_episode_judges_open_scopes_and_publishes_the_snapshot_at_once(rclpy_context: object, fake_task_layer: object) -> None:
    import arena_runtime_msgs.action
    import arena_runtime_msgs.msg

    async def scenario() -> None:
        async with _running_episode(fake_task_layer, robot=True) as (env, manager, episode):
            received: list[arena_runtime_msgs.msg.SemanticSnapshot] = []
            env.create_subscription(arena_runtime_msgs.msg.SemanticSnapshot, f"{env.get_fully_qualified_name()}/state/semantics", received.append, 10)
            await env.hold("episode end scopes")
            try:
                await asyncio.sleep(0.3)
                _judged_outside_the_kitchen(manager)
                received.clear()

                env.fail_episode("no progress")
                env.fail_episode("again")

                assert manager.runner.violated == ["e0"]
                await _until(lambda: received, "the snapshot published by fail_episode")
                robots = [e for e in received[0].entities if e.kind == "robot"]
                assert [e.entity.rsplit("/", 1)[-1] for e in robots] == ["jackal_0"]
                assert dict(zip(robots[0].discrete_names, robots[0].discrete_values, strict=True)) == {"phase": "0", "met": "", "failed": "", "dropped": "", "violated": "e0", "holding": ""}
            finally:
                await env.release("episode end scopes")
            result = await asyncio.wait_for(episode, TIMEOUT)
            assert (result.state, result.info) == (arena_runtime_msgs.action.RunEpisode.Result.FAILED, "no progress")
            assert manager.runner.violated == ["e0"]

    asyncio.run(scenario())


def test_a_forced_reset_ends_the_episode_without_a_reason(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime_msgs.action import RunEpisode

    async def scenario() -> None:
        async with _running_episode(fake_task_layer) as (env, manager, episode):
            env.force_reset()
            result = await asyncio.wait_for(episode, TIMEOUT)
            assert result.state == RunEpisode.Result.SUCCESS

    asyncio.run(scenario())


def test_the_timeout_ends_the_episode_as_aborted(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime_msgs.action import RunEpisode

    async def scenario() -> None:
        async with _running_episode(fake_task_layer, {"task.episode.timeout": 1.0}) as (env, manager, episode):
            result = await asyncio.wait_for(episode, TIMEOUT)
            assert (result.state, result.info) == (RunEpisode.Result.FAILED, "timeout")

    asyncio.run(scenario())


def test_otherwise_the_bound_modes_decide(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime_msgs.action import RunEpisode

    async def scenario() -> None:
        async with _running_episode(fake_task_layer) as (env, manager, episode):
            await asyncio.sleep(1.5)
            assert not episode.done()
            fake_task_layer.task.finished = True
            result = await asyncio.wait_for(episode, TIMEOUT)
            assert result.state == RunEpisode.Result.SUCCESS

    asyncio.run(scenario())


def test_fatal_fail_episode_resolves_the_outcome_as_fatal(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime_msgs.action import RunEpisode

    reason = "node /env_0/jackal_0/controller_server stopped answering"

    async def scenario() -> None:
        async with _running_episode(fake_task_layer) as (env, manager, episode):
            env.fail_episode(reason, fatal=True)
            result = await asyncio.wait_for(episode, TIMEOUT)
            assert (result.state, result.info) == (RunEpisode.Result.FATAL, reason)

    asyncio.run(scenario())


def test_fatal_fail_episode_between_episodes_leaves_the_task_alone(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime.testing.env_host import NodeLog, episode_on_dummy

    async def scenario() -> None:
        async with episode_on_dummy(on_taken=pytest.skip) as (env, rig):
            log = NodeLog(rig.probe, env)
            env.fail_episode("node /env_0/jackal_0/controller_server stopped answering", fatal=True)
            await log.settle()
            assert not [line for line in log.lines() if "faulting episode" in line]

    asyncio.run(scenario())
