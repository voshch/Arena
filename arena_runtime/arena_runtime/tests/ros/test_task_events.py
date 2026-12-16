from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Callable

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_runtime_msgs.msg")

TIMEOUT = 60.0


async def _until(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.02)


class _Watch:
    """What an env published on task_events, state/episode and state/queue."""

    def __init__(self, env: object, rig: object) -> None:
        import arena_runtime_msgs.msg
        import rclpy.qos

        qos = rclpy.qos.QoSProfile(depth=50, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
        namespace = env.get_fully_qualified_name()
        self.events: list[arena_runtime_msgs.msg.TaskEvent] = []
        self.episodes: list[arena_runtime_msgs.msg.EpisodeRecord] = []
        self.queue: list[arena_runtime_msgs.msg.EpisodeRecord] = []
        rig.probe.create_subscription(arena_runtime_msgs.msg.TaskEvent, f"{namespace}/task_events", self.events.append, qos)
        rig.probe.create_subscription(arena_runtime_msgs.msg.EpisodeRecord, f"{namespace}/state/episode", self.episodes.append, qos)
        rig.probe.create_subscription(arena_runtime_msgs.msg.EpisodeRecord, f"{namespace}/state/queue", self.queue.append, qos)

    @property
    def finished(self) -> bool:
        return bool(self.episodes) and self.episodes[-1].outcome_state > self.episodes[-1].RUNNING


@contextlib.asynccontextmanager
async def _env(fake_task_layer: object, *, robot: bool = False) -> AsyncIterator[tuple[object, object, object, _Watch]]:
    from arena_runtime.testing.env_host import episode_on_dummy, spawn_robot

    async with episode_on_dummy({"robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, rig):
        manager = await spawn_robot(env, rig, "jackal", "jackal_0") if robot else None
        yield env, rig, manager, _Watch(env, rig)


@contextlib.asynccontextmanager
async def _held_episode(fake_task_layer: object, env: object) -> AsyncIterator[asyncio.Task]:
    task = fake_task_layer.task
    task.finished = False
    before = len(task.ticks)
    episode = asyncio.create_task(env._run_episode())
    await _until(lambda: len(task.ticks) > before, "the episode running")
    await env.hold("task events")
    await asyncio.sleep(0.3)
    try:
        yield episode
    finally:
        await env.release("task events")
        task.finished = True
        await asyncio.wait_for(episode, TIMEOUT)


def _since_start(env: object, start: object) -> float:
    return (env.sim_time - start).to_seconds()


def test_events_are_stamped_with_sim_seconds_since_the_episode_start_in_report_order(fake_task_layer: object) -> None:
    from arena_rclpy_mixins.Time import Time

    from arena_runtime.env.task_layer import TaskEvent

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, rig, manager, watch):
            expected: list[float] = []
            async with _held_episode(fake_task_layer, env):
                env.task_event(TaskEvent(task="fetch", kind="assigned", robot="tiago", detail={"score": 0.5}))
                elapsed = env.sim_time
                assert await env.step_tick() is not None
                await asyncio.sleep(0.3)
                env.task_event(TaskEvent(task="fetch", kind="started", robot="tiago"))
                expected = [elapsed.to_seconds(), env.sim_time.to_seconds()]
            await _until(lambda: watch.finished, "the finished episode record")
            record = watch.episodes[-1]
            start = Time.from_msg(record.start_time).to_seconds()
            stamped = json.loads(record.tasks)
            assert [(e["task"], e["kind"], e["robot"], e["detail"]) for e in stamped] == [("fetch", "assigned", "tiago", {"score": 0.5}), ("fetch", "started", "tiago", {})]
            assert [e["t"] for e in stamped] == pytest.approx([stamp - start for stamp in expected])
            assert stamped[1]["t"] > stamped[0]["t"]

    asyncio.run(scenario())


def test_events_before_the_episode_starts_are_stamped_zero(fake_task_layer: object) -> None:
    from arena_runtime.env.task_layer import TaskEvent

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, rig, manager, watch):
            assert env.sim_time.to_seconds() > 0.0
            env.task_event(TaskEvent(task="", kind="allocated", detail={"mode": "greedy"}))
            await _until(lambda: watch.events, "the published event")
            assert watch.events[0].t == 0.0

    asyncio.run(scenario())


def test_events_are_published_with_json_detail_and_the_episode_record_carries_them(fake_task_layer: object) -> None:
    from arena_rclpy_mixins.Time import Time

    from arena_runtime.env.task_layer import TaskEvent

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, rig, manager, watch):
            async with _held_episode(fake_task_layer, env):
                published = len(watch.episodes)
                env.task_event(TaskEvent(task="fetch", kind="met", robot="tiago", detail={"phases": 3}))
                env.task_event(TaskEvent(task="wipe", kind="dropped", robot="p3at"))
                await _until(lambda: len(watch.events) == 2, "the published events")
                await asyncio.sleep(0.3)
                assert len(watch.episodes) == published
                sent = list(watch.events)
            await _until(lambda: len(watch.episodes) > published and watch.finished, "the finished episode record")
            record = watch.episodes[-1]
            elapsed = pytest.approx(sent[0].t)
            assert [(m.task, m.kind, m.robot, m.t) for m in sent] == [("fetch", "met", "tiago", elapsed), ("wipe", "dropped", "p3at", elapsed)]
            assert sent[0].t > 0.0
            assert json.loads(sent[0].detail) == {"phases": 3}
            assert json.loads(sent[1].detail) == {}
            assert Time.from_msg(record.start_time).to_seconds() > 0.0
            assert json.loads(record.tasks) == [
                {"task": "fetch", "kind": "met", "robot": "tiago", "t": sent[0].t, "detail": {"phases": 3}},
                {"task": "wipe", "kind": "dropped", "robot": "p3at", "t": sent[1].t, "detail": {}},
            ]

    asyncio.run(scenario())


def test_a_queued_record_carries_no_tasks(fake_task_layer: object) -> None:
    from arena_runtime.env.task_layer import TaskEvent

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, rig, manager, watch):
            async with _held_episode(fake_task_layer, env):
                env.task_event(TaskEvent(task="fetch", kind="met"))
            await _until(lambda: watch.finished and watch.queue and watch.queue[-1].episode_id == watch.episodes[-1].episode_id + 1, "the queued record after the episode")
            assert json.loads(watch.queue[-1].tasks) == []
            assert len(json.loads(watch.episodes[-1].tasks)) == 1

    asyncio.run(scenario())


def _activity(manager: object, phase: object, sample: object = None) -> str:
    import shapely

    from arena_runtime.env.episode_node import EpisodeNode

    manager.runner.submit([phase])
    if sample is not None:
        manager.runner.step(sample, {"kitchen": shapely.Polygon([(0, 0), (0, 4), (4, 4), (4, 0)])}, None, (None, None))
    return EpisodeNode._phase_activity(manager)


def test_an_in_place_hold_reads_as_holding_before_it_is_held(fake_task_layer: object) -> None:
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

    async def scenario() -> None:
        async with _env(fake_task_layer, robot=True) as (env, rig, manager, watch):
            assert _activity(manager, GoToPhase(hold_time=5.0)) == "holding"
            goal = Pose(Position(1.0, 2.0, 0.0), Orientation.identity())
            assert _activity(manager, GoToPhase(pose=goal, tolerance_radius=0.5, tolerance_angle=0.0, hold_time=0.0, until="robot in kitchen for 100")) == "navigating"
            arrived = Sample(t=0.0, robots={"jackal_0": (1.0, 2.0, 0.0)}, field=lambda e, f: None)
            assert _activity(manager, GoToPhase(pose=goal, tolerance_radius=0.5, tolerance_angle=0.0, hold_time=0.0, until="robot in kitchen for 100"), arrived) == "holding"

    asyncio.run(scenario())
