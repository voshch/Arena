from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest
import shapely

try:
    import rclpy.action
    import rclpy.task
    from arena_robots.task_kinds import TaskKind, endpoint
    from arena_robots_msgs.action import ReachPose
    from arena_simulation_setup.shared.conditions import EpisodeCondition
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.shared.task import LoopPhase, ReachPhase
    from arena_simulation_setup.utils.geometry import Pose
    from rclpy.callback_groups import ReentrantCallbackGroup

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.testing.env_host import FakeTaskLayer, episode_on_dummy, spawn_robot
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

ROBOT = "tiago"
HALL = {"hall": shapely.Polygon([(10, 0), (10, 4), (14, 4), (14, 0)])}
OUTSIDE = (1.0, 1.0, 0.0)
INSIDE = (12.0, 1.0, 0.0)
TIMEOUT = 30.0


class _ReachServer:
    """A ReachPose action server whose goals run until they are cancelled, logging goal arrivals and cancels in order, `answers` holding a cancel back while unset."""

    def __init__(self, probe: object, manager: object, events: list[str]) -> None:
        self._events = events
        self.answers = threading.Event()
        self.answers.set()
        self._ends: dict[bytes, rclpy.task.Future] = {}
        self._server = rclpy.action.ActionServer(probe, ReachPose, endpoint(str(manager.namespace), TaskKind.REACH_POSE), self._execute, goal_callback=self._accept, cancel_callback=self._cancel, callback_group=ReentrantCallbackGroup())

    def _accept(self, goal: object) -> rclpy.action.GoalResponse:
        self._events.append("dispatch")
        return rclpy.action.GoalResponse.ACCEPT

    def _cancel(self, handle: object) -> rclpy.action.CancelResponse:
        self._events.append("cancel")
        self.answers.wait(TIMEOUT)
        self._ends[bytes(handle.goal_id.uuid)].set_result(None)
        return rclpy.action.CancelResponse.ACCEPT

    async def _execute(self, handle: object) -> ReachPose.Result:
        end = rclpy.task.Future()
        self._ends[bytes(handle.goal_id.uuid)] = end
        await end
        handle.canceled()
        return ReachPose.Result(status=ReachPose.Result.STATUS_CANCELED, reason="cancelled")


@contextlib.asynccontextmanager
async def _held_robot(fake_task_layer: FakeTaskLayer, events: list[str]) -> AsyncIterator[tuple[object, object, _ReachServer]]:
    overrides = {"robot.mobile_adapter": "none", "robot.arm_adapter": "scripted"}
    async with episode_on_dummy(overrides, on_taken=pytest.skip) as (env, rig):
        manager = await spawn_robot(env, rig, ROBOT, ROBOT)
        manager.bind_abort(lambda reason: events.append("abort"))
        server = _ReachServer(rig.probe, manager, events)
        await env.hold("early end cancel")
        try:
            await asyncio.sleep(0.3)
            yield env, manager, server
        finally:
            await env.release("early end cancel")


async def _sent(manager: object) -> None:
    while manager.goal_in_flight:
        await asyncio.sleep(0.05)


def _reach(**kwargs: object) -> ReachPhase:
    return ReachPhase(target=Pose.parse([0.4, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]), **kwargs)


def _run(fake_task_layer: FakeTaskLayer, phases: list, *positions: tuple[float, float, float]) -> tuple[list[str], Callable[[], object]]:
    events: list[str] = []
    outcome: list[object] = []
    episode_events: list[str] = []

    async def episode() -> None:
        async with _held_robot(fake_task_layer, events) as (env, manager, _):
            manager.runner.submit(phases)
            await asyncio.wait_for(manager.reset(ResetContext(rng=env.conf.General.RNG.stream("robot-adapter", ROBOT), start_pose=None, episode_index=0)), TIMEOUT)
            for t, position in enumerate(positions):
                await asyncio.wait_for(manager.tick(Sample(t=float(t), robots={ROBOT: position}), HALL), TIMEOUT)
                await asyncio.wait_for(_sent(manager), TIMEOUT)
            outcome.append(manager.runner)
            episode_events.extend(events)

    asyncio.run(episode())
    return episode_events, lambda: outcome[0]


def test_a_loop_exit_cancels_the_running_reach_before_the_next_phase_dispatches(fake_task_layer: FakeTaskLayer) -> None:
    events, runner = _run(fake_task_layer, [LoopPhase(phases=[_reach(), _reach()], until="robot in hall"), _reach()], OUTSIDE, INSIDE)
    assert events == ["dispatch", "cancel", "dispatch"]
    assert runner().phases[0].outcome == "dropped"


def test_an_episode_abort_cancels_the_running_reach_before_the_abort_fires(fake_task_layer: FakeTaskLayer) -> None:
    guard = EpisodeCondition(op="never", p="robot in hall", on_failure="abort_episode")
    events, _ = _run(fake_task_layer, [_reach(conditions=[guard]), _reach()], OUTSIDE, INSIDE)
    assert events == ["dispatch", "cancel", "abort"]


def _abort_during(fake_task_layer: FakeTaskLayer, body: Callable[[object], Awaitable[None]]) -> list[str]:
    """Abort a running reach, await `body` with the manager while the reach's cancel is unanswered, return the events once it settled."""
    events: list[str] = []
    guard = EpisodeCondition(op="never", p="robot in hall", on_failure="abort_episode")

    async def episode() -> None:
        async with _held_robot(fake_task_layer, events) as (env, manager, server):
            manager.runner.submit([_reach(conditions=[guard])])
            await asyncio.wait_for(manager.reset(ResetContext(rng=env.conf.General.RNG.stream("robot-adapter", ROBOT), start_pose=None, episode_index=0)), TIMEOUT)
            await asyncio.wait_for(manager.tick(Sample(t=0.0, robots={ROBOT: OUTSIDE}), HALL), TIMEOUT)
            await asyncio.wait_for(_sent(manager), TIMEOUT)
            server.answers.clear()
            tick = asyncio.create_task(manager.tick(Sample(t=1.0, robots={ROBOT: INSIDE}), HALL))
            try:
                async with asyncio.timeout(TIMEOUT):
                    while not manager.runner.done:
                        await asyncio.sleep(0.01)
                await body(manager)
            finally:
                server.answers.set()
                await asyncio.wait_for(tick, TIMEOUT)
            assert await manager.is_done

    asyncio.run(episode())
    return events


def test_a_robot_is_not_done_while_its_abort_is_still_cancelling(fake_task_layer: FakeTaskLayer) -> None:
    async def body(manager: object) -> None:
        assert not await manager.is_done

    assert _abort_during(fake_task_layer, body) == ["dispatch", "cancel", "abort"]


def test_an_abort_that_settles_after_the_next_episode_began_does_not_reach_it(fake_task_layer: FakeTaskLayer) -> None:
    async def body(manager: object) -> None:
        manager.begin_episode()

    assert _abort_during(fake_task_layer, body) == ["dispatch", "cancel"]


def test_a_reach_met_by_stop_stays_met_when_its_cancel_reports_canceled(fake_task_layer: FakeTaskLayer) -> None:
    events, runner = _run(fake_task_layer, [_reach(stop="robot in hall"), _reach()], OUTSIDE, INSIDE)
    assert events == ["dispatch", "cancel", "dispatch"]
    assert runner().phases[0].outcome == "met"
    assert runner().phases[0].reason == ""


class _Launch:
    """The launch of a robot, logging whether a goal still ran when it was stopped."""

    def __init__(self, manager: object, events: list[str]) -> None:
        self._inner = manager._launch_handle
        self._manager = manager
        self._events = events

    async def shutdown(self) -> None:
        running = any(client.is_done() is False for adapter in self._manager._adapter_instances for client in adapter._clients.values())
        self._events.append("stopped under a goal" if running else "stopped")
        if self._inner is not None:
            await self._inner.shutdown()


@pytest.mark.parametrize("busy", [True, False])
def test_a_robot_that_leaves_ends_its_goals_before_its_processes_stop(fake_task_layer: FakeTaskLayer, busy: bool) -> None:
    events: list[str] = []
    waited: list[str] = []

    async def episode() -> None:
        async with _held_robot(fake_task_layer, events) as (env, manager, _):
            if busy:
                manager.runner.submit([_reach()])
                await asyncio.wait_for(manager.reset(ResetContext(rng=env.conf.General.RNG.stream("robot-adapter", ROBOT), start_pose=None, episode_index=0)), TIMEOUT)
                await asyncio.wait_for(manager.tick(Sample(t=0.0, robots={ROBOT: OUTSIDE}), HALL), TIMEOUT)
                await asyncio.wait_for(_sent(manager), TIMEOUT)
            else:
                for adapter in manager._adapter_instances:
                    ending = adapter.end_goals()
                    try:
                        ending.send(None)
                    except StopIteration:
                        continue
                    ending.close()
                    waited.append(adapter.kind)
            manager._launch_handle = _Launch(manager, events)
            env.robots_manager.managers.pop(ROBOT)
            await asyncio.wait_for(manager.destroy(), TIMEOUT)

    asyncio.run(episode())
    assert events == (["dispatch", "cancel", "stopped"] if busy else ["stopped"])
    assert not waited
