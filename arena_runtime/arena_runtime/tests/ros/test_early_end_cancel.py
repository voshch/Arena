from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable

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
    """A ReachPose action server whose goals run until they are cancelled, logging goal arrivals and cancels in order."""

    def __init__(self, probe: object, manager: object, events: list[str]) -> None:
        self._events = events
        self._ends: dict[bytes, rclpy.task.Future] = {}
        self._server = rclpy.action.ActionServer(probe, ReachPose, endpoint(str(manager.namespace), TaskKind.REACH_POSE), self._execute, goal_callback=self._accept, cancel_callback=self._cancel, callback_group=ReentrantCallbackGroup())

    def _accept(self, goal: object) -> rclpy.action.GoalResponse:
        self._events.append("dispatch")
        return rclpy.action.GoalResponse.ACCEPT

    def _cancel(self, handle: object) -> rclpy.action.CancelResponse:
        self._events.append("cancel")
        self._ends[bytes(handle.goal_id.uuid)].set_result(None)
        return rclpy.action.CancelResponse.ACCEPT

    async def _execute(self, handle: object) -> ReachPose.Result:
        end = rclpy.task.Future()
        self._ends[bytes(handle.goal_id.uuid)] = end
        await end
        handle.canceled()
        return ReachPose.Result(status=ReachPose.Result.STATUS_CANCELED, reason="cancelled")


@contextlib.asynccontextmanager
async def _held_robot(fake_task_layer: FakeTaskLayer, events: list[str]) -> AsyncIterator[tuple[object, object]]:
    overrides = {"robot.mobile_adapter": "none", "robot.arm_adapter": "scripted"}
    async with episode_on_dummy(overrides, on_taken=pytest.skip) as (env, rig):
        manager = await spawn_robot(env, rig, ROBOT, ROBOT)
        manager.bind_abort(lambda reason: events.append("abort"))
        _ReachServer(rig.probe, manager, events)
        await env.hold("early end cancel")
        try:
            await asyncio.sleep(0.3)
            yield env, manager
        finally:
            await env.release("early end cancel")


def _reach(**kwargs: object) -> ReachPhase:
    return ReachPhase(target=Pose.parse([0.4, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]), **kwargs)


def _run(fake_task_layer: FakeTaskLayer, phases: list, *positions: tuple[float, float, float]) -> tuple[list[str], Callable[[], object]]:
    events: list[str] = []
    outcome: list[object] = []

    async def episode() -> None:
        async with _held_robot(fake_task_layer, events) as (env, manager):
            manager.runner.submit(phases)
            await asyncio.wait_for(manager.reset(ResetContext(rng=env.conf.General.RNG.stream("robot-adapter", ROBOT), start_pose=None, episode_index=0)), TIMEOUT)
            for t, position in enumerate(positions):
                await asyncio.wait_for(manager.tick(Sample(t=float(t), robots={ROBOT: position}), HALL), TIMEOUT)
            outcome.append(manager.runner)

    asyncio.run(episode())
    return events, lambda: outcome[0]


def test_a_loop_exit_cancels_the_running_reach_before_the_next_phase_dispatches(fake_task_layer: FakeTaskLayer) -> None:
    events, runner = _run(fake_task_layer, [LoopPhase(phases=[_reach(), _reach()], until="robot in hall"), _reach()], OUTSIDE, INSIDE)
    assert events == ["dispatch", "cancel", "dispatch"]
    assert runner().phases[0].outcome == "dropped"


def test_an_episode_abort_cancels_the_running_reach_before_the_abort_fires(fake_task_layer: FakeTaskLayer) -> None:
    guard = EpisodeCondition(op="never", p="robot in hall", on_failure="abort_episode")
    events, _ = _run(fake_task_layer, [_reach(conditions=[guard]), _reach()], OUTSIDE, INSIDE)
    assert events == ["dispatch", "cancel", "abort"]


def test_a_reach_met_by_stop_stays_met_when_its_cancel_reports_canceled(fake_task_layer: FakeTaskLayer) -> None:
    events, runner = _run(fake_task_layer, [_reach(stop="robot in hall"), _reach()], OUTSIDE, INSIDE)
    assert events == ["dispatch", "cancel", "dispatch"]
    assert runner().phases[0].outcome == "met"
    assert runner().phases[0].reason == ""
