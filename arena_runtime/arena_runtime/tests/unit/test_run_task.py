"""Mid-episode task assignment: the RunTask goals the env tracks off the robots' runners, and the SubmitTask service next to them."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable

import numpy as np
import pytest
import shapely
from arena_simulation_setup.shared.judge import Sample, WallGrid

from arena_runtime.env.robot_manager.task_runner import TaskRunner

pytest.importorskip("rclpy")
pytest.importorskip("arena_runtime_msgs.action")

NO_FAILURE = "(?!)"
pytestmark = pytest.mark.flaky(reruns=1, only_rerun=NO_FAILURE)

TIMEOUT = 60.0
ZONES: dict = {"kitchen": shapely.Polygon([(0, 0), (0, 4), (4, 4), (4, 0)])}
OK = (0, None)
FAILED = (2, "aborted")
OPEN_FLOOR = WallGrid(cells=np.zeros((400, 400), dtype=bool), origin=(0.0, 0.0), resolution=0.05)
GOTO = "{{goto: [{x}, {y}, 0.0], dispatch: false, tolerance_radius: 0.5, tolerance_angle: 0.0, hold_time: 0.0}}"
TWO_GOTOS = f"[{GOTO.format(x=1.0, y=1.0)}, {GOTO.format(x=3.0, y=3.0)}]"
ONE_GOTO = f"[{GOTO.format(x=5.0, y=5.0)}]"


def reach(manager: object, index: int, failure: tuple = OK) -> None:
    position = manager.runner.phases[index].phase.pose.position
    sample = Sample(t=0.0, robots={"r": (position.x, position.y, 0.0)}, peds={}, field=lambda e, f: None, clips={}, walls=OPEN_FLOOR)
    manager.runner.step(sample, ZONES, None, failure)


class _Goals:
    """The RunTask action client and SubmitTask service client of one env, with the feedback each goal received."""

    def __init__(self, env: object, rig: object) -> None:
        from rclpy.action import ActionClient
        from arena_runtime_msgs.action import RunTask
        from arena_runtime_msgs.srv import SubmitTask

        namespace = env.get_fully_qualified_name()
        self.client = ActionClient(rig.probe, RunTask, f"{namespace}/runtime/run_task")
        self.submit = rig.probe.create_client(SubmitTask, f"{namespace}/runtime/submit_task")
        self.feedback: dict[bytes, list[tuple[int, str]]] = {}

    async def ready(self) -> None:
        assert await asyncio.to_thread(self.client.wait_for_server, 10.0)
        assert await asyncio.to_thread(self.submit.wait_for_service, 10.0)

    async def send(self, task_yaml: str, robot: str = "r") -> object:
        from arena_runtime_msgs.action import RunTask

        from arena_runtime.testing.env_host import register_as_ros_future

        feedback: list[tuple[int, str]] = []
        goal = await asyncio.wrap_future(register_as_ros_future(self.client.send_goal_async(RunTask.Goal(robot=robot, task_yaml=task_yaml), feedback_callback=lambda message: feedback.append((message.feedback.phase_index, message.feedback.outcome)))))
        assert goal.accepted
        self.feedback[bytes(goal.goal_id.uuid)] = feedback
        return goal

    def feedback_of(self, goal: object) -> list[tuple[int, str]]:
        return self.feedback[bytes(goal.goal_id.uuid)]

    async def cancel(self, goal: object) -> None:
        from arena_runtime.testing.env_host import register_as_ros_future

        await asyncio.wrap_future(register_as_ros_future(goal.cancel_goal_async()))

    async def result(self, goal: object) -> object:
        from arena_runtime.testing.env_host import register_as_ros_future

        return await asyncio.wait_for(asyncio.wrap_future(register_as_ros_future(goal.get_result_async())), TIMEOUT)

    async def submit_task(self, robot: str, task_yaml: str) -> object:
        from arena_runtime_msgs.srv import SubmitTask

        from arena_runtime.testing.env_host import register_as_ros_future

        return await asyncio.wait_for(asyncio.wrap_future(register_as_ros_future(self.submit.call_async(SubmitTask.Request(robot=robot, task_yaml=task_yaml)))), TIMEOUT)


async def until(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def _env(*, robot: bool = True) -> AsyncIterator[tuple[object, object, object, _Goals]]:
    from arena_runtime.testing.env_host import episode_on_dummy, spawn_robot

    async with episode_on_dummy({"robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, rig):
        manager = await spawn_robot(env, rig, "jackal", "r") if robot else None
        goals = _Goals(env, rig)
        await goals.ready()
        yield env, manager, rig, goals


def test_a_goal_ends_met_when_all_its_phases_are_met_and_feedback_names_each_phase_as_it_ends(fake_task_layer: object) -> None:
    from action_msgs.msg import GoalStatus

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            goal = await goals.send(TWO_GOTOS)
            await until(lambda: len(manager.runner.phases) == 2, "the goal's phases")

            reach(manager, 0)
            await until(lambda: goals.feedback_of(goal) == [(0, "met")], "the first phase's feedback")

            reach(manager, 1)
            result = await goals.result(goal)
            assert goals.feedback_of(goal) == [(0, "met"), (1, "met")]
            assert (result.result.outcome, list(result.result.phase_indices), result.result.error_msg, result.status) == ("met", [0, 1], "", GoalStatus.STATUS_SUCCEEDED)

    asyncio.run(scenario())


def test_a_goal_with_a_failed_phase_runs_its_remaining_phases_and_ends_failed(fake_task_layer: object) -> None:
    from action_msgs.msg import GoalStatus

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            goal = await goals.send(TWO_GOTOS)
            await until(lambda: len(manager.runner.phases) == 2, "the goal's phases")

            reach(manager, 0, FAILED)
            await until(lambda: goals.feedback_of(goal) == [(0, "failed")], "the first phase's feedback")

            reach(manager, 1)
            result = await goals.result(goal)
            assert result.result.outcome == "failed"
            assert goals.feedback_of(goal) == [(0, "failed"), (1, "met")]
            assert result.status == GoalStatus.STATUS_SUCCEEDED

    asyncio.run(scenario())


def test_a_later_goal_for_the_robot_replaces_the_running_one_which_ends_dropped(fake_task_layer: object) -> None:
    from action_msgs.msg import GoalStatus

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            first = await goals.send(TWO_GOTOS)
            await until(lambda: len(manager.runner.phases) == 2, "the first goal's phases")
            second = await goals.send(ONE_GOTO)

            replaced = await goals.result(first)
            assert (replaced.status, replaced.result.outcome) == (GoalStatus.STATUS_ABORTED, "dropped")
            assert manager.runner.outcomes("dropped") == [0, 1]

            await until(lambda: len(manager.runner.phases) == 3, "the second goal's phases")
            reach(manager, 2)
            met = await goals.result(second)
            assert (list(met.result.phase_indices), met.result.outcome) == ([2], "met")

    asyncio.run(scenario())


def test_a_goal_ends_dropped_when_the_episode_resets_under_it(fake_task_layer: object) -> None:
    fake_task_layer.task.finished = True

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            goal = await goals.send(TWO_GOTOS)
            await until(lambda: len(manager.runner.phases) == 2, "the goal's phases")

            await asyncio.wait_for(env._run_episode(), TIMEOUT)
            result = await goals.result(goal)
            assert result.result.outcome == "dropped"
            assert goals.feedback_of(goal) == [(0, "dropped"), (1, "dropped")]

    asyncio.run(scenario())


def test_cancelling_a_goal_stops_the_robot_and_ends_it_dropped(fake_task_layer: object) -> None:
    from action_msgs.msg import GoalStatus

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            goal = await goals.send(TWO_GOTOS)
            await until(lambda: len(manager.runner.phases) == 2, "the goal's phases")

            await goals.cancel(goal)
            result = await goals.result(goal)
            assert (result.result.outcome, result.status) == ("dropped", GoalStatus.STATUS_CANCELED)
            assert manager.runner.outcomes("dropped") == [0, 1]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("robot", "task_yaml", "initialized", "error"),
    [
        ("ghost", TWO_GOTOS, True, "unknown robot 'ghost'"),
        ("r", "{unclosed", True, ""),
        ("r", TWO_GOTOS, False, "task generator not initialized"),
    ],
)
def test_refused_input_aborts_the_goal_with_the_reason(fake_task_layer: object, robot: str, task_yaml: str, initialized: bool, error: str) -> None:
    from action_msgs.msg import GoalStatus
    from rclpy.parameter import Parameter

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            if not initialized:
                assert env.set_parameters([Parameter("initialized", value=False)])[0].successful
            goal = await goals.send(task_yaml, robot)
            result = await goals.result(goal)
            assert result.status == GoalStatus.STATUS_ABORTED
            assert error in result.result.error_msg
            assert result.result.error_msg
            assert result.result.outcome == ""
            assert manager.runner.phases == []

    asyncio.run(scenario())


def test_the_submit_task_service_assigns_through_the_same_method_as_the_action(fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            response = await goals.submit_task("r", TWO_GOTOS)
            assert (response.success, list(response.phase_indices)) == (True, [0, 1])

            response = await goals.submit_task("r", "[]")
            assert (response.success, list(response.phase_indices)) == (True, [])
            assert manager.runner.outcomes("dropped") == [0, 1]

            response = await goals.submit_task("ghost", TWO_GOTOS)
            assert not response.success
            assert "unknown robot 'ghost'" in response.error_msg

    asyncio.run(scenario())


def _runner(*states: object) -> TaskRunner:
    return TaskRunner("r", phases=list(states))


def _state(index: int, outcome: str, *, request: int = 0, reason: str = "") -> object:
    from arena_runtime.env.robot_manager.task_runner import PhaseState

    return PhaseState(index=index, phase=None, monitor=None, outcome=outcome, reason=reason, request=request)


def test_a_loop_exit_dropping_the_rest_of_the_iteration_still_ends_the_request_met() -> None:
    assert _runner(_state(0, "met", request=1), _state(1, "met", request=1), _state(2, "dropped", request=1)).request_outcome(1) == "met"


def test_a_request_stays_open_while_a_later_loop_iteration_is_pending() -> None:
    assert _runner(_state(0, "met", request=1), _state(1, "pending", request=1)).request_outcome(1) is None


def test_phases_dropped_by_a_later_task_or_a_stop_end_the_request_dropped() -> None:
    assert _runner(_state(0, "met", request=1), _state(1, "dropped", request=1, reason="replaced"), _state(2, "pending", request=2)).request_outcome(1) == "dropped"
    assert _runner(_state(0, "dropped", request=1, reason="stopped")).request_outcome(1) == "dropped"


def test_phases_dropped_by_a_failure_policy_end_the_request_failed() -> None:
    assert _runner(_state(0, "met", request=1), _state(1, "dropped", request=1, reason="policy")).request_outcome(1) == "failed"


def test_phases_of_other_requests_do_not_count() -> None:
    assert _runner(_state(0, "failed", request=0), _state(1, "met", request=1)).request_outcome(1) == "met"


async def _settled(ticks: list, window: float = 0.5) -> int:
    count = len(ticks)
    deadline = time.monotonic() + TIMEOUT
    stable_since = time.monotonic()
    while time.monotonic() - stable_since < window:
        assert time.monotonic() < deadline, "the tick count never settled"
        await asyncio.sleep(0.05)
        if len(ticks) != count:
            count = len(ticks)
            stable_since = time.monotonic()
    return count


def test_the_task_is_ticked_only_while_the_episode_runs_and_the_reset_lock_is_free(fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with _env(robot=False) as (env, manager, rig, goals):
            ticks = fake_task_layer.task.ticks
            assert await _settled(ticks) == 0

            episode = asyncio.create_task(env._run_episode())
            await until(lambda: len(ticks) > 0, "the task being ticked")

            async with fake_task_layer.ctx.reset_lock:
                held = await _settled(ticks)
                await asyncio.sleep(0.5)
                assert len(ticks) == held
            await until(lambda: len(ticks) > held, "the task being ticked after the reset lock is free")

            fake_task_layer.task.finished = True
            await asyncio.wait_for(episode, TIMEOUT)
            assert await _settled(ticks) == len(ticks)
            ended = len(ticks)
            await asyncio.sleep(0.5)
            assert len(ticks) == ended

    asyncio.run(scenario())


def test_robots_assigned_from_outside_are_handed_to_the_next_task_tick_once(fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            ticks = fake_task_layer.task.ticks
            episode = asyncio.create_task(env._run_episode())
            await until(lambda: len(ticks) > 0, "the task being ticked")

            await goals.submit_task("r", TWO_GOTOS)
            await until(lambda: any(assigned for _, assigned in ticks), "the assignment reaching a tick")
            later = len(ticks) + 5
            await until(lambda: len(ticks) >= later, "further ticks")
            assert [assigned for _, assigned in ticks if assigned] == [{"r"}]

            goal = await goals.send("[]")
            await goals.result(goal)
            await until(lambda: len([assigned for _, assigned in ticks if assigned]) == 2, "the second assignment reaching a tick")
            later = len(ticks) + 5
            await until(lambda: len(ticks) >= later, "further ticks")
            assert [assigned for _, assigned in ticks if assigned] == [{"r"}, {"r"}]

            fake_task_layer.task.finished = True
            await asyncio.wait_for(episode, TIMEOUT)

    asyncio.run(scenario())


def test_goals_keep_advancing_on_ticks_the_task_does_not_run_on(fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            goal = await goals.send(ONE_GOTO)
            await until(lambda: len(manager.runner.phases) == 1, "the goal's phase")

            reach(manager, 0)
            assert (await goals.result(goal)).result.outcome == "met"
            assert fake_task_layer.task.ticks == []

    asyncio.run(scenario())


def test_cancelling_a_goal_through_the_action_server_stops_the_robot_and_ends_it_canceled(fake_task_layer: object) -> None:
    from action_msgs.msg import GoalStatus

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            goal = await goals.send(TWO_GOTOS)
            await until(lambda: len(manager.runner.phases) == 2, "the goal's phases")

            await goals.cancel(goal)
            result = await goals.result(goal)
            assert result.status == GoalStatus.STATUS_CANCELED
            assert result.result.outcome == "dropped"
            assert manager.runner.outcomes("dropped") == [0, 1]

    asyncio.run(scenario())


def test_a_cancel_arriving_while_the_assign_waits_is_honored_once_it_returns(fake_task_layer: object) -> None:
    from action_msgs.msg import GoalStatus

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            async with fake_task_layer.ctx.reset_lock:
                goal = await goals.send(TWO_GOTOS)
                await goals.cancel(goal)
                assert manager.runner.phases == []
            result = await goals.result(goal)
            assert result.status == GoalStatus.STATUS_CANCELED
            assert manager.runner.outcomes("dropped") == [0, 1]

    asyncio.run(scenario())


def test_a_cancel_after_the_request_finished_only_resolves_the_goal(fake_task_layer: object) -> None:
    from action_msgs.msg import GoalStatus

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            goal = await goals.send(ONE_GOTO)
            await until(lambda: len(manager.runner.phases) == 1, "the goal's phase")

            await env.hold("run task cancel test")
            try:
                await asyncio.sleep(0.3)
                reach(manager, 0)
                await goals.cancel(goal)
                result = await goals.result(goal)
            finally:
                await env.release("run task cancel test")
            assert result.status == GoalStatus.STATUS_CANCELED
            assert result.result.outcome == "met"
            assert manager.runner.outcomes("dropped") == []

    asyncio.run(scenario())


def test_a_goal_replaced_by_a_later_one_aborts_and_the_later_one_succeeds_when_met(fake_task_layer: object) -> None:
    from action_msgs.msg import GoalStatus

    async def scenario() -> None:
        async with _env() as (env, manager, rig, goals):
            first = await goals.send(TWO_GOTOS)
            await until(lambda: len(manager.runner.phases) == 2, "the first goal's phases")
            second = await goals.send(ONE_GOTO)

            replaced = await goals.result(first)
            assert (replaced.status, replaced.result.outcome) == (GoalStatus.STATUS_ABORTED, "dropped")

            await until(lambda: len(manager.runner.phases) == 3, "the second goal's phases")
            reach(manager, 2)
            met = await goals.result(second)
            assert (met.status, met.result.outcome) == (GoalStatus.STATUS_SUCCEEDED, "met")

    asyncio.run(scenario())
