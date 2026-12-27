from __future__ import annotations

import asyncio

import pytest

try:
    from arena_robots_msgs.action import GotoPose
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Pose
    from judging_rig import FRAME, TICK_RECORDING, TickRecordingAdapter, judged_robot, reset_context, set_pose, until
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")


def _judge_only() -> GoToPhase:
    return GoToPhase(pose=Pose.parse([5.0, 0.0, 0.0]), tolerance_radius=1.0, tolerance_angle=6.3, dispatch=False)


def _dispatched() -> GoToPhase:
    return GoToPhase(pose=Pose.parse([5.0, 0.0, 0.0]), tolerance_radius=1.0, tolerance_angle=6.3)


async def _run(rig: object, phase: GoToPhase, *robot_xs: float) -> None:
    manager = rig.manager
    set_pose(manager, 0.0, 0.0)
    manager.runner.submit([phase])
    await manager.reset(reset_context())
    for t, x in enumerate(robot_xs):
        await manager.tick(Sample(t=float(t), robots={FRAME: (x, 0.0, 0.0)}), {})
        await until(lambda: not manager.goal_in_flight, "the goal to be sent")


def test_a_judge_only_goto_never_reaches_the_adapter() -> None:
    async def episode() -> None:
        async with judged_robot(adapters={"mobile": TICK_RECORDING}) as rig:
            TickRecordingAdapter.ticked.clear()
            await _run(rig, _judge_only(), 0.0, 1.0)
            await asyncio.sleep(0.3)
            assert rig.planners.goals["goto"] == []
            assert TickRecordingAdapter.ticked == []
            assert rig.manager.runner.phases[0].dispatched
            assert rig.manager.active_dispatch_phase() is None

    asyncio.run(episode())


def test_a_judge_only_goto_gives_progress_and_rviz_no_goal() -> None:
    async def episode() -> None:
        async with judged_robot() as rig:
            await _run(rig, _judge_only(), 0.0, 1.0)
            assert rig.manager.runner.active_state is not None
            assert rig.manager.goal is None

    asyncio.run(episode())


def test_a_dispatched_goto_gives_progress_and_rviz_its_pose() -> None:
    async def episode() -> None:
        async with judged_robot(adapters={"mobile": TICK_RECORDING}) as rig:
            TickRecordingAdapter.ticked.clear()
            await _run(rig, _dispatched(), 0.0, 0.0)
            assert len(TickRecordingAdapter.ticked) == 1
            goal = rig.manager.goal
            assert goal is not None
            assert (goal.position.x, goal.position.y) == (5.0, 0.0)

    asyncio.run(episode())


def test_a_judge_only_goto_is_met_by_the_judge_whatever_the_planner_reports() -> None:
    async def episode() -> None:
        async with judged_robot() as rig:
            rig.planners.answer = GotoPose.Result.STATUS_CANCELED
            manager = rig.manager
            set_pose(manager, 0.0, 0.0)
            manager.runner.submit([_dispatched()])
            await manager.reset(reset_context())
            await manager.tick(Sample(t=0.0, robots={FRAME: (0.0, 0.0, 0.0)}), {})
            await until(lambda: len(rig.planners.goals["goto"]) == 1 and rig.planners.active == 0, "the planner to cancel the goal")
            manager.begin_episode()
            manager.runner.submit([_judge_only()])
            await manager.reset(reset_context())
            for t, x in enumerate((0.0, 4.5)):
                await manager.tick(Sample(t=float(t), robots={FRAME: (x, 0.0, 0.0)}), {})
            assert manager.runner.phases[0].outcome == "met"

    asyncio.run(episode())


def test_a_judge_only_hold_is_met_after_its_time_where_the_robot_stands() -> None:
    async def episode() -> None:
        async with judged_robot(adapters={"mobile": TICK_RECORDING}) as rig:
            TickRecordingAdapter.ticked.clear()
            manager = rig.manager
            set_pose(manager, 3.0, 0.0)
            manager.runner.submit([GoToPhase(hold_time=2.0, tolerance_radius=1.0, tolerance_angle=6.3, dispatch=False)])
            await manager.reset(reset_context())
            outcomes = []
            for t in range(4):
                set_pose(manager, 3.0, 0.0)
                await manager.tick(Sample(t=float(t), robots={FRAME: (3.0, 0.0, 0.0)}), {})
                outcomes.append(manager.runner.phases[0].outcome)
            assert outcomes[0] == "pending"
            assert outcomes[-1] == "met"
            assert manager.goal is None
            assert rig.planners.goals["goto"] == []
            assert TickRecordingAdapter.ticked == []

    asyncio.run(episode())
