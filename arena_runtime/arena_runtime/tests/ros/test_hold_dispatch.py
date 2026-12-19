from __future__ import annotations

import asyncio
import math

import pytest

try:
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.shared.task import GoToPhase, ReachPhase
    from judging_rig import DRIVERLESS, FRAME, judged_robot, reset_context, set_pose, until, yaw_of

    from arena_runtime.shared import Pose, Position
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

PREVIOUS_EPISODE = (9.0, 9.0, 0.7071, 0.7071)
START = (2.0, 3.0, 1.0, 0.0)
UNTIL = "3.0,10.0 within 1.0 of passer"


def test_hold_submitted_before_the_teleport_targets_the_landed_pose() -> None:
    async def episode() -> None:
        async with judged_robot() as rig:
            manager = rig.manager
            set_pose(manager, *PREVIOUS_EPISODE)
            manager.runner.submit([GoToPhase(until=UNTIL, tolerance_radius=1.0, tolerance_angle=0.5)])
            await manager._dispatch(0)
            await asyncio.sleep(0.3)
            assert rig.planners.goals["goto"] == []
            set_pose(manager, *START)
            await manager.reset(reset_context())
            await manager.tick(Sample(t=0.0, robots={FRAME: (2.0, 3.0, 3.14159)}), {})
            await until(lambda: len(rig.planners.goals["goto"]) == 1, "the hold goal")
            pose = rig.planners.goals["goto"][0].target.pose
            assert (pose.position.x, pose.position.y) == pytest.approx((2.0, 3.0))
            assert abs(yaw_of(pose)) == pytest.approx(math.pi, abs=1e-3)

    asyncio.run(episode())


def test_hold_stays_with_the_until_open_once_dispatched_on_a_landed_robot() -> None:
    async def episode() -> None:
        async with judged_robot() as rig:
            manager = rig.manager
            set_pose(manager, *START)
            manager.runner.submit([GoToPhase(until=UNTIL, tolerance_radius=1.0, tolerance_angle=0.5)])
            await manager.reset(reset_context())
            await manager.tick(Sample(t=0.0, robots={FRAME: (2.0, 3.0, 3.14159)}), {})
            assert manager.runner.active_state.monitor.held

    asyncio.run(episode())


def test_hold_on_a_robot_without_a_goto_adapter_runs_until_the_park_time_elapses() -> None:
    async def episode() -> None:
        async with judged_robot(adapters={"mobile": DRIVERLESS}) as rig:
            manager = rig.manager
            set_pose(manager, *START)
            sample = {FRAME: (2.0, 3.0, 0.0)}
            manager.runner.submit([GoToPhase(tolerance_radius=1.0, tolerance_angle=0.0, hold_time=2.0)])
            await manager.reset(reset_context())
            await manager.tick(Sample(t=0.0, robots=sample), {})
            assert not manager.runner.done
            await manager.tick(Sample(t=1.0, robots=sample), {})
            assert not manager.runner.done
            await manager.tick(Sample(t=2.5, robots=sample), {})
            assert manager.runner.done
            assert manager.runner.phases[0].outcome == "met"

    asyncio.run(episode())


def test_goto_with_a_pose_on_a_robot_without_a_goto_adapter_fails_as_unsupported() -> None:
    async def episode() -> None:
        async with judged_robot(adapters={"mobile": DRIVERLESS}) as rig:
            manager = rig.manager
            set_pose(manager, *START)
            manager.runner.submit([GoToPhase(pose=Pose(position=Position(x=5.0, y=5.0)))])
            await manager.reset(reset_context())
            await manager.tick(Sample(t=0.0, robots={FRAME: (2.0, 3.0, 0.0)}), {})
            assert manager.runner.phases[0].outcome == "failed"

    asyncio.run(episode())


async def _handoff(phases: list, check: object) -> None:
    async with judged_robot("tiago", {"mobile": "none", "arm": "none"}) as rig:
        manager = rig.manager
        set_pose(manager, *START)
        manager.runner.submit(phases)
        await manager.reset(reset_context())
        await manager.tick(Sample(t=0.0, robots={FRAME: (2.0, 3.0, 0.0)}), {})
        await until(lambda: rig.planners.active == 1, "the planner to take the goal")
        await manager.tick(Sample(t=1.0, robots={FRAME: (5.0, 5.0, 0.0)}), {})
        assert manager.runner.phases[0].outcome == "met"
        await check(rig)


def test_a_met_goto_stops_its_planner_before_the_arm_reaches() -> None:
    goto = GoToPhase(pose=Pose(position=Position(x=5.0, y=5.0)), tolerance_radius=1.0, tolerance_angle=math.pi)

    async def check(rig: object) -> None:
        await until(lambda: rig.planners.cancels >= 1, "the planner goal to be canceled")

    asyncio.run(_handoff([goto, ReachPhase(named_target="stow")], check))


def test_a_met_goto_keeps_its_planner_for_the_next_goto() -> None:
    goto = GoToPhase(pose=Pose(position=Position(x=5.0, y=5.0)), tolerance_radius=1.0, tolerance_angle=math.pi)

    async def check(rig: object) -> None:
        await until(lambda: len(rig.planners.goals["goto"]) == 2, "the second goto goal")
        await asyncio.sleep(0.3)
        assert rig.planners.cancels == 0
        assert rig.planners.active == 2

    asyncio.run(_handoff([goto, GoToPhase(pose=Pose(position=Position(x=8.0, y=5.0)), tolerance_radius=1.0, tolerance_angle=math.pi)], check))
