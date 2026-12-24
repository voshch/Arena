from __future__ import annotations

import asyncio
import uuid

import pytest

try:
    import rclpy
    import shapely
    from arena_simulation_setup.shared.judge import Sample
    from judging_rig import FRAME, Planners, judged_robot, reset_context, until
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

HALL = {"hall": shapely.Polygon([(10, 0), (10, 4), (14, 4), (14, 0)])}
GOAL = (12.0, 2.0, 0.0)
OUTSIDE = (1.0, 1.0, 0.0)


async def _reset(manager: object) -> None:
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

    manager.begin_episode()
    manager.runner.submit([GoToPhase(pose=Pose(Position(*GOAL[:2]), Orientation.identity()), tolerance_radius=0.5, tolerance_angle=0.0, hold_time=0.0)])
    await manager.reset(reset_context())


def test_a_tick_judges_while_its_goal_waits_for_a_silent_server_and_a_met_phase_cancels_the_late_goal() -> None:
    async def episode() -> None:
        async with judged_robot(serve=False) as rig:
            manager = rig.manager
            silent = rclpy.create_node(f"silent_planners_{uuid.uuid4().hex[:8]}")
            late = Planners(silent, str(manager.namespace))
            await _reset(manager)
            await asyncio.wait_for(manager.tick(Sample(t=1.0, robots={FRAME: OUTSIDE}), HALL), 2.0)
            assert manager.runner.phases[0].dispatched
            assert manager.runner.phases[0].outcome == "pending"
            await asyncio.sleep(0.5)
            assert manager.goal_in_flight
            await asyncio.wait_for(manager.tick(Sample(t=2.0, robots={FRAME: GOAL}), HALL), 2.0)
            assert manager.runner.phases[0].outcome == "met"
            rig.node.executor.add_node(silent)
            await until(lambda: len(late.goals["goto"]) == 1, "the server to take the queued goal")
            await until(lambda: late.cancels == 1 and late.active == 0, "the late goal to be canceled")
            rig.node.executor.remove_node(silent)
            silent.destroy_node()

    asyncio.run(episode())


def test_a_goal_accepted_after_its_episode_ended_is_canceled() -> None:
    async def episode() -> None:
        async with judged_robot(serve=False) as rig:
            manager = rig.manager
            silent = rclpy.create_node(f"silent_planners_{uuid.uuid4().hex[:8]}")
            late = Planners(silent, str(manager.namespace))
            await _reset(manager)
            await manager.tick(Sample(t=1.0, robots={FRAME: OUTSIDE}), HALL)
            assert manager.runner.phases[0].dispatched
            await asyncio.sleep(0.5)
            manager.begin_episode()
            rig.node.executor.add_node(silent)
            await until(lambda: len(late.goals["goto"]) == 1, "the server to take the queued goal")
            await until(lambda: late.cancels == 1 and late.active == 0, "the late goal to be canceled")
            rig.node.executor.remove_node(silent)
            silent.destroy_node()

    asyncio.run(episode())
