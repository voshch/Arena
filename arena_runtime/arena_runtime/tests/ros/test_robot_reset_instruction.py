from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_planners")

from planner_rig import VLA_KIND, PlannerRig, place, planner_robot

HOSPITAL = Path(__file__).parents[4] / "arena_simulation_setup" / "worlds" / "hospital_1"
TO_PHARMACY = "Walk through the main central hallway, then take the first door on your left into the pharmacy."
TIMEOUT = 60.0
MANIFEST = {"goal_inputs": ["pose", "instruction"], "rate_hz": 10.0}


async def _until(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def _held(rig: PlannerRig) -> AsyncIterator[None]:
    await rig.env.hold("reset instruction")
    await asyncio.sleep(0.3)
    try:
        yield
    finally:
        await rig.env.release("reset instruction")


def _scenario_robot() -> dict:
    from arena_simulation_setup.tree.World.Scenario import ScenarioView

    return ScenarioView(HOSPITAL / "scenarios" / "landmark_pharmacy").read()["robots"][0]


def _request() -> object:
    from arena_simulation_setup.shared.task import TaskRequest

    return TaskRequest.parse([{**_scenario_robot()["phases"][0], "tolerance_radius": 1.0, "tolerance_angle": 0.0}])


def _reset_context(rig: PlannerRig) -> object:
    from arena_runtime.env.adapters import ResetContext

    return ResetContext(rng=rig.env.conf.General.RNG.stream("robot-adapter", "jackal"), start_pose=None, episode_index=0)


async def _landed_at_start(rig: PlannerRig) -> None:
    from arena_runtime.shared import Pose

    place(rig.probe, rig.manager, rig.manager.environment_manager.realize(Pose.parse(_scenario_robot()["start"])))
    await _until(lambda: rig.manager.pose is not None, "the robot's pose")


def _route_from_landing(rig: PlannerRig) -> dict[str, str]:
    from arena_runtime.env.adapters.mobile.vla import localized_instruction

    worlds = rig.env._world_manager
    return localized_instruction(rig.manager.active_dispatch_phase(), rig.manager.pose, rig.manager.environment_manager.ezilear, worlds.world_compacted(), worlds.world.kg, "route")


def _resets(rig: PlannerRig) -> list[object]:
    return [state for event, state in rig.events if event == "reset"]


def test_reset_rewords_the_instruction_from_the_landed_pose(tmp_path: Path, rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with planner_robot(tmp_path / "planner", MANIFEST, kind=VLA_KIND, world="hospital_1", params={"robot.mobile.goal": "instruction", "robot.mobile.wording": "route"}) as rig:
            async with _held(rig):
                await rig.manager.submit_task(_request())
                state = rig.manager.runner.active_state
                assert state.instruction == {"source": "target", "text": "Go to the pharmacy."}

                await _landed_at_start(rig)
                assert await asyncio.wait_for(rig.manager.reset(_reset_context(rig)), TIMEOUT) == {VLA_KIND: None}
                route = _route_from_landing(rig)
                assert route["text"].startswith(TO_PHARMACY)
                assert state.instruction == route
                assert rig.manager.runner.goal_inputs == ("instruction",)
                assert _resets(rig) == [{"instruction": "Go to the pharmacy."}, {"instruction": route["text"]}]
                assert rig.manager.runner.serialize()["instructions"] == [route]

    asyncio.run(scenario())


def test_reset_before_dispatch_leaves_the_record_alone(tmp_path: Path, rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with planner_robot(tmp_path / "planner", MANIFEST, kind=VLA_KIND, world="hospital_1", params={"robot.mobile.goal": "instruction", "robot.mobile.wording": "route"}) as rig:
            async with _held(rig):
                rig.manager.runner.submit(_request().phases)
                await _landed_at_start(rig)
                await asyncio.wait_for(rig.manager.reset(_reset_context(rig)), TIMEOUT)
                assert rig.manager.runner.active_state.instruction is None
                assert rig.manager.runner.goal_inputs == ()
                assert rig.events == [("reset", None), ("cancel", None)]

    asyncio.run(scenario())


def test_reset_resends_the_goal_after_the_planner_reset(tmp_path: Path, rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with planner_robot(tmp_path / "planner", MANIFEST, kind=VLA_KIND, world="hospital_1", params={"robot.mobile.goal": "pose", "robot.mobile.wording": "route"}) as rig:
            async with _held(rig):
                await rig.manager.submit_task(_request())
                await _until(lambda: [event for event, _ in rig.events] == ["reset", "goal"], "the first dispatch")
                await _landed_at_start(rig)
                await asyncio.wait_for(rig.manager.reset(_reset_context(rig)), TIMEOUT)
                await _until(lambda: len(rig.events) == 4, "the goal sent again")
                goal = rig.manager.active_dispatch_phase().pose
                x, y, theta = goal.to_2d()
                assert rig.events[2:] == [("reset", {"goal_pose": {"x": x, "y": y, "theta": theta}}), ("goal", pytest.approx((goal.position.x, goal.position.y)))]

    asyncio.run(scenario())
