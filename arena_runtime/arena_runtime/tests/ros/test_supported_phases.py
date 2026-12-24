from __future__ import annotations

import asyncio

import pytest

try:
    from arena_simulation_setup.shared.task import GoToPhase, LoopPhase, ReachPhase, TaskRequest
    from judging_rig import DRIVERLESS, judged_robot

    from arena_runtime.shared import Orientation, Pose, Position
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

UNTIL = "3.0,10.0 within 1.0 of passer"


def _goto() -> GoToPhase:
    return GoToPhase(pose=Pose(Position(1.0, 2.0), Orientation.from_yaw(0.0)))


def _request() -> TaskRequest:
    return TaskRequest(
        phases=[
            _goto(),
            ReachPhase(named_target="ready"),
            LoopPhase(phases=[ReachPhase(random=True), _goto()], until=UNTIL),
            LoopPhase(phases=[ReachPhase(named_target="stow")], until=UNTIL),
        ],
        task="t1",
    )


def test_a_robot_without_an_arm_keeps_its_gotos_and_loses_its_reaches() -> None:
    async def episode() -> None:
        async with judged_robot() as rig:
            supported = rig.manager.supported(_request())
            assert supported is not None
            assert supported.task == "t1"
            assert [type(phase) for phase in supported.phases] == [GoToPhase, LoopPhase]
            assert [type(phase) for phase in supported.phases[1].phases] == [GoToPhase]
            assert rig.manager.supported(TaskRequest(phases=[ReachPhase(named_target="ready")])) is None

    asyncio.run(episode())


def test_a_robot_with_an_arm_keeps_every_phase() -> None:
    async def episode() -> None:
        async with judged_robot("tiago", {"mobile": "none", "arm": "none"}) as rig:
            request = _request()
            assert rig.manager.supported(request) == request

    asyncio.run(episode())


def test_a_robot_without_a_goto_adapter_keeps_its_holds_only() -> None:
    async def episode() -> None:
        async with judged_robot(adapters={"mobile": DRIVERLESS}) as rig:
            hold = GoToPhase(until=UNTIL, tolerance_radius=1.0)
            assert rig.manager.supports(hold)
            assert not rig.manager.supports(_goto())
            supported = rig.manager.supported(TaskRequest(phases=[_goto(), hold]))
            assert supported is not None
            assert supported.phases == [hold]

    asyncio.run(episode())
