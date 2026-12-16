from __future__ import annotations

import asyncio
import json
import math
import random
import typing
from pathlib import Path

import pytest
import yaml

try:
    import arena_runtime_msgs.msg
    import geometry_msgs.msg
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.shared.task import TaskPhase, TaskRequest
    from arena_simulation_setup.tree.assets.Object import ObjectIdentifier, ObjectView
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from robot_rig import RobotRig, on_robot, place, until

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.env.robot_manager.follow_goal import GOAL_ROTATION_RAD
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.shared import Obstacle
    from arena_runtime.testing.env_host import FakeTaskLayer
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

OFFSET = (100.0, -20.0)
LATCHED = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Drivers(typing.NamedTuple):
    phases: list
    goals: list


def _on_follower(layer: FakeTaskLayer, body: typing.Callable[[RobotRig, Drivers], typing.Awaitable[None]]) -> None:
    async def main() -> None:
        async with on_robot(layer, model="jackal", adapters={"mobile": "scripted"}, offset=OFFSET) as rig:
            drivers = Drivers([], [])
            rig.probe.create_subscription(arena_runtime_msgs.msg.TaskPhase, str(rig.manager.namespace("task_phase")), drivers.phases.append, LATCHED)
            rig.probe.create_subscription(geometry_msgs.msg.PoseStamped, str(rig.manager.namespace("goal_pose")), drivers.goals.append, 10)
            rig.manager.begin_episode()
            place(rig.manager, *OFFSET)
            await rig.manager.reset(ResetContext(rng=random.Random(0)))
            await body(rig, drivers)

    asyncio.run(main())


async def _follow(rig: RobotRig, ref: dict | None, *ped_xs: float) -> None:
    phase = {"follow": "nurse", "distance": 1.0, "until": "nurse within 0.5 of 50,50"}
    await rig.manager.submit_task(TaskRequest(phases=[TaskPhase.parse(phase if ref is None else {**phase, "ref": ref})]), pedestrians=["nurse"])
    for t, x in enumerate(ped_xs):
        await rig.manager.tick(Sample(t=float(t), robots={rig.manager.name: (0.0, 0.0, 0.0)}, peds={"nurse": (x, 0.0)}), {})


def _active(drivers: Drivers) -> list:
    return [message for message in drivers.phases if message.phase == 0]


def _goals(drivers: Drivers) -> list[tuple[float, float] | None]:
    return [(message.goal.position.x, message.goal.position.y) if message.has_goal else None for message in _active(drivers)]


def test_a_follow_phase_feeds_the_drivers_scenario_frame_goals(fake_task_layer: FakeTaskLayer) -> None:
    layer = fake_task_layer

    async def body(rig: RobotRig, drivers: Drivers) -> None:
        layer.ctx.episode.register_occluder_height(0.9)
        await _follow(rig, None, 4.0, 4.1, 5.0)
        await until(lambda: len(drivers.goals) == 2 and len(_active(drivers)) == 3, "the goals and phases")
        assert _goals(drivers) == [None, pytest.approx((3.0, 0.0)), pytest.approx((4.0, 0.0))]
        last = drivers.phases[-1]
        assert (last.kind, last.target, last.instance, last.yaw_tolerance, last.ref) == ("goto_pose", "nurse", "", GOAL_ROTATION_RAD, "")
        assert (last.occluder_height, last.header.frame_id) == (0.9, "map")
        assert [goal.pose.position.x for goal in drivers.goals] == pytest.approx([OFFSET[0] + 3.0, OFFSET[0] + 4.0])

    _on_follower(fake_task_layer, body)


def test_a_route_in_the_ref_replaces_the_follow_goals(fake_task_layer: FakeTaskLayer) -> None:
    async def body(rig: RobotRig, drivers: Drivers) -> None:
        await _follow(rig, {"mobile": {"path": {"points": [[2.0, 0.0]]}}}, 4.0, 5.0, 6.0)
        await until(lambda: bool(_active(drivers)), "the phase")
        await asyncio.sleep(1.0)
        assert _goals(drivers) == [None]
        assert json.loads(drivers.phases[-1].ref)["mobile"]["path"]["points"] == [[2.0, 0.0]]
        assert drivers.goals == []

    _on_follower(fake_task_layer, body)


def test_a_phase_is_sent_again_with_its_last_goal_when_its_objects_spawn(fake_task_layer: FakeTaskLayer, tmp_path: Path) -> None:
    (tmp_path / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": [[-0.1, 0.1], [-0.1, 0.1], [0.0, 0.2]]}))
    nurse = Obstacle(name="nurse", model=ObjectIdentifier.inline(ObjectView(tmp_path), name="nurse"), pose=Pose())

    async def body(rig: RobotRig, drivers: Drivers) -> None:
        phases = drivers.phases
        await _follow(rig, None, 4.0, 5.0)
        await until(lambda: len(_active(drivers)) == 3, "the phases")
        assert all(not phase.objects for phase in phases)
        sent, last = len(phases), phases[-1]
        assert list(await rig.simulator.spawn_objects([nurse])) == [True]
        again = Pose(Position(OFFSET[0] + 4.04, OFFSET[1]), Orientation.identity())
        rig.manager.publish_follow_goal(again)
        rig.manager.publish_follow_goal(again)
        await until(lambda: len(phases) > sent, "the phase with its object")
        await asyncio.sleep(0.5)
        assert len(phases) == sent + 1
        assert [(o.key, o.name, o.link, o.frame) for o in phases[-1].objects] == [("subject", "nurse", "", "env_0/nurse")]
        assert not last.objects
        assert (phases[-1].episode, phases[-1].phase, phases[-1].goal, phases[-1].target) == (last.episode, last.phase, last.goal, last.target)
        rig.manager.begin_episode()
        await until(lambda: phases[-1].phase == -1, "the idle phase")
        idle = phases[-1]
        assert (idle.kind, idle.has_goal, idle.target, math.isnan(idle.occluder_height), math.isnan(idle.yaw_tolerance)) == ("", False, "", True, True)

    _on_follower(fake_task_layer, body)


@pytest.mark.parametrize(
    ("phase", "hints"),
    [
        ({"reach": "home", "instance": "left"}, ("home", "left", None)),
        ({"gesture": "wave"}, ("wave", "", None)),
        ({"goto": [1.0, 2.0, 0.5], "tolerance_angle": 0.15}, ("", "", 0.15)),
        ({"goto": "kitchen", "tolerance_angle": 0.15}, ("", "", None)),
        ({"hold_time": 1.0}, ("", "", None)),
        ({"grasp": "close"}, ("", "", None)),
    ],
)
def test_driver_hints_state_what_a_phase_names(phase: dict, hints: tuple[str, str, float | None]) -> None:
    target, instance, yaw_tolerance = RobotManager._driver_hints(TaskPhase.parse(phase))
    assert (target, instance, None if math.isnan(yaw_tolerance) else yaw_tolerance) == hints
