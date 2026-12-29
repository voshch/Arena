from __future__ import annotations

import asyncio
import typing
from pathlib import Path

import attrs
import pytest
import yaml

try:
    import std_msgs.msg
    from arena_robots.task_kinds import TaskKind
    from arena_robots_msgs.action import ReachPose
    from arena_simulation_setup.tree.assets.Object import ObjectIdentifier, ObjectView
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position
    from moveit_msgs.srv import ApplyPlanningScene
    from rclpy.action import ActionServer
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from robot_rig import RobotRig, on_robot, place, until

    from arena_runtime.env.adapters.arm.moveit import MoveItArmAdapter
    from arena_runtime.env.adapters.arm.scene import object_id, urdf_root_link
    from arena_runtime.env.request import ReachPhase
    from arena_runtime.shared import Obstacle
    from arena_runtime.testing.env_host import FakeTaskLayer
    from clocks import Clock
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

BOX_AT = (3.0, 0.0, 0.5)
CRATE_AT = (5.0, 0.0, 0.5)
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Planner(typing.NamedTuple):
    adapter: MoveItArmAdapter
    goals: list
    scenes: list
    shift: tuple[float, float]
    box: Obstacle


def _object(root: Path, name: str, at: tuple[float, float, float]) -> Obstacle:
    bundle = root / name
    bundle.mkdir()
    (bundle / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": [[-0.2, 0.2], [-0.2, 0.2], [0.0, 0.1]]}))
    return Obstacle(name=f"world_{name}", model=ObjectIdentifier.inline(ObjectView(bundle), name=name), pose=Pose(position=Position(*at), orientation=Orientation.identity()))


def _on_planner(layer: FakeTaskLayer, tmp_path: Path, body: typing.Callable[[RobotRig, Planner], typing.Awaitable[None]]) -> None:
    async def main() -> None:
        async with on_robot(layer) as rig:
            manager = rig.manager
            ctx = layer.ctx
            assert ctx is not None
            shift = ctx.realizer.realize(Position(0.0, 0.0, 0.0))
            adapter = MoveItArmAdapter(robot_manager=manager)
            goals: list = []
            scenes: list = []
            group = ReentrantCallbackGroup()

            def reach(handle: typing.Any) -> ReachPose.Result:
                goals.append(handle.request)
                handle.succeed()
                return ReachPose.Result()

            def apply(request: ApplyPlanningScene.Request, response: ApplyPlanningScene.Response) -> ApplyPlanningScene.Response:
                scenes.append(request)
                response.success = True
                return response

            ActionServer(rig.probe, ReachPose, adapter.client_for(TaskKind.REACH_POSE).action_endpoint(), reach, callback_group=group)
            rig.probe.create_service(ApplyPlanningScene, str(adapter.bringup.arm_namespace("arm")("apply_planning_scene")), apply, callback_group=group)
            description = manager.caps.rendered_urdf()
            publisher = rig.probe.create_publisher(std_msgs.msg.String, str(manager.namespace("robot_description")), LATCHED)
            publisher.publish(std_msgs.msg.String(data=description))
            place(manager, 1.0 + shift.x, shift.y)
            place(manager, 1.0 + shift.x, shift.y, frame=manager.robot.frame.tf(urdf_root_link(description)))
            box = _object(tmp_path, "box", BOX_AT)
            await ctx.environment_manager.spawn_obstacles([box, _object(tmp_path, "crate", CRATE_AT)])
            await body(rig, Planner(adapter, goals, scenes, (shift.x, shift.y), box))

    asyncio.run(main())


async def _reach(rig: RobotRig, planner: Planner, frame: str, target: Pose | None = None, **fields: typing.Any) -> None:
    phase = ReachPhase(target=target, frame=frame, **fields) if target is not None else ReachPhase(named_target="stow", **fields)
    await planner.adapter.dispatch_phase(phase, rig.manager)


@pytest.mark.parametrize("motion", ["free", "linear"])
def test_a_reach_in_an_object_frame_may_touch_that_object(fake_task_layer: FakeTaskLayer, tmp_path: Path, motion: str) -> None:
    async def body(rig: RobotRig, planner: Planner) -> None:
        await _reach(rig, planner, "box", Pose(position=Position(-0.3, 0.0, 0.05), orientation=Orientation.identity()), motion=motion)
        await until(lambda: len(planner.goals) == 1, "the reach goal")
        goal = planner.goals[0]
        assert list(goal.contact) == [object_id("world_box")]
        assert goal.target.header.frame_id == rig.manager.base_frame
        assert (goal.target.pose.position.x, goal.target.pose.position.y, goal.target.pose.position.z) == pytest.approx((1.7, 0.0, 0.55))

    _on_planner(fake_task_layer, tmp_path, body)


def test_a_world_object_is_located_by_its_bare_name(fake_task_layer: FakeTaskLayer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import arena_runtime.env.adapters.arm.moveit

    clock = Clock()
    monkeypatch.setattr(arena_runtime.env.adapters.arm.moveit, "time", clock)

    async def body(rig: RobotRig, planner: Planner) -> None:
        target = Pose(position=Position(0.0, 0.0, 0.05), orientation=Orientation.identity())
        await _reach(rig, planner, "box", target)
        await _reach(rig, planner, "world_box", target)
        await until(lambda: len(planner.goals) == 2, "both reach goals")
        assert [list(goal.contact) for goal in planner.goals] == [[object_id("world_box")]] * 2
        await _reach(rig, planner, "ghost", target)
        await clock.run_until(planner.adapter._deferred.done, 5.0)
        await _reach(rig, planner, "box", target)
        await until(lambda: len(planner.goals) >= 3, "the reach after the unknown frame")
        assert [list(goal.contact) for goal in planner.goals] == [[object_id("world_box")]] * 3

    _on_planner(fake_task_layer, tmp_path, body)


def _attached(planner: Planner, hand: str) -> list[str]:
    attached = planner.scenes[-1].scene.robot_state.attached_collision_objects
    assert all(each.link_name == hand for each in attached)
    return [each.object.id for each in attached]


@pytest.mark.parametrize(
    ("holder", "name", "from_hand", "attached"),
    [
        ("tiago", "box", True, [object_id("world_box")]),
        ("tiago", "box", False, []),
        ("jackal", "crate", True, []),
        ("tiago", "ghost", True, []),
        (None, "box", True, []),
    ],
    ids=["its_own_hand", "another_hand", "another_robot", "unknown_object", "no_record"],
)
def test_a_carried_object_is_posed_in_the_hand_frame_of_its_carry_record(fake_task_layer: FakeTaskLayer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: str | None, name: str, from_hand: bool, attached: list[str]) -> None:
    async def body(rig: RobotRig, planner: Planner) -> None:
        arm = rig.manager.caps.arm["arm"]
        hand = rig.manager.robot.frame.tf(arm.tip_link)
        offset = Pose(position=Position(0.0, 0.0, 0.36), orientation=Orientation.identity())
        owner = rig.manager.robot.name if holder == "tiago" else holder
        records = {} if owner is None else {owner: {name: (hand if from_hand else f"{hand}_other", offset)}}
        monkeypatch.setattr(rig.simulator, "carry_offsets", lambda robot: records.get(robot, {}))
        await _reach(rig, planner, "")
        await until(lambda: bool(planner.scenes), "the planning scene")
        assert _attached(planner, hand) == attached

    _on_planner(fake_task_layer, tmp_path, body)


def test_a_static_object_the_simulator_moved_is_in_the_scene_where_it_now_rests(fake_task_layer: FakeTaskLayer, tmp_path: Path) -> None:
    async def body(rig: RobotRig, planner: Planner) -> None:
        ctx = fake_task_layer.ctx
        resting = attrs.evolve(ctx.realizer.realize(planner.box, ""), pose=Pose(position=Position(9.0 + planner.shift[0], planner.shift[1], 0.5), orientation=Orientation.identity()))
        await ctx.simulator.move_objects([resting])
        target = Pose(position=Position(0.0, 0.0, 0.05), orientation=Orientation.identity())
        await _reach(rig, planner, "box", target)
        await _reach(rig, planner, "crate", target)
        await until(lambda: len(planner.goals) == 2, "both reach goals")
        assert [goal.target.pose.position.x for goal in planner.goals] == pytest.approx([8.0, 4.0])

    _on_planner(fake_task_layer, tmp_path, body)
