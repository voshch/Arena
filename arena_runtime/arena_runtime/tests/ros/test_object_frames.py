"""A framed object's TF frame follows it on every tick and is renewed at rest, and the simulator decides which objects are framed."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

HAND = "env_0/tiago/arm_tool_link"


@pytest.fixture
def node():
    import rclpy

    node = rclpy.create_node("object_frames_test")
    yield node
    node.destroy_node()


def _frames(node):
    from arena_runtime.env.object_frames import ObjectFrames
    from arena_runtime.env.realizer import Realizer

    return ObjectFrames(node, Realizer(Realizer._Configuration(prefix="env_0")).prefix)


def _pose(x: float, z: float = 0.0):
    from arena_runtime.shared import Orientation, Pose, Position

    return Pose(Position(x, 0.0, z), Orientation.identity())


def _at(x: float, t: float | None = None):
    from arena_rclpy_mixins.Time import Time

    from arena_runtime.sim import ObjectPose

    return ObjectPose(_pose(x), None if t is None else Time.from_float(t))


def test_a_moving_object_is_sent_on_every_tick_and_a_resting_one_at_the_rest_period(node) -> None:
    from arena_rclpy_mixins.Time import Time

    frames = _frames(node)
    sent = [t for tick in range(31) for t in frames.due({"cube": _at(0.1 * tick), "crate": _at(1.0)}, Time.from_float(10.0 + tick / 30))]
    cubes = [t for t in sent if t.child_frame_id == "env_0/cube"]
    crates = [t for t in sent if t.child_frame_id == "env_0/crate"]
    assert len(cubes) == 31
    assert 2 <= len(crates) <= 3
    assert {t.header.frame_id for t in sent} == {"map"}
    assert cubes[-1].transform.translation.x == pytest.approx(3.0)


def test_a_respawned_object_and_a_clock_that_went_back_are_sent_at_once(node) -> None:
    from arena_rclpy_mixins.Time import Time

    frames = _frames(node)
    assert len(frames.due({"cube": _at(1.0)}, Time.from_float(10.0))) == 1
    assert frames.due({}, Time.from_float(10.1)) == []
    assert len(frames.due({"cube": _at(1.0)}, Time.from_float(10.2))) == 1
    assert len(frames.due({"cube": _at(1.0)}, Time.from_float(0.1))) == 1


def test_a_moved_object_carries_the_time_it_was_measured_at(node) -> None:
    from arena_rclpy_mixins.Time import Time

    frames = _frames(node)
    frames.due({"cube": _at(1.0, 9.9)}, Time.from_float(10.0))
    (moved,) = frames.due({"cube": _at(1.2, 10.02)}, Time.from_float(10.05))
    assert Time.from_msg(moved.header.stamp).to_seconds() == pytest.approx(10.02)
    (ahead,) = frames.due({"cube": _at(1.3, 10.07)}, Time.from_float(10.06))
    assert Time.from_msg(ahead.header.stamp).to_seconds() == pytest.approx(10.07)
    (late,) = frames.due({"cube": _at(1.4, 10.01)}, Time.from_float(10.08))
    assert Time.from_msg(late.header.stamp).to_seconds() == pytest.approx(10.08)
    (resting,) = frames.due({"cube": _at(1.4, 10.01)}, Time.from_float(10.7))
    assert Time.from_msg(resting.header.stamp).to_seconds() == pytest.approx(10.7)


def test_only_grasped_objects_are_movable_where_every_object_is_a_static_body(node, tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace

    import tf2_ros
    from arena_rclpy_mixins import ArenaMixinNode
    from arena_rclpy_mixins.shared import Namespace
    from arena_simulation_setup.tree.assets.Object import ObjectIdentifier, ObjectView
    from geometry_msgs.msg import TransformStamped

    from arena_runtime.env.realizer import Realizer
    from arena_runtime.shared import Obstacle
    from arena_runtime.sim.dummy_simulator import DummySimulator

    bundle = tmp_path / "crate"
    bundle.mkdir()
    (bundle / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": [[-0.2, 0.2], [-0.2, 0.2], [0.0, 0.4]]}))
    model = ObjectIdentifier.inline(ObjectView(bundle), name="crate")
    tiago = SimpleNamespace(name="tiago", sim_path="env_0/tiago")

    class Welding(DummySimulator):
        async def _carry_weld(self, carry) -> bool:
            del carry
            return True

    def hand_at(buffer: tf2_ros.Buffer, x: float, z: float) -> None:
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "map", HAND
        t.transform.translation.x, t.transform.translation.z, t.transform.rotation.w = x, z, 1.0
        buffer.set_transform_static(t, "test")

    async def main() -> None:
        sim_node = ArenaMixinNode("object_poses_unit", namespace="/object_poses_unit")
        sim = Welding(node=sim_node, namespace=Namespace("/object_poses_unit"), realizer=Realizer(), env_id=0)
        try:
            buffer = sim._mechanism_tf_buffer = tf2_ros.Buffer()
            await sim.spawn_objects([Obstacle(name="world_crate", model=model, pose=_pose(1.0)), Obstacle(name="shelf", model=model, pose=_pose(4.0))])
            assert sim.object_poses() == {}
            hand_at(buffer, 1.0, 0.4)
            assert await sim.grasp_attach(tiago, "finger", "crate", HAND) is True
            hand_at(buffer, 2.5, 1.4)
            assert tuple(sim.object_poses()["crate"].pose.position) == pytest.approx((2.5, 0.0, 1.0))
            await sim.grasp_detach(tiago, "finger")
            hand_at(buffer, 0.0, 2.0)
            assert tuple(sim.object_poses()["crate"].pose.position) == pytest.approx((2.5, 0.0, 0.0))
            await sim.before_reset_episode()
            assert tuple(sim.object_poses()["crate"].pose.position) == pytest.approx((1.0, 0.0, 0.0))
            await sim.delete_objects([Obstacle(name="world_crate", model=model, pose=_pose(1.0))])
            assert sim.object_poses() == {}
        finally:
            await sim.stop_mechanisms()
            sim_node.destroy_node()

    asyncio.run(main())


def _bundle(root: Path, name: str, **annotation: object):
    from arena_simulation_setup.tree.assets.Object import ObjectIdentifier, ObjectView

    bundle = root / name
    bundle.mkdir()
    (bundle / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": [[-0.1, 0.1], [-0.1, 0.1], [0.0, 0.2]], **annotation}))
    return ObjectIdentifier.inline(ObjectView(bundle), name=name)


def test_interest_phase_names_and_failed_spawns_decide_which_objects_are_framed(tmp_path: Path) -> None:
    import asyncio

    from arena_rclpy_mixins import ArenaMixinNode
    from arena_rclpy_mixins.shared import Namespace

    from arena_runtime.env.realizer import Realizer
    from arena_runtime.shared import Obstacle
    from arena_runtime.sim.dummy_simulator import DummySimulator

    loose, plain = _bundle(tmp_path, "cube", mass=0.5), _bundle(tmp_path, "crate")

    class Refusing(DummySimulator):
        async def obstacle_spawn(self, obstacles):
            return tuple(obstacle.name != "ghost" for obstacle in obstacles)

    async def main() -> None:
        sim_node = ArenaMixinNode("object_interest_unit", namespace="/object_interest_unit")
        sim = Refusing(node=sim_node, namespace=Namespace("/object_interest_unit"), realizer=Realizer(), env_id=0)
        try:
            obstacles = [
                Obstacle(name="cube", model=loose, pose=_pose(1.0)),
                Obstacle(name="world_crate", model=plain, pose=_pose(2.0)),
                Obstacle(name="table", model=plain, pose=_pose(3.0), interest=True),
                Obstacle(name="shelf", model=plain, pose=_pose(4.0)),
                Obstacle(name="ghost", model=plain, pose=_pose(5.0)),
            ]
            assert await sim.spawn_objects(obstacles) == [True, True, True, True, False]
            assert sorted(sim.object_poses()) == ["cube", "table"]
            sim.frame_objects({"crate", "ghost", "kitchen", "robot"})
            assert sorted(sim.object_poses()) == ["crate", "cube", "table"]
            assert (sim.has_object("crate"), sim.has_object("ghost")) == (True, False)
            await sim.before_reset_episode()
            assert sorted(sim.object_poses()) == ["cube", "table"]
            await sim.delete_objects(obstacles[:1])
            assert sorted(sim.object_poses()) == ["table"]
        finally:
            await sim.stop_mechanisms()
            sim_node.destroy_node()

    asyncio.run(main())


def test_a_loose_object_takes_the_pose_physics_reports_until_a_gripper_carries_it_without_a_weld(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace

    import tf2_ros
    from arena_rclpy_mixins import ArenaMixinNode
    from arena_rclpy_mixins.shared import Namespace
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage

    from arena_runtime.env.realizer import Realizer
    from arena_runtime.shared import Obstacle
    from arena_runtime.sim._carry import follow
    from arena_runtime.sim.dummy_simulator import DummySimulator

    loose = _bundle(tmp_path, "cube", mass=0.5)
    tiago = SimpleNamespace(name="tiago", sim_path="env_0/tiago")

    class Physics(DummySimulator):
        OBJECT_POSES_TOPIC = "/object_physics_unit/object_poses"

        async def obstacle_spawn(self, obstacles):
            for obstacle in obstacles:
                self._track_physics(obstacle)
            return tuple(True for _ in obstacles)

    def measured(x: float, z: float, t: float) -> TFMessage:
        transform = TransformStamped()
        transform.header.stamp.sec, transform.header.stamp.nanosec = int(t), int(round((t % 1) * 1e9))
        transform.header.frame_id, transform.child_frame_id = "world", "cube"
        transform.transform.translation.x, transform.transform.translation.z, transform.transform.rotation.w = x, z, 1.0
        return TFMessage(transforms=[transform])

    def hand_at(buffer: tf2_ros.Buffer, x: float, z: float) -> None:
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "map", HAND
        t.transform.translation.x, t.transform.translation.z, t.transform.rotation.w = x, z, 1.0
        buffer.set_transform_static(t, "test")

    async def main() -> None:
        sim_node = ArenaMixinNode("object_physics_unit", namespace="/object_physics_unit")
        sim = Physics(node=sim_node, namespace=Namespace("/object_physics_unit"), realizer=Realizer(), env_id=0)
        try:
            buffer = sim._mechanism_tf_buffer = tf2_ros.Buffer()
            await sim.spawn_objects([Obstacle(name="cube", model=loose, pose=_pose(1.0, 0.5))])
            assert tuple(sim.object_poses()["cube"].pose.position) == pytest.approx((1.0, 0.0, 0.5))
            sim._on_object_poses(measured(1.0, 0.05, 3.25))
            fallen = sim.object_poses()["cube"]
            assert tuple(fallen.pose.position) == pytest.approx((1.0, 0.0, 0.05))
            assert fallen.stamp is not None and fallen.stamp.to_seconds() == pytest.approx(3.25)
            hand_at(buffer, 1.0, 0.25)
            assert await sim.grasp_attach(tiago, "finger", "cube", HAND) is True
            hand_at(buffer, 2.0, 1.0)
            await follow(sim)
            assert tuple(sim.object_poses()["cube"].pose.position) == pytest.approx((2.0, 0.0, 0.8))
            await sim.grasp_detach(tiago, "finger")
            assert tuple(sim.object_poses()["cube"].pose.position) == pytest.approx((2.0, 0.0, 0.8))
        finally:
            await sim.stop_mechanisms()
            sim_node.destroy_node()

    asyncio.run(main())
