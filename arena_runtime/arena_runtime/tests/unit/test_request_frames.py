from __future__ import annotations

import asyncio
import typing

import pytest

geometry_msgs = pytest.importorskip("geometry_msgs.msg")

pytest.importorskip("rclpy")


def _stamped(frame: str, x: float, y: float) -> object:
    msg = geometry_msgs.PoseStamped()
    msg.header.frame_id = frame
    msg.pose.position.x = x
    msg.pose.position.y = y
    msg.pose.orientation.w = 1.0
    return msg


def _offset(layer: object) -> tuple[float, float]:
    from arena_runtime.shared import Position

    shifted = layer.ctx.realizer.realize(Position(0.0, 0.0, 0.0))  # pyright: ignore[reportAttributeAccessIssue]
    return shifted.x, shifted.y


def _on_env(layer: object, body: typing.Callable[[typing.Any, typing.Any], typing.Awaitable[None]], world: str = "map_empty") -> None:
    from arena_runtime.testing.env_host import episode_on_dummy

    async def main() -> None:
        async with episode_on_dummy({"robot.mobile_adapter": "none", "world": world, "prefix": "env_0"}, on_taken=pytest.skip) as (env, rig):
            assert _offset(layer) != (0.0, 0.0)
            await body(env, rig)

    asyncio.run(main())


async def _call(env: typing.Any, rig: typing.Any, service: type, request: object, name: str) -> object:
    from arena_runtime.testing.env_host import register_as_ros_future

    client = rig.probe.create_client(service, f"{env.get_fully_qualified_name()}/runtime/{name}")
    assert await asyncio.to_thread(client.wait_for_service, 10.0)
    return await asyncio.wrap_future(register_as_ros_future(client.call_async(request)))


def _bundle(kind: str, name: str) -> str:
    from arena_simulation_setup.tree import local_root

    bundle = local_root() / "Common" / kind / name
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / f"{name}.sdf").write_text("<sdf/>")
    (bundle / "annotation.yaml").write_text("bounding_box: [[-0.2, 0.2], [-0.2, 0.2], [0.0, 0.4]]")
    return name


@pytest.mark.parametrize(("world", "level"), [("map_empty", "0"), ("mechanisms_elevator[1]", "1"), ("mechanisms_elevator", "0"), ("mechanisms_elevator", "1")])
def test_spawned_and_moved_things_stand_where_the_request_says_in_either_map_frame(fake_task_layer: object, monkeypatch: pytest.MonkeyPatch, world: str, level: str):
    from arena_runtime_msgs.srv import MoveEntity, SpawnDynamic, SpawnRobot, SpawnStatic

    from arena_runtime.sim.dummy_simulator import DummySimulator

    placed: dict[str, tuple[float, float]] = {}

    def recording(name: str) -> None:
        original = getattr(DummySimulator, name)

        async def wrapper(self: DummySimulator, entities: typing.Sequence[typing.Any]) -> typing.Sequence[bool]:
            placed.update({entity.sim_path: (entity.pose.position.x, entity.pose.position.y) for entity in entities})
            return await original(self, entities)

        monkeypatch.setattr(DummySimulator, name, wrapper)

    for name in ("obstacle_spawn", "obstacle_move", "pedestrian_spawn"):
        recording(name)
    walker, crate = _bundle("Human", "frame_walker"), _bundle("Object", "frame_crate")

    async def body(env: typing.Any, rig: typing.Any) -> None:
        shift_x, shift_y = _offset(fake_task_layer)
        level_x, level_y = fake_task_layer.ctx.realizer.get_level_origin(level)  # pyright: ignore[reportAttributeAccessIssue]
        own = "env_0/map"
        for index, (frame, dx, dy) in enumerate((("", shift_x, shift_y), ("map", shift_x, shift_y), (own, 0.0, 0.0))):

            def sent(x: float, y: float, frame: str = frame, dx: float = dx, dy: float = dy) -> object:
                return _stamped(frame, x + level_x + dx, y + level_y + dy)

            def wanted(x: float, y: float) -> object:
                return pytest.approx((x + level_x + shift_x, y + level_y + shift_y))

            x = 4.0 + index
            person = await _call(env, rig, SpawnDynamic, SpawnDynamic.Request(model=walker, use_pose=True, pose=sent(x, 3.0)), "spawn_dynamic")
            assert person.success, person.error_msg  # pyright: ignore[reportAttributeAccessIssue]
            assert placed[person.id] == wanted(x, 3.0)  # pyright: ignore[reportAttributeAccessIssue]
            thing = await _call(env, rig, SpawnStatic, SpawnStatic.Request(model=crate, use_pose=True, pose=sent(x, 5.0)), "spawn_static")
            assert thing.success, thing.error_msg  # pyright: ignore[reportAttributeAccessIssue]
            assert placed[thing.id] == wanted(x, 5.0)  # pyright: ignore[reportAttributeAccessIssue]
            moved = await _call(env, rig, MoveEntity, MoveEntity.Request(entity=thing.id, pose=sent(x, 6.0)), "move")  # pyright: ignore[reportAttributeAccessIssue]
            assert moved.success, moved.error_msg  # pyright: ignore[reportAttributeAccessIssue]
            assert placed[thing.id] == wanted(x, 6.0)  # pyright: ignore[reportAttributeAccessIssue]
            robot = f"robot_{index}"
            response = await _call(env, rig, SpawnRobot, SpawnRobot.Request(model="jackal", name=robot, use_pose=True, immediate=True, pose=sent(x, 8.0)), "spawn_robot")
            assert response.success, response.error_msg  # pyright: ignore[reportAttributeAccessIssue]
            start = env.robots_manager.managers[robot].start_pos.position
            assert (start.x, start.y) == pytest.approx((x + level_x, 8.0 + level_y))

    _on_env(fake_task_layer, body, world)


def test_poses_in_any_other_frame_are_refused_with_the_valid_ones(fake_task_layer: object):
    from arena_runtime_msgs.srv import MoveEntity, SpawnDynamic, SpawnRobot, SpawnStatic

    walker, crate = _bundle("Human", "frame_walker"), _bundle("Object", "frame_crate")

    async def body(env: typing.Any, rig: typing.Any) -> None:
        for frame in ("odom", "env_77/map", "env_0/jackal/base_link", "mapper"):
            pose = _stamped(frame, 6.0, 5.0)
            for service, request, name in (
                (SpawnDynamic, SpawnDynamic.Request(model=walker, use_pose=True, pose=pose), "spawn_dynamic"),
                (SpawnStatic, SpawnStatic.Request(model=crate, use_pose=True, pose=pose), "spawn_static"),
                (SpawnRobot, SpawnRobot.Request(model="jackal", name="lost", use_pose=True, pose=pose), "spawn_robot"),
                (MoveEntity, MoveEntity.Request(entity="lost", pose=pose), "move"),
            ):
                refused = await _call(env, rig, service, request, name)
                assert not refused.success  # pyright: ignore[reportAttributeAccessIssue]
                assert "'map'" in refused.error_msg and "'env_0/map'" in refused.error_msg  # pyright: ignore[reportAttributeAccessIssue]

    _on_env(fake_task_layer, body)


def test_submitted_goto_poses_are_shifted_from_the_map_frame_into_the_world_frame(fake_task_layer: object):
    from arena_runtime_msgs.srv import SubmitTask
    from robot_rig import PlannerServer

    from arena_runtime.env.request import leaf_phases
    from arena_runtime.testing.env_host import spawn_robot

    async def body(env: typing.Any, rig: typing.Any) -> None:
        shift_x, shift_y = _offset(fake_task_layer)
        manager = await spawn_robot(env, rig, "jackal", "walker")
        PlannerServer(rig.probe, str(manager.namespace))
        task_yaml = f"[{{goto: [{6.0 + shift_x}, {10.0 + shift_y}, 0.0]}}, {{loop: [{{goto: [{5.0 + shift_x}, {7.0 + shift_y}, 0.0]}}, {{goto: empty_zone}}]}}]"
        response = await _call(env, rig, SubmitTask, SubmitTask.Request(robot="walker", task_yaml=task_yaml), "submit_task")
        assert response.success, response.error_msg  # pyright: ignore[reportAttributeAccessIssue]
        first, inner, named = leaf_phases([state.phase for state in manager.runner.phases])
        assert (first.pose.position.x, first.pose.position.y) == pytest.approx((6.0, 10.0))
        assert (inner.pose.position.x, inner.pose.position.y) == pytest.approx((5.0, 7.0))
        assert named.target == "empty_zone"

    _on_env(fake_task_layer, body)
