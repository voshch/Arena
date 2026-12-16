"""A hand-spawned robot without a pose is placed clear for its own footprint."""

from __future__ import annotations

import asyncio
import pytest

pytest.importorskip("rclpy")

PATCH = (2.5, 2.5)


def _spawn_on_patch(layer: object, fleet: tuple[str, ...], half_width: float, pose: object = None) -> tuple[bool, tuple[float, float] | None]:
    import numpy as np
    import shapely
    from arena_rclpy_mixins.Time import Time
    from arena_runtime_msgs.srv import SpawnRobot
    from arena_simulation_setup.tree.World import Level, World, Zone
    from arena_simulation_setup.utils.geometry import Position

    from arena_runtime.env.world_manager.utils import WorldLayers, WorldMap, WorldOccupancy
    from arena_runtime.testing.env_host import episode_on_dummy, register_as_ros_future, spawn_robot

    resolution = 0.05
    box = shapely.box(PATCH[0] - half_width, PATCH[1] - half_width, PATCH[0] + half_width, PATCH[1] + half_width)
    corners = [Position(x, y) for x, y in box.exterior.coords]

    async def main() -> tuple[bool, tuple[float, float] | None]:
        async with episode_on_dummy({"robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, rig):
            for index, model in enumerate(fleet):
                await spawn_robot(env, rig, model, f"fleet_{index}")
            grid = np.full((100, 100), WorldOccupancy.FULL, dtype=np.uint8)
            world_map = WorldMap(occupancy=WorldLayers(walls=WorldOccupancy(grid)), origin=Position(0.0, 0.0), resolution=resolution, time=Time())
            grid[world_map.tf_poly2mask(box)] = WorldOccupancy.EMPTY
            layer.ctx.world_manager.update_world(world_map, World(levels={"0": Level(id="0", zones=[Zone(name="patch", polygon=corners)])}))  # pyright: ignore[reportAttributeAccessIssue]
            client = rig.probe.create_client(SpawnRobot, f"{env.get_fully_qualified_name()}/runtime/spawn_robot")
            assert await asyncio.to_thread(client.wait_for_service, 10.0)
            request = SpawnRobot.Request(model="jackal", name="hand", use_pose=pose is not None, immediate=pose is not None)
            if pose is not None:
                request.pose.header.frame_id = "map"
                shift = layer.ctx.realizer.realize(pose.position.__class__(0.0, 0.0, 0.0))  # pyright: ignore[reportAttributeAccessIssue]
                request.pose.pose = pose.to_msg()  # pyright: ignore[reportAttributeAccessIssue]
                request.pose.pose.position.x += shift.x
                request.pose.pose.position.y += shift.y
            response = await asyncio.wrap_future(register_as_ros_future(client.call_async(request)))
            start = env.robots_manager.managers["hand"].start_pos.position if response.success and pose is not None else None
            return response.success, None if start is None else (start.x, start.y)

    return asyncio.run(main())


def _clearance(model: str, extra: float = 0.25) -> float:
    from arena_robots.Robot import RobotIdentifier

    from arena_runtime.shared import footprint_radius

    return footprint_radius(RobotIdentifier.parse(model).resolve_sync().caps, model) + extra


def test_a_robot_bigger_than_the_fleet_gets_its_own_clearance(fake_task_layer: object) -> None:
    half_width = (_clearance("turtlebot") + _clearance("jackal")) / 2
    assert _clearance("turtlebot") + 0.05 < half_width < _clearance("jackal") - 0.05
    assert _spawn_on_patch(fake_task_layer, ("turtlebot",), half_width)[0] is False


def test_a_robot_on_an_empty_fleet_gets_its_own_clearance(fake_task_layer: object) -> None:
    assert _spawn_on_patch(fake_task_layer, (), _clearance("jackal") - 0.1)[0] is False
    assert _spawn_on_patch(fake_task_layer, (), _clearance("jackal") + 0.2)[0] is True


def test_a_robot_smaller_than_the_fleet_gets_the_clearance_of_the_biggest(fake_task_layer: object) -> None:
    half_width = (_clearance("jackal") + _clearance("f1tenth")) / 2
    assert _clearance("jackal") + 0.05 < half_width < _clearance("f1tenth") - 0.05
    assert _spawn_on_patch(fake_task_layer, ("f1tenth",), half_width)[0] is False


def test_a_given_pose_is_kept_and_samples_nothing(fake_task_layer: object) -> None:
    from arena_runtime.shared import Orientation, Pose, Position

    pose = Pose(Position(1.0, 2.0, 0.0), Orientation.from_yaw(0.0))
    assert _spawn_on_patch(fake_task_layer, (), 0.05, pose=pose) == (True, pytest.approx((1.0, 2.0)))
