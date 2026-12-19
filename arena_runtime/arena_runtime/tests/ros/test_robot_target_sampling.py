from __future__ import annotations

import asyncio
import math
import typing

import numpy as np
import pytest

try:
    import shapely
    from arena_rclpy_mixins.Time import Time
    from arena_simulation_setup.shared.task import GoToPhase, TaskRequest
    from arena_simulation_setup.tree.World import Level, World, Zone
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position
    from robot_rig import PlannerServer, RobotRig, on_robot, place

    from arena_runtime.env.world_manager.utils import WorldLayers, WorldMap, WorldOccupancy
    from arena_runtime.testing.env_host import FakeTaskLayer
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

RES = 0.05
ROOM = [Position(1.0, 1.0), Position(3.0, 1.0), Position(3.0, 3.0), Position(1.0, 3.0), Position(1.0, 1.0)]


def _on_room(layer: FakeTaskLayer, blocked: tuple[float, float, float, float] | None, body: typing.Callable[[RobotRig], typing.Awaitable[None]], others: tuple[tuple[float, float], ...] = ()) -> None:
    async def main() -> None:
        async with on_robot(layer, model="turtlebot", params={"task.episode.spawn.robot_clearance": 0.106}) as rig:
            PlannerServer(rig.probe, str(rig.manager.namespace))
            grid = np.full((100, 100), WorldOccupancy.EMPTY, dtype=np.uint8)
            world_map = WorldMap(occupancy=WorldLayers(walls=WorldOccupancy(grid)), origin=Position(0.0, 0.0), resolution=RES, time=Time())
            if blocked is not None:
                grid[world_map.tf_poly2mask(shapely.box(*blocked))] = WorldOccupancy.FULL
            rig.world.update_world(world_map, World(levels={"0": Level(id="0", zones=[Zone(name="room", polygon=ROOM)])}))
            for x, y in others:
                place(await rig.another(), x, y)
            await body(rig)

    asyncio.run(main())


async def _target(rig: RobotRig, seed: int, phase: GoToPhase | None = None, pedestrians: tuple[str, ...] = ()) -> GoToPhase:
    rig.env.conf.General.RNG.reseed(seed)
    await rig.manager.submit_task(TaskRequest(phases=[phase or GoToPhase(target="room")]), pedestrians=pedestrians)
    resolved = rig.manager.runner.phases[-1].phase
    assert isinstance(resolved, GoToPhase)
    return resolved


def _blocked_distance(position: Position, blocked: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = blocked
    return math.hypot(max(x0 - position.x, 0.0, position.x - x1), max(y0 - position.y, 0.0, position.y - y1))


def test_zone_target_lands_on_a_free_cell_with_clearance(fake_task_layer: FakeTaskLayer) -> None:
    blocked = (1.0, 1.0, 3.0, 2.6)

    async def body(rig: RobotRig) -> None:
        for seed in range(20):
            phase = await _target(rig, seed)
            assert phase.target == "room"
            assert phase.pose is not None
            assert 1.0 <= phase.pose.position.x <= 3.0 and 2.6 <= phase.pose.position.y <= 3.0
            assert _blocked_distance(phase.pose.position, blocked) >= rig.manager.safe_distance - RES

    _on_room(fake_task_layer, blocked, body)


def test_zone_target_keeps_off_the_zone_edge_when_the_zone_has_room(fake_task_layer: FakeTaskLayer) -> None:
    edge = shapely.Polygon([(corner.x, corner.y) for corner in ROOM]).exterior

    async def body(rig: RobotRig) -> None:
        for seed in range(20):
            phase = await _target(rig, seed)
            assert phase.pose is not None
            assert edge.distance(shapely.Point(phase.pose.position.x, phase.pose.position.y)) >= 0.3 - RES

    _on_room(fake_task_layer, None, body)


def test_zone_target_without_a_free_cell_names_the_zone(fake_task_layer: FakeTaskLayer) -> None:
    async def body(rig: RobotRig) -> None:
        with pytest.raises(ValueError, match=f"goto target 'room' has no free cell with {rig.manager.safe_distance:.2f} m clearance"):
            await _target(rig, 0)

    _on_room(fake_task_layer, (0.5, 0.5, 3.5, 3.5), body)


def test_zone_target_avoids_the_cells_other_robots_occupy(fake_task_layer: FakeTaskLayer) -> None:
    async def body(rig: RobotRig) -> None:
        (other,) = (manager for name, manager in rig.env.robots_manager.managers.items() if manager is not rig.manager)
        for seed in range(20):
            phase = await _target(rig, seed)
            assert phase.pose is not None
            assert math.hypot(phase.pose.position.x - 2.0, phase.pose.position.y - 2.0) >= other.radius - RES

    _on_room(fake_task_layer, None, body, others=((2.0, 2.0),))


def test_zone_target_reserves_nothing_in_the_task_obstacle_layer(fake_task_layer: FakeTaskLayer) -> None:
    async def body(rig: RobotRig) -> None:
        before = rig.world.map.occupancy.grid.copy()
        for seed in range(5):
            await _target(rig, seed)
        assert np.array_equal(rig.world.map.occupancy.grid, before)

    _on_room(fake_task_layer, None, body)


def test_unknown_target_is_left_for_the_ped_follower(fake_task_layer: FakeTaskLayer) -> None:
    async def body(rig: RobotRig) -> None:
        phase = await _target(rig, 0, GoToPhase(target="pedestrian_3"), pedestrians=("pedestrian_3",))
        assert (phase.target, phase.pose) == ("pedestrian_3", None)

    _on_room(fake_task_layer, None, body)


def test_authored_dispatch_pose_of_a_zone_target_is_kept(fake_task_layer: FakeTaskLayer) -> None:
    async def body(rig: RobotRig) -> None:
        phase = await _target(rig, 0, GoToPhase(target="room", pose=Pose(position=Position(2.5, 1.5), orientation=Orientation.identity())))
        assert phase.pose is not None
        assert (phase.pose.position.x, phase.pose.position.y) == (2.5, 1.5)

    _on_room(fake_task_layer, None, body)
