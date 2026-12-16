"""ResetPlan merging and what EpisodeNode does with a plan."""

from __future__ import annotations

import asyncio
import typing
from pathlib import Path

import pytest
import yaml


def _plan(tag: str, robot: str) -> object:
    from arena_runtime.env.task_layer import ResetPlan, RobotReset

    return ResetPlan(
        robots={robot: RobotReset(start_pose=f"{tag}_start", task=f"{tag}_task", humans=frozenset({f"{tag}_human"}))},
        forbidden_zones=[f"{tag}_zone"],
        obstacles=[f"{tag}_obstacle"],
        dynamic_obstacles=[f"{tag}_walker"],
        lights=(f"{tag}_light",),
    )


def test_merge_keeps_every_field_of_both_plans() -> None:
    plan = _plan("a", "r0")
    other = _plan("b", "r1")
    plan.merge(other)
    assert plan.robots["r1"] == other.robots["r1"]
    assert plan.robots["r0"].start_pose == "a_start"
    assert plan.forbidden_zones == ["a_zone", "b_zone"]
    assert plan.obstacles == ["a_obstacle", "b_obstacle"]
    assert plan.dynamic_obstacles == ["a_walker", "b_walker"]
    assert plan.lights == ("a_light", "b_light")


def test_merge_is_last_one_wins_over_the_whole_robot_entry() -> None:
    from arena_runtime.env.task_layer import RobotReset

    plan = _plan("a", "r0")
    later = RobotReset(start_pose="b_start")
    other = _plan("b", "r0")
    other.robots["r0"] = later
    plan.merge(other)
    assert plan.robots == {"r0": later}
    assert plan.robots["r0"].task is None
    assert plan.robots["r0"].humans == frozenset()


def test_plans_do_not_share_their_containers() -> None:
    from arena_runtime.env.task_layer import ResetPlan, RobotReset

    first, second = ResetPlan(), ResetPlan()
    first.robots["r"] = RobotReset(start_pose="start")
    first.forbidden_zones.append("zone")
    first.obstacles.append("obstacle")
    first.dynamic_obstacles.append("walker")
    assert second == ResetPlan()


pytest.importorskip("rclpy")

CRATE_BOX = [[-0.2, 0.2], [-0.15, 0.15], [0.0, 0.4]]


class Seen(typing.NamedTuple):
    order: list[str]
    forbidden_cells: list[int]
    phases_at_obstacles: list[dict[str, int]]
    moved: list[tuple[str, float, float]]
    spawned: list[str]
    lit: list[str]
    walkers: list[str]


def _crate(root: Path) -> object:
    from arena_simulation_setup.tree.assets.Object import ObjectIdentifier, ObjectView

    from arena_runtime.shared import Obstacle, Orientation, Pose, Position

    bundle = root / "crate"
    bundle.mkdir()
    (bundle / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": CRATE_BOX}))
    return Obstacle(name="crate", model=ObjectIdentifier.inline(ObjectView(bundle), name="crate"), pose=Pose(Position(2.0, 2.0, 0.0), Orientation.identity()))


def test_the_node_applies_the_plan_between_the_robot_and_the_obstacle_reset(fake_task_layer: typing.Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import numpy as np
    from arena_runtime_msgs.srv import ResetEpisode
    from arena_people_msgs.msg import PedestrianFrame
    from arena_rclpy_mixins.shared import Namespace
    from arena_runtime.humans.wire import frame_pedestrians
    from arena_simulation_setup.shared import DynamicObstacle, Light
    from arena_simulation_setup.shared.task import TaskRequest

    from robot_rig import until

    from arena_runtime.env.task_layer import EpisodeRecord, ResetPlan, RobotReset
    from arena_runtime.env.world_manager.utils import WorldOccupancy
    from arena_runtime.shared import Orientation, Pose, Position, PositionRadius
    from arena_runtime.testing.env_host import FakeTask, episode_on_dummy, register_as_ros_future

    seen = Seen([], [], [], [], [], [], [])
    fleet = "jackal[name=r0],jackal[name=r1],jackal[name=r2]"

    def start(x: float) -> Pose:
        return Pose(Position(x, 1.0, 0.0), Orientation.identity())

    class Planned(FakeTask):
        async def reset_robots(self, record: EpisodeRecord) -> ResetPlan:
            ctx = fake_task_layer.ctx
            seen.order.append(f"reset_robots {record.seed}")
            seen.forbidden_cells.append(int(np.count_nonzero(ctx.world_manager.map.occupancy.grid == WorldOccupancy.FULL)))
            return ResetPlan(
                robots={
                    "r0": RobotReset(start_pose=start(1.0), task=TaskRequest.parse([{"goto": "pedestrian_h0"}]), humans=frozenset({"pedestrian_h0"})),
                    "r1": RobotReset(start_pose=start(2.0), humans=frozenset({"h1"})),
                },
                forbidden_zones=[PositionRadius(3.0, 3.0, 0.5)],
            )

        async def reset_obstacles(self, plan: ResetPlan, record: EpisodeRecord) -> None:
            ctx = fake_task_layer.ctx
            seen.order.append(f"reset_obstacles {record.seed}")
            seen.forbidden_cells.append(int(np.count_nonzero(ctx.world_manager.map.occupancy.grid == WorldOccupancy.FULL)))
            seen.phases_at_obstacles.append({name: len(manager.runner.phases) for name, manager in ctx.robots.items()})
            plan.obstacles = [_crate(tmp_path)]  # pyright: ignore[reportAttributeAccessIssue]
            plan.dynamic_obstacles = [DynamicObstacle(name="walker", model="arenian", pose=start(3.0), waypoints=[])]
            plan.lights = (Light(name="lamp", fixture="bulb", pose=Pose(Position(1.0, 1.0, 1.0)), lumens=800.0),)

    fake_task_layer.task = Planned()

    async def main() -> None:
        async with episode_on_dummy({"robot": fleet, "robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, rig):
            ctx = fake_task_layer.ctx
            sim = ctx.simulator
            obstacle_spawn, robot_move = sim.obstacle_spawn, sim.robot_move

            async def record_spawn(obstacles: typing.Sequence[typing.Any], *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
                seen.order.append("respawn")
                seen.spawned.extend(obstacle.name for obstacle in obstacles)
                return await obstacle_spawn(obstacles, *args, **kwargs)

            async def record_move(robots: typing.Sequence[typing.Any], *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
                seen.moved.extend((robot.name, robot.pose.position.x, robot.pose.position.y) for robot in robots)
                return await robot_move(robots, *args, **kwargs)

            spawn_lights = sim.spawn_lights

            async def record_lights(lights: typing.Sequence[typing.Any], *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
                seen.lit.extend(light.name for light in lights)
                return await spawn_lights(lights, *args, **kwargs)

            monkeypatch.setattr(sim, "spawn_lights", record_lights)
            rig.probe.create_subscription(PedestrianFrame, str(Namespace(env.get_namespace())("arena_peds")), lambda frame: seen.walkers.extend(ped.name for ped in frame_pedestrians(frame)), 10)
            monkeypatch.setattr(sim, "obstacle_spawn", record_spawn)
            monkeypatch.setattr(sim, "robot_move", record_move)
            client = rig.probe.create_client(ResetEpisode, f"{env.get_fully_qualified_name()}/lifecycle/reset_episode")
            assert await asyncio.to_thread(client.wait_for_service, 10.0)
            response = await asyncio.wrap_future(register_as_ros_future(client.call_async(ResetEpisode.Request(seed=3))))
            assert response.success, response.error_msg
            await until(lambda: {"r0", "r1"} <= {name for name, _, _ in seen.moved}, "the robots moved to their start poses")
            assert sorted(ctx.robots) == ["r0", "r1", "r2"]
            assert seen.order[:2] == ["reset_robots 3", "reset_obstacles 3"]
            assert seen.forbidden_cells[1] > seen.forbidden_cells[0]
            assert seen.phases_at_obstacles == [{"r0": 1, "r1": 0, "r2": 0}]
            assert seen.spawned == ["crate"]
            await until(lambda: any(name.endswith("walker") for name in seen.walkers), "the walker on the pedestrian bus")
            assert any("lamp" in name for name in seen.lit)
            shift = ctx.realizer.realize(Position(0.0, 0.0, 0.0)).x
            assert {name: x - shift for name, x, _ in seen.moved if name in {"r0", "r1"}} == pytest.approx({"r0": 1.0, "r1": 2.0})
            assert "r2" not in {name for name, _, _ in seen.moved}

    asyncio.run(main())
