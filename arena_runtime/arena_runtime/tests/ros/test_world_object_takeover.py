"""An episode object with a world object's authored name takes it over: the same model moves the world object, another model replaces it, as it does an episode object of the same name."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import attrs
import pytest
import yaml

pytest.importorskip("rclpy")

from arena_simulation_setup.shared import DynamicObstacle, Obstacle
from arena_simulation_setup.tree.assets.Human import HumanIdentifier, HumanView
from arena_simulation_setup.tree.assets.Object import ObjectIdentifier, ObjectView
from arena_simulation_setup.tree.World import Level
from arena_simulation_setup.utils.geometry import Pose, Position, Scale

from arena_runtime.shared import WORLD_ENTITY_PREFIX

if TYPE_CHECKING:
    from arena_runtime.env.environment_manager import EnvironmentManager

WORLD_NAME = f"{WORLD_ENTITY_PREFIX}crate"


def _run(level: Level, check: Callable[[EnvironmentManager, dict[str, float]], Awaitable[None]], spawned: list[Obstacle] | None = None) -> None:
    """Spawn a level on the dummy simulator and run `check` with the x of every obstacle the simulator holds, by name, adding every spawned one to `spawned`."""
    from arena_rclpy_mixins.spin import create_executor
    from arena_runtime.acoustics import AcousticsSimulatorRegistry
    from arena_runtime.env.constants import Constants
    from arena_runtime.env.environment_manager import EnvironmentManager
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.humans.noop import NoopHumanSimulator
    from arena_runtime.sim.dummy_simulator import DummySimulator
    from arena_runtime.testing.env_host import env_host

    alive: dict[str, float] = {}

    class Simulator(DummySimulator):
        async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
            assert not alive.keys() & {obstacle.name for obstacle in obstacles}
            alive.update({obstacle.name: obstacle.pose.position.x for obstacle in obstacles})
            if spawned is not None:
                spawned.extend(obstacles)
            return await super().obstacle_spawn(obstacles)

        async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
            alive.update({obstacle.name: obstacle.pose.position.x for obstacle in obstacles if obstacle.name in alive})
            return await super().obstacle_move(obstacles)

        async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
            for obstacle in obstacles:
                alive.pop(obstacle.name, None)
            return await super().obstacle_delete(obstacles)

        async def pedestrian_spawn(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
            assert not alive.keys() & {pedestrian.name for pedestrian in pedestrians}
            alive.update({pedestrian.name: pedestrian.pose.position.x for pedestrian in pedestrians})
            return await super().pedestrian_spawn(pedestrians)

        async def pedestrian_delete(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
            for pedestrian in pedestrians:
                alive.pop(pedestrian.name, None)
            return await super().pedestrian_delete(pedestrians)

    async def main() -> None:
        executor = create_executor()
        node = env_host()
        executor.add_node(node)
        spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
        try:
            realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix="env_0"), level_origins={"0": (0.0, 0.0)})
            sim = Simulator(node=node, namespace=node._namespace, realizer=realizer)
            acoustics = await AcousticsSimulatorRegistry.get(Constants.AcousticsSimulator.NONE, node=node, namespace=node._namespace)
            human = NoopHumanSimulator(node=node, namespace=node._namespace, simulator=sim, realizer=realizer, acoustics=acoustics)
            env = EnvironmentManager(node=node, simulator=sim, human_simulator=human, realizer=realizer)
            await env.spawn_world_obstacles(level)
            await check(env, alive)
        finally:
            node._heartbeat_stop.set()
            executor.shutdown()
            await spin
            node.destroy_node()

    asyncio.run(main())


def _box(tmp_path: Path, model: str, name: str, x: float) -> Obstacle:
    bundle = tmp_path / model
    bundle.mkdir(exist_ok=True)
    (bundle / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": [[-0.2, 0.2], [-0.2, 0.2], [0.0, 0.4]]}))
    return Obstacle(name=name, model=ObjectIdentifier.inline(ObjectView(bundle), name=model), pose=Pose(position=Position(x, 2.0, 0.0)))


def test_same_model_moves_the_world_object_and_puts_it_back(tmp_path: Path) -> None:
    scenario = _box(tmp_path, "crate", "crate", 3.0)

    async def check(env: EnvironmentManager, alive: dict[str, float]) -> None:
        assert alive == {WORLD_NAME: 1.0}
        await env.respawn(lambda: env.spawn_obstacles([scenario]))
        assert alive == {WORLD_NAME: 3.0}
        assert env.node._resolve_semantic_entity("crate") == str(env._realizer.prefix(WORLD_NAME))
        await env.respawn(lambda: env.spawn_obstacles([scenario]))
        assert alive == {WORLD_NAME: 3.0}
        await env.respawn(lambda: env.spawn_obstacles([]))
        assert alive == {WORLD_NAME: 1.0}

    _run(Level(objects=[_box(tmp_path, "crate", WORLD_NAME, 1.0)]), check)


def test_other_model_replaces_the_world_object_while_it_holds_the_name(tmp_path: Path) -> None:
    scenario = _box(tmp_path, "barrel", "crate", 3.0)

    async def check(env: EnvironmentManager, alive: dict[str, float]) -> None:
        await env.respawn(lambda: env.spawn_obstacles([scenario]))
        assert alive == {"crate": 3.0}
        assert env.node._resolve_semantic_entity("crate") == str(env._realizer.prefix("crate"))
        await env.respawn(lambda: env.spawn_obstacles([scenario]))
        assert alive == {"crate": 3.0}
        await env.respawn(lambda: env.spawn_obstacles([]))
        assert alive == {WORLD_NAME: 1.0}
        assert env.node._resolve_semantic_entity("crate") == str(env._realizer.prefix(WORLD_NAME))

    _run(Level(objects=[_box(tmp_path, "crate", WORLD_NAME, 1.0)]), check)


def test_an_episode_object_is_replaced_when_its_model_or_scale_changed(tmp_path: Path) -> None:
    crate, moved, barrel = _box(tmp_path, "crate", "box", 3.0), _box(tmp_path, "crate", "box", 4.0), _box(tmp_path, "barrel", "box", 4.0)
    tall = attrs.evolve(barrel, scale=Scale(1.0, 1.0, 2.0))
    spawned: list[Obstacle] = []

    async def check(env: EnvironmentManager, alive: dict[str, float]) -> None:
        for obstacle in (crate, moved, barrel, barrel, tall):
            await env.respawn(lambda obstacle=obstacle: env.spawn_obstacles([obstacle]))
            assert alive == {"box": obstacle.pose.position.x}
        assert [(obstacle.model.name, obstacle.scale) for obstacle in spawned] == [("crate", None), ("barrel", None), ("barrel", tall.scale)]

    _run(Level(), check, spawned)


def test_an_object_and_a_person_of_the_same_name_replace_each_other(tmp_path: Path) -> None:
    bundle = tmp_path / "walker"
    bundle.mkdir()
    (bundle / "annotation.yaml").write_text("{}")
    shelf = _box(tmp_path, "shelf", "3", 3.0)
    person = DynamicObstacle(name="3", model=HumanIdentifier.inline(HumanView(bundle), name="walker"), pose=Pose(position=Position(5.0, 2.0, 0.0)), waypoints=[])

    async def check(env: EnvironmentManager, alive: dict[str, float]) -> None:
        for _ in range(2):
            await env.respawn(lambda: env.spawn_dynamic_obstacles([person]))
            assert alive == {"3": 5.0}
            await env.respawn(lambda: env.spawn_obstacles([shelf]))
            assert alive == {"3": 3.0}
        await env.respawn(lambda: env.spawn_obstacles([]))
        assert alive == {}

    _run(Level(), check)


def test_world_purge_forgets_the_taken_names(tmp_path: Path) -> None:
    from arena_runtime.humans.utils import ObstacleLayer

    world = _box(tmp_path, "crate", WORLD_NAME, 1.0)

    async def check(env: EnvironmentManager, alive: dict[str, float]) -> None:
        await env.respawn(lambda: env.spawn_obstacles([_box(tmp_path, "barrel", "crate", 3.0)]))
        await env.reset(purge=ObstacleLayer.WORLD)
        assert alive == {}
        await env.spawn_world_obstacles(Level(objects=[world]))
        assert alive == {WORLD_NAME: 1.0}

    _run(Level(objects=[world]), check)
