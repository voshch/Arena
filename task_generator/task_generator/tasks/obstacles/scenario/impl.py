import asyncio
import math
import typing

import attrs
import numpy as np
from arena_rclpy_mixins.params import ParamHandle
from arena_runtime.env.task_api import Stop
from arena_runtime.shared import WORLD_ENTITY_PREFIX, DynamicObstacle, Obstacle, Position, Region
from arena_simulation_setup.shared.lane import shift_lane_points
from arena_simulation_setup.tree.assets.Animation import AnimationIdentifier
from arena_simulation_setup.tree.World import WorldIdentifier, anchor_light, point_scenario_assets
from arena_simulation_setup.tree.World.Scenario import Scenario, ScenarioView, articulation_problems
from arena_simulation_setup.utils.articulation import Box

from task_generator.tasks.mode import TaskModeKwargs
from task_generator.tasks.obstacles import Obstacles, RobotStarts, TM_Obstacles
from task_generator.tasks.obstacles._itinerary import attach_itinerary
from task_generator.tasks.obstacles._validation import make_is_valid
from task_generator.tasks.obstacles.scenario import ScenarioParams
from task_generator.tasks.placement import resolve_on


class TM_Scenario(TM_Obstacles):
    _params: ScenarioParams
    _config: ParamHandle[str]

    async def reset(self, *, seed: int, robots: RobotStarts | None = None) -> Obstacles:
        scenario_name = self._config.value
        await self._ctx.environment_manager.configure_contact(self._params.CONTACT_MODE.value, self._params.STANDING_DISTANCE.value)
        await self._ctx.environment_manager.configure_gestures(self._params.GESTURE_MODE.value)
        world_description = self._ctx.world_manager.world_compacted()

        is_valid = make_is_valid(self._ctx.world_manager.map, self._ctx.conf.SAFE_DIST.value)

        rng = self._ctx.conf.RNG.stream("obstacles", "scenario")
        zone_conv = world_description.zone_converter(rng, is_valid=is_valid)

        scenario_view = WorldIdentifier(self._ctx.world_manager.loaded_world).resolve_sync().scenario(scenario_name).resolve_sync()
        point_scenario_assets(scenario_view.path)
        scenario = scenario_view.load(converter=zone_conv)

        placement_rng = self._ctx.conf.RNG.stream("obstacles", "scenario", "placement")
        scenario.resolve_placements(
            rng=placement_rng,
            robots=robots,
            zones=world_description.point_resolver(placement_rng, is_valid=is_valid).resolve,
            is_valid=self._placement_validator(robots),
        )
        scenario.objects = await self._place_on_volumes(scenario.objects, rng)
        self.scenario = scenario
        self.lights = [anchor_light(light, scenario.objects) for light in scenario.lights]
        await self._check_clips(scenario_view, scenario)
        self._ctx.environment_manager.check_stimuli(scenario_view.path.name, scenario.humans, scenario.timeline)
        await self._check_articulations(scenario_view, scenario)

        regions = [
            Region(
                name=name,
                type=r.type,
                polygon=list(r.polygon),
                config=self._region_config(r.config, r.polygon),
                included_from=scenario_view.path,
            )
            for name, r in scenario.regions.items()
        ]
        await self._ctx.environment_manager.setup_regions(regions)

        self._ctx.episode.register_timeline(scenario.timeline, seed)
        self._ctx.episode.register_conditions(scenario.conditions)
        height = self._params.SEES_OCCLUDER_HEIGHT.value
        self._ctx.episode.register_occluder_height(height if height >= 0.0 else None)

        return scenario.resolved_objects, [self._with_itinerary(obstacle) for obstacle in scenario.humans]

    def _placement_validator(self, robots: RobotStarts | None) -> typing.Callable[[Obstacle, typing.Sequence[Obstacle]], bool]:
        """Reject a candidate whose footprint overlaps a robot or an earlier placement.

        Two placements overlap only if their XY discs and their map-frame z
        ranges both overlap: a cube resting on a tabletop is clear, two cubes
        on the same floor are not. Robots are checked in XY only; a robot
        manager has no height, and these placements are floor objects. An
        asset without an annotated extent keeps the old XY-only verdict.
        """
        starts = robots or {}
        extents: dict[str, Box | None] = {}

        def extent(obstacle: Obstacle) -> Box | None:
            name = obstacle.model.name
            if name not in extents:
                extents[name] = obstacle.model.resolve_sync().extent
            return extents[name]

        def radius(obstacle: Obstacle) -> float:
            box = extent(obstacle)
            return 0.0 if box is None else max(math.hypot(x, y) for x in box[0] for y in box[1])

        def z_span(obstacle: Obstacle) -> tuple[float, float] | None:
            box = extent(obstacle)
            if box is None:
                return None
            heights = [(obstacle.pose * Position(x, y, z)).z for x in box[0] for y in box[1] for z in box[2]]
            return min(heights), max(heights)

        def overlaps(a: Obstacle, b: Obstacle) -> bool:
            pa, pb = a.pose.position, b.pose.position
            if math.hypot(pa.x - pb.x, pa.y - pb.y) >= radius(a) + radius(b):
                return False
            a_span, b_span = z_span(a), z_span(b)
            if a_span is None or b_span is None:
                return True
            return min(a_span[1], b_span[1]) - max(a_span[0], b_span[0]) > 1e-6

        def is_valid(obstacle: Obstacle, placed: typing.Sequence[Obstacle]) -> bool:
            if any(overlaps(obstacle, earlier) for earlier in placed):
                return False
            position = obstacle.pose.position
            for name, pose in starts.items():
                manager = self._ctx.robots.get(name)
                if manager is not None and math.hypot(position.x - pose.position.x, position.y - pose.position.y) < manager.radius + radius(obstacle):
                    return False
            return True

        return is_valid

    async def _place_on_volumes(self, objects: list[Obstacle], rng: np.random.Generator) -> list[Obstacle]:
        """The scenario objects with each `on` one resting on a place volume of its target."""
        if all(obj.on is None for obj in objects):
            return objects
        realizer = self._ctx.realizer
        world_objects = [attrs.evolve(obj, name=obj.name.removeprefix(WORLD_ENTITY_PREFIX), level=realizer.placement_level(obj.placement_zone, obj.level, level_id)) for level_id, level in self._ctx.world_manager.world.levels.items() for obj in level.objects]
        return await resolve_on(objects, world_objects, rng, lambda obj: realizer.placement_level(obj.placement_zone, obj.level))

    def _region_config(self, config: dict, polygon: typing.Sequence[Position]) -> dict:
        """Region config with its lane points moved from level-local to the map frame."""
        if config.get("lane") is None:
            return config
        cx = sum(p.x for p in polygon) / len(polygon)
        cy = sum(p.y for p in polygon) / len(polygon)
        dx, dy = self._ctx.realizer.get_level_origin(self._ctx.world_manager.level_of_point(cx, cy))
        return shift_lane_points(config, dx, dy)

    def _with_itinerary(self, obstacle: DynamicObstacle) -> DynamicObstacle:
        """Attach waypoint dwell and explicit elevator rides."""
        wm = self._ctx.world_manager
        realizer = self._ctx.realizer

        def elevator_ride(name: str, toward: Position | None) -> Stop | None:
            try:
                hop = wm.elevator_hop(name, toward=toward)
            except ValueError as e:
                self._logger.warning(f"{obstacle.name}: {e}")
                return None
            return Stop(x=hop.board_position.x, y=hop.board_position.y, ride=True, elevator=hop.board_name, target=hop.target)

        try:
            return attach_itinerary(
                obstacle,
                level_origin=realizer.get_level_origin,
                placement=lambda zone, level: realizer.placement_level(zone, level, obstacle.level),
                elevator_ride=elevator_ride,
                warn=self._logger.warning,
            )
        except (KeyError, ValueError) as e:
            self._logger.error(f"{obstacle.name}: itinerary ignored: {e}")
            return obstacle

    async def _check_clips(self, scenario_view: ScenarioView, scenario: Scenario) -> None:
        """Resolve the clips the scenario's agents play and warn about the ones that will not."""
        try:
            names = sorted({name for obstacle in scenario.humans for name in scenario_view.agent_clips(obstacle.agent)})
        except OSError as e:
            self._logger.warning(f"scenario {scenario_view.path.name}: could not read an agent file to check its clips: {e}")
            return
        found = await asyncio.gather(*(AnimationIdentifier.parse(name).resolve_path() for name in names), return_exceptions=True)
        missing = [name for name, path in zip(names, found, strict=True) if isinstance(path, Exception)]
        if missing:
            self._logger.warning(f"scenario {scenario_view.path.name}: animation clips not found, agents will skip them: {missing} (arena asset find animation <name>)")

    async def _check_articulations(self, scenario_view: ScenarioView, scenario: Scenario) -> None:
        """Raise ValueError naming the scenario for `joints`, condition fields and timeline sets its or the world's articulated objects refuse, once per world and scenario."""
        key = (str(self._ctx.world_manager.loaded_world), str(scenario_view.path))
        if key in self._articulations_checked:
            return
        world_objects = [attrs.evolve(obj, name=obj.name.removeprefix(WORLD_ENTITY_PREFIX)) for level in self._ctx.world_manager.world.levels.values() for obj in level.objects]
        problems = await asyncio.to_thread(articulation_problems, scenario, world_objects)
        if problems:
            raise ValueError(f"scenario {scenario_view.path.name!r}: {'; '.join(problems)}")
        self._articulations_checked.add(key)

    def __init__(self, **kwargs: typing.Unpack[TaskModeKwargs]) -> None:
        TM_Obstacles.__init__(self, **kwargs)
        self.scenario: Scenario | None = None
        self._articulations_checked: set[tuple[str, str]] = set()

        self._params = ScenarioParams(self.node, namespace=self.namespace())
        self._config = self._params.FILE
