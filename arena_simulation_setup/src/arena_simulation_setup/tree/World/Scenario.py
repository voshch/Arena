import functools
import itertools
import math
import os
import typing
import warnings
from collections.abc import Iterable, Iterator

import attrs
import yaml

from arena_simulation_setup.shared import DynamicObstacle, EpisodeCondition, Light, Obstacle, Pose, Position, Sound, TaskPhase
from arena_simulation_setup.shared.conditions import Node, check_fields, parse_node
from arena_simulation_setup.shared.pathing import OccupancyGrid
from arena_simulation_setup.shared.ref import CAPS, Ref, Stop
from arena_simulation_setup.shared.task import GoToPhase, LoopPhase
from arena_simulation_setup.tree import Identifier, PathView
from arena_simulation_setup.tree.assets.Animation import AnimationIdentifier, referenced_clips
from arena_simulation_setup.utils.articulation import Articulation
from arena_simulation_setup.utils.cattrs import ArenaConverter, Parseable, Serializable, converter

if typing.TYPE_CHECKING:
    from arena_simulation_setup.tree.World.model import World

ROBOT_KEYS = frozenset({"name", "model", "start", "level", "goal_level", "phases", "conditions"})


@attrs.define
class RobotGoal(Parseable):
    start: Pose = attrs.field(converter=Pose.converter)
    name: str = attrs.field(default="", kw_only=True)
    model: str = attrs.field(default="", kw_only=True)
    level: str = attrs.field(default="")
    start_zone: str = attrs.field(default="")
    goal_level: str = attrs.field(default="")
    phases: list[TaskPhase] = attrs.field(factory=list)
    conditions: list[EpisodeCondition] = attrs.field(factory=list)

    @classmethod
    def parse(cls, obj: dict) -> "RobotGoal":
        if "start" not in obj:
            raise ValueError("robot requires 'start'")
        unknown = sorted(set(obj) - ROBOT_KEYS)
        if unknown:
            raise ValueError(f"robot has unknown keys {unknown}, expected some of {sorted(ROBOT_KEYS)}")
        return cls(
            name=str(obj.get("name", "")),
            model=str(obj.get("model", "")),
            level=str(obj.get("level", "")),
            goal_level=str(obj.get("goal_level", "")),
            start=Pose.parse(obj["start"]),
            start_zone=obj["start"] if isinstance(obj["start"], str) else "",
            phases=[TaskPhase.parse(p) for p in obj.get("phases") or []],
            conditions=[EpisodeCondition.parse(c) for c in obj.get("conditions", [])],
        )

    def phase_list(self) -> list[TaskPhase]:
        return list(self.phases)


@attrs.define
class RegionAssignment:
    type: str = ""  # "source" | "sink"
    polygon: list[Position] = attrs.field(factory=list)  # zone corners (resolved from ref by zone_converter)
    config: dict = attrs.Factory(dict)  # type-specific params


STIMULUS_KEYS = frozenset({"agents", "need", "intensity"})


@attrs.frozen
class StimulusAction(Serializable):
    """Raise `need` by `intensity` on each named pedestrian agent."""

    agents: tuple[str, ...]
    need: str
    intensity: float = 1.0

    def __attrs_post_init__(self) -> None:
        if not self.agents or not all(isinstance(agent, str) and agent for agent in self.agents):
            raise ValueError(f"stimulus 'agents' must be a non-empty list of agent names, got {self.agents!r}")
        if not isinstance(self.need, str) or not self.need:
            raise ValueError(f"stimulus 'need' must be a non-empty string, got {self.need!r}")

    @classmethod
    def parse(cls, value: object) -> "StimulusAction":
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise ValueError(f"a stimulus is a mapping, got {value!r}")
        unknown = sorted(set(value) - STIMULUS_KEYS)
        if unknown:
            raise ValueError(f"stimulus has unknown keys {unknown}, expected some of {sorted(STIMULUS_KEYS)}")
        agents = value.get("agents")
        if not isinstance(agents, list | tuple):
            raise ValueError(f"stimulus 'agents' must be a list of agent names, got {agents!r}")
        need = value.get("need")
        if not isinstance(need, str):
            raise ValueError(f"stimulus 'need' must be a non-empty string, got {need!r}")
        return cls(agents=tuple(agents), need=need, intensity=float(value.get("intensity", 1.0)))

    def serialize(self) -> dict:
        result: dict = {"agents": list(self.agents), "need": self.need}
        if self.intensity != 1.0:
            result["intensity"] = self.intensity
        return result


converter.register_structure_hook(StimulusAction, lambda value, _: StimulusAction.parse(value))


@attrs.define
class TimelineEntry(Parseable):
    """One scenario timeline entry: exactly one trigger (at/every/when) plus `set` and `stimulus` actions, at least one."""

    set: list[dict] = attrs.field(factory=list)
    stimulus: list[StimulusAction] = attrs.field(factory=list)
    at: float | None = None
    every: float | None = None
    offset: float = 0.0
    until: float | None = None
    when: dict | str | None = None

    def __attrs_post_init__(self) -> None:
        triggers = [name for name, value in (("at", self.at), ("every", self.every), ("when", self.when)) if value is not None]
        if len(triggers) != 1:
            raise ValueError(f"timeline entry must set exactly one of 'at', 'every', 'when'; got {triggers}")
        if not self.set and not self.stimulus:
            raise ValueError("timeline entry needs at least one action in 'set' or 'stimulus'")
        self.when_node()

    def when_node(self) -> Node | None:
        """The `when` trigger as a condition node, an `{entity, field, is}` mapping read as an `eq` field test."""
        if self.when is None:
            return None
        if isinstance(self.when, dict) and "entity" in self.when:
            stray = sorted(set(self.when) - {"entity", "field", "is"})
            if stray:
                raise ValueError(f"timeline 'when' of the {{entity, field, is}} form takes no keys {stray}")
            return parse_node({"field": f"{self.when.get('entity')}.{self.when.get('field')}", "eq": self.when.get("is")})
        return parse_node(self.when)

    @classmethod
    def parse(cls, value: object) -> "TimelineEntry":
        if isinstance(value, dict) and "stimulus" in value:
            stimulus = value["stimulus"]
            if not isinstance(stimulus, list):
                raise ValueError(f"timeline entry 'stimulus' must be a list, got {stimulus!r}")
            value = {**value, "stimulus": [StimulusAction.parse(item) for item in stimulus]}
        return super().parse(value)


CALLER_KEYS = ("person", "sound", "period_s", "on_s", "offset_s", "answer_delay_s")
RANDOM_DELAY = "random"  # one draw per answer, uniform over the call period


@attrs.frozen
class Caller(Parseable):
    """A scenario human who calls on and off through one of the scenario's sounds, and answers a call-out if given a delay."""

    person: str
    sound: str
    period_s: float
    on_s: float
    offset_s: float = 0.0
    answer_delay_s: float | typing.Literal["random"] | None = None  # from the end of the call-out, None = never answers

    def __attrs_post_init__(self) -> None:
        for name, value in (("period_s", self.period_s), ("on_s", self.on_s), ("offset_s", self.offset_s), ("answer_delay_s", self.answer_delay_s)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"caller {self.person!r}: {name} must be finite, got {value}")
        if not 0.0 < self.on_s < self.period_s:
            raise ValueError(f"caller {self.person!r}: on_s must lie between 0 and period_s {self.period_s:g}, got {self.on_s:g}")
        if self.offset_s < 0.0:
            raise ValueError(f"caller {self.person!r}: offset_s must be 0 or more, got {self.offset_s:g}")
        if isinstance(self.answer_delay_s, float) and self.answer_delay_s < 0.0:
            raise ValueError(f"caller {self.person!r}: answer_delay_s must be 0 or more, got {self.answer_delay_s:g}")

    @classmethod
    def parse(cls, value: object) -> "Caller":
        if not isinstance(value, dict):
            raise ValueError(f"a caller is a mapping, got {value!r}")
        unknown = sorted(set(value) - set(CALLER_KEYS))
        if unknown:
            raise ValueError(f"caller has unknown keys {unknown}, expected some of {sorted(CALLER_KEYS)}")
        missing = [key for key in CALLER_KEYS[:4] if key not in value]
        if missing:
            raise ValueError(f"caller needs {', '.join(missing)}")
        delay = value.get("answer_delay_s")
        if isinstance(delay, bool) or (isinstance(delay, str) and delay != RANDOM_DELAY):
            raise ValueError(f"caller answer_delay_s must be a number of seconds or {RANDOM_DELAY!r}, got {delay!r}")
        return cls(
            person=str(value["person"]),
            sound=str(value["sound"]),
            period_s=float(value["period_s"]),
            on_s=float(value["on_s"]),
            offset_s=float(value.get("offset_s", 0.0)),
            answer_delay_s=delay if delay is None or delay == RANDOM_DELAY else float(delay),
        )


SCENARIO_FORMAT = "arena-scenario/2"
LEGACY_SCENARIO_FORMAT = "arena-scenario/1"
SCENARIO_KEYS = frozenset({"format", "objects", "humans", "sounds", "lights", "robots", "regions", "callers", "timeline", "conditions"})


@attrs.define
class Scenario:
    objects: list[Obstacle] = attrs.field(factory=list)
    humans: list[DynamicObstacle] = attrs.field(factory=list)
    sounds: list[Sound] = attrs.field(factory=list)
    lights: list[Light] = attrs.field(factory=list)
    robots: list[RobotGoal] = attrs.field(factory=list)
    regions: dict[str, RegionAssignment] = attrs.field(factory=dict)
    callers: list[Caller] = attrs.field(factory=list)
    timeline: list[TimelineEntry] = attrs.field(factory=list)
    conditions: list[EpisodeCondition] = attrs.field(factory=list)

    def __attrs_post_init__(self) -> None:
        names: set[str] = set()
        for light in self.lights:
            if light.spec.ambient:
                raise ValueError(f'scenario light {light.name!r} uses fixture {light.fixture!r}, which belongs in the level lights of the world')
            if light.name in names:
                raise ValueError(f'duplicate scenario light {light.name!r}')
            names.add(light.name)
        robot_names: set[str] = set()
        for robot in self.robots:
            if robot.name and robot.name in robot_names:
                raise ValueError(f'duplicate scenario robot {robot.name!r}')
            robot_names.add(robot.name)
        humans = sorted(human.name for human in self.humans)
        for index, entry in enumerate(self.timeline):
            for stimulus in entry.stimulus:
                for agent in stimulus.agents:
                    if agent not in humans:
                        raise ValueError(f'timeline[{index}]: stimulus {stimulus.need!r} names agent {agent!r}, which is not a scenario human, expected one of {humans}')
        self._check_callers()

    def _check_callers(self) -> None:
        for key, listed, known in (
            ("person", [caller.person for caller in self.callers], sorted(human.name for human in self.humans)),
            ("sound", [caller.sound for caller in self.callers], sorted(sound.name for sound in self.sounds)),
        ):
            for index, name in enumerate(listed):
                if name not in known:
                    raise ValueError(f"callers[{index}]: {key} {name!r} is not in the scenario, expected one of {known}")
                if name in listed[:index]:
                    raise ValueError(f"callers[{index}]: names the {key} {name!r} twice")
        entities = {**{item.name: "an object" for item in self.objects}, **{light.name: "a light" for light in self.lights}, **{sound.name: "a sound" for sound in self.sounds}}
        for index, caller in enumerate(self.callers):
            if caller.person in entities:
                raise ValueError(f"callers[{index}]: person {caller.person!r} is also {entities[caller.person]}, one name carries one semantic entity")
        for sound in self.sounds:
            if any(caller.sound == sound.name for caller in self.callers) and not any(cfg.name == "sounding" for cfg in sound.semantics):
                raise ValueError(f"callers: the sound {sound.name!r} has no sounding to switch, give it the sound preset")
        owned = {caller.sound for caller in self.callers}
        for index, entry in enumerate(self.timeline):
            for action in entry.set:
                if action.get("entity") in owned and action.get("field") == "sounding":
                    raise ValueError(f"timeline[{index}]: switches the sound {action['entity']!r}, which its caller already does")


def _articulations(objects: Iterable[Obstacle]) -> dict[str, Articulation]:
    """Articulation of every object whose model resolves to an articulated object, by object name, a later object of a name replacing an earlier one."""
    found: dict[str, Articulation] = {}
    for obj in objects:
        try:
            articulation = obj.model.resolve_sync().articulation
        except (FileNotFoundError, ValueError):
            articulation = None
        if articulation is not None:
            found[obj.name] = articulation
        else:
            found.pop(obj.name, None)
    return found


def condition_sites(scenario: Scenario) -> Iterator[tuple[str, Node]]:
    """Every condition node of a scenario with the path it was authored at."""

    def phases(prefix: str, items: Iterable[TaskPhase]) -> Iterator[tuple[str, Node]]:
        for index, phase in enumerate(items):
            until = phase.until_node
            if until is not None:
                yield f"{prefix}[{index}].until", until
            for c_index, condition in enumerate(phase.conditions):
                yield from clause(f"{prefix}[{index}].conditions[{c_index}]", condition)
            if phase.ref is not None:
                yield from ref(f"{prefix}[{index}].ref", phase.ref)
            if isinstance(phase, LoopPhase):
                yield from phases(f"{prefix}[{index}].loop", phase.phases)

    def ref(prefix: str, value: Ref) -> Iterator[tuple[str, Node]]:
        for cap in CAPS:
            blocks = value.blocks(cap)
            for b_index, block in enumerate(blocks):
                site = f"{prefix}.{cap}" if len(blocks) == 1 else f"{prefix}.{cap}[{b_index}]"
                for e_index, event in enumerate(block.events):
                    if event.when_node is not None:
                        yield f"{site}.events[{e_index}].when", event.when_node
                    for a_index, action in enumerate(event.do):
                        if isinstance(action, Stop) and action.until_node is not None:
                            yield f"{site}.events[{e_index}].do[{a_index}].until", action.until_node

    def clause(path: str, condition: EpisodeCondition) -> Iterator[tuple[str, Node]]:
        yield f"{path}.p", condition.p_node
        if condition.q_node is not None:
            yield f"{path}.q", condition.q_node

    for index, condition in enumerate(scenario.conditions):
        yield from clause(f"conditions[{index}]", condition)
    for index, entry in enumerate(scenario.timeline):
        when = entry.when_node()
        if when is not None:
            yield f"timeline[{index}].when", when
    for index, robot in enumerate(scenario.robots):
        yield from phases(f"robots[{index}].phases", robot.phases)
        for c_index, condition in enumerate(robot.conditions):
            yield from clause(f"robots[{index}].conditions[{c_index}]", condition)


def _timeline_value(raw: object) -> str | None:
    """A timeline set value as the runtime applies it, None for a value it draws at fire time."""
    if isinstance(raw, bool):
        return "true" if raw else "false"
    value = str(raw)
    return None if value == "random" or ".." in value else value


def unnamed_model_problems(scenario: Scenario) -> list[str]:
    """Every object and human whose model has an empty name, by its entry."""
    return [f"{label}[{index}] {entity.name!r}: model {entity.model.shortname!r} names no asset, its name is empty" for label, entities in (("objects", scenario.objects), ("humans", scenario.humans)) for index, entity in enumerate(entities) if not entity.model.name]


def _goto_poses(prefix: str, phases: Iterable[TaskPhase]) -> Iterator[tuple[str, Pose]]:
    """Every pose authored as numbers in a goto with its path, loop bodies included."""
    for index, phase in enumerate(phases):
        if isinstance(phase, LoopPhase):
            yield from _goto_poses(f"{prefix}[{index}].loop", phase.phases)
        elif isinstance(phase, GoToPhase) and phase.pose is not None and not phase.pose_zone:
            yield f"{prefix}[{index}].goto", phase.pose


def floor_problems(scenario: Scenario, world: "World") -> list[str]:
    """Every robot start and goto pose off the map or in a wall of its level, a goto passing on the start's or the goal's level."""
    grids: dict[str, OccupancyGrid] = {}

    def problem(position: Position, level: str) -> str | None:
        if level not in grids:
            free, (ox, oy) = world.levels[level].render_grid()
            grids[level] = OccupancyGrid(occupied=free == 0, res=0.05, ox=ox, oy=oy)
        grid = grids[level]
        rows, cols = grid.shape
        if not (grid.ox <= position.x < grid.ox + cols * grid.res and grid.oy <= position.y < grid.oy + rows * grid.res):
            return f"({position.x:g}, {position.y:g}) is off the map of level {level!r}, which spans x {grid.ox:g} to {grid.ox + cols * grid.res:g} and y {grid.oy:g} to {grid.oy + rows * grid.res:g}"
        return f"({position.x:g}, {position.y:g}) is in a wall of level {level!r}" if grid.occupied[grid.cell((position.x, position.y))] else None

    problems: list[str] = []
    for index, robot in enumerate(scenario.robots):
        start = robot.level or world.level_ids[0]
        levels = list(dict.fromkeys([robot.goal_level or start, start]))
        if any(level not in world.levels for level in levels):
            continue
        sites = [] if robot.start_zone else [(f"robots[{index}].start", robot.start, [start])]
        sites += [(path, pose, levels) for path, pose in _goto_poses(f"robots[{index}].phases", robot.phases)]
        for path, pose, candidates in sites:
            found = [problem(pose.position, level) for level in candidates]
            if all(found):
                problems.append(f"{path}: {found[0]}")
    return problems


def articulation_problems(scenario: Scenario, world_objects: Iterable[Obstacle] = ()) -> list[str]:
    """The `joints`, condition fields and timeline sets that the articulated objects of a scenario and its world, by authored name, do not have or refuse."""
    world_objects = list(world_objects)
    articulations = _articulations([*world_objects, *scenario.objects])
    if not articulations:
        return []
    problems: list[str] = []
    for label, objects in (("objects", scenario.objects), ("world objects", world_objects)):
        for index, obj in enumerate(objects):
            articulation = articulations.get(obj.name)
            if articulation is None or obj.joints is None:
                continue
            try:
                articulation.resolve(obj.joints)
            except ValueError as exc:
                problems.append(f"{label}[{index}] {obj.name!r} joints: {exc}")
    names = {name: frozenset(articulation.field_names()) for name, articulation in articulations.items()}
    problems.extend(f"{path}: {problem}" for path, node in condition_sites(scenario) for problem in check_fields(node, names.get))
    for index, entry in enumerate(scenario.timeline):
        for s_index, action in enumerate(entry.set):
            articulation = articulations.get(str(action.get("entity", "")))
            if articulation is None:
                continue
            value = _timeline_value(action.get("value"))
            if value is None:
                continue
            try:
                articulation.target_for(str(action.get("field", "")), value, articulation.initial())
            except ValueError as exc:
                problems.append(f"timeline[{index}].set[{s_index}]: {exc}")
    return problems


def parse_scenario(raw: object, c: ArenaConverter = converter) -> Scenario:
    """A Scenario from the mapping of a format 2 scenario.yaml."""
    if not isinstance(raw, dict):
        raise ValueError(f"a scenario is a mapping, got {raw!r}")
    if raw.get("format") != SCENARIO_FORMAT:
        raise ValueError(f"format: expected {SCENARIO_FORMAT!r}, got {raw.get('format')!r}")
    unknown = sorted(set(raw) - SCENARIO_KEYS)
    if unknown:
        raise ValueError(f"unknown keys {unknown}, expected some of {sorted(SCENARIO_KEYS)}")
    fields: dict = {}
    for key, kind in (("objects", Obstacle), ("humans", DynamicObstacle), ("sounds", Sound), ("lights", Light), ("callers", Caller), ("timeline", TimelineEntry), ("conditions", EpisodeCondition)):
        items = raw.get(key) or []
        parsed = []
        for index, item in enumerate(items):
            try:
                parsed.append(c.structure(item, kind))
            except Exception as exc:
                raise ValueError(f"{key}[{index}]: {exc}") from exc
        fields[key] = parsed
    robots = []
    for index, item in enumerate(raw.get("robots") or []):
        try:
            robots.append(c.structure(item, RobotGoal))
        except Exception as exc:
            raise ValueError(f"robots[{index}]: {exc}") from exc
    fields["robots"] = robots
    fields["regions"] = c.structure(raw.get("regions") or {}, dict[str, RegionAssignment])
    return Scenario(**fields)


def upgrade_scenario(raw: object) -> tuple[dict, list[str]]:
    """A format 2 scenario mapping and the upgrade warnings for a format 1 scenario mapping."""
    from .legacy import _Upgrade

    if not isinstance(raw, dict):
        raise ValueError(f"a scenario is a mapping, got {raw!r}")
    up = _Upgrade()
    raw = dict(raw)
    raw.pop("format", None)
    wrapper = raw.pop("obstacles", None) or {}
    statics = [*(raw.pop("static", None) or []), *(wrapper.get("static") or []), *(wrapper.get("interactive") or [])]
    dynamics = [*(raw.pop("dynamic", None) or []), *(wrapper.get("dynamic") or [])]
    out: dict = {"format": SCENARIO_FORMAT}
    objects = []
    for index, item in enumerate(statics):
        level = item.get("level_id")
        obj = up.obj(f"static[{index}]", item)
        if level:
            obj["level"] = str(level)
        objects.append(obj)
    if objects:
        out["objects"] = objects
    humans = [up.human(item, keep_level=True) for item in dynamics]
    if humans:
        out["humans"] = humans
    if raw.get("sounds"):
        out["sounds"] = [up.sound(f"sounds[{index}]", item) for index, item in enumerate(raw.pop("sounds"))]
    if raw.get("lights"):
        out["lights"] = [up.light(item) for item in raw.pop("lights")]
    robots = []
    for item in raw.pop("robots", None) or []:
        robot = dict(item)
        if "start_floor" in robot:
            robot["level"] = robot.pop("start_floor")
        if "goal_floor" in robot:
            robot["goal_level"] = robot.pop("goal_floor")
        goal = robot.pop("goal", None)
        via = robot.pop("via", None)
        if goal is not None and not robot.get("phases"):
            robot["phases"] = [{"goto": goal, **({"via": via} if via else {})}]
        elif via:
            up.warn(f"robot via {via!r} applies only to a robot goal without phases, dropped")
        for key in ("level", "goal_level"):
            if key in robot and not robot[key]:
                robot.pop(key)
        robots.append(robot)
    if robots:
        out["robots"] = robots
    for key in ("regions", "timeline", "conditions"):
        if raw.get(key):
            out[key] = raw.pop(key)
    for key in ("sounds", "lights", "regions", "timeline", "conditions"):
        raw.pop(key, None)
    if raw:
        up.warn(f"dropped scenario keys {sorted(raw)} that format 2 does not know")
    return out, up.warnings


class ScenarioView(PathView):
    world_name: str = ""

    _names: typing.ClassVar[Iterable[str]] = [
        "scenario.yaml",
        "scenario.json",
    ]

    @functools.cached_property
    def scenario_path(self) -> str:
        """
        Get the path to the scenario file.
        """
        prefix = functools.partial(os.path.join, self.path)
        scenario = next((p for p in map(prefix, self._names) if os.path.isfile(p)), prefix(next(iter(self._names))))
        return scenario

    def read(self) -> dict:
        """The format 2 mapping of the scenario on disk, format 1 upgraded."""
        with open(self.scenario_path) as f:
            raw = yaml.safe_load(f)
        if isinstance(raw, dict) and "format" in raw:
            return raw
        upgraded, _ = upgrade_scenario(raw)
        warnings.warn(f"scenario {self.scenario_path} is in format 1, migrate it with touch_world --migrate", DeprecationWarning, stacklevel=2)
        return upgraded

    def migrate(self) -> list[str]:
        """Rewrite a format 1 scenario in place as format 2 `scenario.yaml`. Returns the upgrade warnings, empty for a format 2 one."""
        from .write import to_yaml

        with open(self.scenario_path) as f:
            raw = yaml.safe_load(f)
        if isinstance(raw, dict) and "format" in raw:
            return []
        upgraded, notes = upgrade_scenario(raw)
        target = os.path.join(self.path, "scenario.yaml")
        with open(target, "w") as f:
            f.write(to_yaml(upgraded))
        if self.scenario_path != target:
            os.remove(self.scenario_path)
        return notes

    def identifiers(self, converter: ArenaConverter = converter) -> Iterable[Identifier]:
        """Every asset this scenario references, sounds and animation clips included, under the given zone converter."""
        from arena_simulation_setup.tree.assets.Sound import SoundIdentifier

        scenario = self.load(converter=converter)
        for obstacle in itertools.chain(scenario.objects, scenario.humans):
            yield obstacle.model
        for sound in scenario.sounds:
            yield SoundIdentifier.parse(sound.asset_id)
        for obstacle in scenario.humans:
            for name in self.agent_clips(obstacle.agent):
                yield AnimationIdentifier.parse(name)

    def agent_clips(self, agent: object) -> Iterator[str]:
        """Clip names an agent entry plays, from its inline config and the scenario-local agent file it names."""
        if not isinstance(agent, dict):
            return
        yield from referenced_clips(agent)
        agent_type = agent.get('agent_type')
        if isinstance(agent_type, str) and ('/' in agent_type or agent_type.endswith('.yaml')):
            with open(self.path / agent_type) as f:
                yield from referenced_clips(yaml.safe_load(f))

    def load(self, converter: ArenaConverter = converter) -> Scenario:
        try:
            scenario = parse_scenario(self.read(), converter)
        except Exception as exc:
            raise RuntimeError(f"Scenario {self.scenario_path}: {exc}") from exc
        for obj in itertools.chain(scenario.objects, scenario.humans):
            obj.included_from = self.path
        return scenario
