import asyncio
import contextlib
import json
import os
import typing
from collections.abc import Callable, Sequence

import arena_robots.SetupFile as robot_setup
import arena_runtime_msgs.msg
import attrs
import diagnostic_msgs.msg
import geometry_msgs.msg
from arena_rclpy_mixins.params import declare
from arena_rclpy_mixins.shared import Namespace
from arena_robots.assembly import ResolvedAssembly
from arena_robots.caps import RobotCaps
from arena_robots.inline import parse_inline_override

from arena_runtime._node import NodeInterface
from arena_runtime.env.environment_manager import EnvironmentManager
from arena_runtime.env.task_layer import FleetEntry
from arena_runtime.ideal import active_parts
from arena_runtime.node_params import NodeParams
from arena_runtime.shared import Pose, Position, Robot, env_limits

from .robot_manager import RobotManager

_AUTO_TOKEN = "auto"
_ARENA_DEFAULT_ROBOT = "jackal"
_NODE_PATHS_POLL = 0.1


def split_robot_arg(value: str) -> list[str]:
    """Comma-split `robot:=` at bracket depth 0, dropping blank tokens."""
    tokens: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in value:
        if ch == '[':
            depth += 1
            current.append(ch)
        elif ch == ']':
            depth -= 1
            current.append(ch)
        elif ch == ',' and depth == 0:
            tokens.append(''.join(current))
            current = []
        else:
            current.append(ch)
    tokens.append(''.join(current))
    return [t.strip() for t in tokens if t.strip()]


def _extract_bracket(s: str, entry: str) -> tuple[str, str | None]:
    """Split `s` into (prefix, bracket-body) on its outermost `[...]`, or (s, None) if bracket-free.

    Raises on unmatched `]`, unbalanced `[`, or junk after the closing `]`.
    """
    open_idx = s.find('[')
    if open_idx == -1:
        if ']' in s:
            raise RuntimeError(f"robot entry {entry!r}: unmatched ']' in {s!r}")
        return s, None
    depth = 0
    close_idx = -1
    for i in range(open_idx, len(s)):
        if s[i] == '[':
            depth += 1
        elif s[i] == ']':
            depth -= 1
            if depth == 0:
                close_idx = i
                break
    if close_idx == -1:
        raise RuntimeError(f"robot entry {entry!r}: unbalanced brackets in {s!r}")
    if close_idx != len(s) - 1:
        raise RuntimeError(f"robot entry {entry!r}: trailing content after ']' in {s!r}")
    return s[:open_idx], s[open_idx + 1 : close_idx]


def desugar_robot_entry(entry: str) -> dict:
    """Desugar one `robot:=` entry (`model` or `model[items]`) into a Config.parse-ready dict."""
    stripped = entry.strip()
    model, body = _extract_bracket(stripped, stripped)
    result: dict = {'robot': model}
    if body is None:
        return result

    for item in split_robot_arg(body):
        key, sep, value = item.partition('=')
        if not sep:
            try:
                count = int(item)
            except ValueError:
                raise RuntimeError(f"robot entry {entry!r}: unknown token {item!r}, expected an integer count or key=value") from None
            if 'count' in result:
                raise RuntimeError(f"robot entry {entry!r}: duplicate count in {item!r}")
            result['count'] = count
            continue

        key = key.strip()
        value = value.strip()
        value_prefix, value_body = _extract_bracket(value, entry)
        if value_body is None or value_prefix:
            parsed_value: str | list[str] = value
        else:
            parsed_value = [v.strip() for v in split_robot_arg(value_body)]

        cap, dot, tail = key.partition('.')
        if dot and cap and tail != 'adapter':
            if key in result:
                raise RuntimeError(f"robot entry {entry!r}: duplicate cap override {key!r}")
            try:
                result[key] = parse_inline_override(parsed_value)
            except ValueError as e:
                raise RuntimeError(f"robot entry {entry!r}: {e}") from e
            continue

        if key in result:
            existing = result[key] if isinstance(result[key], list) else [result[key]]
            addition = parsed_value if isinstance(parsed_value, list) else [parsed_value]
            result[key] = existing + addition
        else:
            result[key] = parsed_value

    return result


def _cap_instances(resolved: ResolvedAssembly | None, cap: str) -> list[tuple[str, str]]:
    """(mount, variant) per placement of type `cap`, one empty pair when unplaced."""
    if resolved is not None:
        placed = [(p.mount.name, p.variant) for p in resolved.placements if p.type == cap]
        if placed:
            return placed
    return [('', '')]


def _physical_params(manager: RobotManager) -> list[diagnostic_msgs.msg.KeyValue]:
    """`robot_radius` and, when the caps state a mass, `robot_mass_kg` with its `robot_base_mass_kg`, `robot_components_mass_kg` and `robot_payload_mass_kg` split."""
    params = [diagnostic_msgs.msg.KeyValue(key='robot_radius', value=str(manager.radius))]
    if manager.body.mass is not None:
        mass = manager.caps.mass_split()
        params.extend(
            [
                diagnostic_msgs.msg.KeyValue(key='robot_mass_kg', value=str(mass['total'])),
                diagnostic_msgs.msg.KeyValue(key='robot_base_mass_kg', value=str(mass['base'])),
                diagnostic_msgs.msg.KeyValue(key='robot_components_mass_kg', value=str(mass['components'])),
                diagnostic_msgs.msg.KeyValue(key='robot_payload_mass_kg', value=str(mass['payload'])),
            ]
        )
    return params


def _morphology_params(robot: Robot, caps: RobotCaps) -> list[diagnostic_msgs.msg.KeyValue]:
    """Resolved morphology (type@mount: variant, `param:` xacro args) when assembled, raw parts otherwise, one `cap:<path>` entry per effective cap override, then `caps:hash` of the effective caps."""
    resolved = robot.resolved_assembly
    if resolved is not None:
        from arena_robots.fleet import placement_params  # noqa: PLC0415

        params = [diagnostic_msgs.msg.KeyValue(key=f'{p.type}@{p.mount.name}', value=p.variant) for p in resolved.placements]
        params.extend(diagnostic_msgs.msg.KeyValue(key=key, value=value) for key, value in placement_params(resolved).items())
    else:
        params = [diagnostic_msgs.msg.KeyValue(key=ptype, value=str(values)) for ptype, values in robot.parts.items()]
    params.extend(diagnostic_msgs.msg.KeyValue(key=f'cap:{path}', value=json.dumps(value)) for path, value in caps.all_overrides.items())
    params.append(diagnostic_msgs.msg.KeyValue(key='caps:hash', value=caps.caps_hash()))
    return params


@attrs.define(frozen=True)
class _Readiness:
    """Per-robot submodule readiness from the source-tree arena_robots/.gitmodules."""

    ready: frozenset[str]
    pending: dict[str, frozenset[str]]  # robot -> uninitialized submodule paths
    components_pending: dict[str, frozenset[str]] = attrs.field(factory=dict)  # <type>/<variant> -> uninitialized submodule paths


_READINESS_CACHE: _Readiness | None = None


def _autoselect_dispatch() -> dict[str, str]:
    """Map mobile.kind -> ROS param key holding the planner name."""
    return {"drl": "robot.mobile.planner", "vla": "robot.mobile.planner"}


def _robot_readiness() -> _Readiness | None:
    """Per-robot submodule readiness, or None when detection isn't possible
    (no git, no .gitmodules); callers treat None as "don't filter" so out-of-tree
    workflows still resolve. The robot -> submodule tags live in the SDK's
    arena_robots/.gitmodules with SDK-relative paths; we prefix arena_robots/ so
    they match the Arena-root-relative paths from `git submodule status --recursive`."""
    global _READINESS_CACHE
    if _READINESS_CACHE is not None:
        return _READINESS_CACHE
    import configparser  # noqa: PLC0415
    import pathlib  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    from arena_robots.catalog import Catalog  # noqa: PLC0415

    here = pathlib.Path(__file__).resolve()
    arena = next((p for p in here.parents if (p / "arena_robots").is_dir() and (p / ".gitmodules").is_file()), None)
    if arena is None:
        return None
    gitmodules = arena / "arena_robots" / ".gitmodules"
    if not gitmodules.is_file():
        return None
    status = subprocess.run(
        ["git", "--no-optional-locks", "submodule", "status", "--recursive"],
        cwd=arena,
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0:
        return None
    uninit_paths = {line[1:].split()[1] for line in status.stdout.splitlines() if line.startswith("-")}
    cp = configparser.ConfigParser()
    cp.read(gitmodules)
    robot_to_paths: dict[str, set[str]] = {}
    component_to_paths: dict[str, set[str]] = {}
    for section in cp.sections():
        path = cp[section].get("path")
        if not path:
            continue
        full_path = f"arena_robots/{path}"
        for name in cp[section].get("robot", "").split():
            robot_to_paths.setdefault(name, set()).add(full_path)
        for ref in cp[section].get("component", "").split():
            component_to_paths.setdefault(ref, set()).add(full_path)
    catalog = Catalog()
    for ref, paths in list(component_to_paths.items()):
        component_type, _, component_variant = ref.partition("/")
        try:
            variants = catalog.get(component_type, component_variant).variants
        except RuntimeError:
            variants = []
        for variant in variants:
            component_to_paths.setdefault(f"{component_type}/{variant}", set()).update(paths)
    all_robots = {p.name for p in (arena / "arena_robots" / "arena_robots" / "robots").iterdir() if p.is_dir()}
    ready: set[str] = set()
    pending: dict[str, frozenset[str]] = {}
    for r in all_robots:
        missing = {p for p in robot_to_paths.get(r, ()) if p in uninit_paths}
        if missing:
            pending[r] = frozenset(missing)
        else:
            ready.add(r)
    components_pending = {ref: frozenset(missing) for ref, paths in component_to_paths.items() if (missing := paths & uninit_paths)}
    _READINESS_CACHE = _Readiness(ready=frozenset(ready), pending=pending, components_pending=components_pending)
    return _READINESS_CACHE


def _ready_robot_names() -> frozenset[str] | None:
    """Robot names whose submodules are all initialized, or None when undetectable."""
    readiness = _robot_readiness()
    return readiness.ready if readiness is not None else None


def _initialpose_generator(x: float, y: float, d: float):
    """Generate initial poses for the robot.

    Args:
        x (float): The initial x position.
        y (float): The initial y position.
        d (float): The distance between poses.

    Yields:
        Pose: The initial pose for the robot.
    """
    while True:
        yield Pose(Position(x=x, y=y))
        y += d


@attrs.frozen
class _RobotDiff:
    """Change to robot configurations to execute."""

    to_remove: list[str] = attrs.field(factory=list)
    to_add: dict[str, Robot] = attrs.field(factory=dict)
    to_update: dict[str, Robot] = attrs.field(factory=dict)


class RobotsManager(NodeInterface):
    """Dynamically loads and manages multiple robots via ROS.

    Args:
        environment_manager (EnvironmentManager): The environment manager.
    """

    _initialpose: typing.Generator
    _diff: _RobotDiff

    @property
    def managers(self) -> dict[str, RobotManager]:
        return self._managers

    @contextlib.contextmanager
    def provide_node_paths(self, paths: set[str]):
        """Context manager to provide node paths.

        Args:
            paths (set[str]): The set to populate with node paths.

        Yields:
            asyncio.Task: The task that populates the node paths.
        """
        t: asyncio.Task | None = None
        try:

            async def task():
                while True:
                    latest = self.node.get_node_names_and_namespaces()
                    paths.update(os.path.join(ns, name) for name, ns in latest)
                    await asyncio.sleep(_NODE_PATHS_POLL)

            t = asyncio.create_task(task())
            yield t
        finally:
            if t and not t.done():
                t.cancel()

    def _resolve_auto(self) -> str:
        dispatch = _autoselect_dispatch()
        log = self.node.get_logger()

        mobile_kind = str(self.node.conf.Robot.MOBILE_ADAPTER.value)
        if not mobile_kind or mobile_kind not in dispatch:
            log.warning(f"arena: auto-robot fallback={_ARENA_DEFAULT_ROBOT!r}: mobile_adapter={mobile_kind!r} not in dispatch {sorted(dispatch)}")
            return _ARENA_DEFAULT_ROBOT

        planner_param_key = dispatch[mobile_kind]
        kind_param_key = f"robot.mobile.{mobile_kind}.{planner_param_key.rpartition('.')[2]}"
        planner_name = str(self.node.rosparam[str].get_unsafe(kind_param_key, "") or self.node.rosparam[str].get_unsafe(planner_param_key, ""))
        if not planner_name:
            log.warning(f"arena: auto-robot fallback={_ARENA_DEFAULT_ROBOT!r}: {planner_param_key!r} is empty")
            return _ARENA_DEFAULT_ROBOT

        from arena_planners.resolver import load_manifest  # noqa: PLC0415

        manifest = load_manifest(planner_name)
        action_type: str | None = manifest.get("action_type")
        sensor_needs: list[str] = manifest.get("sensor_needs") or []

        if action_type is None:
            log.warning(f"arena: auto-robot fallback={_ARENA_DEFAULT_ROBOT!r}: planner={planner_name!r} manifest has no action_type")
            return _ARENA_DEFAULT_ROBOT

        want_holonomic = action_type == "omnidirectional"

        from arena_robots.Robot import RobotIdentifier  # noqa: PLC0415

        ready = _ready_robot_names()
        candidates: list[tuple[float, str]] = []
        for robot_id in RobotIdentifier.listall():
            name = robot_id.shortname
            if ready is not None and name not in ready:
                continue
            view = robot_id.resolve_sync()
            if not view.is_definition:
                continue
            mobile = view.mobile
            if mobile is None:
                continue
            if mobile.is_holonomic != want_holonomic:
                continue
            robot_sensors = {s.type for s in view.effective_sensors({})}
            if not set(sensor_needs) <= robot_sensors:
                continue
            candidates.append((view.model_params.priority, name))

        if not candidates:
            log.warning(f"arena: auto-robot fallback={_ARENA_DEFAULT_ROBOT!r}: no robot matched action_type={action_type!r} sensor_needs={sensor_needs!r}")
            return _ARENA_DEFAULT_ROBOT

        candidates.sort(key=lambda t: (t[0], t[1]))
        chosen = candidates[0][1]
        log.info(f"arena: auto -> planner={planner_name!r} robot={chosen!r} [action_type={action_type!r}, sensor_needs={sensor_needs!r}]")
        return chosen

    def _parse_robot_configurations(self, v: object) -> _RobotDiff:
        """Parse robot configurations from the given value.

        Raises:
            RuntimeError: If the parsing fails.

        Returns:
            _RobotDiff: The RobotDiff to execute.
        """

        robot_arg: list[str] = split_robot_arg(str(v))

        parsed_explicit: dict[str, Robot] = {}
        parsed_anonymous: dict[str, list[Robot]] = {}
        skipped: list[str] = []

        def add(base: robot_setup.Config):
            readiness = _robot_readiness()
            if readiness is not None and base.robot in readiness.pending:
                paths = ", ".join(sorted(readiness.pending[base.robot]))
                self.node.get_logger().error(f"skipping robot {base.robot!r}: not installed (submodule(s) not checked out: {paths}). run: arena feature robots add {base.robot}")
                skipped.append(base.robot)
                return
            name = base.name
            config = Robot.from_setup(base, node=self.node, validate=False)
            placements = config.resolved_assembly.placements if config.resolved_assembly is not None else []
            missing_components = sorted({ref for p in placements if readiness is not None and (ref := f"{p.type}/{p.variant}") in readiness.components_pending})
            if missing_components:
                assert readiness is not None
                paths = ", ".join(sorted(path for ref in missing_components for path in readiness.components_pending[ref]))
                self.node.get_logger().error(f"skipping robot {base.robot!r}: component(s) {', '.join(missing_components)} not installed (submodule(s) not checked out: {paths}). run: arena feature robots add {' '.join(missing_components)}")
                skipped.extend(missing_components)
                return
            config.validate_caps(env_limits(self.node))

            if name is None:  # anon
                parsed_anonymous.setdefault(config.model.name, []).append(config)

            else:  # explicit name
                if name in parsed_explicit:
                    raise RuntimeError(f'naming conflict for robots with name {name}')

                parsed_explicit[name] = config

        for arg in robot_arg:
            if arg.endswith('.yaml'):
                for addition in robot_setup.RobotSetupIdentifier(arg).resolve_sync():
                    add(addition)
            else:
                desugared = desugar_robot_entry(arg)
                if desugared['robot'] == _AUTO_TOKEN:
                    desugared['robot'] = self._resolve_auto()
                for config in robot_setup.Config.parse(desugared):
                    add(config)

        if skipped and not (parsed_explicit or parsed_anonymous):
            raise RuntimeError(f"no installed robot in {v!r}. run: arena feature robots add {' '.join(sorted(set(skipped)))}")

        existing = {k: v.robot for k, v in self.managers.items()}

        existing_keys = set(existing.keys())
        matchable_keys = set(existing_keys)

        to_add: dict[str, Robot] = {}
        to_update: dict[str, Robot] = {}

        # explicit naming first
        for prefix, config in parsed_explicit.items():
            match = next((key for key in matchable_keys if existing[key] == config), None)

            if match is None:  # no matches
                to_add[prefix] = config
            else:  # exact match
                matchable_keys.remove(match)

        # anonymous naming
        for prefix, configs in parsed_anonymous.items():
            unassigned: list[Robot] = []

            for config in configs:
                match = next((key for key in matchable_keys if existing[key].compatible(config)), None)

                if match is None:  # no similar robot found
                    unassigned.append(config)
                else:  # similar robot found, update
                    to_update[match] = config
                    matchable_keys.remove(match)

            i: int = 0
            for anon in unassigned:
                suffixed_key = prefix

                if len(configs) > 1:
                    suffixed_key = f'{prefix}_{i}'

                while suffixed_key in existing_keys:
                    i += 1
                    suffixed_key = f'{prefix}_{i}'

                to_add[suffixed_key] = anon
                existing_keys.add(suffixed_key)

        self._diff = _RobotDiff(
            to_remove=list(matchable_keys),
            to_add=to_add,
            to_update=to_update,
        )
        return self._diff

    async def end_goals(self) -> None:
        """End the goals of every robot, which need sim time and the robot's nodes."""
        await asyncio.gather(*(mgr.end_goals() for mgr in self._managers.values()), return_exceptions=True)

    async def teardown(self) -> None:
        """Destroy every robot manager, releasing adapter-owned resources (planner subprocesses, navstacks)."""
        await asyncio.gather(
            *(mgr.destroy() for mgr in self._managers.values()),
            return_exceptions=True,
        )
        self._managers.clear()

    @property
    def crashes(self) -> dict[str, str]:
        """What crashed of each robot that stays in the fleet, by robot name."""
        return {name: ", ".join(map(str, manager.crashes)) for name, manager in self._managers.items() if manager.crashes and name not in self._diff.to_remove}

    def _replace_crashed(self) -> None:
        """Queue every robot with a crashed process for removal and a new setup under its name."""
        for name, crashed in self.crashes.items():
            manager = self._managers[name]
            self._logger.error(f"robot {name!r}: setting it up again, {crashed}")
            self._diff.to_remove.append(name)
            self._diff.to_add[name] = manager.robot

    async def set_up(self):
        """Set up the robot managers, replacing the robots with a crashed process."""
        self._replace_crashed()
        removals = {robot_name: asyncio.ensure_future(self.managers.pop(robot_name).destroy()) for robot_name in self._diff.to_remove}
        self._diff.to_remove.clear()
        futures: list[typing.Awaitable] = list(removals.values())
        await asyncio.gather(*(removal for robot_name, removal in removals.items() if robot_name in self._diff.to_add))

        # Re-seed staging poses from the latest prespawn anchor; placement may
        # have changed since the previous reset.
        prespawn_x, prespawn_y = self.node._prespawn_offset
        self._initialpose = _initialpose_generator(prespawn_x, prespawn_y, -5)

        for robot_name, config in self._diff.to_add.items():
            config = attrs.evolve(config)
            config.name = robot_name
            config.pose = next(self._initialpose)
            manager = RobotManager(
                node=self.node,
                namespace=Namespace(self.node.get_namespace())(
                    self.node.get_name(),
                ),
                environment_manager=self._environment_manager,
                robot=config,
            )
            manager.bind_fleet(self._managers.values)
            if self._abort_episode is not None:
                manager.bind_abort(self._abort_episode)
            if self._on_collision is not None:
                manager.bind_collision(self._on_collision)
            if self._on_fall is not None:
                manager.bind_fall(self._on_fall)
            futures.append(manager.set_up_robot())
            self.managers[robot_name] = manager
            self._pending_launch.append(manager)

        await asyncio.gather(*futures)
        self._diff.to_add.clear()

        self._publish_fleet()
        self.publish_queue()

    def _publish_fleet(self) -> None:
        """Publish the live fleet on state/robots, refresh robot_names, viz, and frame aliases."""
        self.node.rosparam[list[str]].set('robot_names', [robot.name for robot in self.managers.values()])

        ideal = [diagnostic_msgs.msg.KeyValue(key=part, value='true') for part in active_parts(self.node)]
        fleet = arena_runtime_msgs.msg.RobotFleet(
            robots=[
                arena_runtime_msgs.msg.RobotState(
                    descriptor=arena_runtime_msgs.msg.RobotDescriptor(
                        name=mgr.name,
                        model=mgr.model_name,
                        ns=str(mgr.namespace),
                        frame=mgr.frame.raw().lstrip("/"),
                        base_frame=mgr.base_frame.lstrip("/"),
                    ),
                    caps=[
                        arena_runtime_msgs.msg.RobotCap(
                            cap=cap,
                            adapter=mgr.cap_adapters.get(cap, 'none'),
                            instance=instance,
                            variant=variant,
                        )
                        for cap in sorted(mgr.caps.available)
                        for instance, variant in _cap_instances(mgr.robot.resolved_assembly, cap)
                    ],
                    params=[*_morphology_params(mgr.robot, mgr.caps), *_physical_params(mgr), *ideal],
                )
                for mgr in self.managers.values()
            ]
        )
        self.node._pub_state_robots.publish(fleet)
        self.node._publish_viz_manifest()

        now = self.node.sim_time.to_msg()
        aliases: list[geometry_msgs.msg.TransformStamped] = []
        for mgr in self.managers.values():
            alias = geometry_msgs.msg.TransformStamped()
            alias.header.stamp = now
            alias.header.frame_id = mgr.base_frame
            alias.child_frame_id = mgr.frame.raw().lstrip("/")
            alias.transform.rotation.w = 1.0
            aliases.append(alias)
        if aliases:
            self.node._static_tf_broadcaster.sendTransform(aliases)

    def bind_abort(self, fn: Callable[[str], None]) -> None:
        """Propagate an abort callable to all current and future RobotManagers."""
        self._abort_episode = fn
        for mgr in self._managers.values():
            mgr.bind_abort(fn)

    def bind_collision(self, fn: Callable[[], None]) -> None:
        """Propagate a collision callable to all current and future RobotManagers."""
        self._on_collision = fn
        for mgr in self._managers.values():
            mgr.bind_collision(fn)

    def bind_fall(self, fn: Callable[[], None]) -> None:
        """Propagate a fall callable to all current and future RobotManagers."""
        self._on_fall = fn
        for mgr in self._managers.values():
            mgr.bind_fall(fn)

    def __init__(self, *args: object, environment_manager: EnvironmentManager, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._environment_manager: EnvironmentManager = environment_manager
        self._managers: dict[str, RobotManager] = {}
        self._initialpose = _initialpose_generator(0.0, 0.0, -5)
        self._diff = _RobotDiff()
        self._pending_launch: list[RobotManager] = []
        self._abort_episode: Callable[[str], None] | None = None
        self._on_collision: Callable[[], None] | None = None
        self._on_fall: Callable[[], None] | None = None

        # Launch-time seed: read the `robot` param once to populate the initial
        # fleet, then undeclare it so only spawn/despawn deltas mutate the fleet.
        robot_param = declare(self.node, NodeParams.ROBOT)
        self._parse_robot_configurations(robot_param.value)
        robot_param.destroy()

    async def launch_pending(self) -> None:
        """Bring up navstacks for managers queued by set_up. Caller controls when this fires
        so LaunchService.run_async()'s main-loop block doesn't starve concurrent work."""
        if not self._pending_launch:
            return
        pending = self._pending_launch
        self._pending_launch = []
        node_paths: set[str] = set()
        with self.provide_node_paths(node_paths):
            await asyncio.gather(*(m.launch(node_paths) for m in pending))

    async def spawn_now(self, name: str, pose: Pose | None, episode_index: int) -> None:
        """Provision one queued robot into the live world now at its resolved on-map pose (no
        staging detour, which would teleport it off-map and disturb nav2), then run the standard
        per-robot reset at that pose so its costmap and localization match any other robot. It
        joins the episode at the next reset like the rest of the fleet."""
        pending = self._diff.to_add.pop(name, None)
        if pending is None:
            if name in self._managers:
                return
            raise ValueError(f"robot {name!r} is not queued for spawn")
        config = attrs.evolve(pending)
        config.name = name
        if pose is not None:
            config.pose = pose
        manager = RobotManager(
            node=self.node,
            namespace=Namespace(self.node.get_namespace())(self.node.get_name()),
            environment_manager=self._environment_manager,
            robot=config,
        )
        manager.bind_fleet(self._managers.values)
        if self._abort_episode is not None:
            manager.bind_abort(self._abort_episode)
        if self._on_collision is not None:
            manager.bind_collision(self._on_collision)
        if self._on_fall is not None:
            manager.bind_fall(self._on_fall)
        await manager.set_up_robot()
        self.managers[name] = manager
        node_paths: set[str] = set()
        try:
            with self.provide_node_paths(node_paths):
                await manager.launch(node_paths)
        except Exception:
            self.managers.pop(name, None)
            await manager.destroy()
            raise
        from arena_runtime.env.adapters import ResetContext  # noqa: PLC0415

        await manager.come_to_rest(config.pose)
        await manager.reset(
            ResetContext(
                rng=self.node.conf.General.RNG.stream("robot-adapter", name),
                start_pose=config.pose,
                episode_index=episode_index,
            )
        )
        self._publish_fleet()

    def add_pending(self, name: str, robot: Robot) -> None:
        """Queue a robot for full set_up_robot on the next reset_cycle."""
        if (name in self._managers and name not in self._diff.to_remove) or name in self._diff.to_add:
            raise ValueError(f"robot {name!r} already exists")
        self._diff.to_add[name] = robot

    def reconcile(self, fleet: Sequence[FleetEntry], build: Callable[[str, str], Robot]) -> None:
        """Queue the despawns and spawns that make the fleet the given one, matching by name and model and unnamed entries by model."""
        named = [entry.name for entry in fleet if entry.name]
        if len(named) != len(set(named)):
            raise ValueError(f"fleet names a robot twice: {named}")
        self._diff.to_remove.clear()
        candidates = {name: manager.model_name for name, manager in self._managers.items()}
        candidates.update({name: robot.model.name for name, robot in self._diff.to_add.items()})
        keep = {entry.name for entry in fleet if entry.name and candidates.get(entry.name) == entry.model}
        wanted: list[FleetEntry] = []
        for entry in fleet:
            if entry.name:
                if entry.name not in keep:
                    wanted.append(entry)
                continue
            match = next((name for name, model in candidates.items() if model == entry.model and name not in keep and name not in named), None)
            if match is None:
                wanted.append(entry)
            else:
                keep.add(match)
        for name in candidates:
            if name not in keep:
                self.remove_pending(name)
        for entry in wanted:
            name = entry.name or self.next_name(entry.model)
            self.add_pending(name, build(name, entry.model))

    def remove_pending(self, name: str) -> None:
        """Toggle a robot's despawn-pending state, the single fleet-removal surface.

        Cancels a queued spawn, un-stages a queued despawn, or stages a live
        robot for teardown on the next reset_cycle.
        """
        if name in self._diff.to_add:
            del self._diff.to_add[name]
            return
        if name in self._diff.to_remove:
            self._diff.to_remove.remove(name)
            return
        if name not in self._managers:
            raise ValueError(f"robot {name!r} does not exist")
        self._diff.to_remove.append(name)

    def publish_queue(self) -> None:
        """Publish the pending spawn/despawn diff (the queue) on state/robots/pending."""
        msg = arena_runtime_msgs.msg.RobotQueue(
            spawn=[arena_runtime_msgs.msg.RobotDescriptor(name=name, model=robot.model.name) for name, robot in self._diff.to_add.items()],
            despawn=[arena_runtime_msgs.msg.RobotDescriptor(name=name, model=self._managers[name].model_name) for name in self._diff.to_remove],
        )
        self.node._pub_state_robots_pending.publish(msg)

    def next_name(self, model: str) -> str:
        """Lowest-free `<model>_<n>` not live, queued to add, or queued to remove."""
        taken = set(self._managers) | set(self._diff.to_add) | set(self._diff.to_remove)
        n = 0
        while f"{model}_{n}" in taken:
            n += 1
        return f"{model}_{n}"
