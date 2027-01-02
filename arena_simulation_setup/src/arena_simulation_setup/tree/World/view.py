import contextlib
import copy
import logging
import os
import re
import shutil
import subprocess
import tempfile
import typing
import warnings
from collections.abc import Callable, Collection, Iterable, Iterator
from pathlib import Path

import attrs
import numpy as np
import yaml
from typing_extensions import Self

from arena_simulation_setup import ARENA_ASSETS_DIR, ASS_DIR
from arena_simulation_setup.shared import Schedule, Signal
from arena_simulation_setup.tree import (
    ASSETS_CLI,
    WORLD_PROVIDERS,
    DynamicPathListResolver,
    DynamicPathResolver,
    DynamicPaths,
    FallbackResolver,
    Identifier,
    LocalResolver,
    NetResolver,
    PathResolverBase,
    PathView,
    References,
    ResolverBase,
    SimplePathResolver,
)

from ..Stairs import StairsIdentifier
from .legacy import is_legacy, upgrade
from .Map import Map
from .model import FORMAT, LEGACY_FORMAT, Level, World
from .parse import parse_world
from .Scenario import ScenarioView
from .stored import LOCAL_ONLY, ScenarioFolderResolver, StoredScenarioResolver, WorldVersion, announce, digest, neighbors, stored_resolvers
from .write import to_yaml, write_world

if typing.TYPE_CHECKING:
    from arena_simulation_setup.kg import Scene

logger = logging.getLogger(__name__)

KG_FILE = 'kg.yaml'
LEVEL_ORIGINS_FILE = 'level_origins.yaml'
LEGACY_GRAPH_FILE = 'graph.yaml'
_NOT_LEVELS = frozenset({'scenarios', 'assets', 'map'})

_LinkedT = typing.TypeVar('_LinkedT', Schedule, Signal)


def _adopt_linked(kind: str, where: Path, own: list[_LinkedT], theirs: Iterable[_LinkedT], scope: list[Schedule | Signal]) -> None:
    names = {item.name: item for item in own}
    for item in theirs:
        if item.name not in names:
            own.append(item)
            names[item.name] = item
            scope.append(item)
        elif names[item.name] != item:
            raise ValueError(f'{kind} {item.name!r} of {where} differs from the one this world already has')


def _run_worlds() -> Path | None:
    """The worlds folder of a benchmark run, whose scenario copies come before every other source."""
    root = os.environ.get('ARENA_SCENARIO_PATH')
    return Path(root) if root else None


class WorldView(PathView):
    def __init__(self, path: Path, asked_as: str = '') -> None:
        super().__init__(path)
        self._asked_as = asked_as

    @property
    def asked_as(self) -> str:
        """The name this world was resolved by, empty for a view of a bare folder."""
        return self._asked_as

    @property
    def scenario(self) -> type[Identifier[ScenarioView]]:
        world = self

        class WorldScenarioIdentifier(Identifier[ScenarioView]):
            async def resolve_path(self) -> Path:
                try:
                    return await super().resolve_path()
                except FileNotFoundError as exc:
                    raise FileNotFoundError(missing_scenario(world, self.name)) from exc

            @classmethod
            def listall(cls, **kwargs: bool) -> Iterator[Self]:
                scenarios_dir = world.path / 'scenarios'
                if not scenarios_dir.is_dir():
                    yield from ()
                    return
                yield from (cls(entry.name) for entry in os.scandir(scenarios_dir) if entry.is_dir())

            @classmethod
            async def listall_async(cls, **kwargs: bool) -> list[Identifier[ScenarioView]]:
                return list(cls.listall(**kwargs))

            def load(self, path: Path, /, **kwargs: object) -> ScenarioView:
                del kwargs
                return ScenarioView(path)

        run_worlds = _run_worlds()
        if run_worlds is not None and self.asked_as:
            WorldScenarioIdentifier.use(ScenarioFolderResolver(WorldScenarioIdentifier, run_worlds / self.asked_as / 'scenarios'))
        WorldScenarioIdentifier.use(ScenarioFolderResolver(WorldScenarioIdentifier, self.path / 'scenarios'))
        if self.asked_as and run_worlds is None and len(composite_parts(self.asked_as)) == 1:
            WorldScenarioIdentifier.use(PublishedScenarios(WorldScenarioIdentifier, self.asked_as))
        WorldScenarioIdentifier.use(FallbackResolver(WorldScenarioIdentifier, self.path / 'scenarios'))
        return WorldScenarioIdentifier

    def stored_scenarios(self) -> list[str]:
        """Scenarios of this world on the asset store as far as known, without waiting for the store."""
        if not self.asked_as:
            return []
        return sorted({item.scenario for resolver in ScenarioIdentifier.stored() for item in resolver.known() if item.world == self.asked_as})

    def version(self) -> WorldVersion:
        """Checksums of this world with its linked levels, over the files as written and over what they load to, without the KG."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            world = self.load(validate=False, derive='off')
        files = [path for root in (self.path, *world.sources) for path in (root / 'world.yaml', root / LEGACY_GRAPH_FILE, *(entry / 'world.yaml' for entry in WorldView(root)._legacy_level_dirs())) if path.is_file()]
        return WorldVersion(files=digest(path.read_bytes() for path in files), content=digest([write_world(_written_out(world)).encode()]))

    def announce_scenario(self, scenario: ScenarioView, log: Callable[[str], object]) -> None:
        """Name the version of a scenario from the store, and warn when it was made for another version of this world, once per process."""
        announce(f'{self.asked_as or self.name}/{scenario.path.name}', scenario.path, self.version, log)

    @property
    def world_path(self) -> Path:
        return self.path / 'world.yaml'

    @property
    def kg_path(self) -> Path:
        return self.path / KG_FILE

    @property
    def world_format(self) -> str:
        """FORMAT when world.yaml is format 2, else LEGACY_FORMAT."""
        if self.world_path.exists() and not is_legacy(yaml.safe_load(self.world_path.read_text(encoding='utf-8'))):
            return FORMAT
        return LEGACY_FORMAT

    def mtime(self, sources: Iterable[Path] = ()) -> float:
        """The newest modification time of this world's files and those of the linked worlds in `sources`, 0.0 without any."""
        files = [self.world_path, self.kg_path, *(source / name for source in sources for name in ('world.yaml', KG_FILE))]
        return max((path.stat().st_mtime for path in files if path.exists()), default=0.0)

    def map_yaml(self, level_id: str) -> Path:
        """The preview map of a level, `map/<level id>.yaml` beside its `<level id>.png`, or `<level id>/map.yaml` in a format 1 world."""
        current = self.path / 'map' / f'{level_id}.yaml'
        legacy = self.path / level_id / 'map.yaml'
        return legacy if not current.exists() and legacy.exists() else current

    def _legacy_level_dirs(self) -> list[Path]:
        if not self.path.is_dir():
            return []
        return sorted(entry for entry in self.path.iterdir() if entry.is_dir() and entry.name not in _NOT_LEVELS and (entry / 'world.yaml').exists() and is_legacy(yaml.safe_load((entry / 'world.yaml').read_text(encoding='utf-8'))))

    def _drop_legacy_levels(self, level_dirs: list[Path]) -> None:
        for entry in level_dirs:
            for name in ('world.yaml', 'map.png', 'map.yaml'):
                if (entry / name).exists():
                    (entry / name).unlink()
            if not any(entry.iterdir()):
                entry.rmdir()

    def _legacy_levels(self) -> dict[str, dict] | None:
        level_dirs = self._legacy_level_dirs()
        if level_dirs:
            return {entry.name: yaml.safe_load((entry / 'world.yaml').read_text(encoding='utf-8')) or {} for entry in level_dirs}
        if not self.world_path.exists():
            return None
        data = yaml.safe_load(self.world_path.read_text(encoding='utf-8')) or {}
        if not is_legacy(data):
            return None
        if isinstance(data, dict) and 'levels' in data and 'zones' not in data:
            return {str(key): value for key, value in (data['levels'] or {}).items()}
        return {'0': data}

    def read(self) -> tuple[dict, dict | None, list[str]]:
        """The format 2 world mapping, the KG mapping and the legacy upgrade warnings."""
        if self.world_path.exists():
            data = yaml.safe_load(self.world_path.read_text(encoding='utf-8'))
            if not is_legacy(data):
                kg = yaml.safe_load(self.kg_path.read_text(encoding='utf-8')) if self.kg_path.exists() else None
                return data, kg, []
        levels = self._legacy_levels()
        if levels is None:
            raise FileNotFoundError(f'could not find world.yaml in {self.path}')
        graph_path = self.path / LEGACY_GRAPH_FILE
        graph = yaml.safe_load(graph_path.read_text(encoding='utf-8')) if graph_path.exists() else None
        world, kg, notes = upgrade(levels, graph)
        warnings.warn(f'world {self.path} is in format 1, migrate it with touch_world --migrate', DeprecationWarning, stacklevel=2)
        return world, kg, notes

    def _stair_kind(self, name: str) -> dict:
        """A stair kind as this world resolves it, its own assets first."""
        previous = DynamicPaths.WORLD.path, list(DynamicPaths.LINKED.paths)
        point_world_assets(self.path, [])
        try:
            return StairsIdentifier(name).resolve_sync()
        finally:
            point_world_assets(*previous)

    def _linked_level(self, source: str, chain: tuple[Path, ...], sources: list[Path], links: dict[str, tuple[Path, World, str]]) -> Level:
        name, _, level_id = source.partition(':')
        view = WorldView(self.path / name) if name.startswith(('./', '../')) else WorldIdentifier(name).resolve_sync()
        where = view.path.resolve()
        if where in chain:
            raise ValueError(f'{source!r} links back into {view.path}, levels cannot link in a cycle')
        world = view._parse(chain + (where,), sources)
        if not level_id:
            if len(world.levels) != 1:
                raise ValueError(f'{name!r} has levels {sorted(world.levels)}, name one as {name}:<level id>')
            level_id = next(iter(world.levels))
        if level_id not in world.levels:
            raise ValueError(f'{name!r} has no level {level_id!r}, only {sorted(world.levels)}')
        if where not in sources:
            sources.append(where)
        links[source] = (where, world, level_id)
        return world.levels[level_id]

    def _parse(self, chain: tuple[Path, ...], sources: list[Path], data: dict | None = None, kg: dict | None = None) -> World:
        from arena_simulation_setup.kg import load as load_kg

        from .membership import merge_linked

        if data is None:
            data, kg, _ = self.read()
        links: dict[str, tuple[Path, World, str]] = {}
        world = parse_world(data, link=lambda source: self._linked_level(source, chain, sources, links), stair_kind=self._stair_kind)
        world.kg = load_kg(kg) if kg is not None else None
        groups: dict[tuple[Path, str], tuple[World, dict[str, str]]] = {}
        for level in world.all_levels:
            if level.source:
                where, linked, source_id = links[level.source]
                renames = groups.setdefault((where, level.prefix), (linked, {}))[1]
                renames[f'floor:{source_id}'] = f'floor:{level.id}'
                for kind, names in linked.levels[source_id].refs().items():
                    renames.update({f'{kind}:{name}': f'{kind}:{level.prefix}{name}' for name in names})
        for (where, _), (linked, _) in groups.items():
            _adopt_linked('schedule', where, world.schedules, linked.schedules, world.linked_scope)
            _adopt_linked('signal', where, world.signals, linked.signals, world.linked_scope)
        for linked, renames in groups.values():
            if linked.kg is not None:
                world.kg = merge_linked(world.kg, linked.kg, world, renames)
                world.linked_kg = merge_linked(world.linked_kg, linked.kg, world, renames)
        return world

    def load(self, validate: bool = True, level_filter: set[str] | None = None, derive: str = 'auto', notes: list[str] | None = None) -> World:
        """The World on disk, format 2 or format 1 through the legacy loader, its `from:` levels read from the worlds they name, restricted to `level_filter` when given, its KG derived under `derive`, validation warnings appended to `notes`."""
        from .membership import derive as derive_kg

        data, kg, _ = self.read()
        sources: list[Path] = []
        world = self._parse((self.path.resolve(),), sources, data, kg)
        world.sources = sources
        _drop_foreign_destinations(world)
        _ring_free_cabins(world)
        whole = copy.copy(world)
        if level_filter is not None:
            world.levels = {level_id: level for level_id, level in world.levels.items() if level_id in level_filter}
        world.apply_elevator_door_sides()
        if validate:
            warned = world.validate(loaded_level_ids=set(world.levels) if world.levels.keys() != whole.levels.keys() else None)
            if notes is not None:
                notes.extend(warned)
            if world.kg is not None:
                check_kg(whole, world.kg)
        if world.kg is not None:
            _drop_left_out(world.kg, whole, world)
        world.kg = derive_kg(world, derive)
        return world

    def identifiers(self, scenarios: bool | Collection[str] = True, strict: bool = False) -> Iterator[Identifier]:
        """Every asset this world and its scenarios, or only the named ones, reference, deduplicated.

        A scenario that will not load is skipped, or raises when *strict*. Callers
        validating a world before publishing it want strict, so an unreadable
        scenario cannot pass as having no references.
        """
        seen: set[tuple[str, str]] = set()
        description = self.load(validate=False)
        for level in description.all_levels:
            name = level.source.partition(':')[0]
            if name and not name.startswith(('./', '../')) and ('WorldIdentifier', name) not in seen:
                seen.add(('WorldIdentifier', name))
                yield WorldIdentifier(name)

        def _fresh(identifier: Identifier) -> bool:
            key = (type(identifier).__name__, identifier.shortname)
            if key in seen:
                return False
            seen.add(key)
            return True

        def _expand(identifier: Identifier) -> Iterator[Identifier]:
            """Yield an identifier, then anything the asset it names references in turn."""
            if not identifier.name or not _fresh(identifier):
                return
            yield identifier
            if not type(identifier).NESTS:
                return
            try:
                loaded = identifier.resolve_sync()
            except Exception:
                return
            if not isinstance(loaded, References):
                return
            try:
                nested = list(loaded.identifiers())
            except Exception:
                if strict:
                    raise
                logging.warning('skipping references of %s', identifier.shortname, exc_info=True)
                return
            for entry in nested:
                yield from _expand(entry)

        for identifier in description.identifiers():
            yield from _expand(identifier)

        if not scenarios:
            return

        compacted = description.compact_world(dict.fromkeys(description.level_ids, (0.0, 0.0)))
        zone_converter = compacted.zone_converter(np.random.default_rng(0))

        wanted = self.scenario.listall() if isinstance(scenarios, bool) else [self.scenario(name) for name in scenarios]
        for scenario in wanted:
            view = scenario.resolve_sync()
            try:
                entries = list(view.identifiers(converter=zone_converter))
            except Exception:
                if strict:
                    raise
                logging.warning('skipping scenario %s', view.path, exc_info=True)
                continue
            for entry in entries:
                yield from _expand(entry)

    def save(self, world: World, map_only: bool = False, validate: bool = True, resolution: float = 0.05, **render: object) -> Path:
        """Write the world as canonical format 2 plus its KG, and a preview map per level under `map/`."""
        from arena_simulation_setup.kg import dump as dump_kg

        from .membership import own_kg

        if validate:
            world.validate()
        self.path.mkdir(parents=True, exist_ok=True)
        if not map_only:
            legacy_dirs = self._legacy_level_dirs()
            own = attrs.evolve(world, schedules=[item for item in world.schedules if not any(item is linked for linked in world.linked_scope)], signals=[item for item in world.signals if not any(item is linked for linked in world.linked_scope)])
            self.world_path.write_text(write_world(own), encoding='utf-8')
            self._drop_legacy_levels(legacy_dirs)
            if world.kg is not None:
                self.kg_path.write_text(to_yaml(dump_kg(own_kg(world.kg, world.linked_kg))), encoding='utf-8')
        map_dir = self.path / 'map'
        map_dir.mkdir(exist_ok=True)
        for level_id, level in world.levels.items():
            if not level.zones and not level.walls:
                continue
            png, origin = level.render(resolution=resolution, **typing.cast(dict[str, typing.Any], render))
            (map_dir / f'{level_id}.png').write_bytes(png)
            self.map_yaml(level_id).write_text(Map.generate_map_yaml(resolution=resolution, filename=f'{level_id}.png', origin=origin), encoding='utf-8')
        return self.path

    def migrate(self) -> list[str]:
        """Rewrite a format 1 world in place as format 2, removing the per-level files. Returns the upgrade warnings."""
        from arena_simulation_setup.kg import load as load_kg

        from .membership import prune

        data, kg, notes = self.read()
        world = self._parse((self.path.resolve(),), [], data)
        world.apply_elevator_door_sides()
        if kg is not None:
            world.kg = load_kg(kg)
            world.kg = prune(world)
        self.save(world)
        graph = self.path / LEGACY_GRAPH_FILE
        if graph.exists() and world.kg is not None:
            graph.unlink()
        for scenario in self.scenario.listall():
            notes.extend(f'scenario {scenario.name}: {note}' for note in scenario.resolve_sync().migrate())
        return notes

    def level_origins(self) -> dict[str, tuple[float, float]] | None:
        """Per-level offsets that flatten all levels into a single map frame, None for a single-level world."""
        stored = self.path / LEVEL_ORIGINS_FILE
        if stored.is_file():
            return {str(level_id): (float(x), float(y)) for level_id, (x, y) in yaml.safe_load(stored.read_text(encoding='utf-8')).items()}
        world = self.load(validate=False)
        if len(world.levels) <= 1:
            return None
        return world.level_origins()


@contextlib.contextmanager
def world_assets(view: WorldView, world: World | None = None) -> Iterator[None]:
    """Point world-local asset resolution at `view` and its linked worlds for the block, then restore the previous paths."""
    sources = list((world if world is not None else view.load(validate=False)).sources)
    previous = DynamicPaths.WORLD.path, list(DynamicPaths.LINKED.paths)
    point_world_assets(view.path, sources)
    try:
        yield
    finally:
        point_world_assets(*previous)


def point_world_assets(path: Path | None, linked: Iterable[Path]) -> None:
    """Point world-local resolution of every asset kind at `path` (None for no world) and the worlds in `linked`."""
    DynamicPaths.WORLD.path = path if path is not None else Path('/dev/null')
    DynamicPaths.LINKED.paths = list(linked)
    for resolver in _dynamic_path_resolvers():
        resolver.invalidate()


def point_scenario_assets(path: Path | None) -> None:
    """Point scenario-local resolution at scenario directory `path`, None for no scenario."""
    DynamicPaths.SCENARIO.path = path if path is not None else Path('/dev/null')


def _dynamic_path_resolvers() -> Iterator[ResolverBase]:
    """Every resolver registered on an Identifier kind that reads its root from DynamicPaths, each once."""
    seen: set[int] = set()
    kinds: list[type] = [Identifier]
    while kinds:
        kind = kinds.pop()
        kinds.extend(kind.__subclasses__())
        for resolver in kind._resolvers:
            if isinstance(resolver, DynamicPathResolver | DynamicPathListResolver) and id(resolver) not in seen:
                seen.add(id(resolver))
                yield resolver


def _written_out(world: World, lighting: str = 'authored') -> World:
    """`world` with its links replaced by what they name."""
    return attrs.evolve(world, levels={level_id: attrs.evolve(level.with_lighting(lighting), source='', prefix='') for level_id, level in world.levels.items()}, sources=[], linked_kg=None, linked_scope=[])


def save_snapshot(world: World, directory: Path, lighting: str = 'authored', level_origins: dict[str, tuple[float, float]] | None = None) -> Path:
    """Write `world` as it runs into `directory`: levels under `lighting`, links written out, every fact and the runtime's `level_origins`."""
    from arena_simulation_setup.kg import dump as dump_kg

    realized = _written_out(world, lighting)
    directory.mkdir(parents=True, exist_ok=True)
    files = {'world.yaml': write_world(realized)}
    if realized.kg is not None:
        files[KG_FILE] = to_yaml(dump_kg(realized.kg))
    if level_origins is not None:
        files[LEVEL_ORIGINS_FILE] = yaml.safe_dump({level_id: [float(x), float(y)] for level_id, (x, y) in level_origins.items()}, sort_keys=False)
    for name, text in files.items():
        partial = directory / f'.{name}.partial'
        partial.write_text(text, encoding='utf-8')
        partial.replace(directory / name)
    return directory


def copy_scenario(world: str, name: str, worlds: Path) -> Path:
    """The copy of a scenario as `worlds`/<world>/scenarios/<name>, written whole with the neighbor scenarios whose files it uses unless it is there already."""
    target = worlds / world / 'scenarios' / name
    if not target.is_dir():
        _copy_whole(WorldIdentifier(world).resolve_sync().scenario(name).resolve_sync().path, target)
    return target


def _copy_whole(source: Path, target: Path) -> None:
    if target.is_dir():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f'.{target.name}.') as staging:
        copied = Path(staging) / target.name
        shutil.copytree(source, copied, ignore=shutil.ignore_patterns('.ttl'))
        for neighbor in neighbors(copied):
            if neighbor != target.name and (source.parent / neighbor).is_dir():
                _copy_whole(source.parent / neighbor, target.parent / neighbor)
        with contextlib.suppress(OSError):
            copied.rename(target)
    if not target.is_dir():
        raise OSError(f'could not write {target}')


def _drop_foreign_destinations(world: World) -> None:
    cabins = {elevator.name for level in world.all_levels for elevator in level.elevators}
    for level in world.all_levels:
        if not level.source:
            continue
        for elevator in level.elevators:
            foreign = [name for name in elevator.destinations if name not in cabins]
            if foreign:
                logger.warning('level %s from %s: elevator %s loses destinations %s, they are not in this world', level.id, level.source, elevator.name, foreign)
                elevator.destinations = [name for name in elevator.destinations if name in cabins]


def _ring_free_cabins(world: World) -> None:
    """Connect the linked levels that each have exactly one cabin without destinations, in level order, the last back to the first."""
    ring: list[tuple[str, str]] = []
    for level in world.all_levels:
        if not level.source:
            continue
        free = [elevator for elevator in level.elevators if not elevator.destinations]
        if len(free) == 1:
            ring.append((level.id, free[0].name))
        elif free:
            logger.warning('level %s from %s: elevators %s have no destinations, the ring takes a level with exactly one', level.id, level.source, [elevator.name for elevator in free])
    if len(ring) < 2:
        return
    cabins = {elevator.name: elevator for level in world.all_levels for elevator in level.elevators}
    for (_, name), (_, target) in zip(ring, ring[1:] + ring[:1], strict=True):
        cabins[name].destinations = [target]
    logger.info('linked levels %s ride their free elevators %s in a ring', [level_id for level_id, _ in ring], [name for _, name in ring])


def _kg_names(world: World) -> dict[str, list[str]]:
    """The names a KG may refer to in this world, by entity kind."""
    names = world.names()
    return {
        'room': names['zone'],
        'door': names['door'],
        'floor': world.level_ids,
        'elevator': names['elevator'],
        'stair': names['stair'],
        'obj': names['obj'],
        'light': names['light'],
        'sound': names['sound'],
        'microphone': [],
    }


def _drop_left_out(scene: 'Scene', whole: World, loaded: World) -> None:
    """Remove from the KG what stands on a level of the whole world that is not loaded, with every fact and constraint naming it."""
    kept = _kg_names(loaded)
    left_out = {f'{kind}:{name}' for kind, names in _kg_names(whole).items() for name in set(names).difference(kept[kind])}
    for ref in left_out:
        scene.remove_entity(ref)
    for fact in scene.facts:
        if left_out.intersection(map(str, fact.params.values())):
            scene.remove_fact(fact.subject, fact.verb, fact.object, fact.params)
    for constraint in list(scene.constraints.values()):
        if left_out.intersection(map(str, constraint.params.values())):
            scene.remove_constraint(constraint.id)


def check_kg(world: World, scene: 'Scene') -> None:
    """Raise when the KG names something the world does not have or carries geometry the world owns."""
    from arena_simulation_setup.kg import check_against_world

    problems = check_against_world(scene, _kg_names(world))
    problems.extend(scene.validate())
    if problems:
        raise ValueError(f'{KG_FILE}: ' + '; '.join(problems))


class WorldIdentifier(Identifier[WorldView]):
    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, WorldIdentifier) and self.name == other.name

    def load(self, path: Path, /, **kwargs: object) -> WorldView:
        del kwargs
        return WorldView(path, asked_as=self.name)

    @classmethod
    def split_filter(cls, raw: str) -> 'tuple[str, set[str] | None]':
        """Parse a world identifier with optional level filter.

        ``'myworld'`` returns ``('myworld', None)``.
        ``'myworld[1,3]'`` returns ``('myworld', {'1', '3'})``.
        A composite ``'a,b[1]'`` returns ``('a,b[1]', None)``, its parts carry their own filters.
        """
        if '[' not in raw or len(composite_parts(raw)) > 1:
            return raw, None
        name, _, rest = raw.partition('[')
        ids = {s.strip() for s in rest.rstrip(']').split(',') if s.strip()}
        return name, ids or None


def composite_parts(raw: str) -> list[str]:
    """The worlds of a comma list, commas inside a level filter kept."""
    parts = ['']
    depth = 0
    for char in raw:
        depth += {'[': 1, ']': -1}.get(char, 0)
        if char == ',' and depth == 0:
            parts.append('')
        else:
            parts[-1] += char
    return [part.strip() for part in parts]


async def composite_world(raw: str) -> tuple[dict, list[WorldView]]:
    """The format 2 mapping of a comma list of worlds, their levels linked in order with ids from 0, each world's names prefixed with the world name, and the listed worlds."""
    levels: list[dict] = []
    views: list[WorldView] = []
    seen: dict[str, int] = {}
    for part in composite_parts(raw):
        name, wanted = WorldIdentifier.split_filter(part)
        if not name:
            raise ValueError(f'world {raw!r} has an empty entry, write it as <world>[,<world>...]')
        view = await WorldIdentifier(name).resolve()
        views.append(view)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            data, _, _ = view.read()
        ids = [str(level['id']) for level in data.get('levels') or []]
        if wanted is not None:
            missing = sorted(wanted - set(ids))
            if missing:
                raise ValueError(f'world {name!r} has no level {", ".join(missing)}, only {", ".join(ids)}')
            ids = [level_id for level_id in ids if level_id in wanted]
        seen[name] = seen.get(name, 0) + 1
        stem = re.sub(r'[^A-Za-z0-9_]', '_', name)
        prefix = f'{stem}_' if seen[name] == 1 else f'{stem}_{seen[name]}_'
        levels += [{'id': str(len(levels) + i), 'from': f'{name}:{level_id}', 'prefix': prefix} for i, level_id in enumerate(ids)]
    return {'format': FORMAT, 'levels': levels}, views


def _stamp(views: list[WorldView]) -> list[tuple[Path, float, float]]:
    return [(view.path, view.mtime(), view.path.stat().st_mtime) for view in views]


class ComposedResolver(ResolverBase[WorldIdentifier]):
    """Writes a world named as a comma list of worlds to `root`/<name>/world.yaml, a world of linked levels, and resolves it there, rewritten when a listed world's files or folder change."""

    def __init__(self, root: Path) -> None:
        super().__init__(WorldIdentifier)
        self._root = root
        self._parts: dict[WorldIdentifier, tuple[list[WorldView], list[tuple[Path, float, float]]]] = {}

    @property
    def root(self) -> Path:
        return self._root

    async def resolve(self, identifier: WorldIdentifier) -> Path | None:
        if len(composite_parts(identifier.name)) < 2:
            return None
        if identifier in self._cache and identifier in self._parts:
            views, stamp = self._parts[identifier]
            if _stamp(views) == stamp:
                return self._cache[identifier]
        data, views = await composite_world(identifier.name)
        target = self._root / identifier.name
        text = to_yaml(data)
        path = target / 'world.yaml'
        if not path.is_file() or path.read_text(encoding='utf-8') != text:
            target.mkdir(parents=True, exist_ok=True)
            partial = target / f'world.yaml.{os.getpid()}.partial'
            partial.write_text(text, encoding='utf-8')
            os.replace(partial, path)
        self._cache[identifier] = target
        self._parts[identifier] = (views, _stamp(views))
        return target

    def invalidate(self) -> None:
        super().invalidate()
        self._parts.clear()


def _checkout_worlds() -> Path | None:
    return Path(os.environ['ARENA_DIR']) / 'arena_simulation_setup' / 'worlds' if 'ARENA_DIR' in os.environ else None


def _world_on_disk(raw: str) -> Path | None:
    """The first hit on disk for a world name in the runtime's resolver order, the shipped worlds read from the source tree under $ARENA_DIR whether built or not, the asset store left unasked."""
    shipped, checkout = ASS_DIR / 'worlds', _checkout_worlds()
    try:
        local = WorldIdentifier(raw).resolve_source_sync(network=False).path
    except FileNotFoundError:
        local = None
    if local is not None and not local.is_relative_to(shipped):
        return local
    if checkout is not None and (checkout / raw).is_dir():
        return checkout / raw
    return local


class StoredWorldResolver(NetResolver[WorldIdentifier]):
    """Worlds of one source, a folder there that holds only published scenarios is none."""

    async def resolve(self, identifier: WorldIdentifier) -> Path | None:
        found = await super().resolve(identifier)
        if found is None or next(found.rglob('world.yaml'), None) is not None:
            return found
        self._cache.pop(identifier, None)
        self._absent.add(str(identifier.relpath()))
        return None

    async def locate(self, identifier: WorldIdentifier) -> Path | None:
        found = await super().locate(identifier)
        if found is None:
            return None
        if found.is_dir():
            return found if next(found.rglob('world.yaml'), None) is not None else None
        name = str(identifier.relpath())
        prefix = [*ASSETS_CLI, '-s', 'net', self._provider]
        try:
            top = await self.check_output_async([*prefix, 'exists', '--no-annotation', f'{name}/world.yaml'])
            levels = await self.check_output_async([*prefix, 'list', name, '--children', '--containing', 'world.yaml'])
        except (subprocess.CalledProcessError, OSError) as exc:
            logger.warning('could not check world %s on %s: %s', name, self._provider, self._reason(exc))
            return None
        return found if top.decode().split()[-1:] == ['1'] or levels.strip() else None


def world_dir(raw: str) -> Path:
    """The world directory touch_world takes: an existing directory, else the world name's first hit on disk, the asset store asked only to say a world is there alone."""
    path = Path(raw).expanduser()
    if path.is_dir():
        return path.resolve()
    found = _world_on_disk(raw)
    if found is not None:
        return found
    checkout = _checkout_worlds()
    try:
        stored = WorldIdentifier(raw).resolve_source_sync()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f'{exc}\n\t{checkout} (the source checkout)' if checkout is not None else str(exc)) from None
    raise FileNotFoundError(f'world {raw!r} is only on the asset store ({stored.resolver!r}): copy it into the writable world root {LocalResolver(WorldIdentifier, "worlds").path} to edit it there')


def world_names() -> list[str]:
    """Every world name world_dir finds on disk outside the installed share, a format 1 world included, dot names left out."""
    candidates = {identifier.name for identifier in WorldIdentifier.listall()}
    checkout = _checkout_worlds()
    if checkout is not None and checkout.is_dir():
        candidates.update(p.name for p in checkout.iterdir() if (p / 'world.yaml').is_file() or any(p.glob('*/world.yaml')))
    shipped = ASS_DIR / 'worlds'
    return [name for name in sorted(candidates) if not name.startswith('.') and (found := _world_on_disk(name)) is not None and not found.is_relative_to(shipped)]


def _world_search_roots() -> list[Path]:
    """Extra world roots from ARENA_WORLD_PATH (colon-separated), searched before the writable local root and the canonical tree."""
    return [Path(p) for p in os.environ.get('ARENA_WORLD_PATH', '').split(':') if p]


WorldIdentifier.use(ComposedResolver(ARENA_ASSETS_DIR / '_composed'))
WorldIdentifier.use(*(SimplePathResolver(WorldIdentifier, root) for root in _world_search_roots()))
WorldIdentifier.use(LocalResolver(WorldIdentifier, 'worlds'))
WorldIdentifier.use(DynamicPathResolver(WorldIdentifier, DynamicPaths.IMPORTED, fn=lambda p: p / 'worlds'))
WorldIdentifier.use(SimplePathResolver(WorldIdentifier, ASS_DIR / 'worlds'))
WorldIdentifier.use(*StoredWorldResolver.all(WorldIdentifier, providers=WORLD_PROVIDERS, formats=(), annotated=False, list_containing='world.yaml'))


@attrs.define(eq=False, hash=False)
class ScenarioIdentifier(Identifier[ScenarioView]):
    """A scenario by `<world>/<scenario>`."""

    def __attrs_post_init__(self) -> None:
        parts = self.name.split('/')
        if len(parts) != 2 or any(part in ('', '.', '..') for part in parts):
            raise ValueError(f'a scenario is named <world>/<scenario>, got {self.name!r}')

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ScenarioIdentifier) and self.name == other.name

    @property
    def world(self) -> str:
        return self.name.split('/')[0]

    @property
    def scenario(self) -> str:
        return self.name.split('/')[1]

    def relpath(self) -> Path:
        return Path(self.world) / 'scenarios' / self.scenario

    @classmethod
    def from_relpath(cls, relpath: Path) -> Self:
        world, folder, scenario = relpath.parts
        if folder != 'scenarios':
            raise ValueError(f'expected <world>/scenarios/<scenario>, got {relpath}')
        return cls(f'{world}/{scenario}')

    def load(self, path: Path, /, **kwargs: object) -> ScenarioView:
        del kwargs
        view = ScenarioView(path)
        view.world_name = self.world
        return view

    @classmethod
    def stored(cls) -> list[StoredScenarioResolver]:
        return [resolver for resolver in cls._resolvers if isinstance(resolver, StoredScenarioResolver)]


class WorldFolderScenarios(ResolverBase[ScenarioIdentifier]):
    """The scenarios in the folders of the worlds on disk."""

    async def resolve(self, identifier: ScenarioIdentifier) -> Path | None:
        for resolver in WorldIdentifier._resolvers:
            root = resolver.path if isinstance(resolver, PathResolverBase) else None
            if root is None or not (root / identifier.world).is_dir():
                continue
            return await ScenarioFolderResolver(ScenarioIdentifier, root).resolve(identifier)
        return None

    def listall(self, **kwargs: bool) -> Iterator[ScenarioIdentifier]:
        del kwargs
        seen: set[str] = set()
        for resolver in WorldIdentifier._resolvers:
            if not isinstance(resolver, PathResolverBase) or not resolver.path.is_dir():
                continue
            for world in sorted(entry for entry in resolver.path.iterdir() if entry.name not in seen and not entry.name.startswith('.') and (entry / 'scenarios').is_dir()):
                seen.add(world.name)
                yield from (ScenarioIdentifier(f'{world.name}/{entry.name}') for entry in sorted((world / 'scenarios').iterdir()) if entry.is_dir())


class PublishedScenarios(ResolverBase):
    """The scenarios of one world that are published on their own."""

    def __init__(self, _T: type[Identifier], /, world: str) -> None:
        super().__init__(_T)
        self._world = world

    def _identifier(self, name: str) -> ScenarioIdentifier | None:
        try:
            return ScenarioIdentifier(f'{self._world}/{name}')
        except ValueError:
            return None

    async def resolve(self, identifier: Identifier) -> Path | None:
        published = self._identifier(identifier.name)
        if published is None:
            return None
        for resolver in ScenarioIdentifier.stored():
            found = await resolver.resolve(published)
            if found is not None:
                return found
        return None

    async def locate(self, identifier: Identifier) -> Path | None:
        published = self._identifier(identifier.name)
        if published is None:
            return None
        for resolver in ScenarioIdentifier.stored():
            found = await resolver.locate(published)
            if found is not None:
                return found
        return None

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self._world}/scenarios on {", ".join(WORLD_PROVIDERS)})'


def missing_scenario(world: WorldView, name: str) -> str:
    """Why a scenario of `world` was not found, in one line."""
    where = f'world {world.asked_as or world.name} has no scenario {name!r} in {world.path / "scenarios"}'
    if not world.asked_as or name == LOCAL_ONLY or len(composite_parts(world.asked_as)) > 1:
        return where
    if (run_worlds := _run_worlds()) is not None:
        return f'{where}, and the benchmark run has no copy of it in {run_worlds}'
    try:
        published = ScenarioIdentifier(f'{world.asked_as}/{name}')
    except ValueError:
        return where
    answers = [f'{resolver._provider} could not deliver it: {reason}' if (reason := resolver.failure(published)) else f'{resolver._provider} does not have it' for resolver in ScenarioIdentifier.stored()]
    return '; '.join((where, *answers))


ScenarioIdentifier.use(WorldFolderScenarios(ScenarioIdentifier))
ScenarioIdentifier.use(*stored_resolvers(ScenarioIdentifier))
