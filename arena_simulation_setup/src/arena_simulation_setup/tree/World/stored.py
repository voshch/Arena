"""Scenarios published on the asset store on their own, under `<world>/scenarios/<name>`."""

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path, PurePosixPath

import attrs
import yaml

from arena_simulation_setup import ARENA_ASSETS_DIR
from arena_simulation_setup.tree import ASSETS_CLI, WORLD_PROVIDERS, Identifier, NetResolver, SimplePathResolver

if typing.TYPE_CHECKING:
    from .view import ScenarioIdentifier

logger = logging.getLogger(__name__)

VERSION_FILE = 'version.json'
VERSION_FORMAT = 'arena-stored-scenario/1'
LOCAL_ONLY = 'default'
SILENCE_S = 10
DEADLINE_S = 60
RETRY_S = 300.0

_CURRENT_FILE = 'current.json'
_UNLISTED = frozenset({VERSION_FILE, '.ttl'})
_REFERENCE_SUFFIXES = frozenset({'.yaml', '.yml', '.json'})


class IncompleteScenario(ValueError):
    """A stored scenario whose files are not the ones its version.json names."""


def digest(parts: Iterable[bytes]) -> str:
    """sha256 over length-prefixed parts."""
    total = hashlib.sha256()
    for part in parts:
        total.update(len(part).to_bytes(8, 'big'))
        total.update(part)
    return total.hexdigest()


def folder_files(folder: Path) -> dict[str, str]:
    """sha256 of every file of a scenario folder by relative path, version.json and cache marks left out."""
    files = sorted(path for path in folder.rglob('*') if path.is_file() and path.name not in _UNLISTED)
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def _version_id(files: Mapping[str, str]) -> str:
    return digest(part.encode() for item in sorted(files.items()) for part in item)[:12]


def folder_version(folder: Path) -> str:
    """The version of the scenario in a folder, the same for a local and a published copy."""
    return _version_id(folder_files(folder))


@attrs.frozen
class WorldVersion:
    """Which world a scenario was made for: `files` over the files as written, `content` over the loaded world."""

    files: str
    content: str

    def matches(self, other: 'WorldVersion') -> bool:
        return self.files == other.files or self.content == other.content

    @property
    def short(self) -> str:
        return self.content[:12]


@attrs.frozen
class ScenarioVersion:
    """The content of a version.json."""

    world: str
    made_for: WorldVersion
    files: Mapping[str, str]

    @property
    def id(self) -> str:
        return _version_id(self.files)

    @property
    def folder(self) -> str:
        """The name of its cache folder, another one for the same files made for another world version."""
        return f'{self.id}-{digest([self.made_for.files.encode(), self.made_for.content.encode()])[:8]}'

    @classmethod
    def of(cls, folder: Path, world: str, made_for: WorldVersion) -> 'ScenarioVersion':
        return cls(world, made_for, folder_files(folder))

    @classmethod
    def read(cls, folder: Path) -> 'ScenarioVersion | None':
        """The version.json of a scenario folder, None without one."""
        try:
            raw = json.loads((folder / VERSION_FILE).read_text(encoding='utf-8'))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise IncompleteScenario(f'{VERSION_FILE} is not readable: {exc}') from exc
        try:
            if raw['format'] != VERSION_FORMAT:
                raise IncompleteScenario(f'{VERSION_FILE} has format {raw["format"]!r}, this Arena reads {VERSION_FORMAT!r}')
            files = {str(name): str(sha) for name, sha in raw['files'].items()}
            made_for = WorldVersion(files=str(raw['world_version']['files']), content=str(raw['world_version']['content']))
            version = cls(str(raw['world']), made_for, files)
        except (KeyError, TypeError, AttributeError) as exc:
            raise IncompleteScenario(f'{VERSION_FILE} is incomplete: {exc!r}') from exc
        for name in files:
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or name != path.as_posix() or name in ('', '.'):
                raise IncompleteScenario(f'{VERSION_FILE} names {name!r}, outside the scenario')
        return version

    def write(self, folder: Path) -> None:
        data = {'format': VERSION_FORMAT, 'world': self.world, 'world_version': attrs.asdict(self.made_for), 'files': dict(sorted(self.files.items()))}
        (folder / VERSION_FILE).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')

    def check(self, folder: Path) -> None:
        """Raise IncompleteScenario unless every named file is in `folder` with its content."""
        found = folder_files(folder)
        wrong = sorted(name for name, sha in self.files.items() if found.get(name) != sha)
        if wrong:
            raise IncompleteScenario(f'{len(wrong)} of {len(self.files)} files are missing or differ from {VERSION_FILE}: {", ".join(wrong[:3])}')
        if not {'scenario.yaml', 'scenario.json'} & self.files.keys():
            raise IncompleteScenario('it has no scenario.yaml')


def _strings(node: object) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, Mapping):
        for key, value in node.items():
            yield from _strings(key)
            yield from _strings(value)
    elif isinstance(node, list | tuple):
        for value in node:
            yield from _strings(value)


def _references(folder: Path) -> Iterator[tuple[str, str | None, str]]:
    """Every string of the yaml and json files of a scenario folder with its file, or no string and why a file is not readable."""
    for path in sorted(folder.rglob('*')):
        if path.suffix not in _REFERENCE_SUFFIXES or path.name in _UNLISTED or not path.is_file():
            continue
        name = path.relative_to(folder).as_posix()
        try:
            raw = yaml.safe_load(path.read_text(encoding='utf-8'))
        except (OSError, ValueError, yaml.YAMLError) as exc:
            yield name, None, str(exc).splitlines()[0]
            continue
        yield from ((name, value, '') for value in dict.fromkeys(_strings(raw)))


def reference_problems(folder: Path) -> list[str]:
    """The file references of a scenario folder that leave it or name a file it does not have."""
    problems: list[str] = []
    for name, value, error in _references(folder):
        if value is None:
            problems.append(f'{name} is not readable: {error}')
        elif value.startswith('/') or '..' in value.split('/'):
            problems.append(f'{name} points outside the scenario: {value!r}')
        elif value.startswith('./') and not (folder / value).exists():
            problems.append(f'{name} names {value!r}, which is not in the scenario')
    return problems


def neighbors(folder: Path) -> list[str]:
    """The scenarios beside `folder` whose files it names as `../<scenario>/<file>`."""
    parts = [value.split('/') for _, value, _ in _references(folder) if value is not None and value.startswith('../')]
    return sorted({part[1] for part in parts if len(part) > 2 and part[1] not in ('', '.', '..')})


def _intact(folder: Path) -> bool:
    """Whether a scenario folder is usable: without a version.json always, else only whole."""
    try:
        version = ScenarioVersion.read(folder)
        if version is not None:
            version.check(folder)
    except IncompleteScenario as exc:
        logger.warning('ignoring scenario %s: %s', folder, exc)
        return False
    return True


class ScenarioFolderResolver(SimplePathResolver):
    """Scenarios in one folder, one that came from the store only when it is whole."""

    async def resolve(self, identifier: Identifier) -> Path | None:
        found = await super().resolve(identifier)
        return found if found is not None and await asyncio.to_thread(_intact, found) else None


class StoredScenarioResolver(NetResolver['ScenarioIdentifier']):
    """Resolves scenarios published on their own.

    Every version is kept whole in a folder of its own that never changes, `<world>/scenarios/<name>/<version>/<name>`.
    A process keeps the version it resolved first.
    """

    _PATTERN = f'*/scenarios/*/{VERSION_FILE}'

    def __init__(self, _T: type['ScenarioIdentifier'], /, provider: str) -> None:
        super().__init__(_T, provider=provider, formats=(), annotated=False)
        self._path = ARENA_ASSETS_DIR / '_scenarios' / provider
        self._kept: dict[str, Path] = {}
        self._missed: dict[str, float] = {}
        self._refreshed_at = 0.0

    def invalidate(self) -> None:
        super().invalidate()
        self._kept.clear()
        self._missed.clear()

    def _net(self, *args: str) -> list[str]:
        return [*ASSETS_CLI, '-s', 'net', '--silence', str(SILENCE_S), '--deadline', str(DEADLINE_S), self._provider, *args]

    def _current(self, identifier: 'ScenarioIdentifier') -> tuple[Path, float] | None:
        """The version downloaded last and when."""
        folder = self.path / identifier.relpath()
        try:
            raw = json.loads((folder / _CURRENT_FILE).read_text(encoding='utf-8'))
            path, stamp = folder / str(raw['version']) / identifier.scenario, float(raw['stamp'])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return (path, stamp) if path.is_dir() else None

    def _set_current(self, identifier: 'ScenarioIdentifier', version: str, stamp: float) -> None:
        folder = self.path / identifier.relpath()
        partial = folder / f'.{_CURRENT_FILE}.{os.getpid()}.{threading.get_ident()}'
        partial.write_text(json.dumps({'version': version, 'stamp': stamp}), encoding='utf-8')
        partial.replace(folder / _CURRENT_FILE)

    async def _download(self, identifier: 'ScenarioIdentifier') -> Path | None:
        """The store's version of a scenario, whole, None when the store has none."""
        self.path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path, prefix='.fetch-') as staging:
            await self.check_output_async(self._net('fetch', str(identifier.relpath()), '-o', staging))
            return await asyncio.to_thread(self._keep, identifier, Path(staging) / identifier.relpath())

    def _keep(self, identifier: 'ScenarioIdentifier', fetched: Path) -> Path | None:
        if not fetched.is_dir():
            return None
        version = ScenarioVersion.read(fetched)
        if version is None:
            raise IncompleteScenario(f'it has no {VERSION_FILE}, it was not published with arena asset push scenario')
        version.check(fetched)
        for path in [path for path in fetched.rglob('*') if path.is_file()]:
            name = path.relative_to(fetched).as_posix()
            if name != VERSION_FILE and name not in version.files:
                path.unlink()
        if outside := reference_problems(fetched):
            raise IncompleteScenario('; '.join(outside[:3]))
        target = self.path / identifier.relpath() / version.folder / identifier.scenario
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.is_dir() and _intact(target)):
            shutil.rmtree(target, ignore_errors=True)
            with contextlib.suppress(OSError):
                os.rename(fetched, target)
            if not target.is_dir():
                raise OSError(f'could not write {target}')
        self._set_current(identifier, version.folder, time.time())
        return target

    async def resolve(self, identifier: 'ScenarioIdentifier') -> Path | None:
        if self._off() or identifier.scenario == LOCAL_ONLY:
            return None
        key = str(identifier.relpath())
        if key in self._kept:
            return self._kept[key]
        if time.time() - self._missed.get(key, 0.0) < RETRY_S:
            return None
        current = self._current(identifier)
        if current is not None and time.time() - current[1] < self._ttl:
            self._kept[key] = current[0]
            return current[0]
        self._failures.pop(key, None)
        try:
            found = await self._download(identifier)
        except (subprocess.CalledProcessError, OSError, IncompleteScenario) as exc:
            found = None
            self._failures[key] = self._reason(exc)
        if found is None and current is not None:
            reason = self._failures.get(key, 'the store does not have it any more')
            logger.warning('scenario %s: playing the copy downloaded on %s, %s: %s', identifier.name, time.strftime('%Y-%m-%d', time.localtime(current[1])) if current[1] > 1 else 'an earlier day', self._provider, reason)
            self._stale.add(identifier)
            found = current[0]
        if found is None:
            self._missed[key] = time.time()
            return None
        self._kept[key] = found
        return found

    async def locate(self, identifier: 'ScenarioIdentifier') -> Path | None:
        if self._off() or identifier.scenario == LOCAL_ONLY:
            return None
        current = self._current(identifier)
        if current is not None and time.time() - current[1] < self._ttl:
            return current[0]
        try:
            output = await self.check_output_async(self._net('exists', '--no-annotation', str(identifier.relpath() / VERSION_FILE)))
        except (subprocess.CalledProcessError, OSError) as exc:
            logger.warning('could not check scenario %s on %s: %s', identifier.name, self._provider, self._reason(exc))
            if current is None:
                return None
            self._stale.add(identifier)
            return current[0]
        if output.decode().strip().splitlines()[-1:] != ['1']:
            return None
        return current[0] if current is not None else self.path / identifier.relpath()

    def expire(self, identifier: 'ScenarioIdentifier | None' = None) -> int:
        if identifier is None:
            self._listing_path.unlink(missing_ok=True)
        wanted = list(self._cached()) if identifier is None else [identifier]
        expired = 0
        for item in wanted:
            if (current := self._current(item)) is not None:
                self._set_current(item, current[0].parent.name, 1.0)
                expired += 1
        self.invalidate()
        return expired

    def _cached(self) -> Iterator['ScenarioIdentifier']:
        for path in sorted(self.path.glob(f'*/scenarios/*/{_CURRENT_FILE}')):
            yield from self._parse_listing([path.parent.relative_to(self.path).as_posix()])

    def _listing_args(self) -> list[str]:
        return self._net('list', '--match', self._PATTERN)

    def _store_listing(self, output: bytes) -> list[str]:
        lines = [line.strip() for line in output.decode().splitlines() if line.strip()]
        with contextlib.suppress(OSError):
            self._listing_path.parent.mkdir(parents=True, exist_ok=True)
            partial = self._listing_path.with_name(f'{self._listing_path.name}.{os.getpid()}.{threading.get_ident()}')
            partial.write_text(''.join(f'{line}\n' for line in lines), encoding='utf-8')
            partial.replace(self._listing_path)
        return lines

    def _last_listing(self) -> list[str]:
        try:
            return self._listing_path.read_text(encoding='utf-8').splitlines()
        except OSError:
            return []

    def _listing(self) -> list[str]:
        return super()._listing() or self._last_listing()

    async def _listing_async(self) -> list[str]:
        return await super()._listing_async() or self._last_listing()

    def known(self) -> list['ScenarioIdentifier']:
        """The cached scenarios and those of the last store list, an old list read again in the background."""
        if self._off():
            return []
        if self._cached_listing() is None and time.time() - self._refreshed_at > RETRY_S:
            self._refreshed_at = time.time()
            threading.Thread(target=self._listing, name='scenario_list', daemon=True).start()
        return [*self._cached(), *self._parse_listing(self._last_listing())]

    def listall(self, *, network: bool = False, **kwargs: bool) -> Iterator['ScenarioIdentifier']:
        del kwargs
        if self._off():
            return
        yield from self._cached()
        if network:
            yield from self._parse_listing(self._listing())

    async def listall_async(self, *, network: bool = False, **kwargs: bool) -> list['ScenarioIdentifier']:
        del kwargs
        if self._off():
            return []
        return [*self._cached(), *(self._parse_listing(await self._listing_async()) if network else ())]


def stored_resolvers(identifier: type['ScenarioIdentifier']) -> list[StoredScenarioResolver]:
    return [StoredScenarioResolver(identifier, provider) for provider in WORLD_PROVIDERS]


_announced: set[str] = set()


def announce(name: str, folder: Path, world_version: Callable[[], WorldVersion], log: Callable[[str], object]) -> None:
    """Name the version of a scenario that came from the store, and warn when the world is not the one it was made for, once per process."""
    if str(folder) in _announced:
        return
    _announced.add(str(folder))
    version = ScenarioVersion.read(folder)
    if version is None:
        return
    log(f'scenario {name} comes from the asset store, version {version.id}')
    here = world_version()
    if not version.made_for.matches(here):
        log(f'scenario {name} was made for version {version.made_for.short} of world {version.world}, this one is {here.short}: check that its places still fit, then publish it again with `arena asset push scenario {name}`')
