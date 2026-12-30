from __future__ import annotations

import abc
import asyncio
import contextlib
import enum
import itertools
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import typing
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import attrs
from typing_extensions import Self

from arena_simulation_setup import (
    ARENA_ASSETS_DIR,
    DOMAIN_DEFAULT,
    NO_ASSETS_DIR,
)
from arena_simulation_setup.utils.cattrs import Idempotent, Parseable, Serializable

DEFAULT_BUCKET = 'arena-public'


def providers(env: str) -> Sequence[str]:
    """Asset store sources for one asset family: *env*, then `ARENA_BUCKETS` (default `arena-public`), deduplicated, `default` standing for `arena-public`."""
    entries = [*os.environ.get(env, '').split(','), *(os.environ.get('ARENA_BUCKETS') or DEFAULT_BUCKET).split(',')]
    return list(dict.fromkeys(DEFAULT_BUCKET if p == 'default' else p for p in entries if p))


NETWORK_PROVIDERS: Sequence[str] = providers('ASSET_BUCKETS')
WORLD_PROVIDERS: Sequence[str] = providers('WORLD_BUCKETS')
BENCHMARK_PROVIDERS: Sequence[str] = providers('BENCHMARK_BUCKETS')


SUBPROCESS_STOP_S = 10.0
ASSETS_CLI = (sys.executable, '-m', 'arena_assets')


async def _subprocess_output(args: Sequence[str], **kwargs: typing.Any) -> bytes:
    """Run *args* and return its stdout, interrupting and reaping it when the caller is cancelled."""
    process = typing.cast('subprocess.Popen[bytes]', subprocess.Popen(list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs))
    try:
        stdout, stderr = await _in_thread(process.communicate)
    except BaseException:
        await _in_thread(_stop, process)
        raise
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode or -1, list(args), output=stdout, stderr=stderr)
    return stdout


async def _in_thread(fn: Callable[..., ResultT], *args: typing.Any) -> ResultT:
    loop = asyncio.get_running_loop()
    future: asyncio.Future[ResultT] = loop.create_future()

    def settle(result: ResultT | None, exc: BaseException | None) -> None:
        if future.done():
            return
        if exc is None:
            future.set_result(typing.cast(ResultT, result))
        else:
            future.set_exception(exc)

    def run() -> None:
        result: ResultT | None = None
        error: BaseException | None = None
        try:
            result = fn(*args)
        except BaseException as exc:
            error = exc
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(settle, result, error)

    threading.Thread(target=run, daemon=True).start()
    return await future


def _stop(process: subprocess.Popen[bytes]) -> None:
    for sig in (signal.SIGINT, signal.SIGKILL):
        if process.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            process.send_signal(sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(SUBPROCESS_STOP_S)
            return


def _finish_pending(loop: asyncio.AbstractEventLoop) -> None:
    pending = asyncio.all_tasks(loop)
    for task in pending:
        task.cancel()
    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


# Utils


class PathContainer:
    def __init__(self, path: Path):
        self._path: Path = path

    @property
    def path(self) -> Path:
        return self._path


class PathView(PathContainer):
    @property
    def name(self) -> str:
        return self.path.name


class DynamicPath(PathContainer):
    @PathContainer.path.setter
    def path(self, value: Path):
        self._path = value

    def __init__(self, path: Path = Path('/dev/null')):
        super().__init__(path)


class DynamicPathList:
    def __init__(self) -> None:
        self.paths: list[Path] = []


def local_root() -> Path:
    """The writable local asset root, ARENA_ASSETS_DIR_LOCAL as set at call time."""
    return Path(os.getenv('ARENA_ASSETS_DIR_LOCAL', ARENA_ASSETS_DIR / 'local'))


def imported_root() -> Path:
    """The imported asset root, ARENA_ASSETS_DIR_IMPORTED else ARENA_ASSETS_DIR/_imported as set at call time, an empty value counting as unset."""
    imported = os.getenv('ARENA_ASSETS_DIR_IMPORTED')
    if imported:
        return Path(imported)
    return Path(os.getenv('ARENA_ASSETS_DIR') or ARENA_ASSETS_DIR) / '_imported'


class RootPath(DynamicPath):
    """root() at every read, or the path assigned to it."""

    def __init__(self, root: Callable[[], Path]) -> None:
        super().__init__()
        self._root = root
        self._assigned: Path | None = None

    @property
    def path(self) -> Path:
        return self._assigned if self._assigned is not None else self._root()

    @path.setter
    def path(self, value: Path) -> None:
        self._assigned = value


class LocalRootPath(RootPath):
    """local_root() at every read, or the path assigned to it."""

    def __init__(self) -> None:
        super().__init__(local_root)


class DynamicPaths:
    SCENARIO = DynamicPath()
    WORLD = DynamicPath()
    LINKED = DynamicPathList()
    ARENA = LocalRootPath()
    IMPORTED = RootPath(imported_root)

    @classmethod
    def as_resolvers(cls, _T: type[IdentifierT], /) -> Iterable[ResolverBase[IdentifierT]]:
        yield DynamicPathResolver(_T, cls.WORLD, fn=lambda p: p / 'assets')
        yield DynamicPathListResolver(_T, cls.LINKED, fn=lambda p: p / 'assets')
        yield DynamicPathResolver(_T, cls.ARENA)
        yield DynamicPathResolver(_T, cls.IMPORTED)


IdentifierT = typing.TypeVar('IdentifierT', bound='IdentifierProtocol')


@typing.runtime_checkable
class References(typing.Protocol):
    """A loaded asset that names further assets, so closures can walk through it."""

    def identifiers(self) -> Iterable[Identifier]: ...


class Verdict(enum.Enum):
    HIT = 'hit'
    MISS = 'miss'
    SHADOWED = 'shadowed'
    STALE = 'stale'


@attrs.define
class ResolverVerdict:
    """One resolver's answer for one identifier, as reported by ``Identifier.probe``."""

    resolver: ResolverBase
    verdict: Verdict
    path: Path | None = None


class ResolverBase(abc.ABC, typing.Generic[IdentifierT]):
    """
    Base class for resolvers.
    """

    @property
    def _asset_type(self) -> str:
        return self._IdentifierT.label()

    _cache: dict[IdentifierT, Path] = attrs.field(factory=dict, init=False)

    def __init__(self, _T: type[IdentifierT], /):
        self._IdentifierT: type[IdentifierT] = _T
        self._cache = {}

    async def resolve(self, identifier: IdentifierT) -> Path | None:
        """Read path for *identifier*, fetching if this resolver can. None if unavailable here."""
        del identifier
        return None

    async def locate(self, identifier: IdentifierT) -> Path | None:
        """Where *identifier* would resolve, without transferring anything."""
        return await self.resolve(identifier)

    def is_stale(self, identifier: IdentifierT) -> bool:
        """Whether the last answer for *identifier* was served from an expired cache."""
        del identifier
        return False

    def destination(self, identifier: IdentifierT) -> Path | None:
        """Write path for *identifier*. None for resolvers that are not write targets."""
        del identifier
        return None

    def invalidate(self):
        self._cache.clear()

    def listall(self, **kwargs: bool) -> Iterator[IdentifierT]:
        """
        List all local assets available. Builds the cache in the process.
        """
        return iter(())

    async def listall_async(self, **kwargs: bool) -> list[IdentifierT]:
        """Non-blocking variant for callers on an event loop. Default: sync listall."""
        return list(self.listall(**kwargs))

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}<{self._asset_type}>'


class PathResolverBase(ResolverBase[IdentifierT], abc.ABC, typing.Generic[IdentifierT]):
    """
    Resolve asset paths from disk.
    """

    _listall_cache: tuple[Path, list[IdentifierT]] | None = None

    # file suffixes probed in order for a relpath that carries none of them
    suffixes: typing.ClassVar[tuple[str, ...]] = ()

    @property
    @abc.abstractmethod
    def path(self) -> Path: ...

    def _candidates(self, relpath: Path) -> list[Path]:
        if not self.suffixes or relpath.name.endswith(self.suffixes):
            return [relpath]
        return [relpath.with_name(relpath.name + suffix) for suffix in self.suffixes]

    async def resolve(self, identifier: IdentifierT) -> Path | None:
        if identifier not in self._cache:
            for candidate in self._candidates(identifier.relpath()):
                if (self.path / candidate).exists():
                    self._cache[identifier] = self.path / candidate
                    break
        return self._cache.get(identifier, None)

    # os.walk's syscalls each drop the GIL, so on a busy node's event loop the walk stretches
    # from milliseconds to seconds. The async variant enumerates in a child process instead.
    _WALK_SCRIPT = """import os, sys
root = sys.argv[1]
for path, _, files in os.walk(root):
    sys.stdout.write('\\0'.join([os.path.relpath(path, root), *files]) + '\\n')
"""

    def _identify(self, relpath: Path, files: Iterable[str]) -> tuple[IdentifierT | None, list[IdentifierT]]:
        """The directory itself as an asset, else the assets among the files it holds, hidden entries never."""
        if any(part.startswith('.') for part in relpath.parts):
            return None, []
        try:
            return self._IdentifierT.from_relpath(relpath), []
        except Exception:
            pass

        found: list[IdentifierT] = []
        for file in files:
            if file.lower() == 'readme.md' or file.startswith('.'):
                continue
            try:
                found.append(self._IdentifierT.from_relpath(relpath / file))
            except Exception:
                pass
        return None, found

    def listall(self, **kwargs: bool) -> Iterator[IdentifierT]:
        source = self.path
        if not source.is_dir():
            yield from ()
            return
        for root, dirs, files in os.walk(source):
            asset, found = self._identify(Path(root).relative_to(source), files)
            if asset is not None:
                yield asset
                # don't recurse
                dirs.clear()
                continue
            yield from found

    async def listall_async(self, **kwargs: bool) -> list[IdentifierT]:
        source = self.path
        if self._listall_cache is not None and self._listall_cache[0] == source:
            return list(self._listall_cache[1])
        if not source.is_dir():
            return []

        try:
            output = await _subprocess_output([sys.executable, '-c', self._WALK_SCRIPT, str(source)])
        except (OSError, subprocess.CalledProcessError):
            import traceback

            logging.warning(traceback.format_exc())
            return list(self.listall(**kwargs))

        result: list[IdentifierT] = []
        pruned: set[str] = set()
        for line in output.decode().splitlines():
            relpath, *files = line.split('\0')
            rel = Path(relpath)
            if any(str(parent) in pruned for parent in rel.parents):
                continue
            asset, found = self._identify(rel, files)
            if asset is not None:
                result.append(asset)
                pruned.add(relpath)
                continue
            result.extend(found)

        self._listall_cache = (source, result)
        return list(result)

    def invalidate(self):
        super().invalidate()
        self._listall_cache = None

    def __repr__(self) -> str:
        return f"{super().__repr__()}(path={self.path})"


class SimplePathResolver(PathResolverBase[IdentifierT], typing.Generic[IdentifierT]):
    """
    Resolve asset paths from a single disk location.
    """

    def __init__(self, _T: type[IdentifierT], /, path: Path, **kwargs: object) -> None:
        super().__init__(_T, **kwargs)
        self._path = path

    @property
    def path(self) -> Path:
        return self._path


class DynamicPathResolver(PathResolverBase[IdentifierT], typing.Generic[IdentifierT]):
    """
    Resolve asset paths from a dynamic disk location.
    """

    def __init__(self, _T: type[IdentifierT], /, path: DynamicPath, *, fn: typing.Callable[[Path], Path] | None = None, **kwargs: object) -> None:
        super().__init__(_T, **kwargs)
        if fn is None:

            def _identity_fn(p: Path) -> Path:
                return p

            fn = _identity_fn
        self._dynamic_path = path
        self._fn = fn

    @property
    def path(self) -> Path:
        return self._fn(self._dynamic_path.path)


class LocalResolver(PathResolverBase[IdentifierT], typing.Generic[IdentifierT]):
    """Reads and writes `subdir` of the local root, which is looked up again at every use."""

    def __init__(self, _T: type[IdentifierT], /, subdir: str, **kwargs: object) -> None:
        super().__init__(_T, **kwargs)
        self._subdir = subdir

    @property
    def path(self) -> Path:
        return local_root() / self._subdir

    async def resolve(self, identifier: IdentifierT) -> Path | None:
        root = self.path
        return next((root / candidate for candidate in self._candidates(identifier.relpath()) if (root / candidate).exists()), None)

    async def listall_async(self, **kwargs: bool) -> list[IdentifierT]:
        self._listall_cache = None
        return await super().listall_async(**kwargs)

    def destination(self, identifier: IdentifierT) -> Path | None:
        return self.path / identifier.relpath()


class DynamicPathListResolver(ResolverBase[IdentifierT], typing.Generic[IdentifierT]):
    """
    Resolve asset paths from a dynamic list of disk locations, the first one holding the asset wins.
    """

    def __init__(self, _T: type[IdentifierT], /, paths: DynamicPathList, *, fn: typing.Callable[[Path], Path]) -> None:
        super().__init__(_T)
        self._paths = paths
        self._fn = fn

    def _resolvers(self) -> list[SimplePathResolver[IdentifierT]]:
        return [SimplePathResolver(self._IdentifierT, self._fn(path)) for path in self._paths.paths]

    async def resolve(self, identifier: IdentifierT) -> Path | None:
        for resolver in self._resolvers():
            found = await resolver.resolve(identifier)
            if found is not None:
                return found
        return None

    def listall(self, **kwargs: bool) -> Iterator[IdentifierT]:
        for resolver in self._resolvers():
            yield from resolver.listall(**kwargs)


class NetResolver(SimplePathResolver[IdentifierT], ResolverBase[IdentifierT], typing.Generic[IdentifierT]):
    """
    Resolve asset paths from network. The TTL governs refresh, not availability: an
    expired cache entry is served when the provider cannot be reached.
    """

    _TTL_MARKER = '.ttl'

    def __init__(
        self,
        _T: type[IdentifierT],
        /,
        provider: str,
        *,
        formats: Iterable[str] | None = None,
        ttl: int | None = None,
        annotated: bool = True,
        list_prefix: str = '',
        list_containing: str = '',
        **kwargs: object,
    ) -> None:
        path = ARENA_ASSETS_DIR / provider
        super().__init__(_T, path=path, **kwargs)
        self._provider: str = provider
        # payloads without an annotation.yaml sentinel are enumerated by directory instead
        self._annotated = annotated
        self._list_prefix = list_prefix
        self._list_containing = list_containing

        # formats=() opts out of the model-format filter, which would otherwise drop
        # every non-model file in a payload (meshes, scenario.json, map images).
        self._formats = list(formats) if formats is not None else os.environ.get('ARENA_MODELS_FORMATS', '').split(',')
        self._ttl = ttl if ttl is not None else int(os.environ.get('ARENA_MODELS_TTL', '86400'))
        self._listing_ttl = int(os.environ.get('ARENA_MODELS_TTL', '86400'))
        self._pending: dict[str, list[asyncio.Future[Path | None]]] = {}
        self._flush_scheduled = False
        self._batch_lock = asyncio.Lock()
        self._stale: set[IdentifierT] = set()
        self._failures: dict[str, str] = {}
        self._absent: set[str] = set()

    def invalidate(self):
        super().invalidate()
        self._stale.clear()
        self._absent.clear()

    def is_stale(self, identifier: IdentifierT) -> bool:
        return identifier in self._stale

    def failure(self, identifier: IdentifierT) -> str | None:
        """Why the bucket gave no answer for *identifier*, None when it did."""
        if ARENA_ASSETS_DIR == NO_ASSETS_DIR:
            return 'no asset cache directory: set ARENA_DATA_DIR or ARENA_ASSETS_DIR'
        if self._off():
            return 'switched off by ARENA_ASSETS_NET=off'
        return self._failures.get(str(identifier.relpath()))

    @staticmethod
    def _reason(error: Exception) -> str:
        if isinstance(error, subprocess.CalledProcessError):
            lines = (error.stderr or b'').decode(errors='replace').strip().splitlines()
            if lines:
                return lines[-1].removeprefix('error: ')
        return str(error)

    def expire(self, identifier: IdentifierT | None = None) -> int:
        """Expire one complete cache entry, or every one in the bucket plus its listings."""
        if identifier is None:
            for listing in self.path.glob(f'{self._LISTING_FILE}*'):
                listing.unlink()
            entries = [marker.parent for marker in self.path.rglob(self._TTL_MARKER)]
        else:
            entries = [self.path / identifier.relpath()]
        expired = [entry for entry in entries if entry.is_dir() and self._complete(entry)]
        for entry in expired:
            (entry / self._TTL_MARKER).write_text('1')
        self.invalidate()
        return len(expired)

    def forget(self, identifier: IdentifierT) -> None:
        """Delete the cached copy of *identifier*."""
        cached = self.path / identifier.relpath()
        if cached.is_dir():
            shutil.rmtree(cached)
        self.invalidate()

    def _complete(self, candidate: Path) -> bool:
        """Fully fetched once: the marker is written only after a successful fetch."""
        if not candidate.is_dir():
            return candidate.exists()
        try:
            return int((candidate / self._TTL_MARKER).read_text().strip()) > 0
        except (OSError, ValueError):
            return False

    def _serve_stale(self, identifier: IdentifierT, candidate: Path) -> Path | None:
        if not self._complete(candidate):
            return None
        logging.warning('%s: %s unreachable, serving expired cache %s', type(self).__name__, self._provider, candidate)
        self._stale.add(identifier)
        return candidate

    @staticmethod
    def _off() -> bool:
        return os.environ.get('ARENA_ASSETS_NET') == 'off' or ARENA_ASSETS_DIR == NO_ASSETS_DIR

    @classmethod
    async def check_output_async(cls, args: Iterable[str], **kwargs: typing.Any) -> bytes:
        return await _subprocess_output(list(args), **kwargs)

    async def _batch_request(self, relpath: str) -> Path | None:
        loop = asyncio.get_event_loop()
        future: asyncio.Future[Path | None] = loop.create_future()
        async with self._batch_lock:
            self._pending.setdefault(relpath, []).append(future)
            if not self._flush_scheduled:
                self._flush_scheduled = True
                asyncio.create_task(self._flush())
        return await future

    async def _flush(self):
        # yield once so that requests arriving in the same tick are collected
        await asyncio.sleep(0)

        async with self._batch_lock:
            batch = dict(self._pending)
            self._pending.clear()
            self._flush_scheduled = False

        relpaths = list(batch.keys())
        root_path = ARENA_ASSETS_DIR / self._provider
        logging.info(
            "Batched fetch of %d asset(s) from provider %s: %s",
            len(relpaths),
            self._provider,
            relpaths,
        )

        try:
            await self.check_output_async(
                [
                    *ASSETS_CLI,
                    '-s',
                    'net',
                    self._provider,
                    'fetch',
                    *relpaths,
                    '-o',
                    str(root_path),
                    *itertools.chain.from_iterable(('--format', fmt) for fmt in self._formats if fmt),
                ]
            )
            stamp = str(int(time.time()))
            for relpath, futures in batch.items():
                self._failures.pop(relpath, None)
                target = root_path / relpath
                result = target if target.exists() else None
                if result is None:
                    self._absent.add(relpath)
                if result is not None and result.is_dir():
                    try:
                        (result / self._TTL_MARKER).write_text(stamp)
                    except OSError:
                        pass
                for fut in futures:
                    if not fut.done():
                        fut.set_result(result)
        except Exception as e:
            reason = self._reason(e)
            logging.warning('%s: fetching %s from %s failed: %s', type(self).__name__, ', '.join(relpaths), self._provider, reason)
            for relpath, futures in batch.items():
                self._failures[relpath] = reason
                for fut in futures:
                    if not fut.done():
                        fut.set_result(None)

    async def resolve(self, identifier: IdentifierT) -> Path | None:
        if self._off():
            return None
        if identifier in self._cache:
            return self._cache[identifier]
        relpath = str(identifier.relpath())
        if relpath in self._absent:
            return None

        candidate = self.path / identifier.relpath()
        if candidate.is_dir():
            marker = candidate / self._TTL_MARKER
            try:
                stamp = int(marker.read_text().strip())
            except (OSError, ValueError):
                stamp = 0
            if stamp and time.time() - stamp < self._ttl:
                self._cache[identifier] = candidate
                return candidate

        result = await self._batch_request(relpath)
        if result is None:
            result = self._serve_stale(identifier, candidate)
        if result is not None:
            self._cache[identifier] = result

        return self._cache.get(identifier, None)

    def _fresh(self, candidate: Path) -> bool:
        """A cache entry counts only while its TTL marker is current, as in resolve()."""
        if not candidate.is_dir():
            return candidate.exists()
        try:
            stamp = int((candidate / self._TTL_MARKER).read_text().strip())
        except (OSError, ValueError):
            return False
        return bool(stamp) and time.time() - stamp < self._ttl

    async def locate(self, identifier: IdentifierT) -> Path | None:
        if self._off():
            return None
        candidate = self.path / identifier.relpath()
        if self._fresh(candidate):
            return candidate
        try:
            output = await self.check_output_async(
                [
                    *ASSETS_CLI,
                    '-s',
                    'net',
                    self._provider,
                    'exists',
                    '--no-annotation',
                    str(identifier.relpath()),
                ]
            )
        except (subprocess.CalledProcessError, OSError) as e:
            # a failed check is not an absent asset, so say so rather than reporting a silent miss
            logging.warning('%s: could not check %s on %s: %s', type(self).__name__, identifier.relpath(), self._provider, self._reason(e))
            return self._serve_stale(identifier, candidate)
        return candidate if output.decode().strip().splitlines()[-1:] == ['1'] else None

    _LISTING_FILE = '.listing'
    _listing_inflight: typing.ClassVar[dict[str, asyncio.Future[list[str]]]] = {}

    @property
    def _listing_path(self) -> Path:
        # one listing file per listing command: kinds sharing a bucket list different prefixes
        suffix = '' if self._annotated else f'-{self._list_prefix or "children"}'
        return self.path / f'{self._LISTING_FILE}{suffix}'

    def _listing_args(self) -> list[str]:
        """Remote listing command. Annotated payloads are found by sentinel scan, everything
        else by listing the children of the prefix its identifiers live under."""
        argv = [*ASSETS_CLI, '-s', 'net', self._provider, 'list']
        if self._annotated:
            return argv
        containing = ('--containing', self._list_containing) if self._list_containing else ()
        return [*argv, '--children', *((self._list_prefix,) if self._list_prefix else ()), *containing]

    def _cached_listing(self) -> list[str] | None:
        """Bucket listing from disk if younger than the listing TTL, else None."""
        try:
            stat = self._listing_path.stat()
        except OSError:
            return None
        if time.time() - stat.st_mtime >= self._listing_ttl:
            return None
        return self._listing_path.read_text().splitlines()

    def _store_listing(self, output: bytes) -> list[str]:
        lines = [line.strip() for line in output.decode().splitlines() if line.strip()]
        if not lines:
            return lines
        try:
            self._listing_path.parent.mkdir(parents=True, exist_ok=True)
            self._listing_path.write_text('\n'.join(lines) + '\n')
        except OSError:
            pass
        return lines

    def _listing(self) -> list[str]:
        cached = self._cached_listing()
        if cached is not None:
            return cached
        try:
            return self._store_listing(subprocess.check_output(self._listing_args(), stderr=subprocess.PIPE))
        except (subprocess.CalledProcessError, OSError) as e:
            logging.warning('%s: listing %s failed: %s', type(self).__name__, self._provider, self._reason(e))
            return []

    async def _listing_async(self) -> list[str]:
        cached = self._cached_listing()
        if cached is not None:
            return cached
        key = str(self._listing_path)
        inflight = self._listing_inflight.get(key)
        if inflight is not None:
            return await inflight
        future: asyncio.Future[list[str]] = asyncio.get_running_loop().create_future()
        self._listing_inflight[key] = future
        try:
            lines = self._store_listing(await self.check_output_async(self._listing_args()))
        except (subprocess.CalledProcessError, OSError) as e:
            logging.warning('%s: listing %s failed: %s', type(self).__name__, self._provider, self._reason(e))
            lines = []
        finally:
            del self._listing_inflight[key]
        future.set_result(lines)
        return lines

    def _parse_listing(self, lines: Iterable[str]) -> Iterator[IdentifierT]:
        for line in lines:
            try:
                yield self._IdentifierT.from_relpath(Path(line))
            except Exception:
                pass

    def listall(self, *, network: bool = False, **kwargs: bool) -> Iterator[IdentifierT]:
        """
        List all assets available. When *network* is True, also queries the
        remote provider (bucket listing cached on disk for ARENA_MODELS_TTL seconds).
        """
        if self._off():
            return
        yield from super(SimplePathResolver, self).listall(**kwargs)
        if network:
            yield from self._parse_listing(self._listing())

    async def listall_async(self, *, network: bool = False, **kwargs: bool) -> list[IdentifierT]:
        if self._off():
            return []
        result = await super(SimplePathResolver, self).listall_async(**kwargs)
        if network:
            result.extend(self._parse_listing(await self._listing_async()))
        return result

    def __repr__(self) -> str:
        return f"{super().__repr__()}(net={self._provider})"

    @classmethod
    def all(
        cls,
        _T: type[IdentifierT],
        /,
        providers: Iterable[str] = NETWORK_PROVIDERS,
        *,
        formats: Iterable[str] | None = None,
        ttl: int | None = None,
        annotated: bool = True,
        list_prefix: str = '',
        list_containing: str = '',
    ) -> Iterable[Self]:
        for provider in providers:
            yield cls(_T, provider=provider, formats=formats, ttl=ttl, annotated=annotated, list_prefix=list_prefix, list_containing=list_containing)


class FallbackResolver(ResolverBase[IdentifierT], typing.Generic[IdentifierT]):
    """
    Write target. Never answers reads, so it cannot shadow a real source.
    """

    def __init__(self, _T: type[IdentifierT], /, path: Path, **kwargs: object) -> None:
        super().__init__(_T, **kwargs)
        self._path = path

    def destination(self, identifier: IdentifierT) -> Path | None:
        return self._path / identifier.relpath()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({repr(self._path)})"


# IDENTIFIERS


T = typing.TypeVar('T')
T_co = typing.TypeVar('T_co', covariant=True)
ResultT = typing.TypeVar('ResultT')


class IdentifierProtocol(typing.Protocol[T_co]):
    async def resolve(self, **kwargs: object) -> T_co:
        """Resolve and load the asset referenced by this identifier."""
        ...

    @property
    def shortname(self) -> str:
        """Get the short name of the identifier."""
        ...

    def relpath(self) -> Path: ...

    @classmethod
    def from_relpath(cls, relpath: Path) -> Self: ...

    @classmethod
    def label(cls) -> str:
        """Short label for the identifier type."""
        ...

    @classmethod
    def listall(cls, **kwargs: bool) -> Iterator[Self]:
        """List all local assets available."""
        ...

    @classmethod
    async def listall_async(cls, **kwargs: bool) -> list[Self]:
        """Non-blocking listall for callers on an event loop."""
        ...


@attrs.define(eq=False, hash=False)
class Identifier(IdentifierProtocol[T], Parseable, Serializable, Idempotent, typing.Generic[T]):
    """Represents an identifier referencing an path."""

    name: str

    # True where load() returns a References, so closure walks recurse instead of
    # fetching every leaf just to find out it names nothing
    NESTS: typing.ClassVar[bool] = False

    @property
    def shortname(self) -> str:
        return self.name

    def relpath(self) -> Path:
        return Path(self.name)

    def _require_name(self) -> None:
        if not self.name:
            raise FileNotFoundError(f'{self.shortname!r} names no asset, its name is empty')

    async def resolve_path(self) -> Path:
        self._require_name()
        for resolver in self._resolvers:
            resolved = await resolver.resolve(self)
            if resolved is not None:
                return resolved
        msg = f'{self} not found among'
        for resolver in self._resolvers:
            msg += f'\n\t{repr(resolver)}'
        raise FileNotFoundError(msg)

    def explain_miss(self) -> str:
        """Why the last resolve found nothing: every source without it, or the buckets that gave no answer."""
        if not self.name:
            return 'names no asset, its name is empty'
        silent = {resolver: reason for resolver in self._resolvers if isinstance(resolver, NetResolver) and (reason := resolver.failure(self)) is not None}
        looked = ', '.join(repr(resolver) for resolver in self._resolvers if resolver not in silent)
        if silent:
            return f'is not on this machine and could not be fetched ({", ".join(f"{resolver!r}: {reason}" for resolver, reason in silent.items())}), looked in {looked}'
        return f'does not exist, looked in {looked}'

    async def resolve_write_path(self) -> Path:
        """Where this identifier is written. Never a cache, never the network."""
        self._require_name()
        for resolver in self._resolvers:
            destination = resolver.destination(self)
            if destination is not None:
                return destination
        raise FileNotFoundError(f'no write destination registered for {self}')

    def resolve_write_sync(self) -> T:
        """Synchronously load the write target for this identifier, creating nothing."""
        return self._run_sync(self._resolve_write())

    async def _resolve_write(self) -> T:
        path = await self.resolve_write_path()
        return await asyncio.to_thread(self.load, path)

    async def resolve_source(self, *, network: bool = True) -> ResolverVerdict:
        """The resolver that answers for this identifier, stopping at the first hit, the asset store left unasked without `network`."""
        self._require_name()
        for resolver in self._resolvers:
            if not network and isinstance(resolver, NetResolver):
                continue
            located = await resolver.locate(self)
            if located is not None:
                return ResolverVerdict(resolver, Verdict.STALE if resolver.is_stale(self) else Verdict.HIT, located)
        msg = f'{self} not found among'
        for resolver in self._resolvers:
            msg += f'\n\t{repr(resolver)}'
        raise FileNotFoundError(msg)

    def resolve_source_sync(self, *, network: bool = True) -> ResolverVerdict:
        return self._run_sync(self.resolve_source(network=network))

    async def probe(self) -> list[ResolverVerdict]:
        """Verdict per resolver, in order, without transferring anything."""
        if not self.name:
            return [ResolverVerdict(resolver, Verdict.MISS) for resolver in self._resolvers]
        verdicts: list[ResolverVerdict] = []
        found = False
        for resolver in self._resolvers:
            located = await resolver.locate(self)
            if located is None:
                verdicts.append(ResolverVerdict(resolver, Verdict.MISS))
                continue
            verdict = Verdict.SHADOWED if found else Verdict.STALE if resolver.is_stale(self) else Verdict.HIT
            verdicts.append(ResolverVerdict(resolver, verdict, located))
            found = True
        return verdicts

    def probe_sync(self) -> list[ResolverVerdict]:
        return self._run_sync(self.probe())

    async def resolve(self, **kwargs: object) -> T:
        path = await self.resolve_path()
        return await asyncio.to_thread(self.load, path, **kwargs)

    def resolve_sync(self, **kwargs: object) -> T:
        """Synchronously load the asset referenced by this identifier."""
        return self._run_sync(self.resolve(**kwargs))

    @staticmethod
    def _run_sync(coro: typing.Coroutine[typing.Any, typing.Any, ResultT]) -> ResultT:
        """Drive *coro* on a private loop in its own thread, so sync callers can await, cancelling it when the caller is interrupted."""
        result: ResultT = None  # type: ignore
        exc: Exception | None = None
        loop = asyncio.new_event_loop()
        task = loop.create_task(coro)
        done = threading.Event()

        def _run():
            asyncio.set_event_loop(loop)
            try:
                nonlocal result
                result = loop.run_until_complete(task)
            except asyncio.CancelledError:
                pass
            except Exception as e:
                nonlocal exc
                exc = e
            finally:
                try:
                    _finish_pending(loop)
                    loop.close()
                finally:
                    done.set()

        thread = threading.Thread(target=_run)
        thread.start()
        try:
            done.wait()
        except BaseException:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)
            done.wait()
            raise
        finally:
            thread.join()

        if exc is not None:
            raise exc
        return result

    @abc.abstractmethod
    def load(self, path: Path, /, **kwargs: object) -> T:
        """Load the asset referenced by this identifier."""

    def serialize(self) -> str | tuple[str, dict]:
        return self.shortname

    # Class Methods

    @classmethod
    def label(cls) -> str:
        return cls.__name__

    @classmethod
    def from_relpath(cls, relpath: Path) -> Self:
        assert len(relpath.parts) >= 1, f'Expected at least 1 part in relpath, got {len(relpath.parts)}'
        return cls(name=str(relpath))

    @classmethod
    def parse(cls, value: str | Self) -> Self:
        if isinstance(value, cls):
            return value

        if not isinstance(value, str):
            raise TypeError(f'Expected str, got {repr(value)}')

        return cls(name=value)

    @classmethod
    def converter(cls, *args: object, **kwargs: object) -> typing.Self:
        return super().instance_or(cls.parse)(*args, **kwargs)

    @classmethod
    def listall(cls, **kwargs: bool) -> Iterator[Self]:
        seen: set[str] = set()
        for resolver in cls._resolvers:
            for identifier in resolver.listall(**kwargs):
                if identifier.shortname not in seen:
                    seen.add(identifier.shortname)
                    yield identifier

    @classmethod
    async def listall_async(cls, **kwargs: bool) -> list[Self]:
        seen: set[str] = set()
        result: list[Self] = []
        for resolver in cls._resolvers:
            for identifier in await resolver.listall_async(**kwargs):
                if identifier.shortname not in seen:
                    seen.add(identifier.shortname)
                    result.append(identifier)
        return result

    # Resolvers
    _resolvers: typing.ClassVar[list[ResolverBase]] = []

    @classmethod
    def use(cls, *resolver: ResolverBase[Self]):
        if '_resolvers' not in cls.__dict__:
            cls._resolvers = []
        cls._resolvers.extend(resolver)

    @classmethod
    def inline(cls: type[Self], data: T, /, name: str = '', modifiers: dict | None = None) -> Self:
        """Create an InlineIdentifier containing the given data.

        Args:
            data(T_co): The asset data.
            name(str, optional): The name of the asset. Defaults to ''.
            modifiers(dict | None, optional): The modifiers dict for the asset. Defaults to None.

        Returns:
            InlineIdentifier[T_co]: The created InlineIdentifier.
        """
        del modifiers

        TypedInline = type(f"TypedInline_{cls.__name__}", (InlineIdentifier, cls), {})
        return typing.cast(Self, TypedInline(data, name=name))


@attrs.define(eq=False, hash=False)
class AssetIdentifier(Identifier[T], typing.Generic[T]):
    """Represents an identifier referencing an asset."""

    name: str

    _asset_type: typing.ClassVar[str]

    def relpath(self) -> Path:
        return Path(self._asset_type) / self.name

    @classmethod
    def label(cls) -> str:
        """Short label for the identifier type."""
        return cls._asset_type

    @classmethod
    def from_relpath(cls, relpath: Path) -> Self:
        assert len(relpath.parts) >= 2, f'Expected at least 2 parts in relpath, got {len(relpath.parts)}'
        assert relpath.parts[0] == cls._asset_type, f'Expected asset type {cls._asset_type}, got {relpath.parts[0]}'
        return cls(name=str(Path(*relpath.parts[1:])))


@attrs.define(eq=False, hash=False)
class DomainAssetIdentifier(AssetIdentifier[T], typing.Generic[T]):
    """Represents an identifier referencing an asset."""

    name: str
    domain: str = attrs.field(default=DOMAIN_DEFAULT)

    def __hash__(self) -> int:
        return hash(
            (
                self.domain,
                self.name,
            )
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DomainAssetIdentifier):
            return False
        return self.domain == other.domain and self.name == other.name

    @classmethod
    def parse(cls, value: str | Self) -> Self:  # type: ignore
        """Parse path of the form[domain:]name into an Identifier.

        Args:
            identifier(str): The identifier string to parse.
            default_target(AssetType): The default target type if not specified.
            default_domain(str): The default domain if not specified.

        Returns:
            Identifier: The parsed Identifier object.
        """
        if isinstance(value, cls):
            return value

        if not isinstance(value, str):
            raise TypeError(f'Expected str, got {repr(value)}')

        parts = list(value.split('/', 3))

        if len(parts) > 1 and parts[1] == cls._asset_type:
            # asset type included, shift
            parts.pop(1)
        if len(parts) > 1:
            # domain included
            domain = parts.pop(0)
        else:
            domain = DOMAIN_DEFAULT
        name = "/".join(parts)

        return cls(
            domain=domain,
            name=name,
        )

    @property
    def shortname(self) -> str:
        return f'{self.domain}/{self._asset_type}/{self.name}'

    def relpath(self) -> Path:
        return Path(self.domain) / self._asset_type / self.name

    @classmethod
    def from_relpath(cls, relpath: Path) -> Self:
        assert len(relpath.parts) >= 3, f'Expected at least 3 parts in relpath, got {len(relpath.parts)}'
        assert relpath.parts[1] == cls._asset_type, f'Expected asset type {cls._asset_type}, got {relpath.parts[0]}'
        return cls(domain=relpath.parts[0], name=str(Path(*relpath.parts[2:])))


@attrs.define(eq=False, hash=False)
class ModifiersDomainAssetIdentifier(DomainAssetIdentifier[T], typing.Generic[T]):
    """DomainIdentifiers that supports modifiers."""

    _modifiers: dict | None = attrs.field(default=None, alias='modifiers', repr=False)

    @property
    def modifiers(self) -> dict:
        """Get the modifiers dictionary."""
        return {} if self._modifiers is None else self._modifiers

    def __hash__(self) -> int:
        return hash((self.domain, self.name, frozenset(self.modifiers.items())))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModifiersDomainAssetIdentifier):
            return False
        return self.domain == other.domain and self.name == other.name and self.modifiers == other.modifiers

    @classmethod
    def parse(cls, value: str | tuple[str, dict] | Self) -> Self:  # type: ignore
        """Parse path of the form[domain:]name into an Identifier.

        Args:
            identifier(str): The identifier string to parse.
            default_target(AssetType): The default target type if not specified.
            default_domain(str): The default domain if not specified.

        Returns:
            Identifier: The parsed Identifier object.
        """
        if isinstance(value, DomainAssetIdentifier):
            if isinstance(value, cls):
                return value
            raise TypeError(f'Received Identifier of type {type(value)}, expected {cls}')

        modifiers = None
        if isinstance(value, Iterable) and not isinstance(value, str):
            if not len(value) == 2:
                raise ValueError(f'Expected Iterable of length 2, got {len(value)}')
            value, modifiers = value[0], value[1]

            if not isinstance(value, str):
                raise TypeError(f'Expected value to be str, got {repr(value)}')
            if not isinstance(modifiers, dict):
                raise TypeError(f'Expected modifiers to be dict, got {repr(modifiers)}')

        base = super().parse(value)

        return cls(
            domain=base.domain,
            name=base.name,
            modifiers=modifiers,
        )

    def serialize(self) -> str | tuple[str, dict]:
        base = super().serialize()
        assert isinstance(base, str)
        if self.modifiers is None:
            return base
        return (base, self.modifiers)


class InlineIdentifier(Identifier[T], typing.Generic[T]):
    """An identifier that directly contains the asset data."""

    _data: T

    def __init__(self, data: T, /, name: str = '', **kwargs: object) -> None:
        super().__init__(name=name, **kwargs)
        self._data = data

    def serialize(self) -> str:
        raise TypeError('InlineIdentifier cannot be serialized')

    async def resolve(self, **kwargs: object) -> T:
        del kwargs  # unused
        return self._data

    def load(self, path: Path, /, **kwargs: object) -> T:
        raise NotImplementedError('How did you even get here?')
