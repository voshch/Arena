"""Offline coverage for resolver ordering, probe verdicts, and write-path selection."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import attrs
import pytest

from arena_simulation_setup.tree import (
    DynamicPaths,
    FallbackResolver,
    Identifier,
    SUBPROCESS_STOP_S,
    NetResolver,
    SimplePathResolver,
    Verdict,
    providers,
)


def _make_identifier_cls() -> type[Identifier]:
    """Fresh Identifier subclass per test, so ``_resolvers`` never leaks across tests."""

    @attrs.define(eq=False, hash=False)
    class _TestIdentifier(Identifier[None]):
        _resolvers = []

        def load(self, path: Path, /, **kwargs: object) -> None:
            del path, kwargs
            return None

    return _TestIdentifier


# ---------------------------------------------------------------------------
# Resolver ordering
# ---------------------------------------------------------------------------


def test_earlier_simple_path_resolver_wins(tmp_path):
    cls = _make_identifier_cls()
    root_a = tmp_path / 'a'
    root_b = tmp_path / 'b'
    (root_a / 'thing').mkdir(parents=True)
    (root_b / 'thing').mkdir(parents=True)
    cls.use(SimplePathResolver(cls, path=root_a))
    cls.use(SimplePathResolver(cls, path=root_b))

    ident = cls(name='thing')
    resolved = asyncio.run(ident.resolve_path())
    assert resolved == root_a / 'thing'


def test_first_resolver_without_asset_falls_through(tmp_path):
    cls = _make_identifier_cls()
    root_empty = tmp_path / 'empty'
    root_b = tmp_path / 'b'
    root_empty.mkdir()
    (root_b / 'thing').mkdir(parents=True)
    cls.use(SimplePathResolver(cls, path=root_empty))
    cls.use(SimplePathResolver(cls, path=root_b))

    ident = cls(name='thing')
    resolved = asyncio.run(ident.resolve_path())
    assert resolved == root_b / 'thing'


# ---------------------------------------------------------------------------
# probe() verdicts
# ---------------------------------------------------------------------------


def test_probe_reports_hit_miss_shadowed_in_order(tmp_path):
    cls = _make_identifier_cls()
    root_hit = tmp_path / 'hit'
    root_miss = tmp_path / 'miss'
    root_shadow = tmp_path / 'shadow'
    (root_hit / 'thing').mkdir(parents=True)
    root_miss.mkdir()
    (root_shadow / 'thing').mkdir(parents=True)

    r_hit = SimplePathResolver(cls, path=root_hit)
    r_miss = SimplePathResolver(cls, path=root_miss)
    r_shadow = SimplePathResolver(cls, path=root_shadow)
    cls.use(r_hit, r_miss, r_shadow)

    ident = cls(name='thing')
    verdicts = ident.probe_sync()

    assert [v.resolver for v in verdicts] == [r_hit, r_miss, r_shadow]
    assert [v.verdict for v in verdicts] == [Verdict.HIT, Verdict.MISS, Verdict.SHADOWED]
    assert verdicts[0].path == root_hit / 'thing'
    assert verdicts[1].path is None
    assert verdicts[2].path == root_shadow / 'thing'


def test_probe_all_miss_when_absent_everywhere(tmp_path):
    cls = _make_identifier_cls()
    root_a = tmp_path / 'a'
    root_b = tmp_path / 'b'
    root_a.mkdir()
    root_b.mkdir()
    cls.use(SimplePathResolver(cls, path=root_a), SimplePathResolver(cls, path=root_b))

    ident = cls(name='ghost')
    verdicts = ident.probe_sync()
    assert [v.verdict for v in verdicts] == [Verdict.MISS, Verdict.MISS]


# ---------------------------------------------------------------------------
# destination() / write-path selection
# ---------------------------------------------------------------------------


def test_write_path_uses_fallback_over_simple_resolver(tmp_path):
    cls = _make_identifier_cls()
    root_simple = tmp_path / 'simple'
    root_fallback = tmp_path / 'fallback'
    (root_simple / 'thing').mkdir(parents=True)

    simple = SimplePathResolver(cls, path=root_simple)
    fallback = FallbackResolver(cls, path=root_fallback)
    cls.use(simple, fallback)

    ident = cls(name='thing')
    write_path = asyncio.run(ident.resolve_write_path())
    assert write_path == root_fallback / 'thing'


def test_fallback_resolver_never_a_probe_hit(tmp_path):
    cls = _make_identifier_cls()
    root_simple = tmp_path / 'simple'
    root_fallback = tmp_path / 'fallback'
    (root_simple / 'thing').mkdir(parents=True)

    simple = SimplePathResolver(cls, path=root_simple)
    fallback = FallbackResolver(cls, path=root_fallback)
    cls.use(simple, fallback)

    ident = cls(name='thing')
    verdicts = ident.probe_sync()
    assert [v.verdict for v in verdicts] == [Verdict.HIT, Verdict.MISS]
    assert verdicts[1].resolver is fallback


def test_fallback_resolver_never_a_probe_hit_even_when_only_resolver(tmp_path):
    cls = _make_identifier_cls()
    fallback = FallbackResolver(cls, path=tmp_path)
    cls.use(fallback)

    ident = cls(name='thing')
    verdicts = ident.probe_sync()
    assert [v.verdict for v in verdicts] == [Verdict.MISS]


def test_write_path_raises_without_fallback_resolver(tmp_path):
    cls = _make_identifier_cls()
    cls.use(SimplePathResolver(cls, path=tmp_path))

    ident = cls(name='thing')
    with pytest.raises(FileNotFoundError, match='no write destination registered'):
        asyncio.run(ident.resolve_write_path())


def test_write_path_raises_with_no_resolvers_at_all():
    cls = _make_identifier_cls()

    ident = cls(name='thing')
    with pytest.raises(FileNotFoundError, match='no write destination registered'):
        asyncio.run(ident.resolve_write_path())


# ---------------------------------------------------------------------------
# providers()
# ---------------------------------------------------------------------------


FAMILY = '_ARENA_TEST_PROVIDERS_FAMILY'


def test_providers_default_to_arena_public(monkeypatch):
    monkeypatch.delenv(FAMILY, raising=False)
    monkeypatch.delenv('ARENA_BUCKETS', raising=False)
    assert providers(FAMILY) == ['arena-public']


def test_providers_take_arena_buckets_in_order(monkeypatch):
    monkeypatch.delenv(FAMILY, raising=False)
    monkeypatch.setenv('ARENA_BUCKETS', 'arena-internal,arena-public')
    assert providers(FAMILY) == ['arena-internal', 'arena-public']


def test_providers_put_the_family_entries_first_and_drop_repeats(monkeypatch):
    monkeypatch.setenv(FAMILY, 'default,arena-internal')
    monkeypatch.setenv('ARENA_BUCKETS', 'arena-internal,other')
    assert providers(FAMILY) == ['arena-public', 'arena-internal', 'other']


def test_providers_add_the_default_bucket_to_a_family_entry(monkeypatch):
    monkeypatch.setenv(FAMILY, 'public/worlds')
    monkeypatch.delenv('ARENA_BUCKETS', raising=False)
    assert providers(FAMILY) == ['public/worlds', 'arena-public']


def test_providers_drop_empty_segments(monkeypatch):
    monkeypatch.setenv(FAMILY, 'one,,two,')
    monkeypatch.setenv('ARENA_BUCKETS', ',three,')
    assert providers(FAMILY) == ['one', 'two', 'three']


def test_providers_blank_family_value_reads_arena_buckets(monkeypatch):
    monkeypatch.setenv(FAMILY, '')
    monkeypatch.setenv('ARENA_BUCKETS', '')
    assert providers(FAMILY) == ['arena-public']


def test_providers_are_empty_with_only_commas(monkeypatch):
    monkeypatch.setenv(FAMILY, ',')
    monkeypatch.setenv('ARENA_BUCKETS', ',')
    assert providers(FAMILY) == []


def _registered_identifier_types() -> list[type[Identifier]]:
    """Every shipped Identifier subclass that registers its own resolvers."""
    import arena_simulation_setup.tree.assets.Human  # noqa: F401
    import arena_simulation_setup.tree.assets.Material  # noqa: F401
    import arena_simulation_setup.tree.assets.Object  # noqa: F401
    import arena_simulation_setup.tree.Gesture  # noqa: F401
    import arena_simulation_setup.tree.Wall  # noqa: F401
    import arena_simulation_setup.tree.World  # noqa: F401

    found: list[type[Identifier]] = []
    stack = list(Identifier.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if not cls.__module__.startswith('arena_simulation_setup.tree'):
            continue
        if '_resolvers' in cls.__dict__ and cls._resolvers:
            found.append(cls)
    return found


def test_every_identifier_has_a_read_resolver():
    """FallbackResolver answers no reads, so a type registering only one resolves nothing."""
    types = _registered_identifier_types()
    assert types, 'no identifier types discovered'
    write_only = [cls.__name__ for cls in types if all(isinstance(r, FallbackResolver) for r in cls._resolvers)]
    assert not write_only, f'unresolvable, only a write target registered: {write_only}'


def test_net_listing_args_scans_sentinels_for_annotated_payloads():
    from arena_simulation_setup.tree import NetResolver
    from arena_simulation_setup.tree.assets.Object import ObjectIdentifier

    argv = NetResolver(ObjectIdentifier, provider='b')._listing_args()
    assert argv[-3:] == ['net', 'b', 'list']
    assert '--children' not in argv


def test_net_listing_args_uses_children_and_prefix_for_unannotated_payloads():
    from arena_simulation_setup.tree import NetResolver
    from arena_simulation_setup.tree.World import WorldIdentifier

    worlds = NetResolver(WorldIdentifier, provider='b', annotated=False)._listing_args()
    assert worlds[-2:] == ['list', '--children']

    prefixed = NetResolver(WorldIdentifier, provider='b', annotated=False, list_prefix='suites')._listing_args()
    assert prefixed[-3:] == ['list', '--children', 'suites']


def test_net_listing_args_filter_children_by_contained_file():
    from arena_simulation_setup.tree import NetResolver
    from arena_simulation_setup.tree.World import WorldIdentifier

    argv = NetResolver(WorldIdentifier, provider='b', annotated=False, list_containing='world.yaml')._listing_args()
    assert argv[-3:] == ['--children', '--containing', 'world.yaml']


def test_net_provider_turned_off_misses_without_a_subprocess_and_hides_its_cache(tmp_path):
    entry = tmp_path / 'b' / 'w'
    entry.mkdir(parents=True)
    (entry / '.ttl').write_text(str(int(time.time())))
    script = textwrap.dedent(
        """
        import asyncio
        from arena_simulation_setup.tree import NetResolver
        from arena_simulation_setup.tree.World import WorldIdentifier

        class Refused(NetResolver):
            @classmethod
            async def check_output_async(cls, args, **kwargs):
                raise AssertionError(args)

        resolver = Refused(WorldIdentifier, provider='b', annotated=False)
        print(asyncio.run(resolver.resolve(WorldIdentifier('w'))), asyncio.run(resolver.locate(WorldIdentifier('w'))))
        print(list(resolver.listall(network=True)), asyncio.run(resolver.listall_async(network=True)))
        """
    )
    env = {**os.environ, 'ARENA_ASSETS_DIR': str(tmp_path), 'ARENA_ASSETS_NET': 'off'}
    done = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, check=True)
    assert done.stdout.splitlines()[-2:] == ['None None', '[] []']


def test_fake_assets_turn_the_net_providers_off_for_children() -> None:
    assert os.environ['ARENA_ASSETS_NET'] == 'off'


def test_expired_net_entry_is_refetched_but_still_served_stale(tmp_path):
    entry = tmp_path / 'b' / 'w'
    entry.mkdir(parents=True)
    (entry / '.ttl').write_text(str(int(time.time())))
    script = textwrap.dedent(
        """
        from arena_simulation_setup.tree import NetResolver
        from arena_simulation_setup.tree.World import WorldIdentifier
        resolver = NetResolver(WorldIdentifier, provider='b', annotated=False)
        candidate = resolver.path / 'w'
        print(resolver._fresh(candidate), resolver.expire(WorldIdentifier('w')), resolver._fresh(candidate))
        print(resolver._serve_stale(WorldIdentifier('w'), candidate) == candidate, resolver.is_stale(WorldIdentifier('w')))
        """
    )
    env = {**os.environ, 'ARENA_ASSETS_DIR': str(tmp_path)}
    done = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, check=True)
    assert done.stdout.splitlines()[-2:] == ['True 1 False', 'True True']
    assert (entry / '.ttl').read_text() == '1'


_COUNTING_FETCH = """
import asyncio
import subprocess
import sys
from arena_simulation_setup.tree import NetResolver
from arena_simulation_setup.tree.World import WorldIdentifier

class Counting(NetResolver):
    calls = 0

    @classmethod
    async def check_output_async(cls, args, **kwargs):
        Counting.calls += 1
        if sys.argv[1] == 'unreachable':
            raise subprocess.CalledProcessError(1, list(args))
        return b''

resolver = Counting(WorldIdentifier, provider='b', annotated=False)
first = asyncio.run(resolver.resolve(WorldIdentifier('w')))
second = asyncio.run(resolver.resolve(WorldIdentifier('w')))
resolver.invalidate()
third = asyncio.run(resolver.resolve(WorldIdentifier('w')))
print(first, second, third, Counting.calls)
"""


def _resolve_thrice(tmp_path: Path, mode: str) -> str:
    env = {**os.environ, 'ARENA_ASSETS_DIR': str(tmp_path)}
    env.pop('ARENA_ASSETS_NET')
    done = subprocess.run([sys.executable, '-c', _COUNTING_FETCH, mode], env=env, capture_output=True, text=True, check=True)
    return done.stdout.splitlines()[-1]


def test_net_entry_absent_from_the_provider_is_fetched_once_until_invalidated(tmp_path):
    assert _resolve_thrice(tmp_path, 'absent') == 'None None None 2'


def test_net_fetch_that_fails_is_retried_at_the_next_resolve(tmp_path):
    assert _resolve_thrice(tmp_path, 'unreachable') == 'None None None 3'


_EXPLAINED_MISS = """
import asyncio
import subprocess
import sys
from arena_simulation_setup.tree import NetResolver
from arena_simulation_setup.tree.World import WorldIdentifier

class Answering(NetResolver):
    @classmethod
    async def check_output_async(cls, args, **kwargs):
        if sys.argv[1] == 'unreachable':
            raise subprocess.CalledProcessError(1, list(args), stderr=b'error: connection refused')
        return b''

WorldIdentifier._resolvers = [Answering(WorldIdentifier, provider='b', annotated=False)]
world = WorldIdentifier('w')
try:
    asyncio.run(world.resolve_path())
except FileNotFoundError:
    print(world.explain_miss())
"""


@pytest.mark.parametrize(
    ('mode', 'net', 'says'),
    [
        ('absent', None, 'does not exist, looked in'),
        ('unreachable', None, 'connection refused'),
        ('absent', 'off', 'ARENA_ASSETS_NET=off'),
    ],
)
def test_a_miss_says_whether_the_bucket_lacks_the_asset_or_gave_no_answer(tmp_path: Path, mode: str, net: str | None, says: str) -> None:
    env = {**os.environ, 'ARENA_ASSETS_DIR': str(tmp_path)}
    env.pop('ARENA_ASSETS_NET')
    if net is not None:
        env['ARENA_ASSETS_NET'] = net
    done = subprocess.run([sys.executable, '-c', _EXPLAINED_MISS, mode], env=env, capture_output=True, text=True, check=True)
    assert says in done.stdout
    assert ('could not be fetched' in done.stdout) == (says != 'does not exist, looked in')


def test_arena_dynamic_path_reads_the_local_root_at_every_use_until_assigned(tmp_path: Path) -> None:
    previous_env = os.environ.get("ARENA_ASSETS_DIR_LOCAL")
    previous = DynamicPaths.ARENA._assigned
    DynamicPaths.ARENA._assigned = None
    try:
        os.environ["ARENA_ASSETS_DIR_LOCAL"] = str(tmp_path / "first")
        assert DynamicPaths.ARENA.path == tmp_path / "first"
        os.environ["ARENA_ASSETS_DIR_LOCAL"] = str(tmp_path / "second")
        assert DynamicPaths.ARENA.path == tmp_path / "second"
        DynamicPaths.ARENA.path = tmp_path / "pinned"
        assert DynamicPaths.ARENA.path == tmp_path / "pinned"
    finally:
        DynamicPaths.ARENA._assigned = previous
        if previous_env is None:
            del os.environ["ARENA_ASSETS_DIR_LOCAL"]
        else:
            os.environ["ARENA_ASSETS_DIR_LOCAL"] = previous_env


@pytest.fixture
def asset_env(tmp_path):
    saved = {key: os.environ.get(key) for key in ("ARENA_ASSETS_DIR", "ARENA_ASSETS_DIR_IMPORTED")}
    os.environ["ARENA_ASSETS_DIR"] = str(tmp_path / "assets")
    try:
        yield tmp_path
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_imported_root_is_read_at_every_lookup_with_an_empty_value_as_unset(asset_env) -> None:
    from arena_simulation_setup.tree import RootPath, imported_root

    os.environ["ARENA_ASSETS_DIR_IMPORTED"] = str(asset_env / "imported")
    resolvers = list(DynamicPaths.as_resolvers(_make_identifier_cls()))
    assert len(resolvers) == 4
    assert imported_root() == DynamicPaths.IMPORTED.path == resolvers[-1].path == asset_env / "imported"
    os.environ["ARENA_ASSETS_DIR_IMPORTED"] = ""
    assert imported_root() == DynamicPaths.IMPORTED.path == resolvers[-1].path == asset_env / "assets" / "_imported"
    del os.environ["ARENA_ASSETS_DIR_IMPORTED"]
    assert DynamicPaths.IMPORTED.path == asset_env / "assets" / "_imported"
    assigned = RootPath(imported_root)
    assigned.path = asset_env / "assigned"
    os.environ["ARENA_ASSETS_DIR_IMPORTED"] = str(asset_env / "imported")
    assert assigned.path == asset_env / "assigned"


def test_imported_root_is_where_the_importers_write(asset_env) -> None:
    importers = pytest.importorskip("arena_assets.importers")
    from arena_simulation_setup.tree import imported_root

    for value in (str(asset_env / "imported"), ""):
        os.environ["ARENA_ASSETS_DIR_IMPORTED"] = value
        assert imported_root() == importers.import_root()


def test_an_empty_name_resolves_nowhere_although_its_kind_folder_exists(tmp_path):
    cls = _make_identifier_cls()
    cls.use(SimplePathResolver(cls, path=tmp_path))
    cls.use(FallbackResolver(cls, path=tmp_path))
    ident = cls(name='')
    for call in (ident.resolve_path, ident.resolve_source, ident.resolve_write_path):
        with pytest.raises(FileNotFoundError, match='its name is empty'):
            asyncio.run(call())
    assert [verdict.verdict for verdict in ident.probe_sync()] == [Verdict.MISS, Verdict.MISS]


def test_cancelled_fetch_reaps_a_child_that_writes_on_interrupt(tmp_path):
    pid_file = tmp_path / 'pid'
    child = tmp_path / 'child.py'
    child.write_text(
        textwrap.dedent(
            f"""
            import os, signal, sys, time

            def interrupted(*_):
                sys.stdout.write('x' * 1_000_000)
                sys.stdout.flush()
                sys.exit(130)

            signal.signal(signal.SIGINT, interrupted)
            open({str(pid_file)!r}, 'w').write(str(os.getpid()))
            time.sleep(60)
            """
        )
    )

    async def main() -> None:
        task = asyncio.ensure_future(NetResolver.check_output_async([sys.executable, str(child)]))
        while not pid_file.exists() or not pid_file.read_text():
            await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    started = time.monotonic()
    asyncio.run(main())
    assert time.monotonic() - started < SUBPROCESS_STOP_S
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_interrupted_sync_fetch_reaps_its_process_before_returning(tmp_path):
    pid_file = tmp_path / 'pid'
    child = f'import os, signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); open({str(pid_file)!r}, "w").write(str(os.getpid())); time.sleep(60)'
    caller = tmp_path / 'caller.py'
    caller.write_text(
        textwrap.dedent(
            f"""
            import sys
            from arena_simulation_setup import tree
            from arena_simulation_setup.tree import Identifier, NetResolver

            tree.SUBPROCESS_STOP_S = 0.5
            try:
                Identifier._run_sync(NetResolver.check_output_async([sys.executable, '-c', {child!r}]))
            except KeyboardInterrupt:
                sys.exit(130)
            """
        )
    )
    process = subprocess.Popen([sys.executable, str(caller)])
    deadline = time.monotonic() + 30
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    process.send_signal(signal.SIGINT)
    assert process.wait(3 * SUBPROCESS_STOP_S) == 130
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
