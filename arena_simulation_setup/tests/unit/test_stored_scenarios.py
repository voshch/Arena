import functools
import hashlib
import http.server
import json
import shutil
import threading
from pathlib import Path

import pytest

from arena_simulation_setup import tree
from arena_simulation_setup.tree import SimplePathResolver
from arena_simulation_setup.tree.World import ScenarioIdentifier, WorldIdentifier, copy_scenario, stored
from arena_simulation_setup.tree.World.stored import ScenarioVersion, StoredScenarioResolver, WorldVersion

BUSY = Path("arena-public/airport/scenarios/busy")


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def _index(root: Path) -> None:
    bucket = root / "arena-public"
    files = [path for path in bucket.rglob("*") if path.is_file() and path.name != "index.json"]
    objects = [{"name": path.relative_to(bucket).as_posix(), "size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files]
    (bucket / "index.json").write_text(json.dumps({"objects": objects}))


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "store"
    folder = root / BUSY
    folder.mkdir(parents=True)
    (folder / "scenario.yaml").write_text("format: arena-scenario/2\nhumans: [{agent: {agent_type: ./walker.yaml}}]\n")
    (folder / "walker.yaml").write_text("name: walker\n")
    ScenarioVersion.of(folder, "airport", WorldVersion("f", "c")).write(folder)
    _index(root)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cache = tmp_path / "cache"
    monkeypatch.setenv("ARENA_ASSETS_URL", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("ARENA_ASSETS_DIR", str(cache))
    monkeypatch.setenv("ARENA_ASSETS_NET", "on")
    monkeypatch.setenv("ARENA_ASSETS_TTL", "0")
    monkeypatch.setenv("ARENA_MODELS_TTL", "0")
    for module in (tree, stored):
        monkeypatch.setattr(module, "ARENA_ASSETS_DIR", cache)
    yield root
    server.shutdown()


def _resolve() -> Path | None:
    busy = ScenarioIdentifier("airport/busy")
    return busy._run_sync(StoredScenarioResolver(ScenarioIdentifier, "arena-public").resolve(busy))


def test_a_stored_scenario_comes_whole_or_the_last_whole_one_stays(store):
    first = _resolve()
    assert first is not None
    before = {path.name: path.read_bytes() for path in first.iterdir()}
    assert before.keys() == {"scenario.yaml", "walker.yaml", "version.json"}

    (store / BUSY / "walker.yaml").write_text("name: changed\n")
    _index(store)
    assert _resolve() == first
    assert {path.name: path.read_bytes() for path in first.iterdir()} == before

    ScenarioVersion.of(store / BUSY, "airport", WorldVersion("f", "c")).write(store / BUSY)
    _index(store)
    second = _resolve()
    assert second is not None and second != first
    assert (second / "walker.yaml").read_text() == "name: changed\n"
    assert {path.name: path.read_bytes() for path in first.iterdir()} == before


@pytest.mark.parametrize("missing", ["walker.yaml", "version.json"])
def test_an_incomplete_stored_scenario_leaves_nothing_behind(store, tmp_path, missing):
    (store / BUSY / missing).unlink()
    _index(store)
    assert _resolve() is None
    assert not [path for path in (tmp_path / "cache" / "_scenarios").rglob("*") if path.is_file()]


def test_a_run_copy_is_frozen_and_brings_the_neighbors_it_names(tmp_path, monkeypatch):
    world = tmp_path / "worlds" / "frozen_copy_world"
    for name, text in (("main", "agent_type: ../shared/walker.yaml\n"), ("shared", "name: shared\n")):
        (world / "scenarios" / name).mkdir(parents=True)
        (world / "scenarios" / name / "scenario.yaml").write_text(text)
    (world / "scenarios" / "shared" / "walker.yaml").write_text("name: walker\n")
    monkeypatch.setattr(WorldIdentifier, "_resolvers", [SimplePathResolver(WorldIdentifier, tmp_path / "worlds")])

    run = tmp_path / "run" / "worlds"
    copy = copy_scenario(world.name, "main", run)
    assert (copy / "../shared/walker.yaml").is_file()

    (world / "scenarios" / "main" / "scenario.yaml").write_text("agent_type: changed\n")
    assert copy_scenario(world.name, "main", run) == copy
    monkeypatch.setenv("ARENA_SCENARIO_PATH", str(run))
    assert WorldIdentifier(world.name).resolve_sync().scenario("main").resolve_sync().path == copy
    assert "../shared" in (copy / "scenario.yaml").read_text()

    shutil.rmtree(world / "scenarios")
    assert WorldIdentifier(world.name).resolve_sync().scenario("main").resolve_sync().path == copy
