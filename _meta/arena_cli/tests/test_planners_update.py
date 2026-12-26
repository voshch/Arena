from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("arena_planners.registry")

from arena_cli.features import planners  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "master")
    (path / "planner.txt").write_text(f"{path.name} 1\n")
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "one")
    return path


def _advance(repo: Path) -> str:
    (repo / "planner.txt").write_text(f"{repo.name} 2\n")
    _git(repo, "commit", "-q", "-am", "two")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict[str, Path]]:
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "protocol.file.allow")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "always")
    sources = {name: _repo(tmp_path / "sources" / name) for name in ("aaa", "bbb", "ccc")}
    upstream = _repo(tmp_path / "upstream")
    for name, source in sources.items():
        _git(upstream, "submodule", "add", "-q", str(source), f"planners/{name}")
    _git(upstream, "commit", "-q", "-m", "pins")
    arena = tmp_path / "arena"
    arena.mkdir()
    _git(arena, "clone", "-q", str(upstream), "arena_planners")
    _git(arena / "arena_planners", "submodule", "update", "-q", "--init", "planners/aaa", "planners/bbb")
    return arena, upstream, sources


def _pin(arena: Path, name: str) -> str:
    return _git(arena / "arena_planners" / "planners" / name, "rev-parse", "HEAD")


def test_a_planner_that_cannot_update_is_named_and_the_others_still_move(workspace: tuple[Path, Path, dict[str, Path]], capsys: pytest.CaptureFixture[str]):
    arena, upstream, sources = workspace
    moved = {}
    for name in ("aaa", "bbb", "ccc"):
        moved[name] = _advance(sources[name])
        _git(upstream / "planners" / name, "pull", "-q", "--ff-only")
    _git(upstream, "commit", "-q", "-am", "move pins")
    _git(arena / "arena_planners", "pull", "-q", "--ff-only", "--no-recurse-submodules")
    shutil.rmtree(sources["aaa"])

    assert planners.cmd_update(arena, argparse.Namespace()) == 1

    assert _pin(arena, "aaa") != moved["aaa"]
    assert _pin(arena, "bbb") == moved["bbb"]
    assert not (arena / "arena_planners" / "planners" / "ccc" / ".git").exists()
    assert "could not update arena_planners/planners/aaa," in capsys.readouterr().err


def test_an_update_with_every_planner_reachable_succeeds(workspace: tuple[Path, Path, dict[str, Path]]):
    arena, upstream, sources = workspace
    moved = _advance(sources["bbb"])
    _git(upstream / "planners" / "bbb", "pull", "-q", "--ff-only")
    _git(upstream, "commit", "-q", "-am", "move bbb")
    _git(arena / "arena_planners", "pull", "-q", "--ff-only", "--no-recurse-submodules")

    assert planners.cmd_update(arena, argparse.Namespace()) == 0
    assert _pin(arena, "bbb") == moved


@pytest.mark.parametrize(
    ("checked_out", "builds"),
    [
        ((), ["deps", "build"]),
        (("bbb", "aaa"), ["deps", "build --packages-skip arena_planners_aaa arena_planners_bbb", "build --executor sequential"]),
    ],
)
def test_planner_packages_build_last_and_one_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checked_out: tuple[str, ...], builds: list[str]):
    calls = tmp_path / "calls"
    source = tmp_path / "source"
    source.write_text(f'arena() {{ echo "$*" >> {calls}; }}\n')
    for name in ("aaa", "bbb", "ccc"):
        (tmp_path / "arena_planners" / "planners" / name).mkdir(parents=True)
    for name in checked_out:
        (tmp_path / "arena_planners" / "planners" / name / "package.xml").write_text(f"<package format='3'><name>arena_planners_{name}</name></package>")
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("SOURCE_FILE", str(source))
    monkeypatch.setenv("ARENA_DIR", str(tmp_path))
    monkeypatch.setenv("ARENA_WS_DIR", str(tmp_path))
    assert planners._deps_build() == 0
    assert calls.read_text().splitlines() == builds


@pytest.mark.parametrize(("first", "second", "result"), [(0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1)])
def test_the_second_pass_decides_since_it_retries_what_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: int, second: int, result: int):
    source = tmp_path / "source"
    source.write_text(f'arena() {{ case "$*" in *--packages-skip*) return {first};; *sequential*) return {second};; esac; }}\n')
    (tmp_path / "arena_planners" / "planners" / "aaa").mkdir(parents=True)
    (tmp_path / "arena_planners" / "planners" / "aaa" / "package.xml").write_text("<package format='3'><name>arena_planners_aaa</name></package>")
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("SOURCE_FILE", str(source))
    monkeypatch.setenv("ARENA_DIR", str(tmp_path))
    monkeypatch.setenv("ARENA_WS_DIR", str(tmp_path))
    assert planners._deps_build() == result
