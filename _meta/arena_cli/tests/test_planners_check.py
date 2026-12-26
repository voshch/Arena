from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("arena_planners.registry")

from arena_cli.features import planners  # noqa: E402


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "master")
    (path / "planner.txt").write_text(f"{path.name}\n")
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "one")
    return path


@pytest.fixture
def arena(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "protocol.file.allow")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "always")
    upstream = _repo(tmp_path / "upstream")
    for name in ("aaa", "bbb", "ccc"):
        _git(upstream, "submodule", "add", "-q", str(_repo(tmp_path / "sources" / name)), f"planners/{name}")
        _git(upstream, "config", "-f", ".gitmodules", f"submodule.planners/{name}.planner", name)
    _git(upstream, "commit", "-q", "-am", "pins")
    root = tmp_path / "arena"
    root.mkdir()
    _git(root, "clone", "-q", str(upstream), "arena_planners")
    _git(root / "arena_planners", "submodule", "update", "-q", "--init", "planners/aaa", "planners/bbb")
    return root


def _check(arena: Path, *names: str, every: bool = False) -> int:
    return planners.cmd_check(arena, argparse.Namespace(names=list(names), all=every, quiet=False))


def test_check_without_names_covers_every_planner(arena: Path, capsys: pytest.CaptureFixture[str]):
    assert _check(arena) == 1
    assert _check(arena, every=True) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[:3] == out[3:] == ["[x] aaa: arena_planners/planners/aaa", "[x] bbb: arena_planners/planners/bbb", "[ ] ccc: arena_planners/planners/ccc not initialized"]


def test_check_with_names_covers_only_those(arena: Path, capsys: pytest.CaptureFixture[str]):
    assert _check(arena, "bbb", "aaa") == 0
    assert capsys.readouterr().out.splitlines() == ["[x] bbb: arena_planners/planners/bbb", "[x] aaa: arena_planners/planners/aaa"]
    assert _check(arena, "ccc") == 1
    assert capsys.readouterr().out.splitlines() == ["[ ] ccc: arena_planners/planners/ccc not initialized"]


def test_check_refuses_unknown_names_and_names_with_all(arena: Path, capsys: pytest.CaptureFixture[str]):
    assert _check(arena, "aaa", "nope") == 2
    assert capsys.readouterr().err.strip() == "planners: nope not registered. Available: [aaa, bbb, ccc]."
    assert _check(arena, "aaa", every=True) == 2
    assert "mutually exclusive" in capsys.readouterr().err
