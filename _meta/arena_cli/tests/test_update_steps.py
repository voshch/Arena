"""Tests for the order in which `arena update` fetches and builds the features, around one build of the workspace."""

import importlib
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from arena_cli import common, features, pull
from arena_cli.common import UNBUILT, CLIError
from arena_cli.features import Steps


@pytest.fixture
def log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The steps that ran, `arena build` among them, which ends with the code in the file built."""
    calls = tmp_path / "calls"
    (tmp_path / "built").write_text("0")
    (tmp_path / "source").write_text(f'arena() {{ echo "arena $*" >> {calls}; return $(cat {tmp_path}/built); }}\n')
    (tmp_path / "installed").touch()
    for name, value in {"SHELL": "/bin/bash", "SOURCE_FILE": "source", "ARENA_DIR": "", "ARENA_WS_DIR": "", "INSTALLED": "installed"}.items():
        monkeypatch.setenv(name, value if value.startswith("/") else str(tmp_path / value))
    monkeypatch.setenv("ARENA_CONTAINER", "1")
    return calls


def _says(log: Path, text: str, code: int = 0) -> Callable[[], int]:
    def step() -> int:
        with log.open("a") as f:
            f.write(f"{text}\n")
        return code

    return step


def test_what_the_workspace_needs_is_built_before_it_and_what_needs_it_after(log: Path) -> None:
    steps = {name: Steps(_says(log, "fetch"), _says(log, f"{name} prepare"), _says(log, f"{name} finish")) for name in ("one", "two")}
    assert pull.build_features({**steps, "plain": Steps(_says(log, "fetch"))}) == ([], False)
    assert log.read_text().splitlines() == ["one prepare", "two prepare", "arena build", "one finish", "two finish"]


def test_a_step_that_fails_keeps_only_its_own_feature_from_going_on(log: Path) -> None:
    steps = {name: Steps(_says(log, "fetch"), _says(log, f"{name} prepare", code), _says(log, f"{name} finish")) for name, code in (("broken", 1), ("unbuilt", UNBUILT), ("fine", 0))}
    (log.parent / "built").write_text(str(UNBUILT))
    assert pull.build_features(steps) == (["feature broken"], True)
    assert log.read_text().splitlines()[-2:] == ["unbuilt finish", "fine finish"]
    (log.parent / "built").write_text("1")
    assert pull.build_features({}) == (["arena build"], False)


def test_a_step_that_raises_counts_as_failed(log: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def step() -> int:
        raise CLIError("no network")

    assert pull.run_step("demo", step) == 1
    assert "demo: no network" in capsys.readouterr().err


def test_every_feature_that_can_be_installed_has_steps(log: Path) -> None:
    (log.parent / "installed").write_text("".join(f"{name}\n" for name in features.available()))
    assert set(pull.feature_steps()) == set(features.available()) - {"docker"}


def test_a_feature_another_one_requires_is_updated_with_it_and_registered(log: Path) -> None:
    (log.parent / "installed").write_text("gazebo\n")
    assert list(pull.feature_steps()) == ["planners", "robots", "gazebo", "mujoco"]
    assert os.path.getsize(log.parent / "installed") and not common._reg_done("mujoco")
    pull.build_features({"mujoco": Steps(_says(log, "fetch"))})
    assert common._reg_done("mujoco")


def test_what_the_python_sync_installs_is_importable_in_the_same_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, tools, bin_dir = tmp_path / "planners", tmp_path / "_meta" / "tools", tmp_path / "bin"
    packages = tmp_path / "venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    for folder in (source, tools, bin_dir, packages):
        folder.mkdir(parents=True)
    (source / "fresh_planners.py").touch()
    (tools / "uv_workspace.py").touch()
    (bin_dir / "uv").write_text(f"#!/bin/sh\necho {source} > {packages}/fresh_planners.pth\n")
    (bin_dir / "uv").chmod(0o755)
    monkeypatch.setenv("ARENA_VENV_DIR", str(tmp_path / "venv"))
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setattr(sys, "path", [*sys.path])
    assert pull.sync_python(str(tmp_path), os.environ.copy()) == 0
    assert importlib.import_module("fresh_planners").__file__ == str(source / "fresh_planners.py")
