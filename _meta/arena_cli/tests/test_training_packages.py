"""The packages a training install builds."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from arena_cli import build
from arena_cli.features import training

NAMES = ("arena_training", "rosnav_rl", "rosnav_rl_msgs")


def _package(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "package.xml").write_text(f'<package format="3"><name>{path.name}</name><version>0.0.0</version><description>x</description><maintainer email="a@example.com">x</maintainer><license>MIT</license><export><build_type>ament_cmake</build_type></export></package>')


@pytest.mark.skipif(shutil.which("colcon") is None, reason="needs colcon")
def test_the_fetched_packages_are_built_on_the_first_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    arena = tmp_path / "src" / "Arena"
    _package(arena / "arena_training")
    for name in NAMES[1:]:
        _package(arena / "arena_training" / "deps" / "rosnav_rl" / name)
    (tmp_path / "src" / "deps").mkdir()
    (tmp_path / "src" / "deps" / "rosnav_rl").symlink_to(tmp_path / "gone")
    monkeypatch.setenv("ARENA_WS_DIR", str(tmp_path))
    monkeypatch.setenv("ARENA_DIR", str(arena))

    training._link_rosnav_rl()
    training._link_rosnav_rl()

    assert sorted(name for name, _ in build.stale_packages(build.tree_workspace(str(tmp_path)))) == sorted(NAMES)
