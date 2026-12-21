from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Sequence

import pytest

pytest.importorskip("rclpy")

from arena_runtime.env.robot_manager import robots_manager
from arena_runtime.testing.env_host import FakeTaskLayer, episode_on_dummy

HUSKY = "arena_robots/arena_robots/robots/husky/meshes"
UR_DESCRIPTION = "arena_robots/deps/ur_description"
FRANKA_DESCRIPTION = "arena_robots/deps/franka_description"


def _fleet(layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch, spec: str, uninitialized: Sequence[str] = ()) -> list[str]:
    run = subprocess.run

    def git(command: Sequence[str], *args: object, **kwargs: object) -> subprocess.CompletedProcess:
        if list(command) == ["git", "--no-optional-locks", "submodule", "status", "--recursive"]:
            return subprocess.CompletedProcess(command, 0, stdout="".join(f"-0000000000000000000000000000000000000000 {path}\n" for path in uninitialized), stderr="")
        return run(command, *args, **kwargs)  # pyright: ignore[reportCallIssue]

    monkeypatch.setattr(subprocess, "run", git)
    monkeypatch.setattr(robots_manager, "_READINESS_CACHE", None)

    async def main() -> list[str]:
        async with episode_on_dummy({"robot": spec, "robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, _):
            await env.robots_manager.set_up()
            return list(env.robots_manager.managers)

    return asyncio.run(main())


def test_uninstalled_entry_skipped_rest_kept(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    assert _fleet(fake_task_layer, monkeypatch, "husky,jackal", [HUSKY]) == ["jackal"]


def test_all_entries_uninstalled_raises(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(RuntimeError, match="no installed robot"):
        _fleet(fake_task_layer, monkeypatch, "husky", [HUSKY])


def test_installed_roster_unaffected(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    assert _fleet(fake_task_layer, monkeypatch, "jackal") == ["jackal"]


def test_robot_with_uninstalled_component_skipped_rest_kept(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    assert _fleet(fake_task_layer, monkeypatch, "jackal[name=plain],jackal[name=armed,top=arm/ur5e]", [UR_DESCRIPTION]) == ["plain"]


def test_overridden_robot_with_uninstalled_component_skipped_rest_kept(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    assert _fleet(fake_task_layer, monkeypatch, "jackal[name=plain],jackal[name=armed,top=arm/fr3[stall_time=2.0]]", [FRANKA_DESCRIPTION]) == ["plain"]


def test_only_robot_with_uninstalled_component_raises_with_install_command(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(RuntimeError, match="arena feature robots add arm/ur5e"):
        _fleet(fake_task_layer, monkeypatch, "jackal[name=armed,top=arm/ur5e]", [UR_DESCRIPTION])
