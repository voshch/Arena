"""A robot whose launch lost a process is set up again at the next reset, and repeated crashes end the env."""

from __future__ import annotations

import asyncio
import os
import signal

import pytest

pytest.importorskip("rclpy")

from arena_runtime.testing.env_host import FakeTaskLayer, episode_on_dummy


def _children(namespace: str) -> list[int]:
    """The child processes of this one that run in the namespace."""
    found = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"{entry.path}/stat") as f:
                parent = int(f.read().rpartition(")")[2].split()[1])
            with open(f"{entry.path}/cmdline", "rb") as f:
                command = f.read().decode(errors="replace").split("\0")
        except OSError:
            continue
        if parent == os.getpid() and any(arg.startswith("__ns:=") and arg.endswith(namespace) for arg in command):
            found.append(int(entry.name))
    return found


async def _crash(manager) -> None:
    async with asyncio.timeout(30.0):
        while not (pids := _children(str(manager.namespace))):
            await asyncio.sleep(0.1)
        os.kill(pids[0], signal.SIGKILL)
        while not manager.crashes:
            await asyncio.sleep(0.1)


def test_a_robot_with_a_crashed_process_is_set_up_again_and_a_whole_one_is_kept(fake_task_layer: FakeTaskLayer) -> None:
    async def main() -> None:
        async with episode_on_dummy({"robot": "jackal", "robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, _):
            robots = env.robots_manager
            await robots.set_up()
            await robots.launch_pending()
            ((name, first),) = robots.managers.items()
            await robots.set_up()
            assert robots.managers[name] is first
            await _crash(first)
            assert f"exited with code {-signal.SIGKILL}" in robots.crashes[name]
            await robots.set_up()
            await robots.launch_pending()
            assert list(robots.managers) == [name]
            assert robots.managers[name] is not first
            assert not robots.crashes

    asyncio.run(main())
