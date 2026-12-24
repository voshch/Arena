"""A test process signalled while its rig runs tears the rig down and leaves no process it launched."""

from __future__ import annotations

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("launch")

TAKEN = 77
CHILD = """
import asyncio
import sys

import launch
import rclpy

from arena_runtime.testing.env_host import arena_on_dummy


async def main() -> None:
    async with arena_on_dummy(on_taken=lambda reason: sys.exit(TAKEN)):
        service = launch.LaunchService()
        service.include_launch_description(launch.LaunchDescription([launch.actions.ExecuteProcess(cmd=["sleep", "600"])]))
        asyncio.ensure_future(service.run_async())
        await asyncio.sleep(3600)


rclpy.init()
asyncio.run(main())
""".replace("TAKEN", str(TAKEN))


def _sleeps_under(parent: int) -> list[int]:
    found = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            cmdline = (stat.parent / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if fields[0] != "Z" and int(fields[1]) == parent and cmdline[:2] == [b"sleep", b"600"]:
            found.append(int(stat.parent.name))
    return found


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["sigint", "sigterm"])
def test_a_signalled_rig_leaves_no_launched_process(signum: signal.Signals) -> None:
    child = subprocess.Popen([sys.executable, "-c", CHILD], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 60.0
        while not (sleeps := _sleeps_under(child.pid)):
            if child.poll() is not None:
                if child.returncode == TAKEN:
                    pytest.skip("another runtime holds the domain")
                pytest.fail(f"the rig process ended with {child.returncode} before its launch started")
            assert time.monotonic() < deadline, "the launched process never started"
            time.sleep(0.1)
        child.send_signal(signum)
        assert child.wait(timeout=60.0) == -signum
        assert [pid for pid in sleeps if _alive(pid)] == []
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
