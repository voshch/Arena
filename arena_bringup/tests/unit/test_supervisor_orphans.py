from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from arena_bringup.reaper import group_alive, process_alive

_GRANDCHILD = """
import os, signal, sys, time
def interrupted(*_):
    open(sys.argv[1], "w").write("INT")
    sys.exit(0)
signal.signal(signal.SIGINT, interrupted)
open(sys.argv[2], "w").write(str(os.getpid()))
time.sleep(120)
"""

_SUPERVISOR = """
import sys, time
import rclpy
from arena_bringup.supervisor import Supervisor
rclpy.init(args=[])
sup = Supervisor(rclpy.create_node("orphan_test_supervisor"))
sup.spawn("runtime", ["bash", "-c", sys.executable + ' -c "$0" "$1" "$2"; true', *sys.argv[1:]])
time.sleep(120)
"""


def _wait_for(path: Path, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text():
            return path.read_text()
        time.sleep(0.1)
    pytest.fail(f"{path.name} not written within {timeout} s")


def test_grandchild_is_interrupted_when_the_supervisor_is_killed(tmp_path: Path) -> None:
    marker, ready = tmp_path / "marker", tmp_path / "ready"
    supervisor = subprocess.Popen([sys.executable, "-c", _SUPERVISOR, _GRANDCHILD, str(marker), str(ready)])
    grandchild = 0
    try:
        grandchild = int(_wait_for(ready, 30.0))
        supervisor.kill()
        supervisor.wait(timeout=30)

        assert _wait_for(marker, 60.0) == "INT"
    finally:
        supervisor.kill()
        if grandchild:
            with contextlib.suppress(ProcessLookupError):
                os.kill(grandchild, signal.SIGKILL)


def test_released_reaper_leaves_the_groups_alone() -> None:
    from arena_bringup.reaper import Reaper

    sleeper = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        reaper = Reaper()
        reaper.watch(sleeper.pid)
        reaper.release()
        time.sleep(0.5)

        assert process_alive(sleeper.pid)
    finally:
        sleeper.kill()
        sleeper.wait()


_EXITING_CHILD_SUPERVISOR = """
import sys, time
import rclpy
from arena_bringup.supervisor import Supervisor
rclpy.init(args=[])
sup = Supervisor(rclpy.create_node("orphan_test_supervisor"))
sup.spawn("env_0", ["bash", "-c", sys.executable + ' -c "$0" "$1" "$2" & exit 0', *sys.argv[2:]])
time.sleep(2.0)
if sys.argv[1] == "sweep":
    sup.release()
    for _ in range(1200):
        sup.sweep_exited()
        time.sleep(0.1)
else:
    sup.cleanup()
    sup.release()
    time.sleep(120)
"""


@pytest.mark.parametrize("stage", ["sweep", "cleanup"])
def test_orphan_of_an_exited_child_is_interrupted_while_the_supervisor_lives(tmp_path: Path, stage: str) -> None:
    marker, ready = tmp_path / "marker", tmp_path / "ready"
    supervisor = subprocess.Popen([sys.executable, "-c", _EXITING_CHILD_SUPERVISOR, stage, _GRANDCHILD, str(marker), str(ready)])
    grandchild = 0
    try:
        grandchild = int(_wait_for(ready, 30.0))

        assert _wait_for(marker, 60.0) == "INT"
        assert supervisor.poll() is None
    finally:
        supervisor.kill()
        supervisor.wait(timeout=30)
        if grandchild:
            with contextlib.suppress(ProcessLookupError):
                os.kill(grandchild, signal.SIGKILL)


def test_a_group_lives_until_its_last_member_is_a_zombie() -> None:
    leader = subprocess.Popen(["sleep", "60"], process_group=0)
    member = subprocess.Popen(["sleep", "60"], process_group=leader.pid)
    try:
        for process, alive in ((leader, True), (member, False)):
            process.kill()
            os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
            assert group_alive(leader.pid) is alive
        os.killpg(leader.pid, 0)
    finally:
        for process in (leader, member):
            process.kill()
            process.wait()
    assert not group_alive(leader.pid)


_RUBY_LIKE_SUPERVISOR = """
import os, sys, time
import rclpy
from arena_bringup.supervisor import Supervisor
rclpy.init(args=[])
sup = Supervisor(rclpy.create_node("orphan_test_supervisor"))
parent = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', *sys.argv[1:]], process_group=0); time.sleep(120)"
sup.spawn("runtime", [sys.executable, "-c", parent, *sys.argv[1:]])
while not os.path.exists(sys.argv[3]):
    time.sleep(0.1)
sup.cleanup()
sup.release()
sys.exit(len(sup.survivors))
"""


def test_a_child_in_its_own_group_ends_with_the_stop_when_its_parent_died_first(tmp_path: Path) -> None:
    marker, ready = tmp_path / "marker", tmp_path / "ready"
    supervisor = subprocess.Popen([sys.executable, "-c", _RUBY_LIKE_SUPERVISOR, _GRANDCHILD, str(marker), str(ready)], stderr=subprocess.PIPE, text=True)
    grandchild = int(_wait_for(ready, 30.0))
    try:
        _, messages = supervisor.communicate(timeout=60)
        assert supervisor.returncode == 0
        assert not process_alive(grandchild)
        assert not marker.exists()
        assert "ending 1 process(es) the launch left behind" in messages
        assert f"[{grandchild}]" in messages
    finally:
        supervisor.kill()
        with contextlib.suppress(ProcessLookupError):
            os.kill(grandchild, signal.SIGKILL)
