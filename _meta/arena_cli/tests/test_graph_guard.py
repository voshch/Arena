"""Tests for the CLI's wait for a ROS graph name before it calls a service or echoes a topic."""

import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from arena_cli import cli

needs_ros2 = pytest.mark.skipif(shutil.which("ros2") is None, reason="ros2 is not on PATH")

ADVERTISE = """
import sys, rclpy
from std_msgs.msg import String
from std_srvs.srv import Trigger
rclpy.init()
node = rclpy.create_node("graph_guard_standin")
kind, name = sys.argv[1:]
if kind == "service":
    node.create_service(Trigger, name, lambda _req, res: res)
else:
    node.create_publisher(String, name, 1)
rclpy.spin(node)
"""


def _guard(kind: str, name: str, wait_s: int = cli._DISCOVERY_WAIT_S) -> subprocess.Popen[str]:
    return subprocess.Popen(["bash", "-c", f'{cli._graph_guard(kind, name, "graph name unreachable", wait_s)}; echo found'], stdout=subprocess.PIPE, text=True)


@pytest.fixture
def listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A file the ros2 on PATH appends the outcome of each call to."""
    real = shutil.which("ros2")
    assert real is not None
    marker = tmp_path / "listed"
    shim = tmp_path / "ros2"
    shim.write_text(f"""#!/bin/bash
start=${{EPOCHREALTIME/[.,]/}}
out=$({shlex.quote(real)} "$@" 2> {shlex.quote(str(tmp_path))}/error)
rc=$?
[ -z "$out" ] || echo "$out"
echo "ros2 $*: exit $rc after $(((${{EPOCHREALTIME/[.,]/}} - start) / 1000)) ms, $(wc -w <<< "$out") names $(tail -c 300 {shlex.quote(str(tmp_path))}/error)" >> {shlex.quote(str(marker))}
exit $rc
""")
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    return marker


@needs_ros2
@pytest.mark.parametrize("kind", ["service", "topic"])
def test_guard_finds_a_name_advertised_after_its_first_listing(kind: str, listed: Path) -> None:
    name = f"/graph_guard_{kind}_{uuid.uuid4().hex[:8]}"
    wait_s = 60
    guard = _guard(kind, name, wait_s)
    while not listed.exists() and guard.poll() is None:
        time.sleep(0.05)
    assert listed.exists()
    standin = subprocess.Popen([sys.executable, "-c", ADVERTISE, kind, name])
    try:
        out, _ = guard.communicate(timeout=wait_s + 10)
    finally:
        ended = standin.poll()
        standin.kill()
        standin.wait(timeout=10)
    assert (guard.returncode, out.strip()) == (0, "found"), f"{name} advertised by a process that {'ran on' if ended is None else f'ended with {ended}'}\n{listed.read_text()}"


@needs_ros2
def test_guard_reports_unreachable_once_the_wait_runs_out() -> None:
    wait_s = 2
    started = time.monotonic()
    guard = _guard("service", f"/graph_guard_absent_{uuid.uuid4().hex[:8]}", wait_s)
    out, _ = guard.communicate(timeout=wait_s + 60)
    assert (guard.returncode, out.strip()) == (1, "graph name unreachable")
    assert time.monotonic() - started >= wait_s - 1
