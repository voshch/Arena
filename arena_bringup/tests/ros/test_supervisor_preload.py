from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

_ROS2 = """#!/bin/bash
echo $$ > "$PRELOAD_PID"
exec sleep 60
"""

_SUPERVISOR = """
import argparse, os, signal, sys
import rclpy
from arena_bringup import supervisor
rclpy.init(args=[])
sup = supervisor.Supervisor(rclpy.create_node("preload_test_supervisor"))
signal.signal(signal.SIGINT, sup.signal_handler)
if sys.argv[1] == "runtime":
    sup.spawn("runtime", ["bash", "-c", 'until [ -s "$PRELOAD_PID" ]; do sleep 0.1; done; exit 3'])
preload = supervisor.spawn_preload(argparse.Namespace(runtime_args=["world:=map_empty"], env_args=[]), sup, "mujoco")
rc = supervisor.await_preload(preload, sup)
sup.cleanup()
sup.release()
os._exit(100 if rc is None else rc)
"""


@pytest.mark.parametrize(("ended_by", "expected"), [("signal", 130), ("runtime", 1)])
def test_a_preload_ends_with_the_launch(tmp_path: Path, ended_by: str, expected: int) -> None:
    pid_file = tmp_path / "pid"
    ros2 = tmp_path / "bin" / "ros2"
    ros2.parent.mkdir()
    ros2.write_text(_ROS2)
    ros2.chmod(0o755)
    env = {**os.environ, "PATH": f"{ros2.parent}:{os.environ['PATH']}", "PRELOAD_PID": str(pid_file)}
    supervisor = subprocess.Popen([sys.executable, "-c", _SUPERVISOR, ended_by], env=env)
    try:
        deadline = time.monotonic() + 30.0
        while not (pid_file.exists() and pid_file.read_text().strip()):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        began = time.monotonic()
        if ended_by == "signal":
            supervisor.send_signal(signal.SIGINT)
        assert supervisor.wait(timeout=15.0) == expected
        assert time.monotonic() - began < 5.0
    finally:
        supervisor.kill()
        supervisor.wait()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
