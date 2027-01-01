"""The gazebo launch stops a gz that waits for its window."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("launch.actions", reason="gazebo.launch.py needs ROS launch (source ROS)")

PACKAGE = Path(__file__).parents[2]
GZ = """
import os, signal
pid = os.fork()
if pid == 0:
    os.execvp('sh', ['sh', '-c', '--', 'sleep 300; true'])
signal.signal(signal.SIGINT, lambda *_: None)
print('GZ UP', flush=True)
os.waitpid(pid, 0)
"""
LAUNCH = f"""
import importlib.util, sys
import launch, launch.actions
spec = importlib.util.spec_from_file_location('gazebo_launch', {str(PACKAGE / "launch/simulator/sim/gazebo/gazebo.launch.py")!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
gz = launch.actions.ExecuteProcess(cmd=[sys.executable, '-c', sys.argv[1]], output='screen', sigterm_timeout='20')
service = launch.LaunchService(noninteractive=True)
service.include_launch_description(launch.LaunchDescription([gz, module._stop_window_with(gz)]))
sys.exit(service.run())
"""


def _stopped_after(gz: str) -> float:
    """Seconds from one SIGINT to the launch alone until it ended."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": os.pathsep.join([str(PACKAGE), os.environ.get("PYTHONPATH", "")])}
    launched = subprocess.Popen([sys.executable, "-c", LAUNCH, gz], env=env, stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        assert launched.stdout is not None
        assert any("GZ UP" in line for line in launched.stdout)
        time.sleep(0.5)
        start = time.monotonic()
        launched.send_signal(signal.SIGINT)
        launched.wait(60)
        return time.monotonic() - start
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(launched.pid, signal.SIGKILL)
        launched.wait()


def test_gz_ends_with_its_window() -> None:
    assert _stopped_after(GZ) < 10


def test_gz_without_a_window_ends_too() -> None:
    assert _stopped_after("import time; print('GZ UP', flush=True); time.sleep(300)") < 10
