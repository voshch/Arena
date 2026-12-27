from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest


def _launch_available() -> bool:
    try:
        import launch.actions  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _launch_available(), reason="gazebo.launch.py needs ROS launch (source ROS)")

PACKAGE = Path(__file__).parents[2]
SCRIPT = (
    "import importlib.util, os\n"
    f"spec = importlib.util.spec_from_file_location('gazebo_launch', {str(PACKAGE / 'launch/simulator/sim/gazebo/gazebo.launch.py')!r})\n"
    "module = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(module)\n"
    "display = module._private_display()\n"
    "print(display, f'@/tmp/.X11-unix/X{display[1:]}' in open('/proc/net/unix').read().split(), os.path.exists(f'/tmp/.X11-unix/X{display[1:]}'), flush=True)\n"
)


def _run(path: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PATH": path, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": os.pathsep.join([str(PACKAGE), os.environ.get("PYTHONPATH", "")])}
    env.pop("DISPLAY", None)
    return subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=60, check=False)


def test_without_xvfb_the_launch_fails_with_one_line(tmp_path: Path):
    done = _run(str(tmp_path))
    assert done.returncode != 0
    assert "DISPLAY is empty and Xvfb is not installed" in done.stderr


@pytest.mark.skipif(shutil.which("Xvfb") is None, reason="needs Xvfb")
def test_the_private_display_serves_until_the_launch_exits_and_leaves_the_shared_socket_dir_alone():
    done = _run(os.environ["PATH"])
    assert done.returncode == 0, done.stderr
    display, served, in_socket_dir = done.stdout.split()
    assert display.startswith(":") and served == "True" and in_socket_dir == "False"
    socket = f"@/tmp/.X11-unix/X{display[1:]}"
    deadline = time.monotonic() + 5
    while socket in Path("/proc/net/unix").read_text().split() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert socket not in Path("/proc/net/unix").read_text().split()
