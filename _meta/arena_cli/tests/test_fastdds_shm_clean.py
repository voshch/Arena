"""clean_fastdds_shm against real Fast DDS participants with the shared-memory transport."""

import contextlib
import fcntl
import glob
import os
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from arena_cli.cli import FASTDDS_SHM_GLOB, clean_fastdds_shm

pytestmark = pytest.mark.skipif(shutil.which("fastdds") is None, reason="needs the fastdds tool of a sourced ROS 2")

PARTICIPANT = "import rclpy, std_msgs.msg; rclpy.init(); n = rclpy.create_node('shm_probe'); n.create_publisher(std_msgs.msg.String, 'shm_probe', 1); print('ready', flush=True); rclpy.spin(n)"


def _segments() -> set[str]:
    return {path for path in glob.glob(FASTDDS_SHM_GLOB) if "_port" not in path}


def _held(pid: int) -> set[str]:
    held = {line.split(maxsplit=5)[-1] for line in Path(f"/proc/{pid}/maps").read_text().splitlines()}
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        with contextlib.suppress(OSError):
            held.add(os.readlink(fd))
    return held


@pytest.fixture(autouse=True)
def _one_shm_clean_at_a_time(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    with open(tmp_path_factory.getbasetemp().parent / "fastdds_shm.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _participant(domain: str) -> tuple[subprocess.Popen[str], set[str]]:
    before = _segments()
    env = {**os.environ, "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_DOMAIN_ID": domain}
    env.pop("FASTDDS_DEFAULT_PROFILES_FILE", None)
    proc = subprocess.Popen([sys.executable, "-c", PARTICIPANT], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    watchdog = threading.Timer(30.0, proc.kill)
    watchdog.start()
    try:
        assert proc.stdout is not None
        assert any(line.strip() == "ready" for line in proc.stdout), "participant exited"
    finally:
        watchdog.cancel()
    segments = (_segments() - before) & _held(proc.pid)
    assert segments, "participant made no shared-memory segment"
    return proc, segments


def test_clean_removes_a_killed_participants_segments_and_keeps_a_live_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    domain = os.environ.get("ROS_DOMAIN_ID", "0")
    dead, dead_segments = _participant(domain)
    dead.send_signal(signal.SIGKILL)
    dead.wait()
    live, live_segments = _participant(domain)
    try:
        assert dead_segments <= _segments()
        monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
        clean_fastdds_shm()
        left = _segments()
        assert not dead_segments & left
        assert live_segments <= left
    finally:
        live.send_signal(signal.SIGINT)
        live.wait(timeout=15)


def test_clean_leaves_segments_alone_off_fast_dds(monkeypatch: pytest.MonkeyPatch) -> None:
    dead, dead_segments = _participant(os.environ.get("ROS_DOMAIN_ID", "0"))
    dead.send_signal(signal.SIGKILL)
    dead.wait()
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")
    clean_fastdds_shm()
    assert dead_segments <= _segments()
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    clean_fastdds_shm()
    assert not dead_segments & _segments()
