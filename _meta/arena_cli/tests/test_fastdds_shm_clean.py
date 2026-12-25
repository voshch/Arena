"""clean_fastdds_shm against real Fast DDS participants with the shared-memory transport."""

import glob
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from arena_cli.cli import clean_fastdds_shm

pytestmark = pytest.mark.skipif(shutil.which("fastdds") is None, reason="needs the fastdds tool of a sourced ROS 2")

PARTICIPANT = "import rclpy, std_msgs.msg; rclpy.init(); n = rclpy.create_node('shm_probe'); n.create_publisher(std_msgs.msg.String, 'shm_probe', 1); rclpy.spin(n)"


def _segments() -> set[str]:
    return {path for path in glob.glob("/dev/shm/fastrtps_*") if "_port" not in path}


def _participant(domain: str) -> tuple[subprocess.Popen[bytes], set[str]]:
    before = _segments()
    env = {**os.environ, "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_DOMAIN_ID": domain}
    env.pop("FASTDDS_DEFAULT_PROFILES_FILE", None)
    env.pop("FASTRTPS_DEFAULT_PROFILES_FILE", None)
    proc = subprocess.Popen([sys.executable, "-c", PARTICIPANT], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 30.0
    while not (_segments() - before):
        assert proc.poll() is None, "participant exited"
        assert time.monotonic() < deadline, "participant made no shared-memory segment"
        time.sleep(0.2)
    time.sleep(1.0)
    return proc, _segments() - before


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
