"""The bridge process leaves on the first SIGINT or SIGTERM."""

from __future__ import annotations

import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("arena_runtime_msgs.msg")

from arena_rclpy_mixins.qos import latched
from arena_runtime_msgs.msg import AdapterVizManifest, RobotFleet
from rclpy.executors import SingleThreadedExecutor

STOP_S = 10.0


@pytest.fixture
def env_node() -> Iterator[str]:
    rclpy.init()
    node = rclpy.create_node("arena_env_node", namespace=f"/stop_{uuid.uuid4().hex[:8]}/env_0")
    for name, value in (("initialized", True), ("prefix", ""), ("env_id", 0), ("tf_namespace", "")):
        node.declare_parameter(name, value)
    fqn = node.get_fully_qualified_name()
    node.create_publisher(RobotFleet, f"{fqn}/state/robots", latched(1)).publish(RobotFleet())
    node.create_publisher(AdapterVizManifest, f"{fqn}/state/viz_manifest", latched(1)).publish(AdapterVizManifest())
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    yield fqn
    executor.shutdown()
    thread.join()
    node.destroy_node()
    rclpy.shutdown()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serves(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_bridge_leaves_on_the_first_signal(env_node: str, signum: signal.Signals) -> None:
    web, grpc = _free_port(), _free_port()
    ros_args = ["--ros-args", "-p", f"web_port:={web}", "-p", f"grpc_port:={grpc}"]
    bridge = subprocess.Popen([sys.executable, "-m", "rerun_utils.scripts.rerun_bridge", env_node, *ros_args])
    try:
        deadline = time.monotonic() + 60.0
        while not _serves(web):
            assert bridge.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.1)
        time.sleep(1.0)
        bridge.send_signal(signum)
        assert bridge.wait(timeout=STOP_S) == 0
    finally:
        bridge.kill()
        bridge.wait()
