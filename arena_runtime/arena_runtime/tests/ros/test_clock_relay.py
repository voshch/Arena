"""clock_relay between a fake gz clock on /gz/clock and /clock, on a real graph."""

from __future__ import annotations

import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")

from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402

from arena_runtime.clock_relay import _CLOCK_QOS, ClockRelay  # noqa: E402

MS = 1_000_000


def _stamp(ns: int) -> Clock:
    msg = Clock()
    msg.clock.sec, msg.clock.nanosec = divmod(ns, 1_000_000_000)
    return msg


@pytest.fixture()
def relay(rclpy_context):
    relay = ClockRelay()
    probe = rclpy.create_node("clock_relay_probe")
    seen: list[int] = []
    probe.create_subscription(Clock, "/clock", lambda m: seen.append(m.clock.sec * 1_000_000_000 + m.clock.nanosec), _CLOCK_QOS)
    gz = probe.create_publisher(Clock, "/gz/clock", _CLOCK_QOS)
    executor = SingleThreadedExecutor()
    executor.add_node(relay)
    executor.add_node(probe)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while gz.get_subscription_count() == 0 or relay.count_publishers("/gz/clock") == 0:
        assert time.monotonic() < deadline, "relay never matched /gz/clock"
        time.sleep(0.05)

    def feed(*stamps_ms: int) -> None:
        for stamp in stamps_ms:
            gz.publish(_stamp(stamp * MS))
            time.sleep(0.02)
        time.sleep(0.2)

    yield feed, seen
    executor.shutdown()
    relay.destroy_node()
    probe.destroy_node()
    thread.join(timeout=5.0)


def test_relay_forwards_held_stamps_gaps_and_rewinds_only(relay) -> None:
    feed, seen = relay
    feed(0, 1, 2, 3, 3, 3, 49, 50, 51, 53, 53, 53, 104, 104, 120, 120, 20)
    assert [ns // MS for ns in seen] == [0, 3, 53, 104, 120, 20]
