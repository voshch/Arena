from __future__ import annotations

import math
import time
import uuid
from collections.abc import Iterator

import pytest
import rclpy
import rclpy.node
from human_steering.driver import Driver, Namespaces
from rclpy.parameter import Parameter
from rclpy.time import Time
from rosgraph_msgs.msg import Clock

_START_S = 100.0


class _Rig:
    def __init__(self) -> None:
        tag = uuid.uuid4().hex[:8]
        self.node = rclpy.node.Node(f"driver_routing_{tag}", parameter_overrides=[Parameter("use_sim_time", value=True)])
        env_ns = f"/arena/env_{tag}"
        self.driver = Driver(self.node, Namespaces(node_ns=f"{env_ns}/arena_env_node", env_ns=env_ns, map_topic=f"{env_ns}/arena_env_node/map"))
        self._clock_pub = self.node.create_publisher(Clock, "/clock", 10)
        self._now_s = _START_S
        self._sync()

    def _sync(self) -> None:
        target_ns = Time(seconds=self._now_s).nanoseconds
        deadline = time.monotonic() + 5.0
        while self.node.get_clock().now().nanoseconds < target_ns:
            assert time.monotonic() < deadline, "sim clock never reached the target"
            self._clock_pub.publish(Clock(clock=Time(seconds=self._now_s).to_msg()))
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def tick(self, dt: float) -> None:
        self._now_s += dt
        self._sync()
        self.driver.tick()

    def close(self) -> None:
        self.driver.close()
        self.node.destroy_node()


@pytest.fixture
def rig() -> Iterator[_Rig]:
    rig = _Rig()
    rig.tick(0.0)
    yield rig
    rig.close()


def test_driver_authoring_actions_claim_the_ped(rig: _Rig) -> None:
    driver = rig.driver
    driver.teleop_input("a", 1.0, 0.0, 0.0, now_wall=0.0)
    driver.engage_joint("b", "waist", 0.1)
    driver.set_gaze("c", (1.0, 2.0, 0.0))
    driver.set_waypoints("d", [(1.0, 0.0)], loop=False, speed=1.0)
    driver.set_state_override("e", 2)
    assert driver.held_names() == {"a", "b", "c", "d", "e"}


def test_driver_clearing_actions_do_not_claim(rig: _Rig) -> None:
    driver = rig.driver
    driver.set_state_override("a", None)
    driver.set_gaze("b", None)
    driver.disengage_joint("c", "waist")
    driver.stop("d")
    assert driver.held_names() == set()


def test_reported_bug_append_after_arrival_does_not_resend_through_visited_point(rig: _Rig) -> None:
    """route [A, B], arrive at A, append C: order continues B, C, A, never back through A first."""
    driver = rig.driver
    point_a, point_b, point_c = (0.0, 0.0), (10.0, 0.0), (20.0, 0.0)

    driver.set_waypoints("alice", [point_a, point_b], loop=True, speed=1.0)
    rig.tick(1.0)
    assert driver.pose("alice")[:2] == point_a

    driver.append_waypoint("alice", point_c, speed=1.0)
    assert driver.waypoints("alice") == [point_a, point_b, point_c]

    xs = []
    for _ in range(26):
        rig.tick(1.0)
        x, y, _ = driver.pose("alice")
        assert y == pytest.approx(0.0, abs=1e-9)
        xs.append(x)
    peak = xs.index(max(xs))
    assert max(xs) == pytest.approx(20.0)
    assert xs[: peak + 1] == sorted(xs[: peak + 1])
    assert xs[-1] < max(xs)


def test_driver_stop_clears_route_and_cursor_but_keeps_claim(rig: _Rig) -> None:
    driver = rig.driver
    driver.set_waypoints("alice", [(0.0, 0.0), (10.0, 0.0)], loop=True, speed=1.0)
    rig.tick(1.0)
    rig.tick(1.0)
    moved = driver.pose("alice")
    assert moved is not None and moved[0] > 0.0

    driver.stop("alice")
    rig.tick(1.0)
    assert driver.waypoints("alice") == []
    assert driver.pose("alice") == moved
    assert driver.roster_status("alice").waypoint_progress is None
    assert "alice" in driver.held_names()


def test_driver_append_waypoint_starts_fresh_route_when_idle(rig: _Rig) -> None:
    driver = rig.driver
    driver.append_waypoint("alice", (1.0, 2.0), speed=1.0)
    assert driver.waypoints("alice") == [(1.0, 2.0)]
    assert driver.roster_status("alice").waypoint_progress == "loop (1 wp)"

    rig.tick(1.0)
    x, y, _ = driver.pose("alice")
    assert (x, y) == pytest.approx((1.0 / math.sqrt(5.0), 2.0 / math.sqrt(5.0)))


def test_driver_release_drops_claim_and_whole_intent(rig: _Rig) -> None:
    driver = rig.driver
    driver.set_waypoints("alice", [(1.0, 0.0)], loop=True, speed=1.0)
    driver.engage_joint("alice", "waist", 0.2)
    driver.set_gaze("alice", (1.0, 2.0, 0.0))
    rig.tick(1.0)
    assert driver.current_joint_state("alice") is not None

    driver.release("alice")

    assert "alice" not in driver.held_names()
    assert driver.pose("alice") is None
    assert driver.waypoints("alice") == []
    assert driver.current_joint_state("alice") is None


def test_reported_bug_teleop_deadman_does_not_release_claim(rig: _Rig) -> None:
    """Stopping key input stops motion, the engine must not reclaim the ped before an explicit release."""
    driver = rig.driver
    driver.teleop_input("alice", 1.0, 0.0, 0.0, now_wall=0.0)
    assert driver.roster_status("alice").state_label == "TELEOP"
    rig.tick(1.0)
    assert driver.roster_status("alice").state_label == "IDLE"
    assert "alice" in driver.held_names()


def test_driver_held_names_reflects_local_claim_set(rig: _Rig) -> None:
    driver = rig.driver
    driver.stop("untouched_ped")
    driver.set_waypoints("held_ped", [(1.0, 0.0)], loop=False, speed=1.0)
    assert driver.held_names() == {"held_ped"}
