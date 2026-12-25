"""Fall detection tracker for legged robots with authored fall limits."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import rclpy.time
import std_msgs.msg
import tf2_ros
from arena_rclpy_mixins.shared import Namespace
from arena_robots.caps import FallLimits

if TYPE_CHECKING:
    from arena_runtime.env.robot_manager.robot_manager import RobotManager


def _roll_pitch_from_quat(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float]:
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    return roll, pitch


def has_fallen(z: float, qx: float, qy: float, qz: float, qw: float, limits: FallLimits) -> bool:
    """Return True when the base height `z` above the floor or the attitude exceeds the robot's fall limits."""
    if z < limits.min_height:
        return True
    roll, pitch = _roll_pitch_from_quat(qx, qy, qz, qw)
    return abs(roll) > limits.max_roll or abs(pitch) > limits.max_pitch


class FallMonitor:
    """Stateful single-shot fall detector per episode."""

    def __init__(self, limits: FallLimits) -> None:
        self.limits = limits
        self.armed: bool = True
        self.fired: bool = False

    def on_reset_start(self) -> None:
        self.armed = False

    def on_reset_end(self) -> None:
        self.fired = False
        self.armed = True

    def check(self, z: float, qx: float, qy: float, qz: float, qw: float) -> bool:
        """Return True at most once per episode when a fall limit is crossed."""
        if not self.armed or self.fired:
            return False
        if has_fallen(z, qx, qy, qz, qw, self.limits):
            self.fired = True
            return True
        return False


class FallTrackerNode:
    """Polls ground-truth base pose in sim time and fails the episode on a fall."""

    def __init__(self, robot_manager: RobotManager, limits: FallLimits, *, rate_hz: float = 10.0) -> None:
        self._rm = robot_manager
        self._monitor = FallMonitor(limits)
        self._monitor.on_reset_start()
        env_ns = Namespace(robot_manager.node.get_namespace())
        node = robot_manager.node
        self._sub_reset_start = node.create_subscription(std_msgs.msg.Empty, str(env_ns("reset_start")), lambda _m: self._monitor.on_reset_start(), 1)
        self._sub_reset_end = node.create_subscription(std_msgs.msg.Empty, str(env_ns("reset_end")), lambda _m: self._monitor.on_reset_end(), 1)
        self._timer = node.create_timer(1.0 / rate_hz, self._tick)

    def _tick(self) -> None:
        if self._rm.tf_buffer is None:
            return
        try:
            tf = self._rm.tf_buffer.lookup_transform(
                "map",
                self._rm.base_frame,
                rclpy.time.Time(),
            )
        except tf2_ros.TransformException:
            return
        tr = tf.transform.translation
        rot = tf.transform.rotation
        height = float(tr.z) - self._rm.floor_z
        if self._monitor.check(height, float(rot.x), float(rot.y), float(rot.z), float(rot.w)):
            self._rm.node.get_logger().warning(f"fall_tracker: {self._rm.name} fell at {height:.3f} m above its floor")
            self._rm.report_fall()

    def destroy(self) -> None:
        """Remove the timer and subscriptions from the robot's node."""
        node = self._rm.node
        node.destroy_timer(self._timer)
        node.destroy_subscription(self._sub_reset_start)
        node.destroy_subscription(self._sub_reset_end)
