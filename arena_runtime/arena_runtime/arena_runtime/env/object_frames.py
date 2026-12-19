"""TF frames of the objects that can move."""

from __future__ import annotations

import math
import typing
from collections.abc import Callable, Mapping

import tf2_ros
from arena_rclpy_mixins.Time import Time
from geometry_msgs.msg import TransformStamped

from arena_runtime.shared import Pose
from arena_runtime.sim import ObjectPose

if typing.TYPE_CHECKING:
    import rclpy.node
    from builtin_interfaces.msg import Time as TimeMsg

REST_PERIOD_S = 0.5
CLOCK_LAG_S = 0.1
MOVED_M = 5e-4
MOVED_RAD = 5e-3


def _moved(a: Pose, b: Pose) -> bool:
    turn = min(abs(sum(x * y for x, y in zip(a.orientation, b.orientation, strict=True))), 1.0)
    return math.dist(tuple(a.position), tuple(b.position)) > MOVED_M or 2.0 * math.acos(turn) > MOVED_RAD


class ObjectFrames:
    """Broadcasts `map -> <env>/<object>` and `map -> <env>/<object>/<link>` on every tick the frame moved and every REST_PERIOD_S of sim time at rest."""

    def __init__(self, node: rclpy.node.Node, frame: Callable[[str], str]) -> None:
        self._broadcaster = tf2_ros.TransformBroadcaster(node)
        self._frame = frame
        self._sent: dict[str, tuple[Pose, float]] = {}

    def tick(self, poses: Mapping[str, ObjectPose], now: Time) -> None:
        if transforms := self.due(poses, now):
            self._broadcaster.sendTransform(transforms)

    def due(self, poses: Mapping[str, ObjectPose], now: Time) -> list[TransformStamped]:
        """The transforms to send now, counted as sent."""
        t = now.to_seconds()
        due: list[TransformStamped] = []
        sent: dict[str, tuple[Pose, float]] = {}
        for name, (pose, measured) in poses.items():
            last = self._sent.get(name)
            stamp = now
            if last is not None and -CLOCK_LAG_S <= t - last[1]:
                if not _moved(last[0], pose):
                    if t - last[1] < REST_PERIOD_S:
                        sent[name] = last
                        continue
                elif measured is not None and last[1] < measured.to_seconds() < t + CLOCK_LAG_S:
                    stamp = measured
            due.append(self._transform(name, pose, stamp.to_msg()))
            sent[name] = (pose, stamp.to_seconds())
        self._sent = sent
        return due

    def _transform(self, name: str, pose: Pose, stamp: TimeMsg) -> TransformStamped:
        msg = pose.to_msg()
        out = TransformStamped()
        out.header.stamp = stamp
        out.header.frame_id = "map"
        out.child_frame_id = self._frame(name)
        out.transform.translation.x, out.transform.translation.y, out.transform.translation.z = msg.position.x, msg.position.y, msg.position.z
        out.transform.rotation = msg.orientation
        return out
