"""TFMessage batches as prepared bytes: the frame names stay, only stamps and poses are written or read."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import rclpy.node
import tf2_ros
from geometry_msgs.msg import TransformStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from rclpy.serialization import deserialize_message, serialize_message
from tf2_msgs.msg import TFMessage

_CDR_LE = b"\x00\x01"
_BODY = 4  # encapsulation header, alignment counts from its end


class TransformBatch:
    """The serialized layout of a TFMessage over fixed (parent, child) frames."""

    def __init__(self, frames: Sequence[tuple[str, str]]) -> None:
        message = TFMessage()
        for parent, child in frames:
            transform = TransformStamped(child_frame_id=child)
            transform.header.frame_id = parent
            message.transforms.append(transform)  # pyright: ignore[reportAttributeAccessIssue]
        self._template = np.frombuffer(serialize_message(message), dtype=np.uint8).copy()
        if self._template[:2].tobytes() != _CDR_LE:
            raise ValueError("TF batches are written for little-endian CDR only")
        stamps: list[int] = []
        poses: list[int] = []
        names: list[int] = [_BODY + i for i in range(4)]
        at = 4
        for frame in frames:
            at += -at % 4
            stamps.append(at)
            at += 8
            for name in frame:
                at += -at % 4
                end = at + 4 + len(name.encode()) + 1
                names.extend(range(_BODY + at, _BODY + end))
                at = end
            at += -at % 8
            poses.append(at)
            at += 56
        if len(self._template) < _BODY + at:
            raise ValueError(f"TF batch of {len(self._template)} bytes, its layout takes {_BODY + at}")
        self._names = np.array(names, dtype=np.intp)
        self._fixed = self._template[self._names]
        self._stamps = (np.array(stamps, dtype=np.intp)[:, None] + _BODY + np.arange(8)).reshape(-1)
        self._poses = (np.array(poses, dtype=np.intp)[:, None] + _BODY + np.arange(56)).reshape(-1)

    def encode(self, sec: int, nanosec: int, poses: np.ndarray) -> bytes:
        """The message with every transform at one stamp, `poses` (N, 7) as x y z and an x y z w quaternion."""
        out = self._template.copy()
        stamp = np.array([(sec, nanosec)], dtype=np.dtype([("sec", "<i4"), ("nanosec", "<u4")])).view(np.uint8)
        out[self._stamps] = np.tile(stamp, len(self._stamps) // 8)
        out[self._poses] = np.ascontiguousarray(poses, dtype="<f8").reshape(-1).view(np.uint8)
        return out.tobytes()

    def matches(self, data: np.ndarray) -> bool:
        """Whether serialized bytes carry exactly these frames."""
        return len(data) == len(self._template) and data[:2].tobytes() == _CDR_LE and np.array_equal(data[self._names], self._fixed)

    def decode(self, data: np.ndarray) -> tuple[list[list[int]], list[list[float]]]:
        """(sec, nanosec) and pose, x y z and an x y z w quaternion, of every transform of matching bytes."""
        stamps = data[self._stamps].view(np.dtype([("sec", "<i4"), ("nanosec", "<u4")]))
        return [[sec, nanosec] for sec, nanosec in stamps.tolist()], data[self._poses].view("<f8").reshape(-1, 7).tolist()


class BatchTransformListener:
    """A `tf2_ros.TransformListener` that reads the repeated large batches of /tf through their layout, every other message as it comes."""

    MIN_BATCH = 8
    MAX_LAYOUTS = 16

    def __init__(self, buffer: tf2_ros.Buffer, node: rclpy.node.Node) -> None:
        self.buffer = buffer
        self.node = node
        self.group = MutuallyExclusiveCallbackGroup()
        self._layouts: list[tuple[TransformBatch, list[TransformStamped]]] = []
        self.tf_sub = node.create_subscription(TFMessage, "/tf", self.callback, QoSProfile(depth=100, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST), callback_group=self.group, raw=True)
        self.tf_static_sub = node.create_subscription(TFMessage, "/tf_static", self.static_callback, QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST), callback_group=self.group)

    def callback(self, raw: bytes) -> None:
        if int.from_bytes(raw[_BODY : _BODY + 4], "little") >= self.MIN_BATCH:
            data = np.frombuffer(raw, dtype=np.uint8)
            for layout, transforms in self._layouts:
                if layout.matches(data):
                    self._set_batch(layout, transforms, data)
                    return
        transforms = deserialize_message(raw, TFMessage).transforms
        for transform in transforms:
            self.buffer.set_transform(transform, "default_authority")
        if len(transforms) >= self.MIN_BATCH and raw[:2] == _CDR_LE:
            self._layouts.insert(0, (TransformBatch([(t.header.frame_id, t.child_frame_id) for t in transforms]), list(transforms)))
            del self._layouts[self.MAX_LAYOUTS :]

    def _set_batch(self, layout: TransformBatch, transforms: list[TransformStamped], data: np.ndarray) -> None:
        for transform, (sec, nanosec), pose in zip(transforms, *layout.decode(data), strict=True):
            stamp, translation, rotation = transform.header.stamp, transform.transform.translation, transform.transform.rotation
            stamp.sec, stamp.nanosec = sec, nanosec
            translation.x, translation.y, translation.z, rotation.x, rotation.y, rotation.z, rotation.w = pose
            self.buffer.set_transform(transform, "default_authority")

    def static_callback(self, message: TFMessage) -> None:
        for transform in message.transforms:
            self.buffer.set_transform_static(transform, "default_authority")

    def unregister(self) -> None:
        """Drop both subscriptions."""
        self.node.destroy_subscription(self.tf_sub)
        self.node.destroy_subscription(self.tf_static_sub)
