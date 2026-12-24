from __future__ import annotations

import pytest

pytest.importorskip("arena_people_msgs")

import numpy as np
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import deserialize_message, serialize_message
from tf2_msgs.msg import TFMessage

from arena_runtime.humans import BaseHumanSimulator
from arena_runtime.tf_wire import TransformBatch

FRAMES = [("map", "env_0/host/base_link"), ("map", "env_0/a/base_link"), ("a longer parent", "x"), ("m", "Tür/base_link")]


def _message(sec: int, nanosec: int, poses: np.ndarray) -> TFMessage:
    message = TFMessage()
    for (parent, child), (x, y, z, qx, qy, qz, qw) in zip(FRAMES, poses.tolist(), strict=True):
        t = TransformStamped(child_frame_id=child)
        t.header.frame_id, t.header.stamp.sec, t.header.stamp.nanosec = parent, sec, nanosec
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, y, z
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = qx, qy, qz, qw
        message.transforms.append(t)
    return message


def test_a_pedestrian_frame_sits_under_its_published_name():
    assert BaseHumanSimulator.pedestrian_frame("env_0/host") == "env_0/host/base_link"


def test_an_encoded_batch_reads_as_the_message_built_field_by_field():
    poses = np.random.default_rng(3).normal(size=(len(FRAMES), 7))
    raw = TransformBatch(FRAMES).encode(7, 987_654_321, poses)
    assert deserialize_message(raw, TFMessage) == _message(7, 987_654_321, poses)


def test_a_batch_decodes_what_was_sent_over_its_own_frames_only():
    poses = np.random.default_rng(4).normal(size=(len(FRAMES), 7))
    batch = TransformBatch(FRAMES)
    data = np.frombuffer(serialize_message(_message(9, 5, poses)), dtype=np.uint8)
    assert batch.matches(data)
    stamps, decoded = batch.decode(data)
    assert stamps == [[9, 5]] * len(FRAMES)
    assert decoded == poses.tolist()
    renamed = TransformBatch([*FRAMES[:-1], ("n", FRAMES[-1][1])])
    assert not renamed.matches(data)
