"""BatchTransformListener against tf2_ros.TransformListener on the same /tf traffic, robot chains and pedestrian batches."""

from __future__ import annotations

import threading
import time
import typing

import numpy as np
import pytest
import rclpy.time
import tf2_ros
from geometry_msgs.msg import TransformStamped
from rclpy.executors import MultiThreadedExecutor
from tf2_msgs.msg import TFMessage

from arena_runtime.tf_wire import BatchTransformListener, TransformBatch

ROBOT = [("map", "odom"), ("odom", "base_link"), ("base_link", "laser")]
ARM = [("base_link", "link_0"), *((f"link_{i}", f"link_{i + 1}") for i in range(11))]


def _message(frames: list[tuple[str, str]], step: int, rng: np.random.Generator) -> TFMessage:
    message = TFMessage()
    for parent, child in frames:
        t = TransformStamped(child_frame_id=child)
        t.header.frame_id, t.header.stamp.sec, t.header.stamp.nanosec = parent, 5 + step, 1000 * step
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = rng.normal(size=3).tolist()
        q = rng.normal(size=4)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = (q / np.linalg.norm(q)).tolist()
        message.transforms.append(t)
    return message


@pytest.fixture
def node(rclpy_context: object) -> typing.Iterator[rclpy.node.Node]:
    node = rclpy.create_node("batch_tf_probe", namespace="/batch_tf_probe")
    yield node
    node.destroy_node()


def test_every_transform_arrives_as_through_the_tf2_listener(node: rclpy.node.Node) -> None:
    buffers = tf2_ros.Buffer(), tf2_ros.Buffer()
    listeners = tf2_ros.TransformListener(buffers[0], node), BatchTransformListener(buffers[1], node)
    publisher = node.create_publisher(TFMessage, "/tf", 100)
    rng = np.random.default_rng(1)
    crowds = [[("map", f"env_0/ped_{i}/base_link") for i in range(20)], [("map", f"env_0/ped_{i}/base_link") for i in range(5, 25)], [("map", f"env_1/ped_{i}/base_link") for i in range(20)]]
    sent = [_message(frames, step, rng) for step in range(6) for frames in (ROBOT, ARM, crowds[step // 3], crowds[2])]
    deadline = time.monotonic() + 5.0
    while publisher.get_subscription_count() < 2 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.02)
    for message in sent:
        publisher.publish(message)
        for _ in range(4):
            rclpy.spin_once(node, timeout_sec=0.02)
    fixed = _message([("base_link", "camera")], 0, rng).transforms
    static = tf2_ros.StaticTransformBroadcaster(node)
    static.sendTransform(fixed)
    last = sent[-1].transforms[0].child_frame_id
    while not all(buffer.can_transform("map", last, rclpy.time.Time(seconds=10, nanoseconds=5000)) and buffer.can_transform("base_link", "camera", rclpy.time.Time()) for buffer in buffers):
        assert time.monotonic() < deadline + 10.0
        rclpy.spin_once(node, timeout_sec=0.02)
    assert listeners[1]._layouts
    for message in sent:
        for t in message.transforms:
            at = rclpy.time.Time.from_msg(t.header.stamp)
            theirs, ours = (buffer.lookup_transform(t.header.frame_id, t.child_frame_id, at) for buffer in buffers)
            assert ours == theirs
            assert (ours.transform.translation.x, abs(ours.transform.rotation.w)) == pytest.approx((t.transform.translation.x, abs(t.transform.rotation.w)))
    theirs, ours = (buffer.lookup_transform("base_link", "camera", rclpy.time.Time()) for buffer in buffers)
    assert ours == theirs
    for buffer in buffers:
        assert buffer.can_transform("map", "link_11", rclpy.time.Time(seconds=10, nanoseconds=5000))
    listeners[1].unregister()


def test_frames_stay_whole_under_several_threads(node: rclpy.node.Node) -> None:
    peds, steps = 100, 90
    children = [f"env_0/ped_{i}/base_link" for i in range(peds)]
    taken: list[tuple[int, str, float]] = []

    class Slow(tf2_ros.Buffer):
        def set_transform(self, transform: TransformStamped, authority: str) -> None:
            del authority
            stamp, child = transform.header.stamp.nanosec, transform.child_frame_id
            if child == children[peds // 2]:
                time.sleep(0.002)
            taken.append((stamp, child, transform.transform.translation.x))

    listener = BatchTransformListener(Slow(), node)
    publisher = node.create_publisher(TFMessage, "/tf", 100)
    batch = TransformBatch([("map", child) for child in children])
    pose = np.zeros((peds, 7))
    pose[:, 6] = 1.0
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spinning = threading.Thread(target=executor.spin)
    spinning.start()
    try:
        deadline = time.monotonic() + 20.0
        while publisher.get_subscription_count() < 1:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        for step in range(1, steps + 1):
            pose[:, 0] = step
            publisher.publish(batch.encode(5, step, pose))
        while len(taken) < peds * steps:
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        executor.shutdown()
        spinning.join()
    listener.unregister()
    assert sorted(taken) == sorted((step, child, float(step)) for step in range(1, steps + 1) for child in children)
