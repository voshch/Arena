"""hri_producer fed crowd frames faster than it can draw them."""

from __future__ import annotations

import array
import collections
import signal
import subprocess
import sys
import threading
import time

import rclpy
import rclpy.executors
import rclpy.node
from arena_people_msgs.msg import Pedestrian, PedestrianFrame
from arena_rclpy_mixins.spin import create_executor
from arena_rclpy_mixins.Time import Time
from arena_simulation_setup.shared.body import POSED_JOINTS
from rcl_interfaces.msg import Log
from rcl_interfaces.srv import GetParameters
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from tf2_msgs.msg import TFMessage

from rviz_utils.scripts.hri_producer import HriProducer

_PEOPLE = 200
_FRAME_S = 0.01
_ANSWER_S = 3.0
_ROSOUT = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def _crowd(stamp_s: float, n: int = _PEOPLE) -> PedestrianFrame:
    msg = PedestrianFrame(id=list(range(1, n + 1)), name=[""] * n, model_uri=[""] * n, animation_state=bytes([Pedestrian.WALKING]) * n)
    msg.header.frame_id = "map"
    msg.header.stamp = Time.from_float(stamp_s).to_msg()
    msg.joints = list(POSED_JOINTS)
    msg.position = array.array("d", [0.0, 0.0, 0.0] * n)
    msg.orientation = array.array("d", [0.0, 0.0, 0.0, 1.0] * n)
    msg.linear = array.array("d", [1.0, 0.0, 0.0] * n)
    msg.body_rotations = array.array("f", [0.0, 0.0, 0.0, 1.0] * (n * len(POSED_JOINTS)))
    msg.body_root_offset = array.array("f", [0.0, 0.0, 0.0] * n)
    return msg


def test_a_flooded_producer_answers_draws_recent_frames_and_reports_the_skipped_ones():
    host = rclpy.create_node("hri_crowd_host")
    executor = create_executor()
    executor.add_node(host)
    thread = threading.Thread(target=executor.spin, daemon=True)
    drawn: collections.deque[tuple[bytes, float]] = collections.deque(maxlen=100)
    warnings: list[str] = []
    answers: list[float] = []
    sent = 0.0

    def on_log(msg: Log) -> None:
        if msg.name == "hri_producer" and "skipped" in msg.msg:
            warnings.append(msg.msg)

    def flood(until) -> None:
        nonlocal sent
        deadline = time.monotonic() + 30.0
        while not until():
            assert time.monotonic() < deadline
            sent = time.monotonic() - start
            peds.publish(_crowd(sent))
            time.sleep(_FRAME_S)

    producer = subprocess.Popen([sys.executable, "-m", "rviz_utils.scripts.hri_producer"])
    try:
        peds = host.create_publisher(PedestrianFrame, "/arena_peds", 10)
        host.create_subscription(TFMessage, "/humans/tf", lambda raw: drawn.append((raw, sent)), 100, raw=True)
        host.create_subscription(Log, "/rosout", on_log, _ROSOUT)
        ping = host.create_client(GetParameters, "/hri_producer/get_parameters")
        thread.start()
        assert ping.wait_for_service(30.0)

        start = time.monotonic()
        flood(lambda: drawn)
        for _ in range(5):
            asked = time.monotonic()
            ping.call_async(GetParameters.Request()).add_done_callback(lambda _, asked=asked: answers.append(time.monotonic() - asked))
            flood(lambda asked=asked: time.monotonic() - asked > 2.0)
        flood(lambda: len(answers) == 5)
        assert max(answers) < _ANSWER_S
        flood(lambda: warnings)

        frames = [(deserialize_message(raw, TFMessage).transforms[0], now) for raw, now in tuple(drawn)]
        ages = [now - Time.from_msg(tf.header.stamp).to_seconds() for tf, now in frames if tf.header.frame_id == "map"]
        assert ages
        assert max(ages) < _ANSWER_S
    finally:
        producer.send_signal(signal.SIGINT)
        producer.wait(20.0)
        executor.shutdown()
        thread.join(10.0)
        host.destroy_node()


def test_a_burst_of_frames_is_drawn_whole_and_in_order():
    producer = HriProducer()
    host = rclpy.create_node("hri_burst_host")
    executor = create_executor()
    executor.add_node(producer)
    executor.add_node(host)
    roots: list[float] = []

    def on_tf(msg: TFMessage) -> None:
        if msg.transforms[0].header.frame_id == "map":
            roots.append(Time.from_msg(msg.transforms[0].header.stamp).to_seconds())

    def spin_until(done, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while not done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        return done()

    try:
        peds = host.create_publisher(PedestrianFrame, "/arena_peds", 10)
        host.create_subscription(TFMessage, "/humans/tf", on_tf, 100)
        assert spin_until(lambda: peds.get_subscription_count() > 0, 10.0)
        stamps = [1.0 + 0.02 * k for k in range(6)]
        for stamp in stamps:
            peds.publish(_crowd(stamp, 3))
        assert spin_until(lambda: len(roots) >= len(stamps), 10.0)
        assert roots == stamps
    finally:
        executor.shutdown()
        producer.destroy_node()
        host.destroy_node()
