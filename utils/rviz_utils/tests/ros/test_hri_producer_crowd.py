"""hri_producer fed crowd frames faster than it can draw them."""

from __future__ import annotations

import array
import contextlib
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
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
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


def _spin(executor: rclpy.executors.Executor) -> None:
    with contextlib.suppress(ExternalShutdownException):
        executor.spin()


def test_a_flooded_producer_answers_draws_recent_frames_and_reports_the_skipped_ones():
    producer = HriProducer()
    host = rclpy.create_node("hri_crowd_host")
    executors = [create_executor(), create_executor()]
    for executor, node in zip(executors, (producer, host), strict=True):
        executor.add_node(node)
    threads = [threading.Thread(target=_spin, args=(executor,), daemon=True) for executor in executors]
    roots: list[tuple[float, float]] = []
    warnings: list[str] = []
    sent = [0.0]

    def on_tf(msg: TFMessage) -> None:
        if msg.transforms[0].header.frame_id == "map":
            roots.append((Time.from_msg(msg.transforms[0].header.stamp).to_seconds(), sent[0]))

    def on_log(msg: Log) -> None:
        if msg.name == producer.get_name() and "skipped" in msg.msg:
            warnings.append(msg.msg)

    try:
        peds = host.create_publisher(PedestrianFrame, "/arena_peds", 10)
        host.create_subscription(TFMessage, "/humans/tf", on_tf, 100)
        host.create_subscription(Log, "/rosout", on_log, _ROSOUT)
        ping = host.create_client(GetParameters, f"{producer.get_fully_qualified_name()}/get_parameters")
        for thread in threads:
            thread.start()
        assert ping.wait_for_service(10.0)

        answers: list[float] = []
        start = time.monotonic()
        next_ping = start + 4.0
        while time.monotonic() - start < 14.0:
            sent[0] = 1.0 + time.monotonic() - start
            peds.publish(_crowd(sent[0]))
            if time.monotonic() >= next_ping:
                asked = time.monotonic()
                next_ping = asked + 2.0
                ping.call_async(GetParameters.Request()).add_done_callback(lambda _, asked=asked: answers.append(time.monotonic() - asked))
            time.sleep(_FRAME_S)
        deadline = time.monotonic() + _ANSWER_S
        while len(answers) < 5 and time.monotonic() < deadline:
            time.sleep(0.05)

        assert len(answers) == 5
        assert max(answers) < _ANSWER_S
        assert roots
        assert all(now - stamp < _ANSWER_S for stamp, now in roots[len(roots) // 2 :])
        assert warnings
    finally:
        for executor in executors:
            executor.shutdown()
        for thread in threads:
            thread.join(10.0)
        producer.destroy_node()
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
