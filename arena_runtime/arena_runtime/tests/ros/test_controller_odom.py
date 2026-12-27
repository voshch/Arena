"""A drive controller's odometry reaches `odom` at the pose and in the frames of TF."""

from __future__ import annotations

import signal
import subprocess
import time
import types
import typing

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("ament_index_python")

NAMESPACE = "/controller_odom/jackal"
ODOM, BASE = "env_0/jackal/odom", "env_0/jackal/base_link"
CONTROLLER_TOPIC = "jackal_velocity_controller/odom"


def _node_parameters() -> dict[str, object]:
    from launch import LaunchContext
    from launch_ros.utilities import evaluate_parameters

    from arena_runtime.sim._control import true_pose_odom_node

    body = types.SimpleNamespace(odom_topic=CONTROLLER_TOPIC, base_frame="base_link")
    robot = types.SimpleNamespace(body_of=lambda view: body, odom_frame=lambda view: "odom", frame=types.SimpleNamespace(tf=lambda frame: f"env_0/jackal/{frame}"))
    node = true_pose_odom_node(typing.cast(typing.Any, robot), typing.cast(typing.Any, None))
    (parameters,) = evaluate_parameters(LaunchContext(), node._Node__parameters)
    return typing.cast(dict[str, object], parameters)


@pytest.fixture()
def pose_to_tf() -> typing.Iterator[None]:
    import pathlib

    from ament_index_python.packages import get_package_prefix

    executable = pathlib.Path(get_package_prefix("pose_to_tf")) / "lib" / "pose_to_tf" / "pose_to_tf"
    parameters = {**_node_parameters(), "use_sim_time": False}
    args = [arg for name, value in parameters.items() for arg in ("-p", f"{name}:={value if value != '' else repr('')}")]
    process = subprocess.Popen([executable, "--ros-args", "-r", f"__ns:={NAMESPACE}", *args])
    try:
        yield
    finally:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=10.0)


def test_the_controller_speed_is_published_at_the_pose_and_frames_of_tf(pose_to_tf: None) -> None:
    import rclpy
    import rclpy.executors
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from tf2_msgs.msg import TFMessage

    context = rclpy.Context()
    rclpy.init(context=context)
    node = rclpy.create_node("controller_odom_probe", context=context)
    executor = rclpy.executors.SingleThreadedExecutor(context=context)
    executor.add_node(node)
    got: list[Odometry] = []
    tf = node.create_publisher(TFMessage, "/tf", 100)
    controller = node.create_publisher(Odometry, f"{NAMESPACE}/{CONTROLLER_TOPIC}", 10)
    odom = node.create_subscription(Odometry, f"{NAMESPACE}/odom", got.append, 10)

    def transform(child: str, x: float, sec: int) -> TransformStamped:
        out = TransformStamped()
        out.header.stamp = Time(sec=sec)
        out.header.frame_id, out.child_frame_id = ODOM, child
        out.transform.translation.x = x
        out.transform.rotation.w = 1.0
        return out

    try:
        deadline = time.monotonic() + 20.0
        while tf.get_subscription_count() < 1 or controller.get_subscription_count() < 1 or odom.get_publisher_count() < 1:
            assert time.monotonic() < deadline, "pose_to_tf never connected"
            executor.spin_once(timeout_sec=0.05)
        drifted = Odometry()
        drifted.header.stamp = Time(sec=5)
        drifted.header.frame_id, drifted.child_frame_id = f"{NAMESPACE}/{ODOM}", f"{NAMESPACE}/{BASE}"
        drifted.pose.pose.position.x = 0.5
        drifted.twist.twist.linear.x = 0.4
        deadline = time.monotonic() + 10.0
        while not got:
            assert time.monotonic() < deadline, "no odom"
            tf.publish(TFMessage(transforms=[transform("env_0/jackal/other", 99.0, 5), transform(BASE, 20.0, 5)]))
            controller.publish(drifted)
            executor.spin_once(timeout_sec=0.05)
        first = got[0]
        assert (first.header.frame_id, first.child_frame_id) == (ODOM, BASE)
        assert first.pose.pose.position.x == 20.0
        assert first.twist.twist.linear.x == 0.4
        assert first.header.stamp.sec == 5
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown(context=context)
