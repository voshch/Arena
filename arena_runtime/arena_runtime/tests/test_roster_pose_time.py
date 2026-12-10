"""Generated pedestrians step their gait and gestures on the roster's pose stamp, not on node time."""

from __future__ import annotations

import asyncio
import uuid

import numpy as np
import pytest
from arena_people_msgs.msg import Gesture, Pedestrian, PedestrianFrame, Pedestrians
from arena_simulation_setup.shared.body import body_to_semantic


def _roster(stamp: float) -> Pedestrians:
    msg = Pedestrians()
    msg.header.stamp.sec = int(stamp)
    msg.header.stamp.nanosec = round((stamp - int(stamp)) * 1e9)
    ped = Pedestrian(name="watcher", id=1, animation_state=Pedestrian.IDLE)
    ped.pose.orientation.w = 1.0
    look = Gesture(slot="head", clip="look")
    look.at.x, look.at.y, look.at.z = 2.0, 2.0, 1.6
    ped.gestures.append(look)  # pyright: ignore[reportAttributeAccessIssue]
    msg.pedestrians.append(ped)  # pyright: ignore[reportAttributeAccessIssue]
    return msg


def _head_yaws(stamps: list[float]) -> list[float]:
    """y_head of the published watcher after each roster, one fresh simulator per call."""
    import rclpy
    import tf2_ros
    from arena_rclpy_mixins.Async import AsyncNode
    from arena_rclpy_mixins.ServiceNamespace import ServiceNamespace
    from arena_rclpy_mixins.shared import Namespace
    from arena_runtime.acoustics.noop import NoopAcousticsSimulator
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.humans.noop import NoopHumanSimulator
    from arena_runtime.humans.wire import frame_pedestrians
    from arena_runtime.sim.dummy_simulator import DummySimulator

    published: list[Pedestrians] = []
    yaws: list[float] = []

    class _Node(ServiceNamespace, AsyncNode):
        pass

    async def main() -> None:
        suffix = f"t_{uuid.uuid4().hex[:8]}"
        ns = Namespace(f"/test/{suffix}")
        node = _Node(f"roster_pose_time_{suffix}", namespace=str(ns))
        node.tf_buffer = tf2_ros.Buffer()
        try:
            realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix=""))
            simulator = DummySimulator(node=node, namespace=ns, realizer=realizer)
            human = NoopHumanSimulator(node=node, namespace=ns, simulator=simulator, realizer=realizer, acoustics=NoopAcousticsSimulator(node=node, namespace=ns))
            node.create_subscription(PedestrianFrame, str(ns("arena_peds")), lambda frame: published.append(Pedestrians(header=frame.header, pedestrians=frame_pedestrians(frame))), 10)
            for stamp in stamps:
                seen = len(published)
                human.publish_arena_peds(_roster(stamp))
                for _ in range(100):
                    rclpy.spin_once(node, timeout_sec=0.02)
                    if len(published) > seen:
                        break
                assert len(published) > seen
                body = published[-1].pedestrians[0].body
                rotations = {joint: tuple(q) for joint, q in zip(body.joints, np.frombuffer(body.rotations, dtype=np.float32).reshape(-1, 4).astype(np.float64), strict=True)}
                yaws.append(body_to_semantic(rotations)["y_head"])
        finally:
            node.destroy_node()

    asyncio.run(main())
    return yaws


def test_the_head_holds_while_the_pose_stamp_holds(rclpy_context) -> None:
    yaws = _head_yaws([10.0, 10.05, 10.05, 10.05, 10.1])
    assert yaws[1] != pytest.approx(yaws[0], abs=1e-3)
    assert yaws[2] == yaws[1]
    assert yaws[3] == yaws[1]
    assert yaws[4] != pytest.approx(yaws[3], abs=1e-3)


def test_the_head_reaches_the_same_turn_at_the_same_stamp_whatever_the_row_spacing(rclpy_context) -> None:
    even = _head_yaws([10.0, 10.05, 10.1, 10.15, 10.2])
    uneven = _head_yaws([10.0, 10.0167, 10.1, 10.1, 10.1833, 10.2])
    assert abs(even[-1] - even[0]) > 0.05
    assert uneven[-1] == pytest.approx(even[-1], abs=1e-4)
