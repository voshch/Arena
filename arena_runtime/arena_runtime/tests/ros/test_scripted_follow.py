from __future__ import annotations

import asyncio
import json
import math
import typing
from types import SimpleNamespace

import numpy as np
import pytest

try:
    import geometry_msgs.msg
    import rclpy.logging
    import tf2_ros
    from arena_rclpy_mixins.shared import FrameNamespace
    from arena_rclpy_mixins.Time import Time
    from arena_robots.Robot import RobotIdentifier
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.shared.task import TaskPhase

    from arena_runtime.env.adapters.mobile.scripted import ScriptedAdapter
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.request import TaskKind
    from arena_runtime.env.robot_manager.follow_goal import GOAL_ROTATION_RAD, StandoffGoals
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.env.robot_manager.task_runner import TaskRunner
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

FRAME = "probe"
OFFSET = (100.0, -20.0)


class _Publisher:
    def __init__(self) -> None:
        self.messages: list = []

    def publish(self, message: object) -> None:
        self.messages.append(message)


def _manager() -> tuple[RobotManager, _Publisher, _Publisher]:
    class _Environment(Realizer):
        spawned: typing.ClassVar[set[str]] = set()

        def frame_objects(self, names) -> None:
            del names

        def has_object(self, name: str) -> bool:
            return name in self.spawned

        def has_link(self, name: str, link: str) -> bool:
            del name, link
            return False

        def object_frame(self, name: str) -> str:
            return self.prefix(name)

    manager = RobotManager.__new__(RobotManager)
    refs, goals = _Publisher(), _Publisher()
    adapter = ScriptedAdapter.__new__(ScriptedAdapter)
    adapter._clients = {TaskKind.GOTO_POSE: SimpleNamespace(is_done=lambda: None)}
    adapter._standoff = StandoffGoals()
    manager._adapter_instances = [adapter]
    manager._adapters = {TaskKind.GOTO_POSE: adapter}
    manager._environment_manager = _Environment(Realizer._Configuration(x=OFFSET[0], y=OFFSET[1], prefix="env_0"))
    manager._robot = SimpleNamespace(name=FRAME, frame=FrameNamespace(FRAME))
    manager._caps = RobotIdentifier.parse("jackal").resolve_sync().caps
    manager._runner = TaskRunner(FRAME)
    manager._publish_goal_task = None
    manager._phase_failure = None
    manager._cabin_to_clear = ""
    manager._ref_pub = refs
    manager._ref_key = None
    manager._task_phase_pub = _Publisher()
    manager._task_phase_key = None
    manager._goal_pub = goals
    manager._NodeInterface__node = SimpleNamespace(
        tf_buffer=tf2_ros.Buffer(),
        episode_id=3,
        sim_time=Time(0, 0),
        conf=SimpleNamespace(General=SimpleNamespace(RNG=SimpleNamespace(stream=lambda *_: np.random.default_rng(0)))),
        _occluder_height=0.9,
        _episodes=SimpleNamespace(current=SimpleNamespace(world="")),
        rosparam={str: SimpleNamespace(get_unsafe=lambda name, default: default)},
        on_task_submitted=lambda _: None,
        get_logger=lambda: rclpy.logging.get_logger("test_scripted_follow"),
    )
    manager.begin_episode()
    manager._placed = True
    transform = geometry_msgs.msg.TransformStamped()
    transform.header.stamp.sec = 1
    transform.header.frame_id = "map"
    transform.child_frame_id = manager.frame("base_link").raw()
    transform.transform.translation.x, transform.transform.translation.y = OFFSET
    transform.transform.rotation.w = 1.0
    manager.node.tf_buffer.set_transform(transform, "test")
    return manager, refs, goals


def _follow(manager: RobotManager, ref: dict | None, *ped_xs: float) -> None:
    async def episode() -> None:
        phase = {"follow": "nurse", "distance": 1.0, "until": "nurse within 0.5 of 50,50"}
        manager._runner.submit([TaskPhase.parse(phase if ref is None else {**phase, "ref": ref})])
        for t, x in enumerate(ped_xs):
            await manager.tick(Sample(t=float(t), robots={FRAME: (0.0, 0.0, 0.0)}, peds={"nurse": (x, 0.0)}), {})

    asyncio.run(episode())


def test_a_follow_phase_feeds_the_drivers_scenario_frame_goals() -> None:
    manager, refs, goals = _manager()
    _follow(manager, None, 4.0, 4.1, 5.0)
    messages = [json.loads(message.data) for message in refs.messages]
    assert [message["goal"] for message in messages if message["phase"] == 0] == [None, pytest.approx([3.0, 0.0, 0.0]), pytest.approx([4.0, 0.0, 0.0])]
    assert messages[-1]["task"] == {"follow": "nurse", "yaw_tolerance": GOAL_ROTATION_RAD}
    assert messages[-1]["occluder_height"] == 0.9
    assert [goal.pose.position.x for goal in goals.messages] == pytest.approx([103.0, 104.0])


def test_a_route_in_the_ref_replaces_the_follow_goals() -> None:
    manager, refs, goals = _manager()
    _follow(manager, {"mobile": {"path": {"points": [[2.0, 0.0]]}}}, 4.0, 5.0, 6.0)
    assert [json.loads(message.data)["goal"] for message in refs.messages if json.loads(message.data)["phase"] == 0] == [None]
    assert goals.messages == []


def test_task_phase_carries_each_ref_message_typed_and_is_sent_again_when_its_objects_spawn() -> None:
    manager, refs, _ = _manager()
    manager._environment_manager.spawned = set()
    _follow(manager, None, 4.0, 5.0)
    phases = manager._task_phase_pub.messages
    assert len(phases) == len(refs.messages)
    for phase, ref in zip(phases, (json.loads(message.data) for message in refs.messages), strict=True):
        assert (phase.episode, phase.phase, phase.kind, phase.has_goal, phase.ref) == (str(ref["episode"]), ref["phase"], ref["kind"], ref["goal"] is not None, "")
        if ref["goal"] is not None:
            assert (phase.goal.position.x, phase.goal.position.y) == pytest.approx(tuple(ref["goal"][:2]))
        assert phase.occluder_height == pytest.approx(0.9)
        assert phase.header.frame_id == "map"
    assert all(not phase.objects for phase in phases)
    manager._environment_manager.spawned = {"nurse"}
    asyncio.run(manager.tick(Sample(t=9.0, robots={FRAME: (0.0, 0.0, 0.0)}, peds={"nurse": (5.0, 0.0)}), {}))
    assert len(refs.messages) == len(phases) - 1
    assert [(o.key, o.name, o.link, o.frame) for o in phases[-1].objects] == [("subject", "nurse", "", "env_0/nurse")]
    manager._NodeInterface__node._occluder_height = None
    manager.begin_episode()
    assert (phases[-1].phase, phases[-1].has_goal, math.isnan(phases[-1].occluder_height)) == (-1, False, True)
