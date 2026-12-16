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
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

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
    phases, goals = _Publisher(), _Publisher()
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
    manager._task_phase_pub = phases
    manager._task_phase_key = None
    manager._task_phase = None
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
    return manager, phases, goals


def _follow(manager: RobotManager, ref: dict | None, *ped_xs: float) -> None:
    async def episode() -> None:
        phase = {"follow": "nurse", "distance": 1.0, "until": "nurse within 0.5 of 50,50"}
        manager._runner.submit([TaskPhase.parse(phase if ref is None else {**phase, "ref": ref})])
        for t, x in enumerate(ped_xs):
            await manager.tick(Sample(t=float(t), robots={FRAME: (0.0, 0.0, 0.0)}, peds={"nurse": (x, 0.0)}), {})

    asyncio.run(episode())


def _goals(messages: list) -> list[tuple[float, float] | None]:
    return [(message.goal.position.x, message.goal.position.y) if message.has_goal else None for message in messages if message.phase == 0]


def test_a_follow_phase_feeds_the_drivers_scenario_frame_goals() -> None:
    manager, phases, goals = _manager()
    _follow(manager, None, 4.0, 4.1, 5.0)
    assert _goals(phases.messages) == [None, pytest.approx((3.0, 0.0)), pytest.approx((4.0, 0.0))]
    last = phases.messages[-1]
    assert (last.kind, last.target, last.instance, last.yaw_tolerance, last.ref) == ("goto_pose", "nurse", "", GOAL_ROTATION_RAD, "")
    assert (last.occluder_height, last.header.frame_id) == (0.9, "map")
    assert [goal.pose.position.x for goal in goals.messages] == pytest.approx([103.0, 104.0])


def test_a_route_in_the_ref_replaces_the_follow_goals() -> None:
    manager, phases, goals = _manager()
    ref = {"mobile": {"path": {"points": [[2.0, 0.0]]}}}
    _follow(manager, ref, 4.0, 5.0, 6.0)
    assert _goals(phases.messages) == [None]
    assert json.loads(phases.messages[-1].ref)["mobile"]["path"]["points"] == [[2.0, 0.0]]
    assert goals.messages == []


def test_a_phase_is_sent_again_with_its_last_goal_when_its_objects_spawn() -> None:
    manager, publisher, _ = _manager()
    phases = publisher.messages
    _follow(manager, None, 4.0, 5.0)
    assert all(not phase.objects for phase in phases)
    sent, last = len(phases), phases[-1]
    manager._follow_observer.goal = Pose(Position(4.04, 0.0), Orientation.identity())
    manager._environment_manager.spawned = {"nurse"}
    manager._publish_task_phase(manager._runner.active_state)
    manager._publish_task_phase(manager._runner.active_state)
    assert len(phases) == sent + 1
    assert [(o.key, o.name, o.link, o.frame) for o in phases[-1].objects] == [("subject", "nurse", "", "env_0/nurse")]
    assert not last.objects
    assert (phases[-1].episode, phases[-1].phase, phases[-1].goal, phases[-1].target) == (last.episode, last.phase, last.goal, last.target)
    manager._NodeInterface__node._occluder_height = None
    manager.begin_episode()
    idle = phases[-1]
    assert (idle.phase, idle.kind, idle.has_goal, idle.target, math.isnan(idle.occluder_height), math.isnan(idle.yaw_tolerance)) == (-1, "", False, "", True, True)


@pytest.mark.parametrize(
    ("phase", "hints"),
    [
        ({"reach": "home", "instance": "left"}, ("home", "left", None)),
        ({"gesture": "wave"}, ("wave", "", None)),
        ({"goto": [1.0, 2.0, 0.5], "tolerance_angle": 0.15}, ("", "", 0.15)),
        ({"goto": "kitchen", "tolerance_angle": 0.15}, ("", "", None)),
        ({"hold_time": 1.0}, ("", "", None)),
        ({"grasp": "close"}, ("", "", None)),
    ],
)
def test_driver_hints_state_what_a_phase_names(phase: dict, hints: tuple[str, str, float | None]) -> None:
    target, instance, yaw_tolerance = RobotManager._driver_hints(TaskPhase.parse(phase))
    assert (target, instance, None if math.isnan(yaw_tolerance) else yaw_tolerance) == hints
