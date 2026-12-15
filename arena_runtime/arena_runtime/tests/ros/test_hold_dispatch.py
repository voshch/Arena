from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest

try:
    import geometry_msgs.msg
    import rclpy.logging
    import tf2_ros
    from arena_rclpy_mixins.shared import FrameNamespace
    from arena_robots.Robot import RobotIdentifier
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.shared.task import GoToPhase, ReachPhase

    from arena_rclpy_mixins.Time import Time

    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.env.robot_manager.task_runner import TaskRunner
    from arena_runtime.env.request import TaskKind
    from arena_runtime.shared import Pose, Position
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

FRAME = "probe"
PREVIOUS_EPISODE = (9.0, 9.0, 0.7071, 0.7071)
START = (2.0, 3.0, 1.0, 0.0)
UNTIL = "3.0,10.0 within 1.0 of passer"


class _Adapter:
    kind = "nav2"
    signal = None

    def __init__(self) -> None:
        self.dispatched: list[GoToPhase] = []
        self.driving = False

    async def dispatch_phase(self, phase: GoToPhase, robot: RobotManager) -> None:
        self.dispatched.append(phase)
        self.driving = True

    def cancel_goals(self) -> None:
        self.driving = False

    def client_for(self, kind: TaskKind) -> SimpleNamespace:
        return SimpleNamespace(is_done=lambda: False, status=None, reason=None)

    def on_phase_tick(self, phase: GoToPhase, robot: RobotManager) -> None:
        pass

    async def on_reset(self, robot: RobotManager, ctx: SimpleNamespace) -> None:
        pass


def _set_tf(manager: RobotManager, x: float, y: float, qz: float, qw: float) -> None:
    transform = geometry_msgs.msg.TransformStamped()
    transform.header.stamp.sec = 1
    transform.header.frame_id = "map"
    transform.child_frame_id = manager.frame("base_link").raw()
    transform.transform.translation.x = x
    transform.transform.translation.y = y
    transform.transform.rotation.z = qz
    transform.transform.rotation.w = qw
    manager.node.tf_buffer.set_transform(transform, "test")


def _manager(adapters: bool = True) -> tuple[RobotManager, _Adapter]:
    class _Environment(Realizer):
        def frame_objects(self, names) -> None:
            del names

        def has_object(self, name: str) -> bool:
            del name
            return False

    adapter = _Adapter()
    manager = RobotManager.__new__(RobotManager)
    manager._adapter_instances = [adapter] if adapters else []
    manager._adapters = {TaskKind.GOTO_POSE: adapter} if adapters else {}
    manager._unsupported_kinds_logged = set()
    manager._environment_manager = _Environment(Realizer._Configuration(x=0.0, y=0.0, prefix="env_0"))
    manager._robot = SimpleNamespace(name=FRAME, frame=FrameNamespace(FRAME))
    manager._caps = RobotIdentifier.parse("jackal").resolve_sync().caps
    manager._runner = TaskRunner(FRAME)
    manager._publish_goal_task = None
    manager._phase_failure = None
    manager._cabin_to_clear = ""
    manager._ref_pub = SimpleNamespace(publish=lambda _: None)
    manager._ref_key = None
    manager._phase_objects_pub = SimpleNamespace(publish=lambda _: None)
    manager._phase_objects_key = None
    manager._NodeInterface__node = SimpleNamespace(
        tf_buffer=tf2_ros.Buffer(),
        episode_id=0,
        sim_time=Time(0, 0),
        _occluder_height=None,
        _episodes=SimpleNamespace(current=SimpleNamespace(world="")),
        rosparam={str: SimpleNamespace(get_unsafe=lambda name, default: default)},
        on_task_submitted=lambda _: None,
        get_logger=lambda: rclpy.logging.get_logger("test_hold_dispatch"),
    )
    manager.begin_episode()
    return manager, adapter


def test_hold_submitted_before_the_teleport_targets_the_landed_pose() -> None:
    manager, adapter = _manager()
    _set_tf(manager, *PREVIOUS_EPISODE)

    async def episode() -> None:
        manager._runner.submit([GoToPhase(until=UNTIL, tolerance_radius=1.0, tolerance_angle=0.5)])
        await manager._dispatch(0)
        assert adapter.dispatched == []
        _set_tf(manager, *START)
        await manager.reset(SimpleNamespace(start_pose=None))
        await manager.tick(Sample(t=0.0, robots={FRAME: (2.0, 3.0, 3.14159)}), {})

    asyncio.run(episode())
    assert len(adapter.dispatched) == 1
    pose = adapter.dispatched[0].pose
    assert (pose.position.x, pose.position.y) == pytest.approx((2.0, 3.0))
    assert abs(pose.orientation.to_yaw()) == pytest.approx(math.pi, abs=1e-3)


def test_hold_stays_with_the_until_open_once_dispatched_on_a_landed_robot() -> None:
    manager, adapter = _manager()
    _set_tf(manager, *START)

    async def episode() -> None:
        manager._runner.submit([GoToPhase(until=UNTIL, tolerance_radius=1.0, tolerance_angle=0.5)])
        await manager.reset(SimpleNamespace(start_pose=None))
        await manager.tick(Sample(t=0.0, robots={FRAME: (2.0, 3.0, 3.14159)}), {})

    asyncio.run(episode())
    assert manager._runner.active_state.monitor.held


def test_hold_on_a_robot_without_a_goto_adapter_runs_until_the_park_time_elapses() -> None:
    manager, _ = _manager(adapters=False)
    _set_tf(manager, *START)
    sample = {FRAME: (2.0, 3.0, 0.0)}

    async def episode() -> None:
        manager._runner.submit([GoToPhase(tolerance_radius=1.0, tolerance_angle=0.0, hold_time=2.0)])
        await manager.reset(SimpleNamespace(start_pose=None))
        await manager.tick(Sample(t=0.0, robots=sample), {})
        assert not manager._runner.done
        await manager.tick(Sample(t=1.0, robots=sample), {})
        assert not manager._runner.done
        await manager.tick(Sample(t=2.5, robots=sample), {})

    asyncio.run(episode())
    assert manager._runner.done
    assert manager._runner.phases[0].outcome == "met"


def test_goto_with_a_pose_on_a_robot_without_a_goto_adapter_fails_as_unsupported() -> None:
    manager, _ = _manager(adapters=False)
    _set_tf(manager, *START)

    async def episode() -> None:
        manager._runner.submit([GoToPhase(pose=Pose(position=Position(x=5.0, y=5.0)))])
        await manager.reset(SimpleNamespace(start_pose=None))
        await manager.tick(Sample(t=0.0, robots={FRAME: (2.0, 3.0, 0.0)}), {})

    asyncio.run(episode())
    assert manager._runner.phases[0].outcome == "failed"


def _handoff(phases: list) -> _Adapter:
    manager, nav = _manager()
    arm = _Adapter()
    manager._adapter_instances.append(arm)
    manager._adapters[TaskKind.REACH_POSE] = arm
    _set_tf(manager, *START)
    at_goal = {FRAME: (5.0, 5.0, 0.0)}

    async def episode() -> None:
        manager._runner.submit(phases)
        await manager.reset(SimpleNamespace(start_pose=None))
        await manager.tick(Sample(t=0.0, robots={FRAME: (2.0, 3.0, 0.0)}), {})
        assert nav.driving
        await manager.tick(Sample(t=1.0, robots=at_goal), {})
        assert manager._runner.phases[0].outcome == "met"

    asyncio.run(episode())
    return nav


def test_a_met_goto_stops_its_planner_before_the_arm_reaches() -> None:
    goto = GoToPhase(pose=Pose(position=Position(x=5.0, y=5.0)), tolerance_radius=1.0, tolerance_angle=math.pi)
    nav = _handoff([goto, ReachPhase(named_target="stow")])
    assert not nav.driving


def test_a_met_goto_keeps_its_planner_for_the_next_goto() -> None:
    goto = GoToPhase(pose=Pose(position=Position(x=5.0, y=5.0)), tolerance_radius=1.0, tolerance_angle=math.pi)
    nav = _handoff([goto, GoToPhase(pose=Pose(position=Position(x=8.0, y=5.0)), tolerance_radius=1.0, tolerance_angle=math.pi)])
    assert nav.driving
    assert len(nav.dispatched) == 2
