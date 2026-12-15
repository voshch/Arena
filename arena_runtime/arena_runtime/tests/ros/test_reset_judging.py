from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

try:
    import rclpy.logging
    import rclpy.time
    import shapely
    import tf2_ros
    from arena_rclpy_mixins.shared import FrameNamespace
    from arena_robots.Robot import RobotIdentifier
    from arena_runtime.env.node import EnvNode
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.request import TaskKind
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.env.robot_manager.task_runner import TaskRunner
    from arena_simulation_setup.shared.conditions import EpisodeCondition
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

FRAME = "probe"
HALL = {"hall": shapely.Polygon([(10, 0), (10, 4), (14, 4), (14, 0)])}
OUTSIDE = (1.0, 1.0, 0.0)


class _BlockingAdapter:
    kind = "nav2"
    signal = None

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.proceed = asyncio.Event()

    async def dispatch_phase(self, phase: GoToPhase, robot: RobotManager) -> None:
        self.entered.set()
        await self.proceed.wait()

    def cancel_goals(self) -> None:
        pass

    def client_for(self, kind: TaskKind) -> SimpleNamespace:
        return SimpleNamespace(is_done=lambda: False, status=None, reason=None)

    def on_phase_tick(self, phase: GoToPhase, robot: RobotManager) -> None:
        pass


def _manager() -> tuple[RobotManager, _BlockingAdapter]:
    class _Environment(Realizer):
        def frame_objects(self, names) -> None:
            del names

        def has_object(self, name: str) -> bool:
            del name
            return False

    adapter = _BlockingAdapter()
    manager = RobotManager.__new__(RobotManager)
    manager._adapter_instances = [adapter]
    manager._adapters = {TaskKind.GOTO_POSE: adapter}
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
    manager._task_pose_pub = SimpleNamespace(publish=lambda _: None)
    manager._NodeInterface__node = SimpleNamespace(
        tf_buffer=tf2_ros.Buffer(),
        sim_time=rclpy.time.Time(),
        episode_id=0,
        _occluder_height=None,
        _episodes=SimpleNamespace(current=SimpleNamespace(world="")),
        rosparam={str: SimpleNamespace(get_unsafe=lambda name, default: default)},
        on_task_submitted=lambda _: None,
        get_logger=lambda: rclpy.logging.get_logger("test_reset_judging"),
    )
    return manager, adapter


def _reset(manager: RobotManager, conditions: list[EpisodeCondition]) -> None:
    manager.begin_episode()
    manager._runner.submit([GoToPhase(pose=Pose(Position(12.0, 2.0), Orientation.identity()), tolerance_radius=0.5, tolerance_angle=0.0, hold_time=0.0)])
    manager.set_episode_conditions(conditions)
    manager._placed = True


def _visit_hall() -> list[EpisodeCondition]:
    return [EpisodeCondition(op="eventually", p="robot in hall")]


def test_a_tick_suspended_across_the_reset_leaves_the_new_conditions_unjudged() -> None:
    manager, adapter = _manager()
    _reset(manager, _visit_hall())

    async def episode() -> None:
        stale = asyncio.ensure_future(manager.tick(Sample(t=1.0, robots={}), {}))
        await adapter.entered.wait()
        _reset(manager, _visit_hall())
        adapter.proceed.set()
        await stale
        await manager.tick(Sample(t=2.0, robots={FRAME: OUTSIDE}), HALL)

    asyncio.run(episode())
    manager.finish_episode()

    assert manager.runner.violated == ["e0"]


def test_no_robot_is_judged_while_the_reset_holds_its_lock() -> None:
    manager, adapter = _manager()
    adapter.proceed.set()
    _reset(manager, _visit_hall())
    env = SimpleNamespace(_robots_manager=SimpleNamespace(managers={FRAME: manager}), _reset_lock=asyncio.Lock(), _semantics_dirty=False, _base_heights={})

    async def episode() -> None:
        async with env._reset_lock:
            env._sample, env._judge_zones = Sample(t=1.0, robots={}), {}
            assert await EnvNode._tick_robots(env) == {}
        env._sample, env._judge_zones = Sample(t=2.0, robots={FRAME: OUTSIDE}), HALL
        await EnvNode._tick_robots(env)

    asyncio.run(episode())
    manager.finish_episode()

    assert manager.runner.violated == ["e0"]
