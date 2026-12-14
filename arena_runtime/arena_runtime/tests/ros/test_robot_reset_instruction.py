from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import attrs
import pytest

try:
    import rclpy.logging
    import rclpy.time
    from arena_simulation_setup.shared.task import TaskPhase
    from arena_simulation_setup.tree.World import WorldView
    from arena_simulation_setup.tree.World.Scenario import ScenarioView

    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.env.robot_manager.task_runner import TaskRunner
    from arena_runtime.shared import Pose
    from arena_runtime.env.adapters.mobile.vla import VlaAdapter
    from arena_runtime.env.request import kind_of
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

HOSPITAL = Path(__file__).parents[4] / "arena_simulation_setup" / "worlds" / "hospital_1"
TO_PHARMACY = "Walk through the main central hallway, then take the first door on your left into the pharmacy. Walk about 4 meters into the pharmacy and stop next to the pharmacy shelf."


class _Planner:
    """Edge node and goto client in one, recording what reaches the planner in order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    async def request_reset(self, episode_id: str, initial_state: dict | None) -> None:
        self.events.append(("reset", initial_state))

    def is_done(self) -> bool:
        return True

    async def send_goal(self, goal: object) -> None:
        self.events.append(("goal", (goal.target.pose.position.x, goal.target.pose.position.y)))


def _scene() -> tuple[TaskPhase, Pose, SimpleNamespace]:
    """The landmark_pharmacy goto as the runner holds it and start pose in an env 5 m off the map origin, plus a robot whose pose is not known yet."""
    realizer = Realizer(Realizer._Configuration(x=5.0, y=5.0, prefix="env_1"))
    robot = ScenarioView(HOSPITAL / "scenarios" / "landmark_pharmacy").read()["robots"][0]
    phase = attrs.evolve(TaskPhase.parse(robot["phases"][0]), tolerance_radius=1.0, tolerance_angle=0.0)
    world = WorldView(HOSPITAL).load()
    rm = SimpleNamespace(pose=None, _environment_manager=realizer, node=SimpleNamespace(_world_manager=SimpleNamespace(world=world, world_compacted=lambda: world.levels["0"])))
    return phase, realizer.realize(Pose.parse(robot["start"])), rm


def _adapter(rm: SimpleNamespace, phase: TaskPhase, revealed: frozenset[str] = frozenset({"instruction"})) -> VlaAdapter:
    adapter = VlaAdapter.__new__(VlaAdapter)
    adapter.rm = rm
    adapter._goal = "instruction"
    adapter._fallback_instruction = ""
    adapter._wording = "route"
    adapter._revealed = revealed
    adapter._instruction = None
    adapter._controls_orientation = False
    adapter._run_loop_task = None
    adapter._parked = False
    adapter._follow_epoch = 0
    adapter._edge_node = _Planner()
    adapter._clients = {kind_of(phase): adapter._edge_node}
    return adapter


def _manager(adapter: VlaAdapter, phase: TaskPhase, rm: SimpleNamespace) -> tuple[RobotManager, list[RobotManager]]:
    published: list[RobotManager] = []
    manager = RobotManager.__new__(RobotManager)
    manager._adapter_instances = [adapter]
    manager._adapters = {kind_of(phase): adapter}
    manager._environment_manager = rm._environment_manager
    manager._runner = TaskRunner("jackal")
    manager._runner.begin_episode()
    manager._runner.submit([phase])
    manager._placed = False
    manager._NodeInterface__node = SimpleNamespace(on_task_submitted=published.append, sim_time=rclpy.time.Time(), get_logger=lambda: rclpy.logging.get_logger("test_robot_reset_instruction"))
    return manager, published


def test_reset_rewords_the_instruction_from_the_landed_pose() -> None:
    phase, start, rm = _scene()
    adapter = _adapter(rm, phase)
    manager, published = _manager(adapter, phase, rm)
    state = manager._runner.active_state
    state.dispatched = True
    adapter._initial_state(manager.active_dispatch_phase())
    manager._note_goal_inputs(state)
    assert state.instruction == {"source": "target", "text": "Go to the pharmacy."}

    rm.pose = start
    assert asyncio.run(manager.reset(SimpleNamespace(start_pose=None))) == {"vla": None}
    assert state.instruction == {"source": "route", "text": TO_PHARMACY}
    assert manager._runner.goal_inputs == ("instruction",)
    assert [initial for event, initial in adapter._edge_node.events if event == "reset"] == [{"instruction": TO_PHARMACY}]
    assert published == [manager, manager]
    assert manager._runner.serialize()["instructions"] == [{"source": "route", "text": TO_PHARMACY}]


def test_reset_before_dispatch_leaves_the_record_alone() -> None:
    phase, start, rm = _scene()
    rm.pose = start
    adapter = _adapter(rm, phase)
    manager, published = _manager(adapter, phase, rm)
    asyncio.run(manager.reset(SimpleNamespace(start_pose=None)))
    assert manager._runner.active_state.instruction is None
    assert manager._runner.goal_inputs == ()
    assert published == []
    assert adapter._edge_node.events == [("reset", None)]


def test_reset_resends_the_goal_after_the_planner_reset() -> None:
    phase, start, rm = _scene()
    rm.pose = start
    adapter = _adapter(rm, phase, frozenset({"pose"}))
    manager, _ = _manager(adapter, phase, rm)
    manager._runner.active_state.dispatched = True
    asyncio.run(manager.reset(SimpleNamespace(start_pose=None)))
    goal = manager.active_dispatch_phase().pose
    x, y, theta = goal.to_2d()
    assert adapter._edge_node.events == [("reset", {"goal_pose": {"x": x, "y": y, "theta": theta}}), ("goal", (goal.position.x, goal.position.y))]
