from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING

import control_msgs.action
import trajectory_msgs.msg
from arena_rclpy_mixins.Async import ActionClientWrapper
from arena_rclpy_mixins.Time import Time
from arena_robots import urdf_facts

from arena_runtime.env.adapters import ADAPTERS, Adapter

_log = logging.getLogger(__name__)

_PARK_SECONDS = 3
_PARK_SETTLE_SECONDS = 1.0
_PARK_SERVER_TIMEOUT_S = 5.0
_PARK_GOAL_TIMEOUT_S = 2.0
_PARK_GOAL_ATTEMPTS = 3

if TYPE_CHECKING:
    from collections.abc import Sequence

    from arena_robots.caps import ArmSpec
    from arena_robots.urdf_facts import JointLimit
    from rclpy.publisher import Publisher

    from arena_runtime.env.robot_manager.robot_manager import RobotManager


class ArmAdapter(Adapter):
    """An adapter that parks the robot's arms once their controllers are up."""

    _park_handles: Sequence[ActionClientWrapper | Publisher] = ()

    async def on_controllers_active(self, robot: RobotManager) -> None:
        self._park_handles = await park_arms(robot)

    def release(self) -> None:
        super().release()
        for handle in self._park_handles:
            if isinstance(handle, ActionClientWrapper):
                handle.client.destroy()
            else:
                self.rm.node.destroy_publisher(handle)
        self._park_handles = ()


@ADAPTERS["arm"].register("moveit")
def _load_moveit() -> type[Adapter]:
    from .moveit import MoveItArmAdapter

    return MoveItArmAdapter


@ADAPTERS["arm"].register("scripted")
def _load_scripted() -> type[Adapter]:
    from .scripted import ScriptedArmAdapter

    return ScriptedArmAdapter


@ADAPTERS["arm"].register("none")
def _load_none() -> type[Adapter]:
    from .none import NoneArmAdapter

    return NoneArmAdapter


def park_positions(arm: ArmSpec) -> list[float]:
    """Per-chain-joint target: the 'stow' named pose, zeros (spawn pose) for joints it omits."""
    pose = arm.named_poses.get("stow", {})
    return [float(pose.get(joint, 0.0)) for joint in arm.chain]


def park_seconds(arm: ArmSpec, urdf_limits: Mapping[str, JointLimit]) -> float:
    """The default park time, stretched by the largest factor an override slows a chain joint below its unoverridden velocity."""
    from arena_robots.caps import moveit_joint_limits

    authored = moveit_joint_limits(arm.raw, lambda: urdf_limits)
    factor = 1.0
    for joint in arm.chain:
        base = authored.get(joint, {}).get("max_velocity")
        speed = arm.joint_limits.get(joint, {}).get("max_velocity")
        if isinstance(base, int | float) and isinstance(speed, int | float) and 0 < speed < base:
            factor = max(factor, base / speed)
    return _PARK_SECONDS * factor


async def _send_park(robot: RobotManager, arm: ArmSpec, traj: trajectory_msgs.msg.JointTrajectory) -> object | None:
    """Hand the park trajectory to the arm controller's trajectory action, retried until the controller acknowledges it, None without an action server."""
    name = str(robot.namespace(arm.controller, "follow_joint_trajectory"))
    client = robot.node.create_action_client_wrapper(control_msgs.action.FollowJointTrajectory, name, timeout=_PARK_GOAL_TIMEOUT_S)
    if not await client.ensure(_PARK_SERVER_TIMEOUT_S):
        return None
    goal = control_msgs.action.FollowJointTrajectory.Goal(trajectory=traj)
    for _ in range(_PARK_GOAL_ATTEMPTS):
        try:
            if await client.send_goal_timeout(goal, _PARK_GOAL_TIMEOUT_S) is not None:
                return client
        except RuntimeError as error:
            _log.warning("parking arm %r: %s", arm.name, error)
            return client
    _log.warning("parking arm %r: %s acknowledged no park goal in %d attempts", arm.name, name, _PARK_GOAL_ATTEMPTS)
    return client


async def park_arms(robot: RobotManager) -> list:
    """Command every arm instance to its park pose, once per bring-up (joints droop
    while their controllers step up), and wait in sim time until the arms settled.
    Returns the action clients and publishers so callers keep them alive."""
    pubs = []
    durations = []
    caps = robot.caps
    urdf_limits = urdf_facts.joint_limits(caps.rendered_urdf()) if caps.arm else {}
    for arm in (caps.arm or {}).values():
        point = trajectory_msgs.msg.JointTrajectoryPoint()
        point.positions = park_positions(arm)
        seconds = park_seconds(arm, urdf_limits)
        durations.append(seconds)
        point.time_from_start.sec = int(seconds)
        point.time_from_start.nanosec = int((seconds - int(seconds)) * 1e9)
        traj = trajectory_msgs.msg.JointTrajectory(joint_names=list(arm.chain), points=[point])
        client = await _send_park(robot, arm, traj)
        if client is not None:
            pubs.append(client)
            continue
        topic = str(robot.namespace(arm.controller, "joint_trajectory"))
        pub = robot.node.create_publisher(trajectory_msgs.msg.JointTrajectory, topic, 10)
        # publishing before the JTC subscription matches drops the message
        deadline = time.monotonic() + 30.0
        while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        if pub.get_subscription_count() == 0:
            _log.warning("parking arm %r: no subscriber on %s, trajectory may be dropped", arm.name, topic)
        pub.publish(traj)
        pubs.append(pub)
    if pubs and not await robot.node.await_sim_time(robot.node.sim_time + Time.from_float(max(durations) + _PARK_SETTLE_SECONDS), freeze_timeout=5.0):
        _log.warning("parking arms of %r: sim clock froze before the arms settled", robot.name)
    return pubs
