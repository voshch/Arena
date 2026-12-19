from __future__ import annotations

import asyncio
import typing
from pathlib import Path

import pytest
import trajectory_msgs.msg
from arena_robots.caps import ArmSpec
from robot_rig import RobotRig, TrajectoryServer, on_robot, until

from arena_runtime.env.adapters.arm import park_arms, park_positions, park_seconds
from arena_runtime.testing.env_host import FakeTaskLayer


def _arm(raw: dict) -> ArmSpec:
    return ArmSpec(path=Path("caps.yaml"), raw=raw, name="top")


class TestParkPositions:
    def test_stow_pose_ordered_by_chain(self):
        arm = _arm(
            {
                "chain": ["a", "b", "c"],
                "controller": "top_controller",
                "named_poses": {"stow": {"joints": {"b": -1.57, "a": 0.5}}},
            }
        )
        assert park_positions(arm) == [0.5, -1.57, 0.0]

    def test_zeros_without_stow(self):
        arm = _arm({"chain": ["a", "b"], "controller": "top_controller"})
        assert park_positions(arm) == [0.0, 0.0]


def _tiago_park_seconds(caps: dict | None = None) -> float:
    from arena_robots import urdf_facts
    from arena_robots.Robot import RobotIdentifier

    effective = RobotIdentifier("tiago").resolve_sync().effective_caps({}, caps=caps or {})
    return park_seconds(effective.arm["arm"], urdf_facts.joint_limits(effective.rendered_urdf()))


class TestParkSeconds:
    def test_unoverridden_limits_park_in_the_default_time(self):
        pytest.importorskip("xacro")
        assert _tiago_park_seconds() == 3

    def test_halving_every_joint_velocity_doubles_the_park_time(self):
        pytest.importorskip("xacro")
        assert _tiago_park_seconds({"arm.arm.joint_limits.*.max_velocity": {"scale": 0.5}}) == pytest.approx(6.0)

    def test_the_most_slowed_joint_sets_the_factor(self):
        pytest.importorskip("xacro")
        assert _tiago_park_seconds({"arm.arm.joint_limits.arm_1_joint.max_velocity": {"scale": 0.25}, "arm.arm.joint_limits.arm_2_joint.max_velocity": {"scale": 0.5}}) == pytest.approx(12.0)

    def test_arms_without_a_joint_limits_file_park_in_the_default_time(self):
        arm = _arm({"chain": ["a"], "controller": "top_controller", "joint_limits": {"a": {"max_velocity": 0.1}}})
        assert park_seconds(arm, {}) == 3


PARK_SETTLE = 1.0
SLACK = 0.5


class _Parking(typing.NamedTuple):
    rig: RobotRig
    arm: ArmSpec
    trajectories: list
    received_at: list


def _on_parked_robot(layer: FakeTaskLayer, body: typing.Callable[[_Parking], typing.Awaitable[None]], model: str = "tiago", args: dict[str, str] | None = None) -> None:
    async def main() -> None:
        async with on_robot(layer, model=model, args=args) as rig:
            arms = rig.manager.caps.arm or {}
            arm = next(iter(arms.values()), None)
            trajectories: list = []
            received_at: list = []

            def received(trajectory: trajectory_msgs.msg.JointTrajectory) -> None:
                received_at.append(rig.env.sim_time.to_seconds())
                trajectories.append(trajectory)

            if arm is not None:
                rig.probe.create_subscription(trajectory_msgs.msg.JointTrajectory, str(rig.manager.namespace(arm.controller, "joint_trajectory")), received, 10)
            await body(_Parking(rig, arm, trajectories, received_at))  # pyright: ignore[reportArgumentType]

    asyncio.run(main())


async def _parked_seconds(rig: RobotRig) -> float:
    started = rig.env.sim_time.to_seconds()
    await park_arms(rig.manager)
    return rig.env.sim_time.to_seconds() - started


def _settled_after_the_trajectory(parking: _Parking) -> float:
    return parking.rig.env.sim_time.to_seconds() - parking.received_at[0]


class TestParkArms:
    def test_waits_in_sim_time_until_the_parked_arms_settled(self, fake_task_layer: FakeTaskLayer):
        async def body(parking: _Parking) -> None:
            waited = await _parked_seconds(parking.rig)
            await until(lambda: len(parking.trajectories) == 1, "the park trajectory")
            traj = parking.trajectories[0]
            assert list(traj.points[0].positions) == park_positions(parking.arm)
            assert traj.points[0].time_from_start.sec == 3
            assert 3 + PARK_SETTLE - SLACK <= _settled_after_the_trajectory(parking) < 3 + PARK_SETTLE + SLACK
            assert waited >= 3 + PARK_SETTLE

        _on_parked_robot(fake_task_layer, body)

    def test_an_override_slowing_the_arm_stretches_the_trajectory_time_and_the_settle_wait(self, fake_task_layer: FakeTaskLayer):
        pytest.importorskip("xacro")

        async def body(parking: _Parking) -> None:
            waited = await _parked_seconds(parking.rig)
            await until(lambda: len(parking.trajectories) == 1, "the park trajectory")
            [point] = parking.trajectories[0].points
            assert point.time_from_start.sec == 7
            assert point.time_from_start.nanosec == pytest.approx(5e8, abs=1)
            assert 7.5 + PARK_SETTLE - SLACK <= _settled_after_the_trajectory(parking) < 7.5 + PARK_SETTLE + SLACK
            assert waited >= 7.5 + PARK_SETTLE

        _on_parked_robot(fake_task_layer, body, args={"arm.arm.joint_limits.*.max_velocity": "*0.4"})

    @pytest.mark.parametrize("lost", [0, 2])
    def test_the_park_goes_to_the_trajectory_action_until_it_is_acknowledged(self, fake_task_layer: FakeTaskLayer, lost: int):
        async def body(parking: _Parking) -> None:
            server = TrajectoryServer(str(parking.rig.manager.namespace(parking.arm.controller, "follow_joint_trajectory")), lost=lost)
            try:
                waited = await _parked_seconds(parking.rig)
            finally:
                server.shutdown()
            assert len(server.goals) == lost + 1
            assert list(server.goals[-1].trajectory.points[0].positions) == park_positions(parking.arm)
            assert parking.trajectories == []
            assert waited >= 3 + PARK_SETTLE

        _on_parked_robot(fake_task_layer, body)

    def test_a_robot_without_arms_does_not_wait(self, fake_task_layer: FakeTaskLayer):
        async def body(parking: _Parking) -> None:
            assert await park_arms(parking.rig.manager) == []
            assert await _parked_seconds(parking.rig) < PARK_SETTLE

        _on_parked_robot(fake_task_layer, body, model="jackal")
