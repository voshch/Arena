"""Robot teleport against an in-process ArenaRuntimeNode on the dummy sim, with a body node that follows the commanded pose on the next sim tick."""

from __future__ import annotations

import asyncio
import typing

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_runtime_msgs.msg")

DT = 0.02
START = (0.0, 0.0)
TARGET = (3.0, 4.0)


async def _until(pred: typing.Callable[[], bool], timeout: float, what: str) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not pred():
        if loop.time() >= deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.02)


def _body_node(manager: typing.Any, *, follows: bool) -> typing.Any:
    import geometry_msgs.msg
    import rclpy.qos
    import rosgraph_msgs.msg
    import tf2_ros
    from arena_rclpy_mixins import ArenaMixinNode
    from arena_rclpy_mixins.Time import Time

    class Body(ArenaMixinNode):
        """Stands in for the sim's robot body: the commanded pose applies on the next sim tick, TF is stamped per tick."""

        def __init__(self) -> None:
            super().__init__(f"teleport_body_{manager.name}")
            self.pose = START
            self.drift = 0.0
            self._commanded = manager.robot.pose
            self._last: Time | None = None
            self._tf = tf2_ros.TransformBroadcaster(self)
            self.create_subscription(rosgraph_msgs.msg.Clock, "/clock", self._on_clock, rclpy.qos.QoSProfile(depth=10, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT))

        def _on_clock(self, msg: rosgraph_msgs.msg.Clock) -> None:
            stamp = Time.from_msg(msg.clock)
            if self._last is not None and stamp <= self._last:
                return
            commanded = manager.robot.pose
            if self._last is not None and follows and commanded is not self._commanded:
                landed = manager.environment_manager.realize(commanded)
                self.pose = (landed.position.x, landed.position.y)
                self.drift = 0.0
                self._commanded = commanded
            self._last = stamp
            self.pose = (self.pose[0] + self.drift, self.pose[1])
            tf = geometry_msgs.msg.TransformStamped()
            tf.header.stamp = msg.clock
            tf.header.frame_id = "map"
            tf.child_frame_id = manager.base_frame
            tf.transform.translation.x, tf.transform.translation.y = self.pose
            tf.transform.rotation.w = 1.0
            self._tf.sendTransform(tf)

    return Body()


async def _run(scenario: typing.Callable[..., typing.Awaitable[None]], *, follows: bool, args: typing.Mapping[str, str] | None = None, model: str = "jackal") -> None:
    from arena_rclpy_mixins.Time import Time

    from arena_runtime.testing.env_host import episode_on_dummy, spawn_robot

    async with episode_on_dummy({"robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, rig):
        manager = await spawn_robot(env, rig, model, "probe", args)
        body = _body_node(manager, follows=follows)
        resting = manager.environment_manager.realize(_start())
        body.pose = (resting.position.x, resting.position.y)
        rig.executor.add_node(body)
        try:
            await _until(lambda: env.tf_buffer.can_transform("map", manager.base_frame, Time()), 30.0, "body TF")
            await scenario(rig.arena, body, env, manager)
        finally:
            rig.executor.remove_node(body)
            body.destroy_node()


def _start() -> object:
    from arena_runtime.shared import Pose, Position

    return Pose(Position(*START))


def _target() -> object:
    from arena_runtime.shared import Pose, Position

    return Pose(Position(*TARGET))


def _landed(manager: typing.Any) -> tuple[float, float]:
    pose = manager.environment_manager.ezilear(manager.pose)
    return (pose.position.x, pose.position.y)


def _ticks(advance: float) -> int:
    ticks = round(advance / DT)
    assert advance == pytest.approx(ticks * DT, abs=1e-6), f"sim advanced {advance}s, not a whole number of {DT}s steps"
    return ticks


async def _frozen(env: typing.Any, seconds: float) -> float:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 20.0
    before = env.sim_time.to_seconds()
    since = loop.time()
    while loop.time() - since < 0.3:
        assert loop.time() < deadline, "sim clock did not settle"
        await asyncio.sleep(0.02)
        now = env.sim_time.to_seconds()
        if now != before:
            before = now
            since = loop.time()
    await asyncio.sleep(seconds)
    assert env.sim_time.to_seconds() == pytest.approx(before, abs=1e-9), "sim clock moved while held"
    return before


def test_held_teleport_steps_until_landed() -> None:
    from arena_runtime.env.robot_manager import robot_manager

    async def scenario(arena: typing.Any, body: typing.Any, env: typing.Any, robot: typing.Any) -> None:
        rested = env.sim_time.to_seconds() + 2 * robot_manager._REST_TIME
        await _until(lambda: env.sim_time.to_seconds() > rested, 30.0, "TF history over the rest time")
        await env.hold("reset")
        before = await _frozen(env, 0.2)
        await robot.move(_target())
        assert arena._windows.is_empty()
        after = await _frozen(env, 0.2)
        assert 1 <= _ticks(after - before) <= robot_manager._TELEPORT_TICK_CAP
        assert _landed(robot) == pytest.approx(TARGET)
        error, _ = robot._pose_error(robot.environment_manager.realize(_target()))
        assert error <= robot_manager._TELEPORT_TOLERANCE
        await env.release("reset")

    asyncio.run(asyncio.wait_for(_run(scenario, follows=True), timeout=120.0))


def test_held_teleport_that_never_lands_stops_at_the_cap() -> None:
    from arena_runtime.env.robot_manager import robot_manager

    async def scenario(arena: typing.Any, body: typing.Any, env: typing.Any, robot: typing.Any) -> None:
        rested = env.sim_time.to_seconds() + 2 * robot_manager._REST_TIME
        await _until(lambda: env.sim_time.to_seconds() > rested, 30.0, "TF history over the rest time")
        await env.hold("reset")
        before = await _frozen(env, 0.2)
        with pytest.raises(RuntimeError, match="never landed"):
            await robot.move(_target())
        after = await _frozen(env, 0.2)
        assert _ticks(after - before) == robot_manager._TELEPORT_ATTEMPTS * robot_manager._TELEPORT_TICK_CAP
        assert _landed(robot) == pytest.approx(START)
        await env.release("reset")

    asyncio.run(asyncio.wait_for(_run(scenario, follows=False), timeout=150.0))


def test_unheld_teleport_falls_back_to_the_unpause_window() -> None:
    async def scenario(arena: typing.Any, body: typing.Any, env: typing.Any, robot: typing.Any) -> None:
        assert await env.step_tick() is None
        await robot.move(_target())
        assert arena._windows.is_empty()
        assert _landed(robot) == pytest.approx(TARGET)

    asyncio.run(asyncio.wait_for(_run(scenario, follows=True), timeout=120.0))


def _reset_context(env: typing.Any) -> object:
    from arena_runtime.env.adapters import ResetContext

    return ResetContext(rng=env.conf.General.RNG.stream("robot-adapter", "probe"), start_pose=_target(), episode_index=0)


def test_a_robot_without_a_mobile_adapter_lands_on_its_start_pose_at_reset() -> None:
    async def scenario(arena: typing.Any, body: typing.Any, env: typing.Any, robot: typing.Any) -> None:
        assert "mobile" not in robot.cap_adapters
        teleports: list[object] = []
        robot.watch(teleports.append)
        await env.hold("reset")
        assert await robot.reset(_reset_context(env)) == {}
        assert _landed(robot) == pytest.approx(TARGET)
        assert len(teleports) == 1
        await env.release("reset")

    asyncio.run(asyncio.wait_for(_run(scenario, follows=True, args={"mobile.drive": "false"}), timeout=120.0))


def test_a_robot_with_a_mobile_adapter_leaves_its_placement_to_the_adapter() -> None:
    async def scenario(arena: typing.Any, body: typing.Any, env: typing.Any, robot: typing.Any) -> None:
        assert "mobile" in robot.cap_adapters
        teleports: list[object] = []
        robot.watch(teleports.append)
        await env.hold("reset")
        await robot.reset(_reset_context(env))
        await env.step_tick()
        assert _landed(robot) == pytest.approx(TARGET)
        assert len(teleports) == 1
        await env.release("reset")

    asyncio.run(asyncio.wait_for(_run(scenario, follows=True), timeout=120.0))


def test_a_resting_robot_is_put_at_its_start_without_another_rest() -> None:
    from arena_runtime.env.robot_manager import robot_manager

    async def scenario(arena: typing.Any, body: typing.Any, env: typing.Any, robot: typing.Any) -> None:
        await env.hold("reset")
        before = await _frozen(env, 0.2)
        body.pose = (body.pose[0] + 0.2, body.pose[1])
        await env.step_tick()
        await robot.come_to_rest(_target())
        rested = await _frozen(env, 0.2)
        assert robot_manager._REST_TIME <= rested - before <= robot._rest_limit() + 2 * DT
        assert _landed(robot) != pytest.approx(TARGET)
        body.pose = (body.pose[0] + 0.2, body.pose[1])
        await robot.reset(_reset_context(env))
        after = await _frozen(env, 0.2)
        assert _ticks(after - rested) <= robot_manager._TELEPORT_TICK_CAP
        assert _landed(robot) == pytest.approx(TARGET)
        await env.release("reset")

    asyncio.run(asyncio.wait_for(_run(scenario, follows=True, args={"mobile.drive": "false"}), timeout=120.0))


def test_a_robot_held_in_place_with_turning_wheels_comes_to_rest_only_once_they_stop() -> None:
    import nav_msgs.msg

    from arena_runtime.env.robot_manager import robot_manager

    async def scenario(arena: typing.Any, body: typing.Any, env: typing.Any, robot: typing.Any) -> None:
        odom = body.create_publisher(nav_msgs.msg.Odometry, str(robot.namespace("odom")), 1)

        def report(speed: float) -> None:
            msg = nav_msgs.msg.Odometry()
            msg.twist.twist.linear.x = speed
            odom.publish(msg)

        rested = env.sim_time.to_seconds() + 2 * robot_manager._REST_TIME
        await _until(lambda: env.sim_time.to_seconds() > rested, 30.0, "TF history over the rest time")
        await env.hold("reset")
        await _until(lambda: report(0.8) or not robot._undriven(), 30.0, "the odometry of a driving robot")
        before = await _frozen(env, 0.2)
        resting = asyncio.ensure_future(robot.come_to_rest(_target()))
        await _until(lambda: report(0.8) or env.sim_time.to_seconds() > before + robot_manager._REST_TIME + 5 * DT, 30.0, "steps while the wheels turn")
        assert not resting.done()
        stopped = env.sim_time.to_seconds()
        report(0.0)
        await resting
        after = await _frozen(env, 0.2)
        assert after - before <= robot._rest_limit() + 2 * DT
        assert after - stopped >= min(robot_manager._REST_TIME, robot._rest_limit() - (stopped - before)) - 2 * DT
        await env.release("reset")

    asyncio.run(asyncio.wait_for(_run(scenario, follows=True), timeout=120.0))


@pytest.mark.parametrize("ends", [True, False])
def test_a_standing_robot_that_is_still_sent_a_speed_waits_for_the_last_command_to_be_zero(ends: bool) -> None:
    import geometry_msgs.msg

    from arena_runtime.env.robot_manager import robot_manager

    async def scenario(arena: typing.Any, body: typing.Any, env: typing.Any, robot: typing.Any) -> None:
        planner = body.create_publisher(geometry_msgs.msg.Twist, str(robot.namespace("cmd_vel")), 1)

        def send(speed: float) -> None:
            msg = geometry_msgs.msg.Twist()
            msg.linear.x = speed
            planner.publish(msg)

        rested = env.sim_time.to_seconds() + 2 * robot_manager._REST_TIME
        await _until(lambda: env.sim_time.to_seconds() > rested, 30.0, "TF history over the rest time")
        await env.hold("reset")
        before = await _frozen(env, 0.2)
        await _until(lambda: send(0.4) or not robot._undriven(), 30.0, "the command of a driving planner")
        resting = asyncio.ensure_future(robot.come_to_rest(_target()))
        while not resting.done():
            send(0.0 if ends and env.sim_time.to_seconds() > before + 1.0 else 0.4)
            await asyncio.sleep(0.005)
        waited = await _frozen(env, 0.2) - before
        assert robot._undriven() is ends
        if ends:
            assert 1.0 + robot_manager._REST_TIME - 2 * DT <= waited < robot._rest_limit() - 2 * DT
        else:
            assert waited == pytest.approx(robot._rest_limit(), abs=2 * DT)
        await env.release("reset")

    asyncio.run(asyncio.wait_for(_run(scenario, follows=True), timeout=120.0))


@pytest.mark.parametrize(("model", "rests"), [("go1", True), ("jackal", False)])
def test_only_a_robot_on_legs_may_sway_while_it_rests(model: str, rests: bool) -> None:
    import nav_msgs.msg

    from arena_runtime.env.robot_manager import robot_manager

    async def scenario(arena: typing.Any, body: typing.Any, env: typing.Any, robot: typing.Any) -> None:
        odom = body.create_publisher(nav_msgs.msg.Odometry, str(robot.namespace("odom")), 1)
        msg = nav_msgs.msg.Odometry()
        msg.twist.twist.linear.x = 0.3
        await env.hold("reset")
        body.drift = 0.2
        await env.step_tick()
        body.drift = 0.1 * DT
        before = await _frozen(env, 0.2)
        resting = asyncio.ensure_future(robot.come_to_rest(_target()))
        while not resting.done():
            odom.publish(msg)
            await asyncio.sleep(0.005)
        waited = await _frozen(env, 0.2) - before
        assert waited == pytest.approx(robot_manager._REST_TIME if rests else robot._rest_limit(), abs=3 * DT)
        await env.release("reset")

    asyncio.run(asyncio.wait_for(_run(scenario, follows=True, model=model), timeout=120.0))


def test_a_fleet_reset_lands_a_resting_robot_no_earlier_than_a_moving_one(fake_task_layer: typing.Any) -> None:
    from arena_rclpy_mixins.Time import Time

    from arena_runtime.env.robot_manager import robot_manager
    from arena_runtime.env.task_layer import ResetPlan, RobotReset
    from arena_runtime.shared import Pose, Position
    from arena_runtime.testing.env_host import episode_on_dummy, spawn_robot

    starts = {"resting": Pose(Position(3.0, 4.0)), "moving": Pose(Position(6.0, 4.0))}

    async def reset_robots(record: object) -> ResetPlan:
        del record
        return ResetPlan(robots={name: RobotReset(start_pose=pose) for name, pose in starts.items()})

    async def scenario() -> None:
        async with episode_on_dummy({"robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, rig):
            managers = {name: await spawn_robot(env, rig, "jackal", name, {"mobile.drive": "false"}) for name in starts}
            bodies = {name: _body_node(manager, follows=True) for name, manager in managers.items()}
            for body in bodies.values():
                rig.executor.add_node(body)
            try:
                for manager in managers.values():
                    await _until(lambda manager=manager: env.tf_buffer.can_transform("map", manager.base_frame, Time()), 30.0, "body TF")
                rested = env.sim_time.to_seconds() + 2 * robot_manager._REST_TIME
                await _until(lambda: env.sim_time.to_seconds() > rested, 30.0, "TF history over the rest time")
                landed: dict[str, float] = {}
                for name, manager in managers.items():
                    manager.watch(lambda _robot, name=name: landed.setdefault(name, env.sim_time.to_seconds()))
                bodies["moving"].drift = 0.01
                fake_task_layer.task.reset_robots = reset_robots
                episode = asyncio.ensure_future(env._run_episode())
                await _until(lambda: len(landed) == len(starts), 60.0, "both robots to land")
                assert abs(landed["moving"] - landed["resting"]) <= robot_manager._TELEPORT_TICK_CAP * DT + 1e-6
                fake_task_layer.task.finished = True
                await asyncio.wait_for(episode, 60.0)
            finally:
                for body in bodies.values():
                    rig.executor.remove_node(body)
                    body.destroy_node()

    asyncio.run(asyncio.wait_for(scenario(), timeout=180.0))
