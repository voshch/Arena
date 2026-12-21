from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable

import pytest


@pytest.fixture(autouse=True)
def _ros_gate():
    pytest.importorskip("rclpy")
    pytest.importorskip("tf2_ros")
    pytest.importorskip("arena_people_msgs.msg")


def _base_at(frame: str, x: float, y: float, stamp_ms: int):
    from geometry_msgs.msg import TransformStamped

    t = TransformStamped()
    t.header.frame_id = "map"
    t.header.stamp.sec = stamp_ms // 1000
    t.header.stamp.nanosec = stamp_ms % 1000 * 1_000_000
    t.child_frame_id = frame
    t.transform.translation.x = x
    t.transform.translation.y = y
    t.transform.rotation.w = 1.0
    return t


def _robot(x: float, y: float, name: str = "rob"):
    from arena_robots.Robot import RobotIdentifier
    from arena_runtime.shared import Pose, Position, Robot

    return Robot(name=name, pose=Pose(Position(x=x, y=y)), model=RobotIdentifier.parse("jackal"), adapters={"mobile": "nav2"}, extra={})


def _jackal_radius() -> float:
    from arena_robots.Robot import RobotIdentifier
    from arena_runtime.shared import footprint_radius

    return footprint_radius(RobotIdentifier.parse("jackal").resolve_sync().caps, "jackal")


def _with_human(scenario: Callable[..., Awaitable[None]], backend: str = "noop", offset: tuple[float, float] = (0.0, 0.0), robots_visible: bool = True) -> None:
    import tf2_ros
    from arena_rclpy_mixins.Async import AsyncNode
    from arena_rclpy_mixins.ServiceNamespace import ServiceNamespace
    from arena_rclpy_mixins.shared import Namespace
    from arena_runtime.sim.dummy_simulator import DummySimulator
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.acoustics.noop import NoopAcousticsSimulator
    from arena_runtime.humans.noop import NoopHumanSimulator

    if backend == "arena":
        pytest.importorskip("arena_humansim_msgs.msg")
        from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator as Human

    else:
        Human = NoopHumanSimulator

    class _Node(ServiceNamespace, AsyncNode):
        pass

    suffix = f"t_{uuid.uuid4().hex[:8]}"
    ns = Namespace(f"/test/{suffix}")

    async def main() -> None:
        node = _Node(f"robot_tracking_{suffix}", namespace=str(ns))
        try:
            node.tf_buffer = tf2_ros.Buffer()
            realizer = Realizer(Realizer._Configuration(x=offset[0], y=offset[1], prefix=""))
            simulator = DummySimulator(node=node, namespace=ns, realizer=realizer)
            acoustics = NoopAcousticsSimulator(node=node, namespace=ns)
            human = Human(node=node, namespace=ns, simulator=simulator, realizer=realizer, acoustics=acoustics, robots_visible=robots_visible)
            await scenario(human, node.tf_buffer)
        finally:
            node.destroy_node()

    asyncio.run(main())


def test_spawned_robot_follows_its_base_frame(rclpy_context):
    async def scenario(human, tf_buffer) -> None:
        assert await human.spawn_robot((_robot(1.0, 2.0),)) == (True,)
        (tracked,) = human.tracked_robots()
        assert tracked.tf_frame is not None
        assert tracked.radius == pytest.approx(_jackal_radius())
        assert (tracked.pose.position.x, tracked.pose.position.y) == (1.0, 2.0)
        assert tracked.velocity == (0.0, 0.0)

        tf_buffer.set_transform(_base_at(tracked.tf_frame, 1.5, 2.0, 1000), "test")
        (tracked,) = human.tracked_robots()
        assert (tracked.pose.position.x, tracked.pose.position.y) == (1.5, 2.0)
        assert tracked.velocity == (0.0, 0.0)

        tf_buffer.set_transform(_base_at(tracked.tf_frame, 1.55, 1.98, 1050), "test")
        (tracked,) = human.tracked_robots()
        assert (tracked.pose.position.x, tracked.pose.position.y) == pytest.approx((1.55, 1.98))
        assert tracked.velocity == pytest.approx((1.0, -0.4))

        (tracked,) = human.tracked_robots()
        assert tracked.velocity == pytest.approx((1.0, -0.4))

    _with_human(scenario)


def test_a_sample_is_the_pose_at_its_time_whatever_tf_knows_by_then(rclpy_context):
    from arena_rclpy_mixins.Time import Time

    async def scenario(human, tf_buffer) -> None:
        await human.spawn_robot((_robot(0.0, 0.0),))
        tracked = human.tracked_robots()[0]
        for ms in (1000, 1050, 1100):
            tf_buffer.set_transform(_base_at(tracked.tf_frame, (ms - 1000) / 1000, 0.0, ms), "test")
        human.tracked_robots()

        at = [Time.from_nanoseconds(ms * 1_000_000) for ms in (1000, 1050, 1150)]
        assert [tracked.known_at(tf_buffer, t) for t in at] == [True, True, False]
        pose, velocity = tracked.sample(tf_buffer, at[0])
        assert (pose.position.x, velocity) == (0.0, (0.0, 0.0))
        pose, velocity = tracked.sample(tf_buffer, at[1])
        assert pose.position.x == pytest.approx(0.05)
        assert velocity == pytest.approx((1.0, 0.0))

    _with_human(scenario)


def test_moved_robot_rests_at_its_new_pose(rclpy_context):
    async def scenario(human, tf_buffer) -> None:
        robot = _robot(0.0, 0.0)
        await human.spawn_robot((robot,))
        frame = human.tracked_robots()[0].tf_frame
        tf_buffer.set_transform(_base_at(frame, 0.0, 0.0, 1000), "test")
        human.tracked_robots()
        tf_buffer.set_transform(_base_at(frame, 0.05, 0.0, 1050), "test")
        assert human.tracked_robots()[0].velocity == pytest.approx((1.0, 0.0))

        robot.pose.position.x = 7.0
        assert await human.move_robot((robot,)) == (True,)
        robot.pose.position.x = 99.0
        tracked = human._robots["rob"]
        assert tracked.pose.position.x == 7.0
        assert tracked.velocity == (0.0, 0.0)

        tf_buffer.set_transform(_base_at(frame, 7.0, 0.0, 1100), "test")
        (tracked,) = human.tracked_robots()
        assert tracked.pose.position.x == 7.0
        assert tracked.velocity == (0.0, 0.0)

        tf_buffer.set_transform(_base_at(frame, 7.05, 0.0, 1150), "test")
        assert human.tracked_robots()[0].velocity == pytest.approx((1.0, 0.0))

    _with_human(scenario)


def test_removed_robot_is_no_longer_tracked(rclpy_context):
    async def scenario(human, tf_buffer) -> None:
        del tf_buffer
        robot = _robot(0.0, 0.0)
        await human.spawn_robot((robot,))
        assert await human.remove_robot((robot,)) == (True,)
        assert human.tracked_robots() == []

    _with_human(scenario)


def test_arena_adapter_streams_robot_pose_and_velocity_in_the_engine_frame(rclpy_context):
    async def scenario(human, tf_buffer) -> None:
        import rclpy
        from arena_humansim_msgs.msg import AgentStates
        from arena_runtime.env.constants.rng import stable_int

        received: list[AgentStates] = []
        human.node.create_subscription(AgentStates, str(human.node.service_namespace("world_state")), received.append, 10)

        def published() -> AgentStates | None:
            for _ in range(10):
                rclpy.spin_once(human.node, timeout_sec=0.02)
            before = len(received)
            human._publish_world_state()
            for _ in range(50):
                rclpy.spin_once(human.node, timeout_sec=0.02)
                if len(received) > before:
                    return received[-1]
            return None

        robot = _robot(11.0, -3.0)
        await human.spawn_robot((robot,))
        frame = human._robots["rob"].tf_frame
        tf_buffer.set_transform(_base_at(frame, 11.0, -3.0, 1000), "test")
        published()
        tf_buffer.set_transform(_base_at(frame, 11.05, -3.02, 1050), "test")

        msg = published()
        assert msg is not None
        agent, alias = msg.agents
        assert agent.name == "rob"
        assert agent.agent_id == stable_int("rob") & 0x7FFFFFFF
        assert (agent.pose.x, agent.pose.y) == pytest.approx((1.05, 1.98))
        assert (agent.velocity.x, agent.velocity.y) == pytest.approx((1.0, -0.4))
        assert agent.radius == pytest.approx(_jackal_radius())
        assert alias.name == "robot_0"
        assert alias.agent_id == agent.agent_id
        assert (alias.pose, alias.velocity, alias.radius) == (agent.pose, agent.velocity, agent.radius)

        msg = published()
        assert msg is not None
        assert (msg.agents[0].velocity.x, msg.agents[0].velocity.y) == pytest.approx((1.0, -0.4))

        await human.remove_robot((robot,))
        assert published() is None

    _with_human(scenario, backend="arena", offset=(10.0, -5.0))


def test_arena_adapter_sends_the_poses_of_every_sim_step_when_steps_arrive_in_a_burst(rclpy_context):
    async def scenario(human, tf_buffer) -> None:
        import rclpy
        from arena_humansim_msgs.msg import AgentStates
        from arena_rclpy_mixins.Time import Time
        from rosgraph_msgs.msg import Clock

        await human.spawn_robot((_robot(0.0, 0.0),))
        tracked = human.tracked_robots()[0]
        steps = [1000 + 50 * i for i in range(8)]
        for ms in steps:
            tf_buffer.set_transform(_base_at(tracked.tf_frame, ms / 1000, 0.0, ms), "test")

        received: list[tuple[int, float]] = []
        human.node.create_subscription(
            AgentStates,
            str(human.node.service_namespace("world_state")),
            lambda msg: received.append((Time.from_msg(msg.header.stamp).to_nanoseconds() // 1_000_000, msg.agents[0].pose.x)),
            10,
        )
        publisher = human.node.create_publisher(Clock, "/clock", 10)
        poses = asyncio.create_task(human._world_state_loop())
        try:
            await asyncio.sleep(0)
            for _ in range(50):
                rclpy.spin_once(human.node, timeout_sec=0.02)
                if publisher.get_subscription_count() == human.node.count_subscribers("/clock") >= 2:
                    break
            for ms in steps:
                publisher.publish(Clock(clock=Time.from_nanoseconds(ms * 1_000_000).to_msg()))
            for _ in range(200):
                rclpy.spin_once(human.node, timeout_sec=0.01)
                await asyncio.sleep(0.001)
                if len(received) == len(steps):
                    break
        finally:
            poses.cancel()
            await asyncio.gather(poses, return_exceptions=True)
        assert received == [(ms, pytest.approx(ms / 1000)) for ms in steps]

    _with_human(scenario, backend="arena")


def test_arena_adapter_skips_an_index_alias_that_is_a_robot_name(rclpy_context):
    async def scenario(human, tf_buffer) -> None:
        del tf_buffer
        import rclpy
        from arena_humansim_msgs.msg import AgentStates
        from arena_runtime.env.constants.rng import stable_int

        received: list[AgentStates] = []
        human.node.create_subscription(AgentStates, str(human.node.service_namespace("world_state")), received.append, 10)
        await human.spawn_robot((_robot(0.0, 0.0, name="robot_1"), _robot(3.0, 0.0)))
        for _ in range(10):
            rclpy.spin_once(human.node, timeout_sec=0.02)
        received.clear()
        human._publish_world_state()
        for _ in range(50):
            rclpy.spin_once(human.node, timeout_sec=0.02)
            if received:
                break

        first, second = (stable_int(name) & 0x7FFFFFFF for name in ("robot_1", "rob"))
        assert [(a.name, a.agent_id) for a in received[-1].agents] == [("robot_1", first), ("rob", second), ("robot_0", first)]

    _with_human(scenario, backend="arena")


def _possess(human, name: str, x: float, y: float) -> None:
    from arena_people_msgs.msg import Pedestrian

    ped = Pedestrian(name=name)
    ped.pose.position.x = x
    ped.pose.position.y = y
    ped.pose.orientation.w = 1.0
    ped.twist.linear.x = 0.6
    accepted, _, _, _ = human._possession.merge([ped], known_names={name}, gate_open=True, now=human._now_s())
    assert [p.name for p in accepted] == [name]


def _world_state_after_publish(human):
    import rclpy
    from arena_humansim_msgs.msg import AgentStates

    received: list[AgentStates] = []
    subscription = human.node.create_subscription(AgentStates, str(human.node.service_namespace("world_state")), received.append, 10)
    for _ in range(10):
        rclpy.spin_once(human.node, timeout_sec=0.02)
    received.clear()
    human._publish_world_state()
    for _ in range(50):
        rclpy.spin_once(human.node, timeout_sec=0.02)
        if received:
            break
    human.node.destroy_subscription(subscription)
    return received[-1] if received else None


def test_arena_adapter_with_hidden_robots_streams_only_the_possessed_pedestrians(rclpy_context):
    async def scenario(human, tf_buffer) -> None:
        del tf_buffer
        await human.spawn_robot((_robot(11.0, -3.0), _robot(14.0, -3.0, name="rob_1")))
        assert [tracked.robot.name for tracked in human.tracked_robots()] == ["rob", "rob_1"]
        assert _world_state_after_publish(human) is None

        _possess(human, "ped_1", 12.0, -1.0)
        msg = _world_state_after_publish(human)
        assert msg is not None
        (agent,) = msg.agents
        assert agent.name == "ped_1"
        assert (agent.pose.x, agent.pose.y) == pytest.approx((2.0, 4.0))
        assert (agent.velocity.x, agent.radius) == pytest.approx((0.6, 0.35))

    _with_human(scenario, backend="arena", offset=(10.0, -5.0), robots_visible=False)


def test_arena_adapter_with_visible_robots_streams_robots_and_possessed_pedestrians(rclpy_context):
    async def scenario(human, tf_buffer) -> None:
        del tf_buffer
        await human.spawn_robot((_robot(11.0, -3.0),))
        _possess(human, "ped_1", 12.0, -1.0)
        msg = _world_state_after_publish(human)
        assert msg is not None
        assert [agent.name for agent in msg.agents] == ["rob", "robot_0", "ped_1"]
        assert [agent.radius for agent in msg.agents] == pytest.approx([_jackal_radius(), _jackal_radius(), 0.35])

    _with_human(scenario, backend="arena", offset=(10.0, -5.0))


def test_engine_binds_the_index_alias_to_the_robot(rclpy_context):
    pytest.importorskip("arena_humansim.core.agent_manager")

    async def scenario(human, tf_buffer) -> None:
        del tf_buffer
        from arena_humansim.core.agent_manager import AgentManager
        from arena_humansim.params import MODE_SUBSYSTEM
        from arena_humansim.core.pool import KIND_ROBOT
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.parameter import Parameter
        from arena_runtime.env.constants.rng import stable_int

        engine = AgentManager(
            namespace=human.node.get_fully_qualified_name(),
            parameter_overrides=[Parameter("mode", value=MODE_SUBSYSTEM), Parameter("publish_markers", value=0)],
        )
        executor = SingleThreadedExecutor()
        executor.add_node(human.node)
        executor.add_node(engine)

        def feed_robots() -> None:
            for _ in range(200):
                human._publish_world_state()
                executor.spin_once(timeout_sec=0.02)
                if engine._world_states:
                    engine.tick()
                    return
            raise AssertionError("engine never received world_state")

        try:
            await human.spawn_robot((_robot(1.0, 2.0), _robot(4.0, 2.0, name="rob_1")))
            feed_robots()
            feed_robots()
            first, second = (engine._external_entities[stable_int(name) & 0x7FFFFFFF].agent_id for name in ("rob", "rob_1"))
            assert first != second
            assert engine._lookup_agent_name("rob", KIND_ROBOT) == first
            assert engine._lookup_agent_name("robot_0", KIND_ROBOT) == first
            assert engine._lookup_agent_name("rob_1", KIND_ROBOT) == second
            assert engine._lookup_agent_name("robot_1", KIND_ROBOT) == second
            pool = engine._pool
            assert sorted(int(aid) for aid, kind in zip(pool.agent_ids[: pool.n], pool.kind[: pool.n], strict=True) if int(kind) == KIND_ROBOT) == sorted((first, second))
            assert (engine._agents[first].state.pose.x, engine._agents[second].state.pose.x) == pytest.approx((1.0, 4.0))
        finally:
            executor.shutdown()
            engine.destroy_node()

    _with_human(scenario, backend="arena")


def test_pedestrian_spawned_after_the_robot_gets_its_own_engine_agent(rclpy_context):
    pytest.importorskip("arena_humansim.core.agent_manager")

    async def scenario(human, tf_buffer) -> None:
        del tf_buffer
        from arena_humansim.core.agent_manager import AgentManager
        from arena_humansim.params import MODE_SUBSYSTEM
        from arena_humansim.core.pool import KIND_ROBOT
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.parameter import Parameter
        from arena_runtime.env.constants.rng import stable_int
        from arena_runtime.shared import Pose, Position

        engine = AgentManager(
            namespace=human.node.get_fully_qualified_name(),
            parameter_overrides=[Parameter("mode", value=MODE_SUBSYSTEM), Parameter("publish_markers", value=0)],
        )
        executor = SingleThreadedExecutor()
        executor.add_node(human.node)
        executor.add_node(engine)

        def feed_robot() -> None:
            for _ in range(200):
                human._publish_world_state()
                executor.spin_once(timeout_sec=0.02)
                if engine._world_states:
                    engine.tick()
                    return
            raise AssertionError("engine never received world_state")

        try:
            await human.spawn_robot((_robot(1.0, 2.0),))
            feed_robot()
            robot_id = engine._external_entities[stable_int("rob") & 0x7FFFFFFF].agent_id

            for _ in range(200):
                if human._spawn_client.client.service_is_ready():
                    break
                executor.spin_once(timeout_sec=0.02)
            ped = human._runtime_obstacle(name="ped", pose=Pose(Position(x=20.0, y=20.0)))
            spawn = asyncio.ensure_future(human._spawn_dynamic_obstacles_impl([ped]))
            for _ in range(500):
                if spawn.done():
                    break
                executor.spin_once(timeout_sec=0.02)
                await asyncio.sleep(0)
            assert spawn.result() == [ped]

            feed_robot()
            (ped_id,) = human._bridge_agent_ids
            assert human._agent_names == {ped_id: ped.sim_path}
            assert ped_id != robot_id
            pedestrian = engine._agents[ped_id].state
            assert (pedestrian.pose.x, pedestrian.pose.y) == pytest.approx((20.0, 20.0), abs=0.2)
            robot = engine._agents[robot_id].state
            assert robot.kind == KIND_ROBOT
            assert (robot.pose.x, robot.pose.y) == pytest.approx((1.0, 2.0))
        finally:
            executor.shutdown()
            engine.destroy_node()

    _with_human(scenario, backend="arena")


def test_a_judged_pose_between_two_samples_is_interpolated_but_never_inside_a_jump(rclpy_context):
    from judging_rig import judged_robot

    async def scenario() -> None:
        async with judged_robot(serve=False) as rig:
            manager = rig.manager
            for y, ms in ((0.0, 1000), (0.01, 1020), (17.0, 1040), (17.0, 1060)):
                manager.node.tf_buffer.set_transform(_base_at(manager.frame("base_link").raw(), 3.0, y, ms), "test")
            judged = [manager.pose_at(round(ms * 1_000_000)).position.y for ms in (1010, 1025, 1039, 1040, 1050, 1060, 1070)]
            assert judged == pytest.approx([0.005, 0.005, 0.005, 17.0, 17.0, 17.0, 17.0])

    asyncio.run(scenario())
