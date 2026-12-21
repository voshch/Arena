from __future__ import annotations

import asyncio

import pytest

try:
    import shapely
    from arena_simulation_setup.shared.conditions import EpisodeCondition
    from arena_simulation_setup.shared.judge import Sample
    from judging_rig import FRAME, Planners, judged_robot, reset_context, until
    from semantics_rig import Placer, on_running_env, start_episode
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

HALL = {"hall": shapely.Polygon([(10, 0), (10, 4), (14, 4), (14, 0)])}
OUTSIDE = (1.0, 1.0, 0.0)
TIMEOUT = 60.0


def _visit_hall() -> list[EpisodeCondition]:
    return [EpisodeCondition(op="eventually", p="robot in hall")]


async def _reset(manager: object, conditions: list[EpisodeCondition]) -> None:
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

    manager.begin_episode()
    manager.runner.submit([GoToPhase(pose=Pose(Position(12.0, 2.0), Orientation.identity()), tolerance_radius=0.5, tolerance_angle=0.0, hold_time=0.0)])
    manager.set_episode_conditions(conditions)
    await manager.reset(reset_context())


def test_a_tick_suspended_across_the_reset_leaves_the_new_conditions_unjudged() -> None:
    async def episode() -> None:
        async with judged_robot(serve=False) as rig:
            manager = rig.manager
            await _reset(manager, _visit_hall())
            stale = asyncio.ensure_future(manager.tick(Sample(t=1.0, robots={}), {}))
            await until(lambda: manager.runner.phases[0].dispatched, "the stale tick to enter the dispatch")
            await _reset(manager, _visit_hall())
            rig.serve()
            await stale
            await manager.tick(Sample(t=2.0, robots={FRAME: OUTSIDE}), HALL)
            manager.finish_episode()
            assert manager.runner.violated == ["e0"]

    asyncio.run(episode())


def test_no_robot_is_judged_while_the_reset_holds_its_lock(rclpy_context: object, fake_task_layer: object) -> None:
    import arena_runtime_msgs.srv
    import geometry_msgs.msg
    import tf2_ros
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position
    from diagnostic_msgs.msg import KeyValue

    async def body(env: object, rig: object) -> None:
        request = arena_runtime_msgs.srv.SpawnRobot.Request(model="jackal", name=FRAME, use_pose=False, immediate=True, args=[KeyValue(key="mobile.adapter", value="none")])
        response = await env._cb_spawn_robot(request, arena_runtime_msgs.srv.SpawnRobot.Response())
        assert response.success, response.error_msg
        manager = env.robots_manager.managers[FRAME]
        broadcaster = tf2_ros.TransformBroadcaster(rig.probe)

        def publish_pose() -> None:
            transform = geometry_msgs.msg.TransformStamped()
            transform.header.stamp = env.sim_time.to_msg()
            transform.header.frame_id = "map"
            transform.child_frame_id = manager.frame("base_link").raw()
            transform.transform.rotation.w = 1.0
            broadcaster.sendTransform(transform)

        timer = rig.probe.create_timer(0.05, publish_pose)
        await manager.reset(reset_context())
        manager.runner.submit([GoToPhase(pose=Pose(Position(1000.0, 1000.0), Orientation.identity()), tolerance_radius=0.5, tolerance_angle=0.0, dispatch=False)])
        manager.set_episode_conditions([EpisodeCondition(op="eventually", p="robot within 1000.0 of 0.0,0.0")])
        async with env._reset_lock:
            await asyncio.sleep(1.0)
            assert not manager.runner.scoped[0].monitor.decided
        await until(lambda: manager.runner.scoped[0].monitor.decided, "the robot to be judged once the lock is free")
        rig.probe.destroy_timer(timer)

    asyncio.run(on_running_env(body))


def test_an_episode_is_judged_on_no_tick_from_before_its_start(rclpy_context: object, fake_task_layer: object) -> None:
    import arena_runtime_msgs.srv
    import geometry_msgs.msg
    from arena_runtime_msgs.msg import EpisodeRecord
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

    def far(*, dispatch: bool) -> GoToPhase:
        return GoToPhase(pose=Pose(Position(1000.0, 1000.0), Orientation.identity()), tolerance_radius=0.5, tolerance_angle=0.0, dispatch=dispatch)

    async def body(env: object, rig: object) -> None:
        placer = Placer(env, rig)
        episode = await start_episode(env)
        await placer.place("jackal", FRAME, 1.0, 1.0)
        manager = env.robots_manager.managers[FRAME]
        manager.runner.submit([far(dispatch=True)])
        await until(lambda: manager.runner.phases[0].dispatched, "a tick to wait in the dispatch")
        await asyncio.sleep(0.5)
        response = await env._cb_reset_episode(arena_runtime_msgs.srv.ResetEpisode.Request(), arena_runtime_msgs.srv.ResetEpisode.Response())
        assert response.success
        await asyncio.wait_for(episode, TIMEOUT)
        await until(lambda: env._episodes.current.episode_id == 2 and env._episodes.current.outcome_state == EpisodeRecord.RUNNING, "the next episode to run", TIMEOUT)
        judged: list[float] = []
        rig.probe.create_subscription(geometry_msgs.msg.PoseStamped, str(manager.namespace("task_pose")), lambda msg: judged.append(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9), 100)
        await until(lambda: env.count_subscribers(str(manager.namespace("task_pose"))) > 0, "the pose subscription")
        manager.runner.submit([far(dispatch=False)])
        Planners(rig.probe, str(manager.namespace))
        await until(lambda: len(judged) > 5, "the robot to be judged")
        placer.stop()
        assert min(judged) >= env._episodes.current.start_time.to_seconds()

    asyncio.run(on_running_env(body))
