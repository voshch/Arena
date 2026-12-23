from __future__ import annotations

import asyncio
import re

import pytest

try:
    from judging_rig import FRAME, until
    from semantics_rig import Placer, on_running_env, start_episode
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

JUMP_S = 12.0
TF_CACHE_S = 10.0
TICK_S = 1.0 / 30.0
TIMEOUT = 60.0


def _unjudged(env: object) -> list[str]:
    return [reason for reason in env._episodes.current.integrity if reason.startswith("unjudged ")]


def test_a_tick_behind_the_sim_catches_up_to_its_oldest_sample_and_books_the_rest_unjudged(rclpy_context: object, fake_task_layer: object) -> None:
    import arena_runtime_msgs.srv
    import geometry_msgs.msg
    import rclpy.time
    import tf2_ros
    from arena_simulation_setup.shared.task import GoToPhase
    from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

    async def body(env: object, rig: object) -> None:
        placer = Placer(env, rig)
        episode = await start_episode(env)
        await placer.place("jackal", FRAME, 1.0, 1.0)
        manager = env.robots_manager.managers[FRAME]
        judged: list[float] = []
        rig.probe.create_subscription(geometry_msgs.msg.PoseStamped, str(manager.namespace("task_pose")), lambda msg: judged.append(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9), 1000)
        await until(lambda: env.count_subscribers(str(manager.namespace("task_pose"))) > 0, "the pose subscription")
        manager.runner.submit([GoToPhase(pose=Pose(Position(1000.0, 1000.0), Orientation.identity()), tolerance_radius=0.5, tolerance_angle=0.0, dispatch=False)])
        await until(lambda: len(judged) > 5, "the robot to be judged")
        placer.stop()
        step = rig.probe.create_client(arena_runtime_msgs.srv.LifecycleStep, "/arena/sim_lifecycle/step")
        broadcaster = tf2_ros.TransformBroadcaster(rig.probe)
        await env.hold("catch up")
        try:
            await asyncio.sleep(0.5)
            jumped_from = env.sim_time.to_seconds()
            ahead = geometry_msgs.msg.TransformStamped()
            ahead.header.stamp = rclpy.time.Time(nanoseconds=env.sim_time.to_nanoseconds() + round(JUMP_S * 1e9)).to_msg()
            ahead.header.frame_id = "map"
            ahead.child_frame_id = manager.frame("base_link").raw()
            ahead.transform.translation.x = 1.0
            ahead.transform.translation.y = 1.0
            ahead.transform.rotation.w = 1.0
            broadcaster.sendTransform(ahead)
            await until(lambda: manager.pose_stamped is not None and manager.pose_stamped[1].nanoseconds > env.sim_time.to_nanoseconds(), "the env to hold the transform ahead of the clock", TIMEOUT)
            assert not _unjudged(env)
            response = await env.await_ros(step.call_async(arena_runtime_msgs.srv.LifecycleStep.Request(seconds=JUMP_S)))
            assert response.success
            await until(lambda: env.sim_time.to_seconds() >= jumped_from + JUMP_S - TICK_S, "the clock to show the jump", TIMEOUT)
            await until(lambda: _unjudged(env), "the unjudged span to be booked", TIMEOUT)
            await until(lambda: any(t > jumped_from + JUMP_S - TICK_S for t in judged), "the catch-up to reach the clock", TIMEOUT)
        finally:
            await env.release("catch up")
        episode.cancel()
        await asyncio.gather(episode, return_exceptions=True)
        (reason,) = _unjudged(env)
        match = re.fullmatch(r"unjudged (?P<total>[0-9.]+) s in 1 gaps, largest (?P<largest>[0-9.]+) s", reason)
        assert match is not None, reason
        assert JUMP_S - TF_CACHE_S - 0.5 <= float(match["total"]) <= JUMP_S - TF_CACHE_S + 0.5
        assert not [t for t in judged if jumped_from + TICK_S < t < jumped_from + JUMP_S - TF_CACHE_S - 0.5]
        assert any(t > jumped_from + JUMP_S - TF_CACHE_S + 0.5 for t in judged)

    asyncio.run(on_running_env(body))
