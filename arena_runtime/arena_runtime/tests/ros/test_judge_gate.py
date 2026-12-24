from __future__ import annotations

import asyncio

import pytest

try:
    from judging_rig import FRAME, until
    from semantics_rig import Placer, on_running_env, start_episode
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

TIMEOUT = 60.0


def test_the_judge_holds_the_lockstep_from_a_placed_robot_until_the_env_leaves_and_stamps_the_sim_time_it_covered(rclpy_context: object, fake_task_layer: object) -> None:
    import arena_runtime_msgs.msg
    import rclpy.qos

    async def body(env: object, rig: object) -> None:
        caller = f"{env.get_fully_qualified_name()}/judge"
        status: list[arena_runtime_msgs.msg.LockstepStatus] = []
        latched = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE)
        rig.probe.create_subscription(arena_runtime_msgs.msg.LockstepStatus, "/arena/state/lockstep", status.append, latched)
        stamps: list[int] = []
        rig.probe.create_subscription(arena_runtime_msgs.msg.LockstepHeartbeat, str(env.service_namespace("state", "judge")), lambda msg: stamps.append(msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec), 1000)

        def judge_channels() -> list[arena_runtime_msgs.msg.LockstepChannel]:
            return [channel for registration in status[-1].registrations if registration.caller == caller for channel in registration.channels] if status else []

        await until(lambda: bool(status), "the lockstep status", TIMEOUT)
        episode = await start_episode(env)
        await asyncio.sleep(1.0)
        assert not judge_channels()
        placer = Placer(env, rig)
        await placer.place("jackal", FRAME, 1.0, 1.0)
        await until(lambda: bool(judge_channels()), "the judge channel to be registered", TIMEOUT)
        (registration,) = [r for r in status[-1].registrations if r.caller == caller]
        assert registration.env == str(env._namespace)
        (channel,) = registration.channels
        assert (channel.name, channel.topic, channel.hard) == ("judge", str(env.service_namespace("state", "judge")), True)
        assert channel.period_s == pytest.approx(1.0 / 30.0)
        first = len(stamps)
        await until(lambda: len(stamps) > first + 30, "judge stamps", TIMEOUT)
        assert stamps[first:] == sorted(stamps[first:])
        assert stamps[-1] > stamps[first]
        assert stamps[-1] <= env.sim_time.to_nanoseconds()
        placer.stop()
        episode.cancel()
        await asyncio.gather(episode, return_exceptions=True)
        assert judge_channels()
        await env.teardown()
        await until(lambda: not judge_channels(), "the leaving env to release the lockstep", TIMEOUT)

    asyncio.run(on_running_env(body))
