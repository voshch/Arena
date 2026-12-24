from __future__ import annotations

import asyncio
import threading
import types
import typing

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


@pytest.mark.parametrize("between", ["the check and the use of the horizon", "the stamp and its publication"])
def test_a_pulse_in_the_middle_of_a_keepalive_neither_breaks_it_nor_is_followed_by_its_stamp(rclpy_context: object, fake_task_layer: object, between: str) -> None:
    import arena_runtime_msgs.msg

    def ns(msg: arena_runtime_msgs.msg.LockstepHeartbeat) -> int:
        return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec

    async def body(env: object, rig: object) -> None:
        stamps: list[int] = []
        rig.probe.create_subscription(arena_runtime_msgs.msg.LockstepHeartbeat, str(env.service_namespace("state", "judge")), lambda msg: stamps.append(ns(msg)), 1000)
        episode = await start_episode(env)
        placer = Placer(env, rig)
        await placer.place("jackal", FRAME, 1.0, 1.0)
        await until(lambda: len(stamps) > 30, "judge stamps", TIMEOUT)
        env._tick_loop_task.cancel()
        await asyncio.gather(env._tick_loop_task, return_exceptions=True)
        covered = env._judge_covered_ns
        pulses: list[threading.Thread] = []
        raised: list[BaseException] = []
        kept: list[int] = []

        def on_line(frame: types.FrameType, event: str, arg: typing.Any) -> typing.Any:
            if event == "exception":
                raised.append(arg[1])
            elif event == "return" and pulses and not kept and not raised:
                kept.append(ns(frame.f_locals["msg"]))
            elif event == "line" and not pulses and (env._judge_horizon_ns is not None if between.startswith("the check") else "msg" in frame.f_locals and ns(frame.f_locals["msg"]) > 0):
                pulses.append(threading.Thread(target=env._pulse_judge, args=(covered,)))
                pulses[0].start()
                pulses[0].join(0.2)
            return on_line

        keepalive = type(env)._judge_keepalive.__code__
        threading.settrace_all_threads(lambda frame, event, arg: on_line if frame.f_code is keepalive else None)
        try:
            await until(lambda: bool(kept or raised), "a keepalive with a pulse in the middle", TIMEOUT)
        finally:
            threading.settrace_all_threads(None)
        assert not raised
        pulses[0].join(TIMEOUT)
        await until(lambda: kept[0] in stamps and covered in stamps[stamps.index(kept[0]) :], "the pulse after the stamp of the keepalive it met", 5.0)
        placer.stop()
        episode.cancel()
        await asyncio.gather(episode, return_exceptions=True)

    asyncio.run(on_running_env(body))
