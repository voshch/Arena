from __future__ import annotations

import asyncio
import itertools
import threading
import types
import typing

import pytest

from clocks import Clock

try:
    from judging_rig import FRAME, until
    from semantics_rig import Placer, on_running_env, start_episode
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

TIMEOUT = 60.0
_MARKERS = itertools.count(1)


async def _flush(env: typing.Any, stamps: list[int]) -> int:
    """Send a marker stamp on the judge topic and wait for it, so every stamp sent before it has arrived."""
    import arena_runtime_msgs.msg

    marker = next(_MARKERS)
    msg = arena_runtime_msgs.msg.LockstepHeartbeat()
    msg.header.stamp.nanosec = marker
    env._pub_judge.publish(msg)
    await until(lambda: marker in stamps, "the marker", TIMEOUT)
    return marker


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
        assert (channel.name, channel.topic, channel.hard) == (f"judge/env_{rig.env_id}", str(env.service_namespace("state", "judge")), True)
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


def test_a_covered_stamp_is_sent_again_only_while_the_lockstep_waits_for_it(rclpy_context: object, fake_task_layer: object, monkeypatch: pytest.MonkeyPatch) -> None:
    import arena_runtime.env.node
    import arena_runtime_msgs.msg

    clock = Clock()
    monkeypatch.setattr(arena_runtime.env.node, "time", clock)

    async def body(env: object, rig: object) -> None:
        stamps: list[int] = []
        rig.probe.create_subscription(arena_runtime_msgs.msg.LockstepHeartbeat, str(env.service_namespace("state", "judge")), lambda msg: stamps.append(msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec), 1000)
        episode = await start_episode(env)
        placer = Placer(env, rig)
        await placer.place("jackal", FRAME, 1.0, 1.0)
        await until(lambda: len(stamps) > 30, "judge stamps", TIMEOUT)
        env._tick_loop_task.cancel()
        await asyncio.gather(env._tick_loop_task, return_exceptions=True)
        covered = env.sim_time.to_nanoseconds() + 3600 * 10**9
        env._pulse_judge(covered)
        await until(lambda: covered in stamps, "the stamp", TIMEOUT)

        async def waits_on(waiting_on: list[str], paused: bool = False) -> None:
            env._cb_lockstep_status(arena_runtime_msgs.msg.LockstepStatus(active=True, waiting_on=waiting_on, paused=paused))
            env._judge_keepalive()
            await _flush(env, stamps)
            stamps.clear()

        async def assert_no_repeat(waiting_on: list[str], paused: bool = False) -> None:
            await waits_on(waiting_on, paused)
            for _ in range(5):
                env._judge_keepalive()
            marker = await _flush(env, stamps)
            assert stamps == [marker]

        async def assert_repeats() -> None:
            await waits_on([env._judge_channel])
            await until(lambda: len(stamps) >= 3, "the repeated stamps", TIMEOUT)
            assert set(stamps) == {covered}

        clock.advance(60.0)
        await assert_no_repeat([])
        await assert_no_repeat(["nav/jackal"])
        await assert_repeats()
        await assert_no_repeat([env._judge_channel], paused=True)
        async with env._reset_lock:
            await assert_no_repeat([env._judge_channel])
        await assert_repeats()
        await assert_no_repeat([])
        placer.stop()
        episode.cancel()
        await asyncio.gather(episode, return_exceptions=True)

    asyncio.run(on_running_env(body))


def test_only_the_env_whose_judge_the_lockstep_waits_for_repeats_its_stamp(rclpy_context: object, fake_task_layer: object, monkeypatch: pytest.MonkeyPatch) -> None:
    import arena_runtime.env.node
    import arena_runtime_msgs.msg
    import rclpy.parameter
    from arena_runtime.env.episode_node import EpisodeNode
    from arena_runtime.testing.env_host import register_as_ros_future, release_node
    from arena_runtime_msgs.srv import RegisterEnv

    clock = Clock()
    monkeypatch.setattr(arena_runtime.env.node, "time", clock)

    async def body(first: object, rig: object) -> None:
        register = rig.probe.create_client(RegisterEnv, "/arena/register_env")
        assert await asyncio.to_thread(register.wait_for_service, 10.0)
        slot = await asyncio.wrap_future(register_as_ros_future(register.call_async(RegisterEnv.Request(caller_id="/second_env", env_id=0xFFFF, ns=""))))
        assert slot.success, slot.error_msg
        values = {"env_id": int(slot.env_id), "world": "map_empty", "sim": "dummy", "human": "dummy", "acoustics": "none", "task.episode.auto_reset": False}
        second = EpisodeNode(namespace=f"/{slot.ns.strip('/')}", parameter_overrides=[rclpy.parameter.Parameter(name, value=value) for name, value in values.items()])
        rig.executor.add_node(second)
        try:
            await asyncio.wait_for(second.setup(), TIMEOUT)
            second.trigger_activate()
            envs = [first, second]
            stamps: dict[int, list[int]] = {0: [], 1: []}
            for index, env in enumerate(envs):
                rig.probe.create_subscription(arena_runtime_msgs.msg.LockstepHeartbeat, str(env.service_namespace("state", "judge")), lambda msg, index=index: stamps[index].append(msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec), 1000)
                env._tick_loop_task.cancel()
                await asyncio.gather(env._tick_loop_task, return_exceptions=True)
                env._judge_gated = True
                env._pulse_judge(env.sim_time.to_nanoseconds() + 3600 * 10**9)
            assert first._judge_channel != second._judge_channel
            await until(lambda: all(stamps.values()), "both stamps", TIMEOUT)
            clock.advance(60.0)
            for waited in (1, 0):
                other = 1 - waited
                for env in envs:
                    env._cb_lockstep_status(arena_runtime_msgs.msg.LockstepStatus(active=True, waiting_on=[envs[waited]._judge_channel]))
                for index, env in enumerate(envs):
                    env._judge_keepalive()
                    await _flush(env, stamps[index])
                for index, env in enumerate(envs):
                    env._judge_repeated_ns = 0
                    stamps[index].clear()
                for _ in range(5):
                    envs[other]._judge_keepalive()
                await until(lambda waited=waited: len(stamps[waited]) >= 3, "the repeated stamps", TIMEOUT)
                marker = await _flush(envs[other], stamps[other])
                assert stamps[other] == [marker]
                assert [bool(env._judge_repeated_ns) for env in envs] == [index == waited for index in range(2)]
        finally:
            await asyncio.wait_for(second.teardown(), TIMEOUT)
            rig.executor.remove_node(second)
            release_node(second)

    asyncio.run(on_running_env(body))
