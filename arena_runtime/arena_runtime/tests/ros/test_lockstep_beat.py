"""arena_robots.LockstepBeat against the real scheduler: refcounting, grace keepalive, silence holds."""

from __future__ import annotations

import asyncio
import functools

import pytest

from conftest import Rig

PERIOD = 0.1
ROBOT_NS = "/arena/env_0/jackal"
RATE_WINDOW_S = 2.0
MAX_RATE = 1.2
GRACE_S = 2.0


class _Wall:
    """The beat's wall clock: it stands still until the test lets it run."""

    def __init__(self) -> None:
        from rclpy.clock import Clock

        self._real = Clock()
        self._stood = self._real.now().nanoseconds
        self._ahead: int | None = None

    def __call__(self):
        from rclpy.clock import ClockType
        from rclpy.time import Time

        ns = self._stood if self._ahead is None else self._real.now().nanoseconds + self._ahead
        return Time(nanoseconds=ns, clock_type=ClockType.SYSTEM_TIME)

    def run(self, skip: float) -> None:
        """Let the clock run on from where it stood plus `skip` seconds."""
        self._ahead = self._stood + round(skip * 1e9) - self._real.now().nanoseconds


def _robot_node(rig: Rig):
    import rclpy
    from arena_rclpy_mixins.Async import AsyncNode

    node = AsyncNode("robot", namespace=ROBOT_NS, parameter_overrides=[rclpy.Parameter("use_sim_time", value=True)])
    rig.add_node(node)
    return node


async def _refcount_and_grace(rig: Rig) -> None:
    from arena_rclpy_mixins.Time import Time
    from arena_robots.lockstep_beat import LockstepBeat

    probe = rig.probe
    node = _robot_node(rig)
    wall = _Wall()
    beat = LockstepBeat(node, "nav", grace_s=GRACE_S, sleep=asyncio.sleep, now=wall)
    await probe.start_run()

    # first acquire registers under the beat topic, owned by the env namespace
    await beat.acquire(PERIOD)
    await rig.until(lambda: probe.registered_callers() == [f"{ROBOT_NS}/lockstep/nav"], 30.0, "beat registration")
    reg = probe.status.registrations[0]
    assert reg.env == "/arena/env_0"
    assert [(ch.name, ch.period_s, ch.hard) for ch in reg.channels] == [("nav/jackal", pytest.approx(PERIOD), True)]

    # silent producer stalls the tick
    await rig.until(lambda: probe.stalled_on("nav/jackal"), 30.0, "stall on nav beat")
    tick = probe.status_tick()

    # pulses release one window each
    beat.pulse(stamp=Time.from_float(tick).to_msg())
    await rig.until(lambda: probe.stalled_on("nav/jackal") and probe.status_tick() > tick + PERIOD / 2, 30.0, "next window")
    assert probe.status_tick() == pytest.approx(tick + PERIOD, abs=1e-6)

    # after grace_s of silence the watchdog covers the sim forward and the run keeps moving
    tick = probe.status_tick()
    wall.run(GRACE_S)
    await rig.until(lambda: probe.clock() > tick + 1.0, 30.0, "keepalive-driven progress")

    # nested acquisition is refcounted: one registration, released only by the last release
    await beat.acquire(PERIOD)
    await asyncio.sleep(0.3)
    assert probe.registered_callers() == [f"{ROBOT_NS}/lockstep/nav"]
    await beat.release()
    await asyncio.sleep(0.3)
    assert probe.registered_callers() == [f"{ROBOT_NS}/lockstep/nav"]
    await beat.release()
    await rig.until(lambda: probe.registered_callers() == [], 30.0, "beat deregistration")
    await beat.release()
    assert probe.registered_callers() == []

    await probe.stop_run()


async def _silence_holds_without_grace(rig: Rig) -> None:
    from arena_robots.lockstep_beat import LockstepBeat

    probe = rig.probe
    node = _robot_node(rig)
    beat = LockstepBeat(node, "planner", grace_s=None, sleep=asyncio.sleep)
    await probe.start_run()
    await beat.acquire(PERIOD)
    await rig.until(lambda: probe.stalled_on("planner/jackal"), 30.0, "stall on planner beat")
    tick = probe.status_tick()
    clock = await rig.frozen(3.0)
    assert clock == pytest.approx(tick, abs=1e-3)
    assert probe.stalled_on("planner/jackal")

    # release deregisters and the stalled tick clears
    await beat.release()
    await rig.until(lambda: probe.clock() > tick + 1.0, 30.0, "run resumes after release")
    await probe.stop_run()


async def _keepalive_never_outpaces_wall_rate(rig: Rig, period: float) -> None:
    from arena_robots.lockstep_beat import LockstepBeat

    probe = rig.probe
    node = _robot_node(rig)
    wall = _Wall()
    beat = LockstepBeat(node, "nav", grace_s=GRACE_S, sleep=asyncio.sleep, now=wall)
    await probe.start_run()
    await beat.acquire(period)
    await rig.until(lambda: probe.stalled_on("nav/jackal"), 30.0, "stall on nav beat")
    tick = probe.status_tick()

    loop = asyncio.get_running_loop()
    began = loop.time()
    wall.run(GRACE_S)
    await rig.until(lambda: probe.clock() > tick, 30.0, "keepalive advancing the clock")
    await asyncio.sleep(RATE_WINDOW_S)
    rate = (probe.clock() - tick) / (loop.time() - began)
    slack = 2.0 * period / RATE_WINDOW_S
    assert rate < MAX_RATE + slack, f"keepalive paced the sim at {rate:.2f}x wall rate"
    await beat.release()
    await probe.stop_run()


async def _release_during_register(rig: Rig) -> None:
    """release racing the in-flight register call must leave nothing registered."""
    from arena_robots.lockstep_beat import LockstepBeat

    probe = rig.probe
    node = _robot_node(rig)
    beat = LockstepBeat(node, "nav", sleep=asyncio.sleep)
    await probe.start_run()
    acquire = asyncio.create_task(beat.acquire(PERIOD))
    await asyncio.sleep(0)
    await beat.release()
    await acquire
    await asyncio.sleep(0.5)
    assert probe.registered_callers() == []
    await probe.stop_run()


async def _release_after_node_destroyed(rig: Rig) -> None:
    """release on a destroyed node returns without deregistering."""
    from arena_robots.lockstep_beat import LockstepBeat

    probe = rig.probe
    node = _robot_node(rig)
    beat = LockstepBeat(node, "nav", sleep=asyncio.sleep)
    await probe.start_run()
    await beat.acquire(PERIOD)
    await rig.until(lambda: probe.registered_callers() == [f"{ROBOT_NS}/lockstep/nav"], 30.0, "beat registration")
    rig.executor.remove_node(node)
    node.destroy_node()
    await beat.release()
    assert probe.registered_callers() == [f"{ROBOT_NS}/lockstep/nav"]
    await probe.stop_run()


def test_refcount_and_grace(arena_rig) -> None:
    arena_rig(_refcount_and_grace)


def test_silence_holds_without_grace(arena_rig) -> None:
    arena_rig(_silence_holds_without_grace)


@pytest.mark.parametrize("period", [0.1, 0.25, 0.5])
def test_keepalive_never_outpaces_wall_rate(arena_rig, period: float) -> None:
    arena_rig(functools.partial(_keepalive_never_outpaces_wall_rate, period=period))


def test_release_during_register(arena_rig) -> None:
    arena_rig(_release_during_register)


def test_release_after_node_destroyed(arena_rig) -> None:
    arena_rig(_release_after_node_destroyed)
