"""Lockstep control plane end to end on the dummy sim."""

from __future__ import annotations

import asyncio
import functools
import typing

import pytest

from clocks import Clock, skew_wall_time
from conftest import DT, Rig

PERIOD = 0.1
HEARTBEAT = "arena_runtime_msgs/msg/LockstepHeartbeat"


async def _pulse(rig: Rig, stamp: float, until: typing.Callable[[], bool] | None = None, what: str = "") -> None:
    probe = rig.probe
    await rig.until(lambda: probe.beat.get_subscription_count() > 0, 30.0, "beat subscription")
    if until is None:
        probe.pulse(stamp)
        return

    def republish() -> bool:
        probe.pulse(stamp)
        return until()

    await rig.until(republish, 30.0, what)


async def _while_stalling(rig: Rig, clock: Clock, done: typing.Callable[[], bool]) -> None:
    """Move the runtime's wall clock on and wake its gate wait until `done`."""

    def woken() -> bool:
        rig.arena._lockstep.wake()
        return done()

    await clock.run_until(woken, 1.0)


async def _held_step(rig: Rig) -> None:
    from arena_runtime_msgs.srv import LifecycleHold, LifecycleStep

    probe = rig.probe

    # free-running dummy clock advances at wall rate
    t0 = probe.clock()
    await rig.until(lambda: probe.clock() > t0 + 0.1, 30.0, "free-running clock")

    # a step without a hold is refused at the service layer
    response = await probe.step.call_timeout(LifecycleStep.Request(seconds=PERIOD))
    assert response is not None and not response.success and response.advanced == 0.0
    assert "hold" in response.error_msg

    # a held step advances the quantized delta and the clock stays frozen around it
    caller = probe.get_fully_qualified_name()
    acquire = LifecycleHold.Request(action=LifecycleHold.Request.ACQUIRE, caller_id=caller, reason="test")
    release = LifecycleHold.Request(action=LifecycleHold.Request.RELEASE, caller_id=caller, reason="test")
    response = await probe.hold.call_timeout(acquire)
    assert response is not None and response.paused and response.hold_count == 1
    before = await rig.frozen(0.2)
    response = await probe.step.call_timeout(LifecycleStep.Request(seconds=0.061))
    assert response is not None and response.success
    assert response.advanced == pytest.approx(3 * DT)
    await rig.until(lambda: probe.clock() >= before + 3 * DT - 1e-6, 30.0, "stepped clock on the wire")
    assert (await rig.frozen(0.2)) == pytest.approx(before + 3 * DT, abs=1e-6)
    response = await probe.hold.call_timeout(release)
    assert response is not None and not response.paused and response.hold_count == 0
    t0 = probe.clock()
    await rig.until(lambda: probe.clock() > t0, 30.0, "clock after the release")


async def _gated_run(rig: Rig) -> None:
    from arena_runtime_msgs.msg import LockstepChannel

    probe = rig.probe

    # registration validates before mutating
    good = LockstepChannel(name="beat", topic=probe.beat_topic, type=HEARTBEAT, period_s=PERIOD, hard=True)
    response = await probe.register_channels([good])
    assert response.success, response.error_msg
    response = await probe.register_channels([LockstepChannel(name="bad", topic=probe.beat_topic, type=HEARTBEAT, period_s=0.0, hard=True)])
    assert not response.success and "period" in response.error_msg
    response = await probe.register_channels([LockstepChannel(name="bad", topic=probe.beat_topic, type="nope/msg/Nope", period_s=PERIOD, hard=True)])
    assert not response.success and "type" in response.error_msg
    await rig.until(lambda: probe.registered_callers() == ["probe"], 30.0, "registration status")
    assert [ch.name for ch in probe.status.registrations[0].channels] == ["beat"]

    # a gated run steps one window and freezes on the silent hard channel
    await probe.start_run()
    await rig.until(lambda: probe.stalled_on("beat"), 30.0, "first gate stall")
    tick = probe.status_tick()
    clock = await rig.frozen(0.3)
    assert clock == pytest.approx(tick, abs=1e-3)
    await rig.until(lambda: probe.paused is not None and probe.paused.data, 30.0, "paused state")

    # a registration arriving mid-stall republishes status with the stall still visible
    soft = LockstepChannel(name="peds", topic="/probe/peds", type=HEARTBEAT, period_s=PERIOD, hard=False)
    response = await probe.register_channels([soft], caller="probe2")
    assert response.success
    await rig.until(lambda: sorted(probe.registered_callers()) == ["probe", "probe2"], 30.0, "second registration")
    assert probe.stalled_on("beat")
    response = await probe.register_channels([], caller="probe2")
    assert response.success
    await rig.until(lambda: probe.registered_callers() == ["probe"], 30.0, "second deregistration")
    assert probe.stalled_on("beat")

    # the previous window's boundary sample does not cover this window
    await _pulse(rig, tick - PERIOD)
    assert (await rig.frozen(0.3)) == pytest.approx(clock, abs=1e-9)
    assert probe.stalled_on("beat")

    # a covering sample releases exactly one window
    await _pulse(rig, tick, lambda: probe.stalled_on("beat") and probe.status_tick() > tick + PERIOD / 2, "second gate stall")
    assert probe.status_tick() == pytest.approx(tick + PERIOD, abs=1e-6)
    assert (await rig.frozen(0.3)) == pytest.approx(tick + PERIOD, abs=1e-3)

    # deregistering the stalled channel unblocks the tick, with no gates the unpaced run steps at wall rate
    response = await probe.register_channels([])
    assert response.success
    await rig.until(lambda: probe.clock() > tick + 0.5, 30.0, "unblocked clock")
    await rig.until(lambda: probe.status is not None and probe.status.measured_rtf > 0.0, 30.0, "measured rtf")

    # stop returns promptly, frees the hold, and the clock runs at wall rate again
    await probe.stop_run()
    await rig.until(lambda: probe.status is not None and not probe.status.active, 30.0, "inactive status")
    await rig.until(lambda: probe.paused is not None and not probe.paused.data, 30.0, "unpaused state")
    t0 = probe.clock()
    await rig.until(lambda: probe.clock() > t0 + 0.1, 30.0, "free-running clock after the stop")


async def _paced_run(rig: Rig) -> None:
    """target_rtf bounds the free-stepping rate."""
    probe = rig.probe
    await probe.start_run(target_rtf=2.0)
    await rig.until(lambda: probe.status is not None and probe.status.active, 30.0, "active status")
    loop = asyncio.get_running_loop()
    sim0, wall0 = probe.clock(), loop.time()
    await rig.until(lambda: probe.clock() > sim0, 30.0, "paced clock advancing")
    await asyncio.sleep(1.0)
    assert (probe.clock() - sim0) / (loop.time() - wall0) < 2.6
    await probe.stop_run()


async def _ungated_run(rig: Rig) -> None:
    """An unpaced ungated run free-steps past wall rate."""
    probe = rig.probe
    await probe.start_run(ungated=True)
    await rig.until(lambda: probe.status is not None and probe.status.active, 30.0, "active status")
    await rig.until(lambda: probe.status is not None and probe.status.measured_rtf > 1.0, 30.0, "measured rtf above wall rate")
    await probe.stop_run()


async def _hold_freezes_a_running_run(rig: Rig) -> None:
    """A hold granted under an ungated run leaves the clock frozen until its release."""
    from arena_runtime_msgs.srv import LifecycleHold

    probe = rig.probe
    caller = probe.get_fully_qualified_name()
    acquire = LifecycleHold.Request(action=LifecycleHold.Request.ACQUIRE, caller_id=caller, reason="test")
    release = LifecycleHold.Request(action=LifecycleHold.Request.RELEASE, caller_id=caller, reason="test")
    await probe.start_run(ungated=True)
    await rig.until(lambda: probe.status is not None and probe.status.active, 30.0, "active status")
    for _ in range(20):
        t0 = probe.clock()
        await rig.until(lambda t0=t0: probe.clock() > t0, 30.0, "running clock")
        response = await probe.hold.call_timeout(acquire)
        assert response is not None and response.paused
        await rig.frozen(0.1)
        response = await probe.hold.call_timeout(release)
        assert response is not None
    await probe.stop_run()


async def _channel_dropped_after_its_last_beat(rig: Rig, clock: Clock) -> None:
    """A hard channel deregistered right after its last beat never stalls the run."""
    from arena_runtime_msgs.msg import LockstepChannel

    probe = rig.probe
    beat = LockstepChannel(name="beat", topic=probe.beat_topic, type=HEARTBEAT, period_s=PERIOD, hard=True)
    await probe.start_run()
    for _ in range(20):
        response = await probe.register_channels([beat])
        assert response.success, response.error_msg
        await _while_stalling(rig, clock, lambda: probe.stalled_on("beat"))
        tick = probe.status_tick()
        await rig.until(lambda: probe.beat.get_subscription_count() > 0, 30.0, "beat subscription")
        probe.pulse(tick)
        response = await probe.register_channels([])
        assert response.success, response.error_msg
        await rig.until(lambda tick=tick: probe.clock() > tick + 3 * PERIOD, 30.0, "clock past the dropped channel")
    await probe.stop_run()


async def _window_under_a_run(rig: Rig) -> None:
    """An unpause window opened under a gated run gets gated steps, never a free-running clock."""
    from arena_runtime_msgs.msg import LockstepChannel
    from arena_runtime_msgs.srv import LifecycleHold

    probe = rig.probe
    host = rig.arena._lifecycle._inner
    holder = "/arena/env_0/arena_env_node"
    beat = LockstepChannel(name="beat", topic=probe.beat_topic, type=HEARTBEAT, period_s=PERIOD, hard=True)
    own = LockstepChannel(name="own", topic="/probe/own", type=HEARTBEAT, period_s=PERIOD, hard=True)
    assert (await probe.register_channels([beat])).success
    assert (await probe.register_channels([own], caller="own", env=holder)).success
    await probe.start_run()
    await rig.until(lambda: probe.status is not None and probe.status.active and sorted(probe.status.waiting_on) == ["beat", "own"], 30.0, "stall on both channels")

    tick = probe.status_tick()
    await probe.set_window(holder, True)
    assert host.paused
    assert (await rig.frozen(0.5)) == pytest.approx(tick, abs=1e-3)
    await _pulse(rig, tick, lambda: probe.stalled_on("beat") and probe.status_tick() > tick + PERIOD / 2, "gated tick inside the window")
    assert host.paused

    caller = probe.get_fully_qualified_name()
    response = await probe.hold.call_timeout(LifecycleHold.Request(action=LifecycleHold.Request.ACQUIRE, caller_id=caller, reason="reset"))
    assert response is not None and response.paused
    rig.arena._lockstep.pause()
    tick = probe.status_tick()
    await _pulse(rig, tick, lambda: probe.stalled_on("beat") and probe.status_tick() > tick + PERIOD / 2, "gated tick inside the window under a foreign hold and a paused run")

    await probe.set_window(holder, False)
    assert host.paused
    tick = probe.status_tick()
    await _pulse(rig, tick)
    clock = await rig.frozen(0.5)
    assert clock == pytest.approx(tick, abs=1e-3)
    response = await probe.hold.call_timeout(LifecycleHold.Request(action=LifecycleHold.Request.RELEASE, caller_id=caller, reason="reset"))
    assert response is not None and response.paused
    rig.arena._lockstep.resume()
    await rig.until(lambda: probe.status_tick() > tick + PERIOD / 2 and sorted(probe.status.waiting_on) == ["beat", "own"], 30.0, "holder's channel back in the gate")

    await probe.set_window(holder, True)
    await probe.stop_run()
    await rig.until(lambda: not host.paused, 30.0, "window unpauses once the run stops")
    t0 = probe.clock()
    await rig.until(lambda: probe.clock() > t0, 30.0, "clock after the window")
    await probe.set_window(holder, False)


async def _advance(rig: Rig, seconds: float) -> typing.Any:
    from arena_runtime_msgs.srv import LockstepAdvance

    response = await rig.probe.advance.call_timeout(LockstepAdvance.Request(seconds=seconds))
    assert response is not None
    return response


async def _driven_run(rig: Rig) -> None:
    """A driven run advances only on requests, by whole steps, and answers once the gates cover the new time."""
    from arena_runtime_msgs.msg import LockstepChannel

    probe = rig.probe
    response = await _advance(rig, PERIOD)
    assert not response.success and "driven" in response.error_msg
    await probe.start_run()
    response = await _advance(rig, PERIOD)
    assert not response.success and "driven" in response.error_msg

    await probe.start_run(driven=True)
    await rig.until(lambda: probe.status is not None and probe.status.active and probe.status.driven, 30.0, "driven status")
    before = await rig.frozen(0.3)
    assert (await rig.frozen(1.0)) == pytest.approx(before, abs=1e-9)

    response = await _advance(rig, 0.061)
    assert response.success, response.error_msg
    assert response.advanced == pytest.approx(4 * DT)
    await rig.until(lambda: probe.clock() >= before + 4 * DT - 1e-6, 30.0, "advanced clock on the wire")
    assert (await rig.frozen(0.5)) == pytest.approx(before + 4 * DT, abs=1e-6)

    first, second = await asyncio.gather(_advance(rig, 2 * DT), _advance(rig, 3 * DT))
    assert first.success and second.success
    assert (first.advanced, second.advanced) == (pytest.approx(2 * DT), pytest.approx(3 * DT))
    assert (await rig.frozen(0.3)) == pytest.approx(before + 9 * DT, abs=1e-6)

    beat = LockstepChannel(name="beat", topic=probe.beat_topic, type=HEARTBEAT, period_s=PERIOD, hard=True)
    assert (await probe.register_channels([beat])).success
    await rig.until(lambda: [ch.name for reg in probe.status.registrations for ch in reg.channels] == ["beat"], 30.0, "beat registered")
    pending = asyncio.ensure_future(_advance(rig, PERIOD))
    await rig.until(lambda: probe.stalled_on("beat"), 30.0, "advance stalled on the silent channel")
    assert not pending.done()
    tick = probe.status_tick()
    await probe.start_run(driven=True)
    await asyncio.sleep(0.3)
    assert not pending.done() and probe.stalled_on("beat")
    await _pulse(rig, tick, pending.done, "advance released by the covering beat")
    assert pending.result().success and pending.result().advanced == pytest.approx(PERIOD)

    start = probe.status_tick()
    pending = asyncio.ensure_future(_advance(rig, 5 * PERIOD))
    await rig.until(lambda: probe.stalled_on("beat") and probe.status_tick() > start + PERIOD / 2, 30.0, "advance gated once at its end")
    tick = probe.status_tick()
    assert tick == pytest.approx(start + 5 * PERIOD, abs=1e-6)
    await _pulse(rig, tick, pending.done, "advance released by the beat covering its end")
    assert pending.result().success and pending.result().advanced == pytest.approx(5 * PERIOD)
    assert (await probe.register_channels([])).success

    await probe.stop_run()
    await rig.until(lambda: probe.status is not None and not probe.status.active, 30.0, "stopped run")


async def _driven_run_waits_out_holds_and_serves_windows(rig: Rig) -> None:
    """A foreign hold delays a pending advance, a window gets sim time with no request, a stop fails what is pending."""
    from arena_runtime_msgs.msg import LockstepChannel
    from arena_runtime_msgs.srv import LifecycleHold

    probe = rig.probe
    caller = probe.get_fully_qualified_name()
    holder = "/arena/env_0/arena_env_node"
    await probe.start_run(driven=True)
    await rig.until(lambda: probe.status is not None and probe.status.active and probe.status.driven, 30.0, "driven status")

    response = await probe.hold.call_timeout(LifecycleHold.Request(action=LifecycleHold.Request.ACQUIRE, caller_id=caller, reason="reset"))
    assert response is not None and response.paused
    before = await rig.frozen(0.3)
    pending = asyncio.ensure_future(_advance(rig, PERIOD))
    assert (await rig.frozen(1.0)) == pytest.approx(before, abs=1e-9)
    assert not pending.done()
    await probe.hold.call_timeout(LifecycleHold.Request(action=LifecycleHold.Request.RELEASE, caller_id=caller, reason="reset"))
    await rig.until(pending.done, 30.0, "advance after the hold's release")
    assert pending.result().success and pending.result().advanced == pytest.approx(PERIOD)

    t0 = await rig.frozen(0.3)
    await probe.set_window(holder, True)
    await rig.until(lambda: probe.clock() > t0 + 0.2, 30.0, "window gets sim time without a request")
    await probe.set_window(holder, False)
    t1 = await rig.frozen(0.5)
    assert (await rig.frozen(1.0)) == pytest.approx(t1, abs=1e-9)

    beat = LockstepChannel(name="beat", topic=probe.beat_topic, type=HEARTBEAT, period_s=PERIOD, hard=True)
    assert (await probe.register_channels([beat])).success
    pending = asyncio.ensure_future(_advance(rig, PERIOD))
    await rig.until(lambda: probe.stalled_on("beat"), 30.0, "advance stalled on the silent channel")
    await probe.stop_run()
    await rig.until(pending.done, 30.0, "pending advance answered on stop")
    assert not pending.result().success and "ended" in pending.result().error_msg
    assert (await probe.register_channels([])).success


async def _stall_logs_its_start_and_its_end(rig: Rig, clock: Clock) -> None:
    from arena_runtime_msgs.msg import LockstepChannel
    from rcl_interfaces.msg import Log

    probe = rig.probe
    lines: list[str] = []
    probe.create_subscription(Log, "/rosout", lambda msg: lines.append(msg.msg) if msg.msg.startswith("lockstep: stall") else None, 100)
    response = await probe.register_channels([LockstepChannel(name="beat", topic=probe.beat_topic, type=HEARTBEAT, period_s=PERIOD, hard=True)])
    assert response.success, response.error_msg
    await probe.start_run()
    await _while_stalling(rig, clock, lambda: len(lines) == 1)
    assert "beat (" in lines[0] and probe.beat_topic in lines[0]
    assert "nothing received since it registered" in lines[0]
    assert "no publisher in the ROS graph" not in lines[0]
    await asyncio.sleep(0.5)
    seen = probe.status
    clock.advance(11.0)
    rig.arena._lockstep.wake()
    await rig.until(lambda: probe.status is not seen, 30.0, "the status of the next warn period")
    assert len(lines) == 1

    tick = probe.status_tick()

    def released() -> bool:
        probe.pulse(tick)
        return probe.stalled_on("beat") and probe.status_tick() > tick + PERIOD / 2

    await _while_stalling(rig, clock, released)
    await _while_stalling(rig, clock, lambda: len(lines) == 3)
    assert f"stall at {tick:.3f}s over after" in lines[1] and "beat (" in lines[1]
    assert f"last stamp {tick:.3f}s received" in lines[2]

    await probe.stop_run()
    await rig.until(lambda: len(lines) == 4, 30.0, "the end of the stopped stall")
    assert "cancelled after" in lines[3]


def test_held_step(arena_rig) -> None:
    arena_rig(_held_step)


def test_gated_run(arena_rig) -> None:
    arena_rig(_gated_run)


def test_paced_run(arena_rig) -> None:
    arena_rig(_paced_run)


def test_ungated_run(arena_rig) -> None:
    arena_rig(_ungated_run)


def test_hold_freezes_a_running_run(arena_rig) -> None:
    arena_rig(_hold_freezes_a_running_run)


def test_channel_dropped_after_its_last_beat(arena_rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from arena_runtime.arena_runtime_node import ArenaRuntimeNode

    clock = Clock()
    skew_wall_time(monkeypatch, ArenaRuntimeNode, clock)
    arena_rig(functools.partial(_channel_dropped_after_its_last_beat, clock=clock))


def test_window_under_a_run(arena_rig) -> None:
    arena_rig(_window_under_a_run)


def test_driven_run(arena_rig) -> None:
    arena_rig(_driven_run)


def test_driven_run_waits_out_holds_and_serves_windows(arena_rig) -> None:
    arena_rig(_driven_run_waits_out_holds_and_serves_windows)


def test_stall_logs_its_start_and_its_end(arena_rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from arena_runtime.arena_runtime_node import ArenaRuntimeNode

    clock = Clock()
    skew_wall_time(monkeypatch, ArenaRuntimeNode, clock)
    arena_rig(functools.partial(_stall_logs_its_start_and_its_end, clock=clock))
