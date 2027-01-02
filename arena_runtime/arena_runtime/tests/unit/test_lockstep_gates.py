"""Gate ledger and registry semantics, including replays of the defects found live on gz."""

from __future__ import annotations

import math
import random

import pytest

from arena_runtime.lockstep_gates import (
    ChannelRegistry,
    ChannelSpec,
    GateLedger,
    Pacer,
    describe_silence,
    env_match,
    parse_channel_entry,
    step_slice,
)

DT = 1.0 / 60.0
HEARTBEAT = "arena_runtime_msgs/msg/LockstepHeartbeat"


def _spec(name: str, period: float, *, hard: bool = True, topic: str | None = None) -> ChannelSpec:
    return ChannelSpec(name=name, topic_template=topic or f"/{name}", type_name=HEARTBEAT, period_s=period, hard=hard)


def _desired(*specs: ChannelSpec) -> dict[str, tuple[ChannelSpec, str]]:
    return {s.topic_template: (s, s.name) for s in specs}


def _tick(ledger: GateLedger) -> list:
    """One scheduler iteration up to the gate: step to the earliest due channel and return the hard due set."""
    ledger.advance(ledger.next_delta())
    return [ch for ch in ledger.due() if ch.hard]


# spec parsing


def test_parse_entry_roles() -> None:
    hard = parse_channel_entry("engine|/arena/{env}/agent_states|std_msgs/msg/Header|0.05|hard")
    soft = parse_channel_entry("peds|/arena/{env}/arena_peds|std_msgs/msg/Header|0.05|soft")
    assert hard.hard and not soft.hard
    assert hard.topic_template == "/arena/{env}/agent_states"
    assert hard.period_s == pytest.approx(0.05)


@pytest.mark.parametrize(
    "entry",
    [
        "too|few|fields",
        "x|/t|std_msgs/msg/Header|0.1|medium",
        "x|/t|std_msgs/msg/Header|fast|hard",
        "x|/t|std_msgs/msg/Header|0|hard",
        "x|/t|std_msgs/msg/Header|-1|soft",
        "x|/t|std_msgs/msg/Header|inf|hard",
        "x|/t|std_msgs/msg/Header|nan|hard",
    ],
)
def test_parse_entry_rejects(entry: str) -> None:
    with pytest.raises(ValueError):
        parse_channel_entry(entry)


@pytest.mark.parametrize("period", [0.0, math.inf, math.nan])
def test_spec_rejects_a_nonpositive_or_nonfinite_period(period: float) -> None:
    with pytest.raises(ValueError):
        ChannelSpec(name="x", topic_template="/x", type_name=HEARTBEAT, period_s=period, hard=True)


def test_step_slice() -> None:
    assert step_slice(0.0, DT) == 1.0
    assert step_slice(1.0, DT) == pytest.approx(0.05)
    assert step_slice(0.1, DT) == pytest.approx(DT)
    assert step_slice(100.0, DT) == 1.0


def test_env_match_is_slash_prefix_containment() -> None:
    assert env_match("/arena/env_0", "/arena/env_0/arena_env_node")
    assert env_match("/arena/env_0/arena_env_node", "/arena/env_0")
    assert env_match("arena/env_0", "/arena/env_0/")
    assert not env_match("/arena/env_1", "/arena/env_10")
    # a basename never matches the fqn the scheduler drops by (live seam bug, 2026-08-11)
    assert not env_match("env_0", "/arena/env_0/arena_env_node")


# registry


def test_registry_replace_and_clear() -> None:
    reg = ChannelRegistry()
    reg.register("a", "/arena/env_0", [_spec("x", 0.1)])
    reg.register("a", "/arena/env_0", [_spec("y", 0.1)])
    assert list(reg.desired([])) == ["/y"]
    reg.register("a", "/arena/env_0", [])
    assert reg.desired([]) == {}
    assert reg.version == 3


def test_registry_rejects_empty_caller() -> None:
    reg = ChannelRegistry()
    with pytest.raises(ValueError):
        reg.register("", "", [_spec("x", 0.1)])
    assert reg.version == 0


def test_registry_global_expands_per_env_and_concrete_is_verbatim() -> None:
    reg = ChannelRegistry()
    reg.register("launch", "", [_spec("engine", 0.05, topic="/arena/{env}/agent_states")])
    reg.register("/arena/env_1/arena_env_node", "/arena/env_1", [_spec("roster", 0.15, topic="/arena/env_1/roster")])
    desired = reg.desired([0, 2])
    assert set(desired) == {"/arena/env_0/agent_states", "/arena/env_2/agent_states", "/arena/env_1/roster"}
    assert desired["/arena/env_0/agent_states"][1] == "engine/env_0"
    assert desired["/arena/env_1/roster"][1] == "roster"


def test_registry_first_registrant_wins_per_topic() -> None:
    reg = ChannelRegistry()
    first = _spec("cli_peds", 0.15, topic="/arena/env_0/arena_peds")
    second = _spec("peds", 0.0999, hard=False, topic="/arena/env_0/arena_peds")
    reg.register("cli", "", [first])
    reg.register("/arena/env_0/arena_env_node", "/arena/env_0", [second])
    assert reg.desired([0])["/arena/env_0/arena_peds"] == (first, "cli_peds")


def test_registry_drop_env_by_fqn_containment() -> None:
    reg = ChannelRegistry()
    reg.register("/arena/env_0/arena_env_node", "/arena/env_0", [_spec("engine", 0.05)])
    reg.register("/arena/env_0/jackal/lockstep/nav", "/arena/env_0/arena_env_node", [_spec("nav", 0.05)])
    reg.register("/arena/env_1/arena_env_node", "/arena/env_1", [_spec("other", 0.05)])
    reg.register("launch", "", [_spec("global", 0.05)])
    version = reg.version
    assert set(reg.drop_env("/arena/env_0/arena_env_node")) == {
        "/arena/env_0/arena_env_node",
        "/arena/env_0/jackal/lockstep/nav",
    }
    assert reg.version == version + 1
    assert set(reg.desired([1])) == {"/other", "/global"}
    assert reg.drop_env("/arena/env_7") == []
    assert reg.version == version + 1


def test_registry_drop_callers_under_a_robot_namespace() -> None:
    reg = ChannelRegistry()
    reg.register("/arena/env_0/arena_env_node/dingo/lockstep/nav", "/arena/env_0/arena_env_node", [_spec("nav/dingo", 0.05)])
    reg.register("/arena/env_0/arena_env_node/dingo/lockstep/reach", "/arena/env_0/arena_env_node", [_spec("reach/dingo", 0.05)])
    reg.register("/arena/env_0/arena_env_node/dingo_2/lockstep/nav", "/arena/env_0/arena_env_node", [_spec("nav/dingo_2", 0.05)])
    reg.register("/arena/env_0/arena_env_node", "/arena/env_0", [_spec("engine", 0.05)])
    version = reg.version
    assert set(reg.drop_callers("/arena/env_0/arena_env_node/dingo/")) == {
        "/arena/env_0/arena_env_node/dingo/lockstep/nav",
        "/arena/env_0/arena_env_node/dingo/lockstep/reach",
    }
    assert reg.version == version + 1
    assert set(reg.desired([0])) == {"/nav/dingo_2", "/engine"}
    assert reg.drop_callers("/arena/env_0/arena_env_node/absent") == []
    assert reg.version == version + 1
    with pytest.raises(ValueError, match="nonempty"):
        reg.drop_callers("/")


def test_registry_skips_the_registrations_of_skipped_envs() -> None:
    reg = ChannelRegistry()
    reg.register("/arena/env_0/arena_env_node", "/arena/env_0", [_spec("engine", 0.05)])
    reg.register("/arena/env_0/jackal/lockstep/nav", "/arena/env_0/arena_env_node", [_spec("nav", 0.05)])
    reg.register("/arena/env_1/arena_env_node", "/arena/env_1", [_spec("other", 0.05)])
    reg.register("launch", "", [_spec("global", 0.05), _spec("agents", 0.05, topic="/arena/{env}/agent_states")])
    version = reg.version
    assert set(reg.desired([1], skip=["/arena/env_0/arena_env_node"])) == {"/other", "/global", "/arena/env_1/agent_states"}
    assert set(reg.desired([0, 1])) == {"/engine", "/nav", "/other", "/global", "/arena/env_0/agent_states", "/arena/env_1/agent_states"}
    assert reg.version == version


# ledger


def test_refresh_adds_removes_and_keeps_state() -> None:
    ledger = GateLedger(dt=DT, base=10.0)
    a = _spec("a", 0.1)
    fast = _spec("fast", DT / 4)
    removed, added = ledger.refresh(_desired(a, fast))
    assert removed == [] and {ch.name for ch in added} == {"a", "fast"}
    assert ledger.channels["/fast"].period == pytest.approx(DT)
    assert ledger.channels["/a"].next_due == pytest.approx(0.1)

    ledger.observe(ledger.channels["/a"], 10.3)
    renamed = ChannelSpec(name="a2", topic_template="/a", type_name=HEARTBEAT, period_s=0.1, hard=True)
    removed, added = ledger.refresh({"/a": (renamed, "a2")})
    assert {ch.name for ch in removed} == {"a", "fast"}
    assert [ch.name for ch in added] == ["a2"]
    assert ledger.channels["/a"].latest_stamp is None

    removed, added = ledger.refresh({"/a": (renamed, "a2")})
    assert removed == [] and added == []


def test_next_delta_floors_to_one_step() -> None:
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("a", 0.1)))
    assert ledger.next_delta() == pytest.approx(0.1)
    ledger.advance(0.1)
    assert ledger.next_delta() == pytest.approx(DT)


def test_well_behaved_producer_never_waits() -> None:
    ledger = GateLedger(dt=DT, base=100.0)
    ledger.refresh(_desired(_spec("beat", 0.1)))
    (beat,) = ledger.channels.values()
    for k in range(1, 50):
        hard_due = _tick(ledger)
        assert hard_due == [beat]
        assert ledger.waiting(hard_due) == [beat]
        ledger.observe(beat, 100.0 + k * 0.1)
        assert ledger.waiting(hard_due) == []
        ledger.complete(hard_due)
    assert ledger.now == pytest.approx(4.9)


@pytest.mark.parametrize(("period_frames", "passes"), [(2, True), (1, False)])
def test_a_roster_rendered_one_engine_frame_behind_needs_a_two_frame_period(period_frames: int, passes: bool) -> None:
    engine_dt = 0.05
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("engine", engine_dt), _spec("peds", period_frames * engine_dt)))
    engine, peds = ledger.channels["/engine"], ledger.channels["/peds"]
    for _ in range(40):
        hard_due = _tick(ledger)
        ledger.observe(engine, ledger.now)
        ledger.observe(peds, ledger.now - engine_dt)
        if ledger.waiting(hard_due):
            assert not passes
            return
        ledger.complete(hard_due)
    assert passes
    assert ledger.now == pytest.approx(40 * engine_dt)


def test_coverage_predicate_is_clock_relative() -> None:
    """A stamp covers the tick the ledger stands on when it is less than one period old.
    The window grid picks step sizes only and must not enter the predicate."""
    ledger = GateLedger(dt=DT, base=100.0)
    ledger.refresh(_desired(_spec("engine", 0.1)))
    (engine,) = ledger.channels.values()
    assert not ledger.covers(engine)
    ledger.advance(0.1)
    ledger.observe(engine, 100.0)
    assert not ledger.covers(engine)
    ledger.observe(engine, 100.001)
    assert ledger.covers(engine)
    ledger.observe(engine, 100.07)
    assert ledger.covers(engine)
    # the same stamp against any window boundary, and stale once the clock moves on
    engine.next_due = 1234.0
    assert ledger.covers(engine)
    engine.next_due = 0.0
    assert ledger.covers(engine)
    ledger.advance(0.1)
    assert not ledger.covers(engine)


def _elapsed_producer(gate_period: float, producer_interval: float, ticks: int) -> int:
    """Producer that publishes stamp=clock whenever >= interval of sim time elapsed since
    its last publish, driven by a scheduler that only advances the clock to window ends.
    Returns how many windows cleared before the first stall."""
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("roster", gate_period)))
    (roster,) = ledger.channels.values()
    last_pub = 0.0
    cleared = 0
    for _ in range(ticks):
        hard_due = _tick(ledger)
        if ledger.now - last_pub >= producer_interval:
            last_pub = ledger.now
            ledger.observe(roster, ledger.now)
        if ledger.waiting(hard_due):
            return cleared
        ledger.complete(hard_due)
        cleared += 1
    return cleared


def test_gate_period_must_exceed_elapsed_based_producer_interval() -> None:
    """hunav publishes on elapsed sim time (0.1 s), so a 0.0999 gate freezes the clock
    just short of its next publish. The CLI preset and the adapter register 0.15."""
    assert _elapsed_producer(gate_period=0.15, producer_interval=0.1, ticks=200) == 200
    assert _elapsed_producer(gate_period=0.0999, producer_interval=0.1, ticks=200) < 200


ENGINE_PERIOD = 0.05
ENGINE_BASE = 100.0
NS = 1_000_000_000


def _engine_replay(physics_dt: float, phase: float, windows: int) -> tuple[float, int]:
    """Scheduler and clock-driven engine in lockstep: the scheduler steps in whole
    physics steps (gz rounds the request), the clock moves by whole nanosecond steps as gz truncates them,
    the engine ticks up to the grid point the clock has covered since its epoch and
    stamps that tick's start. Returns the sim time reached and the engine's tick count."""
    period_ns = int(ENGINE_PERIOD * NS)
    epoch_ns = int(ENGINE_BASE * NS) - int(phase * NS)
    ledger = GateLedger(dt=physics_dt, base=ENGINE_BASE)
    ledger.refresh(_desired(_spec("engine", ENGINE_PERIOD)))
    (engine,) = ledger.channels.values()
    ticks = 0
    clock_ns = int(ENGINE_BASE * NS)
    for _ in range(windows):
        before = ledger.now
        steps = max(1, round(ledger.next_delta() / physics_dt))
        ledger.advance(steps * physics_dt)
        clock_ns += steps * int(physics_dt * NS)
        ledger.sync_clock(clock_ns / NS)
        assert ledger.now > before, "the scheduler must always advance the clock"
        hard_due = [ch for ch in ledger.due() if ch.hard]
        covered = (clock_ns - epoch_ns) // period_ns + 1
        assert covered >= ticks, "the clock never owes fewer ticks than the engine ran"
        if covered > ticks:
            ticks = covered
            ledger.observe(engine, (epoch_ns + (ticks - 1) * period_ns) / NS)
        assert ledger.waiting(hard_due) == [], f"gate wedged at {ledger.now:.4f} with {ticks} ticks"
        ledger.complete(hard_due)
    return ledger.now, ticks


@pytest.mark.parametrize("physics_dt", [0.0333, 0.03333333333, 1.0 / 30.0, 0.01, 0.004, 0.001])
@pytest.mark.parametrize("phase", [i * ENGINE_PERIOD / 8 for i in range(8)])
def test_engine_gate_never_wedges_across_phases_and_step_sizes(physics_dt: float, phase: float) -> None:
    """The engine epoch lands anywhere in its period relative to the run, and a step
    can advance less than that period. Neither may freeze the clock (live 2026-09-03)."""
    windows = 60
    now, ticks = _engine_replay(physics_dt, phase, windows)
    assert now >= windows * physics_dt
    assert ticks == pytest.approx(now / ENGINE_PERIOD, abs=2)


def test_gate_holds_while_the_engine_lags() -> None:
    """Coverage is honest under lag: a stamp a full period stale never clears the tick."""
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("engine", ENGINE_PERIOD)))
    (engine,) = ledger.channels.values()
    for k in range(1, 20):
        hard_due = _tick(ledger)
        assert ledger.now == pytest.approx(k * ENGINE_PERIOD)
        ledger.observe(engine, (k - 1) * ENGINE_PERIOD)
        assert ledger.waiting(hard_due) == [engine]
        ledger.observe(engine, k * ENGINE_PERIOD)
        assert ledger.waiting(hard_due) == []
        ledger.complete(hard_due)


def test_rebase_after_external_advance() -> None:
    ledger = GateLedger(dt=DT, base=5.0)
    ledger.refresh(_desired(_spec("a", 0.1), _spec("b", 0.25)))
    ledger.complete(_tick(ledger))
    assert ledger.now == pytest.approx(0.1)
    # jitter within half a step either way is not drift
    assert ledger.rebase(5.1 + DT / 4) == 0.0
    assert ledger.rebase(5.1 - DT / 4) == 0.0
    assert ledger.now == pytest.approx(0.1)
    # an unpause window ran the sim 2 s: every window restarts from the new now
    drift = ledger.rebase(7.1)
    assert drift == pytest.approx(2.0)
    assert ledger.now == pytest.approx(2.1)
    assert ledger.tick == pytest.approx(7.1)
    assert ledger.channels["/a"].next_due == pytest.approx(2.2)
    assert ledger.channels["/b"].next_due == pytest.approx(2.35)


def test_rebase_back_when_clock_falls_behind_ledger() -> None:
    ledger = GateLedger(dt=DT, base=5.0)
    ledger.refresh(_desired(_spec("a", 0.1)))
    a = ledger.channels["/a"]
    for _ in range(30):
        ledger.complete(_tick(ledger))
    ledger.observe(a, 8.0)
    assert ledger.now == pytest.approx(3.0)
    # steps the sim never took: the clock is at 6.0, the ledger walked to 8.0
    drift = ledger.rebase(6.0)
    assert drift == pytest.approx(-2.0)
    assert ledger.tick == pytest.approx(6.0)
    assert a.next_due == pytest.approx(1.1)
    assert a.latest_stamp is None
    assert ledger.rebase(6.0) == 0.0


def test_soft_channel_schedules_but_never_gates() -> None:
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("engine", 0.1), _spec("peds", 0.04, hard=False)))
    ledger.advance(ledger.next_delta())
    assert ledger.now == pytest.approx(3 * DT)
    due = ledger.due()
    assert [ch.name for ch in due] == ["peds"]
    assert [ch for ch in due if ch.hard] == []


def test_due_survives_float_accumulation() -> None:
    ledger = GateLedger(dt=DT, base=1234.5)
    ledger.refresh(_desired(_spec("a", 0.1), _spec("b", 0.15), _spec("c", 0.0999)))
    expected = {"/a": 0, "/b": 0, "/c": 0}
    for _ in range(5000):
        ledger.advance(ledger.next_delta())
        due = ledger.due()
        assert due, "a step landed on no window end"
        for ch in due:
            ledger.observe(ch, ledger.tick)
            expected[ch.topic] += 1
        assert ledger.waiting(due) == []
        ledger.complete(due)
    for ch in ledger.channels.values():
        stepped = math.ceil(round(ch.period / DT, 9)) * DT
        assert expected[ch.topic] == pytest.approx(ledger.now / stepped, abs=1)


def test_counts_gated_ticks_dues_and_receipts() -> None:
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("beat", 0.1), _spec("chatty", 0.1), _spec("peds", 0.04, hard=False)))
    beat, chatty = ledger.channels["/beat"], ledger.channels["/chatty"]
    for _ in range(20):
        ledger.advance(ledger.next_delta())
        due = ledger.due()
        if any(ch.hard for ch in due):
            ledger.observe(beat, ledger.tick)
            ledger.observe(chatty, ledger.tick)
            ledger.observe(chatty, ledger.tick)
        ledger.complete(due)
    gated = ledger.gated_ticks
    assert gated == int(ledger.now / 0.1 + 1e-9)
    assert (ledger.counts["/beat"].due, ledger.counts["/beat"].received) == (gated, gated)
    assert (ledger.counts["/chatty"].due, ledger.counts["/chatty"].received) == (gated, 2 * gated)
    assert ledger.counts["/peds"].received == 0
    assert ledger.counts["/peds"].due > gated


def test_counts_survive_channel_removal_and_readd() -> None:
    ledger = GateLedger(dt=DT, base=0.0)
    spec = _spec("beat", 0.1)
    ledger.refresh(_desired(spec))
    hard_due = _tick(ledger)
    ledger.observe(hard_due[0], ledger.tick)
    ledger.complete(hard_due)
    ledger.refresh({})
    ledger.refresh(_desired(spec))
    hard_due = _tick(ledger)
    ledger.observe(hard_due[0], ledger.tick)
    ledger.complete(hard_due)
    assert (ledger.gated_ticks, ledger.counts["/beat"].due, ledger.counts["/beat"].received) == (2, 2, 2)


def test_a_beat_buys_one_period_when_steps_overshoot_the_due() -> None:
    """A controller beats once per gate wait, stamped with the clock it was received at.
    Physics steps that do not divide the period leave the clock past the due tick, and
    that one beat buys at most one period plus the step it overshoots by, counted as one due."""
    physics_dt = 0.0333
    ledger = GateLedger(dt=physics_dt, base=0.0)
    ledger.refresh(_desired(_spec("nav", 0.1)))
    (nav,) = ledger.channels.values()
    beats = 0
    for _ in range(300):
        ledger.advance(max(1, round(ledger.next_delta() / physics_dt)) * physics_dt)
        hard_due = [ch for ch in ledger.due() if ch.hard]
        if ledger.waiting(hard_due):
            ledger.observe(nav, ledger.now)
            beats += 1
        ledger.complete(hard_due)
    assert ledger.now / beats < 0.1 + 1.5 * physics_dt
    assert ledger.counts[nav.topic].due == pytest.approx(beats, abs=1)


def test_next_delta_rounds_up_to_whole_steps() -> None:
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("a", 1.5 * DT), _spec("b", 2 * DT)))
    assert ledger.next_delta() == pytest.approx(2 * DT)
    ledger.channels["/a"].next_due = 10.0
    assert ledger.next_delta() == pytest.approx(2 * DT)


def test_phased_producers_of_many_envs_share_one_tick_per_step() -> None:
    """Four envs of clock-driven producers at random phases on a 2 ms physics grid tick
    once per ledger step instead of once per distinct due, and no due is overshot by more than a step."""
    physics_dt = 0.002
    dt = 0.0333
    rng = random.Random(7)
    ledger = GateLedger(dt=dt, base=0.0)
    ledger.refresh(_desired(*(_spec(f"{kind}{env}", period) for env in range(4) for kind, period in (("engine", 0.05), ("peds", 0.1), ("nav", 0.1)))))
    phases = {topic: rng.uniform(0.0, ch.period) for topic, ch in ledger.channels.items()}
    ticks = 0
    while ledger.now < 30.0:
        ledger.advance(max(1, round(ledger.next_delta() / physics_dt)) * physics_dt)
        hard_due = [ch for ch in ledger.due() if ch.hard]
        assert all(ledger.now - ch.next_due < dt + physics_dt for ch in hard_due)
        for topic, ch in ledger.channels.items():
            ledger.observe(ch, phases[topic] + math.floor((ledger.now - phases[topic]) / ch.period) * ch.period)
        assert ledger.waiting(hard_due) == []
        ledger.complete(hard_due)
        ticks += 1
    assert ticks <= ledger.now / dt + 1


STEP = 0.0333


def test_pacer_holds_the_target_rtf() -> None:
    pacer = Pacer(1.0, 0.25, wall=0.0)
    wall = 0.0
    for _ in range(100):
        wall += 0.01
        wall += pacer.delay(STEP, wall)
    assert wall == pytest.approx(100 * STEP)


@pytest.mark.parametrize("rtf", [0.5, 1.0, 4.0])
def test_pacer_repays_an_overrun_from_later_slack(rtf: float) -> None:
    """A slow tick is made up by sleeping less afterwards, so wall jitter costs no sim time."""
    pacer = Pacer(rtf, 0.25, wall=0.0)
    wall = 0.0
    work = [0.002] * 200
    work[10] = 0.1
    work[50] = 0.2
    for spent in work:
        wall += spent
        wall += pacer.delay(STEP, wall)
    assert wall == pytest.approx(200 * STEP / rtf)


def test_pacer_forgives_debt_beyond_the_cap() -> None:
    """A long stall buys at most the cap of unpaced catch-up, then pacing resumes."""
    pacer = Pacer(1.0, 0.25, wall=0.0)
    wall = 5.0
    assert pacer.delay(STEP, wall) == 0.0
    sleeps = []
    for _ in range(40):
        wall += 0.001
        sleeps.append(pacer.delay(STEP, wall))
        wall += sleeps[-1]
    assert sleeps[:7] == [0.0] * 7
    assert all(s > 0.0 for s in sleeps[9:])
    assert wall == pytest.approx(5.0 - 0.25 + 40 * STEP)


def test_a_skipped_channel_stays_observed_and_gates_again_on_its_latest_stamp() -> None:
    """A window holder's channels leave gating but not the ledger: stamps published while the
    window runs the sim still count once it closes, so a producer that beats once per clock
    advance cannot be lost to a fresh subscription (live wedge, 2026-11-17)."""
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("engine", 0.05), _spec("other", 0.1)))
    engine, other = ledger.channels["/engine"], ledger.channels["/other"]
    ledger.skip({"/engine"})
    assert ledger.active() == [other]
    for _ in range(6):
        hard_due = _tick(ledger)
        assert engine not in hard_due
        ledger.observe(other, ledger.now)
        ledger.observe(engine, ledger.now)
        ledger.complete(hard_due)
    ledger.skip(set())
    assert engine.next_due == pytest.approx(ledger.now + engine.period)
    assert ledger.waiting([engine]) == []
    hard_due = _tick(ledger)
    assert engine in hard_due
    assert ledger.waiting([engine]) == [engine]


def test_skip_leaves_the_due_times_of_channels_that_stay_skipped() -> None:
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("a", 0.1), _spec("b", 0.1)))
    a = ledger.channels["/a"]
    ledger.skip({"/a"})
    a.next_due = 0.7
    ledger.skip({"/a"})
    assert a.next_due == pytest.approx(0.7)


def test_steps_to_rounds_a_target_up_to_whole_steps_and_is_zero_at_or_past_it() -> None:
    ledger = GateLedger(dt=DT, base=10.0)
    ledger.advance(3 * DT)
    assert ledger.steps_to(ledger.tick + 2.5 * DT) == 3
    assert ledger.steps_to(ledger.tick + 2 * DT) == 2
    assert ledger.steps_to(ledger.tick) == 0
    assert ledger.steps_to(ledger.tick - DT) == 0
    stepped = 0.0
    for _ in range(1000):
        ledger.advance(DT)
        stepped += DT
    assert ledger.steps_to(10.0 + 3 * DT + stepped) == 0


def test_a_render_lagged_roster_shares_the_engine_tick_at_any_phase() -> None:
    """Engine frames every 50 ms and a roster stamped two frames behind the clock, both on 20 ms steps: the roster due rides the engine tick, so the run ticks once per engine frame."""
    physics_dt = 0.02
    for phase in (0.0, 0.007, 0.013, 0.031, 0.049):
        ledger = GateLedger(dt=physics_dt, base=0.0)
        ledger.refresh(_desired(_spec("engine", 0.05), _spec("peds", 0.15)))
        engine, peds = ledger.channels["/engine"], ledger.channels["/peds"]
        ticks = 0
        while ledger.now < 20.0:
            ledger.advance(ledger.next_delta())
            hard_due = [ch for ch in ledger.due() if ch.hard]
            ledger.observe(engine, phase + math.floor((ledger.now - phase) / 0.05 + 1e-9) * 0.05)
            ledger.observe(peds, ledger.now - 0.1)
            assert ledger.waiting(hard_due) == []
            ledger.complete(hard_due)
            ticks += 1
        assert ticks <= ledger.now / 0.05 + 1


def test_a_merged_channel_keeps_its_rate() -> None:
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("fast", 0.1), _spec("slow", 0.15)))
    slow = ledger.channels["/slow"]
    while ledger.now < 30.0:
        ledger.advance(ledger.next_delta())
        due = ledger.due()
        for ch in due:
            ledger.observe(ch, ledger.tick)
        ledger.complete(due)
    assert ledger.counts[slow.topic].due == pytest.approx(ledger.now / (9 * DT), abs=1)


def test_the_fastest_channel_is_never_checked_late() -> None:
    ledger = GateLedger(dt=DT, base=0.0)
    ledger.refresh(_desired(_spec("fast", 0.05), _spec("slow", 0.15)))
    fast = ledger.channels["/fast"]
    while ledger.now < 10.0:
        ledger.advance(ledger.next_delta())
        due = ledger.due()
        if fast in due:
            assert ledger.now - fast.next_due < DT
        for ch in due:
            ledger.observe(ch, ledger.tick)
        ledger.complete(due)


@pytest.mark.parametrize("exact", [False, True])
def test_only_an_exact_channel_is_always_checked_on_its_due_step(exact: bool) -> None:
    dt = 1.0 / 30.0
    ledger = GateLedger(dt=dt, base=0.0)
    planner = ChannelSpec(name="planner", topic_template="/planner", type_name=HEARTBEAT, period_s=8 * dt, hard=True, exact=exact)
    ledger.refresh(_desired(planner, _spec("engine", 3 * dt)))
    channel = ledger.channels["/planner"]
    late = 0
    while ledger.now < 60.0:
        ledger.advance(ledger.next_delta())
        due = ledger.due()
        late += channel in due and ledger.now - channel.next_due >= 0.5 * dt
        for ch in due:
            ledger.observe(ch, ledger.tick)
        ledger.complete(due)
    assert (late == 0) is exact


def test_an_exact_channel_is_due_one_period_after_the_stamp_it_restarts_from() -> None:
    dt = 1.0 / 30.0
    ledger = GateLedger(dt=dt, base=0.0)
    planner = ChannelSpec(name="planner", topic_template="/planner", type_name=HEARTBEAT, period_s=3 * dt, hard=True, exact=True)
    ledger.refresh(_desired(planner))
    channel = ledger.channels["/planner"]
    ledger.skip(["/planner"])
    ledger.observe(channel, 10 * dt)
    ledger.rebase(12 * dt)
    ledger.skip([])
    assert channel.next_due == pytest.approx(13 * dt)
    ledger.advance(dt)
    ledger.observe(channel, 13 * dt)
    ledger.complete([channel])
    ledger.observe(channel, 12 * dt)
    assert channel.next_due == pytest.approx(15 * dt)


@pytest.mark.parametrize("whole_ns_steps", [False, True])
@pytest.mark.parametrize("period_steps", [1, 2, 4, 12])
@pytest.mark.parametrize("base_steps", [0, 1, 361, 11402])
@pytest.mark.parametrize("rate", [30, 60, 120])
def test_an_exact_channel_gates_each_due_step_on_a_new_stamp(rate: int, base_steps: int, period_steps: int, whole_ns_steps: bool) -> None:
    dt = 1.0 / rate
    clock = (lambda step: step * int(dt * 1e9) * 1e-9) if whole_ns_steps else (lambda step: round(step * dt, 9))
    ledger = GateLedger(dt=dt, base=clock(base_steps))
    planner = ChannelSpec(name="planner", topic_template="/planner", type_name=HEARTBEAT, period_s=period_steps * dt, hard=True, exact=True)
    ledger.refresh(_desired(planner))
    channel = ledger.channels["/planner"]
    for gate in range(1, 500):
        assert ledger.next_delta() == pytest.approx(period_steps * dt)
        ledger.advance(ledger.next_delta())
        sim_now = clock(base_steps + gate * period_steps)
        ledger.sync_clock(sim_now)
        assert ledger.waiting(ledger.due()) == [channel]
        ledger.observe(channel, sim_now)
        assert ledger.waiting([channel]) == []
        ledger.complete([channel])


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("steps_later", [0, 1, 2, 3])
def test_a_repeated_stamp_moves_no_gate(exact: bool, steps_later: int) -> None:
    dt = 1.0 / 30.0
    ledger = GateLedger(dt=dt, base=100.0)
    judge = ChannelSpec(name="judge", topic_template="/judge", type_name=HEARTBEAT, period_s=2 * dt, hard=True, exact=exact)
    ledger.refresh(_desired(judge))
    channel = ledger.channels["/judge"]
    ledger.advance(2 * dt)
    ledger.observe(channel, ledger.tick)
    ledger.complete([channel])
    stamp = ledger.tick
    ledger.advance(steps_later * dt)
    before = (channel.next_due, channel.latest_stamp, ledger.due(), ledger.waiting([channel]), ledger.next_delta())
    for _ in range(5):
        ledger.observe(channel, stamp)
    assert (channel.next_due, channel.latest_stamp, ledger.due(), ledger.waiting([channel]), ledger.next_delta()) == before


@pytest.mark.parametrize(
    ("heard", "publishers", "last", "source"),
    [
        (None, [], "nothing received since it registered", "no publisher in the ROS graph"),
        (None, ["/env_0/relay"], "nothing received since it registered", "publisher /env_0/relay in the ROS graph"),
        ((3.7, 100.0), ["/env_0/relay"], "last stamp 3.700s received 64s ago", "publisher /env_0/relay in the ROS graph"),
        ((3.7, 100.0), [], "last stamp 3.700s received 64s ago", "no publisher in the ROS graph"),
    ],
)
def test_a_silent_channel_is_described_by_its_last_stamp_and_its_publishers(heard: tuple[float, float] | None, publishers: list[str], last: str, source: str) -> None:
    ledger = GateLedger(DT, base=5.0)
    ledger.refresh(_desired(_spec("scan", 0.1)))
    channel = ledger.channels["/scan"]
    channel.heard = heard
    line = describe_silence(channel, "/arena/env_0", ledger.needed(channel), 164.0, publishers)
    assert line == f"scan (env /arena/env_0, /scan): {last}, needs a stamp after 4.900s, {source}"


def test_the_needed_stamp_is_the_last_one_that_does_not_cover_the_tick() -> None:
    ledger = GateLedger(DT, base=5.0)
    ledger.refresh(_desired(_spec("scan", 0.1)))
    (channel,) = _tick(ledger)
    ledger.observe(channel, ledger.needed(channel))
    assert ledger.waiting([channel])
    ledger.observe(channel, ledger.needed(channel) + 1e-3)
    assert not ledger.waiting([channel])


def test_the_env_of_a_topic_is_that_of_its_registration() -> None:
    registry = ChannelRegistry()
    registry.register("scan_0", "/arena/env_0", [_spec("scan", 0.1, topic="/arena/env_0/scan")])
    registry.register("cli", "", [_spec("clock", 0.1)])
    assert registry.env_of("/arena/env_0/scan") == "/arena/env_0"
    assert registry.env_of("/clock") == ""
    assert registry.env_of("/unknown") == ""
