"""When the people of a search call, and when they answer a call-out."""

from __future__ import annotations

import numpy as np
import pytest
from arena_simulation_setup.tree.World.Scenario import Caller

TICK = 0.1
CALLOUT = "callout_rob"


def _voices(*callers: Caller, seed: int = 1, **knobs: object):
    from task_generator.tasks.modules.callers.logic import Voices

    draws = {caller.person: np.random.default_rng([seed, index]) for index, caller in enumerate(callers)}
    return Voices(callers=callers, callouts=knobs.pop("callouts", (CALLOUT,)), draws=draws, **knobs)


def _caller(person: str = "ann", *, offset: float = 100.0, delay: object = None) -> Caller:
    return Caller(person=person, sound=f"call_{person}", period_s=10.0, on_s=2.0, offset_s=offset, answer_delay_s=delay)


def _run(voices, until: float, *, callouts: dict[str, float] | None = None, hears: dict[str, tuple[str, ...]] | None = None, found: dict[str, float] | None = None) -> dict[str, list[tuple[float, float]]]:
    """Spans each sound is on, for call-outs switched on at the given times, who hears them and when who is found."""
    pending = dict(callouts or {})
    on: set[str] = set()
    spans: dict[str, list[tuple[float, float]]] = {}
    for step in range(round(until / TICK) + 1):
        t = round(step * TICK, 6)
        started = {name for name, at in pending.items() if t >= at}
        pending = {name: at for name, at in pending.items() if name not in started}
        now = voices.tick(t, sounding=on | started, found={person for person, at in (found or {}).items() if t >= at}).sounding
        for name in now - on:
            spans.setdefault(name, []).append((t, until))
        for name in on - now:
            spans[name][-1] = (spans[name][-1][0], t)
        on = set(now)
        for name in on:
            for person in (hears or {}).get(name, ()):
                voices.hear(person, name)
    return spans


def test_a_caller_calls_on_and_off_from_its_offset():
    assert _run(_voices(_caller(offset=1.0)), 14.0) == {"call_ann": [(1.0, 3.0), (11.0, 13.0)]}


def test_callers_keep_their_own_beat():
    spans = _run(_voices(_caller("ann", offset=1.0), _caller("ben", offset=4.5)), 9.0)
    assert spans == {"call_ann": [(1.0, 3.0)], "call_ben": [(4.5, 6.5)]}


@pytest.mark.parametrize("delay", [0.0, 1.0, 2.0, 4.0])
def test_an_answer_follows_the_end_of_the_call_out_by_the_delay(delay: float):
    spans = _run(_voices(_caller(delay=delay), callout_s=2.0), 15.0, callouts={CALLOUT: 3.0}, hears={CALLOUT: ("ann",)})
    assert spans[CALLOUT] == [(3.0, 5.0)]
    ((start, end),) = spans["call_ann"]
    assert (start, end) == (pytest.approx(5.0 + delay, abs=TICK / 2), pytest.approx(7.0 + delay, abs=TICK / 2))


def test_a_person_out_of_earshot_stays_silent():
    spans = _run(_voices(_caller("ann", delay=1.0), _caller("ben", delay=1.0)), 15.0, callouts={CALLOUT: 3.0}, hears={CALLOUT: ("ben",)})
    assert "call_ann" not in spans
    assert len(spans["call_ben"]) == 1


def test_a_person_without_a_delay_never_answers():
    spans = _run(_voices(_caller()), 15.0, callouts={CALLOUT: 3.0}, hears={CALLOUT: ("ann",)})
    assert "call_ann" not in spans


def test_a_pending_answer_ignores_further_call_outs():
    voices = _voices(_caller(delay=4.0), callouts=("callout_a", "callout_b"), callout_s=1.0)
    heard = {"callout_a": ("ann",), "callout_b": ("ann",)}
    spans = _run(voices, 20.0, callouts={"callout_a": 1.0, "callout_b": 3.0}, hears=heard)
    assert spans["call_ann"] == [(6.0, 8.0)]


def test_an_answer_that_runs_into_an_own_call_is_one_longer_call():
    spans = _run(_voices(_caller(offset=6.0, delay=0.0), callout_s=2.0), 12.0, callouts={CALLOUT: 3.0}, hears={CALLOUT: ("ann",)})
    assert spans["call_ann"] == [(5.0, 8.0)]


def test_a_found_person_falls_silent_for_good():
    spans = _run(_voices(_caller(offset=1.0, delay=1.0)), 30.0, callouts={CALLOUT: 5.0}, hears={CALLOUT: ("ann",)}, found={"ann": 2.0})
    assert spans["call_ann"] == [(1.0, 2.0)]


def test_a_call_out_cut_short_is_answered_from_where_it_ended():
    voices = _voices(_caller(delay=1.0), callout_s=2.0)
    voices.tick(3.0, sounding={CALLOUT}, found=set())
    voices.hear("ann", CALLOUT)
    voices.tick(3.5, sounding=set(), found=set())
    assert voices.tick(4.4, sounding=set(), found=set()).sounding == set()
    now = voices.tick(4.5, sounding=set(), found=set())
    assert (now.sounding, now.answering) == ({"call_ann"}, {"ann"})


def test_only_an_answer_counts_as_answering():
    now = _voices(_caller(offset=1.0, delay=1.0)).tick(1.5, sounding=set(), found=set())
    assert (now.sounding, now.answering) == ({"call_ann"}, set())


def test_random_delays_repeat_with_the_seed_and_stay_within_a_period():
    def delays(seed: int) -> list[float]:
        voices = _voices(_caller(delay="random"), _caller("ben", delay="random"), seed=seed)
        return [voices.delay(person) for _ in range(20) for person in ("ann", "ben")]

    assert delays(1) == delays(1) != delays(2)
    assert all(0.0 <= delay <= 10.0 for delay in delays(1))
    assert max(delays(1)) - min(delays(1)) > 5.0


def test_fixed_call_outs_take_turns_over_the_robots():
    spans = _run(_voices(callouts=("callout_a", "callout_b"), callout_s=1.0, callout_every_s=10.0), 27.0)
    assert spans == {"callout_a": [(10.0, 11.0), (20.0, 21.0)], "callout_b": [(15.0, 16.0), (25.0, 26.0)]}


def test_no_call_out_sounds_on_its_own_by_default():
    assert _run(_voices(_caller()), 60.0) == {}


def test_an_answer_counts_from_the_end_of_the_call_out_and_not_from_the_tick_that_sees_it():
    voices = _voices(_caller(delay=2.0), callout_s=2.0)
    voices.tick(3.0, sounding={CALLOUT}, found=set())
    voices.hear("ann", CALLOUT)
    voices.tick(5.9, sounding={CALLOUT}, found=set())
    assert voices.tick(6.9, sounding=set(), found=set()).answering == set()
    assert voices.tick(7.0, sounding=set(), found=set()).answering == {"ann"}


def _late(report_at: float, delay: float) -> list[tuple[float, frozenset[str]]]:
    """Who answers at each tick when the person's report of a call-out over at 5 s comes in at report_at."""
    voices, answering = _voices(_caller(delay=delay), callout_s=2.0), []
    for step in range(30, 120):
        t = step * TICK
        answering.append((round(t, 6), voices.tick(t, sounding={CALLOUT} if t < 5.0 else set(), found=set()).answering))
        if t == pytest.approx(report_at):
            voices.hear("ann", CALLOUT)
    return answering


@pytest.mark.parametrize(("delay", "start"), [(0.0, 5.4), (2.0, 7.0)])
def test_a_report_that_comes_in_just_after_the_call_out_is_answered_in_full(delay: float, start: float):
    times = [t for t, who in _late(5.3, delay) if who]
    assert (times[0], times[-1]) == (pytest.approx(start, abs=TICK / 2), pytest.approx(start + 2.0 - TICK, abs=TICK / 2 + 0.05))


def test_a_report_long_after_the_call_out_is_not_answered():
    assert not any(who for _, who in _late(6.5, 0.0))


def test_repeated_reports_of_one_call_out_are_answered_once():
    short = Caller(person="ann", sound="call_ann", period_s=10.0, on_s=0.3, offset_s=100.0, answer_delay_s=0.0)
    voices, on = _voices(short, callout_s=1.0), []
    for step in range(60):
        t = step * TICK
        on.append(bool(voices.tick(t, sounding={CALLOUT} if t < 1.0 else set(), found=set()).answering))
        voices.hear("ann", CALLOUT)
    assert sum(now and not before for before, now in zip([False, *on], on)) == 1


def test_call_outs_that_never_pause_are_refused():
    with pytest.raises(ValueError, match="callout_every_s"):
        _voices(callout_s=2.0, callout_every_s=2.0)
