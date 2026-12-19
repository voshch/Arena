from __future__ import annotations

import pytest
from arena_simulation_setup.shared.judge import Sample
from arena_simulation_setup.shared.ref import Action, Ref, Speed

from arena_script.events import EventRunner

DT = 0.05


def runner(events: list[dict]) -> EventRunner:
    ref = Ref.parse({"mobile": {"events": events}}).mobile
    assert ref is not None
    return EventRunner(ref.events)


def tick(events: EventRunner, t: float, applied: list[Action], *, settled: bool = True, peds: dict[str, tuple[float, float]] | None = None) -> None:
    sample = Sample(t=t, robots={"robot": (0.0, 0.0, 0.0)}, peds=peds or {})
    events.fire(sample, {})
    events.advance(sample, {}, applied.append, settled=settled)


def test_each_event_fires_once_in_the_order_its_trigger_holds() -> None:
    events = runner([{"at": 1.0, "do": [{"speed": 0.1}]}, {"at": 0.5, "do": [{"speed": 0.2}]}])
    applied: list[Action] = []
    for i in range(60):
        tick(events, i * DT, applied)
    assert applied == [Speed(0.2), Speed(0.1)]
    assert [fired.index for fired in events.fired] == [1, 0]
    assert events.finished


def test_events_due_together_queue_in_authored_order() -> None:
    events = runner([{"at": 1.0, "do": [{"speed": 0.1}]}, {"at": 1.0, "do": [{"speed": 0.2}]}])
    applied: list[Action] = []
    for i in range(30):
        tick(events, i * DT, applied)
    assert applied == [Speed(0.1), Speed(0.2)]


def test_at_counts_from_reset_time() -> None:
    events = runner([{"at": 2.0, "do": [{"speed": 0.1}]}])
    events.reset(100.0)
    applied: list[Action] = []
    tick(events, 101.9, applied)
    assert applied == []
    tick(events, 102.0, applied)
    assert applied == [Speed(0.1)]


def test_timed_stop_waits_for_settled_before_holding() -> None:
    events = runner([{"at": 0.0, "do": [{"stop": 1.0}, {"speed": 0.3}]}])
    applied: list[Action] = []
    for i in range(10):
        tick(events, i * DT, applied, settled=False)
    assert events.holding
    assert applied == []
    tick(events, 0.5, applied, settled=True)
    assert events.holding
    tick(events, 1.4, applied)
    assert applied == []
    tick(events, 1.5, applied)
    assert applied == [Speed(0.3)]
    assert not events.holding


def test_go_blocks_the_queue_without_holding() -> None:
    events = runner([{"at": 0.0, "do": [{"go": 1.0}, {"speed": 0.3}]}])
    applied: list[Action] = []
    tick(events, 0.0, applied)
    assert not events.holding
    assert not events.finished
    tick(events, 0.9, applied)
    assert applied == []
    tick(events, 1.0, applied)
    assert applied == [Speed(0.3)]
    assert events.finished


def test_stop_until_holds_while_the_condition_is_false() -> None:
    events = runner([{"at": 0.0, "do": [{"stop": {"until": "robot within 1 of ped_0"}}, {"speed": 0.3}]}])
    applied: list[Action] = []
    for i in range(20):
        tick(events, i * DT, applied, peds={"ped_0": (5.0, 0.0)})
    assert events.holding
    assert applied == []
    tick(events, 1.0, applied, peds={"ped_0": (0.5, 0.0)})
    assert applied == [Speed(0.3)]
    assert not events.holding


def test_when_event_text_is_the_rendered_condition() -> None:
    events = runner([{"when": "robot within 3 of ped_0", "do": [{"speed": 0.1}]}])
    applied: list[Action] = []
    tick(events, 0.0, applied, peds={"ped_0": (9.0, 0.0)})
    assert events.fired == ()
    tick(events, 0.1, applied, peds={"ped_0": (2.0, 0.0)})
    assert events.fired[0].text == "robot within 3 of ped_0"
    assert events.fired[0].t == pytest.approx(0.1)
    assert events.total == 1


def test_reset_clears_queue_block_and_fired() -> None:
    events = runner([{"at": 0.0, "do": [{"stop": 9.0}]}])
    applied: list[Action] = []
    tick(events, 0.0, applied)
    assert events.holding
    events.reset(5.0)
    assert not events.holding
    assert events.fired == ()
    assert not events.finished


def test_a_condition_with_a_missing_input_is_unresolved_until_it_resolves() -> None:
    events = runner([{"when": "robot within 1.0 of ped_0", "do": [{"speed": 0.1}]}])
    tick(events, 0.0, [])
    tick(events, 1.9, [])
    assert events.unresolved == ()
    tick(events, 2.0, [])
    assert events.unresolved == ("robot within 1 of ped_0",)
    tick(events, 2.1, [], peds={"ped_0": (5.0, 0.0)})
    assert events.unresolved == ()


def test_a_stop_until_with_a_missing_input_is_unresolved() -> None:
    events = runner([{"at": 0.0, "do": [{"stop": {"until": "robot within 1.0 of ped_0"}}]}])
    tick(events, 0.0, [])
    tick(events, 2.1, [])
    assert events.unresolved == ("robot within 1 of ped_0",)
