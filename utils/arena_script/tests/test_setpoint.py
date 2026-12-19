from __future__ import annotations

import pytest
from arena_simulation_setup.shared.judge import Sample
from arena_simulation_setup.shared.ref import Ref

from arena_script.setpoint import Sequencer

DT = 0.05


def sequencer(block: dict, cap: str = "gripper") -> Sequencer:
    ref = Ref.parse({cap: block}).block(cap)
    assert ref is not None
    return Sequencer(ref)


def run(sequence: Sequencer, seconds: float, *, t0: float = 0.0, peds: dict[str, tuple[float, float]] | None = None) -> list[tuple[float, float | str]]:
    sent: list[tuple[float, float | str]] = []
    for i in range(round(seconds / DT)):
        t = t0 + i * DT
        sequence.step(Sample(t=t, robots={"robot": (0.0, 0.0, 0.0)}, peds=peds or {}), {}, lambda value, t=t: sent.append((t, value)))
    return sent


def test_set_open_close_and_number_are_sent_in_order() -> None:
    sequence = sequencer({"events": [{"at": 0.0, "do": [{"set": "close"}, {"set": "open"}, {"set": 0.02}]}]})
    sequence.begin(0.0)
    sent = run(sequence, 1.0)
    assert [value for _, value in sent] == ["close", "open", 0.02]
    assert {t for t, _ in sent} == {0.0}
    assert sequence.done


def test_at_event_fires_seconds_after_begin() -> None:
    sequence = sequencer({"events": [{"at": 3.0, "do": [{"set": "close"}]}]}, "gripper")
    sequence.begin(50.0)
    sent = run(sequence, 5.0, t0=50.0)
    assert sent == [(pytest.approx(53.0, abs=DT), "close")]
    assert sequence.fired[0].text == "at 3"


def test_when_event_fires_when_the_condition_holds() -> None:
    sequence = sequencer({"events": [{"when": "robot within 1 of ped_0", "do": [{"set": 0.3}]}]}, "lift")
    sequence.begin(0.0)
    assert run(sequence, 1.0, peds={"ped_0": (5.0, 0.0)}) == []
    assert not sequence.done
    sent = run(sequence, 1.0, t0=1.0, peds={"ped_0": (0.5, 0.0)})
    assert sent == [(pytest.approx(1.0), 0.3)]
    assert sequence.done
    assert sequence.fired[0].text == "robot within 1 of ped_0"


def test_unfired_when_event_keeps_the_sequence_active() -> None:
    sequence = sequencer({"events": [{"at": 0.0, "do": [{"set": "open"}]}, {"when": "robot within 1 of ped_0", "do": [{"set": "close"}]}]})
    sequence.begin(0.0)
    run(sequence, 2.0, peds={"ped_0": (9.0, 0.0)})
    assert not sequence.done
    assert sequence.progress == pytest.approx(0.5)


def test_stop_waits_before_the_next_queued_action() -> None:
    sequence = sequencer({"events": [{"at": 0.0, "do": [{"set": "open"}, {"stop": 1.0}, {"set": "close"}]}]})
    sequence.begin(0.0)
    sent = run(sequence, 3.0)
    assert [value for _, value in sent] == ["open", "close"]
    assert sent[1][0] - sent[0][0] == pytest.approx(1.0, abs=DT)
    assert sequence.done


def test_stop_until_waits_for_the_condition() -> None:
    block = {"events": [{"at": 0.0, "do": [{"stop": {"until": "robot within 1 of ped_0"}}, {"set": 0.1}]}]}
    sequence = sequencer(block, "lift")
    sequence.begin(0.0)
    assert run(sequence, 2.0, peds={"ped_0": (5.0, 0.0)}) == []
    sent = run(sequence, 1.0, t0=2.0, peds={"ped_0": (0.2, 0.0)})
    assert [value for _, value in sent] == [0.1]


def test_go_delays_the_next_queued_action() -> None:
    sequence = sequencer({"events": [{"at": 0.0, "do": [{"go": 0.5}, {"set": 0.2}]}]}, "lift")
    sequence.begin(0.0)
    sent = run(sequence, 2.0)
    assert sent == [(pytest.approx(0.5), 0.2)]


def test_events_fire_in_authored_order_into_one_queue() -> None:
    block = {"events": [{"at": 1.0, "do": [{"set": 0.1}, {"stop": 0.5}]}, {"at": 1.0, "do": [{"set": 0.2}]}]}
    sequence = sequencer(block, "lift")
    sequence.begin(0.0)
    sent = run(sequence, 3.0)
    assert [value for _, value in sent] == [0.1, 0.2]
    assert [fired.index for fired in sequence.fired] == [0, 1]


def test_block_without_events_is_done_at_once() -> None:
    sequence = sequencer({})
    sequence.begin(0.0)
    assert sequence.done
    assert sequence.progress == 1.0


def test_begin_clears_fired_events_and_the_queue() -> None:
    sequence = sequencer({"events": [{"at": 0.0, "do": [{"set": "close"}, {"stop": 5.0}]}]})
    sequence.begin(0.0)
    run(sequence, 0.5)
    assert not sequence.done
    sequence.begin(10.0)
    assert sequence.fired == ()
    assert sequence.clock == 0.0
    assert not sequence.done
