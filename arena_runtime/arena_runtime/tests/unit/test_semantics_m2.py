"""Pure-logic tests for the M2 semantic kinds, write path, regime bus, quantization and hooks.

Skipped if arena_runtime / arena_simulation_setup aren't importable (no sourced overlay),
since the door/elevator runtime types live there.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

pytest.importorskip("arena_runtime.shared")
pytest.importorskip("arena_runtime.sim._mechanism_shim")

from arena_runtime.sim._mechanism_shim import (  # noqa: E402
    _DoorRuntime,
    _DoorState,
    _ElevatorRuntime,
)
from arena_runtime.sim._semantics import (  # noqa: E402
    CallerSemantics,
    DoorSemantics,
    ElevatorSemantics,
    GateSemantics,
    LightSemantics,
    OccupancyCapSemantics,
    PressurePlateSemantics,
    ScheduleSemantics,
    SemanticEntitySnapshot,
    SignalSemantics,
    SoundSemantics,
    _diff,
    _in_polygon,
)
from arena_simulation_setup.utils.geometry import Orientation, Pose, Position  # noqa: E402
from arena_runtime.shared import Door, Elevator  # noqa: E402
from arena_simulation_setup.shared.semantics import SemanticCfg  # noqa: E402
from mechanism_host_support import MechanismHost  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _MCfg(role, name, value=None, params=None):
    return SemanticCfg(role=role, name=name, value=value, params=params or {})


class _Peds:
    """The pedestrian discs the mechanism layer reads from the human simulator."""

    def __init__(self, peds):
        self._peds = list(peds)

    def pedestrian_discs(self):
        return [(name, xy, 0.3) for name, xy in self._peds]

    async def pedestrian_teleport(self, destinations):
        return True

    async def elevator_doors_changed(self, doors):
        pass

    async def stairs_changed(self, running):
        pass

    def set_mechanism_walls(self, key, segments):
        pass


def _host(robots=(), peds=None):
    host = MechanismHost()
    host.set_robots(dict(robots))
    if peds is not None:
        host.attach_human_simulator(_Peds(peds))
    return host


def _manager(mech, sim="gazebo"):
    mech._semantics.set_sim(sim)
    return mech._semantics


def _door(name="d", start=(0.0, 0.0), end=(1.0, 0.0), hold_time=2.0):
    return Door(
        name=name,
        start=Position(start[0], start[1], 0.0),
        end=Position(end[0], end[1], 0.0),
        kind="sliding",
        activation_distance=(1.5, 1.5),
        transition_time=1.0,
        hold_time=hold_time,
    )


def _door_runtime(name="d", **kw):
    closed = Pose(position=Position(0.0, 0.0, 1.0), orientation=Orientation.from_yaw(0.0))
    open_p = Pose(position=Position(0.0, 1.0, 1.0), orientation=Orientation.from_yaw(0.0))
    return _DoorRuntime(door=_door(name, **kw), closed_pose=closed, open_pose=open_p, effective_kind="sliding")


def _elevator(name="e"):
    return Elevator(name=name, position=Position(0.0, 0.0, 0.0), size=[2.0, 2.0, 2.5], door_side="+x", destinations=["other"])


def _elevator_runtime(name="e"):
    return _ElevatorRuntime(elevator=_elevator(name), door_name=f"{name}/door", destination_name="other")


def _signal_cfgs(phases, stop_phases=None, regime=None):
    params = {"phases": phases}
    if stop_phases is not None:
        params["stop_phases"] = stop_phases
    if regime is not None:
        params["regime"] = regime
    return [
        _MCfg("state", "state", params=params),
        _MCfg("state", "phase_remaining"),
        _MCfg("predicate", "stop"),
    ]


def _schedule_cfgs(windows, default="", regime=None):
    params = {"windows": windows, "default": default}
    if regime is not None:
        params["regime"] = regime
    return [
        _MCfg("state", "state", params=params),
        _MCfg("predicate", "active"),
        _MCfg("state", "window_remaining"),
    ]


def _gate_cfgs(authorized=(), locked=None, unlock_on=None):
    params = {"authorized": list(authorized)}
    if unlock_on is not None:
        params["unlock_on"] = unlock_on
    return [
        _MCfg("predicate", "locked", value=locked, params=params),
        _MCfg("predicate", "blocked"),
    ]


def _plate_cfgs(position, radius, drives=None, latch=0.0, press_on=None, regime=None):
    params = {"position": list(position), "radius": radius, "latch": latch}
    if drives is not None:
        params["drives"] = drives
    if press_on is not None:
        params["press_on"] = press_on
    if regime is not None:
        params["regime"] = regime
    return [_MCfg("predicate", "pressed", params=params)]


def _sound_cfgs(sound_on=None, regime=None, volume=None):
    params = {}
    if sound_on is not None:
        params["sound_on"] = sound_on
    if regime is not None:
        params["regime"] = regime
    return [
        _MCfg("predicate", "sounding", params=params),
        _MCfg("state", "volume_db", value=volume),
    ]


def _occupancy_cfgs(cap):
    return [
        _MCfg("state", "occupancy"),
        _MCfg("state", "cap", value=cap),
        _MCfg("predicate", "over_cap"),
    ]


# ---------------------------------------------------------------------------
# signal
# ---------------------------------------------------------------------------


def _attach_signal(mech, cfgs, entity="sig"):
    return SignalSemantics.attach(mech, entity, cfgs)


def test_signal_cycles_phases_from_sim_time():
    inst = _attach_signal(_host(), _signal_cfgs([{"name": "green", "duration": 5.0}, {"name": "red", "duration": 3.0}]))
    inst.step(0.0)
    snap = inst.snapshot()
    assert snap.kind == "signal"
    assert snap.discrete["state"] == "green"
    assert snap.continuous["phase_remaining"] == pytest.approx(5.0)
    assert snap.predicates["stop"] is False
    inst.step(6.0)  # 6 - t0(0) = 6, into the red phase (5..8)
    snap = inst.snapshot()
    assert snap.discrete["state"] == "red"
    assert snap.continuous["phase_remaining"] == pytest.approx(2.0)
    assert snap.predicates["stop"] is True  # red is the default stop phase (last)


def test_signal_t0_defers_to_first_step():
    inst = _attach_signal(_host(), _signal_cfgs([{"name": "a", "duration": 4.0}, {"name": "b", "duration": 4.0}]))
    inst.step(100.0)  # t0 homes here
    assert inst.snapshot().discrete["state"] == "a"
    inst.step(105.0)  # 5s in -> phase b
    assert inst.snapshot().discrete["state"] == "b"


def test_signal_reset_restores_t0():
    inst = _attach_signal(_host(), _signal_cfgs([{"name": "a", "duration": 4.0}, {"name": "b", "duration": 4.0}]))
    inst.step(0.0)
    inst.step(5.0)
    assert inst.snapshot().discrete["state"] == "b"
    inst.reset()
    inst.step(50.0)  # new t0
    assert inst.snapshot().discrete["state"] == "a"


def test_signal_writable_state_snaps_t0():
    inst = _attach_signal(_host(), _signal_cfgs([{"name": "green", "duration": 5.0}, {"name": "red", "duration": 3.0}]))
    inst.step(0.0)
    inst.set_value("state", "red")
    snap = inst.snapshot()
    assert snap.discrete["state"] == "red"
    assert snap.continuous["phase_remaining"] == pytest.approx(3.0)


def test_signal_writable_rejects_unknown_phase():
    inst = _attach_signal(_host(), _signal_cfgs([{"name": "green", "duration": 5.0}]))
    inst.step(0.0)
    with pytest.raises(ValueError, match="malformed value"):
        inst.set_value("state", "purple")


def test_signal_writable_rejects_unwritable_field():
    inst = _attach_signal(_host(), _signal_cfgs([{"name": "green", "duration": 5.0}]))
    with pytest.raises(ValueError, match="field not writable"):
        inst.set_value("phase_remaining", "3.0")


def test_signal_explicit_stop_phases_and_regime():
    inst = _attach_signal(
        _host(),
        _signal_cfgs([{"name": "go", "duration": 5.0}, {"name": "caution", "duration": 2.0}], stop_phases=["caution"], regime="halt"),
    )
    inst.step(0.0)
    assert inst.asserts_regime("halt") is False
    inst.step(6.0)  # caution phase
    assert inst.snapshot().predicates["stop"] is True
    assert inst.asserts_regime("halt") is True
    assert inst.asserts_regime("other") is False


# ---------------------------------------------------------------------------
# schedule
# ---------------------------------------------------------------------------


def _attach_schedule(mech, cfgs, entity="sched"):
    return ScheduleSemantics.attach(mech, entity, cfgs)


def test_schedule_windows_flip_state_and_active():
    inst = _attach_schedule(_host(), _schedule_cfgs([{"start": 10.0, "end": 20.0, "value": "on"}], default="off"))
    inst.step(0.0)  # t0
    snap = inst.snapshot()
    assert snap.discrete["state"] == "off"
    assert snap.predicates["active"] is False
    assert snap.continuous["window_remaining"] == pytest.approx(-1.0)
    inst.step(15.0)
    snap = inst.snapshot()
    assert snap.discrete["state"] == "on"
    assert snap.predicates["active"] is True
    assert snap.continuous["window_remaining"] == pytest.approx(5.0)
    inst.step(25.0)
    assert inst.snapshot().predicates["active"] is False


def test_schedule_regime_while_active():
    inst = _attach_schedule(_host(), _schedule_cfgs([{"start": 5.0, "end": 10.0, "value": "x"}], regime="alarm"))
    inst.step(0.0)
    assert inst.asserts_regime("alarm") is False
    inst.step(7.0)
    assert inst.asserts_regime("alarm") is True


def test_schedule_override_persists_until_boundary():
    inst = _attach_schedule(_host(), _schedule_cfgs([{"start": 10.0, "end": 20.0, "value": "on"}], default="off"))
    inst.step(0.0)
    inst.set_value("active", "true")
    assert inst.snapshot().predicates["active"] is True
    inst.step(2.0)  # natural still false, no boundary crossed: override holds
    assert inst.snapshot().predicates["active"] is True
    inst.step(15.0)  # natural becomes true: boundary crossed, override cleared
    assert inst.snapshot().predicates["active"] is True  # natural now true anyway
    inst.step(25.0)  # natural false again
    assert inst.snapshot().predicates["active"] is False


def test_schedule_asserts_regime_live_before_first_step():
    """asserts_regime must not depend on self._active being step()-populated."""
    inst = _attach_schedule(_host(), _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="alarm"))
    assert inst.asserts_regime("alarm") is True
    assert inst.asserts_regime("other") is False


def test_schedule_reset_clears_override_and_t0():
    inst = _attach_schedule(_host(), _schedule_cfgs([{"start": 10.0, "end": 20.0, "value": "on"}], default="off"))
    inst.step(0.0)
    inst.set_value("active", "true")
    inst.reset()
    inst.step(0.0)
    assert inst.snapshot().predicates["active"] is False


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------


def _attach_gate(mech, cfgs, entity="d"):
    mech._door_runtime[entity] = _door_runtime(entity)
    return GateSemantics.attach(mech, entity, cfgs)


def test_gate_default_locked_blocks_unauthorized():
    mech = _host(robots=[("intruder", (0.5, 0.5))])
    mgr = _manager(mech)
    gate = _attach_gate(mech, _gate_cfgs(authorized=["jackal"]))
    mgr._instances["d"] = [gate]
    snap = gate.snapshot()
    assert snap.predicates["locked"] is True
    assert snap.predicates["blocked"] is True
    assert snap.members == ["intruder"]
    assert gate.trigger_allowed(0.0) is False
    assert mgr.trigger_allowed("d", 0.0) is False


def test_gate_authorized_agent_allows_trigger():
    mech = _host(robots=[("jackal", (0.5, 0.5))])
    _manager(mech)
    gate = _attach_gate(mech, _gate_cfgs(authorized=["jackal"]))
    assert gate.trigger_allowed(0.0) is True
    snap = gate.snapshot()
    assert snap.predicates["blocked"] is False  # authorized agent is not an unauthorized blocker
    assert snap.members == []


def test_gate_authorized_matches_bare_name_of_sim_path():
    mech = _host(robots=[("env_0/jackal", (0.5, 0.5))])
    _manager(mech)
    gate = _attach_gate(mech, _gate_cfgs(authorized=["jackal"]))
    assert gate.trigger_allowed(0.0) is True


def test_gate_initial_locked_from_value():
    mech = _host(robots=[("x", (0.5, 0.5))])
    _manager(mech)
    gate = _attach_gate(mech, _gate_cfgs(authorized=[], locked=False))
    assert gate.snapshot().predicates["locked"] is False
    assert gate.trigger_allowed(0.0) is True


def test_gate_unlock_on_regime_forces_unlocked():
    mech = _host(robots=[("x", (0.5, 0.5))])
    mgr = _manager(mech)
    mech._door_runtime["d"] = _door_runtime("d")
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="alarm"))
    mgr._instances["sched"] = [sched]
    mgr._instances["d"] = [GateSemantics.attach(mech, "d", _gate_cfgs(authorized=[], unlock_on="alarm"))]
    mgr.step(5.0)
    assert mgr.regime("alarm") is True
    assert mgr.trigger_allowed("d", 5.0) is True
    gate = mgr._instances["d"][0]
    assert gate.snapshot().predicates["locked"] is False


def test_gate_writable_locked():
    mech = _host(robots=[("x", (5.0, 5.0))])
    _manager(mech)
    gate = _attach_gate(mech, _gate_cfgs(authorized=[]))
    assert gate.snapshot().predicates["locked"] is True
    gate.set_value("locked", "false")
    assert gate.snapshot().predicates["locked"] is False
    with pytest.raises(ValueError, match="field not writable"):
        gate.set_value("blocked", "true")


def test_gate_reset_restores_initial_locked():
    mech = _host(robots=[])
    _manager(mech)
    gate = _attach_gate(mech, _gate_cfgs(authorized=[], locked=True))
    gate.set_value("locked", "false")
    gate.reset()
    assert gate.snapshot().predicates["locked"] is True


# ---------------------------------------------------------------------------
# pressure_plate
# ---------------------------------------------------------------------------


def test_plate_pressed_within_radius():
    mech = _host(robots=[("r", (1.0, 1.0))])
    _manager(mech)
    plate = PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(1.0, 1.0), radius=0.5))
    plate.step(0.0)
    assert plate.snapshot().predicates["pressed"] is True


def test_plate_momentary_releases_when_agent_leaves():
    mech = _host(robots=[("r", (1.0, 1.0))])
    _manager(mech)
    plate = PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(1.0, 1.0), radius=0.5, latch=0.0))
    plate.step(0.0)
    assert plate.snapshot().predicates["pressed"] is True
    mech.set_robots({"r": (9.0, 9.0)})
    plate.step(1.0)
    assert plate.snapshot().predicates["pressed"] is False


def test_plate_latch_holds_after_contact():
    mech = _host(robots=[("r", (1.0, 1.0))])
    _manager(mech)
    plate = PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(1.0, 1.0), radius=0.5, latch=3.0))
    plate.step(0.0)
    mech.set_robots({"r": (9.0, 9.0)})
    plate.step(2.0)  # within latch of last contact (0.0)
    assert plate.snapshot().predicates["pressed"] is True
    plate.step(5.0)  # 5s past last contact, latch 3 -> released
    assert plate.snapshot().predicates["pressed"] is False


def test_plate_press_on_regime():
    mech = _host(robots=[])
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="alarm"))
    plate = PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(0.0, 0.0), radius=0.1, press_on="alarm"))
    mgr._instances["sched"] = [sched]
    mgr._instances["p"] = [plate]
    mgr.step(5.0)
    assert plate.snapshot().predicates["pressed"] is True


def test_plate_drives_refreshes_door_via_apply_plate_drives():
    mech = _host(robots=[("r", (1.0, 1.0))])
    mgr = _manager(mech)
    mech._door_runtime["target_door"] = _door_runtime("target_door")
    plate = PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(1.0, 1.0), radius=0.5, drives="target_door"))
    mgr._instances["p"] = [plate]
    mgr.step(4.0)  # plate pressed
    mech._door_runtime["target_door"].last_trigger_sim_time = -math.inf
    mgr.apply_plate_drives(9.0)
    assert mech._door_runtime["target_door"].last_trigger_sim_time == pytest.approx(9.0)


def test_plate_writable_forced_hold():
    mech = _host(robots=[])
    _manager(mech)
    plate = PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(0.0, 0.0), radius=0.1))
    plate.step(0.0)
    assert plate.snapshot().predicates["pressed"] is False
    plate.set_value("pressed", "true")
    assert plate.snapshot().predicates["pressed"] is True


def test_plate_asserts_regime_while_pressed():
    mech = _host(robots=[("r", (0.0, 0.0))])
    _manager(mech)
    plate = PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(0.0, 0.0), radius=0.5, regime="zone_hot"))
    plate.step(0.0)
    assert plate.asserts_regime("zone_hot") is True
    assert plate.asserts_regime("nope") is False


def test_plate_self_latch_raises():
    mech = _host()
    with pytest.raises(ValueError, match="self-latch"):
        PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(0.0, 0.0), radius=0.1, press_on="alarm", regime="alarm"))


# ---------------------------------------------------------------------------
# sound
# ---------------------------------------------------------------------------


def _attach_sound(mech, cfgs, entity="snd"):
    return SoundSemantics.attach(mech, entity, cfgs)


def test_sound_attach_defaults_silent_and_volume_unset():
    mech = _host()
    _manager(mech)
    inst = _attach_sound(mech, _sound_cfgs())
    snap = inst.snapshot()
    assert snap.kind == "sound"
    assert snap.predicates["sounding"] is False
    assert "volume_db" not in snap.continuous


def test_sound_initial_sounding_value_plays_and_survives_reset():
    mech = _host()
    _manager(mech)
    cfgs = [_MCfg("predicate", "sounding", value=True), _MCfg("state", "volume_db", value=62.0)]
    inst = _attach_sound(mech, cfgs)
    assert inst.snapshot().predicates["sounding"] is True
    inst.set_value("sounding", "false")
    assert inst.snapshot().predicates["sounding"] is False
    inst.reset()
    assert inst.snapshot().predicates["sounding"] is True
    assert inst.snapshot().continuous["volume_db"] == pytest.approx(62.0)


def test_sound_initial_sounding_with_sound_on_raises():
    mech = _host()
    _manager(mech)
    cfgs = [_MCfg("predicate", "sounding", value=True, params={"sound_on": "alarm"}), _MCfg("state", "volume_db")]
    with pytest.raises(ValueError):
        _attach_sound(mech, cfgs)


def test_sound_regime_consult_live_before_any_step():
    """The engine consults sound_on's regime purely from snapshot(), no step() anywhere in this test."""
    mech = _host()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="alarm"), entity="fire")
    mgr._instances["fire"] = [sched]
    snd = _attach_sound(mech, _sound_cfgs(sound_on="alarm"), entity="siren")
    mgr._instances["siren"] = [snd]
    assert snd.snapshot().predicates["sounding"] is True
    assert sched.snapshot().predicates["active"] is True


def test_sound_override_set_and_clear_on_natural_edge():
    mech = _host()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 10.0, "end": 20.0, "value": "v"}], regime="alarm"), entity="fire")
    mgr._instances["fire"] = [sched]
    snd = _attach_sound(mech, _sound_cfgs(sound_on="alarm"), entity="siren")
    mgr._instances["siren"] = [snd]
    mgr.step(0.0)
    assert snd.snapshot().predicates["sounding"] is False
    snd.set_value("sounding", "true")
    assert snd.snapshot().predicates["sounding"] is True
    mgr.step(2.0)  # natural still false, no edge crossed: override holds
    assert snd.snapshot().predicates["sounding"] is True
    mgr.step(15.0)  # natural becomes true: edge crossed, override cleared
    assert snd.snapshot().predicates["sounding"] is True  # natural now true anyway
    mgr.step(25.0)  # natural false again, override already cleared
    assert snd.snapshot().predicates["sounding"] is False


def test_sound_volume_write_and_reset():
    mech = _host()
    _manager(mech)
    inst = _attach_sound(mech, _sound_cfgs(volume=65.0))
    assert inst.snapshot().continuous["volume_db"] == pytest.approx(65.0)
    inst.set_value("volume_db", "50")
    assert inst.snapshot().continuous["volume_db"] == pytest.approx(50.0)
    inst.reset()
    assert inst.snapshot().continuous["volume_db"] == pytest.approx(65.0)


def test_sound_asserts_regime():
    mech = _host()
    _manager(mech)
    inst = _attach_sound(mech, _sound_cfgs(regime="siren_on"))
    assert inst.asserts_regime("siren_on") is False
    inst.set_value("sounding", "true")
    assert inst.asserts_regime("siren_on") is True
    assert inst.asserts_regime("other") is False


def test_sound_self_latch_raises():
    mech = _host()
    with pytest.raises(ValueError, match="self-latch"):
        SoundSemantics.attach(mech, "snd", _sound_cfgs(sound_on="alarm", regime="alarm"))


def test_regime_consult_cycle_resolves_false():
    """A cross-consult cycle between asserting instances must not recurse."""
    mech = _host()
    mgr = _manager(mech)
    a = _attach_sound(mech, _sound_cfgs(sound_on="y", regime="x"), entity="a")
    b = _attach_sound(mech, _sound_cfgs(sound_on="x", regime="y"), entity="b")
    mgr._instances["a"] = [a]
    mgr._instances["b"] = [b]
    assert mgr.regime("x") is False
    assert mgr.regime("y") is False


def test_regime_consult_chain_still_propagates():
    """schedule asserts alarm, sound consumes alarm and asserts siren: a chain, not a cycle."""
    mech = _host()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="alarm"), entity="fire")
    snd = _attach_sound(mech, _sound_cfgs(sound_on="alarm", regime="siren"), entity="horn")
    mgr._instances["fire"] = [sched]
    mgr._instances["horn"] = [snd]
    assert mgr.regime("siren") is True


def test_regime_consult_diamond_not_suppressed():
    """A asserts x, two sounds consume x and assert their own regimes, a third consumes both."""
    mech = _host()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="x"), entity="a")
    b = _attach_sound(mech, _sound_cfgs(sound_on="x", regime="bx"), entity="b")
    c = _attach_sound(mech, _sound_cfgs(sound_on="x", regime="cx"), entity="c")
    d = _attach_sound(mech, _sound_cfgs(sound_on="bx"), entity="d")
    mgr._instances.update({"a": [sched], "b": [b], "c": [c], "d": [d]})
    assert mgr.regime("bx") is True
    assert mgr.regime("cx") is True
    assert d.snapshot().predicates["sounding"] is True


def test_step_emits_causally_linked_changes_in_one_batch():
    """The sound's sounding edge lands in the same change batch as its driving schedule's
    active edge, even with the sound attached (and stepped) first."""
    mech = _host()
    mgr = _manager(mech)
    snd = _attach_sound(mech, _sound_cfgs(sound_on="alarm"), entity="siren")
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 10.0, "end": 100.0, "value": "v"}], regime="alarm"), entity="fire")
    mgr._instances["siren"] = [snd]
    mgr._instances["fire"] = [sched]
    batches: list[list] = []
    mgr.set_change_callback(lambda b: batches.append(list(b)))
    mgr.step(0.0)
    mgr.step(15.0)
    edge_batches = [{(c.entity, c.field) for c in batch} for batch in batches if any(c.field in ("active", "sounding") for c in batch)]
    assert any({("fire", "active"), ("siren", "sounding")} <= fields for fields in edge_batches)


def test_sound_override_clear_not_lagged_by_attach_order():
    """Silencing after the regime rose must hold even with the sound stepped first."""
    mech = _host()
    mgr = _manager(mech)
    snd = _attach_sound(mech, _sound_cfgs(sound_on="alarm"), entity="siren")
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 1.0, "end": 100.0, "value": "v"}], regime="alarm"), entity="fire")
    mgr._instances["siren"] = [snd]
    mgr._instances["fire"] = [sched]
    mgr.step(0.0)
    mgr.step(1.0)
    assert snd.snapshot().predicates["sounding"] is True
    snd.set_value("sounding", "false")
    mgr.step(2.0)
    assert snd.snapshot().predicates["sounding"] is False


def test_plate_snapshot_pressed_live_via_press_on():
    """press_on pressed state is visible in snapshot() without the plate ever stepping."""
    mech = _host()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="alarm"), entity="fire")
    mgr._instances["fire"] = [sched]
    plate = PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(0.0, 0.0), radius=0.0, press_on="alarm"))
    mgr._instances["p"] = [plate]
    assert plate.snapshot().predicates["pressed"] is True


# ---------------------------------------------------------------------------
# occupancy_cap
# ---------------------------------------------------------------------------


_SQUARE = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]


def test_in_polygon_basic():
    assert _in_polygon(2.0, 2.0, _SQUARE) is True
    assert _in_polygon(5.0, 2.0, _SQUARE) is False


def test_occupancy_counts_agents_inside_polygon():
    mech = _host(robots=[("a", (1.0, 1.0)), ("b", (2.0, 2.0)), ("c", (9.0, 9.0))], peds=[("p1", (3.0, 3.0))])
    _manager(mech)
    occ = OccupancyCapSemantics.attach(mech, "lobby", _occupancy_cfgs(cap=2), polygon=_SQUARE)
    snap = occ.snapshot()
    assert snap.continuous["occupancy"] == pytest.approx(3.0)
    assert snap.continuous["cap"] == pytest.approx(2.0)
    assert snap.predicates["over_cap"] is True
    assert set(snap.members) == {"a", "b", "p1"}


def test_occupancy_not_over_cap():
    mech = _host(robots=[("a", (1.0, 1.0))])
    _manager(mech)
    occ = OccupancyCapSemantics.attach(mech, "lobby", _occupancy_cfgs(cap=5), polygon=_SQUARE)
    assert occ.snapshot().predicates["over_cap"] is False


def test_occupancy_cap_preset_param_sets_the_cap():
    from arena_simulation_setup.shared.semantics import parse_semantics

    mech = _host(robots=[("a", (1.0, 1.0)), ("b", (2.0, 2.0))])
    _manager(mech)
    occ = OccupancyCapSemantics.attach(mech, "lobby", parse_semantics([{"preset": "occupancy_cap", "params": {"cap": 4}}]), polygon=_SQUARE)
    snap = occ.snapshot()
    assert snap.continuous["cap"] == pytest.approx(4.0)
    assert snap.predicates["over_cap"] is False


def test_occupancy_cap_of_the_shipped_regimes_world_is_not_over_with_two_people():
    from arena_simulation_setup.tree.World import WorldView

    world = WorldView(Path(__file__).resolve().parents[4] / "arena_simulation_setup" / "worlds" / "mechanisms_regimes").load()
    zone = next(zone for level in world.levels.values() for zone in level.zones if zone.name == "waiting_room")
    cfgs = [cfg for cfg in zone.semantics if cfg.name in OccupancyCapSemantics.CONTINUOUS + OccupancyCapSemantics.PREDICATES]
    mech = _host(robots=[("a", (9.0, 39.0)), ("b", (10.0, 40.0))])
    _manager(mech)
    occ = OccupancyCapSemantics.attach(mech, "waiting_room", cfgs, polygon=[(corner.x, corner.y) for corner in zone.polygon])
    snap = occ.snapshot()
    assert snap.continuous["occupancy"] == pytest.approx(2.0)
    assert snap.continuous["cap"] == pytest.approx(4.0)
    assert snap.predicates["over_cap"] is False


def test_occupancy_cap_writable_and_reset():
    mech = _host(robots=[("a", (1.0, 1.0)), ("b", (2.0, 2.0))])
    _manager(mech)
    occ = OccupancyCapSemantics.attach(mech, "lobby", _occupancy_cfgs(cap=5), polygon=_SQUARE)
    assert occ.snapshot().predicates["over_cap"] is False
    occ.set_value("cap", "1")
    assert occ.snapshot().continuous["cap"] == pytest.approx(1.0)
    assert occ.snapshot().predicates["over_cap"] is True
    occ.reset()
    assert occ.snapshot().continuous["cap"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# elevator cabin_door outputs and members (M2.C0)
# ---------------------------------------------------------------------------


def _elevator_full_cfgs():
    return [
        _MCfg("state", "arriving_eta"),
        _MCfg("state", "occupants"),
        _MCfg("predicate", "departing"),
        _MCfg("predicate", "in_transit"),
        _MCfg("predicate", "dispatched"),
        _MCfg("predicate", "just_arrived"),
        _MCfg("state", "cabin_door"),
        _MCfg("state", "cabin_door_progress"),
    ]


def test_elevator_cabin_door_reads_synthesized_runtime():
    mech = _host()
    mech._elevator_runtime["e"] = _elevator_runtime("e")
    cabin = _door_runtime("e/door")
    cabin.state = _DoorState.OPENING
    cabin.progress = 0.6
    mech._door_runtime["e/door"] = cabin
    inst = ElevatorSemantics.attach(mech, "e", _elevator_full_cfgs())
    inst.step(0.0)
    snap = inst.snapshot()
    assert snap.discrete["cabin_door"] == "opening"
    assert snap.continuous["cabin_door_progress"] == pytest.approx(0.6)


def test_elevator_cabin_door_reset_restores():
    mech = _host()
    mech._elevator_runtime["e"] = _elevator_runtime("e")
    cabin = _door_runtime("e/door")
    cabin.state = _DoorState.OPEN
    cabin.progress = 1.0
    cabin.last_applied_progress = 0.9
    mech._door_runtime["e/door"] = cabin
    inst = ElevatorSemantics.attach(mech, "e", _elevator_full_cfgs())
    inst.reset()
    assert cabin.state == _DoorState.CLOSED
    assert cabin.progress == 0.0
    assert cabin.last_applied_progress == -1.0


def test_elevator_members_are_live_occupants():
    """Members are the agents inside the cabin now."""
    mech = _host()
    rt = _elevator_runtime("e")
    rt.dispatched = {"r1"}
    rt.just_arrived = {"r3": True}
    rt.live_occupants = ("r1", "p1")
    mech._elevator_runtime["e"] = rt
    inst = ElevatorSemantics.attach(mech, "e", _elevator_full_cfgs())
    inst.step(0.0)
    assert set(inst.snapshot().members) == {"r1", "p1"}


def test_door_members_empty():
    mech = _host()
    mech._door_runtime["d"] = _door_runtime("d")
    inst = DoorSemantics.attach(mech, "d", [_MCfg("predicate", "open")])
    inst.step(0.0)
    assert inst.snapshot().members == []


# ---------------------------------------------------------------------------
# F2 quantization in _diff
# ---------------------------------------------------------------------------


def _snap(continuous):
    return SemanticEntitySnapshot("e", "k", {}, continuous, {})


def test_diff_continuous_no_emit_within_quantum():
    prev = _snap({"progress": 0.40})
    cur = _snap({"progress": 0.44})
    assert _diff(prev, cur, lambda _f: 0.1) == []


def test_diff_continuous_emits_on_quantum_crossing():
    prev = _snap({"progress": 0.40})
    cur = _snap({"progress": 0.46})
    changes = _diff(prev, cur, lambda _f: 0.1)
    assert len(changes) == 1
    assert changes[0].field == "progress"
    assert changes[0].current == "0.46"


def test_diff_continuous_first_observation_emits():
    cur = _snap({"progress": 0.03})
    changes = _diff(None, cur, lambda _f: 0.1)
    assert len(changes) == 1


def test_diff_quantum_1_0_default_for_occupancy():
    prev = _snap({"occupancy": 2.0})
    cur = _snap({"occupancy": 2.4})
    assert _diff(prev, cur, lambda _f: 1.0) == []
    cur2 = _snap({"occupancy": 2.6})
    assert len(_diff(prev, cur2, lambda _f: 1.0)) == 1


def test_kind_quantum_lookup():
    mech = _host()
    mech._door_runtime["d"] = _door_runtime("d")
    door = DoorSemantics.attach(mech, "d", [_MCfg("state", "progress")])
    assert door.quantum("progress") == pytest.approx(0.1)
    assert door.quantum("something_else") == pytest.approx(1.0)


def test_manager_progress_quantization_suppresses_small_moves():
    mech = _host()
    rt = _door_runtime("d")
    mech._door_runtime["d"] = rt
    mgr = _manager(mech)
    batches = []
    mgr.set_change_callback(lambda b: batches.append(list(b)))
    mgr.attach("door", "d", [_MCfg("state", "progress")])
    rt.progress = 0.40
    mgr.step(1.0)
    batches.clear()
    rt.progress = 0.44  # below quantum
    mgr.step(2.0)
    assert batches == []
    rt.progress = 0.46  # crosses quantum boundary
    mgr.step(3.0)
    assert len(batches) == 1
    assert batches[0][0].field == "progress"


# ---------------------------------------------------------------------------
# write path validation via SemanticsManager.set_value
# ---------------------------------------------------------------------------


def test_manager_set_value_unknown_entity_returns_false():
    mech = _host()
    mgr = _manager(mech)
    assert mgr.set_value("nope", "state", "x") is False


def test_manager_set_value_door_is_read_only():
    mech = _host()
    mech._door_runtime["d"] = _door_runtime("d")
    mgr = _manager(mech)
    mgr.attach("door", "d", [_MCfg("state", "state")])
    with pytest.raises(ValueError, match="read-only"):
        mgr.set_value("d", "state", "open")


def test_manager_set_value_elevator_is_read_only():
    """Every elevator field except `target` stays read-only."""
    mech = _host()
    mech._elevator_runtime["e"] = _elevator_runtime("e")
    mech._door_runtime["e/door"] = _door_runtime("e/door")
    mgr = _manager(mech)
    mgr.attach("elevator", "e", [_MCfg("state", "occupants")])
    with pytest.raises(ValueError, match="not writable"):
        mgr.set_value("e", "occupants", "3")


def test_manager_set_value_field_not_writable():
    mech = _host(robots=[])
    mgr = _manager(mech)
    mgr._instances["p"] = [PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(0.0, 0.0), radius=0.1))]
    with pytest.raises(ValueError, match="field not writable"):
        mgr.set_value("p", "nonexistent", "true")


def test_manager_set_value_malformed():
    mech = _host(robots=[])
    mgr = _manager(mech)
    mgr._instances["lobby"] = [OccupancyCapSemantics.attach(mech, "lobby", _occupancy_cfgs(cap=1), polygon=_SQUARE)]
    with pytest.raises(ValueError, match="malformed value"):
        mgr.set_value("lobby", "cap", "not_a_number")


def test_manager_attach_rejects_duplicate_kind():
    mech = _host()
    mgr = _manager(mech)
    ok1 = mgr.attach("signal", "sig", _signal_cfgs([{"name": "a", "duration": 1.0}]))
    ok2 = mgr.attach("signal", "sig", _signal_cfgs([{"name": "a", "duration": 1.0}]))
    assert ok1 is True
    assert ok2 is False
    assert len(mgr._instances["sig"]) == 1
    assert any("already attached" in msg for msg in mech.node.get_logger().warnings)


def test_manager_set_value_applies_and_fires_callback():
    mech = _host(robots=[])
    mgr = _manager(mech)
    batches = []
    mgr.set_change_callback(lambda b: batches.append(list(b)))
    mech._door_runtime["d0"] = _door_runtime("d0")
    gate = GateSemantics.attach(mech, "d0", _gate_cfgs(authorized=[]))
    mgr._instances["d0"] = [gate]
    ok = mgr.set_value("d0", "locked", "false")
    assert ok is True
    assert gate.snapshot().predicates["locked"] is False
    assert any(c.field == "locked" and c.current == "false" for batch in batches for c in batch)


# ---------------------------------------------------------------------------
# regime bus + hooks
# ---------------------------------------------------------------------------


def test_regime_bus_or_of_scripted_instances():
    mech = _host()
    mgr = _manager(mech)
    s1 = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="alarm"), entity="s1")
    s2 = _attach_schedule(mech, _schedule_cfgs([{"start": 50.0, "end": 60.0, "value": "v"}], regime="alarm"), entity="s2")
    mgr._instances["s1"] = [s1]
    mgr._instances["s2"] = [s2]
    mgr.step(5.0)  # s1 active, s2 not
    assert mgr.regime("alarm") is True
    assert mgr.regime("other") is False


def test_trigger_allowed_true_with_no_gate():
    mech = _host()
    mgr = _manager(mech)
    assert mgr.trigger_allowed("any_door", 0.0) is True


def test_elevator_recalled_registers_and_consults_regime():
    """set_recall (the Elevator.recall_on plumbing) drives elevator_recalled."""
    mech = _host()
    mech._elevator_runtime["e"] = _elevator_runtime("e")
    mech._door_runtime["e/door"] = _door_runtime("e/door")
    mgr = _manager(mech)
    mgr.attach("elevator", "e")
    mgr.set_recall("e", "alarm")
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 10.0, "end": 100.0, "value": "v"}], regime="alarm"), entity="fire")
    mgr._instances["fire"] = [sched]
    assert mgr.elevator_recalled("e", 5.0) is False  # regime not yet asserted
    mgr.step(0.0)  # t0 anchors the episode
    mgr.step(5.0)
    assert mgr.regime("alarm") is False  # still before the window
    mgr.step(15.0)
    assert mgr.regime("alarm") is True
    assert mgr.elevator_recalled("e", 15.0) is True
    assert mgr.elevator_recalled("other", 15.0) is False


def test_elevator_recall_not_registered_without_set_recall():
    mech = _host()
    mech._elevator_runtime["e"] = _elevator_runtime("e")
    mech._door_runtime["e/door"] = _door_runtime("e/door")
    mgr = _manager(mech)
    mgr.attach("elevator", "e")
    assert mgr.elevator_recalled("e", 5.0) is False


def test_set_recall_none_clears_registration():
    mech = _host()
    mech._elevator_runtime["e"] = _elevator_runtime("e")
    mech._door_runtime["e/door"] = _door_runtime("e/door")
    mgr = _manager(mech)
    mgr.attach("elevator", "e")
    mgr.set_recall("e", "alarm")
    mgr.set_recall("e", None)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="alarm"), entity="fire")
    mgr._instances["fire"] = [sched]
    mgr.step(5.0)
    assert mgr.elevator_recalled("e", 5.0) is False


def test_fire_alarm_cascade_through_regime_bus():
    """Schedule asserts alarm -> gate unlocks and plate drives the door, all via regime consults."""
    mech = _host(robots=[("robot", (0.5, 0.5))])
    mgr = _manager(mech)
    mech._door_runtime["fire_door"] = _door_runtime("fire_door")
    fire = _attach_schedule(mech, _schedule_cfgs([{"start": 12.0, "end": 999.0, "value": "on"}], regime="alarm"), entity="fire_alarm")
    gate = GateSemantics.attach(mech, "fire_door", _gate_cfgs(authorized=[], unlock_on="alarm"))
    plate = PressurePlateSemantics.attach(mech, "fire_door", _plate_cfgs(position=(0.5, 0.5), radius=1.0, drives="fire_door", press_on="alarm"))
    mgr._instances["fire_alarm"] = [fire]
    mgr._instances["fire_door"] = [gate, plate]

    mgr.step(0.0)  # reset t0 to episode-start
    mgr.step(5.0)  # before alarm
    assert mgr.regime("alarm") is False
    assert mgr.trigger_allowed("fire_door", 5.0) is False  # gate locked, robot unauthorized

    mgr.step(15.0)  # alarm active
    assert mgr.regime("alarm") is True
    assert mgr.trigger_allowed("fire_door", 15.0) is True  # unlock_on forces unlocked
    mech._door_runtime["fire_door"].last_trigger_sim_time = -math.inf
    mgr.apply_plate_drives(15.0)
    assert mech._door_runtime["fire_door"].last_trigger_sim_time == pytest.approx(15.0)


# ---------------------------------------------------------------------------
# support matrix (M2 kind tables)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "sims"),
    [
        (DoorSemantics, {"gazebo", "isaac", "mujoco", "flatsim"}),
        (ElevatorSemantics, {"gazebo", "isaac", "mujoco", "flatsim"}),
        (SignalSemantics, {"gazebo", "isaac", "mujoco", "dummy", "flatsim"}),
        (ScheduleSemantics, {"gazebo", "isaac", "mujoco", "dummy", "flatsim"}),
        (GateSemantics, {"gazebo", "isaac", "mujoco", "flatsim"}),
        (PressurePlateSemantics, {"gazebo", "isaac", "mujoco", "flatsim"}),
        (OccupancyCapSemantics, {"gazebo", "isaac", "mujoco", "flatsim"}),
        (SoundSemantics, {"gazebo", "isaac", "mujoco", "dummy", "flatsim"}),
        (CallerSemantics, {"gazebo", "isaac", "mujoco", "dummy", "flatsim"}),
        (LightSemantics, {"gazebo", "isaac", "mujoco", "dummy"}),
    ],
    ids=lambda value: value.__name__ if isinstance(value, type) else "",
)
def test_support_matrix(kind, sims):
    assert kind.SUPPORTED_SIMS == frozenset(sims)


def test_signal_schedule_attach_on_dummy():
    mech = _host()
    mgr = _manager(mech, sim="dummy")
    mgr.attach("signal", "sig", _signal_cfgs([{"name": "a", "duration": 1.0}]))
    mgr.attach("schedule", "sc", _schedule_cfgs([]))
    assert len(mgr.snapshot()) == 2


def test_position_kinds_skip_dummy():
    mech = _host()
    mgr = _manager(mech, sim="dummy")
    mgr.attach("occupancy_cap", "lobby", _occupancy_cfgs(cap=1), polygon=_SQUARE)
    assert mgr.snapshot() == []
    assert any("unsupported" in msg for msg in mech.node.get_logger().infos)


def test_writable_sets_per_kind():
    assert SignalSemantics.WRITABLE == frozenset({"state"})
    assert ScheduleSemantics.WRITABLE == frozenset({"state", "active"})
    assert GateSemantics.WRITABLE == frozenset({"locked"})
    assert PressurePlateSemantics.WRITABLE == frozenset({"pressed"})
    assert OccupancyCapSemantics.WRITABLE == frozenset({"cap"})
    assert SoundSemantics.WRITABLE == frozenset({"sounding", "volume_db"})
    assert DoorSemantics.WRITABLE == frozenset()
    assert ElevatorSemantics.WRITABLE == frozenset({"target"})


def _light_cfgs(light_on=None, lit=None, dim=None, dead_fraction=None):
    params = {}
    if light_on is not None:
        params["light_on"] = light_on
    cfgs = [
        _MCfg("predicate", "lit", value=lit, params=params),
        _MCfg("state", "dim", value=dim),
    ]
    if dead_fraction is not None:
        cfgs.append(_MCfg("state", "dead_fraction", value=dead_fraction))
    return cfgs


def _attach_light(mech, cfgs, entity="lamp"):
    return LightSemantics.attach(mech, entity, cfgs)


def test_regime_leading_bang_negates():
    mech = _host()
    mgr = _manager(mech)
    assert mgr.regime("r") is False
    assert mgr.regime("!r") is True
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="r"), entity="src")
    mgr._instances["src"] = [sched]
    assert mgr.regime("r") is True
    assert mgr.regime("!r") is False
    assert mgr._regime_stack == set()


def test_light_attach_defaults_lit_and_undimmed():
    mech = _host()
    _manager(mech)
    lamp = _attach_light(mech, _light_cfgs())
    snap = lamp.snapshot()
    assert snap.kind == "light"
    assert snap.predicates == {"lit": True}
    assert snap.continuous == {"dim": 1.0}
    assert lamp.output() == (1.0, 0.0)
    assert lamp.asserts_regime("lit") is False


def test_light_snapshot_lists_only_requested_fields():
    mech = _host()
    _manager(mech)
    lamp = _attach_light(mech, [_MCfg("predicate", "lit")])
    snap = lamp.snapshot()
    assert snap.predicates == {"lit": True}
    assert snap.continuous == {}
    assert snap.discrete == {}


def test_light_lit_follows_light_on_regime_and_its_negation():
    mech = _host()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 10.0, "end": 20.0, "value": "v"}], regime="r"), entity="src")
    follower = _attach_light(mech, _light_cfgs(light_on="r"), entity="follower")
    inverse = _attach_light(mech, _light_cfgs(light_on="!r"), entity="inverse")
    mgr._instances.update({"src": [sched], "follower": [follower], "inverse": [inverse]})
    for now, asserted in ((0.0, False), (5.0, False), (15.0, True), (25.0, False)):
        mgr.step(now)
        assert mgr.regime("r") is asserted
        assert follower.snapshot().predicates["lit"] is asserted
        assert inverse.snapshot().predicates["lit"] is (not asserted)
        assert follower.output() == ((1.0 if asserted else 0.0), 0.0)
        assert inverse.output() == ((0.0 if asserted else 1.0), 0.0)


def test_light_lit_write_overrides_until_regime_flips():
    mech = _host()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 10.0, "end": 20.0, "value": "v"}], regime="r"), entity="src")
    lamp = _attach_light(mech, _light_cfgs(light_on="r"))
    mgr._instances.update({"src": [sched], "lamp": [lamp]})
    mgr.step(0.0)
    assert lamp.snapshot().predicates["lit"] is False
    lamp.set_value("lit", "true")
    assert lamp.snapshot().predicates["lit"] is True
    mgr.step(2.0)
    assert lamp.snapshot().predicates["lit"] is True
    mgr.step(15.0)
    assert lamp.snapshot().predicates["lit"] is True
    mgr.step(25.0)
    assert lamp.snapshot().predicates["lit"] is False


def test_light_lit_write_overrides_negated_regime_until_it_flips():
    mech = _host()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 10.0, "end": 20.0, "value": "v"}], regime="blackout"), entity="src")
    lamp = _attach_light(mech, _light_cfgs(light_on="!blackout"))
    mgr._instances.update({"src": [sched], "lamp": [lamp]})
    mgr.step(0.0)
    assert lamp.snapshot().predicates["lit"] is True
    lamp.set_value("lit", "false")
    mgr.step(2.0)
    assert lamp.snapshot().predicates["lit"] is False
    mgr.step(15.0)
    assert lamp.snapshot().predicates["lit"] is False
    mgr.step(25.0)
    assert lamp.snapshot().predicates["lit"] is True


def test_light_dim_write_in_range_reaches_output_and_snapshot():
    mech = _host()
    _manager(mech)
    lamp = _attach_light(mech, _light_cfgs(dim=0.75))
    assert lamp.snapshot().continuous["dim"] == pytest.approx(0.75)
    assert lamp.output() == pytest.approx((0.75, 0.0))
    for value in ("0", "0.25", "1"):
        lamp.set_value("dim", value)
        assert lamp.snapshot().continuous["dim"] == pytest.approx(float(value))
        assert lamp.output() == pytest.approx((float(value), 0.0))


def test_light_dim_write_rejects_out_of_range_and_non_numeric():
    mech = _host()
    _manager(mech)
    lamp = _attach_light(mech, _light_cfgs(dim=0.75))
    for value in ("-0.1", "1.5", "nan", "inf", "bright", ""):
        with pytest.raises(ValueError, match="malformed value"):
            lamp.set_value("dim", value)
    assert lamp.snapshot().continuous["dim"] == pytest.approx(0.75)
    assert lamp.output() == pytest.approx((0.75, 0.0))


def test_light_output_dim_is_zero_while_unlit():
    mech = _host()
    _manager(mech)
    lamp = _attach_light(mech, _light_cfgs(lit=False, dim=0.5, dead_fraction=0.25))
    assert lamp.snapshot().predicates["lit"] is False
    assert lamp.snapshot().continuous["dim"] == pytest.approx(0.5)
    assert lamp.output() == pytest.approx((0.0, 0.25))
    lamp.set_value("lit", "true")
    assert lamp.output() == pytest.approx((0.5, 0.25))
    lamp.set_value("lit", "false")
    assert lamp.output() == pytest.approx((0.0, 0.25))


def test_light_lit_write_rejects_non_boolean():
    mech = _host()
    _manager(mech)
    lamp = _attach_light(mech, _light_cfgs())
    with pytest.raises(ValueError, match="malformed value"):
        lamp.set_value("lit", "dim")
    assert lamp.snapshot().predicates["lit"] is True


def test_light_dead_fraction_write_rejected_when_not_declared():
    mech = _host()
    _manager(mech)
    lamp = _attach_light(mech, _light_cfgs())
    with pytest.raises(ValueError, match="dead_fraction not declared on this light"):
        lamp.set_value("dead_fraction", "0.5")
    assert "dead_fraction" not in lamp.snapshot().continuous
    assert lamp.output() == (1.0, 0.0)


def test_light_dead_fraction_write_reported_when_declared():
    mech = _host()
    _manager(mech)
    rig = _attach_light(mech, _light_cfgs(dead_fraction=0.25), entity="hall")
    assert rig.snapshot().continuous["dead_fraction"] == pytest.approx(0.25)
    assert rig.output() == pytest.approx((1.0, 0.25))
    for value in ("0", "0.5", "1"):
        rig.set_value("dead_fraction", value)
        assert rig.snapshot().continuous["dead_fraction"] == pytest.approx(float(value))
        assert rig.output() == pytest.approx((1.0, float(value)))


def test_light_dead_fraction_write_rejects_out_of_range_and_non_numeric():
    mech = _host()
    _manager(mech)
    rig = _attach_light(mech, _light_cfgs(dead_fraction=0.25), entity="hall")
    for value in ("-0.01", "1.01", "nan", "half"):
        with pytest.raises(ValueError, match="malformed value"):
            rig.set_value("dead_fraction", value)
    assert rig.snapshot().continuous["dead_fraction"] == pytest.approx(0.25)


def test_light_write_to_unknown_field_rejected():
    mech = _host()
    _manager(mech)
    lamp = _attach_light(mech, _light_cfgs())
    with pytest.raises(ValueError, match="field not writable"):
        lamp.set_value("color", "red")


def test_light_reset_restores_lit_dim_and_dead_fraction():
    mech = _host()
    _manager(mech)
    rig = _attach_light(mech, _light_cfgs(lit=False, dim=0.75, dead_fraction=0.25), entity="hall")
    rig.set_value("lit", "true")
    rig.set_value("dim", "0.5")
    rig.set_value("dead_fraction", "1")
    assert rig.output() == pytest.approx((0.5, 1.0))
    rig.reset()
    snap = rig.snapshot()
    assert snap.predicates["lit"] is False
    assert snap.continuous["dim"] == pytest.approx(0.75)
    assert snap.continuous["dead_fraction"] == pytest.approx(0.25)
    assert rig.output() == pytest.approx((0.0, 0.25))


def test_light_reset_clears_lit_override_under_light_on():
    mech = _host()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 0.0, "end": 100.0, "value": "v"}], regime="r"), entity="src")
    mgr._instances["src"] = [sched]
    lamp = _attach_light(mech, _light_cfgs(light_on="r"))
    mgr._instances["lamp"] = [lamp]
    assert lamp.snapshot().predicates["lit"] is True
    lamp.set_value("lit", "false")
    assert lamp.snapshot().predicates["lit"] is False
    lamp.reset()
    assert lamp.snapshot().predicates["lit"] is True


def test_light_lit_value_with_light_on_raises():
    mech = _host()
    _manager(mech)
    for lit in (True, False):
        with pytest.raises(ValueError, match="exclusive"):
            _attach_light(mech, _light_cfgs(light_on="r", lit=lit))


def test_light_unknown_cfg_name_raises():
    mech = _host()
    _manager(mech)
    with pytest.raises(ValueError, match="unknown field"):
        _attach_light(mech, [*_light_cfgs(), _MCfg("state", "color")])


@pytest.mark.parametrize("sim", ["dummy", "mujoco"])
def test_light_attaches_on_sims_without_gazebo_or_isaac(sim: str):
    mech = _host()
    mgr = _manager(mech, sim=sim)
    assert mgr.attach("light", "lamp", _light_cfgs()) is True
    assert [snap.kind for snap in mgr.snapshot()] == ["light"]
    assert mgr.light_outputs() == {"lamp": (1.0, 0.0)}


def test_manager_light_outputs_lists_exactly_attached_lights():
    mech = _host()
    mgr = _manager(mech)
    assert mgr.light_outputs() == {}
    mgr.attach("schedule", "sc", _schedule_cfgs([]))
    mgr.attach("sound", "snd", _sound_cfgs())
    mgr.attach("light", "lamp", _light_cfgs(dim=0.5))
    mgr.attach("light", "hall", _light_cfgs(lit=False, dead_fraction=0.25))
    assert mgr.light_outputs() == {"lamp": (0.5, 0.0), "hall": (0.0, 0.25)}
    mgr.detach("lamp")
    assert mgr.light_outputs() == {"hall": (0.0, 0.25)}


def test_manager_set_value_light_emits_dim_and_lit_changes():
    mech = _host()
    mgr = _manager(mech)
    batches = []
    mgr.set_change_callback(lambda b: batches.append(list(b)))
    mgr.attach("light", "lamp", _light_cfgs())
    mgr.step(0.0)
    assert mgr.set_value("lamp", "dim", "0.5") is True
    assert mgr.set_value("lamp", "lit", "false") is True
    assert [(c.field, c.current) for batch in batches[1:] for c in batch] == [("dim", "0.5"), ("lit", "false")]
    assert mgr.light_outputs() == {"lamp": (0.0, 0.0)}
    with pytest.raises(ValueError, match="malformed value"):
        mgr.set_value("lamp", "dim", "2")


@pytest.mark.parametrize(
    ("make_mech", "attach", "predicate"),
    [
        (_host, lambda mech: _attach_sound(mech, _sound_cfgs(sound_on="!r"), entity="hum"), "sounding"),
        (lambda: _host(robots=[]), lambda mech: PressurePlateSemantics.attach(mech, "hum", _plate_cfgs(position=(0.0, 0.0), radius=0.1, press_on="!r")), "pressed"),
    ],
    ids=["sound", "plate"],
)
def test_negated_regime_follows_complement(make_mech, attach, predicate):
    mech = make_mech()
    mgr = _manager(mech)
    sched = _attach_schedule(mech, _schedule_cfgs([{"start": 10.0, "end": 20.0, "value": "v"}], regime="r"), entity="src")
    instance = attach(mech)
    mgr._instances.update({"src": [sched], "hum": [instance]})
    for now, asserted in ((0.0, False), (15.0, True), (25.0, False)):
        mgr.step(now)
        assert mgr.regime("r") is asserted
        assert instance.snapshot().predicates[predicate] is (not asserted)


@pytest.mark.parametrize(
    "attach",
    [
        lambda mech: SoundSemantics.attach(mech, "snd", _sound_cfgs(sound_on="!a", regime="a")),
        lambda mech: PressurePlateSemantics.attach(mech, "p", _plate_cfgs(position=(0.0, 0.0), radius=0.1, press_on="!a", regime="a")),
    ],
    ids=["sound", "plate"],
)
def test_self_latch_raises_for_a_negated_trigger(attach):
    with pytest.raises(ValueError, match="self-latch"):
        attach(_host())


def test_regime_negated_consult_cycle_resolves_false():
    mech = _host()
    mgr = _manager(mech)
    a = _attach_sound(mech, _sound_cfgs(sound_on="!y", regime="x"), entity="a")
    b = _attach_sound(mech, _sound_cfgs(sound_on="x", regime="y"), entity="b")
    mgr._instances["a"] = [a]
    mgr._instances["b"] = [b]
    assert mgr.regime("y") is False
    assert mgr.regime("x") is True
    mgr.step(0.0)
    assert len(mgr.snapshot()) == 2
    assert mgr._regime_stack == set()


def _caller(budget_s=300.0):
    from arena_simulation_setup.shared.semantics import parse_semantics

    return CallerSemantics.attach(_host(), "ann", parse_semantics([{"preset": "caller", "params": {"budget_s": budget_s}}]))


def test_a_caller_nobody_finds_reads_the_whole_budget():
    caller = _caller()
    caller.step(100.0)
    caller.step(399.0)
    snap = caller.snapshot()
    assert snap.predicates == {"found": False, "answering": False}
    assert snap.continuous == {"find_s": 300.0}


def test_a_found_caller_keeps_the_time_of_its_first_find():
    caller = _caller()
    caller.step(100.0)
    caller.step(142.5)
    caller.set_value("found", "true")
    caller.step(180.0)
    caller.set_value("found", "true")
    snap = caller.snapshot()
    assert snap.predicates["found"] is True
    assert snap.continuous["find_s"] == 42.5


def test_a_caller_found_right_at_the_start_took_no_time():
    caller = _caller()
    caller.set_value("found", "true")
    assert caller.snapshot().continuous["find_s"] == 0.0


def test_a_reset_caller_is_unfound_and_counts_from_the_new_start():
    caller = _caller()
    caller.step(100.0)
    caller.set_value("answering", "true")
    caller.set_value("found", "true")
    caller.reset()
    assert caller.snapshot().predicates == {"found": False, "answering": False}
    assert caller.snapshot().continuous["find_s"] == 300.0
    caller.step(500.0)
    caller.step(507.0)
    caller.set_value("found", "true")
    assert caller.snapshot().continuous["find_s"] == 7.0


def test_the_find_time_of_a_caller_is_not_writable():
    with pytest.raises(ValueError, match="not writable"):
        _caller().set_value("find_s", "1.0")


def test_a_find_after_the_budget_reads_no_worse_than_a_miss():
    caller = _caller(budget_s=300.0)
    caller.step(100.0)
    caller.step(400.8)
    caller.set_value("found", "true")
    assert caller.snapshot().continuous["find_s"] == 300.0


def test_a_find_without_a_budget_keeps_its_time():
    caller = _caller(budget_s=-1.0)
    caller.step(100.0)
    caller.step(400.8)
    caller.set_value("found", "true")
    assert caller.snapshot().continuous["find_s"] == pytest.approx(300.8)
