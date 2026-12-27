"""The humansim bridge rig releases its threads however its start ends."""

from __future__ import annotations

import threading

import pytest

pytest.importorskip("rclpy")

from humansim_bridge_rig import BridgeRig

from arena_runtime.sim.dummy_simulator import DummySimulator


class _RefusingSimulator(DummySimulator):
    def __init__(self, **_kwargs: object) -> None:
        raise RuntimeError("simulator refused to start")


def test_a_rig_whose_start_fails_leaves_no_thread_behind() -> None:
    before = set(threading.enumerate())

    with pytest.raises(RuntimeError, match="simulator refused to start"), BridgeRig(simulator=_RefusingSimulator):
        pass

    assert set(threading.enumerate()) - before == set()


def test_rigs_opened_one_after_another_leave_no_thread_behind() -> None:
    before = set(threading.enumerate())

    for _ in range(3):
        with BridgeRig() as rig:
            assert rig.node.get_name().startswith("humansim_rig_")

    assert set(threading.enumerate()) - before == set()
