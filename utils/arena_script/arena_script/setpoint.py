from __future__ import annotations

from collections.abc import Callable

from arena_simulation_setup.shared.judge import Sample, Zones
from arena_simulation_setup.shared.ref import Action, Set, SetpointRef

from arena_script.events import EventRunner, Fired


class Sequencer:
    """Runs the events of a gripper or lift ref block, each set action goes to the callback."""

    def __init__(self, ref: SetpointRef) -> None:
        self._events = EventRunner(ref.events)
        self._t0 = 0.0
        self._t = 0.0

    def begin(self, t: float) -> None:
        self._events.reset(t)
        self._t0 = self._t = t

    @property
    def done(self) -> bool:
        return self._events.finished

    @property
    def clock(self) -> float:
        return self._t - self._t0

    @property
    def progress(self) -> float:
        if self._events.total == 0:
            return 1.0
        return len(self._events.fired) / self._events.total

    @property
    def fired(self) -> tuple[Fired, ...]:
        return self._events.fired

    @property
    def unresolved(self) -> tuple[str, ...]:
        return self._events.unresolved

    def step(self, sample: Sample, zones: Zones, send: Callable[[float | str], None]) -> None:
        self._t = sample.t
        self._events.fire(sample, zones)

        def apply(action: Action) -> None:
            if isinstance(action, Set):
                send(action.value)

        self._events.advance(sample, zones, apply)
