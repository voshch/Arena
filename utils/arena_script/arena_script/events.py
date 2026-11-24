from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence

import attrs
from arena_simulation_setup.shared.conditions import render_node
from arena_simulation_setup.shared.judge import NodeMonitor, Sample, Zones
from arena_simulation_setup.shared.ref import Action, Event, Go, Stop

BRAKE, HOLD, GO = "brake", "stop", "go"
UNRESOLVED_S = 2.0
Block = tuple[str, float, NodeMonitor | None]


@attrs.frozen
class Fired:
    """One event that fired, with its sim time, index in the block and rendered trigger."""

    t: float
    index: int
    text: str


class EventRunner:
    """Fires the events of a ref block in authored order into a FIFO queue and runs its Stop and Go blocks."""

    def __init__(self, events: Sequence[Event]) -> None:
        self._events = tuple(events)
        self._monitors = [None if (node := event.when_node) is None else NodeMonitor(node, "robot") for event in self._events]
        self.reset(0.0)

    def reset(self, t: float) -> None:
        self._t0 = t
        self._fired: list[Fired] = []
        self._done = [False] * len(self._events)
        for monitor in self._monitors:
            if monitor is not None:
                monitor.reset()
        self._queue: deque[Action] = deque()
        self._block: Block | None = None
        self._unknown: dict[int, float] = {}
        self._block_unknown: float | None = None
        self._t = t

    @property
    def fired(self) -> tuple[Fired, ...]:
        return tuple(self._fired)

    @property
    def holding(self) -> bool:
        """Whether a stop block is braking or holding."""
        return self._block is not None and self._block[0] in (BRAKE, HOLD)

    @property
    def finished(self) -> bool:
        """Whether every event fired and nothing is queued or blocking."""
        return all(self._done) and not self._queue and self._block is None

    @property
    def total(self) -> int:
        return len(self._events)

    @property
    def unresolved(self) -> tuple[str, ...]:
        """Conditions whose inputs have been missing for UNRESOLVED_S."""
        texts = [render_node(monitor.node) for i, since in self._unknown.items() if self._t - since >= UNRESOLVED_S and (monitor := self._monitors[i]) is not None]
        if self._block is not None and self._block[2] is not None and self._block_unknown is not None and self._t - self._block_unknown >= UNRESOLVED_S:
            texts.append(render_node(self._block[2].node))
        return tuple(texts)

    def fire(self, sample: Sample, zones: Zones) -> None:
        self._t = sample.t
        for i, event in enumerate(self._events):
            if self._done[i]:
                continue
            monitor = self._monitors[i]
            if monitor is not None:
                verdict = monitor.step(sample, zones)
                holds = verdict is True
                if verdict is None:
                    self._unknown.setdefault(i, sample.t)
                else:
                    self._unknown.pop(i, None)
                text = render_node(monitor.node) if holds else ""
            else:
                assert event.at is not None
                holds = sample.t - self._t0 >= event.at
                text = f"at {event.at:g}"
            if holds:
                self._done[i] = True
                self._queue.extend(event.do)
                self._fired.append(Fired(sample.t, i, text))

    def advance(self, sample: Sample, zones: Zones, apply: Callable[[Action], None], *, settled: bool = True) -> None:
        """Release a finished block and run queued actions until one blocks, `settled` says whether a brake has come to rest."""
        while True:
            if self._block is not None:
                kind, until, monitor = self._block
                if kind == BRAKE:
                    if not settled:
                        return
                    self._block = (HOLD, sample.t + until, None)
                    continue
                verdict = monitor.step(sample, zones) if monitor is not None else sample.t >= until
                if verdict is not None:
                    self._block_unknown = None
                elif self._block_unknown is None:
                    self._block_unknown = sample.t
                if verdict is not True:
                    return
                self._block = None
            if not self._queue:
                return
            action = self._queue.popleft()
            if isinstance(action, Go):
                self._block = (GO, sample.t + action.seconds, None)
            elif isinstance(action, Stop):
                node = action.until_node
                if node is not None:
                    self._block = (HOLD, math.inf, NodeMonitor(node, "robot"))
                else:
                    self._block = (BRAKE, float(action.seconds or 0.0), None)
            else:
                apply(action)
