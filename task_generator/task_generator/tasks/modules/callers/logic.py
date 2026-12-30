"""Who sounds when in a search: each person's own calls, the robots' call-outs and the answers to them."""

from collections.abc import Collection, Mapping, Sequence

import attrs
import numpy as np
from arena_simulation_setup.tree.World.Scenario import RANDOM_DELAY, Caller

REPORT_GRACE_S = 1.0  # a hearing report this long after a call-out is still about it


@attrs.frozen
class Sounding:
    """The sounds that are on and the persons whose sound is on for an answer."""

    sounding: frozenset[str]
    answering: frozenset[str]


@attrs.define
class _CallOut:
    started: float
    ended: float = 0.0
    heard_by: set[str] = attrs.field(factory=set)
    asked: set[str] = attrs.field(factory=set)  # those of them whose answer is decided


@attrs.define(kw_only=True)
class Voices:
    """The persons and call-outs of one episode, ticked on episode seconds."""

    callers: Sequence[Caller]
    callouts: Sequence[str]
    draws: Mapping[str, np.random.Generator]  # per person, for the random delays
    callout_s: float = 2.0
    callout_every_s: float = 0.0  # each robot calls out this often, 0 = only when switched on from outside
    _open: dict[str, _CallOut] = attrs.field(factory=dict, init=False)
    _over: dict[str, _CallOut] = attrs.field(factory=dict, init=False)  # ended less than REPORT_GRACE_S ago
    _answers: dict[str, float] = attrs.field(factory=dict, init=False)  # person -> start of the pending or running answer
    _due: dict[str, float] = attrs.field(init=False)

    def __attrs_post_init__(self) -> None:
        every = self.callout_every_s
        if 0.0 < every <= self.callout_s:
            raise ValueError(f"callout_every_s {every:g} must be longer than a call-out of {self.callout_s:g} s")
        self._due = {name: every * (1.0 + index / len(self.callouts)) for index, name in enumerate(self.callouts)} if every > 0.0 else {}

    def delay(self, person: str) -> float | None:
        """Seconds from the end of a call-out to the person's answer, drawn anew for a random one, None when they never answer."""
        caller = next(caller for caller in self.callers if caller.person == person)
        if caller.answer_delay_s == RANDOM_DELAY:
            return float(self.draws[person].uniform(0.0, caller.period_s))
        return caller.answer_delay_s

    def hear(self, person: str, callout: str) -> None:
        """Note that the person hears a call-out that is sounding or just ended."""
        heard = self._open.get(callout) or self._over.get(callout)
        if heard is not None:
            heard.heard_by.add(person)

    def tick(self, t: float, *, sounding: Collection[str], found: Collection[str]) -> Sounding:
        """What sounds from t on, given the sounds that are on and the persons found by now."""
        for name in self.callouts:
            self._tick_callout(name, t, sounding=name in sounding)
        self._schedule_answers(t)
        on: set[str] = set(self._open)
        answering: set[str] = set()
        for caller in self.callers:
            start = self._answers.get(caller.person)
            if start is not None and t >= start + caller.on_s:
                del self._answers[caller.person]
                start = None
            if caller.person in found:
                continue
            if start is not None and t >= start:
                answering.add(caller.person)
            calls = t >= caller.offset_s and (t - caller.offset_s) % caller.period_s < caller.on_s
            if calls or caller.person in answering:
                on.add(caller.sound)
        return Sounding(sounding=frozenset(on), answering=frozenset(answering))

    def _tick_callout(self, name: str, t: float, *, sounding: bool) -> None:
        callout = self._open.get(name)
        if callout is not None:
            over = callout.started + self.callout_s
            if sounding and t < over:
                return
            callout.ended = min(t, over)
            self._over[name] = self._open.pop(name)
            return
        due = self._due.get(name)
        if due is not None and t >= due:
            self._due[name] = due + self.callout_every_s
            sounding = True
        if sounding:
            self._over.pop(name, None)
            self._open[name] = _CallOut(started=t)

    def _schedule_answers(self, t: float) -> None:
        for callout in self._over.values():
            for caller in self.callers:
                if caller.person not in callout.heard_by - callout.asked:
                    continue
                callout.asked.add(caller.person)
                delay = self.delay(caller.person) if caller.person not in self._answers else None
                if delay is not None:
                    self._answers[caller.person] = max(callout.ended + delay, t)
        self._over = {name: callout for name, callout in self._over.items() if t < callout.ended + REPORT_GRACE_S}
