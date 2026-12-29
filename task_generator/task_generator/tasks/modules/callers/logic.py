"""Who sounds when in a search: each person's own calls, the robots' call-outs and the answers to them."""

import random
from collections.abc import Collection, Sequence

import attrs
from arena_simulation_setup.tree.World.Scenario import RANDOM_DELAY, Caller


@attrs.frozen
class Sounding:
    """The sounds that are on and the persons whose sound is on for an answer."""

    sounding: frozenset[str]
    answering: frozenset[str]


@attrs.define
class _CallOut:
    started: float
    heard_by: set[str] = attrs.field(factory=set)


@attrs.define(kw_only=True)
class Voices:
    """The persons and call-outs of one episode, ticked on episode seconds."""

    callers: Sequence[Caller]
    callouts: Sequence[str]
    seed: int
    callout_s: float = 2.0
    callout_every_s: float = 0.0  # each robot calls out this often, 0 = only when switched on from outside
    _rngs: dict[str, random.Random] = attrs.field(init=False)
    _open: dict[str, _CallOut] = attrs.field(factory=dict, init=False)
    _answers: dict[str, float] = attrs.field(factory=dict, init=False)  # person -> start of the pending or running answer
    _due: dict[str, float] = attrs.field(init=False)

    def __attrs_post_init__(self) -> None:
        self._rngs = {caller.person: random.Random(f"{self.seed}:{caller.person}") for caller in self.callers}
        every = self.callout_every_s
        self._due = {name: every * (1.0 + index / len(self.callouts)) for index, name in enumerate(self.callouts)} if every > 0.0 else {}

    def delay(self, person: str) -> float | None:
        """Seconds from the end of a call-out to the person's answer, drawn anew for a random one, None when they never answer."""
        caller = next(caller for caller in self.callers if caller.person == person)
        if caller.answer_delay_s == RANDOM_DELAY:
            return self._rngs[person].uniform(0.0, caller.period_s)
        return caller.answer_delay_s

    def hear(self, person: str, callout: str) -> None:
        """Note that the person hears a call-out that is sounding."""
        if callout in self._open:
            self._open[callout].heard_by.add(person)

    def tick(self, t: float, *, sounding: Collection[str], found: Collection[str]) -> Sounding:
        """What sounds from t on, given the sounds that are on and the persons found by now."""
        for name in self.callouts:
            self._tick_callout(name, t, sounding=name in sounding)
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
            del self._open[name]
            self._schedule_answers(callout.heard_by, min(t, over))
            return
        due = self._due.get(name)
        if due is not None and t >= due:
            self._due[name] = due + self.callout_every_s
            sounding = True
        if sounding:
            self._open[name] = _CallOut(started=t)

    def _schedule_answers(self, heard_by: Collection[str], ended: float) -> None:
        for caller in self.callers:
            if caller.person not in heard_by or caller.person in self._answers:
                continue
            delay = self.delay(caller.person)
            if delay is not None:
                self._answers[caller.person] = ended + delay
