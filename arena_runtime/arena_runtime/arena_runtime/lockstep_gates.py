"""ROS-free lockstep bookkeeping: channel specs, the per-caller registry and one run's gate ledger.
Ledger times are sim seconds, `now` relative to the run's `base`, observed stamps absolute."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Collection, Iterable, Mapping, Sequence

_NS = 1_000_000_000

CLOCK_TOLERANCE_S = 1e-7
"""Sim times this close are one instant, stamps and the clock are rounded to whole nanoseconds."""


@dataclasses.dataclass(frozen=True)
class ChannelSpec:
    name: str
    topic_template: str
    type_name: str
    period_s: float
    hard: bool
    exact: bool = False

    def __post_init__(self) -> None:
        if not (self.period_s > 0.0 and math.isfinite(self.period_s)):
            raise ValueError(f"lockstep channel {self.name!r}: period must be finite and > 0")


def parse_channel_entry(entry: str) -> ChannelSpec:
    """`name|topic|type|period_s|role`. Type resolution is the caller's job."""
    try:
        name, topic, type_name, period_s, role = entry.split('|')
    except ValueError as e:
        raise ValueError(f"lockstep channel {entry!r}: expected name|topic|type|period_s|role") from e
    if role not in ('hard', 'soft'):
        raise ValueError(f"lockstep channel {name!r}: unknown role {role!r}")
    try:
        period = float(period_s)
    except ValueError as e:
        raise ValueError(f"lockstep channel {name!r}: bad period {period_s!r}") from e
    return ChannelSpec(name=name, topic_template=topic, type_name=type_name, period_s=period, hard=role == 'hard')


def env_match(reg_env: str, env: str) -> bool:
    a = reg_env.strip('/')
    b = env.strip('/')
    return a == b or a.startswith(b + '/') or b.startswith(a + '/')


def step_slice(target_rtf: float, dt: float) -> float:
    """Ungated step size: 5% of a target-rtf second, clamped to [dt, 1.0], a full second when unbounded."""
    if target_rtf <= 0.0:
        return 1.0
    return min(max(target_rtf * 0.05, dt), 1.0)


class Pacer:
    """Wall schedule of a paced run that repays an overrun from later slack, up to `max_debt` wall seconds."""

    def __init__(self, rtf: float, max_debt: float, wall: float) -> None:
        self.rtf = rtf
        self.max_debt = max_debt
        self.anchor = wall
        self.advanced = 0.0

    def delay(self, advanced: float, wall: float) -> float:
        """Wall seconds to sleep after `advanced` more sim seconds, read at `wall`."""
        self.advanced += advanced
        lag = self.anchor + self.advanced / self.rtf - wall
        if lag < -self.max_debt:
            self.anchor -= lag + self.max_debt
            lag = -self.max_debt
        return max(lag, 0.0)


@dataclasses.dataclass(frozen=True)
class Registration:
    env: str
    channels: tuple[ChannelSpec, ...]


class ChannelRegistry:
    """Per-caller registrations. Every mutation bumps `version` so a blocked gate can re-filter."""

    def __init__(self) -> None:
        self._entries: dict[str, Registration] = {}
        self.version = 0

    def items(self) -> Iterable[tuple[str, Registration]]:
        return self._entries.items()

    def register(self, caller: str, env: str, channels: Sequence[ChannelSpec]) -> None:
        """Replace the caller's registration, empty channels clears it."""
        if not caller:
            raise ValueError("lockstep register: caller must be nonempty")
        if channels:
            self._entries[caller] = Registration(env=env, channels=tuple(channels))
        else:
            self._entries.pop(caller, None)
        self.version += 1

    def drop_env(self, env: str) -> list[str]:
        """Drop every registration owned by a despawned env, returning the dropped callers."""
        dropped = [caller for caller, reg in self._entries.items() if reg.env and env_match(reg.env, env)]
        for caller in dropped:
            del self._entries[caller]
        if dropped:
            self.version += 1
        return dropped

    def drop_callers(self, namespace: str) -> list[str]:
        """Drop every registration whose caller lies under a namespace, returning the dropped callers."""
        prefix = namespace.rstrip('/')
        if not prefix:
            raise ValueError("lockstep drop: namespace must be nonempty")
        dropped = [caller for caller in self._entries if caller == prefix or caller.startswith(prefix + '/')]
        for caller in dropped:
            del self._entries[caller]
        if dropped:
            self.version += 1
        return dropped

    def env_of(self, topic: str) -> str:
        """Env of the first registration that names this topic, empty when none binds one."""
        return next((reg.env for reg in self._entries.values() for spec in reg.channels if spec.topic_template == topic), '')

    def desired(self, env_ids: Iterable[int], skip: Iterable[str] = ()) -> dict[str, tuple[ChannelSpec, str]]:
        """Union of all registrations keyed by resolved topic, first registrant wins, without the registrations of envs in `skip`."""
        ids = list(env_ids)
        skipped = list(skip)
        desired: dict[str, tuple[ChannelSpec, str]] = {}
        for reg in self._entries.values():
            if reg.env and any(env_match(reg.env, env) for env in skipped):
                continue
            for spec in reg.channels:
                if not reg.env and '{env}' in spec.topic_template:
                    for env_id in ids:
                        topic = spec.topic_template.replace('{env}', f'env_{env_id}')
                        desired.setdefault(topic, (spec, f"{spec.name}/env_{env_id}"))
                else:
                    desired.setdefault(spec.topic_template, (spec, spec.name))
        return desired


@dataclasses.dataclass
class Channel:
    spec: ChannelSpec
    name: str
    topic: str
    period: float
    next_due: float
    latest_stamp: float | None = None
    heard: tuple[float, float] | None = None
    skipped: bool = False

    @property
    def hard(self) -> bool:
        return self.spec.hard


def channel_label(channel: Channel, env: str) -> str:
    return f"{channel.name} ({f'env {env}, ' if env else ''}{channel.topic})"


def describe_publishers(publishers: Sequence[str]) -> str:
    return f"publisher {', '.join(publishers)} in the ROS graph" if publishers else 'no publisher in the ROS graph'


def describe_silence(channel: Channel, env: str, needed: float, wall: float, publishers: Sequence[str]) -> str:
    """What the runtime sees of a channel it waits on, `channel.heard` is its last absolute stamp and the wall time of its arrival."""
    last = 'nothing received since it registered' if channel.heard is None else f'last stamp {channel.heard[0]:.3f}s received {wall - channel.heard[1]:.0f}s ago'
    return f"{channel_label(channel, env)}: {last}, needs a stamp after {needed:.3f}s, {describe_publishers(publishers)}"


@dataclasses.dataclass
class ChannelCount:
    name: str
    due: int = 0
    received: int = 0


class GateLedger:
    def __init__(self, dt: float, base: float) -> None:
        self.dt = dt
        self.base = base
        self.now = 0.0
        self.clock_lag = 0.0
        self.channels: dict[str, Channel] = {}
        self.gated_ticks = 0
        self.counts: dict[str, ChannelCount] = {}

    @property
    def tick(self) -> float:
        return self.base + self.now

    def rebase(self, sim_now: float) -> float:
        """Re-anchor on the sim clock in either direction, every window restarts from the
        new now. Returns the drift absorbed, 0.0 within half a step."""
        drift = (sim_now - self.base) - self.now
        if abs(drift) <= self.dt / 2.0:
            return 0.0
        self.now += drift
        self.clock_lag = 0.0
        for ch in self.channels.values():
            if drift < 0.0:
                ch.latest_stamp = None
            self._restart(ch)
        return drift

    def _restart(self, ch: Channel) -> None:
        """Due one period from now, an exact channel one period from a stamp still within it."""
        ch.next_due = self.now + ch.period
        if ch.spec.exact and ch.latest_stamp is not None and self.now < ch.latest_stamp + ch.period < ch.next_due:
            ch.next_due = ch.latest_stamp + ch.period

    def refresh(self, desired: Mapping[str, tuple[ChannelSpec, str]]) -> tuple[list[Channel], list[Channel]]:
        """Reconcile against the desired set, returning (removed, added) for the subscription owner."""
        removed = [self.channels.pop(topic) for topic, ch in list(self.channels.items()) if desired.get(topic) != (ch.spec, ch.name)]
        added: list[Channel] = []
        for topic, (spec, display) in desired.items():
            if topic in self.channels:
                continue
            # raw period, floored to one sim step
            period = max(spec.period_s, self.dt)
            channel = Channel(spec=spec, name=display, topic=topic, period=period, next_due=self.now + period)
            self.channels[topic] = channel
            self.counts.setdefault(topic, ChannelCount(name=display)).name = display
            added.append(channel)
        return removed, added

    def _steps(self, seconds: float) -> int:
        """Whole steps that reach `seconds` from now."""
        return math.ceil((seconds - CLOCK_TOLERANCE_S) / self.dt)

    def next_delta(self) -> float:
        """Sim seconds to the next tick in whole steps, at least one: the earliest due channel's step, moved on to each later due while every channel it passes is still within its period past the fastest active period and not exact."""
        channels = sorted(self.active(), key=lambda ch: ch.next_due)
        fastest = min(ch.period for ch in channels)
        steps = 0
        deadline = math.inf
        for ch in channels:
            due = max(self._steps(ch.next_due - self.now), 1)
            if steps and due > deadline:
                break
            steps = due
            slack = math.floor((ch.next_due + ch.period - fastest - self.now + CLOCK_TOLERANCE_S) / self.dt)
            deadline = min(deadline, due if ch.spec.exact else max(due, slack))
        return steps * self.dt

    def advance(self, seconds: float) -> None:
        self.now += seconds
        self.clock_lag = 0.0

    def sync_clock(self, sim_now: float) -> None:
        """Gate this tick against the sim clock where it trails the ledger by under half a step."""
        lag = self.tick - sim_now
        self.clock_lag = lag if 0.0 < lag < self.dt / 2.0 else 0.0

    def steps_to(self, target: float) -> int:
        """Whole steps from the tick to the absolute sim time `target`, none at or past it."""
        return max(self._steps(target - self.tick), 0)

    def due(self) -> list[Channel]:
        return [ch for ch in self.active() if ch.next_due <= self.now + CLOCK_TOLERANCE_S]

    def active(self) -> list[Channel]:
        return [ch for ch in self.channels.values() if not ch.skipped]

    def skip(self, topics: Collection[str]) -> None:
        """Leave the channels of `topics` out of gating, still subscribed and observed, a channel gated again is due one period from now."""
        for topic, ch in self.channels.items():
            skipped = topic in topics
            if ch.skipped and not skipped:
                self._restart(ch)
            ch.skipped = skipped

    def needed(self, channel: Channel) -> float:
        """Absolute sim time the channel's next stamp has to lie past."""
        return self.tick - self.clock_lag - channel.period

    def covers(self, channel: Channel) -> bool:
        """Latest stamp within one period of the tick as the clock shows it, at clock resolution, an exact channel's by more than the rounding of the clock."""
        if channel.latest_stamp is None:
            return False
        if channel.spec.exact:
            return channel.latest_stamp > self.now - self.clock_lag - channel.period + CLOCK_TOLERANCE_S
        return round(channel.latest_stamp * _NS) > round((self.now - self.clock_lag - channel.period) * _NS)

    def observe(self, channel: Channel, stamp: float) -> None:
        latest = stamp - self.base
        repeated = latest == channel.latest_stamp
        channel.latest_stamp = latest
        if channel.spec.exact and not repeated:
            self._restart(channel)
        self.counts[channel.topic].received += 1

    def waiting(self, channels: Iterable[Channel]) -> list[Channel]:
        return [ch for ch in channels if not self.covers(ch)]

    def complete(self, channels: Iterable[Channel]) -> None:
        """Schedule each served channel's next due from its latest stamp, or from its due when the tick came a step or more past it."""
        gated = False
        for ch in channels:
            if ch.hard and ch.latest_stamp is not None and ch.latest_stamp + ch.period > self.now:
                late = self.now - ch.next_due >= self.dt - CLOCK_TOLERANCE_S
                ch.next_due = (min(ch.latest_stamp, ch.next_due) if late else ch.latest_stamp) + ch.period
            else:
                ch.next_due += ch.period
            self.counts[ch.topic].due += 1
            gated = gated or ch.hard
        if gated:
            self.gated_ticks += 1
