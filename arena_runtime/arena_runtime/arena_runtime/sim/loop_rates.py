"""Loop periods of a simulator (physics step, render frame, ROS exchange) and their best-effort resolution against its constraints."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping

KEYS = ('physics', 'render', 'ros')
LAUNCH_KEY = 'sim.dt'
_SEARCH = 3


@dataclasses.dataclass(frozen=True)
class LoopRates:
    """Periods in seconds: physics step, render frame and ROS exchange."""

    physics: float
    render: float
    ros: float


@dataclasses.dataclass(frozen=True)
class LoopConstraints:
    """Default periods of a simulator, `chain` finest to coarsest each a whole multiple of the one before (None = one loop), `odd_frame` an odd number of physics steps per render frame, `fixed` unchangeable after start."""

    defaults: LoopRates
    chain: tuple[str, ...] | None = None
    odd_frame: bool = False
    fixed: bool = False


def requested(shared: float, physics: float, render: float, ros: float) -> dict[str, float]:
    """The periods a launch asked for, `shared` filling every one left at 0."""
    out: dict[str, float] = {}
    for key, value in zip(KEYS, (physics, render, ros), strict=True):
        period = value or shared
        if not period:
            continue
        if not (period > 0.0 and math.isfinite(period)):
            raise ValueError(f'{LAUNCH_KEY}.{key}:={period} is not a positive number of seconds')
        out[key] = period
    return out


def _closest(candidates: list[float], wanted: float) -> float:
    return min(candidates, key=lambda value: (abs(math.log(value / wanted)), value))


def _multiples(base: float, wanted: float) -> list[float]:
    center = max(1, round(wanted / base))
    return [base * k for k in range(max(1, center - _SEARCH), center + _SEARCH + 1)]


def _divisions(top: float, wanted: float) -> list[float]:
    center = max(1, round(top / wanted))
    return [top / m for m in range(max(1, center - _SEARCH), center + _SEARCH + 1)]


def _between(low: float, high: float) -> list[float]:
    count = max(1, round(high / low))
    return [low * k for k in range(1, count + 1) if count % k == 0]


def _ratio(high: float, low: float) -> int:
    return max(1, round(high / low))


def _one_loop(name: str, wanted: Mapping[str, float], constraints: LoopConstraints) -> tuple[LoopRates, list[str]]:
    key = next((key for key in KEYS if key in wanted), None)
    period = constraints.defaults.physics if key is None else wanted[key]
    notes = [f'{name} runs one loop, {LAUNCH_KEY}.{other} {wanted[other]!r} follows {LAUNCH_KEY}.{key} {period!r}' for other in KEYS if other in wanted and not math.isclose(wanted[other], period, rel_tol=1e-6)]
    return LoopRates(physics=period, render=period, ros=period), notes


def resolve(name: str, wanted: Mapping[str, float], constraints: LoopConstraints) -> tuple[LoopRates, list[str]]:
    """Periods that honor wanted best effort under constraints, priority physics, render, ros, and a note on every period that moved."""
    if constraints.fixed:
        notes = [f'{name} cannot change its loop periods after start, {LAUNCH_KEY}.{key} {wanted[key]!r} keeps {getattr(constraints.defaults, key)!r}' for key in KEYS if key in wanted and not math.isclose(wanted[key], getattr(constraints.defaults, key), rel_tol=1e-6)]
        return constraints.defaults, notes
    chain = constraints.chain
    if chain is None:
        return _one_loop(name, wanted, constraints)

    fixed: dict[str, float] = {}

    def odd_frame(key: str, value: float) -> bool:
        if not constraints.odd_frame:
            return True
        if key == 'render' and 'physics' in fixed:
            return _ratio(value, fixed['physics']) % 2 == 1
        if key == 'physics' and 'render' in fixed:
            return _ratio(fixed['render'], value) % 2 == 1
        return True

    def place(key: str, value: float) -> float:
        position = chain.index(key)
        lower = [fixed[other] for other in chain[:position] if other in fixed]
        upper = [fixed[other] for other in chain[position + 1 :] if other in fixed]
        if lower and upper:
            candidates = _between(max(lower), min(upper))
        elif lower:
            candidates = _multiples(max(lower), value)
        elif upper:
            candidates = _divisions(min(upper), value)
        else:
            candidates = [value]
        return _closest([candidate for candidate in candidates if odd_frame(key, candidate)] or candidates, value)

    rule = f'{name} needs each of {" | ".join(chain)} a whole multiple of the one before'
    if constraints.odd_frame:
        rule += ' and an odd number of physics steps per render frame'
    notes: list[str] = []
    for key in KEYS:
        if key in wanted:
            fixed[key] = place(key, wanted[key])
            if not math.isclose(fixed[key], wanted[key], rel_tol=1e-6):
                notes.append(f'{LAUNCH_KEY}.{key} {wanted[key]!r} adjusted to {fixed[key]!r}: {rule}, priority physics, render, ros')
    for key in KEYS:
        if key not in fixed:
            default = getattr(constraints.defaults, key)
            fixed[key] = place(key, default)
            if not math.isclose(fixed[key], default, rel_tol=1e-6):
                notes.append(f'{LAUNCH_KEY}.{key} derived as {fixed[key]!r} instead of {default!r} to fit the given periods: {rule}')
    return LoopRates(**fixed), notes


def satisfies(rates: LoopRates, constraints: LoopConstraints) -> bool:
    """True when rates meet every constraint."""
    if constraints.fixed:
        return rates == constraints.defaults
    if constraints.chain is None:
        return math.isclose(rates.physics, rates.render) and math.isclose(rates.physics, rates.ros)
    values = [getattr(rates, key) for key in constraints.chain]
    nested = all(math.isclose(high / low, round(high / low), rel_tol=1e-9) and high >= low * (1.0 - 1e-9) for low, high in zip(values, values[1:], strict=False))
    return nested and not (constraints.odd_frame and _ratio(rates.render, rates.physics) % 2 == 0)
