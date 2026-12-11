"""Loop periods of a simulator (physics step, render frame, ROS exchange) and their best-effort resolution against its constraints."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping

KEYS = ('physics', 'render', 'ros')
LAUNCH_KEY = 'sim.dt'
DEFAULT_ROS = 0.02
_MIN_PERIOD = 1e-6
_SEARCH = 3


@dataclasses.dataclass(frozen=True)
class LoopRates:
    """Periods in seconds: physics step, render frame and ROS exchange."""

    physics: float
    render: float
    ros: float


@dataclasses.dataclass(frozen=True)
class LoopConstraints:
    """Default periods of a simulator, `chain` finest to coarsest each a whole multiple of the one before (None = physics and render in one loop, ros any period from the physics step up), `odd_frame` an odd number of physics steps per render frame, `fixed` physics and render unchangeable after start."""

    defaults: LoopRates
    chain: tuple[str, ...] | None = None
    odd_frame: bool = False
    fixed: bool = False


def requested(shared: float | None, physics: float | None, render: float | None, ros: float | None) -> dict[str, float]:
    """The periods a launch asked for, `shared` filling every one left unset, 0 = every physics step."""
    for name, value in ((LAUNCH_KEY, shared), *zip((f'{LAUNCH_KEY}.{key}' for key in KEYS), (physics, render, ros), strict=True)):
        if value is None:
            continue
        if not (value >= 0.0 and math.isfinite(value)):
            raise ValueError(f'{name}:={value} is not a number of seconds')
        if 0.0 < value < _MIN_PERIOD:
            raise ValueError(f'{name}:={value} is below the shortest period {_MIN_PERIOD} s')
        if value == 0.0 and name in (LAUNCH_KEY, f'{LAUNCH_KEY}.physics'):
            raise ValueError(f'{name}:=0 is not a period, leave it empty for the simulator default')
    given = {key: shared if value is None else value for key, value in zip(KEYS, (physics, render, ros), strict=True)}
    return {key: value for key, value in given.items() if value is not None}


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
    return [low * k for d in range(1, math.isqrt(count) + 1) if count % d == 0 for k in {d, count // d}]


def _ratio(high: float, low: float) -> int:
    return max(1, round(high / low))


def _one_loop(name: str, wanted: Mapping[str, float], constraints: LoopConstraints) -> tuple[LoopRates, list[str]]:
    loop = {key: wanted[key] for key in ('physics', 'render') if wanted.get(key)}
    if constraints.fixed:
        period = constraints.defaults.physics
        notes = [f'{name} cannot change its loop periods after start, {LAUNCH_KEY}.{key} {value!r} keeps {period!r}' for key, value in loop.items() if not math.isclose(value, period, rel_tol=1e-6)]
    else:
        key = next(iter(loop), 'physics')
        period = loop.get(key, constraints.defaults.physics)
        notes = [f'{name} runs one loop, {LAUNCH_KEY}.{other} {value!r} follows {LAUNCH_KEY}.{key} {period!r}' for other, value in loop.items() if not math.isclose(value, period, rel_tol=1e-6)]
    ros = wanted.get('ros', constraints.defaults.ros)
    if wanted.get('ros') and ros < period * (1.0 - 1e-6):
        notes.append(f'{LAUNCH_KEY}.ros {ros!r} adjusted to {period!r}: {name} exchanges with ROS at most once per physics step')
    return LoopRates(physics=period, render=period, ros=max(ros, period)), notes


def resolve(name: str, wanted: Mapping[str, float], constraints: LoopConstraints) -> tuple[LoopRates, list[str]]:
    """Periods that honor wanted best effort under constraints, priority physics, render, ros, and a note on every period that moved."""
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
    if not wanted.get('physics'):
        fixed['physics'] = constraints.defaults.physics
    for key in KEYS:
        if wanted.get(key):
            fixed[key] = place(key, wanted[key])
            if not math.isclose(fixed[key], wanted[key], rel_tol=1e-6):
                notes.append(f'{LAUNCH_KEY}.{key} {wanted[key]!r} adjusted to {fixed[key]!r}: {rule}, priority physics, render, ros')
    for key in KEYS:
        if key not in wanted and key not in fixed:
            default = getattr(constraints.defaults, key)
            fixed[key] = place(key, default)
            if not math.isclose(fixed[key], default, rel_tol=1e-6):
                notes.append(f'{LAUNCH_KEY}.{key} derived as {fixed[key]!r} instead of {default!r} to fit the given periods: {rule}')
    for key in KEYS:
        if key not in fixed:
            position = chain.index(key)
            fixed[key] = max(fixed[other] for other in chain[:position] if other in fixed)
            if not math.isclose(fixed[key], fixed['physics'], rel_tol=1e-6):
                notes.append(f'{LAUNCH_KEY}.{key} {wanted[key]!r} adjusted to {fixed[key]!r}: {rule}')
    return LoopRates(**fixed), notes


def satisfies(rates: LoopRates, constraints: LoopConstraints) -> bool:
    """True when rates meet every constraint."""
    if constraints.chain is None:
        return math.isclose(rates.physics, rates.render) and rates.ros >= rates.physics and (not constraints.fixed or rates.physics == constraints.defaults.physics)
    values = [getattr(rates, key) for key in constraints.chain]
    nested = all(math.isclose(high / low, round(high / low), rel_tol=1e-9) and high >= low * (1.0 - 1e-9) for low, high in zip(values, values[1:], strict=False))
    return nested and not (constraints.odd_frame and _ratio(rates.render, rates.physics) % 2 == 0)
