"""`robot.planner` and `robot.<cap>.planner` names turned into the driver of a cap and the setting it reads."""

from __future__ import annotations

import typing
from collections.abc import Mapping


class Selection(typing.NamedTuple):
    drivers: dict[str, str]
    settings: dict[str, object]
    consumed: list[str]
    warnings: list[str]


def _renamed(cap: str, driver: str) -> Mapping[str, str]:
    from arena_robots.bringup import BRINGUPS

    try:
        return BRINGUPS[cap].get(driver).renamed
    except KeyError:
        return {}


def select_planner(planner: str, explicit: Mapping[str, str], overrides: Mapping[str, object]) -> Selection:
    """Resolve `robot.planner` (every planner) and `robot.<cap>.planner` (the drivers of the cap, or its explicit driver), the more specific winning."""
    try:
        from arena_planners.resolver import ResolvedPlanner, ResolverError, resolve, searchable
    except ImportError as exc:
        raise RuntimeError(f"arena_planners is not importable ({exc}); run `arena build --packages-select arena_planners` first") from exc

    warnings: list[str] = []
    consumed: list[str] = []
    picks: dict[str, tuple[str, ResolvedPlanner]] = {}
    try:
        if planner:
            resolved = resolve(planner)
            driver = explicit.get("mobile", "")
            if driver and driver != resolved.adapter_kind:
                warnings.append(f"robot.planner:={planner!r} resolves to robot.mobile:={resolved.adapter_kind!r} but robot.mobile:={driver!r} is set explicitly; explicit robot.mobile:= wins")
            else:
                picks["mobile"] = ("robot.planner", resolved)
        for key, value in overrides.items():
            cap, _, rest = key.removeprefix("robot.").partition(".")
            driver = explicit.get(cap, "") or None
            if not key.startswith("robot.") or rest != "planner" or not searchable(cap, driver):
                continue
            resolved = resolve(str(value), cap=cap, driver=driver)
            consumed.append(key)
            if cap in picks and picks[cap][1][2:5] != resolved[2:5]:
                warnings.append(f"{key}:={value!r} wins over {picks[cap][0]}:={picks[cap][1].name!r}")
            picks[cap] = (key, resolved)
    except ResolverError as exc:
        raise RuntimeError(str(exc)) from exc

    drivers: dict[str, str] = {}
    settings: dict[str, object] = {}
    for cap, (source, resolved) in picks.items():
        driver, setting = resolved.adapter_kind, resolved.selector_key
        drivers[cap] = driver
        names = [setting, *(old for old, new in _renamed(cap, driver).items() if new == setting)]
        given = [key for name in names for key in (f"robot.{cap}.{driver}.{name}", f"robot.{cap}.{name}") if key in overrides and key not in consumed]
        if not given:
            settings[f"robot.{cap}.{driver}.{setting}"] = resolved.selector_value
        elif str(overrides[given[0]]) != resolved.selector_value:
            warnings.append(f"{given[0]}:={overrides[given[0]]!r} wins over {source}:={resolved.name!r}")
    return Selection(drivers, settings, consumed, warnings)
