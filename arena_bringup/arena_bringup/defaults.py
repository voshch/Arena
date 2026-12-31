"""Per-sim launch defaults shared by the launch files, the supervisor and the benchmark runner."""

import os
import sys
from collections.abc import Iterable

from arena_bringup.constants import SimSimulator

SIM_ORDER = (SimSimulator.ISAAC, SimSimulator.GAZEBO, SimSimulator.MUJOCO, SimSimulator.FLATSIM)

DEFAULT_PHYSICS_DT_S = 0.0333

DEFAULT_HUMAN: dict[str, str] = {
    "dummy": "dummy",
    "flatsim": "arena",
    "gazebo": "arena",
    "isaac": "arena",
    "mujoco": "arena",
}


GZ_DISCOVERY_BASE_PORT = 5500

MAX_DOMAIN_ID = 232

THEMES = ("auto", "dark", "light")

SWITCH_VALUES = {"on": True, "true": True, "1": True, "off": False, "false": False, "0": False}


def gz_discovery_env(domain_id: int, shared: str = "") -> dict[str, str]:
    """gz-transport discovery ports of one ROS domain, a private pair per domain below the DDS port blocks, or of the shared renderer's domain `shared` with its partition."""
    if shared and not (shared.isascii() and shared.isdecimal() and int(shared) <= MAX_DOMAIN_ID):
        raise ValueError(f"sim.render.shared:={shared!r} is not a ROS domain id (0 to {MAX_DOMAIN_ID})")
    msg_port = GZ_DISCOVERY_BASE_PORT + 2 * int(shared or domain_id)
    env = {"GZ_DISCOVERY_MSG_PORT": str(msg_port), "GZ_DISCOVERY_SRV_PORT": str(msg_port + 1)}
    if shared:
        env["GZ_PARTITION"] = f"arena-{shared}"
        env["ARENA_RENDER_SHARED"] = shared
    return env


def render_slot(value: str) -> int:
    """The sim.render.slot launch value as an index, empty = 0."""
    if value and not (value.isascii() and value.isdecimal()):
        raise ValueError(f"sim.render.slot:={value!r} is not a non-negative integer")
    return int(value or 0)


def default_human(sim: str) -> str:
    """Human-backend default for a sim, unknown sims fall back to dummy."""
    return DEFAULT_HUMAN.get(sim, "dummy")


def default_physics(sim: str) -> str:
    """The physics simulator of a launch without sim.physics:=, MuJoCo under sim:=isaac and sim:=gazebo when installed."""
    if sim in (SimSimulator.ISAAC.value, SimSimulator.GAZEBO.value) and SimSimulator.MUJOCO.value in installed_features(os.environ.get("INSTALLED", "")):
        return SimSimulator.MUJOCO.value
    return sim


def unused_options(given: Iterable[str], sim: str, physics: str) -> dict[str, str]:
    """The given launch options that have no effect under a visible and a physics simulator, with why."""
    given = set(given)
    rules = (
        ('sim.render.slot', 'sim.render.shared' in given, 'it needs sim.render.shared'),
        ('sim.isaac.physics', physics == SimSimulator.ISAAC.value, 'it needs sim.physics:=isaac'),
        ('sim.isaac.render.', sim == SimSimulator.ISAAC.value and physics != sim, 'it needs sim:=isaac and another sim.physics'),
        ('sim.isaac.viewport.', sim == SimSimulator.ISAAC.value, 'it needs sim:=isaac'),
        ('sim.flatsim.', physics == SimSimulator.FLATSIM.value, 'it needs sim.physics:=flatsim'),
        ('sim.viewport.', sim not in (SimSimulator.DUMMY.value, SimSimulator.FLATSIM.value), f'sim:={sim} has no viewport'),
    )
    return {option: why for option in sorted(given) for prefix, used, why in rules if option.startswith(prefix) and not used}


def available_sims(installed: Iterable[str]) -> list[str]:
    """The installed simulators in SIM_ORDER."""
    names = set(installed)
    return [sim.value for sim in SIM_ORDER if sim.value in names]


def resolve_sim(setting: str, installed: Iterable[str]) -> str:
    """The sim a launch without sim:= runs: the setting if usable, else the first installed simulator, else dummy."""
    available = available_sims(installed)
    if setting in (SimSimulator.DUMMY.value, *available):
        return setting
    return available[0] if available else SimSimulator.DUMMY.value


def installed_features(path: str) -> list[str]:
    """Feature names in the installed-features file, empty when it is missing."""
    try:
        with open(path) as f:
            return [line.strip() for line in f if line.strip()]
    except OSError:
        return []


def env_setting(path: str, key: str) -> str:
    """The last value of key in a .env file, empty when absent."""
    try:
        with open(path) as f:
            values = [line.split("=", 1)[1].strip() for line in f if line.lstrip().startswith(f"{key}=")]
    except OSError:
        return ""
    return values[-1] if values else ""


def workspace_setting(key: str) -> str:
    """The value of key in the .env of the sourced workspace at call time, empty when absent."""
    ws = os.environ.get("ARENA_WS_DIR", "")
    return env_setting(os.environ.get("ARENA_ENV_FILE") or (os.path.join(ws, ".env") if ws else ""), key)


def resolve_anon(given: str = "") -> bool:
    """Whether to leave Arena's name, logo and colors out: the anon:= value given, else the ARENA_ANON setting, else no."""
    if given:
        if given.lower() not in SWITCH_VALUES:
            raise ValueError(f"anon:={given} is not a value of anon, expected true or false")
        return SWITCH_VALUES[given.lower()]
    setting = workspace_setting("ARENA_ANON")
    if setting and setting.lower() not in SWITCH_VALUES:
        sys.stderr.write(f"ARENA_ANON={setting} is neither on nor off, using on\n")
    return SWITCH_VALUES.get(setting.lower(), bool(setting))


def anon_arg(given: str = "") -> str:
    """`resolve_anon` as the value of an anon:= launch argument."""
    return str(resolve_anon(given)).lower()


def resolve_overview(given: str = "") -> bool:
    """Whether `arena launch` shows its overview in a terminal instead of the full output: the overview:= value given, else the ARENA_OVERVIEW setting, else yes."""
    if given:
        if given.lower() not in SWITCH_VALUES:
            raise ValueError(f"overview:={given} is not a value of overview, expected true or false")
        return SWITCH_VALUES[given.lower()]
    setting = workspace_setting("ARENA_OVERVIEW")
    if setting and setting.lower() not in SWITCH_VALUES:
        sys.stderr.write(f"ARENA_OVERVIEW={setting} is neither on nor off, using on\n")
    return SWITCH_VALUES.get(setting.lower(), True)


def resolve_theme(given: str = "", terminal: str = "dark") -> str:
    """Whether Arena's windows look dark or light: the theme value given, else the ARENA_THEME setting, else the terminal's, auto passing on to the next."""
    if given and given not in THEMES:
        raise ValueError(f"theme {given!r} is not one of {', '.join(THEMES)}")
    setting = workspace_setting("ARENA_THEME")
    if setting and setting not in THEMES:
        sys.stderr.write(f"ARENA_THEME={setting} is not one of {', '.join(THEMES)}, using auto\n")
        setting = ""
    return next((value for value in (given, setting) if value not in ("", "auto")), terminal)


def default_sim() -> str:
    """The sim default of the sourced workspace, read from its installed features and .env at call time."""
    setting = workspace_setting("ARENA_SIM")
    installed = installed_features(os.environ.get("INSTALLED", ""))
    sim = resolve_sim(setting, installed)
    if setting not in ("", "auto", sim):
        sys.stderr.write(f"ARENA_SIM={setting} is not an installed simulator, ignoring it (installed: {', '.join(available_sims(installed)) or 'none'})\n")
    return sim
