"""Workspace settings persisted in the .env file."""

import os
import sys
from collections.abc import Callable
from types import ModuleType

from arena_cli import features
from arena_cli.common import CLIError, _env, _env_file, _env_set, _host_path, _reg_list, _reg_require, _row, make_verb
from arena_cli.complete import Static
from arena_cli.features import docker as _docker

DESCRIPTION = "Workspace settings, persisted in .env.\n\nEvery `source arena` reads them, on the host and in the container. A bare command shows the current value."

NET_MODES = {
    "isolated": "the container has a network of its own, ROS 2 stays on its loopback (default)",
    "local": "the container shares the host's network, ROS 2 stays on loopback",
    "lan": "the container shares the host's network, ROS 2 uses every interface",
}

ANON_MODES = {
    "off": "Arena's name, logo and colors show (default)",
    "on": "windows, pages and files carry none of them",
}

THEME_MODES = {
    "auto": "as the background of the terminal, dark without one (default)",
    "dark": "always dark",
    "light": "always light",
}

OVERVIEW_MODES = {
    "on": "steps with check marks and a live overview (default)",
    "off": "the full output of every part",
}

RMW_MODES = {
    "fastrtps": "Fast DDS (default)",
    "cyclonedds": "Cyclone DDS",
}


def _defaults() -> ModuleType:
    """arena_bringup.defaults, from the source tree when no installed arena_bringup is on the path."""
    arena = _env("ARENA_DIR")
    for path in (os.path.join(arena, "arena_bringup"), os.path.join(arena, "arena_runtime", "arena_runtime")):
        if path not in sys.path:
            sys.path.append(path)
    from arena_bringup import defaults

    return defaults


def take_anon(argv: list[str]) -> tuple[bool, list[str]]:
    """Whether to leave Arena's name, logo and colors out, by the last anon:= among argv or the saved setting, and argv without it."""
    given = [arg.partition(":=")[2] for arg in argv if arg.startswith("anon:=")]
    try:
        return _defaults().resolve_anon(given[-1] if given else ""), [arg for arg in argv if not arg.startswith("anon:=")]
    except ValueError as e:
        raise CLIError(str(e)) from None


def take_theme(argv: list[str]) -> tuple[str, list[str]]:
    """Whether a window looks dark or light, by the last theme:= among argv, the saved setting or the terminal, and argv without it."""
    _defaults()
    from arena_bringup.logo import theme as resolve

    given = [arg.partition(":=")[2] for arg in argv if arg.startswith("theme:=")]
    try:
        return resolve(given[-1] if given else ""), [arg for arg in argv if not arg.startswith("theme:=")]
    except ValueError as e:
        raise CLIError(str(e)) from None


def _sim_modes() -> dict[str, str]:
    defaults = _defaults()
    dummy = defaults.SimSimulator.DUMMY.value
    order = [s.value for s in defaults.SIM_ORDER]
    return {
        "auto": f"the first installed of {', '.join(order)}, else {dummy} (default)",
        dummy: "no physics engine",
        **{name: f"needs 'arena feature {name} install'" for name in order},
    }


def _env_value(key: str) -> str | None:
    """The last value of key in the .env file, None when absent."""
    env_file = _env_file()
    if not os.path.exists(env_file):
        return None
    with open(env_file) as f:
        values = [line.split("=", 1)[1].strip() for line in f if line.lstrip().startswith(f"{key}=")]
    return values[-1] if values else None


def _setting(key: str) -> tuple[str, str]:
    """The value of key and where it came from: the .env file, or the shell's default."""
    value = _env_value(key)
    if value is not None:
        return value, _env_file()
    return os.environ.get(key, ""), "default"


def _container_env(key: str) -> str | None:
    """key in the env the running arena container was created with, 'down' without a container, None when unreadable."""
    import json

    ids = features.containers("arena")
    if not ids:
        return "down"
    out = features.engine_output(["inspect", "--format", "{{json .Config.Env}}", ids[0]])
    if out is None:
        return None
    for entry in json.loads(out or "[]"):
        name, _, value = entry.partition("=")
        if name == key:
            return value
    return None


def _net_of(profile: str) -> str:
    return profile.rsplit(".", 2)[-2] if profile.endswith(".xml") else ""


def _net_container() -> str | None:
    """The net mode of the running arena container, 'down' without one or inside it, None when unreadable."""
    ids = [] if features.in_container() else features.containers("arena")
    if not ids:
        return "down"
    network = features.engine_output(["inspect", "--format", "{{.HostConfig.NetworkMode}}", ids[0]])
    if network is None:
        return None
    return _net_of(_container_env("FASTDDS_DEFAULT_PROFILES_FILE") or "") if network.strip() == "host" else "isolated"


def _rmw_container() -> str | None:
    """The middleware of the running arena container, 'down' without one or inside it, None when unreadable."""
    value = "down" if features.in_container() else _container_env("RMW_IMPLEMENTATION")
    return value if value in ("down", None) else _rmw_of(value)


def _rmw_of(implementation: str) -> str:
    return implementation.removeprefix("rmw_").removesuffix("_cpp")


def _mode_status(name: str, key: str, modes: dict[str, str], running: Callable[[], str | None], hint: bool, *, keeps: bool = False) -> None:
    """Print a setting, where it came from and whether the running container follows it. `keeps`: an unset one is what that container has."""
    value, source = _setting(key)
    default = next(iter(modes))
    container = running()
    mode = value if value in modes else default
    if keeps and source == "default" and container in modes:
        mode, source = container, "default" if container == default else "the existing container"
    _row(name, mode)
    _row("source", _host_path(source) if os.path.isabs(source) else source)
    if value and value not in modes:
        _row("warning", f"{value!r} is not a recognized value, so it counts as {default}")
    if container is None or (container != "down" and container not in modes):
        _row("warning", "could not inspect the running container")
    elif container not in ("down", mode):
        _row("warning", "the running container is stale, run 'source arena' to recreate it")
    if hint:
        print(f"set it with 'arena settings {name} {'|'.join(modes)}'")


def _set_mode(key: str, modes: dict[str, str], argv: list[str]) -> None:
    if len(argv) > 1:
        raise CLIError(f"expected at most one argument, got {len(argv)}")
    if argv:
        if argv[0] not in modes:
            raise CLIError(f"unknown argument '{argv[0]}', expected one of: {', '.join(modes)}")
        _env_set(key, argv[0])


def net(argv: list[str]) -> None:
    """Show or set the network of the container and the scope of ROS 2.

    `arena settings net [isolated|local|lan]`. `isolated` (default) gives the
    dev container a network of its own, so no other user or container of this
    machine shares its ROS domains, and web pages reach the host through
    `arena proxy`. `local` shares the host's network with DDS on loopback, for
    ROS tools on the host. `lan` shares it with DDS on every interface, for
    real robots and other machines. Gazebo's own transport always stays on
    loopback. A container that existed before `isolated` did keeps the host's
    network until this is set or the container is removed. A change between
    `isolated` and the others recreates the container on the next `source
    arena`: everything running in it stops, and system packages since the last
    `arena feature docker commit` are lost. `source arena` sets
    ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET so the DDS profile alone sets the
    scope.
    """
    _set_mode("ARENA_NET", NET_MODES, argv)
    _mode_status("net", "ARENA_NET", NET_MODES, _net_container, hint=not argv, keeps=True)


def rmw(argv: list[str]) -> None:
    """Show or set the ROS 2 middleware.

    `arena settings rmw [fastrtps|cyclonedds]`. `fastrtps` (default) runs
    Fast DDS, `cyclonedds` runs Cyclone DDS, both with the profile of
    `arena settings net`. New shells pick the value up on `source arena`
    as RMW_IMPLEMENTATION, running nodes keep theirs until restarted, and
    every process of one ROS domain must use the same middleware. Isaac
    Sim's bridge follows it under sim:=isaac.
    """
    _set_mode("ARENA_RMW", RMW_MODES, argv)
    _mode_status("rmw", "ARENA_RMW", RMW_MODES, _rmw_container, hint=not argv)


def _sim_status(hint: bool) -> None:
    defaults = _defaults()
    modes = _sim_modes()
    value = _env_value("ARENA_SIM")
    setting = value or "auto"
    installed = _reg_list()
    resolved = defaults.resolve_sim(setting, installed)
    _row("sim", resolved)
    _row("setting", setting)
    _row("source", "default" if value is None else _host_path(_env_file()))
    _row("installed", ", ".join(defaults.available_sims(installed)) or "none")
    if setting not in modes:
        _row("warning", f"{setting!r} is not a recognized value, so launches use auto")
    elif setting not in ("auto", resolved):
        _row("warning", f"{setting} is not installed, so launches use auto")
    if hint:
        print(f"set it with 'arena settings sim {'|'.join(modes)}'")


def sim(argv: list[str]) -> None:
    """Show or set the simulator a launch without sim:= uses.

    `arena settings sim [auto|dummy|SIMULATOR]`. `auto` (default) takes
    the first installed simulator in `SIM_ORDER` of arena_bringup's
    defaults.py, or dummy when none is installed. The bare command lists
    the simulators in that order. A simulator must be installed to be set.
    Every launch reads the value when it starts, no `source arena` needed.
    An explicit sim:= always wins.
    """
    if len(argv) > 1:
        raise CLIError(f"expected at most one argument, got {len(argv)}")
    if argv:
        modes = _sim_modes()
        if argv[0] not in modes:
            raise CLIError(f"unknown argument '{argv[0]}', expected one of: {', '.join(modes)}")
        if argv[0] in [s.value for s in _defaults().SIM_ORDER]:
            _reg_require(argv[0])
        _env_set("ARENA_SIM", argv[0])
    _sim_status(hint=not argv)


def anon(argv: list[str]) -> None:
    """Show or set whether Arena leaves its own name, logo and colors out.

    `arena settings anon [on|off]`. `off` (default) shows them in every
    window, page and file of Arena, `on` leaves them out of all of them,
    for a double-blind paper for example. The simulated world, camera
    pictures, recordings and topic names are the same either way. Read
    when something starts, no `source arena` needed. `anon:=true` or
    `anon:=false` at a launch wins over it for that launch.
    """
    _set_mode("ARENA_ANON", ANON_MODES, argv)
    value = _env_value("ARENA_ANON")
    _row("anon", "on" if _defaults().resolve_anon() else "off")
    _row("source", _host_path(_env_file()) if value else "default")
    if not argv:
        print(f"set it with 'arena settings anon {'|'.join(ANON_MODES)}'")


def overview(argv: list[str]) -> None:
    """Show or set what `arena launch` writes to a terminal.

    `arena settings overview [on|off]`. `on` (default) shows the steps of
    the start with check marks, then a live overview of the simulator and
    every env, with warnings and errors above it, and keeps the full
    output in a log file whose path it names. `off` writes the full
    output to the terminal. Without a terminal the full output comes
    either way. Read when a launch starts, no `source arena` needed.
    `overview:=true` or `overview:=false` at a launch wins over it, and
    the key L switches a running one.
    """
    _set_mode("ARENA_OVERVIEW", OVERVIEW_MODES, argv)
    value = _env_value("ARENA_OVERVIEW")
    _row("overview", "on" if _defaults().resolve_overview() else "off")
    _row("source", _host_path(_env_file()) if value else "default")
    if not argv:
        print(f"set it with 'arena settings overview {'|'.join(OVERVIEW_MODES)}'")


def theme(argv: list[str]) -> None:
    """Show or set whether Arena's windows look dark or light.

    `arena settings theme [auto|dark|light]`. `auto` (default) follows the
    background of the terminal a window is opened from. RViz, Gazebo,
    Rerun and the panels of `arena human` and `arena cam` follow it, a
    Gazebo layout you saved yourself keeps its own colors. Read when a
    window opens, no `source arena` needed. `viz.theme:=` at `arena
    launch` and `theme:=` at `arena viz`, `arena human` and `arena cam`
    win over it, `anon` leaves the plain look of each program.
    """
    _set_mode("ARENA_THEME", THEME_MODES, argv)
    value = _env_value("ARENA_THEME")
    _row("theme", value or "auto")
    _row("source", _host_path(_env_file()) if value else "default")
    if not argv:
        print(f"set it with 'arena settings theme {'|'.join(THEME_MODES)}'")


COMMANDS = {
    v.name: v
    for v in (
        make_verb("anon", anon, complete=Static(ANON_MODES)),
        make_verb("net", net, complete=Static(NET_MODES)),
        make_verb("overview", overview, complete=Static(OVERVIEW_MODES)),
        make_verb("rmw", rmw, complete=Static(RMW_MODES)),
        make_verb("sim", sim, complete=Static(_sim_modes)),
        make_verb("theme", theme, complete=Static(THEME_MODES)),
        make_verb("gpu", _docker.gpu, complete=Static({"on": "enable gpu passthrough", "off": "disable gpu passthrough"})),
    )
}
