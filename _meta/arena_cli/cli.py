"""arena CLI, invoked by the shell shim in _meta/tools/source."""

import contextlib
import glob
import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable
from types import ModuleType

from arena_cli import asset as _asset_mod
from arena_cli import bg as _bg
from arena_cli import complete as _complete
from arena_cli import evaluation as _evaluation_mod
from arena_cli import features as _features
from arena_cli import fork as _fork_mod
from arena_cli import healthcheck as _healthcheck_mod
from arena_cli import host as _host
from arena_cli import human as _human_mod
from arena_cli import lockstep_gate as _lockstep_gate
from arena_cli import mcp as _mcp_mod
from arena_cli import robot as _robot_mod
from arena_cli import semantics as _semantics_mod
from arena_cli import settings as _settings_mod
from arena_cli import upgrade as _upgrade_mod
from arena_cli import version as _version_mod
from arena_cli import viz as _viz_mod
from arena_cli.build import require_built_interfaces
from arena_cli.common import (
    CLIError,
    Verb,
    _env,
    _exec,
    _exec_launch,
    _reg_add,
    _reg_has,
    _reg_list,
    _reg_pull,
    _reg_remove,
    _run,
    make_verb,
)
from arena_cli.complete import Files, Flags, Kv, LaunchArgs, Manifest, Nothing, Packages, Source, Static, Sub, Union

MAIN_HELP = """Arena workspace CLI.

Sim launching, fleet control, builds, and feature management for the
arena_ws workspace. Most verbs forward KEY:=VALUE tokens verbatim to
the underlying launch file or tool."""

SECTIONS = {
    "Simulation": ["runtime", "env", "viz", "cleanup", "launch", "train", "demo", "lockstep"],
    "Attach": ["human", "robot", "cam", "web", "mcp"],
    "Workspace": ["healthcheck", "build", "rebuild", "test", "deps", "update", "upgrade", "preload", "uninstall", "settings", "fork", "version"],
    "Data": ["asset", "evaluation"],
    "Features": ["feature", "registry"],
    "Shell": ["deactivate", "resource", "repair"],
}

_VERBS: dict[str, Verb] = {}

VerbFn = Callable[[list[str]], int | None]


def _register(v: Verb) -> None:
    _VERBS[v.name] = v


def registered_verb(name: str) -> Verb:
    return _VERBS[name]


def verb(
    name: str,
    *,
    hidden: bool = False,
    passthrough: bool = False,
    help_text: str | None = None,
    complete: _complete.Spec | None = None,
    title: str = "",
    subtitles: dict[str, str] | None = None,
) -> Callable[[VerbFn], VerbFn]:
    def deco(fn: VerbFn) -> VerbFn:
        _register(make_verb(name, fn, hidden=hidden, passthrough=passthrough, help_text=help_text, complete=complete, title=title, subtitles=subtitles))
        return fn

    return deco


def _wants_help(argv: list[str], passthrough: bool) -> bool:
    for a in argv:
        if a in ("-h", "--help"):
            return True
        if passthrough and not a.startswith("-"):
            return False
    return False


def _listing(rows: list[tuple[str, str]]) -> str:
    if not rows:
        return ""
    width = max(len(name) for name, _ in rows)
    return "\n".join(f"  {name.ljust(width)}  {short}" if short else f"  {name}" for name, short in rows)


def _indent(text: str) -> str:
    return "\n".join(f"  {line}" if line else "" for line in text.splitlines())


def _root_help() -> str:
    out = [
        "Usage: arena [OPTIONS] COMMAND [ARGS]...",
        "",
        _indent(MAIN_HELP),
        "",
        "Options:",
        "  -h, --help  Show this message and exit.",
        "  --version   Show Arena's version and exit.",
    ]
    listed: set[str] = set()
    sections = dict(SECTIONS)
    sections["Other"] = [n for n in _VERBS if not any(n in names for names in SECTIONS.values())]
    for title, names in sections.items():
        rows = []
        for name in names:
            v = _VERBS.get(name)
            if v is None or v.hidden or name in listed:
                continue
            listed.add(name)
            rows.append((name, v.short))
        if rows:
            out += ["", f"{title}:", _listing(rows)]
    out += ["", "Run outside the container, from any shell (the container is recreated, 'source arena' enters the new one):", _listing(_host.listing())]
    return "\n".join(out)


def _verb_help(v: Verb, prefix: str = "arena") -> str:
    args = "[ARGS]..."
    if isinstance(v.complete, Static) and isinstance(v.complete.values, dict):
        args = f"[{'|'.join(v.complete.values)}]"
    out = [f"Usage: {prefix} {v.name} {args}"]
    if v.help:
        out += ["", _indent(v.help)]
    return "\n".join(out)


def main(prog_name: str = "arena") -> None:
    argv = sys.argv[1:]
    try:
        if not argv or argv[0] in ("-h", "--help"):
            print(_root_help())
            sys.exit(0)
        escaped = _host.intercept(argv)
        if escaped is not None:
            sys.exit(escaped)
        name, rest = argv[0].replace("--version", "version"), argv[1:]
        v = _VERBS.get(name)
        if v is None:
            print(f"Error: No such command '{name}'. Run 'arena --help' for the command list.", file=sys.stderr)
            sys.exit(2)
        if _wants_help(rest, v.passthrough):
            print(_verb_help(v))
            sys.exit(0)
        os.chdir(_env("ARENA_WS_DIR"))
        sys.exit(v.run(rest) or 0)
    except CLIError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


def _select_args(args: list[str], above: bool = False) -> list[str]:
    argv = list(args)
    if argv and not argv[0].startswith("--"):
        argv = ["--packages-above" if above else "--packages-select", *argv]
    return argv


FASTDDS_SHM_GLOB = "/dev/shm/fastdds_*"


def clean_fastdds_shm() -> None:
    """Remove the Fast DDS shared-memory segments of dead processes when a stack on Fast DDS left any."""
    if os.environ.get("RMW_IMPLEMENTATION") != "rmw_fastrtps_cpp" or not glob.glob(FASTDDS_SHM_GLOB):
        return
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(["fastdds", "shm", "clean"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60, check=False)


def _supervisor(*argv: str) -> None:
    require_built_interfaces()
    clean_fastdds_shm()
    detached, rest = _bg.take_flag(list(argv))
    if detached:
        _bg.launch_supervisor(rest, _bg.state_dir(), _bg.log_dir())
        return
    _exec_launch("python3", "-m", _bg.SUPERVISOR, *argv)


_LAUNCH_FILES: dict[str, Source] = {"robot": _robot_mod.ROBOT_ENTRY, "task.config": Files(), "task.scenario.file": Files(), "task.params": Files(), "record.dir": Files()}
RUNTIME_ARGS = LaunchArgs("arena_bringup", "arena_runtime.launch.py", _LAUNCH_FILES)
ENV_ARGS = Union(
    LaunchArgs("arena_runtime", "env.launch.py", _LAUNCH_FILES),
    LaunchArgs("arena_auditory", "arena_auditory.launch.py", prefix="auditory.", exclude=("namespace", "env.ns", "hearing")),
    LaunchArgs("arena_hearing", "hearing.launch.py", exclude=("env.ns", "tg_node", "frontend", "policy")),
)
SUPERVISOR_KNOBS = Kv(
    {
        "anon": Static(["true", "false"]),
        "env.n": None,
        "overview": Static(["true", "false"]),
        "viz": Static(["true", "false"]),
        "headless": Static(["true", "false"]),
        "human.steering": Static(["auto", "true", "false"]),
        **{f"viz.{k}": v for k, v in _viz_mod.VIZ_KV.keys.items() if k != "anon"},
    }
)
BG_FLAG = Flags({_bg.FLAG: "run detached, output to a log file"})
LAUNCH_SPEC = Union(BG_FLAG, SUPERVISOR_KNOBS, RUNTIME_ARGS, ENV_ARGS)


@verb("launch", passthrough=True, complete=LAUNCH_SPEC)
def launch(args: list[str]) -> None:
    """Start a full simulation (runtime, envs, viz).

    Attaches additively if a runtime is already up, spawning env.n more
    envs against it (errors on sim:= mismatch). Otherwise starts
    arena_runtime.launch.py, spawns N envs, and attaches rviz unless
    headless:=true.
    `anon:=true` leaves Arena's name, logo and colors out of every
    window it opens, `anon:=false` shows them, without it `arena
    settings anon` decides. `viz.theme:=dark|light` picks the look of
    those windows, without it `arena settings theme` decides, by default
    the background of the terminal.
    In a terminal it shows its steps, then a live overview, and names the
    log file with the full output. The key L or `overview:=false` brings
    the full output to the terminal, `arena settings overview off` keeps
    it there.
    `--bg` detaches the whole launch, logging to the ROS log dir, and
    returns. `arena runtime down` stops it.
    """
    _supervisor(*args)


DEMO_DEFAULTS = ("task.robots:=demo", "world:=demo", "sim:=isaac", "viz.view:=robot3p")


@verb("demo", passthrough=True, complete=LAUNCH_SPEC, help_text=f"Launch a demo.\n\nSame as `arena launch` with defaults {' '.join(DEMO_DEFAULTS)}, any KEY:=VALUE you pass overrides the corresponding default.")
def demo(args: list[str]) -> None:
    from arena_runtime.env.task_layer import legacy_mode_params

    aliases = legacy_mode_params()
    given = {aliases.get(k, k) for k in (a.split(":=", 1)[0] for a in args if ":=" in a)}
    merged = [d for d in DEMO_DEFAULTS if d.split(":=", 1)[0] not in given]
    _supervisor(*merged, *args)


RUNTIME_HELP = """Start the runtime only (sim + arena_runtime_node, no envs), or stop the background one.

Usage:
  arena runtime [--bg] [KEY:=VALUE ...]   Start the sim and the runtime node without envs. Fails if a runtime is already up on this ROS domain.
  arena runtime down [--all]              Stop the background runtime and every launch and viz of this ROS domain.

`--bg` detaches the runtime, logging to the ROS log dir, and returns. Attach
envs afterwards with `arena env`. `down` sends SIGINT to each `--bg` process
(`arena runtime`, `arena launch` and `arena viz`), again up to three times
while one survives, and refuses when none runs. Pass `--all` to also stop
untracked foreground runtimes on this ROS domain. A foreground runtime stops
with Ctrl-C in its terminal."""


@verb("runtime", passthrough=True, title="Start Runtime", subtitles={"down": "Stop Runtime"}, help_text=RUNTIME_HELP, complete=Union(BG_FLAG, Sub({"down": Flags({"--all": "also stop untracked foreground runtimes"})}), RUNTIME_ARGS))
def runtime(args: list[str]) -> int | None:
    if args and args[0] == "down":
        all_flag = "--all" in args[1:]
        extra = [a for a in args[1:] if a != "--all"]
        if extra:
            raise CLIError(f"arena runtime down takes no arguments, got {extra[0]!r}")
        return _bg.stop(_bg.state_dir(), include_foreground=all_flag)
    require_built_interfaces()
    from arena_bringup.supervisor import REGISTER_ENV_SERVICE, runtime_up

    if runtime_up():
        raise CLIError(f"a runtime is already up on ROS domain {os.environ.get('ROS_DOMAIN_ID', '0')} ({REGISTER_ENV_SERVICE} answers), attach envs with 'arena env' or stop it first ('arena runtime down --all')")
    clean_fastdds_shm()
    detached, rest = _bg.take_flag(args)
    if not detached:
        _exec_launch("ros2", "launch", "arena_bringup", "arena_runtime.launch.py", *args)
    state = _bg.state_dir()
    live = _bg.running(state, "launch")
    if live:
        raise CLIError(f"a background launch is running (pid {live[0]['pid']}), stop it with 'arena runtime down' first")
    _bg.launch_supervisor([*rest, "env.n:=0", "viz:=false", "human.steering:=false"], state, _bg.log_dir())
    return None


ENV_HELP = f"""Attach one task-generator env, or act on a running one.

Usage:
  arena env [KEY:=VALUE ...]              attach a new env to the running runtime
  arena env --bg [KEY:=VALUE ...]         have the runtime spawn and own a new env
  arena env ENV down                      shut env ENV down (by id)
  arena env [ENV] semantics [...]         read and set the semantic state of a running env

Attaching waits forever (10s warning cadence) for /arena/register_env if the
runtime is not up yet, KEY:=VALUE tokens go to env.launch.py.
`--bg` waits the same way for /arena/spawn_env, then until the env is ACTIVE,
prints its id and log path and returns. The env lives until `arena env ENV
down` or until the runtime stops.
`down` asks any env, attached or spawned, to shut itself down through its
lifecycle. `arena cleanup ENV` removes an env's sim entities instead.

{_semantics_mod.HELP}"""

ENV_SUBCOMMANDS = {"down": "shut the env down", "semantics": _semantics_mod.HELP.splitlines()[0]}


@verb("env", passthrough=True, help_text=ENV_HELP, complete=Sub({"semantics": _semantics_mod.FLAGS}, fallback=Union(BG_FLAG, ENV_ARGS, Sub({"down": Nothing(), "semantics": _semantics_mod.FLAGS}))))
def env_(args: list[str]) -> int | None:
    split = _semantics_mod.split_env(args)
    if split is not None:
        return _semantics_mod.run(*split)
    if "down" in args:
        if len(args) != 2 or args[1] != "down" or not args[0].isdigit():
            raise CLIError("usage: arena env ENV down, ENV a non-negative integer env id")
        return _despawn(int(args[0]))
    require_built_interfaces()
    detached, args = _bg.take_flag(args)
    stray = [a for a in args if ":=" not in a and not a.startswith("-")]
    if stray:
        raise CLIError(f"arena env: {stray[0]!r} is neither a launch argument (KEY:=VALUE) nor an env followed by a subcommand. Subcommands:\n{_listing(list(ENV_SUBCOMMANDS.items()))}\nRun 'arena env --help' for the forms.")
    if detached:
        return _bg.spawn_env(args)
    _exec_launch("ros2", "launch", "arena_runtime", "env.launch.py", *args)


def _despawn(env_id: int) -> None:
    call = _srv_call("/arena/despawn_env", f'arena_runtime_msgs/srv/DespawnEnv "{{env_id: {env_id}}}"')
    _exec("bash", "-c", f'{_graph_guard("service", "/arena/despawn_env", "arena runtime unreachable")}; {call}; grep -q "success=True" <<< "$R" && echo "env {env_id} shutting down" || {{ grep -oE "error_msg=.*" <<< "$R"; exit 1; }}')


_register(
    make_verb(
        "asset",
        lambda args: _group_cmd("arena asset", _asset_mod.DESCRIPTION, _asset_mod.COMMANDS, args),
        passthrough=True,
        help_text=f"{_asset_mod.DESCRIPTION}\n\nCommands:\n{_listing([(v.name, v.short) for v in _asset_mod.COMMANDS.values()])}",
        complete=Sub(_asset_mod.COMMANDS),
    )
)
_register(make_verb("upgrade", _upgrade_mod.run, passthrough=True, help_text=_upgrade_mod.HELP))
_register(
    make_verb(
        "settings",
        lambda args: _group_cmd("arena settings", _settings_mod.DESCRIPTION, _settings_mod.COMMANDS, args),
        passthrough=True,
        help_text=f"{_settings_mod.DESCRIPTION}\n\nCommands:\n{_listing([(v.name, v.short) for v in _settings_mod.COMMANDS.values()])}",
        complete=Sub(_settings_mod.COMMANDS),
    )
)
_register(
    make_verb(
        "fork",
        lambda args: _group_cmd("arena fork", _fork_mod.DESCRIPTION, _fork_mod.COMMANDS, args),
        passthrough=True,
        help_text=f"{_fork_mod.DESCRIPTION}\n\nCommands:\n{_listing([(v.name, v.short) for v in _fork_mod.COMMANDS.values()])}",
        complete=Sub(_fork_mod.COMMANDS),
    )
)
_register(
    make_verb(
        "mcp",
        lambda args: _group_cmd("arena mcp", _mcp_mod.DESCRIPTION, _mcp_mod.COMMANDS, args) if args else _mcp_mod.status(),
        passthrough=True,
        help_text=f"{_mcp_mod.DESCRIPTION}\n\nCommands:\n{_listing([(v.name, v.short) for v in _mcp_mod.COMMANDS.values()])}",
        complete=Sub(_mcp_mod.COMMANDS),
    )
)
_register(
    make_verb(
        "evaluation",
        lambda args: _group_cmd("arena evaluation", _evaluation_mod.DESCRIPTION, _evaluation_mod.COMMANDS, args),
        passthrough=True,
        help_text=f"{_evaluation_mod.DESCRIPTION}\n\nCommands:\n{_listing([(v.name, v.short) for v in _evaluation_mod.COMMANDS.values()])}",
        complete=Sub(_evaluation_mod.COMMANDS),
    )
)
_register(_viz_mod.VERB)
_register(_healthcheck_mod.VERB)
_register(_human_mod.VERB)
_register(_robot_mod.VERB)
_register(_version_mod.VERB)


CAM_SPEC = Union(
    Static({"list": "catalog of verbs and global camera assets", "show": "parameters of a verb or camera asset", "drive": "fly the camera from the keyboard", "serve": "one env's camera server"}),
    Flags(
        {
            "--sim": "the sim GUI camera only",
            "--viz": "rviz cameras, bare for all or an env id for one",
            "--record": "render to a video instead of playing live",
            "--fps": "frame rate of a recording, a --lockstep take or serve (default 30)",
            "--lockstep": "gate the take in physics lockstep, one 1/fps step per frame, recording or live",
            "--force": "overwrite an existing record file",
            "--env": "the sim camera's env, what its context tokens read and what serve drives",
            "--setup": "serve: camera asset the env's task generator plays at every episode start",
        },
        valued=("--fps", "--env", "--setup"),
    ),
)


@verb("cam", passthrough=True, complete=CAM_SPEC)
def cam(args: list[str]) -> None:
    """Script the viewport cameras: the sim GUI's and every env's rviz.

    \b
    Usage:
      cam <name> [key=value ...]   play a verb, a camera asset or a camera .yaml live
      cam list                     catalog of verbs and global camera assets
      cam show <name>              parameters of a verb or camera asset
      cam drive                    fly the camera from the keyboard, R starts and stops a take
      cam serve [--env N] [--sim] [--fps N] [--setup REQUEST]
                                   one env's camera server, plays what its task generator sends

    \b
    Targets (default: every camera, the flags compose):
      --sim                        the sim GUI camera only
      --viz [ENV_ID]               rviz cameras, bare for all or an env id for one
      --env N                      the sim camera's env, what its context tokens read (default 0)

    \b
    Timing, live and recording (without --lockstep a live take has no sync to the sim):
      --lockstep                   step physics by 1/fps per frame, frame-exact at any render speed
      --fps N                      frame rate (default 30)

    \b
    Recording (needs ffmpeg):
      --record [FILE]              render to a video instead of playing live
      -f, --force                  overwrite an existing file

    \b
    Examples:
      cam orbit radius=4 duration=8
      cam tour --record tour --sim --viz 0
      cam orbit radius=4 duration=8 --record --lockstep
      cam drive --record           record the flight from the start, --lockstep frame by frame
      cam pov face=env_0_agent_1 duration=10   look through a pedestrian's eyes

    `anon:=true` opens the drive panel without Arena's name and logo
    (default: arena settings anon), `theme:=auto|dark|light` picks its
    look (default: arena settings theme).

    FILE lands under $ARENA_DATA_DIR/recordings (.mp4 if no suffix), bare --record names
    it <name>_<YYYYmmdd-HHMMSS>. Each camera records its own file, tagged -sim / -viz<env>
    when there are several. Flags may sit anywhere on the line.
    """
    anon, rest = _settings_mod.take_anon(args)
    theme, rest = _settings_mod.take_theme(rest)
    _exec("ros2", "run", "arena_cam", "cam", *rest, *(["--anon"] if anon else ["--theme", theme]))


def _lockstep_yq(s: str) -> str:
    """YAML single-quoted scalar, safe for a bash double-quoted string."""
    return "'" + s.replace("'", "''") + "'"


def _lockstep_channel_yaml(c: dict) -> str:
    return "{name: " + _lockstep_yq(c["name"]) + ", topic: " + _lockstep_yq(c["topic"]) + ", type: " + _lockstep_yq(c["type"]) + f", period_s: {c['period_s']}, hard: {'true' if c['hard'] else 'false'}}}"


_LOCKSTEP_SPEC = Sub(
    {
        "run": Union(Kv({"rtf": None, "for": None}), Static(["ungated"])),
        "on": Union(Kv({"rtf": None}), Static(["ungated"])),
        "off": Nothing(),
        "pause": Nothing(),
        "resume": Nothing(),
        "status": Nothing(),
        "gate": Static({k: v["topic"] for k, v in _lockstep_gate.PRESETS.items()}),
    }
)


_SERVICE_TIMEOUT_S = 30
_DISCOVERY_WAIT_S = 10


def _graph_guard(kind: str, name: str, unreachable: str, wait_s: int = _DISCOVERY_WAIT_S) -> str:
    """Shell test that waits up to wait_s for `name` in `ros2 <kind> list`, else prints `unreachable` and exits 1."""
    return f'end=$((SECONDS + {wait_s})); until ros2 {kind} list 2>/dev/null | grep -qx {name}; do (( SECONDS < end )) || {{ echo "{unreachable}"; exit 1; }}; sleep 0.5; done'


def _srv_call(service: str, request: str) -> str:
    """Capture one timeout-bounded service call into `$R`, exiting 1 with a message when it times out."""
    return f'R=$(timeout {_SERVICE_TIMEOUT_S} ros2 service call {service} {request} 2>&1) || [ $? -ne 124 ] || {{ echo "no response from {service} within {_SERVICE_TIMEOUT_S} s"; exit 1; }}'


@verb(
    "web",
    passthrough=True,
    complete=Flags(
        {
            "--port": "listen port, by default the first free one from 8760",
            "--listen": "bind address, 127.0.0.1 by default",
            "--prefix": "serve under this path, for a reverse proxy",
            "--only": "show only forks whose name matches this regex",
            "--no-open": "do not open the browser",
        },
        valued=("--port", "--listen", "--prefix", "--only"),
    ),
)
def web(args: list[str]) -> int:
    """Serve the web app over this machine's arena containers: runtimes, benchmark runs, env views.

    \b
    Usage:
      web [--port N] [--listen ADDR] [--prefix PATH] [--only REGEX] [--no-open]

    Listens on http://127.0.0.1:8760, or the next free port, until Ctrl-C and opens it in the browser when a display is set.
    Each container's dashboard starts on first use through docker exec and ends with the hub.
    """
    from arena_cli import web as _web_mod

    return _web_mod.main(args)


@verb("proxy", passthrough=True, complete=Flags({"--free": "take the next free numbers when one is taken, print them and return"}))
def proxy(args: list[str]) -> int:
    """Publish ports of this container on the host's 127.0.0.1.

    \b
    Usage:
      proxy <port>... [--free]

    A dev container or fork with a network of its own (`arena settings net`)
    is reached from a browser only through such a door, a small container
    beside it. `arena web`, rerun views and the evaluation dashboard open
    theirs themselves. Runs until Ctrl-C, or until the program on the first
    port is gone for 20 s. The program has to listen on 0.0.0.0.
    """
    from arena_cli import proxy as _proxy_mod

    return _proxy_mod.main(args)


@verb("lockstep", complete=_LOCKSTEP_SPEC)
def lockstep(args: list[str]) -> None:
    """Run or inspect the lockstep scheduler.

    `arena lockstep run [rtf:=10] [for:=60] [ungated]` runs the sim in
    lockstep until Ctrl-C or `for:=` seconds elapse, then pauses (sim stays
    frozen at the tick boundary; `off` returns to free-run). `on`/`off`
    start/stop without blocking, `pause`/`resume` freeze and continue a
    running lockstep, `status` echoes the scheduler's latched status (config,
    measured RTF, gate state).
    `rtf:=` paces to a target real-time factor (0 = flat out). `ungated`
    ignores registered gate channels and free-steps.
    `arena lockstep gate [engine|peds|CHANNEL ...]` registers the channels
    the scheduler gates on, under caller "cli" (global, all envs). A CHANNEL
    is a preset name (engine, peds) or a raw 'name|topic|type|period_s|role'
    spec; {env} expands per env. No args clears the cli registration.
    Every action waits up to 10 s for the runtime's service or topic to
    show in the ROS graph before it reports "lockstep unreachable".
    """
    if not args or args[0] not in ("run", "on", "off", "pause", "resume", "status", "gate"):
        raise CLIError("lockstep needs one of: run, on, off, pause, resume, status, gate")
    action, rest = args[0], args[1:]
    unreachable = "lockstep unreachable"

    def srv_guard(name: str) -> str:
        return _graph_guard("service", f"/arena/sim_lifecycle/lockstep/{name}", unreachable)

    if action == "status":
        _exec(
            "bash",
            "-c",
            f'{_graph_guard("topic", "/arena/state/lockstep", unreachable)}; ros2 topic echo /arena/state/lockstep --once --qos-durability transient_local --qos-reliability reliable',
        )
    if action == "off":
        stop = _srv_call("/arena/sim_lifecycle/lockstep/stop", "std_srvs/srv/Trigger")
        _exec("bash", "-c", f'{srv_guard("stop")}; {stop}; grep -q "success=True" <<< "$R" && echo "lockstep off"')
    if action in ("pause", "resume"):
        _exec(
            "bash",
            "-c",
            f"{srv_guard(action)}; {_srv_call(f"/arena/sim_lifecycle/lockstep/{action}", "std_srvs/srv/Trigger")}; grep -q \"success=True\" <<< \"$R\" && echo \"lockstep {action}d\" || {{ echo \"lockstep not running\"; exit 1; }}",
        )
    if action == "gate":
        channels = [_lockstep_gate.parse_channel(a) for a in rest]
        reg = "registration: {caller: 'cli', env: ''" + f", channels: [{', '.join(_lockstep_channel_yaml(c) for c in channels)}]}}"
        register = f"{srv_guard('register')}; {_srv_call("/arena/sim_lifecycle/lockstep/register", f'arena_runtime_msgs/srv/LockstepRegister "{reg}"')}; grep -q \"success=True\" <<< \"$R\" || {{ grep -oE \"error_msg=.*\" <<< \"$R\"; exit 1; }}"
        msg = _lockstep_gate.summary(channels)
        _exec("bash", "-c", f'{register} && echo "{msg}"')

    rtf = duration = None
    ungated = False
    for a in rest:
        if a == "ungated":
            ungated = True
        elif a.startswith("rtf:="):
            rtf = float(a.removeprefix("rtf:="))
            if rtf < 0:
                raise CLIError("rtf:= must be >= 0 (0 = flat out)")
        elif a.startswith("for:="):
            if action != "run":
                raise CLIError("for:= only applies to lockstep run")
            duration = float(a.removeprefix("for:="))
        else:
            raise CLIError(f"lockstep {action}: unrecognized argument '{a}'")
    start_req = f"{{target_rtf: {rtf if rtf is not None else 0.0}, ungated: {'true' if ungated else 'false'}}}"
    start = f"{srv_guard('start')}; {_srv_call("/arena/sim_lifecycle/lockstep/start", f"arena_runtime_msgs/srv/LockstepStart '{start_req}'")}; grep -q \"success=True\" <<< \"$R\" || {{ grep -oE \"error_msg=.*\" <<< \"$R\"; exit 1; }}"
    if action == "on":
        _exec("bash", "-c", f'{start} && echo "lockstep on"')
    pause_cmd = f"timeout {_SERVICE_TIMEOUT_S} ros2 service call /arena/sim_lifecycle/lockstep/pause std_srvs/srv/Trigger >/dev/null 2>&1"
    trap_pause = f"ros2 service list 2>/dev/null | grep -qx /arena/sim_lifecycle/lockstep/pause && {pause_cmd}; echo lockstep paused"
    wait = f"sleep {duration}" if duration is not None else "sleep infinity"
    _exec(
        "bash",
        "-c",
        f'{start} && echo "lockstep running (ctrl-c to pause)"; trap "{trap_pause}" EXIT; trap "exit 0" INT TERM; {wait}',
    )


@verb(
    "preload",
    passthrough=True,
    complete=Union(
        Manifest("world"),
        Flags(
            {
                "--no-scenarios": "skip scenario assets",
                "--scenario": "only the assets of this scenario, repeatable",
                "--human": "also this human, repeatable",
                "--object": "also this object, repeatable",
                "--dry-run": "report what is missing without downloading",
                "--sounds": "also preload the default sound of every sound kind",
                "--no-pieces": "skip the collision pieces and converted meshes MuJoCo needs",
                "--record": "write how each collision mesh was cut to this YAML file",
            },
            valued=("--scenario", "--human", "--object", "--record"),
        ),
    ),
)
def preload(args: list[str]) -> None:
    """Preload a world's assets ahead of launch. `arena launch` and the benchmark runner do this for you.

    `arena preload [<world_name>] [--no-scenarios | --scenario NAME] [--human NAME] [--object NAME] [--dry-run] [--sounds] [--no-pieces] [--record FILE]`.
    """
    if not args:
        raise CLIError("missing argument WORLD (or --sounds)")
    _exec("ros2", "run", "arena_simulation_setup", "preload_world", *args)


@verb("cleanup")
def cleanup(args: list[str]) -> None:
    """Tear down one env by id via /arena/cleanup_env."""
    if len(args) != 1 or not args[0].isdigit():
        raise CLIError("cleanup takes one non-negative integer ENV_ID")
    call = _srv_call("/arena/cleanup_env", f'arena_runtime_msgs/srv/CleanupEnv "{{env_id: {args[0]}}}"')
    _exec("bash", "-c", f'{_graph_guard("service", "/arena/cleanup_env", "arena runtime unreachable")}; {call}; grep -q "success=True" <<< "$R" && echo "env {args[0]} cleaned up" || {{ grep -oE "error_msg=.*" <<< "$R"; exit 1; }}')


@verb("build", passthrough=True, complete=Packages())
def build(args: list[str]) -> None:
    """Build the workspace (or selected packages) with colcon.

    Bare package names are shorthand for --packages-above. Without a selection
    it builds the packages whose last build failed or whose source changed
    since, and the packages above them. Installed symlinks whose source was
    deleted are removed before colcon runs. The shell shim re-sources the
    environment afterwards.
    """
    from arena_cli.build import build_main

    sys.exit(build_main(_select_args(args, above=True)))


@verb("rebuild", passthrough=True, complete=Packages())
def rebuild(args: list[str]) -> None:
    """Clean and rebuild selected packages.

    Accepts bare package names or colcon selection flags, e.g.
    `arena rebuild foo bar` or `arena rebuild --packages-select-regex 'arena_.*'`.
    Only the selected packages are cleaned. Bare names then build with
    --packages-above like `arena build`, so dependents rebuild incrementally.
    """
    import shutil

    from arena_cli.build import build_main, resolve_packages, workspace

    if not args:
        raise CLIError("rebuild needs a package selection")
    argv = _select_args(args, above=True)
    pkgs = resolve_packages(_select_args(args))
    if not pkgs:
        raise CLIError("no packages matched")
    ws = workspace()
    print(f"arena rebuild: resolved {len(pkgs)} package(s): {' '.join(pkgs)}")
    for pkg in pkgs:
        for tree in (os.path.join(ws.build_base, pkg), os.path.join(ws.install_base, pkg)):
            if os.path.isdir(tree):
                print(f"  rm -rf {tree}")
                shutil.rmtree(tree)
    print("arena rebuild: clean done, invoking build")
    sys.exit(build_main(argv))


TEST_DEFAULT_SELECT = ("--packages-select-regex", "^arena_", "^task_generator$")
TEST_TIMEOUT_S = 630


def _pytest_flags() -> list[str]:
    """The flags CI passes: no launch_testing, a test fails after `TEST_TIMEOUT_S` and one stuck in C ends its process 30 s later."""
    flags = ["-pno:launch_testing", "-pno:launch_ros", f"-ofaulthandler_timeout={TEST_TIMEOUT_S + 30}", "-ofaulthandler_exit_on_timeout=true"]
    return [*flags, f"--timeout={TEST_TIMEOUT_S}"] if importlib.util.find_spec("pytest_timeout") else flags


def _with_pytest_flags(argv: list[str]) -> list[str]:
    """`argv` with `_pytest_flags` ahead of the pytest arguments given."""
    at = argv.index("--pytest-args") + 1 if "--pytest-args" in argv else len(argv)
    return [*argv[:at], *([] if "--pytest-args" in argv else ["--pytest-args"]), *(f" {flag}" for flag in _pytest_flags()), *argv[at:]]


@verb(
    "test",
    passthrough=True,
    complete=Packages(),
    help_text=f"Run colcon test and print a summary.\n\nDefaults to `{' '.join(TEST_DEFAULT_SELECT)}` unless a selection flag is given. Bare package names are shorthand for --packages-select. Asset store traffic goes to a dead loopback port unless ARENA_ASSETS_URL is set. A package that holds test files but ran no test fails, naming its test folders, a package without test files is listed as having none.",
)
def test(args: list[str]) -> None:
    import re

    from arena_cli.build import package_paths, resolve_packages, workspace

    argv = _select_args(args)
    if not any(re.match(r"^--packages-(select|select-regex|up-to|above|ignore)", a) for a in argv):
        argv = [*TEST_DEFAULT_SELECT, *argv]
    ws = workspace()
    try:
        pkgs = resolve_packages(argv)
    except CLIError:
        pkgs = []
    os.environ.setdefault("ARENA_ASSETS_URL", "http://127.0.0.1:9")
    os.environ["PYTEST_ADDOPTS"] = " ".join([os.environ.get("PYTEST_ADDOPTS", ""), *_pytest_flags()]).strip()
    test_rc = _run("colcon", "test", "--base-paths", *ws.base_paths, "--build-base", ws.build_base, "--install-base", ws.install_base, "--event-handlers", "console_direct+", *_with_pytest_flags(argv))
    from pathlib import Path

    from arena_cli.testsum import check_collection, summarize

    summary = ["arena test", ws.build_base]
    if pkgs:
        summary += ["--packages", *pkgs]
    summary_rc = summarize(summary)
    collection_rc = check_collection(Path(ws.build_base), package_paths(pkgs))
    sys.exit(test_rc or summary_rc or collection_rc)


@verb("deps", passthrough=True)
def deps(args: list[str]) -> None:
    """Install the workspace's ROS system dependencies via rosdep into this container, `arena feature docker commit` keeps them in the image."""
    from arena_cli import depcheck

    _exec(*depcheck.rosdep_argv("install", "-r", "-y", *args))


@verb("update", passthrough=True, complete=Flags({"--commit": "commit the container to its image when it gained system packages"}))
def update(args: list[str]) -> None:
    """Pull the Arena repos, apply pending patches, install the ROS system deps and refresh the python env, then build the workspace once, exit 2 when a step was skipped, 3 when only packages did not build.

    `arena update [--commit]`
    System packages land in this container's own layer, the venv and the tree are mounted from the host.
    `--commit`: afterwards commit the container to its image when its layer gained system packages, so a recreated container keeps them.
    Ends with a summary: system packages installed, rosdep check, python check, image, skipped steps.
    """
    import subprocess

    from arena_cli.pull import pull_main

    rc = pull_main(list(args))
    probe = subprocess.run(["python", "-c", "import pip.__main__"], capture_output=True, check=False)
    if probe.returncode:
        subprocess.run(["python", "-m", "ensurepip", "--upgrade"], stdout=subprocess.DEVNULL, check=False)
    if sys.stdout.isatty() and _host.outdated_half():
        print("The host side of this terminal is older than the checkout now: 'exit' and 'source arena' again, before the next 'arena upgrade' at the latest.")
    sys.exit(rc)


FEATURE_HELP = """Manage optional features.

install, update, and uninstall are common verbs, see each feature's
help page for its full verb list."""


def _feature_names() -> list[str]:
    return [name for name in sorted(_features.available()) if _features.load(name) is not None]


def _feature_desc(mod: ModuleType) -> str:
    return mod.DESCRIPTION.replace("\b", "").strip()


def _feature_short(name: str) -> str:
    mod = _features.load(name)
    return _feature_desc(mod).splitlines()[0] if mod is not None else ""


def _feature_group_help() -> str:
    out = ["Usage: arena feature COMMAND [ARGS]...", "", _indent(FEATURE_HELP)]
    installed = _reg_list()
    rows = [(("* " if name in installed else "  ") + name, _feature_short(name)) for name in _feature_names()]
    if rows:
        out += ["", "Commands (* = installed):", _listing(rows)]
    return "\n".join(out)


def _group_help(prefix: str, description: str, commands: dict[str, Verb]) -> str:
    out = [f"Usage: {prefix} COMMAND [ARGS]...", "", _indent(description)]
    rows = [(v.name, v.short) for v in commands.values() if not v.hidden]
    if rows:
        out += ["", "Commands:", _listing(rows)]
    return "\n".join(out)


def _group_cmd(prefix: str, description: str, commands: dict[str, Verb], args: list[str]) -> int:
    """Dispatch into a COMMANDS table the way `arena feature <name>` does."""
    if not args or args[0] in ("-h", "--help"):
        print(_group_help(prefix, description, commands))
        return 0
    v = commands.get(args[0])
    if v is None:
        raise CLIError(f"No such command '{args[0]}'. Commands: {', '.join(n for n, c in commands.items() if not c.hidden)}")
    if _wants_help(args[1:], v.passthrough):
        print(_verb_help(v, prefix))
        return 0
    return v.run(args[1:]) or 0


def _feature_cmd(args: list[str]) -> int:
    if not args or args[0] in ("-h", "--help"):
        print(_feature_group_help())
        return 0
    name, sub = args[0], args[1:]
    mod = _features.load(name)
    if mod is None:
        raise CLIError(f"No such feature '{name}'.")
    return _group_cmd(f"arena feature {name}", _feature_desc(mod), mod.COMMANDS, sub)


def _feature_commands(name: str) -> dict[str, Verb]:
    mod = _features.load(name)
    if mod is None:
        raise CLIError(f"No such feature '{name}'.")
    return mod.COMMANDS


def _feature_subs() -> dict[str, Sub]:
    return {name: Sub(_feature_commands(name)) for name in _feature_names()}


FEATURE_SPEC = Sub(_feature_subs)

_register(make_verb("feature", _feature_cmd, passthrough=True, help_text=FEATURE_HELP, complete=FEATURE_SPEC))
_register(make_verb("ft", _feature_cmd, passthrough=True, hidden=True, help_text="Alias for feature.", complete=FEATURE_SPEC))


@verb("shellinit", hidden=True)
def shellinit(args: list[str]) -> None:
    """Print shell init code for installed features, eval'd by `source arena`."""
    for name in _reg_list():
        mod = _features.load(name)
        if mod is None:
            continue
        v = mod.COMMANDS.get("source")
        if v is None:
            continue
        try:
            v.run([])
        except Exception as e:
            print(f"Failed to source {name}, skipping: {e}", file=sys.stderr)


@verb("train", passthrough=True, complete=LaunchArgs("arena_training", "training.launch.py", {"train_config": Files()}))
def train(args: list[str]) -> None:
    """Run DRL training (requires the training feature).

    `arena train train_config:=<yaml> [launch args]`.
    """
    clean_fastdds_shm()
    sys.exit(_feature_cmd(["training", "launch", *args]))


@verb("planners", hidden=True, passthrough=True, complete=Sub(lambda: _feature_commands("planners")))
def planners(args: list[str]) -> None:
    """Alias for feature planners."""
    sys.exit(_feature_cmd(["planners", *args]))


REGISTRY_VERBS = ("has", "require", "add", "remove", "list", "pull")


@verb("registry", complete=Sub({a: Nothing() if a == "list" else Static(_features.available) for a in REGISTRY_VERBS}))
def registry(args: list[str]) -> None:
    """Query or mutate the installed-features registry."""
    if not args or args[0] not in REGISTRY_VERBS:
        raise CLIError(f"registry needs one of: {', '.join(REGISTRY_VERBS)}")
    action, name = args[0], args[1] if len(args) > 1 else None
    if action == "list":
        for n in _reg_list():
            print(n)
        return
    if not name:
        raise CLIError(f"'registry {action}' needs a feature name")
    if action == "has":
        sys.exit(0 if _reg_has(name) else 1)
    elif action == "require":
        if not _reg_has(name):
            print(f"{name} is not installed; run 'arena feature {name} install' first.", file=sys.stderr)
            sys.exit(1)
    elif action == "add":
        _reg_add(name)
    elif action == "remove":
        _reg_remove(name)
    elif action == "pull":
        _reg_pull(name)


@verb("complete", hidden=True, passthrough=True)
def complete_(args: list[str]) -> None:
    """Print completion candidates for a command line (`arena` and every word up to the cursor). `--refresh` regenerates the manifest cache."""
    if args == ["--refresh"]:
        sys.exit(_complete.refresh(_env("ARENA_WS_DIR")))
    print("\n".join(_complete.complete(args[1:], _VERBS, SECTIONS, _env("ARENA_WS_DIR"))))


@verb("uninstall")
def uninstall(args: list[str]) -> None:
    """Remove the container, image, and workspace trees (host only)."""
    raise CLIError("host-level verb, run it from the host workspace: source arena uninstall")


@verb("deactivate")
def deactivate(args: list[str]) -> None:
    """Leave the arena environment."""
    raise CLIError("shell-level verb, handled by the arena shell function")


@verb("repair")
def repair(args: list[str]) -> None:
    """Repair the python venv (in-container only)."""
    raise CLIError("shell-level verb, handled by the arena shell function")


@verb("resource")
def resource(args: list[str]) -> None:
    """Re-source the arena environment."""
    raise CLIError("shell-level verb, handled by the arena shell function")
