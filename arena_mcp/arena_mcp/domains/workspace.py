from __future__ import annotations

import concurrent.futures
import os
import re
import subprocess
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from pydantic import Field

from arena_mcp.core import JOBS, Domain, Job, ToolError, cli

if TYPE_CHECKING:
    from arena_cli.complete import Static

domain = Domain(
    "workspace",
    """The workspace and its containers through the arena CLI: git state of every repo, arena update, features, net, rmw, anon, overview, theme and gpu settings, forks, robot submodules.
    Every tool that changes the tree, the .env or a container is marked destructive, long ones run as process jobs.
    Settings changes apply to new shells, the running container keeps its values until `source arena` recreates it on the host.""",
    requires=("arena_cli",),
)

FEATURE_ACTIONS = ("install", "update", "stop", "uninstall")
ROBOTS_ACTIONS = ("ls", "add", "rm", "update")
TASK_LAYER_ACTIONS = ("ls", "add", "rm", "update")
RECREATE = "applies once `source arena` on the host recreates the container, new shells in it pick it up at once"
NEXT_START = "applies to everything started from now on, no `source arena` needed"
ROW_RE = re.compile(r"^([a-z]+):\s+(.*)$")
GIT_ENV = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
UPDATE_SUMMARY = "update summary"


def _git(path: Path, *args: str) -> str:
    try:
        done = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, env=GIT_ENV, stdin=subprocess.DEVNULL, check=False, timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"git {' '.join(args)} did not finish within 60s in {path}") from exc
    if done.returncode != 0:
        raise ToolError(f"git {' '.join(args)} failed in {path}: {done.stderr.strip()}")
    return done.stdout


def repo_status(path: Path) -> dict[str, Any]:
    """Branch, upstream, ahead/behind and change counts of one repo, read without taking the index lock."""
    out: dict[str, Any] = {"changed": 0, "untracked": 0}
    for line in _git(path, "status", "--porcelain=v2", "--branch", "--untracked-files=normal", "--ignore-submodules=all").splitlines():
        if line.startswith("# branch.oid "):
            out["commit"] = line.split()[2][:12]
        elif line.startswith("# branch.head "):
            out["branch"] = line.split(maxsplit=2)[2]
        elif line.startswith("# branch.upstream "):
            out["upstream"] = line.split(maxsplit=2)[2]
        elif line.startswith("# branch.ab "):
            ahead, behind = line.split()[2:4]
            out["ahead"], out["behind"] = int(ahead), -int(behind)
        elif line.startswith("? "):
            out["untracked"] += 1
        elif line[:2] in ("1 ", "2 ", "u "):
            out["changed"] += 1
    out["dirty"] = bool(out["changed"] or out["untracked"])
    return out


SUBMODULE_STATES = {" ": "pinned", "+": "off_pin", "-": "uninitialized", "U": "conflict"}


def submodules(root: Path) -> list[tuple[str, str]]:
    """(path, state) of every submodule, recursively: pinned, off_pin (checked out away from the gitlink), uninitialized or conflict."""
    if not (root / ".gitmodules").is_file():
        return []
    out = []
    for line in _git(root, "submodule", "status", "--recursive").splitlines():
        if len(line) > 42:
            out.append((line[42:].split(" (", 1)[0].strip(), SUBMODULE_STATES.get(line[0], line[0])))
    return out


def tree_status(root: Path) -> dict[str, Any]:
    """The metarepo and every initialized submodule, each with repo_status."""
    subs = submodules(root)
    live = [path for path, state in subs if state != "uninitialized"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        statuses = dict(zip(live, pool.map(lambda rel: repo_status(root / rel), live), strict=True))
    repos = [{"path": ".", **repo_status(root)}]
    repos += [{"path": rel, "pin": state, **statuses[rel]} for rel, state in subs if rel in statuses]
    return {"root": str(root), "repos": repos, "uninitialized": [rel for rel, state in subs if state == "uninitialized"]}


def rows(text: str) -> dict[str, Any]:
    """The label: value rows an arena settings verb prints, warnings and other lines kept apart."""
    out: dict[str, Any] = {}
    warnings: list[str] = []
    notes: list[str] = []
    for line in text.splitlines():
        match = ROW_RE.match(line)
        if match and match.group(1) == "warning":
            warnings.append(match.group(2))
        elif match:
            out[match.group(1)] = match.group(2)
        elif line.strip():
            notes.append(line.strip())
    if warnings:
        out["warnings"] = warnings
    if notes:
        out["notes"] = notes
    return out


def _installed() -> list[str]:
    from arena_cli import common

    return common._reg_list()


def _feature(name: str) -> ModuleType:
    from arena_cli import features

    available = features.available()
    module = features.load(name) if name in available else None
    if module is None:
        raise ToolError(f"no feature {name!r} here", hint=f"features: {', '.join(available)}")
    return module


def _commands(module: ModuleType) -> list[str]:
    return [name for name, verb in module.COMMANDS.items() if not verb.hidden]


@domain.tool(read_only=True)
def workspace_status() -> dict[str, Any]:
    """Branch, upstream, ahead/behind and dirty state of the metarepo and every initialized submodule, installed features, and the net, rmw, anon, overview, theme and gpu settings with their sources."""
    out = tree_status(cli.arena_dir())
    out["features"] = _installed()
    out["settings"] = {"net": _read_setting("settings", "net"), "rmw": _read_setting("settings", "rmw"), "anon": _read_setting("settings", "anon"), "overview": _read_setting("settings", "overview"), "theme": _read_setting("settings", "theme"), "gpu": _read_setting("feature", "docker", "gpu")}
    return out


def _read_setting(*args: str) -> dict[str, Any]:
    done = cli.run(*args, timeout=60, check=False)
    if done["exit_code"] != 0:
        return {"unavailable": (done["stderr"] or done["stdout"]).strip().splitlines()[-1:]}
    return rows(done["stdout"])


def update_summary(job: Job) -> dict[str, Any]:
    """The exit code and the summary rows `arena update` ends with, the log tail when it stopped before them."""
    text = JOBS.tail(job.id, 200)
    _, found, summary = text.rpartition(UPDATE_SUMMARY)
    if not found:
        return {"exit_code": job.exit_code, "tail": "\n".join(text.splitlines()[-40:])}
    return {"exit_code": job.exit_code, **rows(summary)}


@domain.tool(destructive=True, open_world=True)
async def workspace_update(
    commit: Annotated[bool, Field(description="commit the container to its image when its layer gained system packages, so a recreated container keeps them (a no-op in a fork)")] = True,
) -> dict[str, Any]:
    """Run `arena update` as a job: pull every Arena repo, apply pending patches, install the ROS system deps, refresh and check the python env, build the workspace once.

    The result carries the summary rows (system packages installed, rosdep check, Fast DDS release, python check, image, skipped steps), exit code 2 when a step was skipped or failed, 3 when only packages did not build.
    """
    tokens = ["--commit"] if commit else []
    return (await cli.job("update", " ".join(["arena update", *tokens]), "update", *tokens, result=update_summary)).as_dict()


@domain.tool(read_only=True)
def workspace_features() -> list[dict[str, Any]]:
    """Every feature this context offers, whether it is installed, its summary and its commands."""
    from arena_cli import features

    installed = set(_installed())
    out = []
    for name in features.available():
        module = features.load(name)
        if module is None:
            continue
        summary = module.DESCRIPTION.replace("\b", "").strip().splitlines()[0]
        out.append({"name": name, "installed": name in installed, "summary": summary, "commands": _commands(module)})
    return out


@domain.tool(destructive=True, open_world=True)
async def workspace_feature(name: str, action: Annotated[str, Field(description="install, update, stop or uninstall, where the feature has that command")]) -> dict[str, Any]:
    """Run `arena feature <name> <action>` as a job."""
    module = _feature(name)
    offered = [command for command in _commands(module) if command in FEATURE_ACTIONS]
    if action not in offered:
        raise ToolError(f"feature {name} has no {action!r} action here", hint=f"actions: {', '.join(offered) or 'none'}")
    return (await cli.job("feature", f"arena feature {name} {action}", "feature", name, action)).as_dict()


def _setting(args: tuple[str, ...], value: str | None, values: list[str], applies: str = RECREATE) -> dict[str, Any]:
    if value is not None and value not in values:
        raise ToolError(f"unknown value {value!r}", hint=f"values: {', '.join(values)}")
    done = cli.run(*args, *([value] if value is not None else []), timeout=60)
    out = {**rows(done["stdout"]), "values": values}
    if value is not None:
        out["applies"] = applies
    return out


@domain.tool(destructive=True, idempotent=True)
def workspace_settings_net(value: Annotated[str | None, Field(description="isolated (a network of the container's own), local (the host's network, DDS on loopback) or lan (the host's network, every interface), None to read")] = None) -> dict[str, Any]:
    """Read or set the container's network and the ROS 2 scope through `arena settings net`, persisted as ARENA_NET in the workspace .env."""
    from arena_cli import settings

    return _setting(("settings", "net"), value, list(settings.NET_MODES))


@domain.tool(destructive=True, idempotent=True)
def workspace_settings_rmw(value: Annotated[str | None, Field(description="fastrtps (Fast DDS) or cyclonedds (Cyclone DDS), None to read")] = None) -> dict[str, Any]:
    """Read or set the ROS 2 middleware through `arena settings rmw`, persisted as ARENA_RMW in the workspace .env."""
    from arena_cli import settings

    return _setting(("settings", "rmw"), value, list(settings.RMW_MODES))


@domain.tool(destructive=True, idempotent=True)
def workspace_settings_anon(value: Annotated[str | None, Field(description="on (no Arena name, logo or colors) or off, None to read")] = None) -> dict[str, Any]:
    """Read or set through `arena settings anon` whether Arena leaves its name, logo and colors out of windows, pages and files, persisted as ARENA_ANON in the workspace .env. args {'anon': true} on a launch wins over it."""
    from arena_cli import settings

    return _setting(("settings", "anon"), value, list(settings.ANON_MODES), applies=NEXT_START)


@domain.tool(destructive=True, idempotent=True)
def workspace_settings_overview(value: Annotated[str | None, Field(description="on (steps and a live overview) or off (the full output), None to read")] = None) -> dict[str, Any]:
    """Read or set through `arena settings overview` what `arena launch` writes to a terminal, persisted as ARENA_OVERVIEW in the workspace .env. A launch without a terminal, every launch of this server included, writes the full output either way."""
    from arena_cli import settings

    return _setting(("settings", "overview"), value, list(settings.OVERVIEW_MODES), applies=NEXT_START)


@domain.tool(destructive=True, idempotent=True)
def workspace_settings_theme(value: Annotated[str | None, Field(description="auto (as the terminal, dark without one), dark or light, None to read")] = None) -> dict[str, Any]:
    """Read or set through `arena settings theme` whether Arena's windows look dark or light, persisted as ARENA_THEME in the workspace .env. args {'viz.theme': 'light'} on a launch wins over it."""
    from arena_cli import settings

    return _setting(("settings", "theme"), value, list(settings.THEME_MODES), applies=NEXT_START)


@domain.tool(destructive=True, idempotent=True)
def workspace_settings_gpu(value: Annotated[str | None, Field(description="on or off, None to read")] = None) -> dict[str, Any]:
    """Read or set NVIDIA GPU passthrough through `arena feature docker gpu`, persisted as ARENA_GPU in the workspace .env."""
    from arena_cli.features import docker

    return _setting(("feature", "docker", "gpu"), value, list(cast("Static", docker.COMMANDS["gpu"].complete).table()))


def fork_rows(text: str) -> list[dict[str, str]]:
    """The fork table `arena fork ls` prints."""
    lines = text.splitlines()
    if not lines or not lines[0].startswith("FORK"):
        return []
    keys = [key.lower() for key in lines[0].split()]
    out = []
    for line in lines[1:]:
        if not line.strip():
            break
        out.append(dict(zip(keys, line.split(), strict=False)))
    return out


@domain.tool(read_only=True)
def workspace_forks() -> dict[str, Any]:
    """Forks with kind, release, ROS domain and container state, plus the releases table, from `arena fork ls`."""
    text = cli.run("fork", "ls", timeout=120)["stdout"]
    return {"forks": fork_rows(text), "text": text}


def domain_rows(text: str) -> dict[int, list[str]]:
    """Domain -> holders from the table `arena fork domains` prints."""
    out: dict[int, list[str]] = {}
    for line in text.splitlines()[1:]:
        domain, _, holders = line.partition(" ")
        if domain.isdigit():
            out[int(domain)] = holders.strip().split(", ")
    return out


@domain.tool(read_only=True)
def workspace_fork_domains() -> dict[str, Any]:
    """ROS domains in use or held on the host's network with what holds each (forks and containers without a network of their own, bound RTPS ports, processes, claim files), from `arena fork domains`; `workspace_fork_new` with net host takes none of them."""
    text = cli.run("fork", "domains", timeout=120)["stdout"]
    return {"domains": domain_rows(text), "text": text}


@domain.tool(destructive=True)
async def workspace_fork_new(
    name: Annotated[str | None, Field(description="fork name, the lowest free pN when None, an existing stopped fork is started")] = None,
    from_fork: Annotated[str | None, Field(description="fork to snapshot instead of the dev tree, with its robots, features, builds, commits and uncommitted edits; only creates")] = None,
    net: Annotated[Literal["isolated", "host"] | None, Field(description="isolated (a network of its own) or host (the host's network, for a renderer shared by several forks or ROS tools outside), None for isolated unless ARENA_NET is lan; only for a new fork")] = None,
) -> dict[str, Any]:
    """Run `arena fork new [<name>] [--from <from_fork>] [--net <net>]` as a job."""
    args = [*([name] if name else []), *(["--from", _fork_name(from_fork)] if from_fork else []), *(["--net", net] if net else [])]
    return (await cli.job("fork", " ".join(["arena fork new", *args]), "fork", "new", *args)).as_dict()


def _fork_name(name: str) -> str:
    if not name or name.startswith("-"):
        raise ToolError(f"{name!r} is not a fork name", hint="workspace_forks lists them")
    return name


@domain.tool(destructive=True)
async def workspace_fork_down(name: str) -> dict[str, Any]:
    """Run `arena fork down <name>` as a job, deleting the fork's container and its edits."""
    return (await cli.job("fork", f"arena fork down {name}", "fork", "down", _fork_name(name))).as_dict()


@domain.tool(destructive=True)
async def workspace_fork_exec(name: str, command: Annotated[str, Field(description="a bash command line run in the fork's sourced arena environment on its own ROS domain")]) -> dict[str, Any]:
    """Run a command in a fork through `arena fork exec`, starting the fork if it is stopped, as a job."""
    return (await cli.job("fork", f"arena fork exec {name}: {command}", "fork", "exec", _fork_name(name), "bash", "-c", command)).as_dict()


def robot_rows(text: str) -> dict[str, list[str]]:
    """Ready and pending robots and components from `arena feature robots ls`."""
    out: dict[str, list[str]] = {"ready": [], "pending": []}
    for line in text.splitlines():
        if line.startswith("[x] "):
            out["ready"].append(line[4:].strip())
        elif line.startswith("[ ] "):
            out["pending"].append(line[4:].strip())
    return out


@domain.tool(destructive=True, open_world=True)
async def workspace_robots(
    action: Annotated[str, Field(description="ls (ready and pending robots), add (clone submodules, then deps and build), rm (deinit submodules) or update (refresh initialized ones, then deps and build)")],
    names: Annotated[list[str] | None, Field(description="robot names or component refs for add and rm, or ['--all'], rm also takes '-f'")] = None,
) -> dict[str, Any]:
    """Manage robot submodules through `arena feature robots <action>`, ls answers at once, the others run as jobs."""
    module = _feature("robots")
    offered = [command for command in _commands(module) if command in ROBOTS_ACTIONS]
    if action not in offered:
        raise ToolError(f"unknown action {action!r}", hint=f"actions: {', '.join(offered)}")
    if action == "ls":
        return robot_rows(cli.run("feature", "robots", "ls", timeout=120)["stdout"])
    if action in ("add", "rm") and not names:
        raise ToolError(f"{action} needs robot names", hint="names lists robots or components, ['--all'] takes every one, workspace_robots('ls') shows them")
    if action == "update" and names:
        raise ToolError("update takes no names, it refreshes every initialized robot submodule")
    args = list(names or [])
    return (await cli.job("robots", f"arena feature robots {action} {' '.join(args)}".strip(), "feature", "robots", action, *args)).as_dict()


def task_layer_rows(arena: Path) -> dict[str, Any]:
    """The built-in task layer and the optional ones under task_layers/, installed or available."""
    from arena_cli.features import tasks

    subs = tasks.layers(arena)
    return {
        "built_in": tasks.BUILTIN,
        "installed": [name for name, path in subs.items() if tasks.installed(arena, path)],
        "available": [name for name, path in subs.items() if not tasks.installed(arena, path)],
    }


@domain.tool(destructive=True, open_world=True)
async def workspace_task_layers(
    action: Annotated[str, Field(description="ls (built-in, installed and available task layers), add (clone the layer, then deps and build), rm (deinit it) or update (refresh the installed ones, then deps and build)")],
    names: Annotated[list[str] | None, Field(description="task layer names for add and rm, or ['--all']")] = None,
) -> dict[str, Any]:
    """Manage the optional task layers through `arena feature tasks <action>`, ls answers at once, the others run as jobs, an env selects one with task_layer:=<name>."""
    module = _feature("tasks")
    offered = [command for command in _commands(module) if command in TASK_LAYER_ACTIONS]
    if action not in offered:
        raise ToolError(f"unknown action {action!r}", hint=f"actions: {', '.join(offered)}")
    if action == "ls":
        return task_layer_rows(cli.arena_dir())
    if action in ("add", "rm") and not names:
        raise ToolError(f"{action} needs task layer names", hint="names lists task layers, ['--all'] takes every one, workspace_task_layers('ls') shows them")
    if action == "update" and names:
        raise ToolError("update takes no names, it refreshes every installed task layer")
    args = list(names or [])
    return (await cli.job("tasks", f"arena feature tasks {action} {' '.join(args)}".strip(), "feature", "tasks", action, *args)).as_dict()
