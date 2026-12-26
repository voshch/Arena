from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from arena_mcp.core import JOBS, Domain, Job, ToolError, cli, proc
from arena_mcp.core.jobs import data_dir, tail_file

domain = Domain(
    "system",
    """Stack lifecycle through the arena CLI: launch a simulation or a bare runtime, stop gracefully, list stacks, read process, shm, GPU and log state, build, test, install deps, preload worlds.
    Launches, builds and tests are process jobs (jobs_status, jobs_log), they keep running when the server exits.
    A launch takes what `arena launch` takes, rviz included unless headless, and like it adds envs to a runtime that is already up.""",
)

LAUNCH_KINDS = ("launch", "runtime")
LAUNCH_RE = re.compile(r"arena_bringup[./]supervisor|(^|[/\s])ros2 (launch|run) ")
INTERPRETER_RE = re.compile(r"(python|ruby)[\d.]*")
STACK_PROGRAM_RE = re.compile(r"(^|/)(arena_bringup|arena_runtime|arena_humansim)[/.]|(^|/)(gzserver|gz (sim|server)|ros2 (launch|run))$")
SUBCOMMAND_PROGRAMS = {"gz", "ros2"}
STACK_GRACE_S = proc.GRACE_INT_S + proc.GRACE_TERM_S + proc.GRACE_KILL_S
HEALTH_FAIL = re.compile(r"^(\S+(?: \S+){0,2})\s+\[FAIL\] ?(.*)$", re.MULTILINE)

ArgValue = str | int | float | bool


def launch_tokens(owned: dict[str, ArgValue | None], args: dict[str, ArgValue] | None) -> list[str]:
    """The KEY:=VALUE tokens of an arena launch or arena runtime call, refusing args keys the tool's own parameters set."""
    extra = args or {}
    for key in extra:
        if key in owned:
            raise ToolError(f"{key} is set by its own parameter, not through args", hint=f"args may not hold {', '.join(owned)}")
    return [f"{key}:={_arg_value(value)}" for key, value in {**owned, **extra}.items() if value is not None]


def _arg_value(value: ArgValue) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _tail_result(lines: int = 40) -> Callable[[Job], dict[str, Any]]:
    def result(job: Job) -> dict[str, Any]:
        return {"exit_code": job.exit_code, "tail": JOBS.tail(job.id, lines)}

    return result


@domain.tool(destructive=True)
async def system_launch(
    sim: Annotated[str, Field(description="simulator backend, one of the registered sims (dummy, flatsim, gazebo, isaac, mujoco, ...)")],
    env_n: Annotated[int, Field(description="envs to start, or to add to a runtime that is already up")] = 1,
    world: str | None = None,
    robot: str | None = None,
    args: Annotated[dict[str, ArgValue] | None, Field(description="further launch arguments as {name: value}, e.g. {'task.robots': 'random'}")] = None,
    headless: Annotated[bool, Field(description="headless:=true, which hides the simulator GUI and, unless args sets viz, rviz")] = False,
) -> dict[str, Any]:
    """Start `arena launch` as a job, which adds env_n envs to a runtime that is already up."""
    if env_n < 1:
        raise ToolError("env_n must be at least 1")
    tokens = launch_tokens({"sim": sim, "env.n": env_n, "world": world, "robot": robot, "headless": True if headless else None}, args)
    job = await cli.job("launch", f"arena launch {' '.join(tokens)}", "launch", *tokens)
    return job.as_dict()


@domain.tool(destructive=True)
async def system_runtime(
    sim: Annotated[str, Field(description="simulator backend, one of the registered sims")],
    world: str | None = None,
    args: Annotated[dict[str, ArgValue] | None, Field(description="further runtime launch arguments as {name: value}")] = None,
    headless: Annotated[bool, Field(description="headless:=true, which hides the simulator GUI")] = False,
) -> dict[str, Any]:
    """Start `arena runtime` (sim and arena_runtime_node, no envs) as a job."""
    tokens = launch_tokens({"sim": sim, "world": world, "headless": True if headless else None}, args)
    job = await cli.job("runtime", f"arena runtime {' '.join(tokens)}", "runtime", *tokens)
    return job.as_dict()


def _children() -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            parent = proc.parent_of(int(entry.name))
            if parent is not None:
                out.setdefault(parent, []).append(int(entry.name))
    return out


def tree(pid: int) -> list[int]:
    """pid and every live descendant."""
    children = _children()
    found: list[int] = []
    stack = [pid]
    while stack:
        current = stack.pop()
        if current in found or not proc.alive(current):
            continue
        found.append(current)
        stack.extend(children.get(current, []))
    return found


Stamped = tuple[int, int | None]


def _stamped(pids: list[int]) -> list[Stamped]:
    return [(pid, proc.start_time(pid)) for pid in pids]


def _live(targets: list[Stamped]) -> list[Stamped]:
    return [(pid, start) for pid, start in targets if proc.alive(pid, start)]


def _survivors(job: Job) -> list[Stamped]:
    return _live([(entry["pid"], entry["start"]) for entry in job.progress.get("survivors", [])])


def _stoppable() -> list[Job]:
    return [job for kind in LAUNCH_KINDS for job in JOBS.list(kind=kind) if job.state == "running" or _survivors(job)]


def _launch_job(job_id: str | None) -> Job:
    if job_id is not None:
        job = JOBS.get(job_id)
        if job.kind not in LAUNCH_KINDS or job.pid is None:
            raise ToolError(f"job {job_id} is a {job.kind} job, not a launch", hint="system_stacks lists the launch jobs")
        return job
    running = _stoppable()
    if len(running) == 1:
        return running[0]
    if not running:
        raise ToolError("no launch job is running", hint="system_stacks also lists Arena processes this server did not start")
    raise ToolError(f"{len(running)} launch jobs are running, pass job_id", hint=", ".join(f"{job.id} ({job.title})" for job in running))


async def stop_step(job: Job, grace_s: float) -> dict[str, Any]:
    """One rung of the stop ladder: SIGINT to a live launch group, else SIGTERM and then SIGKILL to its survivors' groups, then a wait of up to grace_s for every process."""
    assert job.pid is not None
    attempt = int(job.progress.get("stop_attempts", 0)) + 1
    if job.alive:
        targets = _stamped(tree(job.pid))
        sent = signal.SIGINT if proc.signal_group(job.pid, signal.SIGINT) else None
    else:
        targets = _survivors(job)
        sent = signal.SIGTERM if attempt <= 2 else signal.SIGKILL
        delivered = [pid for pid, _ in targets if proc.signal_group(pid, sent)]
        if not delivered:
            sent = None
    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace_s
    while _live(targets) and loop.time() < deadline:
        await asyncio.sleep(0.5)
    survivors = _live(targets)
    job.progress.update(stop_attempts=attempt, survivors=[{"pid": pid, "start": start} for pid, start in survivors])
    job.save()
    out: dict[str, Any] = {
        "job": job.id,
        "signal": sent.name if sent is not None else None,
        "stopped": not survivors,
        "survivors": [{"pid": pid, "cmdline": proc.cmdline(pid)} for pid, _ in survivors],
    }
    if survivors:
        out["hint"] = "call system_stop again to escalate"
    return out


async def _cancel_stack(job: Job) -> str:
    step: dict[str, Any] = {}
    for grace in (STACK_GRACE_S, proc.GRACE_TERM_S, proc.GRACE_KILL_S):
        step = await stop_step(job, grace)
        if step["stopped"]:
            return f"stopped by {step['signal']}" if step["signal"] else "not running"
    return f"survivors {[entry['pid'] for entry in step['survivors']]}"


JOBS.stopper(LAUNCH_KINDS, _cancel_stack)


@domain.tool(destructive=True)
async def system_stop(
    job_id: Annotated[str | None, Field(description="the launch job, None for the only running one")] = None,
    grace_s: Annotated[float, Field(description="seconds to wait for every process of the stack to exit, at most 300")] = STACK_GRACE_S,
) -> dict[str, Any]:
    """SIGINT a launch job's process group and wait for its whole process tree, each further call escalates to SIGTERM, then SIGKILL."""
    if not 0 < grace_s <= 300:
        raise ToolError("grace_s must be in (0, 300]")
    return await stop_step(_launch_job(job_id), grace_s)


def _foreign(exclude: set[int]) -> list[dict[str, Any]]:
    matched: dict[int, str] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in exclude:
            continue
        line = proc.cmdline(int(entry.name))
        if LAUNCH_RE.search(line):
            matched[int(entry.name)] = line
    return [{"pid": pid, "cmdline": line} for pid, line in sorted(matched.items()) if proc.parent_of(pid) not in matched]


@domain.tool(read_only=True)
def system_stacks() -> dict[str, Any]:
    """Launch jobs of this server that still have processes, with their counts, plus outermost Arena launch processes (ros2 launch/run, the arena launch supervisor) it did not start."""
    jobs = []
    owned: set[int] = set(proc.ancestry())
    for job in _stoppable():
        roots = ([job.pid] if job.state == "running" and job.pid is not None else []) + [pid for pid, _ in _survivors(job)]
        members = list(dict.fromkeys(pid for root in roots for pid in tree(root)))
        owned.update(members)
        jobs.append({**job.as_dict(), "processes": len(members)})
    return {"jobs": jobs, "other": _foreign(owned)}


def node_log(root: Path, node: str, *, scan: int = 300) -> Path:
    """The newest log under root (two levels deep) named after the node's base name, or else carrying lines of its logger."""
    base = node.rstrip("/").rsplit("/", 1)[-1]
    named = re.compile(re.escape(base) + r"(_\d+_\d+)?\.log")
    logger = re.compile(rb"[\[.]" + re.escape(node.strip("/").replace("/", ".").encode()) + rb"\]")
    if not root.is_dir():
        raise ToolError(f"no ROS log directory at {root}", hint="set ROS_LOG_DIR, or the node has not logged yet")
    files = sorted((path for pattern in ("*.log", "*/*.log") for path in root.glob(pattern) if path.is_file()), key=lambda path: path.stat().st_mtime, reverse=True)[:scan]
    for path in files:
        if named.fullmatch(path.name):
            return path
    for path in files:
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - 65536))
            if logger.search(handle.read()):
                return path
    raise ToolError(f"no log of {node} among the {len(files)} newest files under {root}", hint="pass the node's base name, e.g. arena_env_node")


def _benchmarks_root() -> Path:
    return data_dir() / "benchmarks"


def _run_dir(run_id: str) -> Path:
    if run_id in {"", ".", ".."} or Path(run_id).name != run_id:
        raise ToolError(f"{run_id!r} is not a run id", hint="evaluation_runs lists the runs")
    return _benchmarks_root() / run_id


def _roslog_dirs(run: Path) -> list[Path]:
    return sorted(path for path in run.glob("roslog*") if path.is_dir() and path.name.partition(".")[0] == "roslog")


def _roslog_run(run_id: str | None) -> Path | None:
    if run_id is not None:
        run = _run_dir(run_id)
        return run if _roslog_dirs(run) else None
    root = _benchmarks_root()
    runs = [run for run in root.iterdir() if run.is_dir() and _roslog_dirs(run)] if root.is_dir() else []
    return max(runs, key=lambda run: max(path.stat().st_mtime for roslog in _roslog_dirs(run) for path in [roslog, *roslog.glob("*.log")]), default=None)


def _run_node_log(run: Path, node: str) -> Path:
    found = []
    for roslog in _roslog_dirs(run):
        with contextlib.suppress(ToolError):
            found.append(node_log(roslog, node))
    if not found:
        raise ToolError(f"no log of {node} in the roslogs of run {run.name}", hint="pass the node's base name, e.g. arena_env_node")
    return max(found, key=lambda path: path.stat().st_mtime)


def _stack_process(pid: int) -> bool:
    try:
        argv = [arg for arg in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0") if arg]
    except OSError:
        return False
    if "--ros-args" in argv:
        return True
    if argv and INTERPRETER_RE.fullmatch(Path(argv[0]).name):
        argv = argv[1:]
        while argv and argv[0].startswith("-") and argv[0] not in {"-c", "-m"}:
            argv = argv[1:]
        if argv[:1] == ["-c"]:
            return False
        if argv[:1] == ["-m"]:
            argv = argv[1:]
    if not argv:
        return False
    program = " ".join(argv[:2]) if Path(argv[0]).name in SUBCOMMAND_PROGRAMS else argv[0]
    return STACK_PROGRAM_RE.search(program) is not None


def _arena_processes(exclude: set[int]) -> tuple[list[dict[str, Any]], int]:
    matched: dict[int, str] = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and int(entry.name) not in exclude and _stack_process(int(entry.name)):
            matched[int(entry.name)] = proc.cmdline(int(entry.name))
    return [{"pid": pid, "cmdline": line} for pid, line in sorted(matched.items()) if proc.parent_of(pid) not in matched], len(matched)


def _shm_usage() -> dict[str, Any] | None:
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return None
    usage = shutil.disk_usage(shm)
    total_mb = round(usage.total / (1024 * 1024), 1)
    used_mb = round(usage.used / (1024 * 1024), 1)
    avail_mb = round(usage.free / (1024 * 1024), 1)
    used_pct = round(100.0 * usage.used / usage.total, 1) if usage.total > 0 else 0.0
    return {"total_mb": total_mb, "used_mb": used_mb, "avail_mb": avail_mb, "used_pct": used_pct}


def _count(field: str) -> int | None:
    return int(field) if field.isdigit() else None


def _gpu_summary() -> list[dict[str, Any]] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None
    gpus: list[dict[str, Any]] = []
    for raw_line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in raw_line.split(",")]
        if len(parts) >= 5:
            gpus.append(
                {
                    "index": _count(parts[0]),
                    "name": parts[1],
                    "memory_used_mb": _count(parts[2]),
                    "memory_total_mb": _count(parts[3]),
                    "utilization_pct": _count(parts[4]),
                }
            )
    return gpus


@domain.tool(read_only=True)
def system_resources(
    run_id: Annotated[str | None, Field(description="benchmark run whose roslog files to list, the run whose roslogs changed last when omitted")] = None,
) -> dict[str, Any]:
    """Outermost live stack processes, /dev/shm and GPU use, and the newest roslog files of a benchmark run."""
    excluded = set(proc.ancestry())
    processes, process_count = _arena_processes(excluded)
    run = _roslog_run(run_id)
    if run_id is not None and run is None:
        raise ToolError(f"no roslog directory for run {run_id!r}", hint="evaluation_runs lists available runs")
    roslogs = _roslog_dirs(run) if run is not None else []
    recent_logs = sorted((path for roslog in roslogs for path in roslog.glob("*.log")), key=lambda path: path.stat().st_mtime, reverse=True)[:15]
    return {
        "arena_processes": processes,
        "process_count": process_count,
        "shm": _shm_usage(),
        "gpus": _gpu_summary(),
        "run_id": run.name if run is not None else None,
        "roslog_dirs": [str(roslog) for roslog in roslogs],
        "recent_roslogs": [f"{path.parent.name}/{path.name}" for path in recent_logs],
    }


@domain.tool(read_only=True)
def system_logs(
    job_id: Annotated[str | None, Field(description="a job whose log to read")] = None,
    node: Annotated[str | None, Field(description="a ROS node name or base name whose newest ROS log file to read")] = None,
    run_id: Annotated[str | None, Field(description="a benchmark run whose roslog directories to search for node instead of the ROS log directory")] = None,
    lines: int = 200,
) -> dict[str, Any]:
    """The tail of a job's log, of a node's newest ROS log file, or, with neither, of the only running launch job."""
    if not 0 < lines <= 5000:
        raise ToolError("lines must be in (0, 5000]")
    if job_id is not None and node is not None:
        raise ToolError("pass job_id or node, not both")
    if run_id is not None and node is None:
        raise ToolError("run_id needs node", hint="evaluation_runs lists the runs")
    if node is not None:
        if run_id is not None:
            run = _roslog_run(run_id)
            if run is None:
                raise ToolError(f"no roslog directory for run {run_id!r}", hint="evaluation_runs lists available runs")
            path = _run_node_log(run, node)
            return {"node": node, "run_id": run_id, "path": str(path), "log": tail_file(path, lines)}
        from rclpy.logging import get_logging_directory

        path = node_log(Path(get_logging_directory()), node)
        return {"node": node, "path": str(path), "log": tail_file(path, lines)}
    job = JOBS.get(job_id) if job_id is not None else _launch_job(None)
    return {"job": job.id, "state": job.state, "path": str(job.log_path), "log": JOBS.tail(job.id, lines)}


@domain.tool(destructive=True)
async def system_build(packages: Annotated[list[str] | None, Field(description="package names (each built with every package above it) or colcon selection flags, None for the whole workspace")] = None) -> dict[str, Any]:
    """Run `arena build` as a job."""
    names = list(packages or [])
    return (await cli.job("build", f"arena build {' '.join(names)}".strip(), "build", *names, result=_tail_result())).as_dict()


@domain.tool(destructive=True)
async def system_rebuild(package: Annotated[str, Field(description="package whose build and install trees, and those of every package above it, are deleted and rebuilt")]) -> dict[str, Any]:
    """Run `arena rebuild <package>` as a job."""
    return (await cli.job("rebuild", f"arena rebuild {package}", "rebuild", package, result=_tail_result())).as_dict()


@domain.tool()
async def system_test(
    package: str,
    pytest_args: Annotated[list[str] | None, Field(description="arguments for pytest, passed as colcon --pytest-args, e.g. ['-k', 'reset']")] = None,
) -> dict[str, Any]:
    """Run `arena test <package>` (colcon test plus the failure summary) as a job."""
    extra = ["--pytest-args", *pytest_args] if pytest_args else []
    return (await cli.job("test", f"arena test {package}", "test", package, *extra, result=_tail_result(80))).as_dict()


@domain.tool()
async def system_healthcheck(
    launch: Annotated[bool, Field(description="also run the preflight launch (two map_empty episodes) in every installed simulator, False for the install and feature checks only")] = True,
    args: Annotated[dict[str, ArgValue] | None, Field(description="launch arguments for the preflights, {'sim': 'gazebo'} launches that simulator alone")] = None,
) -> dict[str, Any]:
    """Run `arena healthcheck` (shell, first boot, venv, python requirements and locks, rosdep system packages, Fast DDS release, stale build, every installed feature, then a preflight launch per installed simulator) as a job, exit 0 when everything passes.

    The result lists each failed check with the reason and the command that fixes it.
    """
    tokens = ([] if launch else ["--no-launch"]) + launch_tokens({}, args)
    return (await cli.job("healthcheck", f"arena healthcheck {' '.join(tokens)}".strip(), "healthcheck", *tokens, result=_health_result)).as_dict()


def _health_result(job: Job) -> dict[str, Any]:
    text = JOBS.tail(job.id, 60)
    failed = {match.group(1): match.group(2) for match in HEALTH_FAIL.finditer(text)}
    return {"exit_code": job.exit_code, "failed": failed, "tail": text}


@domain.tool(destructive=True, open_world=True)
async def system_deps() -> dict[str, Any]:
    """Run `arena deps` (rosdep install of the workspace's system dependencies) as a job."""
    return (await cli.job("deps", "arena deps", "deps", result=_tail_result())).as_dict()


@domain.tool(open_world=True, idempotent=True)
async def system_preload(world: str, dry_run: Annotated[bool, Field(description="report what is missing without downloading")] = False) -> dict[str, Any]:
    """Run `arena preload <world>` as a job, fetching the world's and its scenarios' assets into the local cache."""
    extra = ["--dry-run"] if dry_run else []
    return (await cli.job("preload", f"arena preload {world}", "preload", world, *extra, result=_tail_result())).as_dict()
