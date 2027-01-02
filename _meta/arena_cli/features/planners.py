"""planners feature: per-planner submodule management."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from xml.etree import ElementTree

from arena_cli import common, complete, venv_store
from arena_cli.common import Verb, make_verb
from arena_cli.complete import Flags, LaunchArgs, Static, Union
from arena_cli.features import Health, Steps

_NAME = "planners"
_SDK_SUBDIR = "arena_planners"

DESCRIPTION = (
    "Per-planner submodule management.\n\n"
    "\b\n"
    "  add <name...>        clone planner's submodules, fetch its weights and run its setup (alias: install)\n"
    "  rm <name...|--all>   deinit planner's submodules (alias: uninstall <name...>)\n"
    "  ls                   list planners, [x] ready, [ ] pending\n"
    "  check [--all]        verify planner submodules are initialized\n"
    "  update               refresh initialized planner submodules, their weights and their setup\n"
    "  uninstall            deinit all planner submodules\n"
    "  test [--preflight] [--lanes N] <name...|--all>  lockstep soak, or a short start-and-drive check, via the benchmark runner, over N lanes with --lanes, each in its own fork"
)


# one short crowded stage per contestant with the scheduler stepping the sim, so a
# planner that cannot keep its beat shows up as a stall in the run report
_SOAK_SUITE = {
    "launch": {"lockstep": True, "lockstep.paused": False, "headless": True},
    "references": False,
    "stages": [
        {
            "name": "soak",
            "map": "map_empty",
            "robot": "auto",
            "episodes": 2,
            "modes": {"robots": "random", "obstacles": "random"},
            "config": {
                "random": {
                    "dynamic": {"min": 4, "max": 6, "models": ["arenian"]},
                    "static": {"min": 3, "max": 6, "models": ["Warehouse/Object/Barrel_Plastic"]},
                    "interactive": {"min": 0, "max": 0},
                }
            },
            "timeout": "60s",
        }
    ],
}


_PREFLIGHT_STAGE = {
    "name": "preflight",
    "map": "map_empty",
    "robot": "auto",
    "episodes": 2,
    "modes": {"robots": "scenario", "obstacles": "scenario"},
    "config": {"scenario": {"file": "preflight"}},
    "timeout": "20s",
}

PREFLIGHT_VERDICT = ("--retries", "0", "--strict", "--efficacy", "0.5", "--spawn-budget", "120")
_PREFLIGHT_DEADLINE_S = 30
_VLA_PREFLIGHT_DEADLINE_S = 300


def _stage_slug(robot: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", robot).strip("-")


def preflight_suite(robots: list[str] | None = None, *, contestant_deadlines: bool = False) -> dict:
    """The preflight suite, one stage per robot when robots are named, else one stage on each contestant's own robot, with no planner deadline of its own under contestant_deadlines."""
    stages = [{**_PREFLIGHT_STAGE, "name": f"preflight-{_stage_slug(robot)}", "robot": robot} for robot in robots] if robots else [_PREFLIGHT_STAGE]
    deadline = {} if contestant_deadlines else {"robot.mobile.deadline": _PREFLIGHT_DEADLINE_S}
    return {**_SOAK_SUITE, "launch": {**_SOAK_SUITE["launch"], "env.bootstrap_timeout": 90, **deadline}, "stages": stages}


def preflight_contestants(contestants: list[dict]) -> list[dict]:
    """Contestants with their preflight planner deadline, the longer one under the vla driver."""
    return [{**contestant, "mobile": {**contestant["mobile"], "deadline": _VLA_PREFLIGHT_DEADLINE_S if contestant["mobile"]["driver"] == "vla" else _PREFLIGHT_DEADLINE_S}} for contestant in contestants]


def _registry() -> ModuleType:
    try:
        from arena_planners import registry
    except ImportError as e:
        raise common.CLIError("arena_planners is not importable, run 'arena pull' then 'arena repair'") from e
    return registry


def _arena() -> Path:
    return Path(common._env("ARENA_DIR"))


def _packages(arena: Path) -> list[str]:
    """Packages of the checked out planners, each building its own environment from the network."""
    return sorted(ElementTree.parse(manifest).findtext("name", "").strip() for manifest in (arena / _SDK_SUBDIR / "planners").glob("*/package.xml"))


def _build_command() -> str:
    """Build the workspace, the planner packages last and one at a time."""
    packages = _packages(_arena())
    return f"{{ arena build --packages-skip {' '.join(packages)}; arena build --executor sequential; }}" if packages else "arena build"


def build_workspace() -> int:
    return common._resourced(_build_command())


def _deps_build() -> int:
    """Install dependencies and build the workspace."""
    return common._resourced(f"arena deps && {_build_command()}")


def _set_git_ssh() -> None:
    os.environ.setdefault("GIT_SSH_COMMAND", common._git_ssh_command())


def _git(args: list[str], arena: Path, *, check: bool = True) -> int:
    return subprocess.run(["git", *args], cwd=arena, check=check).returncode


def _fetch_weights(arena: Path, planner: str) -> int:
    """Fetch a planner's declared weights and run its setup, naming the planner when either is incomplete."""
    rc = subprocess.run([sys.executable, "-m", "arena_planners", "fetch", planner], cwd=arena, check=False).returncode
    if rc:
        print(f"planners: {planner} is installed but its weights or its setup are incomplete, so it will not start: fix what is named above, then run `python3 -m arena_planners fetch {planner}`", file=sys.stderr)
    return rc


def _path_planners(subs: dict[str, list[str]]) -> dict[str, set[str]]:
    """{path: {planners tagging it}} (reverse of submodule_paths for sharing checks)."""
    out: dict[str, set[str]] = {}
    for planner, paths in subs.items():
        for p in paths:
            out.setdefault(p, set()).add(planner)
    return out


def _is_local_only(planner: str, subs: dict[str, list[str]]) -> bool:
    return planner not in subs


def cmd_ls(arena: Path, _args: argparse.Namespace) -> int:
    return subprocess.run([sys.executable, "-m", "arena_planners", "ls"], cwd=arena, check=False).returncode


def cmd_add(arena: Path, args: argparse.Namespace) -> int:
    reg = _registry()
    subs = reg.submodule_paths(arena)
    kinds = reg.kinds(arena)
    if args.all:
        if args.names:
            print("planners: --all is mutually exclusive with planner names", file=sys.stderr)
            return 2
        names = sorted(subs) + reg.local_planners(arena)
    else:
        if not args.names:
            print("planners: specify planner name(s) or --all", file=sys.stderr)
            return 2
        names = args.names
    rc = 0
    for planner in names:
        if _is_local_only(planner, subs):
            local = arena / reg.PLANNERS_SUBDIR / planner
            if (local / "planner.py").is_file():
                rc = _fetch_weights(arena, planner) or rc
            else:
                available = sorted(subs)
                avail_str = ", ".join(available) if available else "(none)"
                print(
                    f"planners: planner '{planner}' not found. Available: [{avail_str}].",
                    file=sys.stderr,
                )
                rc = 1
            continue
        paths = subs.get(planner)
        if paths is None:
            available = sorted(subs)
            avail_str = ", ".join(available) if available else "(none)"
            msg = f"planner '{planner}' not found. Available: [{avail_str}]."
            if available:
                msg += f" To install: arena feature planners add {available[0]}"
            print(f"planners: {msg}", file=sys.stderr)
            rc = 1
            continue
        _git(["-c", "protocol.file.allow=always", "submodule", "update", "--init", "--checkout", _SDK_SUBDIR], arena)
        sdk = arena / _SDK_SUBDIR
        for p in paths:
            sub_path = Path(p).relative_to(_SDK_SUBDIR).as_posix()
            _git(["-c", "protocol.file.allow=always", "submodule", "update", "--init", "--checkout", sub_path], sdk)
        if kinds.get(planner) == "nav2":
            print(f"planners: '{planner}' is a native Nav2 controller")
        else:
            rc = _fetch_weights(arena, planner) or rc
    return rc


def _sweep_setup() -> None:
    """Delete the setup results that no planner of this workspace links and no other workspace uses."""
    from arena_planners import setup_steps

    if os.environ.get("ARENA_FORK"):
        return
    removed, kept = setup_steps.sweep(venv_store.setup_references(Path(common._env("ARENA_WS_DIR"))))
    for name in removed:
        print(f"planners: setup result {name[:12]} deleted, no planner uses it")
    for name in kept:
        print(f"planners: setup result {name[:12]} kept in {setup_steps.results_root()}, another workspace may use it")


def cmd_rm(arena: Path, args: argparse.Namespace) -> int:
    reg = _registry()
    subs = reg.submodule_paths(arena)
    if args.all:
        if args.names:
            print("planners: --all is mutually exclusive with planner names", file=sys.stderr)
            return 2
        names = sorted(subs)
    else:
        if not args.names:
            print("planners: specify planner name(s) or --all", file=sys.stderr)
            return 2
        names = args.names
    remove_set = set(names)
    shared = _path_planners(subs)
    sdk = arena / _SDK_SUBDIR
    done: set[str] = set()
    rc = 0
    for planner in names:
        if _is_local_only(planner, subs):
            local = arena / reg.PLANNERS_SUBDIR / planner
            if (local / "planner.py").is_file():
                print(
                    f"planners: '{planner}' is a local directory; remove it manually",
                    file=sys.stderr,
                )
            else:
                available = sorted(subs)
                avail_str = ", ".join(available) if available else "(none)"
                print(
                    f"planners: planner '{planner}' not found. Available: [{avail_str}].",
                    file=sys.stderr,
                )
            rc = 1
            continue
        paths = subs.get(planner)
        if paths is None:
            available = sorted(subs)
            avail_str = ", ".join(available) if available else "(none)"
            print(
                f"planners: planner '{planner}' not found. Available: [{avail_str}].",
                file=sys.stderr,
            )
            rc = 1
            continue
        for p in paths:
            if p in done:
                continue
            # keep a shared path only if some planner outside this removal batch still tags it
            others = shared.get(p, set()) - remove_set
            if others and not args.force:
                print(f"planners: keeping '{p}' (still tagged by: {', '.join(sorted(others))})")
                continue
            if others:
                print(f"planners: force-removing '{p}' (also tagged by: {', '.join(sorted(others))})")
            sub_path = Path(p).relative_to(_SDK_SUBDIR).as_posix()
            _git(["submodule", "deinit", "-f", sub_path], sdk, check=False)
            done.add(p)
    _sweep_setup()
    return rc


def cmd_update(arena: Path, _args: argparse.Namespace) -> int:
    """Update every initialized planner submodule on its own and name the ones that failed."""
    sdk = arena / _SDK_SUBDIR
    if not (sdk / ".gitmodules").is_file():
        return 0
    reg = _registry()
    kinds = reg.kinds(arena)
    status = reg.submodule_status(arena)
    failed = [path for path in sorted(p for p, state in status.items() if state == "init") if _git(["submodule", "update", "--checkout", "--recursive", "--", Path(path).relative_to(_SDK_SUBDIR).as_posix()], sdk, check=False)]
    ready = [name for name, paths in reg.submodule_paths(arena).items() if all(status.get(p) == "init" and p not in failed for p in paths)]
    unfetched = [planner for planner in sorted(ready) + reg.local_planners(arena) if kinds.get(planner) != "nav2" and _fetch_weights(arena, planner)]
    if failed:
        print(f"planners: could not update {', '.join(failed)}, the other initialized planners are up to date", file=sys.stderr)
    return 1 if failed or unfetched else 0


def cmd_uninstall(arena: Path, _args: argparse.Namespace) -> int:
    reg = _registry()
    subs = reg.submodule_paths(arena)
    status = reg.submodule_status(arena)
    sdk = arena / _SDK_SUBDIR
    for p in (p for ps in subs.values() for p in ps):
        if status.get(p) == "init":
            sub_path = Path(p).relative_to(_SDK_SUBDIR).as_posix()
            _git(["submodule", "deinit", "-f", sub_path], sdk, check=False)
    _sweep_setup()
    return 0


def cmd_check(arena: Path, args: argparse.Namespace) -> int:
    reg = _registry()
    subs = reg.submodule_paths(arena)
    status = reg.submodule_status(arena)
    if not subs:
        if not args.quiet:
            print("planners: no planners registered")
        return 0
    if args.all and args.names:
        print("planners: --all is mutually exclusive with planner names", file=sys.stderr)
        return 2
    unknown = [name for name in args.names if name not in subs]
    if unknown:
        print(f"planners: {', '.join(unknown)} not registered. Available: [{', '.join(sorted(subs))}].", file=sys.stderr)
        return 2
    rc = 0
    for planner in args.names or sorted(subs):
        paths = subs[planner]
        pending = [p for p in paths if status.get(p) != "init"]
        if pending:
            rc = 1
            if not args.quiet:
                for p in pending:
                    print(f"[ ] {planner}: {p} not initialized")
        elif not args.quiet:
            for p in paths:
                print(f"[x] {planner}: {p}")
    return rc


def _names() -> list[str]:
    return sorted(_registry().submodule_paths(_arena()))


def _ready_names() -> list[str]:
    """Registered planners whose submodules are all initialized."""
    reg = _registry()
    arena = _arena()
    status = reg.submodule_status(arena)
    return sorted(name for name, paths in reg.submodule_paths(arena).items() if all(status.get(p) == "init" for p in paths))


def _contestants(names: list[str]) -> list[dict]:
    """Bridge planners run under the drl adapter (vla when they declare goal_inputs), anything else is a nav2 controller."""
    from arena_planners.resolver import is_vla

    arena = _arena()
    reg = _registry()
    kinds = reg.kinds(arena)
    local = set(reg.local_planners(arena))
    out = []
    for name in names:
        if kinds.get(name, "nav2") == "bridge" or name in local:
            driver = "vla" if is_vla(name, workspace_root=arena) else "drl"
            out.append({"name": name, "mobile": {"driver": driver, "planner": name}})
        else:
            out.append({"name": name, "mobile": {"driver": "nav2", "controller": name}})
    return out


_ALL = Flags({"--all": "every planner"})
_PREFLIGHT = Flags({"--preflight": "short start-and-drive check instead of the soak", "--lanes": "spread the planners over N lanes, each in its own fork"})
_SELECT = Union(Static(_names), _ALL)


def _run_add(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="arena planners add")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--all", action="store_true", help="fetch every planner")
    args = ap.parse_args(argv)
    _set_git_ssh()
    rc = cmd_add(_arena(), args)
    complete.invalidate(common._env("ARENA_WS_DIR"))
    return rc


def _run_rm(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="arena planners rm")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--all", action="store_true", help="remove every planner")
    ap.add_argument("-f", "--force", action="store_true", help="deinit shared paths too, co-tagged planners become pending")
    args = ap.parse_args(argv)
    _set_git_ssh()
    rc = cmd_rm(_arena(), args)
    complete.invalidate(common._env("ARENA_WS_DIR"))
    return rc


def _run_ls(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="arena planners ls")
    args = ap.parse_args(argv)
    _set_git_ssh()
    return cmd_ls(_arena(), args)


def _run_update(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="arena planners update")
    args = ap.parse_args(argv)
    _set_git_ssh()
    rc = cmd_update(_arena(), args)
    complete.invalidate(common._env("ARENA_WS_DIR"))
    return rc


def _run_check(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="arena planners check",
        description="Check that the submodules of every planner, or of the named ones, are initialized. Prints [x] or [ ] per submodule and exits 1 when one is not, see 'arena planners add'.",
    )
    ap.add_argument("names", nargs="*", help="planners to check, every registered planner when none is given")
    ap.add_argument("--all", action="store_true", help="every registered planner, the default")
    ap.add_argument("-q", "--quiet", action="store_true", help="print nothing, only the exit code")
    args = ap.parse_args(argv)
    _set_git_ssh()
    return cmd_check(_arena(), args)


def _run_uninstall_all(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="arena planners uninstall")
    args = ap.parse_args(argv)
    _set_git_ssh()
    rc = cmd_uninstall(_arena(), args)
    complete.invalidate(common._env("ARENA_WS_DIR"))
    return rc


def add(argv: list[str]) -> None:
    rc = _run_add(argv)
    sys.exit(_deps_build() or rc)


def update(argv: list[str]) -> None:
    rc = _run_update(argv)
    built = _deps_build()
    sys.exit(rc or built)


def rm(argv: list[str]) -> None:
    sys.exit(_run_rm(argv))


def ls(argv: list[str]) -> None:
    sys.exit(_run_ls(argv))


def check(argv: list[str]) -> None:
    sys.exit(_run_check(argv))


def install(argv: list[str]) -> None:
    rc = _run_add(argv)
    sys.exit(_deps_build() or rc)


def test(argv: list[str]) -> None:
    """Lockstep soak of planners via the benchmark runner.

    `arena planners test [--preflight] [--lanes N [--lane-cpus auto|off|<cpus>/...]] <name...|--all> [sim:=...] [KEY:=VALUE ...]`
    Soak: one crowded lockstep stage per planner, stall/rtf/beat table, exit 3 on a stall, 4 when the runner hung.
    `--preflight`: two episodes of map_empty's `preflight` scenario, verdict wedged/weak/ok per planner, exit 3 on either.
    `--all`: every initialized planner. `--lanes N`: spread the planners over N lanes, each in its own fork, pinned per `--lane-cpus` as in `arena evaluation benchmark`.
    KEY:=VALUE tokens and everything from the first other `--flag` on forward to the runner.
    """
    import json

    from arena_cli import evaluation, fork

    lanes, argv = fork.split_lanes(argv)
    head, rest = argv, []
    for i, a in enumerate(argv):
        if a.startswith("--") and a not in ("--all", "--preflight"):
            head, rest = argv[:i], argv[i:]
            break
    preflight = "--preflight" in head
    names = [a for a in head if ":=" not in a and not a.startswith("-")]
    rest = [a for a in head if ":=" in a] + rest
    if "--all" in head:
        if names:
            raise common.CLIError("planners test: --all is mutually exclusive with planner names")
        names = _ready_names()
        if not names:
            raise common.CLIError("planners test: no initialized planners, see 'arena planners check'")
    elif not names:
        raise common.CLIError("planners test: specify planner name(s) or --all, see 'arena planners ls'")
    contestants = _contestants(names)
    suite = _SOAK_SUITE
    verdict = ["--lockstep-verdict"]
    if preflight:
        contestants = preflight_contestants(contestants)
        suite = preflight_suite(contestant_deadlines=True)
        verdict = list(PREFLIGHT_VERDICT)
    contest = json.dumps(contestants)
    evaluation.benchmark(["--suite", json.dumps(suite), "--contest", contest, *verdict, *rest, *(["--lanes", str(lanes)] if lanes else [])])


def uninstall(argv: list[str]) -> None:
    if argv:
        sys.exit(_run_rm(argv))
    _run_uninstall_all([])
    sys.exit(0)


def health() -> Health:
    reg, arena = _registry(), _arena()
    status = reg.submodule_status(arena)
    partial = sorted(name for name, paths in reg.submodule_paths(arena).items() if 0 < sum(status.get(p) == "init" for p in paths) < len(paths))
    if partial:
        return False, f"partly initialized: {', '.join(partial)}, run 'arena planners add {' '.join(partial)}'"
    return True, "ok"


STEPS = Steps(lambda: _run_update([]))

COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        make_verb("add", add, passthrough=True, help_text="clone planner's submodules (alias: install)", complete=_SELECT),
        make_verb("update", update, passthrough=True, help_text="refresh initialized submodules"),
        make_verb("rm", rm, passthrough=True, help_text="deinit planner's submodules (alias: uninstall <name...>)", complete=Union(_SELECT, Flags({"-f": "deinit shared paths too"}))),
        make_verb("ls", ls, passthrough=True, help_text="list planners, [x] ready, [ ] pending"),
        make_verb("check", check, passthrough=True, help_text="check that planner submodules are initialized, all or the named ones, exit 1 when one is not", complete=Union(_SELECT, Flags({"-q": "quiet"}))),
        make_verb("install", install, passthrough=True, help_text="clone planner's submodules (alias for add)", complete=_SELECT),
        make_verb("uninstall", uninstall, passthrough=True, help_text="deinit all submodules (alias: rm --all)", complete=Static(_names)),
        make_verb("test", test, passthrough=True, complete=Union(_SELECT, _PREFLIGHT, LaunchArgs("arena_bringup", "arena_runtime.launch.py"))),
    ]
}
