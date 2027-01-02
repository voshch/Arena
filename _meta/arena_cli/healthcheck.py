"""arena healthcheck: whether this install, every installed feature and a launch in every installed simulator work."""

import contextlib
import functools
import io
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from arena_cli import common, depcheck, evaluation, features, settings
from arena_cli.build import blocking, own_packages, packages, stale_packages, workspace
from arena_cli.common import CLIError, make_verb
from arena_cli.complete import Flags, LaunchArgs, Union
from arena_cli.host import FOLLOWED_ENV

BUILT = Path("/.built")
SHOWN_STALE = 8
LOG_TAIL = 15
WEAK_OR_WEDGED = 3
ISAAC_START_S = 900
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
FRAME_S = 0.1
FOLLOWED_FRAME_S = 5
ROW_UP = "\033[1A\033[K"
LABEL_WIDTH = 16
GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
RESET = "\033[0m"

Step = features.Health


def row(label: str, tag: str, text: str = "", color: str = "") -> str:
    shown = f"{color}{tag}{RESET}" if color else tag
    return " ".join(part for part in (f"{label:<{LABEL_WIDTH}}", f"[{shown}]", text) if part)


class Phase:
    """The phase of a running preflight, read incrementally from its benchmark log."""

    TOTAL = re.compile(rb"Starting step .* \(env=\d+, (\d+) episodes\)")
    EPISODE = re.compile(rb"episode record: id=(\d+) outcome=1 \(RUNNING\)")
    FETCH = b"fetching the assets of world"
    FETCHED = b"Arena Benchmark:"
    LOADING = b"still loading spawn_env"
    SHUTDOWN = b"benchmark: shutting down arena runtime"

    def __init__(self, log: Path, clock: Callable[[], float] = time.monotonic, loading: str = "starting") -> None:
        self.log = log
        self.loading = loading
        self.clock = clock
        self.start = clock()
        self.offset = 0
        self.total = 0
        self.label = "starting"

    def __call__(self) -> str:
        with contextlib.suppress(OSError), self.log.open("rb") as f:
            f.seek(self.offset)
            chunk = f.read()
            complete = chunk.rfind(b"\n") + 1
            self.offset += complete
            for line in chunk[:complete].splitlines():
                self._feed(line)
        return f"{self.label} ({int(self.clock() - self.start)}s)"

    def _feed(self, line: bytes) -> None:
        if total := self.TOTAL.search(line):
            self.total = int(total.group(1))
        elif episode := self.EPISODE.search(line):
            self.label = f"episode {int(episode.group(1))}/{self.total}"
        elif self.LOADING in line:
            self.label = self.loading
        elif self.FETCHED in line:
            self.label = "starting"
        elif self.FETCH in line:
            self.label = "downloading assets"
        elif self.SHUTDOWN in line:
            self.label = "shutting down"


def step(label: str, work: Callable[[], Step], text: str | Callable[[], str] = "", stream: TextIO | None = None) -> bool:
    """Run `work` under a spinner row on a terminal or in an upgrade and leave `[OK]` or `[FAIL] reason` in its place."""
    out = stream or sys.stdout
    live = out.isatty() and os.environ.get("TERM") != "dumb"
    color = live and not os.environ.get("NO_COLOR")
    followed = callable(text) and os.environ.get(FOLLOWED_ENV) == "1"
    up = ""
    done = threading.Event()

    def spin() -> None:
        nonlocal up
        for frame in itertools.cycle(SPINNER):
            now = text() if callable(text) else text
            if live:
                out.write("\r\033[K" + row(label, frame, now, YELLOW if color else ""))
            else:
                out.write(up + row(label, frame, now) + "\n")
                up = ROW_UP
            out.flush()
            if done.wait(FRAME_S if live else FOLLOWED_FRAME_S):
                return

    spinner = threading.Thread(target=spin, daemon=True)
    if live or followed:
        spinner.start()
    try:
        ok, detail = work()
    finally:
        done.set()
        if spinner.is_alive():
            spinner.join()
        if live:
            out.write("\r\033[K")
    print(up + row(label, "OK", "" if detail.startswith("ok") else detail, GREEN if color else "") if ok else up + row(label, "FAIL", detail, RED if color else ""), file=out, flush=True)
    return ok


def shell(env: dict[str, str]) -> Step:
    if env.get("ARENA_CONTAINER"):
        return True, "ok"
    return False, "not in the arena container, enter it with 'source arena'"


def boot(marker: Path) -> Step:
    if marker.is_file():
        return True, "ok"
    return False, "first boot is still running, wait for 'Initial setup complete' in the container log"


def venv(venv_dir: Path) -> Step:
    if (venv_dir / ".installed").is_file():
        return True, "ok"
    return False, f"{venv_dir} is not provisioned, run 'arena repair'"


def build(stale: list[str], own: list[str], strays: list[str]) -> Step:
    """Fails for the stale packages of Arena's own, naming the strays that keep them from being built, and only lists others."""
    if not stale:
        return True, "ok, nothing stale"
    names = own or stale
    shown = " ".join(names[:SHOWN_STALE]) + (f" and {len(names) - SHOWN_STALE} more" if len(names) > SHOWN_STALE else "")
    if not own:
        return True, f"not built: {shown}"
    return False, f"{len(own)} stale package(s): {shown}{f', kept from being built by {" ".join(strays)}' if strays else ''}, run 'arena build'"


def _build() -> Step:
    stale, known = [package for package, _ in stale_packages(workspace())], packages()
    own = own_packages(stale)
    return build(stale, own, sorted({name for package in own for name in blocking(known, package, set(stale) - set(own))}))


def sims(installed: list[str], tokens: list[str]) -> tuple[list[str], list[str]]:
    """The simulators to launch, a sim:= token alone or every installed one, and the tokens without it."""
    chosen = [token.split(":=", 1)[1] for token in tokens if token.startswith("sim:=")]
    rest = [token for token in tokens if not token.startswith("sim:=")]
    return chosen or settings._defaults().available_sims(installed), rest


def verdict(rc: int) -> str:
    if rc == 0:
        return "ok"
    if rc == WEAK_OR_WEDGED:
        return "wedged or weak"
    return f"failed (exit {rc})"


def _parse(argv: list[str]) -> tuple[bool, list[str]]:
    launch, tokens = True, []
    for arg in argv:
        if arg == "--no-launch":
            launch = False
        elif ":=" in arg:
            tokens.append(arg)
        else:
            raise CLIError(f"unknown argument '{arg}', expected --no-launch or KEY:=VALUE launch arguments")
    return launch, tokens


def _launch(sim: str, tokens: list[str]) -> int:
    from arena_cli.features import planners

    log = Path(common._env("ARENA_WS_DIR")) / "log" / "healthcheck" / f"{sim}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    suite, budget, loading = planners.preflight_suite(), [], "starting"
    if sim == "isaac":
        suite["launch"]["env.bootstrap_timeout"] = ISAAC_START_S
        budget = ["--spawn-budget", str(ISAAC_START_S)]
        loading = "starting, takes minutes the first time"
    argv = evaluation.benchmark_argv(["--suite", json.dumps(suite), "--contest", json.dumps([{"name": "default"}]), *planners.PREFLIGHT_VERDICT, *budget, f"sim:={sim}", *tokens])
    rc = 0

    def preflight() -> Step:
        nonlocal rc
        with log.open("w") as out:
            rc = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, check=False).returncode
        return rc == 0, f"{verdict(rc)}, log {log}"

    if not step(f"launch {sim}", preflight, Phase(log, loading=loading)):
        print("\n".join(log.read_text(errors="replace").splitlines()[-LOG_TAIL:]))
    return rc


def _quiet(health: Callable[[], Step]) -> Step:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return health()


def run(argv: list[str]) -> None:
    """Check that this install, every installed feature and a launch in every installed simulator work.

    `arena healthcheck [--no-launch] [KEY:=VALUE ...]`
    Container checks, in order and stopping at the first that fails: shell (inside the arena container),
    boot (first boot finished), venv (the python venv is provisioned).
    Then the install checks, each run: python (the venv meets every requirement the tree declares and matches the locks),
    rosdep (every system package the tree's rosdep keys resolve to is installed), fastdds (Fast DDS is at least the release Arena needs),
    build (no package of Arena's own is stale for `arena build`, others are listed).
    Then one check per installed feature (its submodules, repos, containers or definitions), each naming the command that fixes it.
    Then, when the install checks pass, two episodes of map_empty's `preflight` scenario in every installed simulator
    through the benchmark runner, verdict wedged/weak/ok, each run logged under log/healthcheck/.
    `--no-launch`: skip the launches. `sim:=<sim>` launches that simulator alone, other KEY:=VALUE tokens go to every launch.
    Exit 0 when everything passes, 1 on a failed check, 3 on a wedged or weak launch.
    """
    launch, tokens = _parse(argv)
    checks: list[tuple[str, Callable[[], Step]]] = [
        ("shell", lambda: shell(dict(os.environ))),
        ("boot", lambda: boot(BUILT)),
        ("venv", lambda: venv(Path(common._env("ARENA_VENV_DIR")))),
    ]
    for label, check in checks:
        if not step(label, check):
            sys.exit(1)
    installs: list[tuple[str, Callable[[], Step]]] = [
        ("python", lambda: depcheck.python(Path(common._env("ARENA_DIR")), Path(common._env("ARENA_VENV_DIR")))),
        ("rosdep", lambda: depcheck.rosdep(Path(common._env("ARENA_WS_DIR")))),
        (f"fastdds >= {depcheck.FASTDDS_FLOOR}", lambda: depcheck.fastdds(common._env("ARENA_ROS_DISTRO"))),
        ("build", _build),
    ]
    ready = all([step(label, check) for label, check in installs])
    installed = common._reg_list()
    healthy = ready
    for name in installed:
        module = features.load(name)
        if module is None:
            continue
        health = module.health if common._reg_done(name) else lambda name=name: (False, f"install or uninstall stopped half way, run 'arena feature {name} install' or 'uninstall'")
        healthy = step(name, functools.partial(_quiet, health)) and healthy
    codes = [0 if healthy else 1]
    targets, tokens = sims(installed, tokens)
    if launch and not ready:
        codes.append(int(not step("launch", lambda: (False, "skipped, fix the failed install checks first"))))
    elif launch and not targets:
        codes.append(int(not step("launch", lambda: (False, "no simulator installed, install one with 'arena feature gazebo install'"))))
    elif launch:
        codes += [_launch(sim, tokens) for sim in targets]
    sys.exit(WEAK_OR_WEDGED if WEAK_OR_WEDGED in codes else max(codes))


VERB = make_verb(
    "healthcheck",
    run,
    passthrough=True,
    complete=Union(Flags({"--no-launch": "skip the preflight launches"}), LaunchArgs("arena_bringup", "arena_runtime.launch.py")),
)
