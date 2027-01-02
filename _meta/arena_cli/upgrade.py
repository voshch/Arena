"""arena upgrade: check, record and switch the checkout, then hand over to the upgrade code of the branch switched to."""

import json
import os
import subprocess
import sys
import time

from arena_cli import features, host
from arena_cli.common import CLIError, _env, _reg_list

TARGET = "lyrical"
STATE_FORMAT = "arena-upgrade/1"
STATE_FILE = "upgrade.json"
ARRIVE = "--arrive"
CLEAN = "--clean"
UNFINISHED = ("departed", "kept", "aside", "failed")
REMOTE = "refs/remotes/origin/"

HELP = f"""Move this workspace to another distro branch of Arena.

`arena upgrade [BRANCH] [--yes | --dry-run]`. BRANCH is a distro branch
of Arena on origin, {TARGET} when left out. It says what it will do and
asks first, `--yes` starts without asking, `--dry-run` prints the
checks and the detailed plan and changes nothing. Runs
outside the dev container, whichever shell it is typed in: the shell ends
when the container is recreated and `source arena` enters the new one by
itself. It refuses while Arena or one of its submodules holds uncommitted
changes or commits no remote has, while git fails in one of them, or
while forks exist, and it refuses a branch that has no .ros-distro and
upgrade code of its own or that is of the distro this workspace is on.
Then it records the state in .arena-host/upgrade.json,
switches Arena to BRANCH and hands over to that branch's own upgrade code,
which keeps the old image and trees, builds the new image, recreates the
container and brings the workspace back up. An upgrade that stopped
halfway is resumed by the same command. Removing what was kept is a verb
of the branch upgraded to. The log is .arena-host/last.log in the
workspace.
"""


def _git(rel: str, *args: str) -> subprocess.CompletedProcess[str]:
    """git in a repo below src, in the dev container while it runs, else on the mounted tree."""
    ids = features.containers("arena")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if ids:
        command = ["bash", "-c", 'arena_docker exec -e GIT_TERMINAL_PROMPT=0 -w "$1" "$2" git "${@:3}"', "git", f"/opt/arena_ws/src/{rel}", ids[0], *args]
    else:
        command = ["git", "-C", os.path.join(_env("ARENA_WS_DIR"), "src", rel), *args]
    return subprocess.run(command, env=env, capture_output=True, text=True, check=False)


def _lines(rel: str, *args: str) -> list[str]:
    return [line for line in _git(rel, *args).stdout.splitlines() if line.strip()]


def _checked(rel: str, *args: str) -> list[str]:
    """Output lines of a git command that must succeed."""
    done = _git(rel, *args)
    if done.returncode:
        raise CLIError(f"{rel}: git {args[0]} failed: {(done.stderr or done.stdout).strip() or f'exit {done.returncode}'}")
    return [line for line in done.stdout.splitlines() if line.strip()]


def submodules() -> list[str]:
    """Every initialized submodule below Arena, recursively, as paths relative to Arena."""
    return _checked("Arena", "submodule", "--quiet", "foreach", "--recursive", "echo $displaypath")


def pins(subs: list[str]) -> dict[str, str]:
    """The commit each submodule's parent records for it."""
    known, out = set(subs), {}
    for path in subs:
        parent, _, name = path.rpartition("/")
        while parent and parent not in known:
            parent, _, head = parent.rpartition("/")
            name = f"{head}/{name}"
        recorded = _lines(f"Arena/{parent}".rstrip("/"), "rev-parse", "--verify", "--quiet", f"HEAD:{name}")
        if recorded:
            out[path] = recorded[0]
    return out


def blockers(subs: list[str]) -> list[str]:
    """One line per repo that would lose work or cannot be read: tracked changes, commits on HEAD that neither a remote nor the parent's pin holds, a failing git."""
    found = []
    pinned = pins(subs)
    for path in ["", *subs]:
        rel = f"Arena/{path}".rstrip("/")
        try:
            changed = _checked(rel, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")
            ahead = _checked(rel, "rev-list", "--count", "HEAD", "--not", "--remotes", *([pinned[path]] if path in pinned else []))
        except CLIError as e:
            found.append(str(e))
            continue
        if changed:
            found.append(f"{rel}: {len(changed)} uncommitted change(s)")
        if ahead != ["0"]:
            found.append(f"{rel}: {ahead[0] if ahead else 'an unknown number of'} commit(s) on no remote")
    return found


def forks() -> list[str]:
    root = os.path.join(_env("ARENA_WS_DIR"), "build", ".forks")
    return sorted(name for name in (os.listdir(root) if os.path.isdir(root) else []) if name != "releases" and os.path.isdir(os.path.join(root, name)))


def refusals() -> tuple[list[str], list[str]]:
    """The initialized submodules, and what keeps the checkout from being switched."""
    try:
        subs = submodules()
    except CLIError as e:
        return [], [str(e)]
    return subs, blockers(subs) + [f"fork {name} exists, run 'arena fork down {name}' first" for name in forks()]


def plan(old: str, branch: str, image: str) -> list[str]:
    return [
        f"switch Arena to {branch}",
        f"commit the container to {image}-{old}, or to {image}-{old}-<time> when that image exists",
        f"move build, install, log and the venv to {host.STATE_DIR}/{old}-<time>",
        f"build the image of {branch} and recreate the container",
        "first boot: arena update and arena build",
        "check out the submodules the old tree had, commit the image, arena healthcheck",
    ]


def state_path() -> str:
    return os.path.join(host.state_dir(), STATE_FILE)


def write_state(path: str, state: dict) -> None:
    with open(f"{path}.new", "w") as f:
        json.dump(state, f, indent=2)
        f.write("\n")
    os.replace(f"{path}.new", path)


def read_state(path: str) -> dict:
    try:
        with open(path) as f:
            state = json.load(f)
    except (OSError, ValueError) as e:
        raise CLIError(f"cannot read the upgrade state {path}: {e}") from e
    if state.get("format") != STATE_FORMAT:
        raise CLIError(f"{path} is not an {STATE_FORMAT} file")
    return state


def prior_state(path: str, old: str, branch: str) -> dict | None:
    """The unfinished upgrade to branch that this run resumes, None for a new one."""
    if not os.path.exists(path):
        return None
    prior = read_state(path)
    stage = prior.get("stage", "done")
    if prior.get("to") == branch and stage in UNFINISHED:
        return prior
    if prior.get("to") == branch == old and stage == "done":
        raise CLIError(f"this workspace was upgraded from {prior['from']} to {branch} on {prior['started']} and still keeps the old trees and image. Run 'arena upgrade {CLEAN}' to drop them, then upgrade again")
    return None


def shelve(path: str) -> None:
    """Keep the finished state of an earlier upgrade under its own name."""
    if os.path.exists(path):
        os.replace(path, os.path.join(os.path.dirname(path), f"upgrade.{read_state(path).get('started', 'earlier')}.json"))


def targets() -> dict[str, str]:
    """The distro of every branch of origin that carries the arriving half of an upgrade."""
    refs = [ref for ref in _lines("Arena", "for-each-ref", "--format=%(refname)", REMOTE) if ref != f"{REMOTE}HEAD"]
    if not refs:
        return {}
    arriving = {line.split(":")[0] for line in _lines("Arena", "grep", "-l", "-e", "^def arrive(", *refs, "--", "_meta/arena_cli/upgrade.py")}
    distros = (line.split(":", 2) for line in _lines("Arena", "grep", "-e", ".", *refs, "--", ".ros-distro"))
    return {ref.removeprefix(REMOTE): distro.strip() for ref, _, distro in distros if ref in arriving}


def unreachable(branch: str, old: str, reachable: dict[str, str], resumed: bool, fetched: bool) -> str | None:
    """Why this workspace cannot be upgraded to branch, None when it can."""
    if fetched and branch in reachable and (resumed or reachable[branch] != old):
        return None
    if not fetched:
        reason = "origin gave no such branch"
    elif branch in reachable:
        reason = f"this workspace is on {old} already"
    else:
        reason = "that branch has no .ros-distro or no upgrade code of its own to hand over to"
    others = sorted(name for name, distro in reachable.items() if distro != old)
    return f"cannot upgrade to '{branch}': {reason}. From {old} this workspace can go to: {', '.join(others) or 'no branch of origin'}"


def ask(old: str, branch: str) -> int:
    """Say what the upgrade will do and start it on a yes."""
    print(f"""Upgrade this workspace from {old} to {branch}. This will:
  - keep your data, worlds and settings
  - move the old build aside
  - build the new image, then all packages
  - reinstall your features and run the health check""")
    if not host.terminal_follows():
        print(host.CANNOT_FOLLOW)
    if not sys.stdin.isatty():
        print(f"nothing was changed, there is no terminal to ask in: 'arena upgrade {branch} --yes' starts it")
        return 1
    try:
        answer = input("Continue? [y/N] " if host.terminal_follows() else "Type 'anyway' to start it without the log, Enter stops: ")
    except (EOFError, KeyboardInterrupt):
        print()
        answer = ""
    if answer.strip().lower() not in (("y", "yes") if host.terminal_follows() else ("anyway",)):
        print("nothing was changed")
        return 1
    return host.escape(["upgrade", branch, "--yes"])


def depart(argv: list[str]) -> int:
    """Check, record and switch the checkout, then hand over to the upgrade code of the branch switched to."""
    rest = [arg for arg in argv if arg not in ("--dry-run", "--yes")]
    if len(rest) > 1 or (rest and rest[0].startswith("-")):
        raise CLIError(f"expected 'arena upgrade [BRANCH] [--yes | --dry-run]', BRANCH is a distro branch of Arena on origin such as {TARGET}, got: {' '.join(argv)}")
    dry = "--dry-run" in argv
    branch = rest[0] if rest else TARGET
    old, image = _env("ARENA_ROS_DISTRO"), _env("ARENA_IMAGE")
    print("checking the workspace...", flush=True)
    fetched = _git("Arena", "fetch", "--recurse-submodules=no", "origin", branch).returncode == 0 and bool(_lines("Arena", "rev-parse", "--verify", "--quiet", f"{REMOTE}{branch}"))
    reachable = targets()
    path = os.path.join(_env("ARENA_WS_DIR"), host.STATE_DIR, STATE_FILE)
    resumed = prior_state(path, old, branch) if fetched and branch in reachable else None
    refusal = unreachable(branch, old, reachable, resumed is not None, fetched)
    if refusal:
        raise CLIError(refusal)
    subs, found = refusals()
    if resumed is not None:
        print(f"arena upgrade: resuming the upgrade from {resumed['from']} to {branch} started {resumed['started']} (stage {resumed['stage']})")
    elif dry:
        print(f"arena upgrade: {old} to {branch}")
    for step in plan(resumed["from"] if resumed is not None else old, branch, image) if dry else []:
        print(f"  {step}")
    if found:
        raise CLIError("refusing to upgrade, commit and push or remove these first:\n" + "\n".join(f"  {line}" for line in found))
    if dry:
        print(f"nothing was changed, run 'arena upgrade {branch}' to do it")
        return 0
    if "--yes" not in argv:
        return ask(resumed["from"] if resumed is not None else old, branch)
    current = _lines("Arena", "rev-parse", "--abbrev-ref", "HEAD")
    if resumed is None:
        shelve(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_state(path, {"format": STATE_FORMAT, "stage": "departed", "from": old, "from_branch": current[0] if current else "", "to": branch, "image": image, "features": _reg_list(), "submodules": subs, "started": time.strftime("%Y%m%d-%H%M%S")})
    if current != [branch]:
        known = _lines("Arena", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}")
        switched = _git("Arena", "switch", branch) if known else _git("Arena", "switch", "--create", branch, "--track", f"origin/{branch}")
        if switched.returncode:
            raise CLIError(f"could not switch Arena to {branch}: {switched.stderr.strip()}")
    merged = _git("Arena", "merge", "--ff-only", f"origin/{branch}")
    if merged.returncode:
        raise CLIError(f"could not fast-forward Arena's {branch} to origin/{branch}: {merged.stderr.strip()}")
    script = os.path.join(_env("ARENA_DIR"), "_meta", "docker", "source")
    sys.stdout.flush()
    os.execvp("bash", ["bash", script, "upgrade", ARRIVE, path])


def run(argv: list[str]) -> int:
    if argv[:1] in ([ARRIVE], [CLEAN]):
        raise CLIError(f"'{argv[0]}' belongs to the branch upgraded to, this branch only starts an upgrade")
    return depart(argv)
