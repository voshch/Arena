"""arena upgrade: move a workspace to another distro branch, run outside the dev container."""

import configparser
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree

from arena_cli import features, host
from arena_cli.common import CLIError, _env, _env_set, _reg_done, _reg_list
from arena_cli.settings import _env_value

TARGET = "lyrical"
STATE_FORMAT = "arena-upgrade/1"
STATE_FILE = "upgrade.json"
ARRIVE = "--arrive"
CLEAN = "--clean"
UNFINISHED = ("departed", "kept", "aside", "failed")
REMOTE = "refs/remotes/origin/"

HELP = f"""Move this workspace to another distro branch of Arena, or drop what an upgrade kept.

`arena upgrade [BRANCH] [--yes | --dry-run]`. BRANCH is a distro branch
of Arena on origin, {TARGET} when left out. It says what it will do and
asks first, `--yes` starts without asking, `--dry-run` prints the
checks and the detailed plan and changes nothing. Runs
outside the dev container, whichever shell it is typed in: the shell ends
when the container is recreated and `source arena` enters the new one by
itself. It refuses while Arena or one of its submodules holds uncommitted
changes or commits no remote has, while git fails in one of them, or
while forks exist. Then it switches Arena to BRANCH, moves the checked-out
submodules to its pins, commits the old container to <image>-<old distro>
(never over an image of that name),
moves build, install, log and the venv to .arena-host/<old distro>-<time>
in the workspace, builds the image of BRANCH, recreates the container,
lets its first boot update and build, checks out the submodules the old
tree had, commits the image and runs `arena healthcheck`. Data, assets,
.env and the installed features stay. A dev container on the host's
network stays on it: a workspace that names no network gets
ARENA_NET=local in .env. A planner below arena_planners/planners that
does not build does not fail the upgrade when nothing outside it needs
its packages: the last lines name it, its error and the commands that
build it again or remove it. An upgrade that stopped halfway is resumed
by the same command, from the state in .arena-host/upgrade.json. After
an attempt that ran to its end and failed, it keeps what that attempt
built and builds what is missing. After one that was stopped, it moves
what was built to .arena-host/failed-<time> and builds again. One that
failed only after its build, in the image commit or the healthcheck,
runs just those again while Arena and its submodules stand on the
commits it built.

`arena upgrade {CLEAN} [--yes [IMAGE...]]` lists the trees and images
the recorded upgrades of this workspace kept and removes them with
`--yes`. It also lists, with their size, the images the workspace was
built on before the upgrade and is not built on now. Another workspace
may use those, so `--yes` removes only the ones named after it. Anything
else under .arena-host or named like the image is listed and left alone.
It refuses to remove what an unfinished upgrade still needs.

The first boot may take ARENA_FIRST_BOOT_TIMEOUT seconds (default 3 h).
The log is .arena-host/last.log in the workspace.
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


def readable(path: str) -> str:
    """The state file, or in the dev container, which does not mount its folder, a copy read through the engine."""
    ws = host.workspace()
    text = features.engine_output(["run", "--rm", "-v", f"{ws}:{ws}:ro", "--entrypoint", "cat", _env("ARENA_IMAGE"), f"{ws}/{host.STATE_DIR}/{STATE_FILE}"]) if features.in_container() else None
    if not text:
        return path
    copy = os.path.join(tempfile.gettempdir(), STATE_FILE)
    with open(copy, "w") as f:
        f.write(text)
    return copy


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
    if not sys.stdin.isatty():
        print(f"nothing was changed, there is no terminal to ask in: 'arena upgrade {branch} --yes' starts it")
        return 1
    try:
        answer = input("Continue? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        print()
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        print("nothing was changed")
        return 1
    return host.escape(["upgrade", branch, "--yes"])


def depart(argv: list[str]) -> int:
    """Check, record and switch the checkout, then hand over to the upgrade code of the branch switched to."""
    rest = [arg for arg in argv if arg not in ("--dry-run", "--yes")]
    if len(rest) > 1 or (rest and rest[0].startswith("-")):
        raise CLIError(f"expected 'arena upgrade [BRANCH] [--yes | --dry-run]' or 'arena upgrade {CLEAN}', BRANCH is a distro branch of Arena on origin such as {TARGET}, got: {' '.join(argv)}")
    dry = "--dry-run" in argv
    branch = rest[0] if rest else TARGET
    old, image = _env("ARENA_ROS_DISTRO"), _env("ARENA_IMAGE")
    print("checking the workspace...", flush=True)
    fetched = _git("Arena", "fetch", "--recurse-submodules=no", "origin", branch).returncode == 0 and bool(_lines("Arena", "rev-parse", "--verify", "--quiet", f"{REMOTE}{branch}"))
    reachable = targets()
    path = os.path.join(_env("ARENA_WS_DIR"), host.STATE_DIR, STATE_FILE)
    resumed = prior_state(readable(path), old, branch) if fetched and branch in reachable else None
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


TREES = (("build", "build"), ("install", "install"), ("log", "log"), ("venv", os.path.join("src", "Arena", ".venv")))


def _image_exists(name: str) -> bool:
    return features.engine_output(["image", "inspect", "--format", "{{.Id}}", name]) is not None


def free_image_name(image: str, distro: str, stamp: str) -> str:
    """<image>-<distro>, or <image>-<distro>-<stamp> when an image of that name exists."""
    name = f"{image}-{distro}"
    return f"{name}-{stamp}" if _image_exists(name) else name


def keep_image(image: str, kept: str) -> None:
    """Keep the dev container as the image `kept` with what was installed into it, the image alone when no container exists."""
    from arena_cli.features import docker

    ids = features.containers("arena", all_states=True)
    if _image_exists(kept):
        raise CLIError(f"the image {kept} exists, refusing to overwrite it")
    if ids:
        if docker.commit_to(ids[0], kept):
            raise CLIError(f"could not commit the container to {kept}")
    elif features.engine(["tag", image, kept]):
        raise CLIError(f"could not keep the image {image} as {kept}")


def engine_images() -> dict[str, dict]:
    """Every image of the engine by id, with its names, size and layers."""
    out: dict[str, dict] = {}
    for untagged in ([], ["--filter", "dangling=true"]):
        for line in (features.engine_output(["image", "ls", "--no-trunc", "--format", "{{.ID}} {{.Repository}}:{{.Tag}} {{.Size}}", *untagged]) or "").splitlines():
            ident, name, size = line.split(maxsplit=2)
            entry = out.setdefault(ident.removeprefix("sha256:"), {"names": [], "size": size, "layers": []})
            if "<none>" not in name and name not in entry["names"]:
                entry["names"].append(name)
    for line in (features.engine_output(["image", "inspect", "--format", "{{.Id}} {{range .RootFS.Layers}}{{.}},{{end}}", *out]) or "").splitlines() if out else []:
        ident, _, layers = line.partition(" ")
        out[ident.removeprefix("sha256:")]["layers"] = [layer for layer in layers.split(",") if layer]
    return out


def built_on(listed: dict[str, dict]) -> list[str]:
    """Ids of this workspace's images and of every image they are built on."""
    tag = _env("ARENA_IMAGE").rpartition(":")[2]
    own = [entry["layers"] for entry in listed.values() if any(name.rpartition(":")[2] == tag for name in entry["names"])]
    return sorted(ident for ident, entry in listed.items() if entry["layers"] and any(layers[: len(entry["layers"])] == entry["layers"] for layers in own))


def left_behind(kept: list[str]) -> dict[str, str]:
    """Images the workspace was built on before its finished upgrades and is not now, by name or short id, with their size."""
    listed = engine_images()
    before = {ident for state in recorded_states() if finishing_verb(state) is None for ident in state.get("built_on", [])}
    out = {}
    for ident in sorted((before & set(listed)) - set(built_on(listed))):
        names = listed[ident]["names"]
        if not set(names) & set(kept):
            out[names[0] if names else ident[:12]] = listed[ident]["size"]
    return out


def keep_network() -> bool:
    """Name the host's network in .env for a workspace that names none and whose dev container is on it, True when it did."""
    ids = features.containers("arena", all_states=True)
    if not ids or _env_value("ARENA_NET"):
        return False
    network = features.engine_output(["inspect", "--format", "{{.HostConfig.NetworkMode}}", ids[0]])
    if network is None or network.strip() != "host":
        return False
    _env_set("ARENA_NET", "local")
    return True


def set_aside(distro: str, stamp: str) -> tuple[str, list[str]]:
    """Move the trees no other distro can use to .arena-host/<distro>-<stamp>, empty ones in their place, returning the directory and the trees it holds."""
    ws = _env("ARENA_WS_DIR")
    aside = os.path.join(host.state_dir(), f"{distro}-{stamp}")
    os.makedirs(aside, exist_ok=True)
    for name, path in TREES:
        source, kept = os.path.join(ws, path), os.path.join(aside, name)
        if os.path.isdir(source) and os.listdir(source):
            if os.path.exists(kept):
                raise CLIError(f"{kept} exists, refusing to move {source} over it")
            shutil.move(source, kept)
        os.makedirs(source, exist_ok=True)
    return aside, [name for name, _ in TREES if os.path.isdir(os.path.join(aside, name))]


def sync_submodules() -> None:
    """Check the initialized submodules out at the pins of the branch switched to."""
    done = _git("Arena", "submodule", "update", "--recursive", "--checkout")
    if done.returncode:
        raise CLIError(f"could not move the submodules to the pins of the new branch: {(done.stderr or done.stdout).strip() or f'exit {done.returncode}'}")
    print(f"arena upgrade: {done.stdout.count('Submodule path')} checked-out submodule(s) moved to the pins of the new branch")


def restore_submodules(state: dict) -> list[str]:
    """Check out the recorded submodules the new tree declares but did not initialize, returning them."""
    have = set(submodules())
    declared = set()
    for rel in ["", *sorted(have)]:
        base = f"Arena/{rel}".rstrip("/")
        declared |= {f"{rel}/{line.split()[-1]}".lstrip("/") for line in _lines(base, "config", "--file", ".gitmodules", "--get-regexp", r"\.path$")}
    missing = sorted(path for path in state["submodules"] if path in declared and path not in have)
    known = have | set(missing)
    for path in missing:
        parent, _, name = path.rpartition("/")
        while parent and parent not in known:
            parent, _, head = parent.rpartition("/")
            name = f"{head}/{name}"
        _git(f"Arena/{parent}".rstrip("/"), "submodule", "update", "--init", name)
    return missing


def _size(path: str) -> str:
    out = subprocess.run(["du", "-sh", path], capture_output=True, text=True, check=False).stdout.split()
    return out[0] if out else "?"


def leftovers(state: dict) -> list[str]:
    """What is kept of the distro the upgrade left, and the verb that drops it."""
    aside = os.path.join(_env("ARENA_WS_DIR"), host.STATE_DIR, state["aside"])
    stopped = [name for name in sorted(os.listdir(host.state_dir())) if name.startswith("failed-") and os.path.isdir(os.path.join(host.state_dir(), name))]
    return [
        f"kept of {state['from']}: the trees {', '.join(state['trees']) or 'none'} in {os.path.join(host.workspace(), host.STATE_DIR, state['aside'])} ({_size(aside)}) and the image {state['kept_image']}",
        *([f"kept of attempts that stopped: {', '.join(f'{name} ({_size(os.path.join(host.state_dir(), name))})' for name in stopped)} in {os.path.join(host.workspace(), host.STATE_DIR)}"] if stopped else []),
        f"to remove what is kept once this works: arena upgrade {CLEAN}",
    ]


AFTER_BUILD = ("image commit", "arena healthcheck")
PLANNERS = os.path.join("src", "Arena", "arena_planners")


def packages() -> dict[str, tuple[str, set[str]]]:
    """Every package below src by name: its folder and the packages its manifest depends on."""
    found: dict[str, tuple[str, set[str]]] = {}
    for folder, dirs, files in os.walk(os.path.join(_env("ARENA_WS_DIR"), "src")):
        dirs[:] = [] if "COLCON_IGNORE" in files or "package.xml" in files else [name for name in dirs if not name.startswith(".")]
        if "COLCON_IGNORE" in files or "package.xml" not in files:
            continue
        try:
            manifest = ElementTree.parse(os.path.join(folder, "package.xml")).getroot()
        except ElementTree.ParseError:
            continue
        found[(manifest.findtext("name") or "").strip()] = (folder, {(node.text or "").strip() for node in manifest if node.tag.endswith("depend")})
    return found


def planner_folders() -> dict[str, list[str]]:
    """Each planner checkout below src/Arena/arena_planners/planners, with the planner names registered for it."""
    root = os.path.join(_env("ARENA_WS_DIR"), PLANNERS)
    listed = configparser.ConfigParser()
    listed.read(os.path.join(root, ".gitmodules"))
    out = {}
    for section in listed.sections():
        path = listed[section].get("path", "").strip()
        if section.startswith("submodule ") and path.startswith("planners/"):
            out[os.path.join(root, path)] = listed[section].get("planner", "").split() or [os.path.basename(path)]
    return out


def _first_error(package: str) -> str:
    """The first line of a package's build that names an error, with the line after it when it ends in a colon."""
    try:
        with open(os.path.join(_env("ARENA_WS_DIR"), "log", "latest_build", package, "stderr.log"), errors="replace") as f:
            lines = [line.strip() for line in f if line.strip() and "***" not in line]
    except OSError:
        return "no build log"
    at = next((i for i, line in enumerate(lines) if "error" in line.lower()), None)
    if at is None:
        return lines[-1][:200] if lines else "no error line"
    return " ".join(lines[at : at + 2] if lines[at].endswith(":") else lines[at : at + 1])[:200]


def unbuilt_planners(since: float) -> dict[str, list[str]] | None:
    """The planners a build begun at `since` left unbuilt, each with its packages and their errors, None when it left unbuilt a package that is no planner's own, that one outside its planner needs, or whose planner it never tried."""
    known, folders = packages(), planner_folders()
    tried: dict[str, list[str]] = {}
    left: dict[str, list[str]] = {}
    for package, (folder, _) in known.items():
        result = os.path.join(_env("ARENA_WS_DIR"), "build", package, "colcon_build.rc")
        try:
            fresh = os.path.getmtime(result) >= since
            with open(result) as f:
                built = f.read().strip() == "0"
        except OSError:
            fresh, built = False, False
        if built:
            continue
        home = next((path for path in folders if folder == path or folder.startswith(f"{path}{os.sep}")), None)
        if home is None or any(package in needs and not other.startswith(f"{home}{os.sep}") and other != home for other, needs in known.values()):
            return None
        (tried if fresh else left).setdefault(home, []).append(f"{package}: {_first_error(package)}" if fresh else f"{package}: not built after that")
    if not tried or any(home not in tried for home in left):
        return None
    return {" ".join(folders[home]): [*failed, *left.get(home, [])] for home, failed in tried.items()}


def commits() -> dict[str, str]:
    """The commit Arena and every submodule below it stand on, by path relative to Arena."""
    out = {"": _checked("Arena", "rev-parse", "HEAD")[0]}
    for line in _checked("Arena", "submodule", "status", "--recursive"):
        commit, path = line.split()[:2]
        out[path] = commit.lstrip("+-U")
    return out


def past_build(state: dict) -> bool:
    """Whether the attempt before failed only in steps after its build and what it built is in place, at the commits it was built from."""
    failed = state.get("failed", [])
    trees = [os.path.join(_env("ARENA_WS_DIR"), tree) for name, tree in TREES if name in ("build", "install")]
    if state.get("stage") != "failed" or not failed or any(step not in AFTER_BUILD for step in failed):
        return False
    return all(os.path.isdir(tree) and os.listdir(tree) for tree in trees) and state.get("built") == commits()


def finish(state: dict) -> list[str]:
    """Run again the steps after the build that failed in the attempt before, and return those that fail now."""
    if not features.containers("arena") and host.recreate():
        return ["the start of the container"]
    failed = []
    if "image commit" in state["failed"] and (host.inside("arena", "feature", "docker", "commit") or host.recreate()):
        failed.append("image commit")
    if host.inside("arena", "healthcheck"):
        failed.append("arena healthcheck")
    return failed


def close(path: str, state: dict, failed: list[str]) -> int:
    """Record how the upgrade ended and print its closing lines."""
    state.update(stage="failed" if failed else "done", failed=failed)
    write_state(path, state)
    unbuilt = state.get("unbuilt", {})
    without = f" without the planner(s) {', '.join(unbuilt)}, which did not build" if unbuilt else ""
    print(f"arena upgrade: {state['from']} to {state['to']}: " + (f"failed in {', '.join(failed)}, 'arena upgrade {state['to']}' resumes it" if failed else f"done{without}, every healthcheck passed"))
    for planner, errors in unbuilt.items():
        for error in errors:
            print(f"  planner {planner} is not built, {error}")
    if unbuilt:
        print(f"  everything else is built. To build them again: arena build, to remove them: arena planners rm {' '.join(unbuilt)}")
    for note in leftovers(state):
        print(f"  {note}")
    return 1 if failed else 0


def arrive(path: str) -> int:
    """Everything after the checkout switched: image, container, first boot, submodules, image commit, healthcheck."""
    state = read_state(path)
    image = _env("ARENA_IMAGE")
    host.mark_reenter()
    if not state.get("kept_image"):
        state["built_on"] = built_on(engine_images())
        sync_submodules()
        if keep_network():
            print("arena upgrade: the dev container stays on the host's network (ARENA_NET=local in .env), 'arena settings net isolated' gives it a network of its own")
        kept = free_image_name(image, state["from"], state["started"])
        keep_image(image, kept)
        state.update(kept_image=kept, stage="kept")
        write_state(path, state)
    if past_build(state):
        print(f"arena upgrade: the attempt before built everything and failed in {', '.join(state['failed'])}, going on from there")
        return close(path, state, finish(state))
    if features.containers("arena", all_states=True) and features.remove("arena"):
        raise CLIError("could not remove the arena container")
    if "aside" not in state:
        aside, moved = set_aside(state["from"], state["started"])
        state.update(aside=os.path.basename(aside), trees=moved, stage="aside")
        write_state(path, state)
    else:
        built = [name for name, tree in TREES if os.path.isdir(os.path.join(_env("ARENA_WS_DIR"), tree)) and os.listdir(os.path.join(_env("ARENA_WS_DIR"), tree))]
        if built and state.get("stage") == "failed":
            print(f"arena upgrade: the attempt before failed in {', '.join(state.get('failed', []))}, keeping what it built ({', '.join(built)}) and building what is missing")
        elif built:
            attempt = os.path.basename(set_aside("failed", time.strftime("%Y%m%d-%H%M%S"))[0])
            state["attempts"] = [*[name for name in state.get("attempts", []) if name != attempt], attempt]
            write_state(path, state)
            print(f"arena upgrade: moved what the attempt before built ({', '.join(built)}) to {os.path.join(host.workspace(), host.STATE_DIR, attempt)}, 'arena upgrade {CLEAN}' removes it later")
    failed = []
    if features.build(["arena"]):
        failed.append(f"the image of {state['to']}")
    elif host.recreate(force=True):
        failed.append("the first boot of the new container")
    else:
        if host.inside("arena", "update"):
            failed.append("arena update")
        restored = restore_submodules(state)
        if restored:
            print("arena upgrade: checked out again: " + ", ".join(restored))
            if host.inside("arena", "update"):
                failed.append("arena update after the submodules")
        for name in [name for name in state["features"] if not _reg_done(name)]:
            if host.inside("arena", "feature", name, "install"):
                failed.append(f"feature {name}")
        state["unbuilt"] = {}
        began = time.time()
        if host.inside("bash", "-c", "BUILD_ALL=1 arena build"):
            state["unbuilt"] = unbuilt_planners(began) or {}
            if not state["unbuilt"]:
                failed.append("arena build")
        if not failed:
            state["built"] = commits()
        write_state(path, state)
        if host.inside("arena", "feature", "docker", "commit") or host.recreate():
            failed.append("image commit")
        if host.inside("arena", "healthcheck"):
            failed.append("arena healthcheck")
    return close(path, state, failed)


def recorded_states() -> list[dict]:
    """The upgrade states of this workspace, the current one and the ones kept under upgrade.<time>.json."""
    root, out = host.state_dir(), []
    for name in sorted(os.listdir(root)):
        if name.startswith("upgrade.") and name.endswith(".json"):
            try:
                out.append(read_state(os.path.join(root, name)))
            except CLIError:
                continue
    return out


def finishing_verb(state: dict) -> str | None:
    """The command that finishes the upgrade a state records, None for a finished one."""
    return f"arena upgrade {state.get('to')}" if state.get("stage", "done") in UNFINISHED else None


def kept_things() -> tuple[list[str], list[str], list[str], dict[str, str]]:
    """The tree directories and images the finished upgrades of this workspace kept and that still exist, what only looks like them, and what an unfinished one still needs with the command that finishes it."""
    image, root = _env("ARENA_IMAGE"), host.state_dir()
    listed = set((features.engine_output(["image", "ls", "--format", "{{.Repository}}:{{.Tag}}"]) or "").split())
    dirs: set[str] = set()
    images: set[str] = set()
    needed: dict[str, str] = {}
    for state in recorded_states():
        verb = finishing_verb(state)
        kept = state.get("kept_image")
        for name in (state.get("aside") or "", *state.get("attempts", [])):
            folder = os.path.join(root, name)
            if name not in ("", ".", "..") and os.path.basename(name) == name and os.path.isdir(folder):
                needed.update({folder: verb}) if verb else dirs.add(folder)
        if kept in listed and kept != image:
            needed.update({kept: verb}) if verb else images.add(kept)
    dirs -= set(needed)
    images -= set(needed)
    alike = [os.path.join(root, name) for name in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, name)) and os.path.join(root, name) not in dirs | set(needed)]
    alike += sorted(name for name in listed if name.startswith(f"{image}-") and name not in images | set(needed))
    return sorted(dirs), sorted(images), alike, needed


def clean(argv: list[str]) -> int:
    """List what the finished upgrades kept and left behind, and remove the kept and the named with --yes."""
    dirs, images, alike, needed = kept_things()
    behind = left_behind(images)
    named = [arg for arg in argv if arg != "--yes"]
    unknown = [arg for arg in named if arg.startswith("-") or arg not in behind]
    if unknown or (named and "--yes" not in argv):
        raise CLIError(f"expected 'arena upgrade {CLEAN} [--yes [IMAGE...]]', without --yes it lists what it would remove, IMAGE is one of: {', '.join(behind) or 'none'}, got: {' '.join(argv)}")
    for path in dirs:
        print(f"  trees  {os.path.join(host.workspace(), os.path.relpath(path, _env('ARENA_WS_DIR')))} ({_size(path)})")
    for name in images:
        print(f"  image  {name}")
    for name, size in behind.items():
        print(f"  image  {name} ({size}), used before the upgrade and not now, another workspace may use it: 'arena upgrade {CLEAN} --yes {name}' removes it")
    for name in alike:
        print(f"  not recorded by an upgrade of this workspace, left alone: {name}")
    for name in sorted(needed):
        print(f"  still needed, not removed: {name}")
    verbs = sorted(set(needed.values()))
    refusal = f"refusing to remove what an unfinished upgrade still needs, finish it first with '{verbs[0]}'" if verbs else ""
    if not dirs and not images and not named:
        if refusal:
            raise CLIError(refusal)
        print("arena upgrade: nothing is kept")
        return 0
    if "--yes" not in argv:
        print(f"nothing was removed, run 'arena upgrade {CLEAN} --yes' to remove the trees and images listed.")
        return 0
    rc = 0
    for path in dirs:
        shutil.rmtree(path)
    for name in [*images, *named]:
        rc = features.engine(["image", "rm", name]) or rc
    path = state_path()
    if os.path.exists(path) and finishing_verb(read_state(path)) is None:
        os.replace(path, os.path.join(os.path.dirname(path), f"upgrade.{read_state(path).get('started', 'earlier')}.json"))
    print("arena upgrade: removed" if rc == 0 else "arena upgrade: an image could not be removed")
    if refusal:
        raise CLIError(refusal)
    return rc


def run(argv: list[str]) -> int:
    if argv[:1] == [ARRIVE]:
        if len(argv) != 2:
            raise CLIError(f"expected 'arena upgrade {ARRIVE} STATE_FILE'")
        return arrive(argv[1])
    if argv[:1] == [CLEAN]:
        return clean(argv[1:])
    return depart(argv)
