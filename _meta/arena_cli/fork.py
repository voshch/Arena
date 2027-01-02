"""Forks: isolated containers on frozen releases of the dev tree."""

import contextlib
import dataclasses
import datetime
import fcntl
import filecmp
import json
import os
import pathlib
import re
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Collection, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

from arena_cli import build, features, venv_store
from arena_cli.common import CLIError, Verb, _env, make_verb
from arena_cli.complete import Flags

DESCRIPTION = """Isolated containers on snapshots of the dev tree or of another fork, each on its own ROS domain.

`source arena --fork [<fork>]` enters one, forking it first if it does not exist."""

_SKIP_DIRS = {".venv", ".ruff_cache", ".pytest_cache", ".hypothesis", ".mypy_cache"}
_RCFILE = "/opt/arena_ws/src/Arena/_meta/docker/features/docker/rcfile"
_FORK_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_OVERLAYS = ("src", "build", "install", "venv", "uv-python")
_FORMAT = 2
_PRUNE_GRACE_S = 600
_DEV_SRC = "/opt/arena_ws/.dev-src"
_SOURCED = 'source /opt/arena_ws/source >/dev/null; eval "$1"'
_SOURCE_DIR = "/opt/arena_ws/.fork-source"
_DOMAIN_RE = re.compile(r"(\d+)(?:-(\d+))?")
_BOUND = "bound RTPS port"
_CLAIM_RE = re.compile(r"__d(\d+)\.claim$")
_CPU_LIST_RE = re.compile(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*")
_HOST_SCAN = """
import fcntl, os, re, sys
claims, proc = os.path.join(sys.argv[1], sys.argv[2]), sys.argv[3]
for name in sorted(os.listdir(claims)) if os.path.isdir(claims) else []:
    try:
        with open(os.path.join(claims, name), "rb") as f:
            if re.fullmatch(rb".+ training lanes, pid \\d+\\n", f.read()):
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                continue
    except OSError:
        pass
    print("claim", name)
def network(pid):
    try:
        return os.readlink(os.path.join(proc, pid, "ns", "net"))
    except OSError:
        return None
host, ports = network("self"), set()
for table in ("udp", "udp6"):
    try:
        with open(os.path.join(proc, "self", "net", table)) as f:
            ports.update(int(row.split()[1].rsplit(":", 1)[1], 16) for row in f.readlines()[1:])
    except OSError:
        continue
for port in sorted(ports):
    print("port", port)
counts = {}
for pid in filter(str.isdigit, os.listdir(proc)):
    if network(pid) not in (host, None):
        continue
    try:
        with open(os.path.join(proc, pid, "environ"), "rb") as f:
            env = f.read().split(b"\\0")
    except OSError:
        continue
    for entry in env:
        if entry.startswith(b"ROS_DOMAIN_ID="):
            value = entry[14:].decode(errors="replace")
            counts[value] = counts.get(value, 0) + 1
for value, n in sorted(counts.items()):
    print("process", value, n)
"""


@dataclasses.dataclass
class _Part:
    """File, change and byte counts of one frozen part."""

    files: int = 0
    changed: int = 0
    bytes: int = 0


def _ws() -> str:
    return _env("ARENA_WS_DIR")


def _root() -> str:
    return os.environ.get("ARENA_FORKS_DIR") or os.path.join(_ws(), "build", ".forks")


def _releases() -> str:
    return os.path.join(_root(), "releases")


def _latest() -> str | None:
    link = os.path.join(_releases(), "latest")
    return os.readlink(link) if os.path.islink(link) else None


def _release_ids() -> list[str]:
    root = _releases()
    if not os.path.isdir(root):
        return []
    return sorted(e for e in os.listdir(root) if not e.startswith(".") and e != "latest" and os.path.isdir(os.path.join(root, e)))


@contextlib.contextmanager
def _releases_lock() -> Iterator[None]:
    os.makedirs(_releases(), exist_ok=True)
    with open(os.path.join(_releases(), ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _meta(release: str) -> dict:
    path = os.path.join(_releases(), release, "release.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _walk(root: str, rel: str = "", skip_top: frozenset[str] = frozenset()) -> Iterator[tuple[str, bool]]:
    """Yield (relpath, is_dir) under root without following symlinks, pruning _SKIP_DIRS."""
    with os.scandir(os.path.join(root, rel)) as it:
        for e in it:
            r = os.path.join(rel, e.name)
            if e.is_dir(follow_symlinks=False):
                if e.name in _SKIP_DIRS or (not rel and e.name in skip_top) or r in skip_top:
                    continue
                yield r, True
                yield from _walk(root, r, skip_top)
            else:
                yield r, False


def _freeze(src: str, dst: str | None, prev: str | None, entries: Iterable[tuple[str, bool]], by_content: bool) -> _Part:
    """Copy src into dst, hardlinking files unchanged since prev (same mtime, or same content where by_content). A dst of None only counts."""
    part = _Part()
    if dst is not None:
        os.makedirs(dst, exist_ok=True)
    for rel, is_dir in entries:
        s = os.path.join(src, rel)
        d = os.path.join(dst, rel) if dst is not None else ""
        try:
            ss = os.lstat(s)
        except FileNotFoundError:
            continue
        if is_dir:
            if dst is not None:
                os.makedirs(d, exist_ok=True)
                os.chmod(d, stat.S_IMODE(ss.st_mode))
            continue
        parts = rel.split(os.sep)
        counted = "__pycache__" not in parts and ".git" not in parts
        part.files += counted
        p = os.path.join(prev, rel) if prev else None
        try:
            ps = os.lstat(p) if p else None
        except FileNotFoundError:
            ps = None
        if stat.S_ISLNK(ss.st_mode):
            target = os.readlink(s)
            if dst is not None:
                os.symlink(target, d)
            part.changed += counted and not (p is not None and ps is not None and stat.S_ISLNK(ps.st_mode) and os.readlink(p) == target)
        elif not stat.S_ISREG(ss.st_mode):
            part.files -= counted
        elif p is not None and ps is not None and stat.S_ISREG(ps.st_mode) and ps.st_size == ss.st_size and (ps.st_mtime_ns == ss.st_mtime_ns or (by_content and filecmp.cmp(p, s, shallow=False))):
            if dst is not None:
                os.link(p, d)
        else:
            if dst is not None:
                shutil.copy2(s, d)
            part.changed += counted
            part.bytes += ss.st_size
    return part


def _repos(src: str) -> dict[str, dict[str, object]]:
    """HEAD and dirty state of every git repo under src."""
    out: dict[str, dict[str, object]] = {}
    for rel, _ in _walk_repos(src):
        root = os.path.join(src, rel)
        head = subprocess.run(["git", "--no-optional-locks", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
        dirty = subprocess.run(["git", "--no-optional-locks", "-C", root, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=False).stdout.strip()
        out[rel or "."] = {"head": head, "dirty": bool(dirty)}
    return out


def _without_git_stores(src: str, entries: Iterable[tuple[str, bool]], stores: list[str], keep_objects: bool = False) -> Iterator[tuple[str, bool]]:
    """Drop worktree dirs and git object stores (keeping the empty dir, appended to stores) from a walk of src, object stores stay whole with keep_objects."""
    pruned = None
    for rel, is_dir in entries:
        if pruned is not None and rel.startswith(pruned):
            continue
        pruned = None
        name, parent = os.path.basename(rel), os.path.dirname(rel)
        if is_dir and name in ("objects", "worktrees") and ".git" in rel.split(os.sep) and os.path.isfile(os.path.join(src, parent, "HEAD")):
            if name == "objects" and keep_objects:
                yield rel, is_dir
                continue
            pruned = rel + os.sep
            if name == "worktrees":
                continue
            stores.append(rel)
        yield rel, is_dir


def _walk_repos(src: str) -> Iterator[tuple[str, bool]]:
    for dirpath, dirnames, filenames in os.walk(src):
        if ".git" in dirnames or ".git" in filenames:
            yield os.path.relpath(dirpath, src) if dirpath != src else "", True
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and d not in ("_assets", ".git")]


def _release() -> str:
    """Build stale packages, then freeze this tree into a release unless its base matches it, returning its id.

    The base is the latest release in the dev container and the fork's own
    release inside a fork.
    """
    source = os.environ.get("ARENA_FORK")
    ws = _ws()
    if source and not os.path.isdir(_releases()):
        raise CLIError(f"fork {source} does not see {_releases()}, it was started by an Arena without fork-from-fork, fork it from the dev container with 'arena fork new <fork> --from {source}'")
    t0 = time.monotonic()
    print("release: arena build (stale packages only)", flush=True)
    if subprocess.run([sys.executable, "-m", "arena_cli", "build"], cwd=ws, check=False).returncode:
        raise CLIError(f"arena build failed, a fork needs {f'fork {source}' if source else 'a dev tree'} to build")
    stale = build.stale_launch_interfaces(build.workspace())
    if stale:
        names = " ".join(stale)
        print(f"release: arena rebuild {names} (interface packages not built from their definitions)", flush=True)
        if subprocess.run([sys.executable, "-m", "arena_cli", "rebuild", *stale], cwd=ws, check=False).returncode:
            raise CLIError(f"arena rebuild {names} failed, a fork needs {f'fork {source}' if source else 'a dev tree'} to build its interface packages")
    print(f"release: build {time.monotonic() - t0:.0f}s", flush=True)
    roots = {
        "src": os.path.join(ws, "src"),
        "build": os.path.join(ws, "build"),
        "install": os.path.join(ws, "install"),
        "venv": os.environ.get("ARENA_VENV_DIR", "/opt/venv"),
        "uv-python": os.path.join(ws, ".uv-python"),
    }
    with _releases_lock():
        base = _env("ARENA_RELEASE") if source else _latest()
        release = _snapshot(roots, base, source)
        if not source and release != base:
            link = os.path.join(_releases(), ".latest")
            os.symlink(release, link)
            os.replace(link, os.path.join(_releases(), "latest"))
            _prune()
    return release


def _snapshot(roots: dict[str, str], base: str | None, source: str | None) -> str:
    """Freeze the parts at roots into a release unless base matches them, returning its id. Caller holds the releases lock.

    A fork's release (source set) keeps its git object stores, which hold only
    the objects the fork added.
    """
    root = _releases()
    prev = os.path.join(root, base) if base else None
    src = roots["src"]
    stores: list[str] = []
    sources = {
        "src": ("src", lambda: _without_git_stores(src, _walk(src, skip_top=frozenset({"Arena/_assets"})), stores, keep_objects=bool(source)), True),
        "build": ("build", lambda: _walk(roots["build"], skip_top=frozenset({".forks", ".uv-cache"})), False),
        "install": ("install", lambda: _walk(roots["install"]), False),
        "venv": (os.path.join("src", "Arena", ".venv"), lambda: _walk(roots["venv"]), True),
        "uv-python": ("uv-python", lambda: _walk(roots["uv-python"]), True),
    }
    t1 = time.monotonic()
    repos = _repos(src)
    if base is not None and prev is not None and _meta(base).get("format") == _FORMAT and repos == _meta(base).get("repos"):
        prev_parts = _meta(base).get("parts", {})
        for name, (dest, entries, by_content) in sources.items():
            p = _freeze(roots[name], None, os.path.join(prev, dest), entries(), by_content)
            if p.changed or p.files != prev_parts.get(name, {}).get("files"):
                break
        else:
            print(f"release: {base} matches {f'fork {source}' if source else 'the dev tree'} (compare {time.monotonic() - t1:.0f}s)", flush=True)
            return base
    for name in os.listdir(root):
        if name.startswith(".tmp-"):
            shutil.rmtree(os.path.join(root, name))
    release = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    while os.path.exists(os.path.join(root, release)):
        time.sleep(0.2)
        release = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tmp = os.path.join(root, f".tmp-{release}")
    stores.clear()
    parts: dict[str, _Part] = {}
    for name, (dest, entries, by_content) in sources.items():
        ts = time.monotonic()
        parts[name] = _freeze(roots[name], os.path.join(tmp, dest), os.path.join(prev, dest) if prev else None, entries(), by_content)
        p = parts[name]
        print(f"release: {name:<9} {p.files:>7} files, {p.changed:>6} changed, {p.bytes / 1e6:>9.1f} MB copied, {time.monotonic() - ts:5.1f}s", flush=True)
    for store in stores:
        os.makedirs(os.path.join(tmp, "src", store, "info"), exist_ok=True)
        pathlib.Path(tmp, "src", store, "info", "alternates").write_text(f"{_DEV_SRC}/{store}\n")
    os.makedirs(os.path.join(tmp, "src", "Arena", "_assets"), exist_ok=True)
    pathlib.Path(tmp, ".built").touch()
    meta = {
        "id": release,
        "format": _FORMAT,
        "parent": base,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "parts": {n: dataclasses.asdict(p) for n, p in parts.items()},
        "repos": repos,
        **({"from": source} if source else {}),
    }
    with open(os.path.join(tmp, "release.json"), "w") as f:
        json.dump(meta, f, indent=1)
    os.rename(tmp, os.path.join(root, release))
    copied = sum(p.bytes for p in parts.values())
    print(f"release: {release}, {copied / 1e9:.2f} GB new, parent {base or 'none'} (freeze {time.monotonic() - t1:.0f}s)", flush=True)
    return release


def _snapshot_source(source: str, base: str) -> str:
    """Freeze fork source, mounted part by part under _SOURCE_DIR, into a release on its release base. Runs in the helper container."""
    with _releases_lock():
        return _snapshot({part: os.path.join(_SOURCE_DIR, part) for part in _OVERLAYS}, base, source)


def _in_helper(fork: str, parts: Iterable[str], code: str, args: list[str], name: str | None = None) -> list[str]:
    """Engine arguments that run python code in a helper container, with these volumes of the fork mounted read-only under _SOURCE_DIR."""
    volumes = {part: f"{_env('ARENA_IMAGE_TAG')}-{fork}_fork_{part.replace('-', '_')}" for part in parts}
    missing = [v for v in volumes.values() if features.engine_output(["volume", "inspect", "--format", "{{.Name}}", v]) is None]
    if missing:
        raise CLIError(f"fork {fork} has no volume {missing[0]}, it never started, 'arena fork new {fork}' starts it")
    dev = features.containers("arena")
    if not dev:
        raise CLIError("no running dev container to read a fork from, run 'arena fork' in the dev container")
    argv = ["run", "--rm", *(["--name", name] if name else []), "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}", "--volumes-from", dev[0]]
    argv += [a for part, v in volumes.items() for a in ("-v", f"{v}:{_SOURCE_DIR}/{part}:ro,nocopy")]
    argv += ["-v", f"{_env('HOST_ARENA_WS_DIR')}/src:{_DEV_SRC}:ro", "-e", f"ARENA_FORKS_DIR={_root()}", "-e", f"PYTHONPATH={os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}"]
    return [*argv, "--entrypoint", sys.executable, _env("ARENA_IMAGE"), "-c", code, *args]


def _snapshot_fork(source: str, base: str, fork: str) -> str:
    """Freeze fork source as it stands into a release in a helper container that mounts its volumes read-only, returning its id."""
    code = "import contextlib, sys; from arena_cli import fork\nwith contextlib.redirect_stdout(sys.stderr): r = fork._snapshot_source(sys.argv[1], sys.argv[2])\nprint(r)"
    argv = _in_helper(source, _OVERLAYS, code, [source, base], name=f"{_env('ARENA_IMAGE_TAG')}-{fork}-snapshot")
    print(f"release: snapshot of fork {source} on release {base}", flush=True)
    out = subprocess.run(["bash", "-c", 'arena_docker "$@"', "arena_docker", *argv], stdout=subprocess.PIPE, text=True, check=False)
    if out.returncode or not out.stdout.strip():
        raise CLIError(f"snapshot of fork {source} failed (rc={out.returncode}), nothing created")
    return out.stdout.strip().splitlines()[-1]


def _prune() -> None:
    """Delete releases neither latest, used by a fork, nor frozen in the last ten minutes, then collect the venv store. Caller holds the releases lock."""
    keep = {_latest()} | {pathlib.Path(_root(), name, "release").read_text().strip() for name in os.listdir(_root()) if os.path.isfile(os.path.join(_root(), name, "release"))}
    fresh = time.time() - _PRUNE_GRACE_S
    for rid in _release_ids():
        meta = os.path.join(_releases(), rid, "release.json")
        if rid not in keep and (not os.path.isfile(meta) or os.path.getmtime(meta) < fresh):
            shutil.rmtree(os.path.join(_releases(), rid))
            print(f"release: {rid} pruned, no fork uses it", flush=True)
    for name in venv_store.gc(pathlib.Path(_ws())):
        print(f"venv store: {name[:12]} deleted, no build uses it", flush=True)


def _require_dev() -> None:
    if os.environ.get("ARENA_FORK"):
        raise CLIError(f"this is fork {os.environ['ARENA_FORK']}, manage forks from the dev container")


def _net(fork: str) -> str:
    """`isolated` or `host`, as recorded when the fork was made, host for a fork from before the record."""
    record = pathlib.Path(_root(), fork, "net")
    return record.read_text().strip() if record.is_file() else "host"


def _default_net() -> str:
    """The network of a new fork: the host's with ARENA_NET=lan in .env, else its own."""
    if os.environ.get("ARENA_NET") != "lan":
        return "isolated"
    print("warning: ARENA_NET is lan, so this fork shares the host's network and its ROS traffic is visible to others, '--net isolated' gives it its own", flush=True)
    return "host"


def _fork_env(fork: str, release: str | None = None, domain: int | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["ARENA_FORK"] = fork
    env["ARENA_FORK_NET"] = _net(fork)
    env["ARENA_PROJECT_NAME"] = f"{_env('ARENA_IMAGE_TAG')}-{fork}"
    if release is not None:
        env["ARENA_RELEASE"] = release
    if domain is not None:
        env["ROS_DOMAIN_ID"] = str(domain)
    return env


def _domain(fork: str) -> int:
    return int(pathlib.Path(_root(), fork, "domain").read_text())


def _port_domain(port: int) -> int | None:
    """The ROS domain an RTPS port (7400 + 250 * domain + offset) below the ephemeral port range belongs to."""
    try:
        ephemeral = int(pathlib.Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        ephemeral = 32768
    return (port - 7400) // 250 if 7400 <= port < ephemeral else None


def _dds_domains() -> set[int]:
    """ROS domains with a bound RTPS port in this network namespace."""
    domains: set[int] = set()
    for table in ("/proc/net/udp", "/proc/net/udp6"):
        try:
            rows = pathlib.Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            domain = _port_domain(int(row.split()[1].rsplit(":", 1)[1], 16))
            if domain is not None:
                domains.add(domain)
    return domains


def _domains(var: str) -> set[int]:
    """ROS domains the comma-separated domains and `a-b` ranges in env var `var` name, empty when unset."""
    domains: set[int] = set()
    for entry in filter(None, (e.strip() for e in os.environ.get(var, "").split(","))):
        m = _DOMAIN_RE.fullmatch(entry)
        if m is None or int(m[1]) > int(m[2] or m[1]) or int(m[2] or m[1]) > 232:
            raise CLIError(f"{var}: '{entry}' is no ROS domain or range like 70-101 within 0-232, set comma-separated domains and ranges in .env, e.g. {var}=20-69,90")
        domains.update(range(int(m[1]), int(m[2] or m[1]) + 1))
    return domains


def _scan_holders(text: str) -> dict[int, list[str]]:
    """Domain -> holders in the claim, port and process lines of the host scan."""
    held: dict[int, list[str]] = {}
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        if kind == "claim" and (m := _CLAIM_RE.search(rest)):
            held.setdefault(int(m[1]), []).append(f"claim {rest}")
        elif kind == "port" and rest.isdigit() and (domain := _port_domain(int(rest))) is not None:
            if _BOUND not in held.setdefault(domain, []):
                held[domain].append(_BOUND)
        elif kind == "process" and len(rest.split()) == 2 and rest.split()[0].isdigit():
            value, n = rest.split()
            held.setdefault(int(value), []).append(f"{n} process{'' if n == '1' else 'es'}")
    return held


def _host_holders() -> dict[int, list[str]]:
    """Domain -> claim files in ARENA_DOMAIN_CLAIMS_DIR (default ~/tmp/box-lanes on the host) with bound RTPS ports and processes running with it as ROS_DOMAIN_ID on the host's network, read by a helper container, empty without a container engine."""
    if features.engine_output(["ps", "-q"]) is None:
        return {}
    claims = os.environ.get("ARENA_DOMAIN_CLAIMS_DIR")
    source, rel = (claims, ".") if claims else (os.path.dirname(_env("HOST_ARENA_WS_DIR")), os.path.join("tmp", "box-lanes"))
    argv = ["run", "--rm", "--pid", "host", "--network", "host", "--user", "0", "--cap-add", "SYS_PTRACE", "-v", f"{source}:/claims:ro"]
    out = features.engine_output([*argv, "--entrypoint", "python3", _env("ARENA_IMAGE"), "-c", _HOST_SCAN, "/claims", rel, "/proc"])
    if out is None:
        raise CLIError(f"could not read the claim files in {os.path.join(source, rel)} and the host's process environments through a helper container on {_env('ARENA_IMAGE')}")
    return _scan_holders(out)


def _held_domains() -> dict[int, list[str]]:
    """Domain -> what holds it on the host's network: forks, running containers' ROS_DOMAIN_ID, bound RTPS ports, claim files and processes' ROS_DOMAIN_ID. Isolated forks and containers hold none."""
    root = _root()
    held: dict[int, list[str]] = {}
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if os.path.isfile(os.path.join(root, name, "domain")) and _net(name) == "host":
            held.setdefault(_domain(name), []).append(f"fork {name}")
    for domain, container in _used_domains().items():
        if domain.isdigit():
            held.setdefault(int(domain), []).append(f"container {container}")
    if not os.environ.get("ARENA_ISOLATED"):
        for domain in _dds_domains():
            held.setdefault(domain, []).append(_BOUND)
    for domain, holders in _host_holders().items():
        held.setdefault(domain, []).extend(holder for holder in holders if holder not in held[domain])
    return dict(sorted(held.items()))


def _fork_domains() -> set[int]:
    root = _root()
    return {_domain(name) for name in (os.listdir(root) if os.path.isdir(root) else []) if os.path.isfile(os.path.join(root, name, "domain"))}


def _free_domain(net: str = "host") -> int:
    """Lowest ROS domain in ARENA_FORK_DOMAINS (default ARENA_FORK_DOMAIN_BASE up to 232) and not in ARENA_FORK_DOMAINS_DENY that no fork has and, on the host's network, nothing in `_held_domains` holds."""
    allowed = _domains("ARENA_FORK_DOMAINS") if os.environ.get("ARENA_FORK_DOMAINS") else set(range(int(os.environ.get("ARENA_FORK_DOMAIN_BASE", "20")), 233))
    free = sorted(allowed - _domains("ARENA_FORK_DOMAINS_DENY") - _fork_domains() - (_held_domains().keys() if net == "host" else set()))
    if not free:
        raise CLIError("no free ROS domain in ARENA_FORK_DOMAINS (default ARENA_FORK_DOMAIN_BASE up to 232) minus ARENA_FORK_DOMAINS_DENY, delete a fork or widen the range in .env")
    return free[0]


def _containers() -> dict[str, dict[str, str]]:
    """Fork name -> arena container id and state, for this workspace."""
    tag = _env("ARENA_IMAGE_TAG")
    out = features.engine_output(["ps", "-a", "--filter", "label=com.docker.compose.service=arena", "--format", '{{.ID}}\t{{.Label "com.docker.compose.project"}}\t{{.State}}'])
    found: dict[str, dict[str, str]] = {}
    for line in (out or "").splitlines():
        cid, project, state = line.split("\t")
        name = project[len(tag) + 1 :] if project.startswith(f"{tag}-") else ""
        if _FORK_RE.fullmatch(name):
            found[name] = {"id": cid, "state": state}
    return found


def _forks() -> dict[str, dict[str, str]]:
    """Fork name -> release, kind (kept or pool), ROS domain and container state, one entry per fork dir."""
    root = _root()
    containers = _containers()
    forks: dict[str, dict[str, str]] = {}
    for name in os.listdir(root) if os.path.isdir(root) else []:
        path = os.path.join(root, name)
        if not _FORK_RE.fullmatch(name) or not os.path.isfile(os.path.join(path, "release")) or not os.path.isfile(os.path.join(path, "domain")):
            continue
        forks[name] = {
            "release": pathlib.Path(path, "release").read_text().strip(),
            "kind": "kept" if os.path.exists(os.path.join(path, "kept")) else "pool",
            "domain": str(_domain(name)),
            "net": _net(name),
            "state": containers.get(name, {}).get("state", "no container"),
        }
    return dict(sorted(forks.items()))


def _used_domains() -> dict[str, str]:
    """ROS_DOMAIN_ID -> container name for every running container of this engine without a network of its own."""
    ids = (features.engine_output(["ps", "-q"]) or "").split()
    if not ids:
        return {}
    out = features.engine_output(["inspect", "--format", '{{.Name}}\t{{json .Config.Env}}', *ids]) or ""
    used: dict[str, str] = {}
    for line in out.splitlines():
        name, envs = line.split("\t", 1)
        entries = json.loads(envs)
        for e in entries if "ARENA_ISOLATED=1" not in entries else []:
            if e.startswith("ROS_DOMAIN_ID="):
                used[e.split("=", 1)[1]] = name.lstrip("/")
    return used


def _create(fork: str, release: str, kind: str, net: str) -> None:
    root = os.path.join(_root(), fork)
    for part in _OVERLAYS:
        os.makedirs(os.path.join(root, "upper", part), exist_ok=True)
        os.makedirs(os.path.join(root, "work", part), exist_ok=True)
    if kind == "kept":
        pathlib.Path(root, "kept").touch()
    domain = _free_domain(net)
    pathlib.Path(root, "net").write_text(f"{net}\n")
    pathlib.Path(root, "domain").write_text(f"{domain}\n")
    pathlib.Path(root, "release").write_text(f"{release}\n")


def _start(fork: str, release: str) -> None:
    if not os.path.isdir(os.path.join(_releases(), release)):
        raise CLIError(f"{fork} sits on release {release}, which is gone, 'arena fork down {fork}' deletes the fork")
    domain = _domain(fork)
    used = _used_domains() if _net(fork) == "host" else {}
    if str(domain) in used:
        raise CLIError(f"domain {domain} of {fork} is in use by {used[str(domain)]}, stop that container or 'arena fork down {fork}'")
    t0 = time.monotonic()
    env = _fork_env(fork, release, domain)
    if features.compose(["--progress", "quiet", "up", "-d", "arena"], env=env) or features.wait_healthy("arena", env=env):
        raise CLIError(f"{fork} failed to start, see 'arena fork exec {fork}' or the engine logs")
    print(f"{fork}: up on release {release}, domain {domain}, {_net(fork)} network ({time.monotonic() - t0:.1f}s)", flush=True)


def _delete(fork: str, forks: dict[str, dict[str, str]]) -> None:
    t0 = time.monotonic()
    if forks[fork]["state"] != "no container" and features.compose(["--progress", "quiet", "down", "-v", "--timeout", "0"], env=_fork_env(fork, forks[fork]["release"])):
        raise CLIError(f"could not take down {fork}")
    if features.engine(["run", "--rm", "--user", "0", "--entrypoint", "rm", "-v", f"{_env('HOST_ARENA_WS_DIR')}/build/.forks:/forks", _env("ARENA_IMAGE"), "-rf", f"/forks/{fork}"]):
        raise CLIError(f"could not delete build/.forks/{fork}")
    if (image := _own_isaac_image(fork)) and features.engine_output(["rmi", image]) is None:
        print(f"{fork}: image tag {image} stays, a container still uses it", flush=True)
    print(f"{fork}: {forks[fork]['kind']} deleted ({time.monotonic() - t0:.1f}s)", flush=True)
    with _releases_lock():
        _prune()


def _own_isaac_image(fork: str) -> str | None:
    """The fork's own arena_isaac image tag, None when the fork runs on the shared one."""
    image = f"arena_isaac:{_env('ARENA_IMAGE_TAG')}-{fork}"
    return image if features.engine_output(["image", "inspect", "--format", "{{.Id}}", image]) else None


def _isaac_note(fork: str, source: str | None) -> None:
    if source is not None and (image := _own_isaac_image(source)):
        print(f"{fork}: starts on the shared arena_isaac:{_env('ARENA_IMAGE_TAG')}, not on {source}'s own {image}, 'arena feature isaac install' in {fork} builds one of its own", flush=True)


def _pool_forks(n: int, forks: dict[str, dict[str, str]], busy: Collection[str]) -> list[str]:
    """The n lowest pool fork names p1, p2, ... that are neither kept forks nor busy."""
    pool: list[str] = []
    i = 0
    while len(pool) < n:
        i += 1
        fork = f"p{i}"
        if fork not in busy and not (fork in forks and forks[fork]["kind"] == "kept"):
            pool.append(fork)
    return pool


def _pool(n: int, busy: Collection[str], net: str) -> list[str]:
    """Run N pool forks on network net that are not busy on a release of the dev tree as it is now, recreating pool forks on older releases or another network."""
    release = _release()
    forks = _forks()
    pool = _pool_forks(n, forks, busy)
    for fork in pool:
        if fork in forks and (forks[fork]["release"] != release or _net(fork) != net):
            _delete(fork, forks)
            del forks[fork]
        if fork in forks and forks[fork]["state"] == "running":
            print(f"{fork}: up on release {release}, domain {forks[fork]['domain']}", flush=True)
            continue
        if fork not in forks:
            _create(fork, release, "pool", net)
        _start(fork, release)
    return pool


def _split_net(argv: list[str]) -> tuple[str | None, list[str]]:
    """Take `--net host|isolated` out of argv, returning (the network or None, the rest)."""
    net = _flag(argv, "--net")
    if net is None:
        return None, list(argv)
    if net not in ("host", "isolated"):
        raise CLIError(f"--net is 'isolated' (a network of its own, the default) or 'host' (the host's network), got '{net}'")
    rest = [a for a in argv if not a.startswith("--net=")]
    if "--net" in rest:
        i = rest.index("--net")
        rest = rest[:i] + rest[i + 2 :]
    return net, rest


def _split_from(argv: list[str]) -> tuple[str | None, list[str]]:
    """Take `--from <fork>` or `--from=<fork>` out of argv, returning (the fork or None, the rest)."""
    source = _flag(argv, "--from")
    if source is None:
        return None, list(argv)
    rest = [a for a in argv if not a.startswith("--from=")]
    if "--from" in rest:
        i = rest.index("--from")
        rest = rest[:i] + rest[i + 2 :]
    return source, rest


def new(argv: list[str]) -> None:
    """Create a fork of this tree or of another fork, or start a stopped one.

    `arena fork new [<fork>] [--from <source>] [--net isolated|host]`, the lowest free pN when no
    name is given. The source is the tree the verb runs in: the dev tree in
    the dev container, the fork itself inside a fork. `--from <source>` in the
    dev container snapshots that fork as it stands, on any release, read-only
    and without building it, inside a fork it may name only the fork itself,
    and it only creates. `arena rebuild` rebuilds the interface packages of
    the launch whose built code does not match their definitions, in the
    release before a fork starts on it, or after `--from` in the new fork
    once it is up, which then also names the planner weights the source
    lacks. A fork is the dev image over an overlay of a hardlinked
    snapshot of the built source tree, so it starts with the
    source's robots, features, builds, commits and uncommitted edits, and its
    own edits, builds and commits land in build/.forks/<fork> without touching
    the source. It has its own hostname, gz partition, ROS domain and network:
    nothing outside sees its ROS traffic, web pages reach the host through
    `arena proxy`. `--net host` shares the host's network instead, for a
    renderer shared by several forks or ROS tools outside, as ARENA_NET=lan in
    .env does for every new fork. The domain is the lowest no other fork has
    and, with `--net host`, `arena fork domains` does not list as held, among
    ARENA_FORK_DOMAINS (comma-separated domains and a-b ranges, default
    ARENA_FORK_DOMAIN_BASE, 20, up to 232) minus ARENA_FORK_DOMAINS_DENY,
    and ARENA_FORK_CPUS and ARENA_FORK_MEM in .env cap it, ARENA_FORK_SHM
    sizes its /dev/shm (default 1g). It stays until `arena fork down <fork>`
    names it.
    """
    usage = "usage: arena fork new [<fork>] [--from <source>] [--net isolated|host]"
    net, rest = _split_net(argv)
    source, rest = _split_from(rest)
    bad = [a for a in rest if a.startswith("--")]
    if bad or len(rest) > 1:
        raise CLIError(f"unexpected argument {(bad or rest[1:])[0]}, {usage}")
    name = rest[0] if rest else None
    if name is not None and (not _FORK_RE.fullmatch(name) or name == "releases"):
        raise CLIError(f"fork name '{name}' must be 1-63 lowercase letters, digits, '-' or '_', starting with a letter or digit, and not 'releases'")
    here = os.environ.get("ARENA_FORK")
    if source is not None and here is not None and source != here:
        raise CLIError(f"this is fork {here}, it forks only itself, run '{' '.join(['arena fork new', *([name] if name else []), '--from', source])}' in the dev container")
    forks = _forks()
    if source is not None and source != here and source not in forks:
        raise CLIError(f"no fork '{source}' to fork from, forks: {', '.join(forks) or 'none'}")
    fork = name if name is not None else next(f"p{i}" for i in range(1, len(forks) + 2) if f"p{i}" not in forks)
    if fork in forks and source is not None:
        raise CLIError(f"fork {fork} exists, --from only creates, 'arena fork down {fork}' first")
    if fork in forks and net not in (None, forks[fork]["net"]):
        raise CLIError(f"fork {fork} exists on the {forks[fork]['net']} network, --net only applies to a new fork")
    if fork in forks:
        if forks[fork]["state"] == "running":
            print(f"{fork}: up on release {forks[fork]['release']}, domain {forks[fork]['domain']}, {forks[fork]['net']} network", flush=True)
            return
        _start(fork, forks[fork]["release"])
        return
    net = net or _default_net()
    if source in (None, here):
        release = _release()
        _create(fork, release, "kept", net)
        _start(fork, release)
        _isaac_note(fork, here)
        return
    release = _snapshot_fork(source, forks[source]["release"], fork)
    tree = os.path.join(_releases(), release)
    stale = build.stale_launch_interfaces(build.tree_workspace(tree))
    _create(fork, release, "kept", net)
    _start(fork, release)
    _isaac_note(fork, source)
    if stale:
        names = " ".join(stale)
        print(f"{fork}: arena rebuild {names} (interface packages of {source} not built from their definitions)", flush=True)
        if features.compose(["exec", "-T", "arena", "/entrypoint.sh", "bash", "--norc", "-c", _SOURCED, "bash", f"arena rebuild {names}"], env=_fork_env(fork)):
            raise CLIError(f"{fork} is up, but 'arena rebuild {names}' failed in it, so its interface packages {names} do not match their definitions. Fix the build and run 'arena fork exec {fork} arena rebuild {names}'")
    missing = _missing_weights(tree)
    if missing:
        gaps = ", ".join(f"{planner} ({' '.join(files)})" for planner, files in missing.items())
        print(f"warning: {fork} lacks the weights {source} lacks: {gaps}. 'arena fork exec {fork} python3 -m arena_planners fetch {' '.join(missing)}' fetches them", flush=True)


def _missing_weights(tree: str) -> dict[str, list[str]]:
    """The declared weight files the tree lacks, by planner, for each planner it checks out."""
    try:
        from arena_planners import registry, weights
    except ImportError:
        print("warning: arena_planners is not importable, the planner weights of the new fork are unchecked", flush=True)
        return {}
    arena = pathlib.Path(tree, "src", "Arena")
    status = registry.submodule_status(arena)
    ready = [name for name, paths in registry.submodule_paths(arena).items() if all(status.get(path) == "init" for path in paths)]
    missing: dict[str, list[str]] = {}
    for name in sorted([*ready, *registry.local_planners(arena)]):
        planner = registry.planner_dir(name, arena)
        if planner is None:
            continue
        try:
            gaps = weights.missing(planner)
        except weights.ManifestError:
            gaps = [weights.manifest_path(planner).name]
        if gaps:
            missing[name] = gaps
    return missing


def ls(argv: list[str]) -> None:
    """List forks and the releases they run on.

    `arena fork ls`. Forks show whether they are kept (until named) or pool
    forks, their release, ROS domain, network and container state. Releases show
    what each one changed against its parent and which forks use it.
    """
    _require_dev()
    if argv:
        raise CLIError("unexpected arguments, usage: arena fork ls")
    latest = _latest()
    forks = _forks()
    if forks:
        w = max(6, *(len(name) + 2 for name in forks))
        print(f"{'FORK':<{w}}{'KIND':<6}{'RELEASE':<17}{'DOMAIN':<8}{'NET':<10}STATE")
        for name, fork in forks.items():
            print(f"{name:<{w}}{fork['kind']:<6}{fork['release']:<17}{fork['domain']:<8}{fork['net']:<10}{fork['state']}")
        print()
    else:
        print("no forks, 'arena fork new' or 'source arena --fork' makes one, 'arena evaluation benchmark --lanes N' a pool\n")
    print(f"{'RELEASE':<17}{'CREATED':<21}{'CHANGED':>9}{'COPIED':>11}  FORKS")
    for rid in _release_ids():
        meta = _meta(rid)
        parts = meta.get("parts", {})
        changed = sum(p["changed"] for p in parts.values())
        copied = sum(p["bytes"] for p in parts.values())
        using = " ".join(n for n, fork in forks.items() if fork["release"] == rid)
        tag = " (latest)" if rid == latest else ""
        print(f"{rid:<17}{meta.get('created', '?'):<21}{changed:>9}{copied / 1e9:>9.2f}GB  {using or '-'}{tag}")


def domains(argv: list[str]) -> None:
    """List the ROS domains in use or held on the host's network and what holds each.

    `arena fork domains`, in the dev container or a fork. Isolated forks and
    containers have a network of their own and hold none. A domain is held
    when a fork on the host's network owns it, a running container there sets
    it, a ROS process there has bound one of its RTPS ports or runs with it as
    ROS_DOMAIN_ID, or a claim file `<owner>__<lane>__d<domain>.claim` in
    ARENA_DOMAIN_CLAIMS_DIR (default ~/tmp/box-lanes on the host) books it.
    `arena fork new --net host` takes none of them. Book a domain for a run that has not
    started yet with a claim file.
    """
    if argv:
        raise CLIError("unexpected arguments, usage: arena fork domains")
    print(f"{'DOMAIN':<8}HELD BY")
    for domain, holders in _held_domains().items():
        print(f"{domain:<8}{', '.join(holders)}")


def exec_(argv: list[str]) -> None:
    """Open a shell in a fork, or run a command there.

    `arena fork exec <fork> [command...]`, starting the fork if it is stopped, e.g. `arena fork exec p1 arena launch sim:=gazebo headless:=true`.
    The command runs in the fork's sourced arena environment, on the fork's own ROS domain.
    """
    _require_dev()
    if not argv:
        raise CLIError("usage: arena fork exec <fork> [command...]")
    fork, cmd = argv[0], argv[1:]
    forks = _forks()
    if fork not in forks:
        raise CLIError(f"no fork '{fork}', see 'arena fork ls'")
    if forks[fork]["state"] != "running":
        _start(fork, forks[fork]["release"])
    env = _fork_env(fork)
    if not cmd and sys.stdin.isatty():
        sys.exit(features.compose(["exec", "-e", f"ARENA_GREETED={os.environ.get('ARENA_GREETED', '')}", "arena", "/entrypoint.sh", "bash", "--rcfile", _RCFILE, "-i"], env=env))
    sys.exit(features.compose(["exec", "-T", "arena", "/entrypoint.sh", "bash", "--norc", "-c", _SOURCED, "bash", shlex.join(cmd) if cmd else "exec bash -s"], env=env))


def _flag(args: list[str], name: str) -> str | None:
    """Value of `--name value` or `--name=value` in args, None when absent."""
    for i, a in enumerate(args):
        if a == name:
            if i + 1 >= len(args) or args[i + 1].startswith("-"):
                raise CLIError(f"{name} needs a value")
            return args[i + 1]
        if a.startswith(f"{name}="):
            return a.split("=", 1)[1]
    return None


def split_lanes(argv: list[str]) -> tuple[int | None, list[str]]:
    """Take `--lanes N` or `--lanes=N` out of argv, returning (N or None, the rest)."""
    for i, a in enumerate(argv):
        if a == "--lanes" or a.startswith("--lanes="):
            value = a.split("=", 1)[1] if "=" in a else (argv[i + 1] if i + 1 < len(argv) else "")
            if not value.isdigit() or int(value) < 1:
                raise CLIError(f"--lanes takes a lane count >= 1, got '{value}'")
            return int(value), argv[:i] + argv[i + (1 if "=" in a else 2) :]
    return None, argv


def _cpu_list(text: str) -> list[int]:
    """CPU numbers of a kernel CPU list such as `0-3,16-19`."""
    if not _CPU_LIST_RE.fullmatch(text.strip()):
        raise CLIError(f"'{text}' is no CPU list, expected numbers and ranges like 0-3,16-19")
    cpus: list[int] = []
    for part in text.strip().split(","):
        low, _, high = part.partition("-")
        cpus.extend(range(int(low), int(high or low) + 1))
    return sorted(set(cpus))


def _cpu_text(cpus: Iterable[int]) -> str:
    """Kernel CPU list of the given CPU numbers, ranges merged."""
    ranges: list[list[int]] = []
    for cpu in sorted(set(cpus)):
        if ranges and cpu == ranges[-1][1] + 1:
            ranges[-1][1] = cpu
        else:
            ranges.append([cpu, cpu])
    return ",".join(str(low) if low == high else f"{low}-{high}" for low, high in ranges)


def _topology(allowed: Iterable[int] | None = None, sys_cpu: str = "/sys/devices/system/cpu") -> list[list[tuple[int, ...]]]:
    """The L3 cache groups of the allowed CPUs (default: this process's affinity), each a list of cores as SMT sibling tuples."""
    usable = set(os.sched_getaffinity(0) if allowed is None else allowed)
    groups: dict[str, list[tuple[int, ...]]] = {}
    seen: set[int] = set()
    for cpu in sorted(usable):
        if cpu in seen:
            continue
        base = pathlib.Path(sys_cpu, f"cpu{cpu}")
        siblings_file = base / "topology" / "thread_siblings_list"
        siblings = tuple(c for c in _cpu_list(siblings_file.read_text()) if c in usable) if siblings_file.is_file() else (cpu,)
        l3_file = base / "cache" / "index3" / "shared_cpu_list"
        l3 = l3_file.read_text().strip() if l3_file.is_file() else ""
        seen.update(siblings)
        groups.setdefault(l3, []).append(siblings)
    return list(groups.values())


def lane_cpusets(n: int, groups: list[list[tuple[int, ...]]]) -> list[str]:
    """CPU lists for n lanes: whole L3 groups dealt round robin while groups outnumber lanes, else lanes round robin over the groups, each lane a contiguous share of its group's cores with their SMT siblings."""
    if n < len(groups):
        return [_cpu_text(cpu for group in groups[lane::n] for core in group for cpu in core) for lane in range(n)]
    sets = [""] * n
    for g, cores in enumerate(groups):
        lanes = list(range(g, n, len(groups)))
        for j, lane in enumerate(lanes):
            if len(lanes) <= len(cores):
                chunk = cores[j * len(cores) // len(lanes) : (j + 1) * len(cores) // len(lanes)]
            else:
                chunk = [cores[j % len(cores)]]
            sets[lane] = _cpu_text(cpu for core in chunk for cpu in core)
    return sets


def _lane_holds(root: str) -> dict[str, list[int]]:
    """Fork -> CPUs of the live --lanes run holding it, from the `lane` files in root that a run keeps locked."""
    holds: dict[str, list[int]] = {}
    for name in os.listdir(root) if os.path.isdir(root) else []:
        try:
            with open(os.path.join(root, name, "lane")) as lane:
                try:
                    fcntl.flock(lane, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    text = lane.read().strip()
                    holds[name] = _cpu_list(text) if text else []
        except OSError:
            continue
    return holds


def _hold_lane(root: str, fork: str, cpus: str | None) -> int:
    """Lock fork's `lane` file in root with its CPU list for as long as the returned descriptor stays open."""
    path = os.path.join(root, fork, "lane")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    staged = f"{path}.{os.getpid()}"
    fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.write(fd, f"{cpus or ''}\n".encode())
    os.replace(staged, path)
    return fd


def split_lane_cpus(n: int, argv: list[str], held: Iterable[int] = ()) -> tuple[list[str] | None, list[str]]:
    """Take `--lane-cpus auto|off|<cpus>/<cpus>/...` out of argv, returning the CPU list of each of the n lanes (None for off, auto avoids the held CPUs) and the rest."""
    value = _flag(argv, "--lane-cpus")
    if value == "":
        raise CLIError("--lane-cpus needs a value: 'auto' (default, lanes spread over the L3 caches), 'off' (no pinning) or one CPU list per lane separated by '/' (e.g. 16-19/20-23)")
    value = value or "auto"
    rest = [a for i, a in enumerate(argv) if not (a.startswith("--lane-cpus=") or a == "--lane-cpus" or (i and argv[i - 1] == "--lane-cpus"))]
    if value == "off":
        return None, rest
    if value == "auto":
        free = set(os.sched_getaffinity(0)) - set(held)
        if not free:
            raise CLIError("every CPU this process may use is held by other --lanes runs: wait for them, or pass --lane-cpus off or one CPU list per lane")
        return lane_cpusets(n, _topology(free)), rest
    sets = value.split("/")
    if len(sets) != n:
        raise CLIError(f"--lane-cpus got {len(sets)} CPU lists for {n} lanes: give one per lane separated by '/' (e.g. 16-19/20-23), 'auto' (default, lanes spread over the L3 caches) or 'off' (no pinning)")
    lists = [_cpu_list(s) for s in sets]
    usable = os.sched_getaffinity(0)
    if missing := {c for cpus in lists for c in cpus} - usable:
        raise CLIError(f"--lane-cpus names CPUs {_cpu_text(missing)} this process may not run on, it may use {_cpu_text(usable)}")
    if shared := {c for i, cpus in enumerate(lists) for c in cpus if any(c in other for other in lists[i + 1 :])}:
        raise CLIError(f"--lane-cpus gives CPUs {_cpu_text(shared)} to more than one lane: give each lane its own CPUs, or pass 'auto'")
    return [_cpu_text(cpus) for cpus in lists], rest


def lane_command(argv: list[str], cpus: str | None) -> str:
    """Shell command running argv in a lane, pinning its own shell to the lane's CPU list (printing the affinity it got) when it has one."""
    if cpus is None:
        return shlex.join(argv)
    return f'taskset -cp {shlex.quote(cpus)} $$ >/dev/null && echo "lanes: $(taskset -pc $$)" && {shlex.join(argv)}'


def split_viz(argv: list[str]) -> tuple[bool, str | None, list[str]]:
    """Take `--viz` and `--viz-port N` (or `--viz-port=N`) out of argv, returning (viz, port or None, the rest)."""
    port = _flag(argv, "--viz-port")
    rest: list[str] = []
    skip = False
    for i, a in enumerate(argv):
        if skip:
            skip = False
        elif a == "--viz-port":
            skip = i + 1 < len(argv)
        elif not a.startswith("--viz-port=") and a != "--viz":
            rest.append(a)
    if port is not None and not port.isdigit():
        raise CLIError(f"--viz-port takes a port number, got '{port}'")
    return "--viz" in argv, port, rest


def _start_dashboard(run_id: str, port: str | None, data_root: str | None) -> subprocess.Popen[str]:
    """Start `evaluation_cli serve` for a shared run in its own process group, returning once it printed its URL."""
    argv = ["ros2", "run", "arena_evaluation", "evaluation_cli", "serve", "--run-id", run_id, "--exit-with", str(os.getpid())]
    argv += [*(["--port", port] if port else []), *(["--data-root", data_root] if data_root else [])]
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert proc.stdout is not None
    line = proc.stdout.readline()
    if not line.startswith("viz: "):
        raise CLIError(f"--viz: the dashboard exited rc={proc.wait()} before it listened, no lane started")
    print(f"lanes: {line.strip()}", flush=True)
    return proc


def _stop_dashboard(proc: subprocess.Popen[str]) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def _lanes_net(args: list[str]) -> str:
    """The network of the lanes of a benchmark, the host's when they show in a renderer that runs outside of them."""
    return "host" if any(a.startswith("sim.render.shared:=") and a.partition(":=")[2] for a in args) else _default_net()


def run_shared(n: int, args: list[str]) -> None:
    """Run one `arena evaluation benchmark` across N lanes, one pool fork each, on the dev tree as it is now, as one run dir."""
    _require_dev()
    if _flag(args, "--shared") is not None:
        raise CLIError("--lanes sets --shared itself")
    run_id = _flag(args, "--resume") or _flag(args, "--run-id")
    if run_id is None:
        suite = _flag(args, "--suite") or "basic"
        stem = "inline" if suite.lstrip().startswith(("[", "{")) else pathlib.Path(suite.removesuffix(".yaml")).stem
        run_id = f"{datetime.datetime.now(tz=datetime.UTC).strftime('%Y%m%d-%H%M%S')}-{stem}-x{n}"
        args = [*args, "--run-id", run_id]
    data_root = _flag(args, "--data-root") or "$ARENA_DATA_DIR/benchmarks"
    viz, viz_port, args = split_viz(args)
    with contextlib.ExitStack() as held:
        os.makedirs(_root(), exist_ok=True)
        with open(os.path.join(_root(), ".lanes.lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            holds = _lane_holds(_root())
            cpusets, args = split_lane_cpus(n, args, (c for cpus in holds.values() for c in cpus))
            pool = _pool(n, holds, _lanes_net(args))
            locks = {fork: _hold_lane(_root(), fork, cpus) for fork, cpus in zip(pool, cpusets or [None] * n, strict=True)}
            for fd in locks.values():
                held.callback(os.close, fd)
        dashboard = _start_dashboard(run_id, viz_port, _flag(args, "--data-root")) if viz else None
        try:
            _run_lanes(locks, args, run_id, data_root, cpusets)
        finally:
            if dashboard is not None:
                _stop_dashboard(dashboard)


def _lane_client(cmd: list[str], env: dict[str, str], lock: int) -> subprocess.Popen[str]:
    """Start a lane's client in its own session, holding the lane's lock for as long as it runs."""
    return subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True, pass_fds=(lock,))


def _run_lanes(locks: dict[str, int], args: list[str], run_id: str, data_root: str, cpusets: list[str] | None) -> None:
    pool = list(locks)
    token = secrets.token_hex(4)
    argv = ["arena", "evaluation", "benchmark", *args, "--shared", token]
    lane_cpus = dict(zip(pool, cpusets or [None] * len(pool), strict=True))
    procs: dict[str, subprocess.Popen[str]] = {}

    def pump(fork: str, proc: subprocess.Popen[str]) -> None:
        for line in proc.stdout or ():
            print(f"[{fork}] {line.rstrip()}", flush=True)

    print(f"lanes: run {run_id} on {' '.join(pool)}, token {token}", flush=True)
    for fork in pool:
        if lane_cpus[fork] is not None:
            print(f"lanes: {fork} on CPUs {lane_cpus[fork]}", flush=True)
        compose = ["bash", "-c", 'arena_docker_compose "$@"', "arena_docker_compose", "exec", "-T", "arena", "/entrypoint.sh", "bash", "--norc", "-c", _SOURCED, "bash", lane_command(argv, lane_cpus[fork])]
        procs[fork] = _lane_client(compose, _fork_env(fork), locks[fork])
    pumps = [threading.Thread(target=pump, args=(fork, proc), daemon=True) for fork, proc in procs.items()]
    for th in pumps:
        th.start()

    def signal_lanes(sig: str) -> None:
        for fork in procs:
            pid = f'"{data_root}/{run_id}/runner.{fork}.pid"'
            features.compose(["exec", "-T", "arena", "bash", "-c", f"[ -f {pid} ] && kill -{sig} $(cat {pid})"], env=_fork_env(fork))

    try:
        for proc in procs.values():
            proc.wait()
    except KeyboardInterrupt:
        print("lanes: stopping (Ctrl-C again forces)", flush=True)
        signal_lanes("INT")
        try:
            for proc in procs.values():
                proc.wait()
        except KeyboardInterrupt:
            signal_lanes("TERM")
            for proc in procs.values():
                proc.wait()
    for th in pumps:
        th.join()
    rcs = {fork: proc.returncode for fork, proc in procs.items()}
    print(f"lanes: run {run_id} done, " + ", ".join(f"{fork} rc={rc}" for fork, rc in rcs.items()), flush=True)
    print(f"lanes: results in {os.path.expandvars(data_root)}/{run_id}", flush=True)
    subprocess.run(["ros2", "run", "arena_evaluation", "evaluation_cli", "status", *(["--data-root", data_root] if data_root != "$ARENA_DATA_DIR/benchmarks" else []), run_id], check=False)
    sys.exit(max(rcs.values()))


def _git(root: str, *args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", root, *args], stdout=subprocess.PIPE, text=True, check=True).stdout


def _same_file(a: str, b: str) -> bool:
    if not os.path.lexists(a) or not os.path.lexists(b):
        return os.path.lexists(a) == os.path.lexists(b)
    if os.path.islink(a) or os.path.islink(b):
        return os.path.islink(a) and os.path.islink(b) and os.readlink(a) == os.readlink(b)
    return os.path.isfile(a) and os.path.isfile(b) and filecmp.cmp(a, b, shallow=False)


def _only_in(src: str, dev: str) -> tuple[int, int]:
    """Uncommitted files of the repos under src that the dev tree lacks or has otherwise, and commits on no remote and not in the dev tree."""
    files = commits = 0
    for rel, _ in _walk_repos(src):
        repo, other = os.path.join(src, rel), os.path.join(dev, rel)
        changed = _git(repo, "status", "--porcelain", "-z", "--no-renames", "--untracked-files=all", "--ignore-submodules=all").split("\0")
        files += sum(not _same_file(os.path.join(repo, line[3:]), os.path.join(other, line[3:])) for line in changed if line and not line.endswith("/"))
        known = _git(other, "for-each-ref", "--format=^%(objectname)").split() + [f"^{_git(other, 'rev-parse', 'HEAD').strip()}"] if os.path.exists(os.path.join(other, ".git")) else []
        commits += int(_git(repo, "rev-list", "--count", "--ignore-missing", *known, "--all", "HEAD", "--not", "--remotes"))
    return files, commits


def _only_there(fork: str) -> str:
    """The work deleting the fork loses, as the table of `down --all` shows it."""
    code = "import sys; from arena_cli import fork; print(*fork._only_in(sys.argv[1], sys.argv[2]))"
    try:
        out = features.engine_output(_in_helper(fork, ("src",), code, [os.path.join(_SOURCE_DIR, "src"), _DEV_SRC]))
    except CLIError:
        out = None
    if not out:
        return "unknown"
    files, commits = map(int, out.split())
    return ", ".join(f"{n} {what}{'s' * (n != 1)}" for n, what in ((files, "file"), (commits, "commit")) if n) or "-"


def _busy(ps: str) -> list[str]:
    """Names of the processes in `ps -eo stat,args` output that are neither an idle shell nor the ps itself."""
    names: list[str] = []
    for line in ps.splitlines()[1:]:
        state, *argv = line.split()
        if state.startswith("Z") or not argv or argv[:2] == ["ps", "-eo"]:
            continue
        name = os.path.basename(argv[0].lstrip("-"))
        rest = [a for a in argv[1:] if not a.startswith("-") and a != _RCFILE]
        if name in ("bash", "sh") and not rest and "-c" not in argv:
            continue
        script = next(iter(rest), None) if name.startswith("python") and "-c" not in argv else None
        names.append(os.path.basename(script) if script else name)
    return names


def _processes(fork: str) -> str:
    container = _containers().get(fork)
    if container is None or container["state"] != "running":
        return "-"
    out = features.engine_output(["exec", container["id"], "ps", "-eo", "stat,args", "-ww"])
    if out is None:
        return "unknown"
    names = _busy(out)
    shown = list(dict.fromkeys(names))
    return f"{len(names)}: {' '.join(shown[:3])}{' ...' if len(shown) > 3 else ''}" if names else "-"


def _age(fork: str) -> str:
    minutes = int(time.time() - os.path.getmtime(os.path.join(_root(), fork, "domain"))) // 60
    return f"{minutes} min" if minutes < 120 else f"{minutes // 60} h" if minutes < 2880 else f"{minutes // 1440} d"


def _down_all(force: bool) -> int:
    """Show every fork with what its deletion loses, then delete them all on a yes, returning the exit code."""
    forks = _forks()
    if not forks:
        print("no forks")
        return 0
    if not force and not sys.stdin.isatty():
        raise CLIError("nothing deleted, there is no terminal to ask in: 'arena fork down --all --force' deletes every fork without asking")
    with ThreadPoolExecutor(4) as pool:
        processes, work = pool.map(_processes, forks), pool.map(_only_there, forks)
        rows = [("FORK", "KIND", "AGE", "STATE", "PROCESSES", "ONLY THERE")]
        rows += [(name, fork["kind"], _age(name), fork["state"], busy, only) for (name, fork), busy, only in zip(forks.items(), processes, work, strict=True)]
    widths = [max(map(len, column)) + 2 for column in zip(*rows, strict=True)]
    for row in rows:
        print("".join(f"{cell:<{w}}" for cell, w in zip(row, widths, strict=True)).rstrip())
    if not force:
        try:
            answer = input(f"Delete {'this fork' if len(forks) == 1 else f'all {len(forks)} forks'}, container and edits? [y/N] ")
        except (EOFError, KeyboardInterrupt):
            print()
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("nothing deleted")
            return 1
    now = _forks()
    failed: list[str] = []
    for fork in forks:
        if fork not in now:
            continue
        try:
            _delete(fork, now)
        except (CLIError, OSError) as e:
            print(f"{fork}: {e}", file=sys.stderr, flush=True)
            failed.append(fork)
    if failed:
        raise CLIError(f"not deleted: {', '.join(failed)}")
    return 0


def down(argv: list[str]) -> int | None:
    """Delete the named forks. With no name, delete the pool forks of --lanes runs.

    `arena fork down [<fork>...]` deletes the named forks, container and edits
    both. Bare it deletes the pool forks p1, p2, ... that `arena evaluation
    benchmark --lanes N` made, kept forks go only when named or with --all.

    `arena fork down --all` deletes every fork of this workspace, kept and pool.
    It first lists them with their age, state, running processes and the work
    that exists only there: uncommitted files the dev tree does not have, and
    commits on no remote and not in the dev tree. Then it asks, and only a yes
    deletes. Without a terminal it refuses.

    `arena fork down --all --force` (or -f) deletes without asking.
    """
    _require_dev()
    names = [a for a in argv if not a.startswith("-")]
    flags = [a for a in argv if a.startswith("-")]
    bad = [a for a in flags if a not in ("--all", "--force", "-f")]
    if bad:
        raise CLIError(f"unexpected argument {bad[0]}, usage: arena fork down [<fork>... | --all [--force]]")
    if "--all" in flags:
        if names:
            raise CLIError(f"--all deletes every fork, drop it to delete only {' '.join(names)}")
        return _down_all(force="--force" in flags or "-f" in flags)
    if flags:
        raise CLIError(f"{flags[0]} goes with --all, usage: arena fork down [<fork>... | --all [--force]]")
    forks = _forks()
    targets = names or [name for name, fork in forks.items() if fork["kind"] == "pool"]
    if not targets:
        kept = [name for name, fork in forks.items() if fork["kind"] == "kept"]
        print(f"no pool forks, kept forks go only when named: arena fork down {' '.join(kept)}" if kept else "no forks")
        return
    unknown = [fork for fork in targets if fork not in forks]
    if unknown:
        raise CLIError(f"no fork {', '.join(unknown)}, forks: {', '.join(forks) or 'none'}")
    for fork in targets:
        _delete(fork, forks)


COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        make_verb("new", new, title="New Fork"),
        make_verb("ls", ls),
        make_verb("domains", domains),
        make_verb("exec", exec_, passthrough=True),
        make_verb("down", down, title="Delete Fork", complete=Flags({"--all": "every fork of this workspace, after a question", "--force": "with --all, without the question"})),
    ]
}
