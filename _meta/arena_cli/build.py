"""colcon build wrapper: package-skip and cmake-args logic for the workspace."""

import contextlib
import glob
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import NamedTuple

SOURCE_STATE = "arena_source_state"
UNREACHED = "the build did not get to it"


class Workspace(NamedTuple):
    """Resolved colcon build layout."""

    base_paths: list[str]
    paths: list[str]
    build_base: str
    install_base: str


def workspace() -> Workspace:
    """Build layout from the environment. Assumes cwd is ARENA_WS_DIR."""
    from arena_cli.common import _env

    arena_ws_dir = _env("ARENA_WS_DIR")

    base_paths_env = os.environ.get("BASE_PATHS")
    base_paths = base_paths_env.split(";") if base_paths_env else [os.path.join(arena_ws_dir, "src")]

    paths_env = os.environ.get("PATHS")
    if paths_env:
        paths = paths_env.split(";")
    elif base_paths_env:
        # index what the build will see, or --packages-above rejects unknown names
        paths = list(base_paths)
    elif os.environ.get("BUILD_ALL") == "1":
        paths = [os.path.join(arena_ws_dir, "src", "*")]
    else:
        paths = _source_paths(arena_ws_dir)

    return Workspace(
        base_paths,
        paths,
        os.environ.get("BUILD_BASE") or os.path.join(arena_ws_dir, "build"),
        os.environ.get("INSTALL_BASE") or os.path.join(arena_ws_dir, "install"),
    )


def _source_paths(arena_ws_dir: str) -> list[str]:
    return [entry + "*" for entry in sorted(glob.glob(os.path.join(arena_ws_dir, "src", "*") + "/")) if os.path.basename(entry.rstrip("/")) not in ("ros2", "tools")]


def tree_workspace(root: str) -> Workspace:
    """Build layout of the workspace tree at root, such as a fork release, whatever the environment says."""
    return Workspace([os.path.join(root, "src")], _source_paths(root), os.path.join(root, "build"), os.path.join(root, "install"))


def build_python() -> str:
    """The interpreter colcon builds Python extensions for, empty when uv finds none."""
    import subprocess

    from arena_cli.common import _env

    return subprocess.run(["uv", "python", "find"], cwd=_env("ARENA_DIR"), capture_output=True, text=True, check=False).stdout.strip()


COLCON_LIST = ("colcon", "--log-base", os.devnull, "list")


def resolve_packages(argv: list[str]) -> list[str]:
    """Package names a colcon selection argv resolves to."""
    import subprocess

    from arena_cli.common import CLIError

    listing = subprocess.run(
        [*COLCON_LIST, "--names-only", "--base-paths", *workspace().base_paths, *argv],
        capture_output=True,
        text=True,
        check=False,
    )
    if listing.returncode:
        raise CLIError("colcon list rejected the arguments")
    return [line.strip() for line in listing.stdout.splitlines() if line.strip()]


def package_paths(names: list[str]) -> dict[str, tuple[str, str]]:
    """Path and colcon type of each named package."""
    import subprocess

    if not names:
        return {}
    listing = subprocess.run([*COLCON_LIST, "--base-paths", *workspace().base_paths, "--packages-select", *names], capture_output=True, text=True, check=False)
    rows = (line.split() for line in listing.stdout.splitlines())
    return {row[0]: (row[1], row[2].strip("()")) for row in rows if len(row) == 3}


def _source_files(path: str) -> Iterator[tuple[str, os.stat_result]]:
    """The files and links under a package's source with their lstat, in a fixed order, bytecode caches and git data left out."""
    for root, dirs, files in os.walk(path):
        names = sorted(name for name in dirs + files if name not in ("__pycache__", ".git"))
        dirs[:] = [name for name in dirs if name not in ("__pycache__", ".git")]
        for name in names:
            entry = os.path.join(root, name)
            try:
                found = os.lstat(entry)
            except OSError:
                continue
            if not stat.S_ISDIR(found.st_mode):
                yield os.path.relpath(entry, path), found


def _source_state(path: str) -> tuple[int, str]:
    """The newest time among a package's source files and a digest of their paths and sizes, a link by its target."""
    newest = 0
    digest = hashlib.sha256()
    for name, found in _source_files(path):
        if stat.S_ISLNK(found.st_mode):
            mark = os.readlink(os.path.join(path, name))
        else:
            mark = str(found.st_size)
            newest = max(newest, found.st_mtime_ns)
        digest.update(f"{name}\0{mark}\n".encode())
    return newest, digest.hexdigest()


def _changed_build_type(build_dir: str, build_type: str) -> bool:
    """Whether build_dir holds the leftovers of the other build type, whose installed symlinks block a symlink-install."""
    if build_type.rsplit(".", 1)[-1] in ("ament_python", "python"):
        return os.path.isfile(os.path.join(build_dir, "CMakeCache.txt"))
    return os.path.isfile(os.path.join(build_dir, "colcon_command_prefix_setup_py.sh"))


def prune_dangling_links(ws: Workspace) -> dict[str, int]:
    """Remove the install-tree symlinks that point into a source base path or the build base and resolve to nothing, and the directories that leaves empty, returning the count per package."""
    roots = tuple(os.path.join(os.path.abspath(path), "") for path in (*ws.base_paths, ws.build_base))
    pruned: dict[str, int] = {}
    emptied: set[str] = set()
    for root, dirs, files in os.walk(ws.install_base, topdown=False):
        removed = False
        for name in files + dirs:
            path = os.path.join(root, name)
            if os.path.islink(path) and os.readlink(path).startswith(roots) and not os.path.exists(path):
                os.unlink(path)
                package = os.path.relpath(path, ws.install_base).split(os.sep)[0]
                pruned[package] = pruned.get(package, 0) + 1
                removed = True
            elif path in emptied and not os.listdir(path):
                os.rmdir(path)
                removed = True
        if removed and root != ws.install_base and not os.listdir(root):
            emptied.add(root)
    return pruned


def _built(ws: Workspace, package: str) -> bool:
    """Whether the package's last build succeeded and is installed."""
    share = os.path.join(ws.install_base, package, "share")
    plain = os.path.isfile(os.path.join(share, "colcon-core", "packages", package)) and not os.path.lexists(os.path.join(share, "ament_index", "resource_index", "packages", package))
    if not plain and not os.path.isfile(os.path.join(share, package, "package.xml")):
        return False
    try:
        with open(os.path.join(ws.build_base, package, "colcon_build.rc")) as f:
            return f.read().strip() == "0"
    except OSError:
        return False


def _rows(listing: str) -> Iterator[tuple[str, str, str]]:
    """The (package, source path, build type) rows of a `colcon list` output."""
    for line in listing.splitlines():
        if line.strip():
            fields = line.split("\t")
            yield fields[0], fields[1] if len(fields) > 1 else "", fields[2].strip("()") if len(fields) > 2 else ""


def _current(ws: Workspace, package: str, src_path: str) -> bool:
    """Whether the package's last build succeeded and its source has the same files and none newer than arena build recorded, else none newer than the build."""
    if not package or not _built(ws, package):
        return False
    build = os.path.join(ws.build_base, package)
    try:
        with open(os.path.join(build, SOURCE_STATE)) as f:
            newest, files = f.read().split()
        now, found = _source_state(src_path)
        return found == files and now <= int(newest)
    except ValueError:
        return False
    except OSError:
        built = os.stat(os.path.join(build, "colcon_build.rc")).st_mtime_ns
        return all(stat.S_ISLNK(found.st_mode) or found.st_mtime_ns <= built for _, found in _source_files(src_path))


def _stale(listing: str, ws: Workspace) -> list[tuple[str, str]]:
    """The (package, build type) rows of a `colcon list` output whose last build failed or whose source changed since."""
    return [(package, build_type) for package, src_path, build_type in _rows(listing) if not _current(ws, package, src_path)]


def _remember_sources(ws: Workspace, states: Mapping[str, tuple[int, str]], since_ns: int) -> None:
    """Record for every package built since since_ns the source state it had before that build."""
    for package, state in states.items():
        build = os.path.join(ws.build_base, package)
        with contextlib.suppress(OSError):
            if os.stat(os.path.join(build, "colcon_build.rc")).st_mtime_ns >= since_ns and _built(ws, package):
                with open(os.path.join(build, SOURCE_STATE), "w") as f:
                    f.write(f"{state[0]} {state[1]}\n")


def _list_packages(ws: Workspace) -> str:
    import subprocess

    listing = subprocess.run([*COLCON_LIST, "--base-paths", *ws.paths], capture_output=True, text=True, check=False)
    if listing.returncode:
        print(f"warning: colcon list failed: {''.join(listing.stderr.strip().splitlines()[-1:])}", file=sys.stderr)
    return listing.stdout


def stale_packages(ws: Workspace) -> list[tuple[str, str]]:
    """Packages of the workspace that `arena build` would rebuild, with their build type."""
    return _stale(_list_packages(ws), ws)


LAUNCH_ROOTS = ("arena_bringup", "arena_runtime", "task_generator")
OPTIONAL_LAUNCH_ROOTS = ("flatsim", "arena_auditory", "arena_hearing")
DEPENDENCY_TAGS = ("depend", "build_depend", "build_export_depend", "buildtool_depend", "exec_depend")
ALLOW_STALE_ENV = "ARENA_ALLOW_STALE"
_INTERFACE_KINDS = ("msg", "srv", "action")
INTERFACE_STAMP = "arena-interfaces.json"


def _interface_packages(listing: str, roots: Iterable[str]) -> dict[str, str]:
    """The packages of a `colcon list` output that generate interfaces the roots depend on, themselves included, with their source directories."""
    sources: dict[str, str] = {}
    manifests: dict[str, ET.Element] = {}
    for line in listing.splitlines():
        package, path = (line.split("\t") + [""])[:2]
        if not path:
            continue
        try:
            manifests[package] = ET.parse(os.path.join(path, "package.xml")).getroot()
        except (OSError, ET.ParseError):
            continue
        sources[package] = path
    needed: set[str] = set()
    queue = list(roots)
    while queue:
        package = queue.pop()
        if package in needed or package not in manifests:
            continue
        needed.add(package)
        queue += [(e.text or "").strip() for tag in DEPENDENCY_TAGS for e in manifests[package].iter(tag)]
    generates = {package for package in needed if any((e.text or "").strip() == "rosidl_interface_packages" for e in manifests[package].iter("member_of_group"))}
    return {package: sources[package] for package in sorted(generates)}


_IDL_COMMENT = re.compile(r'@(?:verbatim \(language="comment", text=|unit \(value=)\s*(?:"(?:[^"\\]|\\.)*"\s*)+\)\s*')


def _idl(path: Path) -> str:
    """The content of an adapted interface file without its comments."""
    return _IDL_COMMENT.sub("", path.read_text(encoding="iso-8859-1"))


def _undeclared(src: Path, declared: Iterable[str]) -> list[str]:
    """The interface files the package's CMakeLists.txt names or globs that its last build did not know."""
    cmake = re.sub(r"#.*", "", (src / "CMakeLists.txt").read_text())
    present = {f"{kind}/{path.name}" for kind in _INTERFACE_KINDS for path in (src / kind).glob(f"*.{kind}")}
    return sorted(file for file in present - set(declared) if file in cmake or "GLOB" in cmake)


def _declared(package: str, build: Path) -> list[str]:
    """The interface files the package's last build generated code from."""
    record = build / f"rosidl_adapter__arguments__{package}.json"
    if not record.exists():
        return []
    arguments = json.loads(record.read_text())
    return [file.rsplit(":", 1)[1] for file in arguments["non_idl_tuples"]]


def _adapt(files: Iterable[tuple[Path, str, str]], out: str) -> None:
    """Convert interface files, given as source directory, package and file, into .idl files below `out`."""
    import subprocess

    from arena_cli.common import CLIError

    lines = "".join(f"{src}\t{package}\t{file}\n" for src, package, file in files)
    result = subprocess.run([sys.executable, "-m", "arena_cli.adapt_interfaces", out], input=lines, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False)
    if result.returncode:
        raise CLIError(f"cannot check the interface packages: {(result.stderr.strip().splitlines() or ['rosidl_adapter failed'])[-1]}")


def _installed_optional_roots(ws: Workspace) -> list[str]:
    return [root for root in OPTIONAL_LAUNCH_ROOTS if os.path.isdir(os.path.join(ws.install_base, root))]


def stale_interfaces(ws: Workspace, listing: str, roots: Iterable[str]) -> list[str]:
    """The interface packages the roots and the installed optional roots depend on that are not built from their current definitions."""
    packages = {package: Path(src).absolute() for package, src in _interface_packages(listing, [*roots, *_installed_optional_roots(ws)]).items()}
    builds = {package: Path(ws.build_base).absolute() / package for package in packages}
    declared: dict[str, list[str]] = {}
    for package, src in packages.items():
        with contextlib.suppress(OSError, ValueError):
            files = _declared(package, builds[package])
            if _built(ws, package) and not _undeclared(src, files):
                declared[package] = files

    def current(package: str, out: Path) -> bool:
        try:
            idls = [f"{file.rsplit('.', 1)[1]}/{Path(file).stem}.idl" for file in declared[package]]
            return all(_idl(out / package / idl) == _idl(builds[package] / "rosidl_adapter" / package / idl) for idl in idls)
        except (KeyError, OSError):
            return False

    with tempfile.TemporaryDirectory() as out:
        _adapt([(packages[package], package, file) for package, files in declared.items() for file in files], out)
        return [package for package in packages if not current(package, Path(out))]


def stale_launch_interfaces(ws: Workspace) -> list[str]:
    """The interface packages a launch needs that the workspace does not hold built from their definitions."""
    try:
        listing = _list_packages(ws)
    except OSError:
        return []
    return stale_interfaces(ws, listing, LAUNCH_ROOTS) if listing else []


def _file_state(path: str) -> list[object]:
    """A path with its size and dates, zeros for a missing one."""
    try:
        found = os.stat(path)
    except OSError:
        return [path, 0, 0, 0]
    return [path, found.st_size, found.st_mtime_ns, found.st_ctime_ns]


def _package_dirs(paths: Iterable[str]) -> list[str]:
    """The directories below paths, glob patterns allowed, that colcon can take for packages."""
    found: list[str] = []
    linked: set[str] = set()
    for base in sorted({match for path in paths for match in glob.glob(path)}):
        for root, dirs, files in os.walk(base, followlinks=True):
            target = os.path.realpath(root) if os.path.islink(root) else None
            if "COLCON_IGNORE" in files or target in linked:
                dirs.clear()
            elif "package.xml" in files:
                found.append(root)
                dirs.clear()
            else:
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            if target is not None:
                linked.add(target)
    return found


def _interface_state(ws: Workspace, roots: Iterable[str], packages: Mapping[str, str]) -> list[object]:
    """Everything the interface check reads, by size and date: the manifests of the workspace, and the definitions, the build and the install of each interface package."""
    files = [os.path.join(prefix, "share", "rosidl_adapter", "package.xml") for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep)]
    files += [__file__, os.path.join(os.path.dirname(__file__), "adapt_interfaces.py")]
    files += [os.path.join(root, "package.xml") for root in _package_dirs(ws.paths)]
    for package, src in sorted(packages.items()):
        build = os.path.join(ws.build_base, package)
        files += [os.path.join(src, "CMakeLists.txt"), os.path.join(build, "colcon_build.rc"), os.path.join(build, f"rosidl_adapter__arguments__{package}.json"), os.path.join(ws.install_base, package, "share", package, "package.xml")]
        files += [path for kind in _INTERFACE_KINDS for path in sorted(glob.glob(os.path.join(glob.escape(src), kind, f"*.{kind}")) + glob.glob(os.path.join(glob.escape(build), "rosidl_adapter", package, kind, "*.idl")))]
    return [[*roots], _installed_optional_roots(ws), *map(_file_state, files)]


def _checked_before(ws: Workspace, roots: Iterable[str]) -> bool:
    """Whether the last check of the roots passed and nothing it read has changed since."""
    try:
        stamp = json.loads(Path(ws.build_base, INTERFACE_STAMP).read_text())["/".join(roots)]
        return stamp["state"] == _interface_state(ws, roots, stamp["packages"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _remember_check(ws: Workspace, roots: Iterable[str], packages: dict[str, str], state: list[object]) -> None:
    """Keep a passed check for the next launch."""
    path = Path(ws.build_base, INTERFACE_STAMP)
    stamps: dict[str, object] = {}
    with contextlib.suppress(OSError, ValueError):
        stamps = dict(json.loads(path.read_text()))
    stamps["/".join(roots)] = {"packages": packages, "state": state}
    with contextlib.suppress(OSError):
        stage = path.with_name(f".{path.name}.{os.getpid()}")
        stage.write_text(json.dumps(stamps))
        stage.replace(path)


def require_built_interfaces(*roots: str) -> None:
    """Refuse to start while an interface package the launch or the extra roots need is stale. A check that passed is repeated once a file it read has changed."""
    from arena_cli.common import CLIError

    ws = workspace()
    needed = [*LAUNCH_ROOTS, *roots]
    if _checked_before(ws, needed):
        return
    try:
        listing = _list_packages(ws)
    except OSError:
        listing = ""
    if not listing:
        print("warning: colcon lists no packages, launching without the stale interface check", file=sys.stderr)
        return
    packages = _interface_packages(listing, [*needed, *_installed_optional_roots(ws)])
    before = _interface_state(ws, needed, packages)
    stale = stale_interfaces(ws, listing, needed)
    if not stale:
        _remember_check(ws, needed, packages, before)
        return
    names = " ".join(stale)
    if os.environ.get(ALLOW_STALE_ENV) == "1":
        print(f"warning: launching with stale interface packages: {names}", file=sys.stderr)
        return
    raise CLIError(
        f"stale interface packages: {names}. Their built message code is missing or does not match their definitions, so nodes can fail on import or exchange wrong messages.\nStop any running launch and run 'arena rebuild {names}' to rebuild them and their dependents, or set {ALLOW_STALE_ENV}=1 to launch anyway."
    )


def _selects_packages(args: list[str]) -> bool:
    """Whether a colcon argv picks its own packages instead of the stale ones, skip and ignore filters pick none."""
    return any(a.startswith("--packages-") and not a.startswith(("--packages-skip", "--packages-ignore")) for a in args)


def overlay_metas(arena_dir: str, ws_src: str, build_base: str) -> list[str]:
    """colcon args that build the overlay packages without their tests, empty when the overlays build none."""
    from arena_cli import pull

    names = pull.overlay_packages(arena_dir, ws_src)
    if not names:
        return []
    meta = os.path.join(build_base, "arena-overlays.meta")
    os.makedirs(build_base, exist_ok=True)
    with open(meta, "w") as f:
        json.dump({"names": {name: {"cmake-args": ["-DBUILD_TESTING=OFF"]} for name in names}}, f, indent=2)
    return ["--metas", *(["./colcon.meta"] if os.path.isfile("colcon.meta") else []), meta]


def packages() -> dict[str, tuple[str, set[str]]]:
    """Every package below src by name: its folder and the packages its manifest depends on."""
    found: dict[str, tuple[str, set[str]]] = {}
    for folder, dirs, files in os.walk(os.path.join(os.environ["ARENA_WS_DIR"], "src")):
        dirs[:] = [] if "COLCON_IGNORE" in files or "package.xml" in files else [name for name in dirs if not name.startswith(".")]
        if "COLCON_IGNORE" in files or "package.xml" not in files:
            continue
        try:
            manifest = ET.parse(os.path.join(folder, "package.xml")).getroot()
        except ET.ParseError:
            continue
        found[(manifest.findtext("name") or "").strip()] = (folder, {(node.text or "").strip() for node in manifest if node.tag.endswith("depend")})
    return found


def _first_error(package: str) -> str:
    """The first line of a package's build that names an error, with the line after it when it ends in a colon."""
    try:
        with open(os.path.join(os.environ["ARENA_WS_DIR"], "log", "latest_build", package, "stderr.log"), errors="replace") as f:
            lines = [line.strip() for line in f if line.strip() and "***" not in line]
    except OSError:
        return "no build log"
    at = next((i for i, line in enumerate(lines) if "error" in line.lower()), None)
    if at is None:
        return lines[-1][:200] if lines else "no error line"
    return " ".join(lines[at : at + 2] if lines[at].endswith(":") else lines[at : at + 1])[:200]


def blocking(known: Mapping[str, tuple[str, set[str]]], package: str, failed: set[str]) -> list[str]:
    """The packages of failed that package needs, directly or through others."""
    needs: set[str] = set()
    queue = [package]
    while queue:
        new = known[queue.pop()][1] & set(known) - needs
        needs |= new
        queue += new
    return sorted(needs & failed)


def own_packages(names: Iterable[str]) -> list[str]:
    """The packages among names that are Arena's own code or its gazebo plugins, not a dependency or a planner in its tree."""
    known, src = packages(), os.path.join(os.environ["ARENA_WS_DIR"], "src")
    places = {name: os.path.relpath(known[name][0], src).split(os.sep) for name in names if name in known}
    return [name for name, place in places.items() if place[0] in ("Arena", "gazebo") and not {"deps", "planners"} & set(place)]


def unbuilt_packages(since: float) -> dict[str, str] | None:
    """Every package that is not built with its first error or the failed packages it waits for, None when a build begun at `since` tried none of them."""
    known = packages()
    left: dict[str, str] = {}
    waiting: list[str] = []
    for package in known:
        result = os.path.join(os.environ["ARENA_WS_DIR"], "build", package, "colcon_build.rc")
        try:
            fresh = os.path.getmtime(result) >= since
            with open(result) as f:
                built = f.read().strip() == "0"
        except OSError:
            fresh, built = False, False
        if not built and fresh:
            left[package] = _first_error(package)
        elif not built:
            waiting.append(package)
    if not left:
        return None
    failed = set(left)
    for package in waiting:
        needs = blocking(known, package, failed)
        left[package] = f"it needs {', '.join(needs)}" if needs else UNREACHED
    return left


def unbuilt_lines(left: Mapping[str, str]) -> list[str]:
    """One line per reason with the packages it keeps from being built."""
    return [f"not built: {', '.join(package for package in left if left[package] == why)}: {why}" for why in dict.fromkeys(left.values())]


LONG_PACKAGES = {"gz-rendering": "Gazebo's rendering", "gz-sim": "Gazebo"}
MANY_PACKAGES = 20


def long_build(packages: list[str]) -> str:
    """What to say before a build that takes long, empty for a short one."""
    named = [f"{title} ({package})" for package, title in LONG_PACKAGES.items() if package in packages]
    if named:
        return f"compiling {' and '.join(named)} from source"
    return f"compiling {len(packages)} packages" if len(packages) >= MANY_PACKAGES else ""


def build_main(argv: list[str]) -> int:
    """Run colcon build with the workspace package-skip and cmake-args logic, then collect the venv store, 3 when packages did not build. Assumes cwd is ARENA_WS_DIR."""
    import subprocess
    from pathlib import Path

    from arena_cli import venv_store
    from arena_cli.common import UNBUILT, _env

    args = list(argv)

    skip_old_env = os.environ.get("SKIP_OLD")
    if skip_old_env:
        skip_old = skip_old_env
    else:
        skip_old = "" if _selects_packages(args) else "1"

    ws = workspace()

    python = build_python()
    cmake_args = [f"-DPython3_EXECUTABLE={python}"] if python else []

    display_args = ["--symlink-install", "--continue-on-error", "--cmake-args", *cmake_args]
    exec_args = ["--symlink-install", "--continue-on-error", "--cmake-args", *cmake_args]

    print(f"Using base paths: {' '.join(ws.base_paths)}")
    display_args += ["--base-paths", *ws.base_paths]
    exec_args += ["--base-paths", *ws.base_paths]

    print(f"Using build base: {ws.build_base}")
    display_args += ["--build-base", ws.build_base]
    exec_args += ["--build-base", ws.build_base]

    print(f"Using install base: {ws.install_base}")
    display_args += ["--install-base", ws.install_base]
    exec_args += ["--install-base", ws.install_base]

    metas = overlay_metas(_env("ARENA_DIR"), os.path.join(_env("ARENA_WS_DIR"), "src"), ws.build_base)
    display_args += metas
    exec_args += metas

    print(f"Building paths: {' '.join(ws.paths)}")

    build_packages: list[str] = []

    print(f"INDEXING: colcon list --base-paths {' '.join(ws.paths)}")
    listing = _list_packages(ws)

    if skip_old == "1":
        for package, build_type in _stale(listing, ws):
            build_packages.append(package)
            if package and _changed_build_type(os.path.join(ws.build_base, package), build_type):
                for tree in (os.path.join(ws.build_base, package), os.path.join(ws.install_base, package)):
                    print(f"CLEANING: {package} changed its build type to {build_type}, rm -rf {tree}", flush=True)
                    shutil.rmtree(tree, ignore_errors=True)
        display_args += ["--packages-above", *build_packages]
        exec_args += ["--packages-above", *build_packages]

    for package, count in sorted(prune_dangling_links(ws).items()):
        print(f"CLEANING: {package} installed {count} links to deleted sources, removed them", flush=True)

    if skip_old == "1" and not build_packages:
        print("BUILDING: nothing stale, every package is up to date")
        return 0

    print(f"BUILDING: colcon build {' '.join(display_args)} {' '.join(args)}")
    if long := long_build(build_packages if skip_old == "1" else [package for package, _, _ in _rows(listing) if package]):
        print(f"{long}, this takes a while and uses all cores", flush=True)

    states = {package: _source_state(src_path) for package, src_path, _ in _rows(listing) if package}
    started = time.time_ns()
    result = subprocess.run(["colcon", "build", *exec_args, *args], check=False)
    _remember_sources(ws, states, started)
    for name in venv_store.gc(Path(_env("ARENA_WS_DIR"))):
        print(f"venv store: {name[:12]} deleted, no build uses it", flush=True)
    left = unbuilt_packages(started / 1e9) if result.returncode > 0 else None
    if left is None:
        return result.returncode
    for line in unbuilt_lines({package: why for package, why in left.items() if why != UNREACHED}):
        print(line, file=sys.stderr)
    return UNBUILT


if __name__ == "__main__":
    sys.exit(build_main(sys.argv[1:]))
