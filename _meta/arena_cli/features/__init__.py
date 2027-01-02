"""Python feature groups, one module per feature."""

import dataclasses
import importlib
import os
import subprocess
import sys
from collections.abc import Callable
from types import ModuleType

from arena_cli.common import UNBUILT, CLIError, Verb, _env, _reg_add, _reg_begin, _reg_done, _reg_finish, _reg_has, _reg_lock, _reg_pull, _reg_remove, _reg_require, make_verb

HOST_FEATURES = (
    "auditory",
    "flatsim",
    "gazebo",
    "hearing",
    "isaac",
    "meshnav",
    "mujoco",
    "planners",
    "robots",
    "tasks",
    "training",
)
CONTAINER_FEATURES = (*HOST_FEATURES, "docker", "vllm")

_VIRTUALGL_VERSION = "3.1.5"


Health = tuple[bool, str]


@dataclasses.dataclass(frozen=True)
class Steps:
    """What `arena update` runs of a feature around its one build of the workspace."""

    fetch: Callable[[], int]
    """Changes sources or the system beyond what rosdep and uv install for the whole workspace."""
    prepare: Callable[[], int] | None = None
    """Compiles what the workspace is built against, or what does not need it."""
    finish: Callable[[], int] | None = None
    """Compiles what needs the built workspace."""
    requires: tuple[str, ...] = ()
    """The features this one installs beside it."""


def install_needs(path: str) -> int:
    """Install the rosdep keys of the packages below path, relative to ARENA_DIR, and the python deps of the workspace."""
    rc = subprocess.run(["sudo", "apt-get", "update"], check=False).returncode
    if rc:
        return rc
    rc = subprocess.run(
        ["rosdep", "install", "--ignore-src", "-r", "-y", "--rosdistro", _env("ARENA_ROS_DISTRO"), "--from-paths", os.path.join(_env("ARENA_DIR"), path)],
        check=False,
    ).returncode
    return rc or sync_python()


def sync_python() -> int:
    """Compose the uv workspace of the checked-out packages and install it into the venv."""
    arena_dir = _env("ARENA_DIR")
    rc = subprocess.run([sys.executable, os.path.join(arena_dir, "_meta", "tools", "uv_workspace.py"), "compose"], check=False).returncode
    if rc:
        return rc
    return subprocess.run(
        ["uv", "sync", "--inexact", "--all-packages", "--project", os.path.join(arena_dir, ".uv-workspace")],
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": _env("ARENA_VENV_DIR")},
        check=False,
    ).returncode


def _install_virtualgl() -> int:
    """Install VirtualGL from its release .deb unless present."""
    import subprocess
    import tempfile
    import urllib.request

    if os.path.exists("/opt/VirtualGL/bin/vglrun"):
        return 0
    arch = subprocess.run(["dpkg", "--print-architecture"], capture_output=True, text=True, check=True).stdout.strip()
    deb = f"virtualgl_{_VIRTUALGL_VERSION}_{arch}.deb"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, deb)
        urllib.request.urlretrieve(f"https://github.com/VirtualGL/virtualgl/releases/download/{_VIRTUALGL_VERSION}/{deb}", path)
        os.chmod(tmp, 0o755)
        return subprocess.run(["sudo", "apt-get", "install", "-y", path], check=False).returncode


def fetched(name: str, *submodules: str) -> Health:
    """Whether the feature's submodules under ARENA_DIR are checked out and the repos of its _meta/repos/<name>.repos are pulled into src."""
    import yaml

    arena, src = _env("ARENA_DIR"), os.path.join(_env("ARENA_WS_DIR"), "src")
    missing = [path for path in submodules if not os.path.exists(os.path.join(arena, path, ".git"))]
    repos = os.path.join(arena, "_meta", "repos", f"{name}.repos")
    if os.path.isfile(repos):
        with open(repos) as f:
            listed = (yaml.safe_load(f) or {}).get("repositories") or {}
        missing += [path for path in listed if not os.path.isdir(os.path.join(src, path))]
    if missing:
        return False, f"missing {', '.join(missing)}, run 'arena feature {name} update'"
    return True, "ok"


def in_container() -> bool:
    """True inside the arena container, where source.container exports ARENA_CONTAINER."""
    return bool(os.environ.get("ARENA_CONTAINER"))


def available() -> tuple[str, ...]:
    """Feature names that exist in the current context."""
    return CONTAINER_FEATURES if in_container() or os.environ.get("ARENA_HOST_HELPER") else HOST_FEATURES


def load(name: str) -> ModuleType | None:
    """Return the feature's python module (COMMANDS + DESCRIPTION), or None if no such feature."""
    if name not in available():
        return None
    try:
        return importlib.import_module(f"arena_cli.features.{name}")
    except ImportError:
        return None


def assets_dir(name: str) -> str:
    """The feature's asset directory under _meta/docker/features."""
    return os.path.join(_env("ARENA_DIR"), "_meta", "docker", "features", name)


def compose(args: list[str], env: dict[str, str] | None = None) -> int:
    """Run the arena_docker_compose bash function exported by _meta/docker/lib."""
    return subprocess.run(["bash", "-c", 'arena_docker_compose "$@"', "arena_docker_compose", *args], env=env, check=False).returncode


def build(services: list[str]) -> int:
    """Build compose services, bypassing compose under podman."""
    return _lib("arena_compose_build", *services).returncode


def _lib(fn: str, *args: str, capture: bool = False, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run a bash function exported by _meta/docker/lib."""
    return subprocess.run(["bash", "-c", f'{fn} "$@"', fn, *args], capture_output=capture, text=True, check=False, env=env)


def engine(args: list[str]) -> int:
    """Run the engine cli through arena_docker."""
    return _lib("arena_docker", *args).returncode


def engine_output(args: list[str]) -> str | None:
    """Like engine, but return stdout, None on failure."""
    p = _lib("arena_docker", *args, capture=True)
    return None if p.returncode else p.stdout


def engine_log(container: str, since: str = "") -> list[tuple[str, str]]:
    """The time and text of every whole line a container printed, from the time `since` on, that one included."""
    command = ["bash", "-c", 'arena_docker logs --timestamps "$@"', "arena_docker", *(["--since", since] if since else []), container]
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    return [(line.partition(" ")[0], line.partition(" ")[2]) for line in done.stdout.decode("utf-8", "replace").split("\n")[:-1]]


def containers(service: str, all_states: bool = False) -> list[str]:
    """Container ids of a compose service, running only unless all_states."""
    flags = ["-a"] if all_states else []
    return _lib("arena_containers", *flags, service, capture=True).stdout.split()


def own_containers() -> list[str]:
    """Ids of the containers this tree's compose started, named <project>-<service>-<n>."""
    rows = _lib("arena_project_containers", capture=True).stdout.splitlines()
    return [row.split()[0] for row in rows if row.endswith(" own")]


def wait_healthy(*services: str, env: dict[str, str] | None = None) -> int:
    """Block until each service is healthy or running without a healthcheck, 1 once one exits."""
    return _lib("arena_container_wait", *services, env=env).returncode


def remove(service: str) -> int:
    """Force-remove every container of a service."""
    return _lib("arena_container_rm", service).returncode


def source_verb(emit: Callable[[], str]) -> Verb:
    """Hidden verb printing shell init code, eval'd at `source arena` time."""

    def run(argv: list[str]) -> None:
        """Print shell init code for `source arena`."""
        if argv:
            raise CLIError("unexpected arguments")
        text = emit()
        if text:
            print(text)

    return make_verb("source", run, hidden=True)


def default_install(name: str, update: Callable[[], int]) -> int:
    """Pull repos, register, run update, rolling back the registration on failure or interrupt. One that was killed goes on."""
    if _reg_done(name):
        print(f"{name} is already installed.")
        return 0
    _reg_begin(name)
    done = False
    try:
        _reg_pull(name)
        _reg_add(name)
        done = update() == 0
    finally:
        if done:
            _reg_finish(name)
        else:
            _reg_remove(name)
    if done:
        print(f"Installed {name} successfully.")
        return 0
    print(f"Install of {name} failed during update.", file=sys.stderr)
    return 1


def lifecycle_verbs(
    name: str,
    update_fn: Callable[[], int],
    deinit: str | None = None,
    also: Callable[[], int] | None = None,
    required_by: tuple[str, ...] = (),
) -> list[Verb]:
    """Shared install/update/uninstall verbs for simple features, `also` installs what the feature needs beside it on install and update, `required_by` names the features that keep it from being uninstalled."""

    @_reg_lock(name)
    def install(argv: list[str]) -> None:
        """Install the feature (pull repos, register, run its update)."""
        if argv:
            raise CLIError("unexpected arguments")
        rc = default_install(name, update_fn)
        sys.exit(also() if rc == 0 and also is not None else rc)

    @_reg_lock(name)
    def update(argv: list[str]) -> None:
        """Update the feature to the latest state."""
        if argv:
            raise CLIError("unexpected arguments")
        _reg_require(name)
        rc = update_fn()
        if rc == 0:
            _reg_finish(name)
        sys.exit(also() or rc if rc in (0, UNBUILT) and also is not None else rc)

    @_reg_lock(name)
    def uninstall(argv: list[str]) -> None:
        """Uninstall and unregister the feature."""
        if argv:
            raise CLIError("unexpected arguments")
        needed = [n for n in required_by if _reg_has(n)]
        if needed:
            raise CLIError(f"{name} is needed by {' and '.join(needed)} and stays installed, first run " + " and ".join(f"'arena feature {n} uninstall'" for n in needed))
        _reg_begin(name)
        if deinit is not None:
            subprocess.run(["git", "submodule", "deinit", "-f", deinit], cwd=_env("ARENA_DIR"), check=False)
        _reg_remove(name)

    return [make_verb("install", install), make_verb("update", update), make_verb("uninstall", uninstall)]
