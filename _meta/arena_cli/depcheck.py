"""Whether the tree's ROS system dependencies and python requirements are installed, each failure naming the command that fixes it."""

import json
import os
import re
import subprocess
from pathlib import Path

from arena_cli.common import CLIError, _env

ROSDEP_SKIP_KEYS = "libignition-gazebo6-dev gazebo_dev gazebo_ros gazebo_plugins gazebo_ros2_control flir_ptu_description interactive_marker_twist_server arena_mujoco_msgs arena_swerve_controller cohan_msgs isaacsim_msgs jackal_description libqt5xml5 libqt5xml5-dev gz-cmake gz-common gz-fuel_tools gz-gui gz-math gz-msgs gz-physics gz-plugin gz-sensors gz-tools2 gz-transport gz-utils libogre-next-2.3-dev sdformat"
SHOWN = 8
LOG_TAIL = 5
SATISFIED = "All system dependencies have been satisfied"
UNINITIALIZED = ("not been initialized", "rosdep update")
FASTDDS_FLOOR = "3.6.3"

Health = tuple[bool, str]


def skip_keys() -> str:
    """The rosdep keys the workspace never installs, unless ROSDEP_EXCLUDES names them."""
    return os.environ.get("ROSDEP_EXCLUDES", ROSDEP_SKIP_KEYS)


def rosdep_argv(verb: str, *extra: str) -> list[str]:
    """rosdep `verb` over every package under src, with the keys the workspace never installs skipped."""
    return ["rosdep", verb, "--ignore-src", "--rosdistro", _env("ARENA_ROS_DISTRO"), "--from-paths", "src", "--skip-keys", skip_keys(), *extra]


def rosdep_missing(ws_dir: Path) -> list[str]:
    """The system packages the tree's rosdep keys resolve to that are not installed, as `<installer> <package>`."""
    try:
        proc = subprocess.run(rosdep_argv("check"), cwd=ws_dir, capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False)
    except FileNotFoundError as exc:
        raise CLIError("rosdep is not installed here") from exc
    missing = [" ".join(line.split("\t")) for line in proc.stdout.splitlines() if "\t" in line]
    if not missing and SATISFIED not in proc.stdout:
        reason = tail(proc)
        fix = f", run 'rosdep update --rosdistro {_env('ARENA_ROS_DISTRO')}'" if any(mark in proc.stderr + proc.stdout for mark in UNINITIALIZED) else ""
        raise CLIError(f"rosdep check failed ({reason}){fix}")
    return missing


def dpkg_packages() -> set[str]:
    """The installed system packages, empty where dpkg is missing."""
    try:
        proc = subprocess.run(["dpkg-query", "-W", "-f", "${db:Status-Abbrev}${binary:Package}\\n"], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False)
    except FileNotFoundError:
        return set()
    return {line[3:] for line in proc.stdout.splitlines() if line.startswith("ii ")}


def fastdds_package(distro: str) -> str:
    return f"ros-{distro}-fastdds"


def installed_version(package: str) -> str | None:
    """Upstream version of an installed system package, None when it is not installed or dpkg is missing."""
    try:
        proc = subprocess.run(["dpkg-query", "-W", "-f", "${db:Status-Abbrev}${Version}", package], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False)
    except FileNotFoundError:
        return None
    if not proc.stdout.startswith("ii "):
        return None
    return re.sub(r"-[^-]*$", "", proc.stdout[3:].strip().split(":", 1)[-1])


def release(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version))


def fastdds_upgrade_argv(distro: str) -> list[str]:
    return ["sudo", "apt-get", "install", "-y", "--only-upgrade", fastdds_package(distro)]


def fastdds_below_floor(version: str | None) -> str:
    """How the installed Fast DDS falls short of the release Arena needs, empty without Fast DDS."""
    if version is None or release(version) >= release(FASTDDS_FLOOR):
        return ""
    return f"Fast DDS {version} is older than {FASTDDS_FLOOR}"


def fastdds(distro: str) -> Health:
    short = fastdds_below_floor(installed_version(fastdds_package(distro)))
    return (False, f"{short}, run 'arena update', {persist_hint()}") if short else (True, "ok")


def fastdds_image(distro: str) -> str:
    """Why the dev image build must fail over its Fast DDS, empty when it need not."""
    package = fastdds_package(distro)
    version = installed_version(package)
    if version is None:
        return f"{package} is not installed, the image needs Fast DDS {FASTDDS_FLOOR} or newer"
    short = fastdds_below_floor(version)
    return f"{short}, the image needs {package} {FASTDDS_FLOOR} or newer, rebuild without the layer cache" if short else ""


def shown(items: list[str]) -> str:
    more = f" and {len(items) - SHOWN} more" if len(items) > SHOWN else ""
    return ", ".join(items[:SHOWN]) + more


def persist_hint() -> str:
    """How system packages installed into this container outlive it."""
    if fork := os.environ.get("ARENA_FORK"):
        return f"fork {fork} keeps them until 'arena fork down {fork}'"
    return "then 'arena feature docker commit' to keep them in the image"


def rosdep(ws_dir: Path) -> Health:
    try:
        missing = rosdep_missing(ws_dir)
    except CLIError as exc:
        return False, str(exc)
    if not missing:
        return True, "ok"
    return False, f"{len(missing)} system package(s) missing: {shown(missing)}, run 'arena deps', {persist_hint()}"


def uv_sync_argv(arena_dir: Path, *extra: str) -> list[str]:
    """uv sync of the composed workspace into the active venv, leaving packages it does not lock in place."""
    return ["uv", "sync", "--inexact", "--all-packages", "--active", "--project", str(arena_dir / ".uv-workspace"), *extra]


def venv_report(arena_dir: Path, venv_dir: Path) -> dict[str, list[str]]:
    """uv_workspace.py venv run by the venv's interpreter: unmet requirements and requirements declared outside the uv workspace."""
    proc = subprocess.run(
        [str(venv_dir / "bin" / "python3"), str(arena_dir / "_meta" / "tools" / "uv_workspace.py"), "venv"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise CLIError(f"the venv check failed ({tail(proc)})") from exc


def lock_drift(arena_dir: Path, venv_dir: Path) -> list[str]:
    """The changes `uv sync` would make to the venv to match the composed lock, as uv's - and + lines."""
    if not (arena_dir / ".uv-workspace" / "uv.lock").is_file():
        raise CLIError("no composed lock in .uv-workspace, run 'arena update'")
    try:
        proc = subprocess.run(
            uv_sync_argv(arena_dir, "--check", "--frozen"),
            env={**os.environ, "VIRTUAL_ENV": str(venv_dir)},
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except FileNotFoundError as exc:
        raise CLIError("uv is not installed here") from exc
    changes = [line.strip() for line in (proc.stdout + proc.stderr).splitlines() if line.startswith((" - ", " + "))]
    if proc.returncode and not changes:
        raise CLIError(f"uv sync --check failed ({tail(proc)})")
    return changes


def tail(proc: subprocess.CompletedProcess[str]) -> str:
    return " | ".join((proc.stderr or proc.stdout).strip().splitlines()[-LOG_TAIL:])


def python(arena_dir: Path, venv_dir: Path) -> Health:
    try:
        report = venv_report(arena_dir, venv_dir)
        drift = lock_drift(arena_dir, venv_dir)
    except CLIError as exc:
        return False, str(exc)
    problems = []
    if unmet := report["unmet"]:
        problems.append(f"{len(unmet)} requirement(s) not met: {shown(unmet)}, run 'arena update'")
    if outside := report["outside"]:
        problems.append(f"{len(outside)} requirement(s) declared outside the uv workspace and not met: {shown(outside)}, move them into [project].dependencies of the package's pyproject.toml, then run 'arena update'")
    if drift:
        problems.append(f"the venv differs from the composed lock: {shown(drift)}, run 'arena update'")
    return (False, "; ".join(problems)) if problems else (True, "ok")
