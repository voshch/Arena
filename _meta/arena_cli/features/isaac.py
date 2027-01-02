"""isaac feature: NVIDIA Isaac Sim."""

import os
import sys
from collections.abc import Mapping
from pathlib import Path

from arena_cli import common, features, launch_tmp
from arena_cli.common import CLIError, Verb, make_verb
from arena_cli.complete import LaunchArgs
from arena_cli.features import lifecycle_verbs, mujoco, source_verb

NAME = "isaac"
ISAAC_VERSION = "4.2.0"

DESCRIPTION = "NVIDIA Isaac Sim simulator."

BRIDGE_PACKAGES = ("isaacsim_msgs", "arena_people_msgs", "arena_runtime_msgs", "viewport_control_msgs")
BRIDGE_DIR = ".isaac_bridge"
BRIDGE_PYTHON = "3.12"
BRIDGE_BUILD_MODULES = ("catkin_pkg", "empy<4", "lark", "numpy", "pyyaml", "setuptools")
BRIDGE_BUILD_IMPORTS = ("catkin_pkg", "em", "lark", "numpy", "yaml", "setuptools")

_FORMATS_SOURCE = 'case "$ARENA_MODELS_FORMATS" in *usd*) ;; *) export ARENA_MODELS_FORMATS="${ARENA_MODELS_FORMATS},usdz,usd,usda,usdc" ;; esac'

_HOST_SOURCE = f'if [ -z ${{ISAAC_PATH+x}} ] ; then\n    . "$HOME/isaacsim-{ISAAC_VERSION}/setup.sh"\nfi\n{_FORMATS_SOURCE}'

_SETUP_SH = f"""#!/bin/sh
MY_DIR="$HOME/isaacsim-{ISAAC_VERSION}"
export CARB_APP_PATH="$MY_DIR/kit"
export EXP_PATH="$MY_DIR/apps"
if [ -f "$MY_DIR/setup_python_env.sh" ] ; then
    . "$MY_DIR/setup_python_env.sh"
fi
export ISAAC_PATH="$MY_DIR"
"""


def _shell_source() -> str:
    return _FORMATS_SOURCE if features.in_container() else _HOST_SOURCE


def _unpack(archive: str, target: str) -> int:
    """Unzip archive into a directory that gets the name target once it is complete."""
    import subprocess

    rc = subprocess.run(["unzip", "-o", archive, "-d", f"{target}.part"], check=False).returncode
    if rc == 0:
        os.rename(f"{target}.part", target)
    return rc


def _update_host() -> int:
    """Download Isaac Sim, install python deps, write config, init arena_isaac."""
    import shutil
    import subprocess

    rc = subprocess.run(["sudo", "apt", "install", "libfuse2"], check=False).returncode
    if rc:
        return rc

    install_dir = os.path.expanduser(f"~/isaacsim-{ISAAC_VERSION}")
    if not os.path.isdir(install_dir):
        url = f"https://download.isaacsim.omniverse.nvidia.com/isaac-sim-standalone%40{ISAAC_VERSION}-rc.18%2Brelease.16044.3b2ed111.gl.linux-x86_64.release.zip"
        rc = subprocess.run(["wget", "--content-disposition", url, "-O", "isaac-sim.zip"], check=False).returncode
        if rc:
            return rc
        rc = _unpack("isaac-sim.zip", install_dir)
        if rc:
            return rc
        os.remove("isaac-sim.zip")

    while shutil.which("nvidia-smi") is None:
        print("Warning: nvidia-smi command not found. Please install nvidia driver using")
        print("sudo apt-get install nvidia-open")
        input("Confirm installation by pressing [Enter]")
    print("Successfully detected NVIDIA driver installation")

    print("nvidia-driver was installed")

    rc = subprocess.run(["python", "-m", "pip", "install", "torch==2.4.0"], check=False).returncode
    if rc:
        return rc
    rc = subprocess.run(["python", "-m", "pip", "install", "--upgrade", "pip"], check=False).returncode
    if rc:
        return rc
    rc = subprocess.run(["python", "-m", "pip", "install", "typeguard"], check=False).returncode
    if rc:
        return rc

    virt = subprocess.run(["systemd-detect-virt"], capture_output=True, text=True, check=False).stdout.strip()
    if virt == "wsl":
        rc = subprocess.run(["python", "-m", "pip", "install", "git+https://github.com/cpbotha/xdg-open-wsl.git"], check=False).returncode
        if rc:
            return rc

    setup_file = os.path.expanduser(f"~/isaacsim-{ISAAC_VERSION}/setup.sh")
    with open(setup_file, "w") as f:
        f.write(_SETUP_SH)

    print("Completed Isaac Sim download")

    probe = subprocess.run(
        ["python3", "-c", 'import site, os; print(os.path.join(site.getsitepackages()[0], "omni", "EULA_ACCEPTED"))'],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode:
        return probe.returncode
    eula_target = probe.stdout.strip()
    if eula_target:
        os.makedirs(os.path.dirname(eula_target), exist_ok=True)
        try:
            with open(eula_target, "w") as f:
                f.write("yes\n")
        except OSError:
            print("failed to auto-accept EULA, continuing")

    rc = subprocess.run(["git", "submodule", "update", "--init", "arena_isaac"], cwd=common._env("ARENA_DIR"), check=False).returncode
    if rc:
        return rc

    return 0


def _fetch() -> int:
    """Pull arena_isaac."""
    import subprocess

    print(f"Updating {NAME}...")
    return subprocess.run(["git", "submodule", "update", "--init", "--rebase", "arena_isaac"], cwd=common._env("ARENA_DIR"), check=False).returncode


def _build_service() -> int:
    """Build the isaac compose service."""
    if fork := os.environ.get("ARENA_FORK"):
        os.environ["ARENA_ISAAC_TAG"] = f"{common._env('ARENA_IMAGE_TAG')}-{fork}"
        print(f"{NAME}: fork {fork} builds its own image arena_isaac:{os.environ['ARENA_ISAAC_TAG']}, arena_isaac:{common._env('ARENA_IMAGE_TAG')} stays as it is")
    return features.build(["isaac"]) or features.compose(["up", "-d", "--no-start", "isaac"])


def _update_container() -> int:
    """Pull arena_isaac and build the isaac compose service."""
    return _fetch() or _build_service()


def _install_mujoco_and_build() -> int:
    """Install MuJoCo, the default physics under sim:=isaac, then build the workspace with arena_isaac in it."""
    return mujoco.install() or common._resourced("arena build")


def _install_and_build_bridge() -> int:
    """Finish the install in the container: MuJoCo, the workspace build, then the bridge messages the first launch needs."""
    return _install_mujoco_and_build() or _build_bridge()


def launch_host(argv: list[str]) -> None:
    """Launch Isaac Sim."""
    common._reg_require(NAME)
    common._exec_launch("ros2", "launch", "arena_isaac", "run_isaacsim.launch.py", *argv)


def _python_version(python: str) -> str:
    """`major.minor` of an interpreter, empty when it does not run."""
    import subprocess

    return subprocess.run([python, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], capture_output=True, text=True, check=False).stdout.strip()


def _bridge_python(build_base: str) -> tuple[str, dict[str, str]]:
    """Interpreter of Isaac's Python version and the environment its message build runs in: the workspace's own when it has that version and the generators' modules, else one uv keeps in the bridge build base with those modules beside it and without the venv's packages."""
    import subprocess

    from arena_cli import build

    python = build.build_python()
    if python and _python_version(python) == BRIDGE_PYTHON and not subprocess.run([python, "-c", f"import {', '.join(BRIDGE_BUILD_IMPORTS)}"], capture_output=True, check=False).returncode:
        return python, dict(os.environ)
    base = os.path.join(build_base, BRIDGE_DIR)
    uv_env = {**os.environ, "UV_PYTHON_INSTALL_DIR": os.path.join(base, "python"), "UV_PYTHON_PREFERENCE": "only-managed"}
    installed = subprocess.run(["uv", "python", "install", BRIDGE_PYTHON], env=uv_env, capture_output=True, text=True, check=False)
    python = subprocess.run(["uv", "python", "find", BRIDGE_PYTHON], env=uv_env, capture_output=True, text=True, check=False).stdout.strip()
    if not python:
        raise CLIError(f"isaac bridge: no Python {BRIDGE_PYTHON} to build the bridge messages for, `uv python install {BRIDGE_PYTHON}` said: {installed.stderr.strip()}")
    modules = os.path.join(base, "python-modules")
    done = subprocess.run(["uv", "pip", "install", "--quiet", "--python", python, "--target", modules, *BRIDGE_BUILD_MODULES], env=uv_env, capture_output=True, text=True, check=False)
    if done.returncode:
        raise CLIError(f"isaac bridge: installing the message generators' modules for Python {BRIDGE_PYTHON} failed: {done.stderr.strip()}")
    inherited = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and not Path(p).is_relative_to(sys.prefix)]
    return python, {**os.environ, "PYTHONPATH": os.pathsep.join([modules, *inherited])}


def _build_bridge() -> int:
    """Build the bridge message packages for Isaac's Python without symlinks into `install/.isaac_bridge`, which the isaac container mounts."""
    import subprocess

    from arena_cli import build

    ws = build.workspace()
    python, env = _bridge_python(ws.build_base)
    print(f"isaac bridge: building {', '.join(BRIDGE_PACKAGES)} for Python {BRIDGE_PYTHON} into {ws.install_base}/{BRIDGE_DIR}", flush=True)
    done = subprocess.run(
        [
            "colcon",
            "build",
            "--base-paths",
            *ws.base_paths,
            "--packages-select",
            *BRIDGE_PACKAGES,
            "--build-base",
            os.path.join(ws.build_base, BRIDGE_DIR),
            "--install-base",
            os.path.join(ws.install_base, BRIDGE_DIR),
            "--cmake-args",
            f"-DPython3_EXECUTABLE={python}",
        ],
        cwd=common._env("ARENA_WS_DIR"),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        print(done.stdout + done.stderr, file=sys.stderr)
        print("isaac bridge: building the bridge messages failed, Isaac Sim is not started", file=sys.stderr)
    return done.returncode


def _arena_ros_versions() -> str:
    """This container's rclpy, rcl and Fast DDS versions as the JSON the isaac side compares against."""
    import subprocess

    done = subprocess.run([sys.executable, "-m", "arena_isaac.bridge_check", "versions"], capture_output=True, text=True, check=False)
    if done.returncode:
        raise CLIError(f"reading the arena ROS versions failed: {done.stderr.strip()}")
    return done.stdout.strip()


RMW_ENV = ("RMW_IMPLEMENTATION", "FASTDDS_DEFAULT_PROFILES_FILE", "CYCLONEDDS_URI", "ROS_AUTOMATIC_DISCOVERY_RANGE")


def rmw_env_args(environ: Mapping[str, str]) -> list[str]:
    """`compose exec` flags that carry the caller's ROS middleware settings into the isaac container."""
    return [f"--env={key}={environ[key]}" for key in RMW_ENV if key in environ]


def _lost_network() -> bool:
    """Whether the isaac container is on another network than the arena container, podman records `host` for one that joined a container on the host's network."""
    owner, own = features.containers("arena"), features.containers("isaac", all_states=True)
    if not owner or not own:
        return False
    network, joined = ((features.engine_output(["inspect", "--format", "{{.HostConfig.NetworkMode}}", id_]) or "").strip() for id_ in (owner[0], own[0]))
    if joined.startswith("container:"):
        return not joined.removeprefix("container:").startswith(owner[0])
    return joined == "host" != network


def launch_container(argv: list[str]) -> None:
    """Launch Isaac Sim in its container, on bridge messages built from this workspace."""
    import signal

    common._reg_require(NAME)
    rc = _build_bridge()
    if rc:
        sys.exit(rc)
    versions = _arena_ros_versions()
    rc = features.compose(["up", "-d", *(["--force-recreate"] if _lost_network() else []), "isaac"])
    if rc:
        sys.exit(rc)
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
    launch_tmp.own()
    try:
        rc = features.compose(
            [
                "exec",
                "-T",
                *rmw_env_args(os.environ),
                f"--env=TMPDIR={os.environ['TMPDIR']}",
                "isaac",
                "bash",
                "-c",
                'exec 9< "$TMPDIR/.lock" && flock -s 9 && '
                f'source /opt/arena_ws/install/local_setup.bash && source /opt/arena_ws/install/{BRIDGE_DIR}/local_setup.bash && ARENA_ROS_VERSIONS="$1" python3 /opt/arena_ws/build/arena_isaac/arena_isaac/bridge_check.py check && python3 /opt/arena_ws/build/arena_isaac/arena_isaac/run_isaacsim.py "${{@:2}}"',
                "--",
                versions,
                *argv,
            ]
        )
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        features.compose(["stop", "--timeout", "1", "isaac"])
    sys.exit(rc)


def exec_(argv: list[str]) -> None:
    """Run a command inside the isaac container."""
    sys.exit(features.compose(["exec", "isaac", *argv]))


@common._reg_lock(NAME)
def uninstall_container(argv: list[str]) -> None:
    """Uninstall and unregister the feature."""
    import subprocess

    if argv:
        raise CLIError("unexpected arguments")
    common._reg_begin(NAME)
    features.compose(["stop", "isaac"])
    features.remove("isaac")
    subprocess.run(["git", "submodule", "deinit", "-f", "arena_isaac"], cwd=common._env("ARENA_DIR"), check=False)
    common._reg_remove(NAME)


def health() -> features.Health:
    return features.fetched(NAME, "arena_isaac")


if features.in_container():
    STEPS = features.Steps(_fetch, _build_service, _build_bridge, requires=("mujoco",))
    COMMANDS: dict[str, Verb] = {
        v.name: v
        for v in [
            *lifecycle_verbs(NAME, _update_container, also=_install_and_build_bridge),
            make_verb("uninstall", uninstall_container),
            make_verb("launch", launch_container, passthrough=True, complete=LaunchArgs("arena_isaac", "run_isaacsim.launch.py")),
            make_verb("exec", exec_, passthrough=True),
            source_verb(_shell_source),
        ]
    }
else:
    STEPS = features.Steps(_update_host, requires=("mujoco",))
    COMMANDS = {
        v.name: v
        for v in [
            *lifecycle_verbs(NAME, _update_host, deinit="arena_isaac", also=_install_mujoco_and_build),
            make_verb("launch", launch_host, passthrough=True, complete=LaunchArgs("arena_isaac", "run_isaacsim.launch.py")),
            source_verb(_shell_source),
        ]
    }
