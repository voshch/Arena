"""gazebo feature: ros_gz and OpenUSD tooling."""

import os

from arena_cli import common, features
from arena_cli.common import Verb, make_verb
from arena_cli.complete import LaunchArgs
from arena_cli.features import _install_virtualgl, lifecycle_verbs, mujoco, source_verb

NAME = "gazebo"

DESCRIPTION = "Gazebo simulator (ros_gz + OpenUSD tooling, gz-sim overlay with per-bone actor control, gz-rendering overlay that survives camera removal)."

_FORMATS_SOURCE = 'case "$ARENA_MODELS_FORMATS" in *sdf*) ;; *) export ARENA_MODELS_FORMATS="${ARENA_MODELS_FORMATS},sdf" ;; esac'

_HOST_SOURCE = 'export USD_PATH="$ARENA_WS_DIR/tools/OpenUSD/install"\nexport PATH="$USD_PATH/bin:$PATH"\nexport LD_LIBRARY_PATH="$USD_PATH/lib:$LD_LIBRARY_PATH"\nexport CMAKE_PREFIX_PATH="$USD_PATH:$CMAKE_PREFIX_PATH"\n' + _FORMATS_SOURCE


def _ogre_next_pkgconfig() -> str:
    """OGRE-Next's pkg-config directory."""
    return os.path.join("/opt/ros", common._env("ARENA_ROS_DISTRO"), "opt", "gz_ogre_next_vendor", "lib", "pkgconfig")


def _container_source() -> str:
    ogre_next = _ogre_next_pkgconfig()
    return _FORMATS_SOURCE + f'\ncase ":$PKG_CONFIG_PATH:" in *:{ogre_next}:*) ;; *) export PKG_CONFIG_PATH="{ogre_next}${{PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}}" ;; esac'


def _shell_source() -> str:
    return _container_source() if features.in_container() else _HOST_SOURCE


def _source_env() -> dict[str, str]:
    """Env overlay for the build subprocess, without mutating os.environ."""
    env = dict(os.environ)
    usd_path = os.path.join(common._env("ARENA_WS_DIR"), "tools", "OpenUSD", "install")
    env["USD_PATH"] = usd_path
    env["PATH"] = usd_path + "/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = usd_path + "/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["CMAKE_PREFIX_PATH"] = usd_path + ":" + env.get("CMAKE_PREFIX_PATH", "")
    formats = env.get("ARENA_MODELS_FORMATS", "")
    if "sdf" not in formats:
        env["ARENA_MODELS_FORMATS"] = f"{formats},sdf"
    return env


_GZ_SIM_SOURCE = os.path.join("src", "tools", "gz-sim")
_GZ_RENDERING_SOURCE = os.path.join("src", "tools", "gz-rendering")
_GZ_PLUGINS_SOURCE = os.path.join("src", "gazebo", "arena_gz_plugins")


def _build_gz_rendering() -> int:
    """Build the gz-rendering overlay from src/tools/gz-rendering, pulled through gazebo.repos."""
    import sys

    if not os.path.isdir(os.path.join(common._env("ARENA_WS_DIR"), _GZ_RENDERING_SOURCE)):
        print(f"gz-rendering source missing at {_GZ_RENDERING_SOURCE}, `arena feature gazebo install` pulls it", file=sys.stderr)
        return 1
    return common._resourced(f'PKG_CONFIG_PATH="{_ogre_next_pkgconfig()}${{PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}}" BASE_PATHS={_GZ_RENDERING_SOURCE} arena build --cmake-args -DBUILD_TESTING=OFF')


def _build_gz_sim() -> int:
    """Build the gz-sim overlay from src/tools/gz-sim, pulled through gazebo.repos."""
    import sys

    if not os.path.isdir(os.path.join(common._env("ARENA_WS_DIR"), _GZ_SIM_SOURCE)):
        print(f"gz-sim source missing at {_GZ_SIM_SOURCE}, `arena feature gazebo install` pulls it", file=sys.stderr)
        return 1
    return common._resourced(f"SKIP_OLD=$([ build/gz-sim/colcon_build.rc -nt build/gz-rendering/colcon_build.rc ] && echo 1 || echo 0) BASE_PATHS={_GZ_SIM_SOURCE} arena build --cmake-args -DBUILD_TESTING=OFF -DSKIP_PYBIND11=ON")


def _rebuild_plugins() -> int:
    """Build arena_gz_plugins, anew when an overlay was built after it was configured."""
    configured = "find build/arena_gz_plugins/CMakeFiles -name CMakeCXXCompiler.cmake -newer build/gz-sim/colcon_build.rc -newer build/gz-rendering/colcon_build.rc 2>/dev/null"
    return common._resourced(f'if [ -n "$({configured})" ]; then BASE_PATHS=src/gazebo arena build; else arena rebuild arena_gz_plugins; fi')


def _install_system_packages() -> int:
    """Install the system packages the sources this feature builds declare, Xvfb for headless launches among them."""
    import subprocess

    ws_dir = common._env("ARENA_WS_DIR")
    sources = [source for source in (_GZ_RENDERING_SOURCE, _GZ_SIM_SOURCE, _GZ_PLUGINS_SOURCE) if os.path.isdir(os.path.join(ws_dir, source))]
    if not sources:
        return 0
    rc = subprocess.run(["sudo", "apt-get", "update"], check=False).returncode
    if rc:
        return rc
    return subprocess.run(["rosdep", "install", "--ignore-src", "-r", "-y", "--rosdistro", common._env("ARENA_ROS_DISTRO"), "--from-paths", *sources], cwd=ws_dir, check=False).returncode


def _fetch() -> int:
    """Install VirtualGL and in the container the overlays' system packages, some of which the workspace's own rosdep run skips."""
    return _install_virtualgl() or (_install_system_packages() if features.in_container() else 0)


def _prepare() -> int:
    """Build the gz-rendering and gz-sim overlays in the container, install ros_gz and build OpenUSD and gz-usd on the host."""
    return _build_gz_rendering() or _build_gz_sim() if features.in_container() else _install_on_host()


def _finish() -> int:
    """Build the gazebo plugins against what _prepare built."""
    return _rebuild_plugins() if features.in_container() else common._cli("build", env={**_source_env(), "BASE_PATHS": "src/gazebo"})


def _update() -> int:
    """Install VirtualGL, the overlays' system packages and the gz-rendering and gz-sim overlays in the container, ros_gz and OpenUSD on the host."""
    return _fetch() or _prepare() or _finish()


def _install_on_host() -> int:
    import subprocess

    env = _source_env()
    ws_dir = common._env("ARENA_WS_DIR")

    rc = subprocess.run(["sudo", "apt-get", "update"], cwd=ws_dir, env=env, check=False).returncode
    if rc:
        return rc

    distro = common._env("ARENA_ROS_DISTRO")
    rc = subprocess.run(
        [
            "sudo",
            "apt-get",
            "install",
            "-y",
            f"ros-{distro}-ros-gz-sim",
            f"ros-{distro}-ros-gz-bridge",
            f"ros-{distro}-ros-gz-image",
        ],
        cwd=ws_dir,
        env=env,
        check=False,
    ).returncode
    if rc:
        return rc

    print(f"Gazebo {env.get('GAZEBO_VERSION', '')}, ros_gz, sdformat_urdf installed successfully!")

    tools_dir = os.path.join(ws_dir, "tools")
    if not os.path.isdir(os.path.join(tools_dir, "OpenUSD")):
        print("Installing OpenUSD")
        os.makedirs(tools_dir, exist_ok=True)
        rc = subprocess.run(
            ["git", "clone", "--depth", "1", "-b", "v24.08", "https://github.com/PixarAnimationStudios/OpenUSD.git"],
            cwd=tools_dir,
            env=env,
            check=False,
        ).returncode
        if rc:
            return rc
        rc = subprocess.run(
            ["sudo", "apt-get", "install", "-y", "libpyside2-dev", "python3-opengl", "cmake", "libglu1-mesa-dev", "freeglut3-dev", "mesa-common-dev"],
            cwd=tools_dir,
            env=env,
            check=False,
        ).returncode
        if rc:
            return rc
        usd_src_dir = os.path.join(tools_dir, "OpenUSD")
        rc = subprocess.run(
            [
                "python3",
                "build_scripts/build_usd.py",
                "--build-variant",
                "release",
                "--no-tests",
                "--no-examples",
                "--no-imaging",
                "--onetbb",
                "--no-tutorials",
                "--no-docs",
                "--no-python",
                env["USD_PATH"],
            ],
            cwd=usd_src_dir,
            env=env,
            check=False,
        ).returncode
        if rc:
            return rc

    src_tools_dir = os.path.join(ws_dir, "src", "tools")
    if not os.path.isdir(os.path.join(src_tools_dir, "gz-usd")):
        print("Installing gz-usd")
        rc = subprocess.run(
            ["sudo", "apt-get", "install", "-y", "libgz-cmake4-dev", "libsdformat15-dev", "libgz-common6-dev"],
            cwd=ws_dir,
            env=env,
            check=False,
        ).returncode
        if rc:
            return rc
        os.makedirs(src_tools_dir, exist_ok=True)
        rc = subprocess.run(
            ["git", "clone", "-b", "main", "https://github.com/gazebosim/gz-usd"],
            cwd=src_tools_dir,
            env=env,
            check=False,
        ).returncode
        if rc:
            return rc
        rc = common._cli("build", env={**env, "BASE_PATHS": "src/tools/gz-usd"})
        if rc:
            return rc
        print("Successfully installed gz-usd")

    return 0


def launch(argv: list[str]) -> None:
    """Launch gazebo."""
    common._reg_require(NAME)
    common._exec_launch("ros2", "launch", "arena_bringup", "gazebo.launch.py", *argv)


def health() -> features.Health:
    return features.fetched(NAME)


STEPS = features.Steps(_fetch, _prepare, _finish, requires=("mujoco",))

COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        *lifecycle_verbs(NAME, _update, also=mujoco.install),
        make_verb("launch", launch, passthrough=True, complete=LaunchArgs("arena_bringup", "gazebo.launch.py")),
        source_verb(_shell_source),
    ]
}
