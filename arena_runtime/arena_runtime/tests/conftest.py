from __future__ import annotations

import configparser
import fcntl
import functools
import importlib.util
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

_ROS_SKIP_REASON = "ROS2 not discoverable, source install/setup.bash to enable"

_ROBOTS_REPO = Path(__file__).resolve().parents[3] / "arena_robots"


def _pick_numba_threads() -> None:
    """OpenMP on one cpu, where numba's TBB pool never exits after a fork or a start off the main thread."""
    if len(os.sched_getaffinity(0)) == 1:
        os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")


def pytest_configure(config: pytest.Config) -> None:
    _pick_numba_threads()
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is None and config.getoption("numprocesses", None) and "ARENA_TEST_DOMAIN_BASE" not in os.environ:
        raise pytest.UsageError("pytest -n needs ARENA_TEST_DOMAIN_BASE, the first of n free ROS domains: worker n runs on base + n")
    if worker is not None:
        from arena_bringup.defaults import gz_discovery_env

        domain = int(os.environ["ARENA_TEST_DOMAIN_BASE"]) + int(worker.removeprefix("gw"))
        os.environ.update(ROS_DOMAIN_ID=str(domain), GZ_PARTITION=f"arena-{domain}", **gz_discovery_env(domain))
    if importlib.util.find_spec("arena_simulation_setup") is not None:
        from arena_simulation_setup.testing import install_fake_assets

        install_fake_assets()


@pytest.fixture(scope="session")
def point_table(tmp_path_factory: pytest.TempPathFactory) -> None:
    from arena_runtime.humans.pointing.generator import DEFAULT_TEMPLATE
    from arena_runtime.humans.pointing.table import bake
    from arena_simulation_setup.tree import DynamicPaths

    if os.environ.get("PYTEST_XDIST_WORKER") is None:
        bake(az_step=30.0, el_step=15.0, el_max=75.0, workers=4)
        return
    shared = tmp_path_factory.getbasetemp().parent / "point_table"
    with open(shared.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if shared.is_dir():
            shutil.copytree(shared, DynamicPaths.ARENA.path / "Common" / "Animation" / DEFAULT_TEMPLATE, dirs_exist_ok=True)
        else:
            shutil.copytree(Path(bake(az_step=30.0, el_step=15.0, el_max=75.0, workers=4)).parent, shared)


@pytest.fixture(autouse=True)
def _placed_parts_installed(request: pytest.FixtureRequest) -> None:
    if "model" in request.fixturenames and isinstance(model := request.getfixturevalue("model"), str) and (parts := _placed_arms_and_grippers(model)):
        request.getfixturevalue("require_installed")(*parts)


@pytest.fixture(autouse=True)
def _baked_point_table(request: pytest.FixtureRequest) -> None:
    if any("point_at_template" in marker.args for marker in request.node.iter_markers("clips")):
        request.getfixturevalue("point_table")


@functools.cache
def _clip_error(name: str) -> str | None:
    try:
        from arena_simulation_setup.tree.assets.Animation import AnimationIdentifier

        _ = AnimationIdentifier.parse(name).resolve_sync().clip
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
    return None


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Clips are assets (bucket or local asset dirs), not repo files: skip tests whose clips cannot be resolved."""
    for marker in item.iter_markers("clips"):
        missing = {name: err for name in marker.args if (err := _clip_error(name)) is not None}
        if missing:
            pytest.skip(f"animation clips unavailable ({', '.join(missing)}), try `arena asset pull animation <name>`: {next(iter(missing.values()))}")


def _ros_available() -> bool:
    try:
        import rclpy  # noqa: F401
    except ImportError:
        return False
    return True


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _ros_available():
        return
    skip = pytest.mark.skip(reason=_ROS_SKIP_REASON)
    for item in items:
        path = str(item.path)
        if "/tests/ros/" in path or "/tests/integration/" in path:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def rclpy_context():
    try:
        import rclpy
        import rclpy.node
    except ImportError:
        yield None
        return
    if rclpy.ok():
        yield rclpy
        return
    rclpy.init()
    node = rclpy.node.Node("pytest_host")
    try:
        yield rclpy
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _submodules() -> dict[str, list[Path]]:
    cfg = configparser.ConfigParser()
    cfg.read(_ROBOTS_REPO / ".gitmodules")
    out: dict[str, list[Path]] = {}
    for section in cfg.sections():
        path = cfg[section]["path"]
        names = cfg[section].get("robot", "").split() + cfg[section].get("component", "").split()
        if not names and path.startswith("arena_robots/robots/"):
            names = [path.split("/")[2]]
        for name in names:
            out.setdefault(name, []).append(_ROBOTS_REPO / path)
    return out


@pytest.fixture(scope="session")
def require_installed() -> Callable[..., None]:
    """Skips the test unless every submodule tagged for each robot or component is checked out."""
    submodules = _submodules()

    def require(*names: str) -> None:
        for name in names:
            if any(not path.is_dir() or not any(path.iterdir()) for path in submodules.get(name, [])):
                pytest.skip(f"{name} is not installed, run `arena feature robots add {name}`")

    return require


@pytest.fixture()
def requires_hearing() -> None:
    if importlib.util.find_spec("arena_hearing") is None:
        pytest.skip("arena_hearing not installed: arena feature hearing install")


@pytest.fixture()
def fake_task_layer(monkeypatch: pytest.MonkeyPatch) -> object:
    import importlib.metadata
    from types import SimpleNamespace

    from arena_runtime.env.task_layer import DEFAULT_TASK_LAYER, TASK_LAYER_GROUP
    from arena_runtime.testing.env_host import FakeTaskLayer

    fake = FakeTaskLayer()
    real = importlib.metadata.entry_points

    def entry_points(**kwargs: object) -> object:
        if kwargs.get("group") == TASK_LAYER_GROUP:
            return [SimpleNamespace(name=DEFAULT_TASK_LAYER, load=lambda: fake)]
        return real(**kwargs)

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)
    return fake


@pytest.fixture()
def requires_auditory() -> None:
    if importlib.util.find_spec("arena_auditory") is None:
        pytest.skip("arena_auditory not installed: arena feature auditory install")


@functools.cache
def _placed_arms_and_grippers(model: str) -> tuple[str, ...]:
    """Arm and gripper components the default assembly of a shipped robot places, whose vendor descriptions its URDF renders."""
    from arena_robots.Robot import RobotView

    robot_dir = _ROBOTS_REPO / "arena_robots" / "robots" / model
    if not robot_dir.is_dir():
        return ()
    spec = RobotView(robot_dir).assembly
    if spec is None:
        return ()
    return tuple(f"{kind}/{part.variant}" for kind, parts in spec.defaults.items() if kind in ("arm", "gripper") for part in parts)
