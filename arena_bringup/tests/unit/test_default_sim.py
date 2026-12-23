"""Sim default resolution from installed features and the ARENA_SIM setting."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from arena_bringup.defaults import SIM_ORDER, available_sims, env_setting, installed_features, resolve_sim
from arena_bringup.constants import SimSimulator

DUMMY = SimSimulator.DUMMY.value
FIRST, SECOND, THIRD, LAST = (s.value for s in SIM_ORDER)


def test_nothing_installed_resolves_to_dummy():
    assert resolve_sim("", []) == DUMMY
    assert resolve_sim("auto", ["evaluation", "planners"]) == DUMMY


def test_auto_takes_the_installed_simulator_earliest_in_sim_order():
    assert resolve_sim("", [LAST, THIRD]) == THIRD
    assert resolve_sim("", [THIRD, SECOND, FIRST]) == FIRST
    assert resolve_sim("auto", [LAST, THIRD, SECOND]) == SECOND


def test_usable_setting_wins():
    assert resolve_sim(LAST, [FIRST, LAST]) == LAST
    assert resolve_sim(DUMMY, [FIRST]) == DUMMY


def test_unusable_setting_falls_back_to_auto():
    assert resolve_sim(FIRST, [THIRD]) == THIRD
    assert resolve_sim(SimSimulator.UNITY.value, []) == DUMMY


def test_simulators_outside_sim_order_are_never_picked():
    assert available_sims([SimSimulator.UNITY.value, SimSimulator.FLATLAND.value, LAST]) == [LAST]


def test_env_setting_takes_the_last_line(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"ARENA_NET=lan\nARENA_SIM={FIRST}\n  ARENA_SIM={THIRD} \nARENA_SIMX={SECOND}\n")
    assert env_setting(str(env), "ARENA_SIM") == THIRD
    assert env_setting(str(env), "ARENA_GPU") == ""
    assert env_setting(str(tmp_path / "missing"), "ARENA_SIM") == ""


def test_installed_features_skips_blank_lines(tmp_path):
    installed = tmp_path / ".installed"
    installed.write_text(f"{THIRD}\n\n{LAST}\n")
    assert installed_features(str(installed)) == [THIRD, LAST]
    assert installed_features(str(tmp_path / "missing")) == []


def _default_sim(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    package = str(Path(__file__).parents[2])
    full = {**os.environ, **env, "PYTHONPATH": os.pathsep.join([package, os.environ.get("PYTHONPATH", "")])}
    return subprocess.run([sys.executable, "-c", "from arena_bringup.defaults import default_sim; print(default_sim())"], env=full, capture_output=True, text=True, check=True)


def test_default_sim_reads_the_workspace_files(tmp_path):
    (tmp_path / ".installed").write_text(f"{LAST}\n{THIRD}\n")
    env = {"ARENA_WS_DIR": str(tmp_path), "ARENA_ENV_FILE": "", "INSTALLED": str(tmp_path / ".installed"), "ARENA_SIM": LAST}
    assert _default_sim(env).stdout.strip() == THIRD
    (tmp_path / ".env").write_text(f"ARENA_SIM={LAST}\n")
    assert _default_sim(env).stdout.strip() == LAST
    (tmp_path / "other.env").write_text(f"ARENA_SIM={DUMMY}\n")
    assert _default_sim({**env, "ARENA_ENV_FILE": str(tmp_path / "other.env")}).stdout.strip() == DUMMY


def test_default_sim_warns_about_an_uninstalled_setting(tmp_path):
    (tmp_path / ".installed").write_text(f"{LAST}\n")
    (tmp_path / ".env").write_text(f"ARENA_SIM={FIRST}\n")
    done = _default_sim({"ARENA_WS_DIR": str(tmp_path), "ARENA_ENV_FILE": "", "INSTALLED": str(tmp_path / ".installed")})
    assert done.stdout.strip() == LAST
    assert f"ARENA_SIM={FIRST} is not an installed simulator" in done.stderr


def _default_physics(installed: Path, sim: str) -> str:
    package = str(Path(__file__).parents[2])
    full = {**os.environ, "INSTALLED": str(installed), "PYTHONPATH": os.pathsep.join([package, os.environ.get("PYTHONPATH", "")])}
    script = f"from arena_bringup.defaults import default_physics; print(default_physics({sim!r}))"
    return subprocess.run([sys.executable, "-c", script], env=full, capture_output=True, text=True, check=True).stdout.strip()


def test_mujoco_runs_the_physics_of_isaac_and_gazebo(tmp_path):
    installed = tmp_path / ".installed"
    installed.write_text("isaac\ngazebo\nmujoco\nflatsim\n")
    assert {sim: _default_physics(installed, sim) for sim in ("isaac", "gazebo", "mujoco", "flatsim", "dummy")} == {
        "isaac": "mujoco",
        "gazebo": "mujoco",
        "mujoco": "mujoco",
        "flatsim": "flatsim",
        "dummy": "dummy",
    }


@pytest.mark.parametrize("sim", ["isaac", "gazebo"])
def test_a_simulator_runs_its_own_physics_without_mujoco(tmp_path, sim):
    installed = tmp_path / ".installed"
    installed.write_text("isaac\ngazebo\n")
    assert _default_physics(installed, sim) == sim
    assert _default_physics(tmp_path / "missing", sim) == sim


def _launch_available() -> bool:
    try:
        import launch.actions  # noqa: F401
    except ImportError:
        return False
    return True


_skip = pytest.mark.skipif(not _launch_available(), reason="sim.launch.py needs ROS launch (source ROS)")


def _require_split(installed: Path, configs: dict[str, str]) -> subprocess.CompletedProcess[str]:
    package = Path(__file__).parents[2]
    script = (
        "import importlib.util, launch\n"
        "from arena_bringup.defaults import default_physics\n"
        f"spec = importlib.util.spec_from_file_location('sim_launch', {str(package / 'launch/simulator/sim/sim.launch.py')!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "context = launch.LaunchContext()\n"
        f"context.launch_configurations.update({configs!r})\n"
        "configs = context.launch_configurations\n"
        "configs['sim.physics'] = configs['sim.physics'] or default_physics(configs['sim'])\n"
        "for entity in module.generate_launch_description().entities:\n"
        "    if isinstance(entity, launch.actions.OpaqueFunction):\n"
        "        entity.visit(context)\n"
    )
    full = {**os.environ, "INSTALLED": str(installed), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": os.pathsep.join([str(package), os.environ.get("PYTHONPATH", "")])}
    return subprocess.run([sys.executable, "-c", script], env=full, capture_output=True, text=True)


@_skip
def test_isaac_launches_on_mujoco_only_when_installed(tmp_path):
    installed = tmp_path / ".installed"
    installed.write_text("isaac\n")
    assert _require_split(installed, {"sim": "isaac", "sim.physics": ""}).returncode == 0
    done = _require_split(installed, {"sim": "isaac", "sim.physics": "mujoco"})
    assert done.returncode != 0
    assert "install it with `arena feature mujoco install`" in done.stderr
    installed.write_text("isaac\nmujoco\n")
    assert _require_split(installed, {"sim": "isaac", "sim.physics": ""}).returncode == 0


@_skip
def test_a_shared_renderer_takes_gazebo_or_isaac_over_mujoco_only(tmp_path):
    installed = tmp_path / ".installed"
    installed.write_text("gazebo\nisaac\nmujoco\nflatsim\n")
    for sim in ("gazebo", "isaac"):
        assert _require_split(installed, {"sim": sim, "sim.physics": "mujoco", "sim.render.shared": "99"}).returncode == 0
    for sim, physics in (("isaac", "isaac"), ("gazebo", "gazebo"), ("flatsim", "mujoco")):
        done = _require_split(installed, {"sim": sim, "sim.physics": physics, "sim.render.shared": "99"})
        assert done.returncode != 0
        assert "sim.render.shared" in done.stderr
