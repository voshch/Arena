from __future__ import annotations

import inspect
import os

import pytest
import yaml


@pytest.fixture(scope="module", autouse=True)
def _require_ament() -> None:
    if "AMENT_PREFIX_PATH" not in os.environ:
        pytest.skip("AMENT_PREFIX_PATH unset: source install/setup.bash")


def _env_node_parameters(**configs: str) -> dict[str, object]:
    import launch
    from ament_index_python.packages import get_package_share_directory
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    from launch_ros.actions import Node

    ctx = launch.LaunchContext()
    ctx.launch_configurations.update({"env.managed": "true", "sim": "dummy", "env.id": "7", "env.ns": "/arena/env_7/arena_env_node", **configs})
    path = os.path.join(get_package_share_directory("arena_runtime"), "launch", "env.launch.py")
    params: dict[str, object] = {}

    def walk(entity) -> None:
        if isinstance(entity, Node):
            if entity.node_executable == "arena_env_node":
                entity._perform_substitutions(ctx)
                for argument, is_file in entity._Node__expanded_parameter_arguments:
                    if is_file:
                        with open(argument) as f:
                            for section in yaml.load(f, Loader=yaml.FullLoader).values():
                                params.update(section["ros__parameters"])
        elif isinstance(entity, launch.actions.ExecuteProcess):
            return
        elif isinstance(entity, launch.LaunchDescription):
            for child in entity.entities:
                walk(child)
        elif isinstance(entity, launch.Action):
            for child in entity.execute(ctx) or []:
                walk(child)

    walk(PythonLaunchDescriptionSource(path).get_launch_description(ctx))
    return params


def test_optim_tokens_reach_the_env_node_as_its_param() -> None:
    assert _env_node_parameters(optim="no_camera")["optim"] == "no_camera"


def test_optim_defaults_to_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("ARENA_OPTIM", "no_lidar")
    assert _env_node_parameters()["optim"] == "no_lidar"


def test_run_seed_reaches_the_env_node_as_its_param() -> None:
    assert _env_node_parameters(run_seed="c0ffee")["run_seed"] == "c0ffee"


@pytest.mark.parametrize(("planner", "key"), [("mppi", "controller"), ("smac_2d", "planner")])
@pytest.mark.parametrize("level", ["robot.planner", "robot.mobile.planner"])
def test_a_nav2_planner_name_sets_the_key_the_bringup_reads(level: str, planner: str, key: str) -> None:
    from arena_robots.bringup.mobile.nav2 import Nav2Bringup

    params = _env_node_parameters(**{level: planner})
    assert params[f"robot.mobile.nav2.{key}"] == planner
    assert params["robot.mobile_adapter"] == "nav2"
    assert "robot.mobile.planner" not in params
    assert key in inspect.signature(Nav2Bringup._launch_arguments).parameters


def test_a_planner_selector_yields_to_the_key_of_its_kind() -> None:
    params = _env_node_parameters(**{"robot.planner": "mppi", "robot.mobile.nav2.controller": "other"})
    assert params["robot.mobile.nav2.controller"] == "other"
    assert "robot.mobile.controller" not in params


def test_the_cap_level_wins_over_the_top_level() -> None:
    params = _env_node_parameters(**{"robot.planner": "mppi", "robot.mobile.planner": "dwb"})
    assert params["robot.mobile.nav2.controller"] == "dwb"


@pytest.mark.parametrize("setting", ["robot.mobile.nav2.controller", "robot.mobile.controller", "robot.mobile.local_planner", "robot.mobile.nav2.local_planner"])
def test_a_setting_wins_over_a_search(setting: str) -> None:
    params = _env_node_parameters(**{"robot.mobile.planner": "mppi", setting: "dwb"})
    assert params[setting] == "dwb"
    assert params.get("robot.mobile.nav2.controller", "dwb") == "dwb"


def test_an_explicit_driver_narrows_the_cap_level() -> None:
    with pytest.raises(RuntimeError, match="does not fit driver 'rosnav_rl'"):
        _env_node_parameters(**{"robot.mobile": "rosnav_rl", "robot.mobile.planner": "mppi"})


def test_a_driver_without_names_keeps_the_cap_level_setting() -> None:
    params = _env_node_parameters(**{"robot.mobile": "external", "robot.mobile.planner": "anything"})
    assert params["robot.mobile.planner"] == "anything"


def _ideal(**configs: str) -> set[str]:
    return {name for name, value in _env_node_parameters(**configs).items() if name.startswith("ideal.") and value is True}


_IDEAL_PARTS = {"ideal.sensors.lidar", "ideal.sensors.imu", "ideal.sensors.camera", "ideal.sensors.gps", "ideal.odom"}


@pytest.mark.parametrize(
    ("configs", "active"),
    [
        ({}, set()),
        ({"ideal": "true"}, _IDEAL_PARTS),
        ({"ideal": "true", "ideal.odom": "false"}, _IDEAL_PARTS - {"ideal.odom"}),
        ({"ideal.sensors.imu": "true"}, {"ideal.sensors.imu"}),
        ({"ideal": "false", "ideal.odom": "true"}, {"ideal.odom"}),
    ],
)
def test_ideal_turns_on_every_part_not_set_itself(configs: dict[str, str], active: set[str]) -> None:
    assert _ideal(**configs) == active
