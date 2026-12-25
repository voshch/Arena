"""The isaac launch carries the caller's ROS middleware settings into the container."""

from arena_cli.features import isaac


def test_set_middleware_variables_become_exec_env_flags() -> None:
    environ = {
        "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
        "FASTDDS_DEFAULT_PROFILES_FILE": "/opt/arena_ws/src/Arena/_meta/docker/fastdds.local.xml",
        "CYCLONEDDS_URI": "file:///opt/arena_ws/src/Arena/_meta/docker/cyclonedds.local.xml",
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
        "ROS_DOMAIN_ID": "71",
    }
    assert isaac.rmw_env_args(environ) == [
        "--env=RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
        "--env=FASTDDS_DEFAULT_PROFILES_FILE=/opt/arena_ws/src/Arena/_meta/docker/fastdds.local.xml",
        "--env=CYCLONEDDS_URI=file:///opt/arena_ws/src/Arena/_meta/docker/cyclonedds.local.xml",
        "--env=ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET",
    ]


def test_unset_middleware_variables_add_no_flags() -> None:
    assert isaac.rmw_env_args({"HOME": "/root"}) == []
