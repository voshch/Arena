from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SKIP_REASON = "launch package not available (source ROS)"


def _launch_available() -> bool:
    try:
        import launch.actions  # noqa: F401
        import launch.launch_description_source  # noqa: F401

        return True
    except (ImportError, AttributeError):
        return False


_skip = pytest.mark.skipif(not _launch_available(), reason=_SKIP_REASON)


def _resolve_args(ctx: object, include: object) -> dict[str, str]:
    from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions

    return {name: perform_substitutions(ctx, normalize_to_list_of_substitutions(value)) for name, value in include.launch_arguments}


@_skip
def test_forwards_parent_configurations() -> None:
    import launch
    import launch.launch_description_source as lds
    from arena_bringup.actions import IncludeLaunchDescriptionForward

    ctx = launch.LaunchContext()
    ctx.launch_configurations["sim"] = "gazebo"
    ctx.launch_configurations["world"] = "map_empty"

    action = IncludeLaunchDescriptionForward(lds.LaunchDescriptionSource())
    [include] = action.execute(ctx)

    assert _resolve_args(ctx, include) == {"sim": "gazebo", "world": "map_empty"}


@_skip
def test_overrides_win_over_forwarded() -> None:
    import launch
    import launch.launch_description_source as lds
    from arena_bringup.actions import IncludeLaunchDescriptionForward

    ctx = launch.LaunchContext()
    ctx.launch_configurations["env_n"] = "5"
    ctx.launch_configurations["sim"] = "gazebo"

    action = IncludeLaunchDescriptionForward(
        lds.LaunchDescriptionSource(),
        overrides={"env_n": "0"},
    )
    [include] = action.execute(ctx)

    args = _resolve_args(ctx, include)
    assert args["env_n"] == "0"
    assert args["sim"] == "gazebo"


@_skip
def test_overrides_added_when_absent_from_parent() -> None:
    import launch
    import launch.launch_description_source as lds
    from arena_bringup.actions import IncludeLaunchDescriptionForward

    ctx = launch.LaunchContext()

    action = IncludeLaunchDescriptionForward(
        lds.LaunchDescriptionSource(),
        overrides={"x": "1"},
    )
    [include] = action.execute(ctx)

    assert _resolve_args(ctx, include) == {"x": "1"}


def _run_two(first: list[str], stop_after: float | None = None) -> tuple[int, int]:
    """Exit code and shutdown count of a launch with two processes it cannot run without."""
    import launch
    import launch.actions
    import launch.event_handlers

    from arena_bringup.actions import fail_without

    shutdowns: list[object] = []
    entities: list[launch.LaunchDescriptionEntity] = [
        launch.actions.RegisterEventHandler(launch.event_handlers.OnShutdown(on_shutdown=lambda event, _: shutdowns.append(event))),
        launch.actions.ExecuteProcess(cmd=first, on_exit=fail_without),
        launch.actions.ExecuteProcess(cmd=["sleep", "30"], on_exit=fail_without),
    ]
    if stop_after is not None:
        entities.append(launch.actions.TimerAction(period=stop_after, actions=[launch.actions.Shutdown(reason="stop")]))
    service = launch.LaunchService(noninteractive=True)
    service.include_launch_description(launch.LaunchDescription(entities))
    return service.run(), len(shutdowns)


@_skip
@pytest.mark.parametrize("code", [0, 3])
def test_a_launch_fails_once_when_a_process_it_needs_ends_by_itself(code: int) -> None:
    assert _run_two(["bash", "-c", f"sleep 0.5; exit {code}"]) == (1, 1)


@_skip
def test_a_stopped_launch_succeeds_when_the_processes_it_needs_end() -> None:
    assert _run_two(["sleep", "30"], stop_after=0.5) == (0, 1)


_NESTED = """
import sys, launch, launch.actions
from arena_bringup.actions import NeededProcess
beside = launch.actions.ExecuteProcess(cmd=["sleep", "30"])
if sys.argv[1:] == ["inner"]:
    needed = NeededProcess(name="gz", cmd=["bash", "-c", sys.stdin.read()], output="screen")
else:
    needed = NeededProcess(name="gazebo", cmd=["bash", "-c", 'exec "$0" "$1" inner <<< "$2"', sys.executable, __file__, sys.argv[1]], output="log")
service = launch.LaunchService(noninteractive=True)
service.include_launch_description(launch.LaunchDescription([needed, beside]))
sys.exit(service.run())
"""


@_skip
@pytest.mark.parametrize(
    ("script", "named"),
    [
        ("echo \"Couldn't open X display\" >&2; echo '#2    Object fail()' >&2; echo loading; kill -ABRT $$", "exited with code -6 (Couldn't open X display)"),
        ("echo 'Unable to load engine'; echo '[BUG] Segmentation fault at 0x0'; echo 'error.rb:1'; kill -SEGV $$", "exited with code -11 (Unable to load engine | [BUG] Segmentation fault at 0x0)"),
        ("echo loading", "exited with code 0 (loading)"),
    ],
)
def test_a_crash_in_a_nested_launch_ends_both_and_names_the_process_and_its_errors(tmp_path: Path, script: str, named: str) -> None:
    program = tmp_path / "nested.py"
    program.write_text(_NESTED)
    ran = subprocess.run([sys.executable, str(program), script], capture_output=True, text=True, timeout=60, check=False)
    assert ran.returncode == 1
    assert f"gazebo-1 exited with code 1 (gz-1 {named})" in ran.stdout + ran.stderr


@_skip
def test_a_stopped_launch_succeeds_when_a_needed_process_ends() -> None:
    import launch
    import launch.actions
    from arena_bringup.actions import NeededProcess

    service = launch.LaunchService(noninteractive=True)
    service.include_launch_description(launch.LaunchDescription([NeededProcess(cmd=["sleep", "30"]), launch.actions.TimerAction(period=0.5, actions=[launch.actions.Shutdown(reason="stop")])]))
    assert service.run() == 0
