from __future__ import annotations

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
