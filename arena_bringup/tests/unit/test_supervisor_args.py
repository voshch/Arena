from __future__ import annotations

import pytest

_SKIP_REASON = "arena_bringup.supervisor needs rclpy (source ROS)"


def _supervisor_available() -> bool:
    try:
        from arena_bringup import supervisor  # noqa: F401
    except ImportError:
        return False
    return True


_skip = pytest.mark.skipif(not _supervisor_available(), reason=_SKIP_REASON)


@_skip
def test_steering_defaults_to_auto() -> None:
    from arena_bringup.supervisor import parse_args

    assert parse_args(["sim:=gazebo"]).steering == "auto"


@_skip
def test_steering_parses_and_normalizes() -> None:
    from arena_bringup.supervisor import parse_args

    assert parse_args(["human.steering:=true"]).steering == "true"
    assert parse_args(["human.steering:=1"]).steering == "true"
    assert parse_args(["human.steering:=false"]).steering == "false"
    assert parse_args(["human.steering:=0"]).steering == "false"
    assert parse_args(["human.steering:=auto"]).steering == "auto"


@_skip
def test_steering_is_not_forwarded() -> None:
    from arena_bringup.supervisor import parse_args

    args = parse_args(["human.steering:=true", "sim:=gazebo"])
    assert "human.steering:=true" not in args.runtime_args
    assert "human.steering:=true" not in args.env_args
    assert "sim:=gazebo" in args.runtime_args


@_skip
def test_overview_is_not_forwarded() -> None:
    from arena_bringup.supervisor import parse_args

    args = parse_args(["overview:=false", "sim:=gazebo"])
    assert not args.overview
    assert not [arg for arg in (*args.runtime_args, *args.env_args) if arg.startswith("overview")]
    with pytest.raises(SystemExit):
        parse_args(["overview:=maybe"])


@_skip
def test_steering_rejects_unknown_value() -> None:
    from arena_bringup.supervisor import parse_args

    with pytest.raises(SystemExit):
        parse_args(["human.steering:=yes"])


@_skip
def test_render_shared_is_read_for_the_gz_env() -> None:
    from arena_bringup.supervisor import parse_args

    assert parse_args(["sim:=gazebo"]).render_shared == ""
    assert parse_args(["sim.render.shared:=99", "sim.render.slot:=1"]).render_shared == "99"


@_skip
def test_the_physics_of_a_launch_decide_whether_it_cuts_pieces(tmp_path, monkeypatch) -> None:
    from arena_bringup.supervisor import launch_physics, needs_pieces, parse_args

    installed = tmp_path / ".installed"
    installed.write_text("gazebo\nmujoco\nflatsim\n")
    monkeypatch.setenv("INSTALLED", str(installed))
    physics = {given: launch_physics(parse_args(given.split())) for given in ("sim:=gazebo", "sim:=gazebo sim.physics:=gazebo", "sim:=mujoco", "sim:=flatsim")}
    assert physics == {"sim:=gazebo": "mujoco", "sim:=gazebo sim.physics:=gazebo": "gazebo", "sim:=mujoco": "mujoco", "sim:=flatsim": "flatsim"}
    assert [needs_pieces(given) for given in ("mujoco", "gazebo", None)] == [True, False, True]


@_skip
def test_theme_reaches_the_runtime_and_every_viewer_finished(monkeypatch: pytest.MonkeyPatch) -> None:
    from arena_bringup.supervisor import parse_args

    monkeypatch.setenv("CI", "true")
    args = parse_args(["viz.theme:=light"])
    assert "viz.theme:=light" in args.runtime_args
    assert "viz.theme:=light" not in args.env_args
    assert args.viz_args["theme"] == args.theme == "light"
    with pytest.raises(SystemExit):
        parse_args(["viz.theme:=ligth"])
