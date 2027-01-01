"""Tests for the robot:= bracket grammar helpers (.claude/parametrized-robots.md sec2.2)."""

from __future__ import annotations

import pytest
import rclpy.node
import rclpy.parameter
from arena_robots.inline import format_inline_override
from arena_robots.SetupFile import Config
from arena_runtime.env.robot_manager.robot_manager import bound_kind_overlay, cap_file_fields, reject_cap_field_overlay
from arena_runtime.env.robot_manager.robots_manager import (
    _morphology_params,
    desugar_robot_entry,
    split_robot_arg,
)
from arena_runtime.shared import Robot, env_limits


class TestSplitRobotArg:
    def test_bracket_aware_split(self):
        assert split_robot_arg("jackal[2, lidar=sick], husky") == [
            "jackal[2, lidar=sick]",
            "husky",
        ]

    def test_no_brackets_plain_split(self):
        assert split_robot_arg("jackal, husky") == ["jackal", "husky"]

    def test_single_entry(self):
        assert split_robot_arg("jackal") == ["jackal"]

    def test_empty_tokens_dropped(self):
        assert split_robot_arg("jackal,, husky,") == ["jackal", "husky"]

    def test_entries_are_stripped(self):
        assert split_robot_arg("  jackal  ,  husky  ") == ["jackal", "husky"]

    def test_nested_brackets_in_list_values_not_split(self):
        assert split_robot_arg("jackal[lidar=[sick,vlp16]], husky") == [
            "jackal[lidar=[sick,vlp16]]",
            "husky",
        ]


class TestDesugarRobotEntry:
    def test_bare_model(self):
        assert desugar_robot_entry("jackal") == {"robot": "jackal"}

    def test_count_only(self):
        assert desugar_robot_entry("jackal[3]") == {"robot": "jackal", "count": 3}

    def test_count_and_adapter_kind(self):
        assert desugar_robot_entry("jackal[2, mobile.adapter=drl]") == {
            "robot": "jackal",
            "count": 2,
            "mobile.adapter": "drl",
        }

    def test_list_value(self):
        assert desugar_robot_entry("jackal[lidar=[sick,vlp16]]") == {
            "robot": "jackal",
            "lidar": ["sick", "vlp16"],
        }

    def test_repeated_keys_accumulate(self):
        assert desugar_robot_entry("jackal[lidar=sick, lidar=vlp16]") == {
            "robot": "jackal",
            "lidar": ["sick", "vlp16"],
        }

    def test_keys_pass_through_with_dots(self):
        result = desugar_robot_entry("jackal[mobile.adapter=drl]")
        assert "mobile.adapter" in result
        assert result["mobile.adapter"] == "drl"

    def test_keys_pass_through_with_at_mount(self):
        result = desugar_robot_entry("jackal[lidar@front=sick]")
        assert "lidar@front" in result
        assert result["lidar@front"] == "sick"

    def test_two_integer_items_raises(self):
        with pytest.raises(RuntimeError):
            desugar_robot_entry("jackal[2,3]")

    def test_bare_non_integer_word_raises(self):
        with pytest.raises(RuntimeError):
            desugar_robot_entry("jackal[nolidar]")

    def test_unbalanced_open_bracket_raises(self):
        with pytest.raises(RuntimeError):
            desugar_robot_entry("jackal[2")

    def test_unbalanced_close_bracket_raises(self):
        with pytest.raises(RuntimeError):
            desugar_robot_entry("jackal2]")


class TestPresetEntries:
    def test_a_preset_entry_expands_to_its_base_robot_and_parts(self):
        (config,) = Config.parse(desugar_robot_entry("rbvogui_plus"))
        assert (config.robot, config.parts) == ("rbvogui", {"arm": ["ur5e"]})

    def test_the_brackets_of_the_entry_win_over_the_preset(self):
        (config,) = Config.parse(desugar_robot_entry("rbkairos_plus[arm=ur10,name=picker]"))
        assert (config.robot, config.name, config.parts) == ("rbkairos", "picker", {"arm": ["ur10"]})

    def test_every_counted_instance_carries_the_preset_parts(self):
        configs = Config.parse(desugar_robot_entry("ridgeback_plus[2]"))
        assert [(config.robot, config.parts) for config in configs] == [("ridgeback", {"arm": ["ur5e[moveit.servo.enabled=true]"]})] * 2


class TestCapOverrideGrammar:
    ENTRY = "jackal[mobile.velocity_limits.linear=[-0.5,1.0], mobile.radius=*1.2, mobile.adapter=drl]"

    def test_cap_keys_desugar_to_values_and_scales(self):
        assert desugar_robot_entry(self.ENTRY) == {
            "robot": "jackal",
            "mobile.velocity_limits.linear": [-0.5, 1.0],
            "mobile.radius": {"scale": 1.2},
            "mobile.adapter": "drl",
        }

    def test_desugared_entry_parses_into_config_caps(self):
        (config,) = Config.parse(desugar_robot_entry(self.ENTRY))
        assert config.caps == {"mobile.velocity_limits.linear": [-0.5, 1.0], "mobile.radius": {"scale": 1.2}}
        assert config.adapters == {"mobile": "drl"}

    def test_formatted_overrides_round_trip_through_the_inline_grammar(self):
        (config,) = Config.parse(desugar_robot_entry(self.ENTRY))
        inline = ", ".join(f"{path}={format_inline_override(value)}" for path, value in config.caps.items())
        (again,) = Config.parse(desugar_robot_entry(f"jackal[{inline}]"))
        assert again.caps == config.caps

    def test_duplicate_cap_key_raises(self):
        with pytest.raises(RuntimeError, match="duplicate cap override"):
            desugar_robot_entry("jackal[mobile.radius=0.3, mobile.radius=0.4]")


class TestPartBracketGrammar:
    ENTRY = "jackal[top=arm/fr3[stall_time=2.0,workspace.max=[0.6,0.4,0.9]],top_tool=gripper/franka_hand[max_effort=*0.5],mobile.radius=0.4]"

    def test_part_brackets_desugar_to_raw_part_values(self):
        assert desugar_robot_entry(self.ENTRY) == {
            "robot": "jackal",
            "top": "arm/fr3[stall_time=2.0,workspace.max=[0.6,0.4,0.9]]",
            "top_tool": "gripper/franka_hand[max_effort=*0.5]",
            "mobile.radius": 0.4,
        }

    def test_part_brackets_survive_config_parse_as_directives(self):
        (config,) = Config.parse(desugar_robot_entry(self.ENTRY))
        assert config.parts == {"top": ["arm/fr3[stall_time=2.0,workspace.max=[0.6,0.4,0.9]]"], "top_tool": ["gripper/franka_hand[max_effort=*0.5]"]}
        assert config.caps == {"mobile.radius": 0.4}

    def test_a_list_of_bracketed_parts_splits_at_depth_zero(self):
        assert desugar_robot_entry("jackal[lidar=[sick[range=10.0],vlp16]]") == {"robot": "jackal", "lidar": ["sick[range=10.0]", "vlp16"]}


class TestCapFieldOverlayGuard:
    def test_cap_field_key_names_the_per_instance_syntax(self):
        with pytest.raises(ValueError, match=r"robot:=<model>\[mobile\.velocity_limits\.linear="):
            reject_cap_field_overlay("mobile", ["velocity_limits.linear"], {"velocity_limits", "footprint"})

    def test_adapter_argument_keys_pass(self):
        reject_cap_field_overlay("mobile", ["planner", "mapping"], {"velocity_limits", "footprint"})

    def test_mobile_fields_include_typed_fields_the_file_leaves_unset(self):
        fields = cap_file_fields("mobile", {"radius": 0.3, "nav2": {"x": 1}}, {"nav2", "drl"})
        assert {"radius", "velocity_limits", "footprint", "planar"} <= fields
        assert "nav2" not in fields

    def test_instance_caps_have_no_guarded_fields(self):
        assert cap_file_fields("arm", {"fr3": {}, "moveit": {}}, {"moveit"}) == frozenset()


class TestBoundKindOverlay:
    KINDS = ("nav2", "drl")

    def test_a_key_of_the_bound_kind_loses_the_kind(self):
        assert bound_kind_overlay({"nav2.composition": True, "local_planner": "dwb"}, "nav2", self.KINDS) == ({"composition": True, "local_planner": "dwb"}, [])

    def test_the_kind_key_wins_over_the_flat_key_in_any_order(self):
        assert bound_kind_overlay({"nav2.composition": True, "composition": False}, "nav2", self.KINDS) == ({"composition": True}, [])
        assert bound_kind_overlay({"composition": False, "nav2.composition": True}, "nav2", self.KINDS) == ({"composition": True}, [])

    def test_a_key_of_another_kind_is_named_and_not_passed(self):
        assert bound_kind_overlay({"nav2.composition": True, "planner": "drlvo"}, "drl", self.KINDS) == ({"planner": "drlvo"}, ["nav2.composition"])

    def test_other_dotted_keys_stay_whole(self):
        assert bound_kind_overlay({"velocity.x": 1.0, "nav2": "x"}, "nav2", self.KINDS) == ({"velocity.x": 1.0, "nav2": "x"}, [])


class TestFleetStateCapParams:
    @staticmethod
    def _params(robot) -> dict[str, str]:
        from arena_robots.Robot import RobotIdentifier

        caps = robot.caps_of(RobotIdentifier(robot.model.name).resolve_sync())
        return {p.key: p.value for p in _morphology_params(robot, caps)}

    def test_each_cap_override_is_a_json_valued_cap_entry(self):
        from arena_robots.Robot import RobotIdentifier
        from arena_runtime.shared import Pose, Robot

        robot = Robot(name="slow", pose=Pose(), model=RobotIdentifier.parse("jackal"), caps={"mobile.velocity_limits.linear": [-0.5, 1.0], "mobile.radius": {"scale": 1.2}}, extra={})
        params = self._params(robot)
        assert {key: value for key, value in params.items() if key.startswith("cap:")} == {"cap:mobile.velocity_limits.linear": "[-0.5, 1.0]", "cap:mobile.radius": '{"scale": 1.2}'}

    def test_caps_hash_is_the_hash_of_the_instance_caps(self):
        from arena_robots.fleet import instance_caps
        from arena_robots.Robot import RobotIdentifier
        from arena_runtime.shared import Pose, Robot

        robot = Robot(name="slow", pose=Pose(), model=RobotIdentifier.parse("jackal"), caps={"mobile.velocity_limits.linear": [-0.5, 1.0]}, extra={})
        params = self._params(robot)
        expected = robot.caps_of(RobotIdentifier("jackal").resolve_sync()).caps_hash()
        assert params["caps:hash"] == expected
        assert instance_caps("jackal", params).caps_hash() == expected

    def test_caps_hash_differs_between_overridden_and_plain_instances(self):
        from arena_robots.Robot import RobotIdentifier
        from arena_runtime.shared import Pose, Robot

        plain = Robot(name="a", pose=Pose(), model=RobotIdentifier.parse("jackal"), extra={})
        slow = Robot(name="b", pose=Pose(), model=RobotIdentifier.parse("jackal"), caps={"mobile.velocity_limits.linear": [-0.5, 1.0]}, extra={})
        assert self._params(plain)["caps:hash"] != self._params(slow)["caps:hash"]


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("g1[limits=true]", True),
        ("g1[limits=false]", False),
        ("g1[limits=[left_elbow_joint,right_elbow_joint]]", ["left_elbow_joint", "right_elbow_joint"]),
    ],
)
def test_limits_of_an_entry_reaches_the_config(entry, expected):
    (config,) = Config.parse(desugar_robot_entry(entry))
    assert config.limits == expected


@pytest.mark.parametrize(("requested", "default", "expected"), [(None, True, True), (False, True, False), (True, False, True)])
def test_the_limits_of_a_robot_win_over_the_env_default(requested, default, expected):
    value = {"name": "r", "model": "jackal", **({} if requested is None else {"limits": requested})}
    assert Robot.parse(value).limits_of(default, "mujoco") == expected


@pytest.mark.parametrize("entry", ["rbrobout[top=lift/ewellix_900mm]", "jackal[top=arm/ur5e[tool=gripper/robotiq_2f_85]]", "jackal[top=arm/fr3[tool=gripper/franka_hand]]"])
def test_the_parts_of_a_robot_choose_its_limits_under_auto(entry):
    (config,) = Config.parse(desugar_robot_entry(entry))
    robot = Robot.parse({"name": "r", "model": config.robot, "parts": config.parts})
    asked = robot.model.resolve_sync().limited_joints(robot.resolved_assembly, "mujoco")
    assert asked
    assert [robot.limits_of(env, "mujoco") for env in (None, False, True)] == [asked, False, True]
    assert robot.limits_of(None, "gazebo") is False


def test_a_robot_whose_parts_ask_for_no_limits_has_none_under_auto():
    assert Robot.parse({"name": "r", "model": "go1"}).limits_of(None, "mujoco") is False


def test_the_env_limits_parameter_is_auto_by_default():
    node = rclpy.node.Node("limits_default")
    try:
        assert env_limits(node) is None
    finally:
        node.destroy_node()


def test_a_limits_joint_the_robot_does_not_command_is_refused():
    with pytest.raises(RuntimeError, match=r"hip_typo.*FL_hip_joint"):
        Robot.parse({"name": "r", "model": "go1", "limits": ["hip_typo"]})


def test_an_env_limits_joint_a_robot_does_not_command_refuses_it():
    robot = Robot.parse({"name": "r", "model": "go1"})
    with pytest.raises(RuntimeError, match=r"hip_typo.*FL_hip_joint.*robot\.limits"):
        robot.validate_caps(["hip_typo"])


def test_a_robot_with_its_own_limits_ignores_the_env_list():
    Robot.parse({"name": "r", "model": "go1", "limits": False}).validate_caps(["hip_typo"])


def test_the_env_limits_parameter_refuses_a_robot_it_does_not_fit():
    node = rclpy.node.Node("limits_refusal", parameter_overrides=[rclpy.parameter.Parameter("robot.limits", value="[hip_typo]")])
    try:
        with pytest.raises(RuntimeError, match=r"hip_typo.*robot\.limits"):
            Robot.parse({"name": "r", "model": "go1"}).validate_caps(env_limits(node))
    finally:
        node.destroy_node()
