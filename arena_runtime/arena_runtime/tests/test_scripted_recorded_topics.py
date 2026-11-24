from __future__ import annotations

from arena_runtime.env.adapters import scripted_recorded_topics


def test_a_sole_instance_has_one_status_topic_without_a_mount_segment():
    rows = scripted_recorded_topics("arm", [""])
    assert [(row.key, row.topic) for row in rows] == [("robot_ref", "{ns}/ref"), ("script_status_arm", "{ns}/script/arm/status")]


def test_several_instances_each_get_a_status_topic_under_their_mount():
    rows = scripted_recorded_topics("gripper", iter(["left", "right"]))
    assert [(row.key, row.topic) for row in rows] == [
        ("robot_ref", "{ns}/ref"),
        ("script_status_gripper_left", "{ns}/script/gripper/left/status"),
        ("script_status_gripper_right", "{ns}/script/gripper/right/status"),
    ]


def test_rows_are_latched_reliable_unthrottled_strings_scoped_to_the_robot():
    for row in scripted_recorded_topics("mobile", [""]):
        assert row.msg_type == "std_msgs/msg/String"
        assert (row.robot_scoped, row.throttled, row.qos_transient_local, row.reliable, row.recorded) == (True, False, True, True, True)
