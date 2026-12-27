from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import yaml

pytest.importorskip("rclpy")
pytest.importorskip("tf2_ros")
pytest.importorskip("control_msgs")
pytest.importorskip("trajectory_msgs")
pytest.importorskip("arena_runtime_msgs")
pytest.importorskip("arena_people_msgs")
pytest.importorskip("arena_robots.lockstep_beat")

import rclpy
import rclpy.qos
import tf2_ros
from arena_runtime_msgs.msg import PhaseObject, TaskPhase
from control_msgs.msg import GripperCommand
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory

from arena_script.driver import ScriptDriver

pytestmark = pytest.mark.ros

DT = 0.05
BASE = "bot/base_link"
CHAIN = ["j1", "j2"]
NAMED = {"ready": {"j1": 0.0, "j2": 1.0}, "up": {"j1": 1.0, "j2": 1.0}}
LATCHED = rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
COMMAND_TYPES = {"mobile": Twist, "arm": JointTrajectory, "gripper": GripperCommand}


def topics(cap: str) -> dict[str, object]:
    command = {"mobile": "/bot/cmd_vel", "arm": "/bot/arm_controller/joint_trajectory", "gripper": "/bot/gripper_command"}[cap]
    return {
        "cap": cap,
        "task_phase_topic": "/bot/task_phase",
        "status_topic": f"/bot/script/{cap}/status",
        "command_topic": command,
        "task_pose_topic": "/bot/task_pose",
        "peds_topic": "/env/arena_peds",
        "env_node": "/env/arena_env_node",
        "env_namespace": "/env",
        "base_frame": BASE,
        "rate_hz": 20.0,
    }


def phase_message(episode: int, phase: int, kind: str, *, goal: list[float] | None = None, ref: dict | None = None, target: str = "", instance: str = "", yaw_tolerance: float = math.nan) -> TaskPhase:
    message = TaskPhase(episode=str(episode), phase=phase, kind=kind, has_goal=goal is not None, ref="" if ref is None else json.dumps(ref), target=target, instance=instance, yaw_tolerance=yaw_tolerance, occluder_height=math.nan)
    if goal is not None:
        message.goal.position.x, message.goal.position.y = goal[0], goal[1]
        message.goal.orientation.z, message.goal.orientation.w = math.sin(0.5 * goal[2]), math.cos(0.5 * goal[2])
    return message


class Rig:
    """A ScriptDriver and a test node in one process, the test node playing the env, the clock and the robot."""

    def __init__(self, tmp_path: Path, cap: str, **params: object) -> None:
        self.cap = cap
        self.params = {**topics(cap), **params}
        file = tmp_path / "driver.yaml"
        file.write_text(yaml.safe_dump({"/**": {"ros__parameters": self.params}}))
        rclpy.init(args=["--ros-args", "--params-file", str(file)])
        self.driver = ScriptDriver()
        self.node = rclpy.create_node("script_driver_test")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.driver)
        self.executor.add_node(self.node)
        self.t = 0.0
        self.pose = [0.0, 0.0, 0.0]
        self.twist = Twist()
        self.joints = {"j1": 0.0, "j2": 0.0}
        self.statuses: list[dict] = []
        self.commands: list = []
        self.clock_pub = self.node.create_publisher(Clock, "/clock", 10)
        self.phase_pub = self.node.create_publisher(TaskPhase, str(self.params["task_phase_topic"]), LATCHED)
        self.pose_pub = self.node.create_publisher(PoseStamped, str(self.params["task_pose_topic"]), 10)
        self.joint_pub = self.node.create_publisher(JointState, "/bot/joint_states", 10)
        self.node.create_subscription(String, str(self.params["status_topic"]), lambda msg: self.statuses.append(json.loads(msg.data)), LATCHED)
        self.node.create_subscription(COMMAND_TYPES[cap], str(self.params["command_topic"]), self._on_command, 10)
        self.tf = tf2_ros.StaticTransformBroadcaster(self.node)
        transform = TransformStamped()
        transform.header.frame_id = "map"
        transform.child_frame_id = BASE
        transform.transform.rotation.w = 1.0
        self.tf.sendTransform(transform)
        self._connect()

    def _on_command(self, msg: object) -> None:
        self.commands.append(msg)
        if isinstance(msg, Twist):
            self.twist = msg

    def pump(self, rounds: int = 8) -> None:
        for _ in range(rounds):
            self.executor.spin_once(timeout_sec=0.005)

    def _drain(self) -> None:
        """Take in every command and status the driver has published so far."""
        topics = {str(self.params["command_topic"]), str(self.params["status_topic"])}
        for publisher in self.driver.publishers:
            if publisher.topic_name in topics:
                assert publisher.wait_for_all_acked(Duration(seconds=5.0)), f"the test node did not acknowledge {publisher.topic_name} within 5 s"
        self.executor.remove_node(self.driver)
        try:
            received = -1
            while received != len(self.commands) + len(self.statuses):
                received = len(self.commands) + len(self.statuses)
                self.executor.spin_once(timeout_sec=0.05)
        finally:
            self.executor.add_node(self.driver)

    def _connect(self) -> None:
        deadline = time.monotonic() + 15.0
        wanted: list[Callable[[], int]] = [
            lambda: self.node.count_subscribers(str(self.params["task_phase_topic"])),
            lambda: self.node.count_subscribers(str(self.params["task_pose_topic"])),
            lambda: self.node.count_publishers(str(self.params["command_topic"])),
            lambda: self.node.count_publishers(str(self.params["status_topic"])),
        ]
        while not all(count() >= 1 for count in wanted):
            assert time.monotonic() < deadline, "the driver never connected to the test node"
            self.pump(2)
        for _ in range(20):
            self.pump(4)
            time.sleep(0.01)
        assert self.statuses, "the driver published no initial status"

    def send_phase(self, message: TaskPhase) -> None:
        self.phase_pub.publish(message)
        self.pump()

    def step(self) -> None:
        self.t += DT
        x, y, yaw = self.pose
        self.pose = [
            x + (self.twist.linear.x * math.cos(yaw) - self.twist.linear.y * math.sin(yaw)) * DT,
            y + (self.twist.linear.x * math.sin(yaw) + self.twist.linear.y * math.cos(yaw)) * DT,
            yaw + self.twist.angular.z * DT,
        ]
        stamp = Clock()
        stamp.clock.sec = int(self.t)
        stamp.clock.nanosec = round((self.t - int(self.t)) * 1e9)
        self.clock_pub.publish(stamp)
        pose = PoseStamped()
        pose.header.stamp = stamp.clock
        pose.header.frame_id = "map"
        pose.pose.position.x, pose.pose.position.y = self.pose[0], self.pose[1]
        pose.pose.orientation.z = math.sin(0.5 * self.pose[2])
        pose.pose.orientation.w = math.cos(0.5 * self.pose[2])
        self.pose_pub.publish(pose)
        joints = JointState()
        joints.header.stamp = stamp.clock
        joints.name = list(self.joints)
        joints.position = list(self.joints.values())
        self.joint_pub.publish(joints)
        self.pump()

    def run(self, seconds: float, until: Callable[[], bool] | None = None) -> bool:
        for _ in range(round(seconds / DT)):
            self.step()
            if until is not None and until():
                self._drain()
                return True
        self._drain()
        return until is None

    @property
    def status(self) -> dict:
        return self.statuses[-1]

    def reaches(self, state: str, seconds: float = 20.0) -> bool:
        return self.run(seconds, lambda: self.status["state"] == state)

    def close(self) -> None:
        self.executor.shutdown()
        self.driver.destroy_node()
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[Callable[..., Rig]]:
    made: list[Rig] = []

    def make(cap: str, **params: object) -> Rig:
        made.append(Rig(tmp_path, cap, **params))
        return made[-1]

    yield make
    for item in made:
        item.close()


def arm_params(**params: object) -> dict[str, object]:
    return {
        "joint_states_topic": "/bot/joint_states",
        "chain": CHAIN,
        "named_poses": json.dumps(NAMED),
        "mount": "arm",
        "mounts": ["arm"],
        **params,
    }


def test_gripper_driver_sends_each_set_at_its_time_and_reports_done(rig: Callable[..., Rig]) -> None:
    r = rig("gripper", mount="gripper", mounts=["gripper"], open_position=0.04, close_position=0.01, max_effort=20.0)
    assert r.status["state"] == "idle"
    block = {"events": [{"at": 0.5, "do": [{"set": "close"}]}, {"at": 1.0, "do": [{"set": 0.02}]}]}
    r.send_phase(phase_message(1, 0, "hold", ref={"gripper": block}))
    assert r.reaches("done", 5.0)
    assert [round(command.position, 3) for command in r.commands] == [0.01, 0.02]
    assert all(command.max_effort == 20.0 for command in r.commands)
    assert (r.status["episode"], r.status["phase"], r.status["default"], r.status["error"]) == (1, 0, False, "")
    assert [fired["index"] for fired in r.status["fired"]] == [0, 1]


def test_a_phase_without_a_gripper_block_leaves_the_gripper_idle(rig: Callable[..., Rig]) -> None:
    r = rig("gripper", mount="gripper", mounts=["gripper"])
    r.send_phase(phase_message(1, 0, "hold", ref=None))
    r.run(1.0)
    assert r.status["state"] == "idle"
    assert r.commands == []


def test_reach_without_an_arm_block_moves_to_its_named_pose(rig: Callable[..., Rig]) -> None:
    r = rig("arm", **arm_params())
    r.send_phase(phase_message(1, 0, "reach_pose", ref=None, target="up"))
    assert r.reaches("done", 8.0)
    assert r.status["default"] is True
    assert 1.5 < r.t < 4.0
    last = r.commands[-1]
    assert list(last.joint_names) == CHAIN
    assert list(last.points[0].positions) == pytest.approx([1.0, 1.0])


def test_gesture_without_an_arm_block_plays_the_overridden_keyframes(rig: Callable[..., Rig]) -> None:
    gestures = {"wave": {"keyframes": [{"pose": "ready", "t": 0.0}, {"pose": "up", "t": 1.0}], "interp": "linear"}}
    r = rig("arm", **arm_params(gestures=json.dumps(gestures)))
    r.send_phase(phase_message(1, 0, "play_gesture", ref=None, target="wave"))
    assert r.reaches("done", 10.0)
    assert r.status["default"] is True
    assert list(r.commands[-1].points[0].positions) == pytest.approx([1.0, 1.0])
    assert any(list(command.points[0].positions) == pytest.approx([0.0, 1.0], abs=0.05) for command in r.commands)


def test_cartesian_reach_without_an_arm_block_fails(rig: Callable[..., Rig]) -> None:
    r = rig("arm", **arm_params())
    r.send_phase(phase_message(1, 0, "reach_pose", ref=None))
    r.run(0.5)
    assert r.status["state"] == "failed"
    assert r.status["error"] == "a Cartesian reach under robot.arm:=scripted needs ref.arm"


def test_unknown_gesture_fails_naming_it(rig: Callable[..., Rig]) -> None:
    r = rig("arm", **arm_params())
    r.send_phase(phase_message(1, 0, "play_gesture", ref=None, target="no_such_gesture"))
    assert r.reaches("failed", 3.0)
    assert "unknown gesture 'no_such_gesture'" in r.status["error"]


def test_gesture_keyframe_pose_missing_from_the_arm_fails_naming_it(rig: Callable[..., Rig]) -> None:
    gestures = {"wave": {"keyframes": [{"pose": "ready", "t": 0.0}, {"pose": "wave_l", "t": 1.0}], "interp": "linear"}}
    r = rig("arm", **arm_params(gestures=json.dumps(gestures)))
    r.send_phase(phase_message(1, 0, "play_gesture", ref=None, target="wave"))
    assert r.reaches("failed", 3.0)
    assert "keyframe pose 'wave_l'" in r.status["error"]


def test_phase_of_another_arm_without_a_block_leaves_this_arm_idle(rig: Callable[..., Rig]) -> None:
    r = rig("arm", **arm_params(mount="right", instance="right", mounts=["left", "right"]))
    r.send_phase(phase_message(1, 0, "reach_pose", ref=None, target="up", instance="left"))
    r.run(1.0)
    assert r.status["state"] == "idle"
    assert r.commands == []


def test_listed_arm_blocks_go_to_the_driver_of_their_mount(rig: Callable[..., Rig]) -> None:
    r = rig("arm", **arm_params(mount="right", instance="right", mounts=["left", "right"]))
    listed = [
        {"instance": "left", "poses": [{"named": "up", "duration": 1.0}]},
        {"instance": "right", "poses": [{"named": "ready", "duration": 1.0}]},
    ]
    r.send_phase(phase_message(1, 0, "reach_pose", ref={"arm": listed}, target="ready", instance="right"))
    assert r.reaches("done", 6.0)
    assert r.status["default"] is False
    assert r.status["instance"] == "right"
    assert list(r.commands[-1].points[0].positions) == pytest.approx([0.0, 1.0])


def test_block_without_an_instance_fails_when_several_mounts_exist(rig: Callable[..., Rig]) -> None:
    r = rig("arm", **arm_params(mount="left", instance="left", mounts=["left", "right"]))
    r.send_phase(phase_message(1, 0, "reach_pose", ref={"arm": {"poses": [{"named": "up", "duration": 1.0}]}}, target="up"))
    r.run(0.5)
    assert r.status["state"] == "failed"
    assert "several exist: ['left', 'right']" in r.status["error"]


def test_block_naming_no_mount_fails(rig: Callable[..., Rig]) -> None:
    r = rig("arm", **arm_params())
    r.send_phase(phase_message(1, 0, "reach_pose", ref={"arm": {"instance": "elbow", "poses": [{"named": "up", "duration": 1.0}]}}, target="up"))
    r.run(0.5)
    assert r.status["state"] == "failed"
    assert "'elbow' is none of ['arm']" in r.status["error"]


def mobile_params() -> dict[str, object]:
    return {"v_max": 1.0, "w_max": 1.5, "a_max": 1.0, "alpha_max": 3.0}


def test_goto_without_a_ref_drives_to_the_goal_and_turns_to_its_heading(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    r.send_phase(phase_message(1, 0, "goto_pose", goal=[1.5, 0.0, 1.0], ref=None, yaw_tolerance=0.2))
    assert r.reaches("done", 40.0)
    assert r.status["default"] is True
    assert math.hypot(r.pose[0] - 1.5, r.pose[1]) < 0.25
    assert abs(math.atan2(math.sin(1.0 - r.pose[2]), math.cos(1.0 - r.pose[2]))) < 0.15
    assert max(command.linear.x for command in r.commands) > 0.2


def test_robot_holds_fires_on_what_this_robot_holds(rig: Callable[..., Rig]) -> None:
    from arena_runtime_msgs.msg import RobotFleet, RobotState, SemanticEntityState, SemanticSnapshot

    r = rig("mobile", **mobile_params())
    fleet = RobotFleet(robots=[RobotState()])
    fleet.robots[0].descriptor.name = "bot"
    fleet.robots[0].descriptor.base_frame = BASE
    r.node.create_publisher(RobotFleet, "/env/arena_env_node/state/robots", LATCHED).publish(fleet)
    held = SemanticEntityState(entity="env_0/bot", kind="robot", discrete_names=["holding"], discrete_values=["cup"])
    r.node.create_publisher(SemanticSnapshot, "/env/arena_env_node/state/semantics", LATCHED).publish(SemanticSnapshot(entities=[held]))
    events = [{"when": "robot holds cup", "do": [{"speed": 0.2}]}, {"when": "robot holds plate", "do": [{"speed": 0.9}]}]
    r.send_phase(phase_message(1, 0, "goto_pose", goal=[3.0, 0.0, 0.0], ref={"mobile": {"events": events}}))
    assert r.run(10.0, lambda: bool(r.status["fired"]))
    r.run(2.0)
    assert [fired["text"] for fired in r.status["fired"]] == ["robot holds cup"]
    assert max(command.linear.x for command in r.commands[-10:]) <= 0.2 + 1e-6


def test_pedestrians_of_the_array_frame_fire_triggers(rig: Callable[..., Rig]) -> None:
    from arena_people_msgs.msg import PedestrianFrame

    r = rig("mobile", **mobile_params())
    peds = r.node.create_publisher(PedestrianFrame, "/env/arena_peds", 10)

    def fired_with_nurse_at(x: float, seconds: float) -> list[str]:
        for _ in range(round(seconds / 0.2)):
            peds.publish(PedestrianFrame(name=["env_0/nurse", "env_0/guard"], position=[x, 0.5, 0.0, 9.0, 9.0, 0.0], gesture_ped=[1], gesture_clip=["wave"]))
            r.run(0.2)
        return [fired["text"] for fired in r.status["fired"]]

    events = [{"when": "robot within 2.0 of nurse", "do": [{"speed": 0.2}]}, {"when": "guard plays wave", "do": [{"go": 0.1}]}, {"when": "nurse plays wave", "do": [{"speed": 0.9}]}]
    r.send_phase(phase_message(1, 0, "goto_pose", goal=[8.0, 0.0, 0.0], ref={"mobile": {"events": events}}))
    assert fired_with_nurse_at(5.0, 2.0) == ["guard plays wave"]
    assert fired_with_nurse_at(1.0, 2.0) == ["guard plays wave", "robot within 2 of nurse"]
    assert max(command.linear.x for command in r.commands[-10:]) <= 0.2 + 1e-6


def follow_message(goal: list[float] | None, ref: dict | None = None) -> TaskPhase:
    return phase_message(1, 0, "goto_pose", goal=goal, ref=ref, target="nurse", yaw_tolerance=0.26)


def test_follow_idles_until_its_first_goal_then_tracks_each_one(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    r.send_phase(follow_message(None))
    r.run(1.0)
    assert r.status["state"] == "idle"
    assert not r.commands or max(command.linear.x for command in r.commands) == 0.0
    for x in (1.0, 2.0, 3.0, 4.0):
        r.send_phase(follow_message([x, 0.0, 0.0]))
        r.run(1.0)
    assert r.reaches("done")
    assert r.status["default"] is True
    assert math.hypot(r.pose[0] - 4.0, r.pose[1]) < 0.25
    assert max(command.linear.x for command in r.commands) > 0.8


def test_follow_with_a_speed_block_waits_for_its_first_goal(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    block = {"mobile": {"speed": 0.3}}
    r.send_phase(follow_message(None, block))
    r.run(0.5)
    assert (r.status["state"], r.status["error"]) == ("idle", "")
    r.send_phase(follow_message([1.0, 0.0, 0.0], block))
    assert r.reaches("done")
    assert max(command.linear.x for command in r.commands) <= 0.3 + 1e-6


def test_follow_with_a_route_drives_it_without_a_goal(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    r.send_phase(follow_message(None, {"mobile": {"path": {"points": [[1.5, 0.0]]}}}))
    assert r.reaches("done")
    assert math.hypot(r.pose[0] - 1.5, r.pose[1]) < 0.25


def test_goto_without_a_yaw_tolerance_ends_at_the_goal_position(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    r.send_phase(phase_message(1, 0, "goto_pose", goal=[1.5, 0.0, 2.0], ref={"gripper": {}}))
    assert r.reaches("done", 40.0)
    assert r.status["default"] is True
    assert abs(r.pose[2]) < 0.2


def test_goto_with_a_mobile_block_is_not_a_default(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    r.send_phase(phase_message(1, 0, "goto_pose", goal=[1.5, 0.0, 0.0], ref={"mobile": {"speed": 0.8}}))
    assert r.reaches("done", 40.0)
    assert r.status["default"] is False


def test_hold_phase_without_a_goal_leaves_the_base_idle(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    r.send_phase(phase_message(1, 0, "hold", goal=None, ref=None))
    r.run(1.0)
    assert r.status["state"] == "idle"
    assert all(command.linear.x == 0.0 and command.angular.z == 0.0 for command in r.commands)


def test_goal_arriving_after_the_phase_starts_the_default_drive(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    r.send_phase(phase_message(1, 0, "goto_pose", goal=None, ref=None))
    r.run(0.5)
    assert r.status["state"] == "idle"
    r.send_phase(phase_message(1, 0, "goto_pose", goal=[1.0, 0.0, 0.0], ref=None))
    assert r.reaches("done", 30.0)
    assert r.status["default"] is True


def test_idle_message_ends_the_phase(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    r.send_phase(phase_message(1, 0, "goto_pose", goal=[8.0, 0.0, 0.0], ref=None))
    r.run(1.0)
    assert r.status["state"] == "active"
    r.send_phase(phase_message(1, -1, "", goal=None, ref=None))
    r.run(0.5)
    assert r.status["state"] == "idle"
    assert r.status["default"] is False


def test_a_phase_sent_again_with_other_objects_is_no_new_command(rig: Callable[..., Rig]) -> None:
    r = rig("arm", **arm_params())
    message = phase_message(1, 0, "reach_pose", target="up")
    r.send_phase(message)
    r.run(0.5)
    clock, commands = r.status["clock"], len(r.commands)
    message.objects = [PhaseObject(key=PhaseObject.KEY_SUBJECT, name="mug", frame="env_0/mug")]
    r.send_phase(message)
    assert r.status["state"] == "active"
    assert r.reaches("done", 8.0)
    assert r.status["clock"] > clock
    sent = len(r.commands)
    assert sent >= commands
    r.send_phase(message)
    r.run(1.0)
    assert (r.status["state"], len(r.commands)) == ("done", sent)


def test_a_finished_drive_stays_done_when_its_phase_is_sent_again(rig: Callable[..., Rig]) -> None:
    r = rig("mobile", **mobile_params())
    message = phase_message(1, 0, "goto_pose", goal=[1.0, 0.0, 0.0])
    r.send_phase(message)
    assert r.reaches("done", 30.0)
    message.objects = [PhaseObject(key=PhaseObject.KEY_SUBJECT, name="mug", frame="env_0/mug")]
    sent, statuses = len(r.commands), len(r.statuses)
    r.send_phase(message)
    r.run(1.0)
    assert {status["state"] for status in r.statuses[statuses:]} <= {"done"}
    assert all(command.linear.x == 0.0 and command.angular.z == 0.0 for command in r.commands[sent:])
