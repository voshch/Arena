"""The arena_peds wire: joint_state compiled into the body pose, driven joints left behind."""

from __future__ import annotations

import math

import numpy as np
import pytest
from arena_people_msgs.msg import Pedestrian
from arena_simulation_setup.shared.body import BODY_JOINTS, DEFAULT_COMPILED_STANCE, DEFAULT_STANCE, DIGIT_JOINTS, SEMANTIC_DOFS, body_to_semantic, compile_stance, quat_to_matrix
from arena_runtime.humans.animation_manager import BodyLayer, nlerp
from arena_runtime.humans.profile import JOINT_NAMES
from arena_runtime.humans.wire import fill_bodies, fill_body


def _ped(angles: dict[str, float]) -> Pedestrian:
    ped = Pedestrian()
    ped.joint_state.name = list(angles)
    ped.joint_state.position = list(angles.values())
    return ped


def _quats(ped: Pedestrian) -> np.ndarray:
    return np.frombuffer(ped.body.rotations, dtype=np.float32).reshape(-1, 4)


def test_semantic_angles_become_the_body_pose_and_leave_the_joint_state() -> None:
    angles = dict.fromkeys(JOINT_NAMES, 0.0) | {"l_knee": -0.7, "l_p_shoulder": 0.4, "waist": 0.1}
    ped = _ped(angles)
    fill_body(ped, DEFAULT_COMPILED_STANCE)
    assert tuple(ped.body.joints) == BODY_JOINTS + DIGIT_JOINTS
    assert list(ped.joint_state.name) == []
    rotations = {joint: tuple(q) for joint, q in zip(ped.body.joints, _quats(ped).astype(np.float64), strict=True)}
    assert body_to_semantic(rotations) == pytest.approx(dict.fromkeys(SEMANTIC_DOFS, 0.0) | angles, abs=1e-5)


def test_digits_without_dofs_hold_the_neutral_stance() -> None:
    wrist = quat_to_matrix((0.0, 0.0, math.sin(0.2), math.cos(0.2)))
    stance = {**DEFAULT_STANCE, "right_index1": wrist}
    ped = _ped(dict.fromkeys(JOINT_NAMES, 0.0))
    fill_body(ped, compile_stance(stance))
    rotations = dict(zip(ped.body.joints, _quats(ped).astype(np.float64), strict=True))
    held = DEFAULT_STANCE["right_wrist"].T @ wrist
    assert quat_to_matrix(tuple(rotations["right_index1"])) == pytest.approx(held, abs=1e-5)


def test_digit_dofs_reach_the_finger_joints() -> None:
    ped = _ped(dict.fromkeys(JOINT_NAMES, 0.0) | {"r_curl_index": 1.2, "l_spread": 0.2})
    fill_body(ped, DEFAULT_COMPILED_STANCE)
    rotations = {joint: tuple(q) for joint, q in zip(ped.body.joints, _quats(ped).astype(np.float64), strict=True)}
    semantic = body_to_semantic(rotations)
    assert semantic["r_curl_index"] == pytest.approx(1.2, abs=1e-5)
    assert semantic["l_spread"] == pytest.approx(0.2, abs=1e-5)
    assert list(ped.joint_state.name) == []


def test_driven_joints_stay_in_the_joint_state() -> None:
    ped = _ped(dict.fromkeys(JOINT_NAMES, 0.0) | {"l_wheel": 1.5, "joystick_pitch": 0.6})
    fill_body(ped, DEFAULT_COMPILED_STANCE)
    assert dict(zip(ped.joint_state.name, ped.joint_state.position, strict=True)) == {"l_wheel": 1.5, "joystick_pitch": 0.6}


def test_a_ped_without_semantic_angles_keeps_an_empty_body() -> None:
    ped = _ped({"l_wheel": 1.5})
    fill_body(ped, DEFAULT_COMPILED_STANCE)
    assert list(ped.body.joints) == []
    assert list(ped.joint_state.name) == ["l_wheel"]


def test_a_clip_body_group_blends_over_the_compiled_pose() -> None:
    angles = dict.fromkeys(JOINT_NAMES, 0.0)
    plain = _ped(angles)
    fill_body(plain, DEFAULT_COMPILED_STANCE)
    quarter = (0.0, 0.0, math.sin(math.pi / 8.0), math.cos(math.pi / 8.0))
    layer = BodyLayer({"pelvis": (quarter, 1.0), "spine1": (quarter, 0.5)}, np.array([0.0, 0.0, -0.4]), 1.0)
    ped = _ped(angles)
    fill_body(ped, DEFAULT_COMPILED_STANCE, [layer])
    index = list(ped.body.joints).index
    quats, plain_quats = _quats(ped), _quats(plain)
    assert tuple(quats[index("pelvis")]) == pytest.approx(quarter, abs=1e-6)
    assert quats[index("spine1")][2] == pytest.approx(nlerp((0.0, 0.0, 0.0, 1.0), quarter, 0.5)[2], abs=1e-6)
    assert tuple(quats[index("spine2")]) == tuple(plain_quats[index("spine2")])
    assert ped.body.root_offset.z == pytest.approx(-0.4)


def test_a_batch_fills_each_ped_as_it_would_alone() -> None:
    quarter = (0.0, 0.0, math.sin(math.pi / 8.0), math.cos(math.pi / 8.0))
    layer = BodyLayer({"pelvis": (quarter, 0.7)}, np.array([0.0, 0.0, -0.2]), 0.5)
    stance = compile_stance({**DEFAULT_STANCE, "left_knee": quat_to_matrix(quarter)})
    cases = [
        (dict.fromkeys(JOINT_NAMES, 0.0) | {"l_knee": -0.7, "l_wheel": 1.5}, DEFAULT_COMPILED_STANCE, [layer]),
        ({"l_wheel": 0.3}, DEFAULT_COMPILED_STANCE, []),
        (dict.fromkeys(JOINT_NAMES, 0.0) | {"r_curl_index": 1.2, "waist": 0.1}, stance, []),
    ]
    batch = [_ped(angles) for angles, _, _ in cases]
    fill_bodies(batch, [stance for _, stance, _ in cases], [layers for _, _, layers in cases])
    for ped, (angles, stance, layers) in zip(batch, cases, strict=True):
        alone = _ped(angles)
        fill_body(alone, stance, layers)
        assert ped.body == alone.body
        assert ped.joint_state == alone.joint_state
