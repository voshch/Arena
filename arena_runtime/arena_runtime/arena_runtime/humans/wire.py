"""The arena_peds wire: a ped's body pose (BODY.md) from its semantic joint angles."""

from __future__ import annotations

import array
import copy
from collections.abc import Sequence

import numpy as np
from arena_people_msgs.msg import BodyPose, Gesture, HeldDevice, Pedestrian, PedestrianFrame
from arena_simulation_setup.shared import Placement
from arena_simulation_setup.shared.body import POSED_JOINTS, SEMANTIC_DOFS, CompiledStance, semantic_to_bodies
from geometry_msgs.msg import Point, Point32, Pose, Quaternion, Twist, Vector3
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from arena_runtime.humans.animation_manager import JOINT_NAMES, BodyLayer, nlerp
from arena_runtime.humans.crowd import Crowd
from arena_runtime.shared import Position

_SEMANTIC = frozenset(SEMANTIC_DOFS)
_POSED_INDEX = {joint: i for i, joint in enumerate(POSED_JOINTS)}
_POSED_LIST = list(POSED_JOINTS)
_GAIT_DOFS = np.array([SEMANTIC_DOFS.index(name) for name in JOINT_NAMES])


def _array(code: str, values: np.ndarray, dtype: type) -> array.array:
    return array.array(code, np.ascontiguousarray(values, dtype=dtype).tobytes())


def fill_body(ped: Pedestrian, stance: CompiledStance, layers: Sequence[BodyLayer] = ()) -> None:
    """Move the semantic DOFs of a ped's joint_state into its body pose, joint_state keeping only the driven joints, clip body groups blended over it."""
    fill_bodies([ped], [stance], [layers])


def fill_bodies(peds: Sequence[Pedestrian], stances: Sequence[CompiledStance], layers: Sequence[Sequence[BodyLayer]]) -> None:
    """`fill_body` of every ped in one batch, a ped without semantic DOFs left as it is."""
    posed: list[tuple[Pedestrian, Sequence[BodyLayer]]] = []
    rows: list[list[float]] = []
    posed_stances: list[CompiledStance] = []
    for ped, stance, ped_layers in zip(peds, stances, layers, strict=True):
        angles = dict(zip(ped.joint_state.name, ped.joint_state.position, strict=True))
        if _SEMANTIC.isdisjoint(angles):
            continue
        rows.append([float(angles.get(dof, 0.0)) for dof in SEMANTIC_DOFS])
        posed.append((ped, ped_layers))
        posed_stances.append(stance)
        driven = {name: value for name, value in angles.items() if name not in _SEMANTIC}
        ped.joint_state.name, ped.joint_state.position = list(driven), list(driven.values())
    if not posed:
        return
    rotations = semantic_to_bodies(np.array(rows), posed_stances)
    pelvises = np.zeros((len(posed), 3))
    for n, (_, ped_layers) in enumerate(posed):
        quats, pelvis = rotations[n], pelvises[n]
        for layer in ped_layers:
            for joint, (quat, weight) in layer.rotations.items():
                i = _POSED_INDEX[joint]
                quats[i] = nlerp(quats[i].tolist(), quat, weight)
            if layer.pelvis is not None:
                pelvis[:] = (1.0 - layer.weight) * pelvis + layer.weight * layer.pelvis
    for (ped, _), quats, (x, y, z) in zip(posed, rotations.astype(np.float32), pelvises.tolist(), strict=True):
        body = BodyPose()
        body.joints = _POSED_LIST
        body.rotations = array.array("f", quats.tobytes())
        body.root_offset.x, body.root_offset.y, body.root_offset.z = x, y, z
        ped.body = body


def pedestrian_frame(peds: Sequence[Pedestrian], header: Header) -> PedestrianFrame:
    """The roster `peds` as the parallel arrays of one PedestrianFrame."""
    n = len(peds)
    with_body = any(p.body.joints for p in peds)
    joints = len(POSED_JOINTS) if with_body else 0
    rotations = np.full((n, joints, 4), np.nan, dtype=np.float32)
    root_offset = np.zeros((n, 3), dtype=np.float32)
    for i, ped in enumerate(peds):
        body = ped.body
        if not body.joints:
            continue
        quats = np.frombuffer(body.rotations, dtype=np.float32).reshape(-1, 4)
        if list(body.joints) == _POSED_LIST:
            rotations[i] = quats
        else:
            for j, joint in enumerate(body.joints):
                if (k := _POSED_INDEX.get(joint)) is not None:
                    rotations[i, k] = quats[j]
        root_offset[i] = (body.root_offset.x, body.root_offset.y, body.root_offset.z)
    driven_offset = np.concatenate(([0], np.cumsum([len(p.joint_state.name) for p in peds])))
    device_offset = np.concatenate(([0], np.cumsum([len(p.device.footprint) for p in peds])))
    gestures = [(i, g) for i, p in enumerate(peds) for g in p.gestures]
    return PedestrianFrame(
        header=header,
        id=_array("I", np.array([p.id for p in peds]), np.uint32),
        name=[p.name for p in peds],
        agent_type=[p.agent_type for p in peds],
        model_uri=[p.model_uri for p in peds],
        position=_array("d", np.array([(p.pose.position.x, p.pose.position.y, p.pose.position.z) for p in peds]), np.float64),
        orientation=_array("d", np.array([(p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z, p.pose.orientation.w) for p in peds]), np.float64),
        linear=_array("d", np.array([(p.twist.linear.x, p.twist.linear.y, p.twist.linear.z) for p in peds]), np.float64),
        angular=_array("d", np.array([(p.twist.angular.x, p.twist.angular.y, p.twist.angular.z) for p in peds]), np.float64),
        animation_state=bytes([p.animation_state for p in peds]),
        gait_phase=_array("f", np.array([p.gait_phase for p in peds]), np.float32),
        gait_cadence=_array("f", np.array([p.gait_cadence for p in peds]), np.float32),
        radius=_array("f", np.array([p.radius for p in peds]), np.float32),
        interaction_id=_array("i", np.array([p.interaction_id for p in peds]), np.int32),
        interaction_type=bytes([p.interaction_type for p in peds]),
        joints=_POSED_LIST if with_body else [],
        body_rotations=_array("f", rotations, np.float32),
        body_root_offset=_array("f", root_offset, np.float32),
        driven_offset=_array("I", driven_offset, np.uint32),
        driven_name=[name for p in peds for name in p.joint_state.name],
        driven_position=_array("d", np.array([v for p in peds for v in p.joint_state.position]), np.float64),
        gesture_ped=_array("I", np.array([i for i, _ in gestures]), np.uint32),
        gesture_slot=[g.slot for _, g in gestures],
        gesture_at=_array("d", np.array([(g.at.x, g.at.y, g.at.z) for _, g in gestures]), np.float64),
        gesture_clip=[g.clip for _, g in gestures],
        gesture_hand=[g.hand for _, g in gestures],
        gesture_render_pose_override=[g.render_pose_override for _, g in gestures],
        device_kind=[p.device.kind for p in peds],
        device_offset=_array("I", device_offset, np.uint32),
        device_footprint=_array("f", np.array([(f.x, f.y, f.z) for p in peds for f in p.device.footprint]), np.float32),
    )


def gait_bodies(poses: np.ndarray, stances: Sequence[CompiledStance]) -> np.ndarray:
    """Body rotations (N, POSED_JOINTS, 4) of N peds from their JOINT_NAMES angles, the hands at rest."""
    angles = np.zeros((len(stances), len(SEMANTIC_DOFS)))
    angles[:, _GAIT_DOFS] = poses
    return semantic_to_bodies(angles, stances).astype(np.float32)


def crowd_frame(crowd: Crowd, model_uri: Sequence[str], plain: Sequence[int], bodies: np.ndarray, posed: Sequence[int], messages: PedestrianFrame) -> PedestrianFrame:
    """The frame of a crowd: rows `plain` with `bodies`, rows `posed` as `messages`, the frame of their own messages, has them."""
    n = len(crowd)
    with_body = len(plain) > 0 or len(messages.joints) > 0
    rotations = np.full((n, len(POSED_JOINTS) if with_body else 0, 4), np.nan, dtype=np.float32)
    root_offset = np.zeros((n, 3), dtype=np.float32)
    if len(plain):
        rotations[plain] = bodies

    def merged(column: np.ndarray, theirs: array.array, dtype: type) -> np.ndarray:
        out = np.array(column, dtype=dtype)
        out[posed] = np.frombuffer(theirs, dtype=dtype).reshape(len(posed), *out.shape[1:])
        return out

    def replaced[T](column: Sequence[T], theirs: Sequence[T]) -> list[T]:
        out = list(column)
        for row, value in zip(posed, theirs, strict=True):
            out[row] = value
        return out

    def offsets(theirs: array.array) -> np.ndarray:
        counts = np.zeros(n, dtype=np.int64)
        counts[posed] = np.diff(np.asarray(theirs, dtype=np.int64))
        return np.concatenate(([0], np.cumsum(counts)))

    if messages.joints:
        rotations[posed] = np.frombuffer(messages.body_rotations, dtype=np.float32).reshape(len(posed), -1, 4)
        root_offset[posed] = np.frombuffer(messages.body_root_offset, dtype=np.float32).reshape(-1, 3)
    return PedestrianFrame(
        header=crowd.header,
        id=_array("I", np.array(crowd.id), np.uint32),
        name=crowd.name,
        agent_type=replaced(crowd.agent_type, list(messages.agent_type)),
        model_uri=replaced(model_uri, list(messages.model_uri)),
        position=_array("d", merged(crowd.position, messages.position, np.float64), np.float64),
        orientation=_array("d", merged(crowd.orientation, messages.orientation, np.float64), np.float64),
        linear=_array("d", merged(crowd.linear, messages.linear, np.float64), np.float64),
        angular=_array("d", merged(np.zeros((n, 3)), messages.angular, np.float64), np.float64),
        animation_state=bytes(replaced(crowd.animation_state, list(messages.animation_state))),
        gait_phase=_array("f", merged(crowd.gait_phase, messages.gait_phase, np.float32), np.float32),
        gait_cadence=_array("f", merged(crowd.gait_cadence, messages.gait_cadence, np.float32), np.float32),
        radius=_array("f", merged(crowd.radius, messages.radius, np.float32), np.float32),
        interaction_id=_array("i", np.array(replaced(crowd.interaction_id, messages.interaction_id)), np.int32),
        interaction_type=bytes(replaced(crowd.interaction_type, list(messages.interaction_type))),
        joints=_POSED_LIST if with_body else [],
        body_rotations=_array("f", rotations, np.float32),
        body_root_offset=_array("f", root_offset, np.float32),
        driven_offset=_array("I", offsets(messages.driven_offset), np.uint32),
        driven_name=messages.driven_name,
        driven_position=messages.driven_position,
        gesture_ped=array.array("I", [posed[row] for row in messages.gesture_ped]),
        gesture_slot=messages.gesture_slot,
        gesture_at=messages.gesture_at,
        gesture_clip=messages.gesture_clip,
        gesture_hand=messages.gesture_hand,
        gesture_render_pose_override=messages.gesture_render_pose_override,
        device_kind=replaced([""] * n, list(messages.device_kind)),
        device_offset=_array("I", offsets(messages.device_offset), np.uint32),
        device_footprint=messages.device_footprint,
    )


def placed_frame(frame: PedestrianFrame, placement: Placement) -> PedestrianFrame:
    """A copy of the frame in the simulator frame of stacked levels."""
    placed = copy.copy(frame)
    position = np.frombuffer(frame.position, dtype=np.float64).reshape(-1, 3)
    moved = np.array([(p.x, p.y, p.z) for p in (placement.place(Position(*row)) for row in position.tolist())]).reshape(-1, 3)
    footprint = np.frombuffer(frame.device_footprint, dtype=np.float32).reshape(-1, 3).astype(np.float64)
    footprint[:, :2] += np.repeat((moved - position)[:, :2], np.diff(np.asarray(frame.device_offset, dtype=np.int64)), axis=0)
    placed.position = _array("d", moved, np.float64)
    placed.device_footprint = _array("f", footprint, np.float32)
    return placed


def frame_pedestrians(frame: PedestrianFrame) -> list[Pedestrian]:
    """The pedestrians of `frame`, a body keeping only the joints it sets."""
    n = len(frame.id)
    position = np.frombuffer(frame.position, dtype=np.float64).reshape(n, 3)
    orientation = np.frombuffer(frame.orientation, dtype=np.float64).reshape(n, 4)
    linear = np.frombuffer(frame.linear, dtype=np.float64).reshape(n, 3)
    angular = np.frombuffer(frame.angular, dtype=np.float64).reshape(n, 3)
    joints = list(frame.joints)
    rotations = np.frombuffer(frame.body_rotations, dtype=np.float32).reshape(n, len(joints), 4)
    root_offset = np.frombuffer(frame.body_root_offset, dtype=np.float32).reshape(n, 3)
    driven_offset = frame.driven_offset
    driven_position = np.frombuffer(frame.driven_position, dtype=np.float64)
    gesture_at = np.frombuffer(frame.gesture_at, dtype=np.float64).reshape(-1, 3)
    device_offset = frame.device_offset
    footprint = np.frombuffer(frame.device_footprint, dtype=np.float32).reshape(-1, 3)
    names, driven_name, agent_type, model_uri, device_kind = list(frame.name), list(frame.driven_name), list(frame.agent_type), list(frame.model_uri), list(frame.device_kind)
    slot, clip, hand, override = list(frame.gesture_slot), list(frame.gesture_clip), list(frame.gesture_hand), list(frame.gesture_render_pose_override)
    gestures: list[list[Gesture]] = [[] for _ in range(n)]
    for k, row in enumerate(frame.gesture_ped):
        gestures[row].append(
            Gesture(
                slot=slot[k],
                at=Point(x=float(gesture_at[k, 0]), y=float(gesture_at[k, 1]), z=float(gesture_at[k, 2])),
                clip=clip[k],
                hand=hand[k],
                render_pose_override=override[k],
            )
        )
    peds: list[Pedestrian] = []
    for i in range(n):
        lo, hi = driven_offset[i], driven_offset[i + 1]
        keep = ~np.isnan(rotations[i]).any(axis=1)
        body = BodyPose()
        if keep.any():
            body = BodyPose(
                joints=[joint for joint, k in zip(joints, keep, strict=True) if k],
                rotations=_array("f", rotations[i][keep], np.float32),
                root_offset=Vector3(x=float(root_offset[i, 0]), y=float(root_offset[i, 1]), z=float(root_offset[i, 2])),
            )
        peds.append(
            Pedestrian(
                name=names[i],
                id=int(frame.id[i]),
                pose=Pose(
                    position=Point(x=float(position[i, 0]), y=float(position[i, 1]), z=float(position[i, 2])),
                    orientation=Quaternion(x=float(orientation[i, 0]), y=float(orientation[i, 1]), z=float(orientation[i, 2]), w=float(orientation[i, 3])),
                ),
                twist=Twist(
                    linear=Vector3(x=float(linear[i, 0]), y=float(linear[i, 1]), z=float(linear[i, 2])),
                    angular=Vector3(x=float(angular[i, 0]), y=float(angular[i, 1]), z=float(angular[i, 2])),
                ),
                animation_state=frame.animation_state[i],
                joint_state=JointState(name=driven_name[lo:hi], position=[float(v) for v in driven_position[lo:hi]]),
                body=body,
                gait_phase=float(frame.gait_phase[i]),
                gait_cadence=float(frame.gait_cadence[i]),
                agent_type=agent_type[i],
                model_uri=model_uri[i],
                radius=float(frame.radius[i]),
                device=HeldDevice(
                    kind=device_kind[i],
                    footprint=[Point32(x=float(x), y=float(y), z=float(z)) for x, y, z in footprint[device_offset[i] : device_offset[i + 1]]],
                ),
                interaction_id=int(frame.interaction_id[i]),
                interaction_type=frame.interaction_type[i],
                gestures=gestures[i],
            )
        )
    return peds
