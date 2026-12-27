#!/usr/bin/env python3
"""ROS4HRI producer node: projects Arena pedestrians into the REP-155 /humans/... representation.

Publishes hri_msgs tracks, per-person metadata, per-body joint_states, and TF
for each body and joint frame (rviz_utils.hri.body_frames), so hri_rviz can render
animated skeletons.
"""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
import rclpy
import rclpy.publisher
from arena_people_msgs.msg import FaceView, Pedestrian, PedestrianFrame
from arena_rclpy_mixins.lazy import LazyPublisher, LazySubscription
from arena_rclpy_mixins.params import Param, Range, declare
from arena_rclpy_mixins.spin import create_executor, spin_node
from arena_runtime.humans.gait import GaitGenerator
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from hri_msgs.msg import EngagementLevel, IdsList
from arena_rclpy_mixins.Time import TimeNode
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from sensor_msgs.msg import CameraInfo, JointState
from std_msgs.msg import Bool, Float32, Header, String
from tf2_msgs.msg import TFMessage

from rviz_utils.hri import BodyFrames
from rviz_utils.hri.face import GAZE_IN_FACE, FaceChain, matrix_from_pose, pinhole_k, quat_from_matrix, root_drop
from rviz_utils.hri.rig import ped_positions, semantic_positions

_VIEW_SIZE = 512
_SKIP_REPORT_S = 10.0
_MAX_WAITING = 10

_PEDS_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=10,
)

_LATCHED_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)

_LIVE_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.VOLATILE,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=10,
)


def _engagement_level(animation_state: int) -> EngagementLevel:
    """Map Pedestrian.animation_state to hri_msgs/EngagementLevel."""
    msg = EngagementLevel()
    if animation_state in (Pedestrian.WALKING, Pedestrian.RUNNING):
        msg.level = EngagementLevel.ENGAGED
    elif animation_state == Pedestrian.IDLE:
        msg.level = EngagementLevel.DISENGAGED
    else:
        msg.level = EngagementLevel.ENGAGING
    return msg


class HriProducer(TimeNode):
    """Projects arena_people_msgs/PedestrianFrame into the REP-155 /humans/... API."""

    def __init__(self) -> None:
        super().__init__("hri_producer")

        self._ns = self.get_namespace().rstrip("/")

        env_tag = self._ns.rsplit("/", 1)[-1] or "env"
        self._body_prefix = f"{env_tag}_agent_"

        max_bodies = declare(self, Param[int]("max_bodies", 32, "Number of body frames published per env.", constraint=Range(lo=1))).value
        fov_deg = declare(self, Param[float]("view.fov_deg", 60.0, "Horizontal field of view of the face view camera in degrees.", constraint=Range(lo=0.0, hi=180.0, lo_open=True, hi_open=True))).value
        self._view_k = pinhole_k(math.radians(fov_deg), _VIEW_SIZE)
        self._view_clip_near: float = declare(self, Param[float]("view.clip_near", 0.15, "Near clip of the face view camera in meters.", constraint=Range(lo=0.0, lo_open=True))).value
        self._humans_ns = f"{self._ns}/humans"

        self._tf_pub: LazyPublisher[TFMessage] = LazyPublisher(self.create_publisher(TFMessage, f"{self._humans_ns}/tf", 100))
        self._env_tf_remapped = self.resolve_topic_name("/tf") != "/tf"
        self._world_node = Node(f"{self.get_name()}_world_tf", namespace=self.get_namespace(), use_global_arguments=False, start_parameter_services=False)
        self._world_tf_pub = self._world_node.create_publisher(TFMessage, "/tf", 100)
        self._faces_tracked_pub: LazyPublisher[IdsList] = LazyPublisher(self.create_publisher(IdsList, f"{self._humans_ns}/faces/tracked", _LIVE_QOS))
        self._face_view_pub: dict[str, LazyPublisher[FaceView]] = {}
        self._face_chain: dict[str, FaceChain] = {}
        self._root_drop: dict[str, float] = {}
        self._roots: dict[str, TransformStamped] = {}
        self._aliases: dict[str, TransformStamped] = {}
        self._tf_static_pub = self.create_publisher(TFMessage, "/tf_static", _LATCHED_QOS)
        self._frames = BodyFrames(max_bodies=max_bodies)
        self._gait = GaitGenerator()
        self._prev_stamp_sec: dict[str, float] = {}

        self._bodies_tracked_pub = self.create_publisher(IdsList, f"{self._humans_ns}/bodies/tracked", _LATCHED_QOS)
        self._persons_tracked_pub = self.create_publisher(IdsList, f"{self._humans_ns}/persons/tracked", _LATCHED_QOS)

        self._body_js_pub: dict[str, LazyPublisher[JointState]] = {}
        self._body_urdf_pub: dict[str, rclpy.publisher.Publisher] = {}
        self._person_body_id_pub: dict[str, rclpy.publisher.Publisher] = {}
        self._person_anon_pub: dict[str, rclpy.publisher.Publisher] = {}
        self._person_conf_pub: dict[str, LazyPublisher[Float32]] = {}
        self._person_eng_pub: dict[str, LazyPublisher[EngagementLevel]] = {}

        self._waiting: deque[PedestrianFrame] = deque(maxlen=_MAX_WAITING)
        self._drawing = False
        self._received = 0
        self._skipped = 0
        self._report_due = time.monotonic() + _SKIP_REPORT_S

        self._peds_sub = LazySubscription(
            self,
            (self._tf_pub, self._faces_tracked_pub),
            PedestrianFrame,
            f"{self._ns}/arena_peds",
            self._on_frame,
            _PEDS_QOS,
        )

        self.get_logger().info(f"hri_producer ready, env ns={self._ns!r}")

    def _body_id(self, ped_id: int) -> str:
        return f"{self._body_prefix}{ped_id}"

    def _ped_id(self, body_id: str) -> int:
        return int(body_id.removeprefix(self._body_prefix))

    def _ensure_body_publishers(self, body_id: str) -> None:
        if body_id in self._body_js_pub:
            return
        self._body_js_pub[body_id] = LazyPublisher(
            self.create_publisher(
                JointState,
                f"{self._humans_ns}/bodies/{body_id}/joint_states",
                _LIVE_QOS,
            )
        )
        self._face_view_pub[body_id] = LazyPublisher(self.create_publisher(FaceView, f"{self._humans_ns}/faces/{body_id}/view", _LIVE_QOS))
        # libhri reads the body URDF from this latched topic, not the param.
        urdf_pub = self.create_publisher(String, f"{self._humans_ns}/bodies/{body_id}/urdf", _LATCHED_QOS)
        self._body_urdf_pub[body_id] = urdf_pub
        urdf = self._frames.urdf_for(body_id)
        if urdf is not None:
            urdf_pub.publish(String(data=urdf))

    def _destroy_body_publishers(self, body_id: str) -> None:
        for registry in (
            self._body_urdf_pub,
            self._person_body_id_pub,
            self._person_anon_pub,
        ):
            pub = registry.pop(body_id, None)
            if pub is not None:
                self.destroy_publisher(pub)
        for lazy in (self._body_js_pub, self._face_view_pub, self._person_conf_pub, self._person_eng_pub):
            pub = lazy.pop(body_id, None)
            if pub is not None:
                self.destroy_publisher(pub.publisher)
        self._face_chain.pop(body_id, None)
        self._roots.pop(body_id, None)
        self._aliases.pop(body_id, None)

    def _ensure_person_publishers(self, person_id: str) -> None:
        if person_id in self._person_body_id_pub:
            return
        base = f"{self._humans_ns}/persons/{person_id}"
        self._person_body_id_pub[person_id] = self.create_publisher(String, f"{base}/body_id", _LATCHED_QOS)
        self._person_anon_pub[person_id] = self.create_publisher(Bool, f"{base}/anonymous", _LATCHED_QOS)
        self._person_conf_pub[person_id] = LazyPublisher(self.create_publisher(Float32, f"{base}/location_confidence", _LIVE_QOS))
        self._person_eng_pub[person_id] = LazyPublisher(self.create_publisher(EngagementLevel, f"{base}/engagement_status", _LIVE_QOS))
        self._person_body_id_pub[person_id].publish(String(data=person_id))
        self._person_anon_pub[person_id].publish(Bool(data=False))

    def _on_frame(self, msg: PedestrianFrame) -> None:
        """Queue a crowd frame in place of the oldest one waiting once the queue is full."""
        self._received += 1
        self._skipped += len(self._waiting) == _MAX_WAITING
        self._waiting.append(msg)
        if not self._drawing:
            self._schedule_draw()

    def _schedule_draw(self) -> None:
        assert self.executor is not None
        self._drawing = True
        self.executor.create_task(self._draw_next)

    def _draw_next(self) -> None:
        """Draw the oldest waiting frame and leave the next one to a later turn of the executor."""
        self._drawing = False
        self._draw(self._waiting.popleft())
        if self._waiting:
            self._schedule_draw()
        now = time.monotonic()
        if now < self._report_due:
            return
        if self._skipped:
            self.get_logger().warning(f"cannot keep up with the crowd: skipped {self._skipped} of the last {self._received} frames")
        self._received = self._skipped = 0
        self._report_due = now + _SKIP_REPORT_S

    def _draw(self, msg: PedestrianFrame) -> None:
        stamp = msg.header.stamp
        parent_frame = msg.header.frame_id

        ids = list(msg.id)
        n = len(ids)
        position = np.frombuffer(msg.position, dtype=np.float64).reshape(n, 3)
        orientation = np.frombuffer(msg.orientation, dtype=np.float64).reshape(n, 4)
        linear = np.frombuffer(msg.linear, dtype=np.float64).reshape(n, 3)
        rotations = np.frombuffer(msg.body_rotations, dtype=np.float32).reshape(n, len(msg.joints), 4)
        root_offset = np.frombuffer(msg.body_root_offset, dtype=np.float32).reshape(n, 3)
        has_body = np.asarray(~np.isnan(rotations).all(axis=(1, 2)))
        joints, names, model_uris = list(msg.joints), list(msg.name), list(msg.model_uri)
        current_ids: set[str] = {self._body_id(ped_id) for ped_id in ids}

        for bid in self._frames.active_ids() - current_ids:
            self._gait.forget(self._ped_id(bid))
            self._prev_stamp_sec.pop(bid, None)
            self._destroy_body_publishers(bid)

        self._frames.sync(current_ids)
        static = self._frames.static_transforms(stamp)
        if static is not None:
            self._tf_static_pub.publish(static)

        ids_list = IdsList(ids=sorted(current_ids))
        self._bodies_tracked_pub.publish(ids_list)
        self._persons_tracked_pub.publish(ids_list)
        self._faces_tracked_pub.publish(lambda: ids_list)

        transforms: list[TransformStamped] = []
        faces: list[TransformStamped] = []

        for i, ped_id in enumerate(ids):
            bid = self._body_id(ped_id)
            model_uri = model_uris[i]
            animation_state = msg.animation_state[i]

            self._ensure_body_publishers(bid)
            self._ensure_person_publishers(bid)

            tf = self._roots.get(bid)
            if tf is None:
                tf = self._roots[bid] = TransformStamped(child_frame_id=f"body_{bid}")
            tf.header.stamp = stamp
            tf.header.frame_id = parent_frame
            tf.transform.translation.x = float(position[i, 0])
            tf.transform.translation.y = float(position[i, 1])
            if model_uri not in self._root_drop:
                self._root_drop[model_uri] = root_drop(model_uri)
            tf.transform.translation.z = float(position[i, 2]) + self._frames.foot_offset(bid) + self._root_drop[model_uri]
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = (float(v) for v in orientation[i])
            transforms.append(tf)

            if names[i]:
                alias = self._aliases.get(bid)
                if alias is None:
                    alias = self._aliases[bid] = TransformStamped()
                    alias.header.frame_id = tf.child_frame_id
                alias.header.stamp = stamp
                alias.child_frame_id = names[i]
                transforms.append(alias)

            view, joint_states = self._face_view_pub[bid], self._body_js_pub[bid]
            view_wanted, joints_wanted = view.wanted, joint_states.wanted
            bones_due = self._tf_pub.wanted and self._frames.due(bid, stamp)
            if not (bones_due or view_wanted or joints_wanted):
                positions = {}
            elif has_body[i]:
                positions = ped_positions(joints, rotations[i], root_offset[i], bid)
            else:
                now_sec = stamp.sec + stamp.nanosec * 1e-9
                prev_sec = self._prev_stamp_sec.get(bid)
                dt = (now_sec - prev_sec) if prev_sec is not None and now_sec > prev_sec else 0.1
                self._prev_stamp_sec[bid] = now_sec
                speed = math.hypot(linear[i, 0], linear[i, 1])
                positions = semantic_positions(self._gait.compute(ped_id, animation_state, speed, dt), model_uri, bid)
            if joints_wanted:
                joint_states.publisher.publish(JointState(header=Header(stamp=stamp), name=list(positions), position=list(positions.values())))
            if bones_due:
                bones = self._frames.moving_transforms(bid, positions, stamp)
                if bones is not None:
                    self._tf_pub.publisher.publish(bones)

            if view_wanted:
                face = self._face_tf(bid, tf, positions)
                if face is not None:
                    faces.extend(face)
                    view.publisher.publish(FaceView(info=self._camera_info(bid, stamp), clip_near=self._view_clip_near))

            self._person_conf_pub[bid].publish(lambda: Float32(data=1.0))
            self._person_eng_pub[bid].publish(lambda animation_state=animation_state: _engagement_level(animation_state))

        self._tf_pub.publish(lambda: TFMessage(transforms=transforms + faces if self._env_tf_remapped else transforms))
        if faces:
            self._world_tf_pub.publish(TFMessage(transforms=faces))

    def _face_tf(self, bid: str, body: TransformStamped, positions: dict[str, float]) -> list[TransformStamped] | None:
        """face_<id> in the body's parent frame and gaze_<id> under it, None while the body has no URDF."""
        chain = self._face_chain.get(bid)
        if chain is None:
            urdf = self._frames.urdf_for(bid)
            if urdf is None:
                return None
            chain = self._face_chain[bid] = FaceChain.from_urdf(urdf, bid)
        t, q = body.transform.translation, body.transform.rotation
        world = matrix_from_pose((t.x, t.y, t.z), (q.w, q.x, q.y, q.z)) @ chain.pose(positions)
        face = TransformStamped()
        face.header = body.header
        face.child_frame_id = f"face_{bid}"
        face.transform.translation.x, face.transform.translation.y, face.transform.translation.z = (float(v) for v in world[:3, 3])
        r = face.transform.rotation
        r.w, r.x, r.y, r.z = quat_from_matrix(world)
        gaze = TransformStamped()
        gaze.header.stamp = body.header.stamp
        gaze.header.frame_id = face.child_frame_id
        gaze.child_frame_id = f"gaze_{bid}"
        g = gaze.transform.rotation
        g.w, g.x, g.y, g.z = GAZE_IN_FACE
        return [face, gaze]

    def _camera_info(self, bid: str, stamp: Time) -> CameraInfo:
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = f"gaze_{bid}"
        info.width = info.height = _VIEW_SIZE
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = self._view_k
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        f, c = self._view_k[0], self._view_k[2]
        info.p = [f, 0.0, c, 0.0, 0.0, f, c, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def destroy_node(self) -> None:
        self._world_node.destroy_node()
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    spin_node(HriProducer(), executor=create_executor())


if __name__ == "__main__":
    main()
