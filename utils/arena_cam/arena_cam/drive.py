"""Interactive viewport driving: key intent in, `cmd_view` keyframes out.

Runs on a plain rclpy node owned by whatever hosts the input (the rqt panel), so
there is no asyncio bridge: publishes are synchronous, service calls fire-and-forget.
Streaming is continuous while engaged, including at rest, since the plugin hands the
camera back after ~400 ms of silence. Release is just stopping the stream.

A take is the one exception: `R` hosts a recording `CamNode` whose single segment
pulls its frames from `Driver.next_frame`, so a driven take is a scripted take.

Keyframes lead by `DRIVE_LEAD` instead of the scripted `client.LEAD`: a starved
publisher stutters at the last keyframe rather than trailing every keypress.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import math
import threading
import typing

from arena_people_msgs.msg import FaceView
from arena_runtime_msgs.msg import EnvRegistry, RobotFleet
from geometry_msgs.msg import PoseStamped
from hri_msgs.msg import IdsList
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from viewport_control_msgs.msg import ViewportView
from viewport_control_msgs.srv import (
    ViewportCapture,
    ViewportSetProjection,
    ViewportSetReferenceFrame,
    ViewportSetView,
)

from . import curves, faces, record, surfaces
from .camera import Camera
from .client import CamNode, Steered, default_reference
from .fly import Fly, Intent, Mode, View

if typing.TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import rclpy.node
    import rclpy.subscription
    import rclpy.task

    from .curves import Quat, Vec3
    from .surfaces import TargetSelection

DRIVE_LEAD = 0.03
TICK_HZ = 60.0
REDISCOVER_S = 2.0
# stop waiting for a fresh camera_pose after a frame change and carry on
RESEED_TIMEOUT = 1.0
ROBOTS_SUFFIX = "/state/robots"

REFERENCE_MODES = ("full", "yaw", "position")
# how long shutdown waits for a take to close its files
FINISH_TIMEOUT = 20.0


class _Surface:
    """One viewport surface on a host-owned node: stream publisher, clients, latest pose."""

    def __init__(self, node: rclpy.node.Node, ns: str, offset: tuple[float, float], on_pose: Callable[[], None]) -> None:
        self.ns = ns
        self.offset = offset
        self._on_new_pose = on_pose
        self.cmd_view = node.create_publisher(ViewportView, f"{ns}/viewport/cmd_view", surfaces.STREAM_QOS)
        self.set_view = node.create_client(ViewportSetView, f"{ns}/viewport/set_view")
        self.set_reference = node.create_client(ViewportSetReferenceFrame, f"{ns}/viewport/set_reference_frame")
        self.set_projection = node.create_client(ViewportSetProjection, f"{ns}/viewport/set_projection")
        self.capture = node.create_client(ViewportCapture, f"{ns}/viewport/capture")
        self.pose: tuple[Vec3, Quat] | None = None
        self.sub = node.create_subscription(PoseStamped, f"{ns}/viewport/camera_pose", self._on_pose, 10)

    def _on_pose(self, msg: PoseStamped) -> None:
        p, q = msg.pose.position, msg.pose.orientation
        self.pose = ((p.x, p.y, p.z), (q.w, q.x, q.y, q.z))
        self._on_new_pose()

    def world_pose(self) -> tuple[Vec3, Quat] | None:
        """Latest camera pose lifted back into world coords, or None if not yet seen."""
        if self.pose is None:
            return None
        (x, y, z), q = self.pose
        return ((x + self.offset[0], y + self.offset[1], z), q)

    def destroy(self, node: rclpy.node.Node) -> None:
        node.destroy_subscription(self.sub)
        node.destroy_publisher(self.cmd_view)
        for client in (self.set_view, self.set_reference, self.set_projection, self.capture):
            node.destroy_client(client)


class EntityRoster:
    """Live robot base frames (`env_0/jackal/base_link`) and pedestrian `face_<id>` frames, TF frame ids a reference can track."""

    def __init__(self, node: rclpy.node.Node) -> None:
        self._node = node
        self._subs: dict[str, object] = {}
        self._names: dict[str, list[str]] = {}

    def refresh(self) -> None:
        topics = [name for name, _types in self._node.get_topic_names_and_types()]
        for name in topics:
            if name.endswith(ROBOTS_SUFFIX) and name not in self._subs:
                self._subs[name] = self._node.create_subscription(RobotFleet, name, functools.partial(self._on_fleet, name), surfaces.ENVS_QOS)
        for name in faces.tracked_topics(topics):
            if name not in self._subs:
                self._subs[name] = self._node.create_subscription(IdsList, name, functools.partial(self._on_faces, name), 10)

    def _on_fleet(self, topic: str, msg: RobotFleet) -> None:
        self._names[topic] = [robot.descriptor.base_frame for robot in msg.robots if robot.descriptor.base_frame]

    def _on_faces(self, topic: str, msg: IdsList) -> None:
        self._names[topic] = [faces.frame(face_id) for face_id in msg.ids]

    def view_topic(self, frame: str) -> str | None:
        """The view topic of a listed `face_<id>` frame, None for any other name."""
        face_id = faces.face_id(frame)
        for topic, names in self._names.items():
            if face_id is not None and topic.endswith(faces.TRACKED_SUFFIX) and frame in names:
                return faces.view_topic(topic, face_id)
        return None

    def names(self) -> list[str]:
        return sorted({name for names in self._names.values() for name in names})


@dataclasses.dataclass
class Take:
    """Record flags of the panel. An empty `name` stamps a fresh `drive_<time>` per take."""

    start: bool = False  # record from the first cameras found, without waiting for R
    name: str = ""
    fps: float = 30.0
    force: bool = False
    lockstep: bool = False


class _Recording:
    """A scripted take whose only segment is steered by the driver: a `CamNode` on the
    host's rclpy context, run on a thread of its own."""

    def __init__(self, selection: TargetSelection, take: Take, next_frame: Callable[[float], Steered | None]) -> None:
        self.path = record.record_path(take.name or record.default_name("drive"))
        self.recorded = False
        self._thread = threading.Thread(target=lambda: asyncio.run(self._run(selection, take, next_frame)), daemon=True)
        self._thread.start()

    async def _run(self, selection: TargetSelection, take: Take, next_frame: Callable[[float], Steered | None]) -> None:
        loop = asyncio.get_running_loop()
        node = CamNode(timeline=Camera(selection).steer(next_frame), targets=selection, node_name="arena_cam_take", record=(str(self.path), take.fps), force=take.force, lockstep=take.lockstep)
        node.event_loop = loop
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        spin = loop.run_in_executor(None, executor.spin)
        try:
            self.recorded = await node.take()
        finally:
            executor.shutdown()
            await spin
            node.destroy_node()

    def done(self) -> bool:
        return not self._thread.is_alive()

    def wait(self, timeout: float) -> None:
        self._thread.join(timeout)


class Driver:
    """Drives the selected viewport surfaces from live intent. Qt-free, tick it from anywhere."""

    def __init__(self, node: rclpy.node.Node, selection: TargetSelection, *, lead: float = DRIVE_LEAD, take: Take | None = None, roster: EntityRoster | None = None) -> None:
        self._node = node
        self._roster = roster
        self._view: rclpy.subscription.Subscription | None = None
        self._view_pending = False
        self._clip_near = 0.0
        self._selection = selection
        self.lead = lead
        self._take = take or Take()
        self._autostart = self._take.start
        self._recording: _Recording | None = None
        self._stopping = False
        self._intent = Intent()
        self.fly = Fly()
        self.engaged = False
        self.entity = ""
        # the entity currently framed, empty while flying the world frame
        self.anchor = ""
        self.reference_mode = REFERENCE_MODES[0]
        self.status = ""
        self._surfaces: dict[str, _Surface] = {}
        self._env_refs: dict[int, tuple[float, float]] = {}
        # set once a reference frame exists: poses are relative to it, so they stop localizing
        self._referenced = False
        self._pose_seq = 0
        self._reseed_at: int | None = None
        self._reseed_wait = 0.0
        self._stills: Path | None = None
        node.create_subscription(EnvRegistry, surfaces.ENVS_TOPIC, self._on_envs, surfaces.ENVS_QOS)
        self.rediscover()

    # discovery ------------------------------------------------------------

    @property
    def namespaces(self) -> list[str]:
        return sorted(self._surfaces)

    def rediscover(self) -> None:
        """Sync the surface set with the live graph, keeping existing handles."""
        names = [name for name, _types in self._node.get_service_names_and_types()]
        found = dict(surfaces.find_targets(names, self._selection, self._env_refs))
        for ns in list(self._surfaces):
            if ns not in found:
                self._surfaces.pop(ns).destroy(self._node)
        for ns, offset in found.items():
            if ns in self._surfaces:
                self._surfaces[ns].offset = offset
            else:
                self._surfaces[ns] = _Surface(self._node, ns, offset, self._bump_pose)

    def _bump_pose(self) -> None:
        self._pose_seq += 1

    def _on_envs(self, msg: EnvRegistry) -> None:
        self._env_refs = surfaces.env_refs(msg)
        for ns, surface in self._surfaces.items():
            env_id = surfaces.env_id_from_ns(ns)
            if env_id is not None:
                surface.offset = self._env_refs.get(env_id, surface.offset)

    # engagement -----------------------------------------------------------

    def engage(self) -> None:
        """Take the camera, adopting wherever the user left it."""
        if self.engaged:
            return
        self._claim_world()
        if not self.anchor:
            pose = self.world_pose()
            if pose is not None:
                self.fly.seed(*pose)
            else:
                # nothing to imitate yet, hold the stream until a camera_pose lands
                self._reseed_at = self._pose_seq + 1
                self._reseed_wait = 0.0
        self.engaged = True

    def release(self) -> None:
        """Stop publishing: the plugin hands the camera back to its own controls."""
        self.engaged = False
        self.fly.stop()

    def mirror(self) -> None:
        """Track the live camera while it is not ours, so the readout and a capture stay true.

        Only in the world frame: `camera_pose` is published in world coords, which cannot
        be mapped back into an entity reference without that entity's pose.
        """
        if self.engaged or self._referenced:
            return
        pose = self.world_pose()
        if pose is not None:
            self.fly.seed(*pose)

    def world_pose(self) -> tuple[Vec3, Quat] | None:
        """A pose to adopt, preferring the sim camera (`/arena` sorts ahead of the envs)."""
        for ns in sorted(self._surfaces):
            pose = self._surfaces[ns].world_pose()
            if pose is not None:
                return pose
        return None

    # driving --------------------------------------------------------------

    def tick(self, dt: float, intent: Intent) -> tuple[Vec3, Quat, float] | None:
        """Integrate one frame and stream it, or mirror the live camera. None when not driving."""
        if self._recording is not None:
            # the take pulls its frames through next_frame, one frame period each
            self._intent = intent
            return None
        if not self._surfaces:
            return None
        if not self.engaged:
            self.mirror()
            return None
        if self._reseed_at is not None:
            self._reseed_wait += dt
            if self._pose_seq < self._reseed_at and self._reseed_wait < RESEED_TIMEOUT:
                return None
            pose = self.world_pose()
            if pose is not None:
                self.fly.seed(*pose)
            self._reseed_at = None
        pos, quat, fov = self.fly.tick(dt, intent)
        self._stream(pos, quat, fov)
        return pos, quat, fov

    def _stream(self, pos: Vec3, quat: Quat, fov: float) -> None:
        stamp = (self._node.get_clock().now() + Duration(seconds=self.lead)).to_msg()
        for surface in self._surfaces.values():
            msg = ViewportView()
            msg.target_time = stamp
            msg.pose = surfaces.ros_pose(self._local(surface, pos), quat)
            msg.world_orientation = False
            msg.fov = float(fov)
            msg.clip_near = self._clip_near
            surface.cmd_view.publish(msg)

    def _local(self, surface: _Surface, pos: Vec3) -> Vec3:
        return pos if self._referenced else surfaces.localize(surface.offset, pos)

    # commands -------------------------------------------------------------

    def command(self, name: str) -> None:
        """Dispatch one tapped key. Unknown labels are ignored."""
        if name == "tab":
            self.fly.toggle_mode()
        elif name == "f":
            self.frame()
        elif name == "shift+f":
            self.cycle_reference_mode()
        elif name == "h":
            self.to_world()
        elif name == "1":
            self.fly.canonical(View.FRONT)
        elif name == "3":
            self.fly.canonical(View.RIGHT)
        elif name == "7":
            self.fly.canonical(View.TOP)
        elif name == "space":
            self.fly.stop()
        elif name == "p":
            self.grab_still()
        elif name == "r":
            self.toggle_recording()

    def frame(self) -> None:
        """Orbit the target entity in its own frame, so the camera follows it. A face is looked through instead."""
        if not self.entity:
            self.status = "no target entity selected"
            return
        self._drop_view()
        view = self._roster.view_topic(self.entity) if self._roster is not None else None
        if view is not None:
            self._look_through(view)
            return
        self._call_reference(self.entity, None, self.reference_mode)
        self.anchor = self.entity
        self.fly.frame((0.0, 0.0, 0.0), self.fly.radius)
        self.status = f"framing {self.entity} ({self.reference_mode})"

    def _look_through(self, view: str) -> None:
        """Fly from the face origin along its view axis, the face's frame as full reference."""
        self._view = self._node.create_subscription(FaceView, view, self._on_view, 10)
        self._view_pending = True
        self._call_reference(self.entity, None, "full")
        self.anchor = self.entity
        self.fly.set_mode(Mode.FLY)
        self.fly.seed((0.0, 0.0, 0.0), curves.look_at_quat((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
        self.status = f"looking through {self.entity}, waiting for its view"

    def _on_view(self, msg: FaceView) -> None:
        if self._view_pending:
            self._view_pending = False
            self.fly.fov = faces.fov(msg)
            self._clip_near = msg.clip_near
            self.status = f"looking through {self.anchor}, fov {math.degrees(self.fly.fov):.0f} deg"

    def _drop_view(self) -> None:
        if self._view is not None:
            self._node.destroy_subscription(self._view)
            self._view = None
            self._clip_near = -1.0

    def cycle_reference_mode(self) -> None:
        index = REFERENCE_MODES.index(self.reference_mode)
        self.reference_mode = REFERENCE_MODES[(index + 1) % len(REFERENCE_MODES)]
        if self.anchor:
            self.frame()
        else:
            self.status = f"reference mode {self.reference_mode}"

    def to_world(self) -> None:
        """Drop the entity anchor, holding the camera where it is."""
        # carry the live world pose across the swap: the plugin would otherwise compose the
        # last entity-local keyframe against the world origin and teleport there
        pose = self.world_pose()
        self._call_reference("", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), "full")
        self._drop_view()
        self.anchor = ""
        if pose is not None:
            self.fly.seed(*pose)
        else:
            self._reseed_at = self._pose_seq + 1
            self._reseed_wait = 0.0
        self.status = "world frame"

    def grab_still(self) -> None:
        """Capture the current view to a PPM in the screenshots dir."""
        surface = self._surfaces[self.namespaces[0]] if self._surfaces else None
        if surface is None or not (surface.capture.service_is_ready() and surface.set_reference.service_is_ready()):
            self.status = "capture service unavailable"
            return
        pos, quat, fov = self.fly.pose()
        req = ViewportCapture.Request()
        req.pose = surfaces.ros_pose(self._local(surface, pos), quat)
        req.world_orientation = False
        req.fov = float(fov)
        req.clip_near = self._clip_near
        if self._referenced:
            surface.capture.call_async(req).add_done_callback(self._on_still)
        else:
            surface.set_reference.call_async(default_reference()).add_done_callback(lambda _: surface.capture.call_async(req).add_done_callback(self._on_still))

    # recording ------------------------------------------------------------

    @property
    def recording(self) -> bool:
        return self._recording is not None

    def toggle_recording(self) -> None:
        if self._recording is not None:
            self.stop_recording()
            return
        if not self._surfaces:
            self.status = "no viewport cameras to record"
            return
        try:
            self._recording = _Recording(self._selection, self._take, self.next_frame)
        except FileNotFoundError as e:
            self.status = str(e)
            return
        self._claim_world()
        self._stopping = False
        self.status = f"recording to {self._recording.path.parent}, R stops"

    def stop_recording(self) -> None:
        """Ask the take to end, `record_tick` reaps it once the files are closed."""
        self._stopping = True

    def next_frame(self, dt: float) -> Steered | None:
        """The take's pose source: fly one frame period on the held keys, None ends the take."""
        if self._stopping:
            return None
        pos, quat, fov = self.fly.tick(dt, self._intent)
        return Steered(pos, quat, fov, self._referenced, self._clip_near)

    def finish_recording(self) -> None:
        """Blocking stop for host shutdown: the files close and a lockstep hold is released."""
        if self._recording is not None:
            self._stopping = True
            self._recording.wait(FINISH_TIMEOUT)
            self.record_tick()

    def record_tick(self) -> None:
        if self._autostart and self._surfaces:
            self._autostart = False
            self.toggle_recording()
        if self._recording is not None and self._recording.done():
            self.status = f"saved to {self._recording.path.parent}" if self._recording.recorded else "nothing recorded, see the log"
            self._recording = None

    def _on_still(self, future: rclpy.task.Future) -> None:
        result = future.result()
        if result is None or not result.success:
            self.status = f"capture failed: {result.message if result is not None else 'no response'}"
            return
        if self._stills is None:
            self._stills = record.screenshots_dir()
            self._stills.mkdir(parents=True, exist_ok=True)
        path = record.next_still(self._stills)
        path.write_bytes(record.encode_ppm(result.image))
        self.status = f"captured {path}"

    def _claim_world(self) -> None:
        """Drop the reference an earlier client left, poses are world ones until this driver sets its own."""
        if self._referenced:
            return
        for surface in self._surfaces.values():
            if surface.set_reference.service_is_ready():
                surface.set_reference.call_async(default_reference())

    def _call_reference(self, entity: str, pose: tuple[Vec3, Quat] | None, mode: str) -> None:
        for surface in self._surfaces.values():
            if not surface.set_reference.service_is_ready():
                continue
            req = ViewportSetReferenceFrame.Request()
            req.entity = entity
            req.has_pose = pose is not None
            if pose is not None:
                # authored in world coords, so it localizes once here
                req.pose = surfaces.ros_pose(surfaces.localize(surface.offset, pose[0]), pose[1])
            req.mode = surfaces.REFERENCE_MODES[mode]
            surface.set_reference.call_async(req)
        self._referenced = True

    # readout --------------------------------------------------------------

    def summary(self) -> str:
        pos, _quat, fov = self.fly.pose()
        fwd = self.fly.forward_vec()
        where = f"pos {pos[0]:.1f} {pos[1]:.1f} {pos[2]:.1f}"
        aim = f"dir {fwd[0]:.2f} {fwd[1]:.2f} {fwd[2]:.2f}"
        fov_text = "sim" if fov <= 0.0 else f"{fov:.2f}"
        rec = " | REC" if self.recording else ""
        return f"{where} | {aim} | fov {fov_text} | {self.anchor or 'world'} | {len(self._surfaces)} cam{rec}"
