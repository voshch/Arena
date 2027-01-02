"""Assistive devices pedestrians hold, posed on the rendered skeleton and projected on the ground."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import attrs
import numpy as np
import shapely
import yaml
from arena_people_msgs.msg import HeldDevice, Pedestrian, PedestrianFrame
from arena_simulation_setup.shared.body import SEMANTIC_DOFS
from geometry_msgs.msg import Point32

from arena_runtime.humans.hands import Grip, palm_frame

KINDS = (HeldDevice.CANE, HeldDevice.ROLLATOR, HeldDevice.WALKING_FRAME, HeldDevice.IV_STAND)
_SEMANTIC = frozenset(SEMANTIC_DOFS)
_NONE = np.empty((0, 2))


@attrs.frozen
class DeviceSpec:
    """An agent type's `device:` block: the prop bone its character carries, or the object model held in both hands."""

    kind: str
    bone: str = ""
    model: str = ""

    @classmethod
    def parse(cls, raw: object) -> DeviceSpec:
        if not isinstance(raw, Mapping) or raw.get("kind") not in KINDS or set(raw) - {"kind", "bone", "model"}:
            raise ValueError(f"device: {{kind: {' | '.join(KINDS)}, bone: <prop bone> | model: <object held in both hands>}}, got {raw!r}")
        if bool(raw.get("bone")) == bool(raw.get("model")):
            raise ValueError(f"device: needs exactly one of bone and model, got {raw!r}")
        return cls(str(raw["kind"]), str(raw.get("bone", "")), str(raw.get("model", "")))


def bundle_of(model_uri: str) -> Path:
    """The character bundle of an actor SDF path (`<bundle>/<name>.sdf` or `<bundle>/rig/<name>.sdf`)."""
    parent = Path(model_uri).parent
    return parent.parent if parent.name == "rig" else parent


def box_footprint(bounding_box: Sequence[Sequence[float]], face: str) -> tuple[float, float, float, float]:
    """(length along the heading, width, center ahead of and left of the origin) of a model's box, its front on the heading."""
    from arena_assets.impl import Face

    yaw = math.remainder(math.radians(Face(face).angle + 180.0), math.tau)
    c, s = round(math.cos(yaw)), round(math.sin(yaw))
    if abs(c) + abs(s) != 1:
        raise ValueError(f"face {face!r}: a held box's front must lie along a model axis")
    (x0, x1), (y0, y1) = bounding_box[0], bounding_box[1]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    length, width = (x1 - x0, y1 - y0) if c else (y1 - y0, x1 - x0)
    return length, width, c * cx + s * cy, -s * cx + c * cy


class HeldBody:
    """A character posed as the simulators draw it, with the ground outline of the device its type holds."""

    def __init__(self, bundle: Path, spec: DeviceSpec) -> None:
        from arena_simulation_setup.shared.actor_pose import ActorPose
        from scipy.spatial import ConvexHull

        from arena_assets.utils.human import read_skin

        self.kind = spec.kind
        self._actor = ActorPose(bundle)
        self._bone = -1
        if spec.bone:
            if spec.bone not in self._actor.bone_names:
                raise ValueError(f"{bundle.name} has no prop bone {spec.bone!r}")
            skin = read_skin(self._actor.skin)
            points = np.array([p for p, owner in zip(skin.points, skin.dominant, strict=True) if owner == spec.bone])
            local = (skin.inverse_binds[spec.bone] @ np.c_[points, np.ones(len(points))].T).T[:, :3]
            self._hull = local[ConvexHull(local).vertices]
            self._bone = self._actor.bone_names.index(spec.bone)
        else:
            from arena_simulation_setup.tree.assets.Object import ObjectIdentifier

            annotation = yaml.safe_load((Path(asyncio.run(ObjectIdentifier.parse(spec.model).resolve_path())) / "annotation.yaml").read_text())
            self._box = box_footprint(annotation["bounding_box"], str(annotation.get("face", "+x")))

    def footprint(self, angles: Mapping[str, float], hold: Mapping[str, Grip]) -> np.ndarray:
        """Ground outline (N, 2) of the device in the body frame (x forward, y left) at the pose's semantic angles, empty when it cannot be posed."""
        angles = {k: v for k, v in angles.items() if k in _SEMANTIC}
        if self._bone >= 0:
            R, P, _ = self._actor.bone_worlds(angles)
            points = (self._hull @ R[self._bone].T + P[self._bone])[:, :2]
            if not np.isfinite(points).all():
                return _NONE
            hull = shapely.MultiPoint(points).convex_hull
            return np.asarray(hull.exterior.coords)[:-1] if isinstance(hull, shapely.Polygon) else _NONE
        if not hold:
            return _NONE
        positions = self._actor.positions(angles)
        mx, my = np.mean([palm_frame(positions, side).grip(grip.radius, grip.angle) for side, grip in hold.items()], axis=0)[:2]
        length, width, ahead, left = self._box
        return np.array([(mx + ahead + u * length / 2, my + left + v * width / 2) for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


PUSH_AHEAD = 0.715  # m, humansim's PushFormation.handle_offset
_ARM = ("y_collar", "p_collar", "y_shoulder", "p_shoulder", "r_shoulder", "elbow", "r_wrist", "wrist", "d_wrist")


def push_handles(chair: Path) -> tuple[float, float, float]:
    """Middle of a wheelchair bundle's push handles: x in the rider's frame, distance from the middle line, height over the ground."""
    from arena_simulation_setup.shared.actor_pose import ActorPose

    from arena_assets.utils.human import read_skin

    actor = ActorPose(chair)
    skin = read_skin(actor.skin)
    points = np.array(skin.points)
    wheels = points[np.isin(skin.dominant, [driver.bone for driver in actor.rig.drivers])]
    above = points[points[:, 2] > wheels[:, 2].max()]
    handles = above[above[:, 0] < above[:, 0].min() + 0.09]
    x, y, z = (handles.min(axis=0) + handles.max(axis=0)) / 2
    return float(x), float(np.abs(handles[:, 1]).mean()), float(z - wheels[:, 2].min())


def push_arms(pusher: Path, chair: Path, pose: Mapping[str, float], hold: Mapping[str, Grip]) -> dict[str, float]:
    """What to add to the arm angles of `pose` so that this character's hands lie on this chair's push handles."""
    from arena_simulation_setup.shared.actor_pose import ActorPose
    from scipy.optimize import least_squares

    actor = ActorPose(pusher)
    x, half, height = push_handles(chair)
    shift: dict[str, float] = {}
    for side, grip in hold.items():
        names = [f"{side}_{dof}" for dof in _ARM]
        target = np.array([PUSH_AHEAD + x, half if side == "l" else -half, height])
        low = [0.2 - pose[name] if name.endswith("elbow") else -0.3 if name.endswith("collar") else -1.2 for name in names]
        axis = palm_frame(actor.positions(pose), side).axis(grip.angle)

        def miss(delta: np.ndarray, side: str = side, grip: Grip = grip, names: list[str] = names, target: np.ndarray = target, axis: np.ndarray = axis) -> np.ndarray:
            palm = palm_frame(actor.positions({**pose, **{name: pose.get(name, 0.0) + d for name, d in zip(names, delta, strict=True)}}), side)
            return np.concatenate([20.0 * (palm.grip(grip.radius, grip.angle) - target), 0.5 * (palm.axis(grip.angle) - axis), 0.1 * delta])

        shift.update(zip(names, least_squares(miss, np.zeros(len(names)), bounds=(low, 1.2)).x.tolist(), strict=True))
    return shift


class HeldBodies:
    """HeldBody per (bundle, device) and push_arms per (pusher, chair), loaded off the publish path: a pedestrian holds no device and keeps its plain arms until they are loaded."""

    def __init__(self, warn: Callable[[str], object]) -> None:
        self._loads: dict[tuple, Future] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="held_bodies")
        self._warn = warn
        self._warned: set[tuple] = set()

    def get(self, model_uri: str, spec: DeviceSpec) -> HeldBody | None:
        bundle = bundle_of(model_uri)
        return self._loaded((str(bundle), spec), f"{bundle.name}: {spec.kind} rejected (%s), it holds none", HeldBody, bundle, spec)

    def push_arms(self, pusher_uri: str, chair_uri: str, pose: Mapping[str, float], hold: Mapping[str, Grip]) -> dict[str, float]:
        pusher, chair = bundle_of(pusher_uri), bundle_of(chair_uri)
        return self._loaded((str(pusher), str(chair)), f"{pusher.name}: hands stay off the handles of {chair.name} (%s)", push_arms, pusher, chair, pose, hold) or {}

    def _loaded[T](self, key: tuple, rejected: str, load: Callable[..., T], *args: object) -> T | None:
        future = self._loads.get(key)
        if future is None:
            self._loads[key] = self._pool.submit(load, *args)
            return None
        if not future.done():
            return None
        if (error := future.exception()) is not None:
            if key not in self._warned:
                self._warned.add(key)
                self._warn(rejected % error)
            return None
        return future.result()


def place(ped: Pedestrian, kind: str, outline: np.ndarray, yaw: float) -> None:
    """Write a body-frame ground outline into `ped.device` at the pedestrian's pose."""
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = ped.pose.position.x, ped.pose.position.y
    ped.device.kind = kind
    ped.device.footprint = [Point32(x=float(x + c * u - s * v), y=float(y + s * u + c * v), z=0.0) for u, v in outline]


def shift(device: HeldDevice, dx: float, dy: float) -> None:
    for point in device.footprint:
        point.x, point.y = point.x + dx, point.y + dy


def frame_shapes(frame: PedestrianFrame, default_radius: float) -> list[tuple[shapely.Geometry | None, shapely.Polygon | None]]:
    """(body disc, device outline) of every frame row, None for a part it lacks or whose pose is not finite."""
    n = len(frame.id)
    xy = np.frombuffer(frame.position, dtype=np.float64).reshape(n, 3)[:, :2]
    radius = np.frombuffer(frame.radius, dtype=np.float32)
    footprint = np.frombuffer(frame.device_footprint, dtype=np.float32).reshape(-1, 3)[:, :2]
    offset = frame.device_offset
    bodies = np.full(n, None, dtype=object)
    placed = np.isfinite(xy).all(axis=1)
    bodies[placed] = shapely.buffer(shapely.points(xy[placed]), np.where(radius > 0.0, radius.astype(np.float64), default_radius)[placed], quad_segs=16)
    devices: list[shapely.Polygon | None] = [None] * n
    for i, kind in enumerate(frame.device_kind):
        if kind and offset[i + 1] - offset[i] >= 3 and np.isfinite(outline := footprint[offset[i] : offset[i + 1]]).all():
            devices[i] = shapely.Polygon(outline)
    return list(zip(bodies.tolist(), devices, strict=True))
