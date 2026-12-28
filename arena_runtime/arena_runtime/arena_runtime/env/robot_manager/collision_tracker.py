from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import arena_people_msgs.msg
import arena_robots_msgs.msg
import geometry_msgs.msg
import nav2_msgs.msg
import numpy as np
import shapely
import shapely.affinity
import std_msgs.msg
import visualization_msgs.msg as viz
from arena_rclpy_mixins.lazy import LazyPublisher
from arena_rclpy_mixins.shared import Namespace
from arena_rclpy_mixins.Time import Time, TimeNode
from arena_robots.caps import PolygonSpec
from builtin_interfaces.msg import Duration
from rclpy.parameter import Parameter

from arena_runtime.env.collision_grid import Cell, CollisionGrid
from arena_runtime.humans.devices import frame_shapes

if TYPE_CHECKING:
    from arena_runtime.env.environment_manager import EnvironmentManager
    from arena_runtime.env.robot_manager.robot_manager import RobotManager


class _Ped(NamedTuple):
    name: str
    x: float
    y: float
    device_kind: str
    feet_z: float
    agent_type: str


_ACTION_CODES: dict[str | None, int] = {
    None: 0,
    'stop': 1,
    'slowdown': 2,
    'approach': 3,
    'limit': 4,
}

_RED = std_msgs.msg.ColorRGBA(r=0.9, g=0.1, b=0.1, a=1.0)
_GREY = std_msgs.msg.ColorRGBA(r=0.55, g=0.6, b=0.65, a=1.0)
_DEVICE = std_msgs.msg.ColorRGBA(r=0.1, g=0.45, b=0.95, a=1.0)
_CONTACT = std_msgs.msg.ColorRGBA(r=0.95, g=0.1, b=0.1, a=0.6)

_CELL_KINDS: dict[Cell, str] = {
    Cell.MAP: arena_robots_msgs.msg.CollisionEvent.KIND_STATIC,
    Cell.WALL: arena_robots_msgs.msg.CollisionEvent.KIND_WALL,
    Cell.STATIC: arena_robots_msgs.msg.CollisionEvent.KIND_STATIC,
}

_RELEASE_GAP_M = 0.01


def overflies(drone_bottom: float, ped_feet_z: float, head_height: float) -> bool:
    """Whether the bottom of the drone is at or above the pedestrian's head."""
    return drone_bottom >= ped_feet_z + head_height


class CollisionTrackerNode(TimeNode):
    """Separate Node, same process, same executor as the env node.

    Reads RobotManager.pose + EnvironmentManager.collision_grid. The footprint
    defines a collision: it feeds `collision_events` and the robot manager's
    collision callback. Pedestrians are their body disc and held device on
    the ground. The cap polygons only feed `collision_monitor_state`. Tick
    timer uses sim time, so it is gated during pauses.
    """

    def __init__(
        self,
        robot_manager: RobotManager,
        polygons: dict[str, PolygonSpec],
        *,
        rate_hz: float = 10.0,
        default_pedestrian_radius: float = 0.3,
        footprint: list[list[float]] | None = None,
    ):
        for name, spec in polygons.items():
            if spec.type == 'circle' and spec.radius is None:
                raise ValueError(f'collision_tracker: polygon {name!r}: circle without a radius')
        super().__init__(
            'collision_tracker',
            namespace=str(robot_manager.namespace),
            use_global_arguments=False,
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )

        self._rm = robot_manager
        self._env: EnvironmentManager = robot_manager._environment_manager
        self._default_peds_radius = default_pedestrian_radius
        self._peds_msg: arena_people_msgs.msg.PedestrianFrame | None = None
        self._shapes: tuple[list[_Ped], np.ndarray] | None = None

        self._drone_height = robot_manager.caps.body.height if robot_manager.is_drone else None
        self._head_heights: dict[str, float | None] = {}

        self._poly_cache: dict[str, dict] = {}
        for name, spec in polygons.items():
            if spec.type == 'polygon':
                if spec.points is None or len(spec.points) < 3:
                    self.get_logger().warning(f'collision_tracker: skipping polygon {name!r}: fewer than 3 points')
                    continue
                self._poly_cache[name] = {
                    'type': 'polygon',
                    'shapely': shapely.Polygon(spec.points),
                    'action_code': _ACTION_CODES.get(spec.action_type, 0),
                }
            else:
                self._poly_cache[name] = {
                    'type': 'circle',
                    'R_c': spec.radius,
                    'action_code': _ACTION_CODES.get(spec.action_type, 0),
                }

        self._footprint_base: shapely.Polygon | None = None
        if footprint is not None and len(footprint) >= 3:
            self._footprint_base = shapely.Polygon(footprint)
        # None while a reset is in flight
        self._valid_after: Time | None = None
        self._contact: tuple[Cell, str] | None = None

        self._pub_state: LazyPublisher[nav2_msgs.msg.CollisionMonitorState] = LazyPublisher(self.create_publisher(nav2_msgs.msg.CollisionMonitorState, 'collision_monitor_state', 10))
        self._pub_events = None if self._footprint_base is None else self.create_publisher(arena_robots_msgs.msg.CollisionEvents, 'collision_events', 10)
        self._pub_markers: LazyPublisher[viz.MarkerArray] = LazyPublisher(self.create_publisher(viz.MarkerArray, 'collision_markers', 10))
        self._marker_ids: dict[tuple[str, str], int] = {}
        env_ns = Namespace(robot_manager.node.get_namespace())
        self._sub_peds = self.create_subscription(
            arena_people_msgs.msg.PedestrianFrame,
            str(env_ns('arena_peds')),
            self._on_peds,
            10,
        )
        self._sub_reset_start = self.create_subscription(std_msgs.msg.Empty, str(env_ns('reset_start')), self._on_reset_start, 1)
        self._sub_reset_end = self.create_subscription(std_msgs.msg.Empty, str(env_ns('reset_end')), self._on_reset_end, 1)
        self._timer = self.create_timer(1.0 / rate_hz, self._tick)

    def _on_peds(self, msg: arena_people_msgs.msg.PedestrianFrame):
        self._peds_msg = msg
        self._shapes = None

    def _on_reset_start(self, _msg: std_msgs.msg.Empty):
        self._valid_after = None

    def _on_reset_end(self, _msg: std_msgs.msg.Empty):
        self._peds_msg = None
        self._marker_ids.clear()
        self._shapes = None
        self._contact = None
        self._valid_after = self.sim_time

    def _robot_polygon(self, entry: dict, rx: float, ry: float, rth: float) -> shapely.Polygon:
        if entry['type'] == 'polygon':
            poly = shapely.affinity.rotate(entry['shapely'], rth, origin=(0, 0), use_radians=True)
            return shapely.affinity.translate(poly, xoff=rx, yoff=ry)
        return shapely.Point(rx, ry).buffer(entry['R_c'])

    def _monitor_state(self, rx: float, ry: float, rth: float, drone_bottom: float | None = None) -> nav2_msgs.msg.CollisionMonitorState:
        grid = self._env.collision_grid
        polygons_hit: dict[str, int] = {}
        for name, entry in self._poly_cache.items():
            robot_poly = self._robot_polygon(entry, rx, ry, rth)
            if (grid is not None and grid.hit(robot_poly) is not None) or self._hits_pedestrian(robot_poly, drone_bottom):
                polygons_hit[name] = entry['action_code']

        state = nav2_msgs.msg.CollisionMonitorState()
        if polygons_hit:
            name, code = min(polygons_hit.items(), key=lambda kv: (1 if kv[1] == 0 else 0, kv[1]))
            state.polygon_name = name
            state.action_type = code
        else:
            state.polygon_name = ''
            state.action_type = 0
        return state

    def _tick(self):
        stamped = self._rm.pose_stamped
        if stamped is None:
            return
        pose, stamp = stamped
        if self._valid_after is None or Time.from_rclpy(stamp) <= self._valid_after:
            return

        rx, ry, rth = pose.to_2d()

        grid = self._env.collision_grid
        statics = self._env.static_polygons

        drone_bottom = self._drone_bottom(pose.position.z)
        self._pub_state.publish(lambda: self._monitor_state(rx, ry, rth, drone_bottom))

        if self._footprint_base is None or self._pub_events is None:
            return

        footprint = shapely.affinity.translate(
            shapely.affinity.rotate(self._footprint_base, rth, origin=(0, 0), use_radians=True),
            xoff=rx,
            yoff=ry,
        )
        events: list[arena_robots_msgs.msg.CollisionEvent] = []

        hit = self._static_contact(grid, footprint, self._env.door_leaves(self._rm.floor_z))
        if hit is not None:
            cell, obstacle_id = hit
            static = statics.get(obstacle_id)
            ev = arena_robots_msgs.msg.CollisionEvent()
            ev.kind = _CELL_KINDS[cell]
            ev.obstacle_id = obstacle_id
            ev.distance = 0.0
            ev.obstacle_position = geometry_msgs.msg.Point(x=rx, y=ry, z=0.0) if static is None else geometry_msgs.msg.Point(x=float(static.centroid.x), y=float(static.centroid.y), z=0.0)
            events.append(ev)

        peds, shapes, touched = self._pedestrian_contacts(footprint, drone_bottom)
        for row in np.flatnonzero(touched.any(axis=0)).tolist():
            p = peds[row]
            if touched[0, row]:
                events.append(self._event(arena_robots_msgs.msg.CollisionEvent.KIND_PEDESTRIAN, p.name, p.x, p.y))
            if touched[1, row]:
                touch = footprint.intersection(shapes[1, row]).centroid
                events.append(self._event(arena_robots_msgs.msg.CollisionEvent.KIND_DEVICE, p.name, touch.x, touch.y, p.device_kind))

        self._pub_markers.publish(lambda: self._markers(footprint, events))

        evmsg = arena_robots_msgs.msg.CollisionEvents()
        evmsg.header.stamp = self.sim_time.to_msg()
        evmsg.header.frame_id = 'map'
        evmsg.events = events
        self._pub_events.publish(evmsg)

        if events:
            self._rm.report_collision()

    def _static_contact(self, grid: CollisionGrid | None, footprint: shapely.Polygon, doors: dict[str, shapely.Geometry]) -> tuple[Cell, str] | None:
        """The static geometry or door leaf in contact, held until the footprint is `_RELEASE_GAP_M` clear of it."""
        hit = grid.hit(footprint, doors) if grid is not None else None
        if hit is None and grid is not None and self._contact is not None:
            near = grid.hit(footprint.buffer(_RELEASE_GAP_M), doors)
            hit = near if near == self._contact else None
        self._contact = hit
        return hit

    def _markers(self, footprint: shapely.Polygon, events: list[arena_robots_msgs.msg.CollisionEvent]) -> viz.MarkerArray:
        """The robot footprint and the held devices on the ground, red while touched, and a red column at each contact."""
        stamp = self.sim_time.to_msg()
        touched = {ev.obstacle_id for ev in events if ev.kind == arena_robots_msgs.msg.CollisionEvent.KIND_DEVICE}

        def marker(ns: str, mid: int, kind: int, scale: tuple[float, float, float]) -> viz.Marker:
            m = viz.Marker(ns=ns, id=mid, type=kind, action=viz.Marker.ADD)
            m.header.frame_id, m.header.stamp = 'map', stamp
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = scale
            return m

        def ring(geom: shapely.Polygon) -> list[geometry_msgs.msg.Point]:
            coords = list(geom.exterior.coords)
            return [geometry_msgs.msg.Point(x=float(a[0]), y=float(a[1]), z=0.03) for pair in zip(coords, coords[1:], strict=False) for a in pair]

        robot = marker('footprint', 0, viz.Marker.LINE_LIST, (0.03, 0.0, 0.0))
        robot.points = ring(footprint)
        robot.color = _RED if events else _GREY
        devices = marker('devices', 0, viz.Marker.LINE_LIST, (0.025, 0.0, 0.0))
        points: list[geometry_msgs.msg.Point] = []
        colors: list[std_msgs.msg.ColorRGBA] = []
        peds, shapes = self._pedestrian_shapes()
        for p, device in zip(peds, shapes[1], strict=True):
            if device is not None:
                outline = ring(device)
                points.extend(outline)
                colors.extend([_RED if p.name in touched else _DEVICE] * len(outline))
        devices.points, devices.colors, devices.color = points, colors, _DEVICE
        if not devices.points:
            devices.action = viz.Marker.DELETE
        out = [robot, devices]
        for ev in events:
            if ev.kind not in (arena_robots_msgs.msg.CollisionEvent.KIND_DEVICE, arena_robots_msgs.msg.CollisionEvent.KIND_PEDESTRIAN):
                continue
            mid = self._marker_ids.setdefault((ev.kind, ev.obstacle_id), len(self._marker_ids))
            column = marker('contacts', mid, viz.Marker.CYLINDER, (0.16, 0.16, 1.2))
            column.pose.position = geometry_msgs.msg.Point(x=ev.obstacle_position.x, y=ev.obstacle_position.y, z=0.6)
            column.color = _CONTACT
            column.lifetime = Duration(sec=1)
            out.append(column)
        return viz.MarkerArray(markers=out)

    @staticmethod
    def _event(kind: str, name: str, x: float, y: float, device: str = "") -> arena_robots_msgs.msg.CollisionEvent:
        return arena_robots_msgs.msg.CollisionEvent(kind=kind, obstacle_id=name, distance=0.0, obstacle_position=geometry_msgs.msg.Point(x=float(x), y=float(y), z=0.0), device=device)

    def _pedestrian_shapes(self) -> tuple[list[_Ped], np.ndarray]:
        """The pedestrians of the latest message and their (body discs, held devices), None for a part one lacks, built once per message."""
        shapes = self._shapes
        if shapes is None:
            frame = self._peds_msg
            if frame is None:
                shapes = [], np.empty((2, 0), dtype=object)
            else:
                xyz = np.frombuffer(frame.position, dtype=np.float64).reshape(-1, 3).tolist()
                columns = np.empty((2, len(xyz)), dtype=object)
                for row, parts in enumerate(frame_shapes(frame, self._default_peds_radius)):
                    columns[:, row] = parts
                rows = zip(frame.name, xyz, frame.device_kind, frame.agent_type, strict=True)
                peds = [_Ped(name, x, y, device, z, agent_type) for name, (x, y, z), device, agent_type in rows]
                shapes = peds, columns
            self._shapes = shapes
        return shapes

    def _drone_bottom(self, base_z: float) -> float | None:
        # The point drone's collision sphere is centred at its base frame.
        return None if self._drone_height is None else base_z - self._drone_height / 2.0

    def _overflies(self, ped: _Ped, drone_bottom: float) -> bool:
        if ped.agent_type not in self._head_heights:
            from arena_humansim.body import agent_body

            try:
                self._head_heights[ped.agent_type] = agent_body(ped.agent_type).head_height_m
            except ValueError as exc:
                self.get_logger().warning(f"Using planar collision for pedestrian type {ped.agent_type!r}: {exc}")
                self._head_heights[ped.agent_type] = None
        height = self._head_heights[ped.agent_type]
        return height is not None and overflies(drone_bottom, ped.feet_z, height)

    def _pedestrian_contacts(self, poly: shapely.Polygon, drone_bottom: float | None) -> tuple[list[_Ped], np.ndarray, np.ndarray]:
        peds, shapes = self._pedestrian_shapes()
        touched = shapely.intersects(poly, shapes)
        if drone_bottom is not None:
            for row in np.flatnonzero(touched.any(axis=0)).tolist():
                if self._overflies(peds[row], drone_bottom):
                    touched[:, row] = False
        return peds, shapes, touched

    def _hits_pedestrian(self, poly: shapely.Polygon, drone_bottom: float | None = None) -> bool:
        _, _, touched = self._pedestrian_contacts(poly, drone_bottom)
        return bool(touched.any())

    def crowded(self, margin: float) -> bool:
        """Whether an obstacle, a pedestrian or another robot is within `margin` metres of the footprint, or that is unknown."""
        pose = self._rm.pose
        grid = self._env.collision_grid
        if pose is None or grid is None or self._footprint_base is None:
            return True
        x, y, yaw = pose.to_2d()
        if not all(map(math.isfinite, (x, y, yaw))):
            return True
        zone = shapely.affinity.translate(shapely.affinity.rotate(self._footprint_base, yaw, origin=(0, 0), use_radians=True), xoff=x, yoff=y).buffer(margin)
        return grid.hit(zone) is not None or self._hits_pedestrian(zone, self._drone_bottom(pose.position.z)) or any(map(zone.intersects, self._rm.neighbors()))

    def shutdown(self):
        """Leave the executor and the graph, on the executor's thread."""
        if self.executor is not None:
            self.executor.remove_node(self)
        self.destroy_node()
