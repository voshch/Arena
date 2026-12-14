"""One pedestrian placed against a straight robot leg by encounter type, and the scenario that plays it on a fixed or a reactive route."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path

import attrs
import shapely

from arena_simulation_setup.generative.core.agents import STAND_STEP, WALK_PATIENCE_S, TypeFiles, mesh_for
from arena_simulation_setup.generative.core.bodies import CLEARANCE, PED_RADIUS, ROBOT_RADIUS
from arena_simulation_setup.generative.core.generated import Generated, Rejected
from arena_simulation_setup.generative.core.profiles import profile
from arena_simulation_setup.generative.core.triggers import GO, release_point, within
from arena_simulation_setup.shared.pathing import Point
from arena_simulation_setup.tree.World.Scenario import SCENARIO_FORMAT, parse_scenario

from . import cameras
from .manifest import Encounter, Pedestrian
from .sampler import Sample

LEAD_IN_M = 5.0  # walk before the encounter point
LEAD_OUT_M = 4.0  # walk after a crossing
GAP_M = 3.0  # head start of a followed or leading pedestrian
MIN_RELEASE_M = 0.5  # robot travel before a release, so the trigger never holds at the start
START_LAG_S = 1.9  # s from the release trigger until a released pedestrian keeps its schedule at full speed
ENCOUNTER_AT = 0.5  # fraction of the robot's leg where the encounter is designed
PED_NAME = "ped_0"
FIXED_PLANNER = "straight"  # HumanSim local planner that ignores every neighbour
SETTLE_M = 3.0  # walk before the encounter point with the gaze held on the robot
GAZE_DWELL_S = 1.0
GLANCE_MIN_M = 1.5  # shortest step that alternates its gaze with the goal, which is that step's own target on the floor

PARALLEL = (Encounter.ONCOMING, Encounter.OVERTAKE, Encounter.OVERTAKEN, Encounter.FOLLOW, Encounter.LEAD, Encounter.STANDING)
CROSSING = (Encounter.CROSSING_LEFT, Encounter.CROSSING_RIGHT)


@attrs.frozen
class Leg:
    """A straight stretch of free space the robot drives along."""

    start: Point
    end: Point

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)

    @property
    def direction(self) -> Point:
        return ((self.end[0] - self.start[0]) / self.length, (self.end[1] - self.start[1]) / self.length)

    @property
    def normal(self) -> Point:
        """Unit vector to the left of the direction."""
        ux, uy = self.direction
        return (-uy, ux)

    @property
    def heading(self) -> float:
        return math.atan2(self.direction[1], self.direction[0])

    def at(self, arc: float, lateral: float = 0.0) -> Point:
        """The point `arc` along the leg, shifted `lateral` to the left."""
        (ux, uy), (nx, ny) = self.direction, self.normal
        return (self.start[0] + ux * arc + nx * lateral, self.start[1] + uy * arc + ny * lateral)

    def shifted(self, lateral: float) -> Leg:
        return Leg(start=self.at(0.0, lateral), end=self.at(self.length, lateral))

    def sub(self, start: float, end: float) -> Leg:
        return Leg(start=self.at(start), end=self.at(end))


@attrs.frozen
class Placement:
    robot: Leg
    spawn: Point
    facing: float
    path: tuple[Point, ...]  # empty for a standing pedestrian
    meet: Point
    release: float | None  # robot arc that releases the pedestrian, None = never released

    def ped_route(self) -> list[Point]:
        return [self.spawn, *self.path]


def _along(p: Point, v: Point, distance: float) -> Point:
    return (p[0] + v[0] * distance, p[1] + v[1] * distance)


def _heading(a: Point, b: Point) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])


def walked(sample: Sample, robot: Leg, meet: Point, robot_at_meet: float, v: Point, path: Sequence[Point], *, lead_in: float = LEAD_IN_M) -> Placement | Rejected:
    """A pedestrian walking `v` into `meet` as the robot reaches `robot_at_meet`, released early enough to get there."""
    travel = lead_in / sample.ped_speed
    release = robot_at_meet - sample.robot_speed * (travel + START_LAG_S)
    if release < MIN_RELEASE_M:
        release = MIN_RELEASE_M
        travel = (robot_at_meet - release) / sample.robot_speed - START_LAG_S
        if travel <= 0:
            return Rejected(f"the robot reaches the encounter {robot_at_meet:.2f} m along its leg before any release")
    spawn = _along(meet, v, -sample.ped_speed * travel)
    return Placement(robot=robot, spawn=spawn, facing=_heading(spawn, meet), path=tuple(path), meet=meet, release=release)


def overtaking(sample: Sample, robot: Leg, lane: Leg, behind: float, meet_arc: float) -> Placement | Rejected:
    """A pedestrian starting `behind` the robot on its lane, released so it draws level at `meet_arc`, at the start when it cannot."""
    vp, vr = sample.ped_speed, sample.robot_speed
    release = max(0.0, (meet_arc * (vp - vr) - vr * behind) / vp)
    if release < MIN_RELEASE_M:
        release = 0.0
    level = release + vr * (behind + release) / (vp - vr)
    if level > robot.length:
        return Rejected(f"a pedestrian at {vp:.2f} m/s draws level with the robot only {level:.2f} m along a {robot.length:.2f} m leg")
    return Placement(robot=robot, spawn=lane.start, facing=robot.heading, path=(lane.end,), meet=lane.at(behind + level), release=release)


def parallel(sample: Sample, run: Leg) -> Placement | Rejected:
    """An encounter along `run`: robot and pedestrian lanes split by the lateral offset, `+` puts the pedestrian on the robot's left."""
    offset = sample.lateral_offset
    behind = GAP_M if sample.encounter in (Encounter.LEAD, Encounter.OVERTAKEN) else 0.0
    if run.length <= behind:
        return Rejected(f"a {run.length:.2f} m run leaves no room behind the robot")
    robot = run.sub(behind, run.length).shifted(-offset / 2)
    lane = run.shifted(offset / 2)
    u = robot.direction
    back = (-u[0], -u[1])
    meet_arc = ENCOUNTER_AT * robot.length
    meet = lane.at(behind + meet_arc)
    match sample.encounter:
        case Encounter.STANDING:
            return Placement(robot=robot, spawn=meet, facing=robot.heading + math.pi, path=(), meet=meet, release=None)
        case Encounter.ONCOMING:
            return walked(sample, robot, meet, meet_arc, back, [lane.start])
        case Encounter.OVERTAKE:
            if sample.ped_speed >= sample.robot_speed:
                return Rejected(f"a pedestrian at {sample.ped_speed:.2f} m/s is not overtaken by a robot at {sample.robot_speed:.2f} m/s")
            return walked(sample, robot, meet, meet_arc, u, [lane.end])
        case Encounter.OVERTAKEN:
            if sample.ped_speed <= sample.robot_speed:
                return Rejected(f"a pedestrian at {sample.ped_speed:.2f} m/s does not overtake a robot at {sample.robot_speed:.2f} m/s")
            return overtaking(sample, robot, lane, behind, meet_arc)
        case Encounter.FOLLOW:
            spawn = lane.at(GAP_M)
            return Placement(robot=robot, spawn=spawn, facing=robot.heading, path=(lane.end,), meet=spawn, release=0.0)
        case Encounter.LEAD:
            spawn = lane.at(0.0)
            return Placement(robot=robot, spawn=spawn, facing=robot.heading, path=(lane.end,), meet=spawn, release=0.0)
    return Rejected(f"{sample.encounter.value} is no encounter along a run")


def crossing_direction(sample: Sample, robot: Leg) -> Point:
    """Walking direction of a crossing pedestrian: from the robot's left walks right and back."""
    nx, ny = robot.normal
    return (-nx, -ny) if sample.encounter is Encounter.CROSSING_LEFT else (nx, ny)


def crossed(sample: Sample, robot: Leg, cross_arc: float, path: Sequence[Point], *, lead_in: float = LEAD_IN_M) -> Placement | Rejected:
    """A pedestrian crossing the robot's leg at `cross_arc` while the robot is still `lateral_offset` short of it."""
    gap = abs(sample.lateral_offset)
    if cross_arc - gap < MIN_RELEASE_M:
        return Rejected(f"a crossing {cross_arc:.2f} m along the leg leaves no room for a {gap:.2f} m lead")
    return walked(sample, robot, robot.at(cross_arc), cross_arc - gap, crossing_direction(sample, robot), path, lead_in=lead_in)


def fits(placement: Placement, free: shapely.geometry.base.BaseGeometry) -> str | None:
    """Why the robot's leg or the pedestrian's route leaves the free space, None when both stay inside."""
    robot = shapely.LineString([placement.robot.start, placement.robot.end]).buffer(ROBOT_RADIUS + CLEARANCE)
    if not free.contains(robot):
        return "the robot's leg leaves the free space"
    points = placement.ped_route()
    ped = (shapely.LineString(points) if len(points) > 1 else shapely.Point(points[0])).buffer(PED_RADIUS + CLEARANCE)
    if not free.contains(ped):
        return "the pedestrian's route leaves the free space"
    return None


def _go_to(pt: Point, theta: float) -> dict[str, object]:
    return {"kind": "go_to", "target_pose": {"x": round(pt[0], 2), "y": round(pt[1], 2), "theta": round(theta, 3)}, "patience": {"mean": WALK_PATIENCE_S}}


def _pose(pt: Point, theta: float) -> list[float]:
    return [round(pt[0], 3), round(pt[1], 3), round(theta, 3)]


def release_time(sample: Sample, placement: Placement) -> float:
    """Seconds into the episode the robot reaches the release at its nominal speed."""
    return round(max(placement.release or 0.0, 0.0) / sample.robot_speed, 2)


def meet_time(sample: Sample, placement: Placement) -> float:
    """Seconds into the episode a nominal robot is level with the encounter point."""
    robot = placement.robot
    (ux, uy), (sx, sy) = robot.direction, robot.start
    arc = (placement.meet[0] - sx) * ux + (placement.meet[1] - sy) * uy
    return round(min(max(arc, 0.0), robot.length) / sample.robot_speed, 2)


def episode_time(sample: Sample, placement: Placement) -> float:
    """Seconds a nominal robot takes to its goal, where the episode ends."""
    return round(placement.robot.length / sample.robot_speed, 2)


def _gaze(at: list[str], at_z: float | None) -> dict[str, object]:
    gaze: dict[str, object] = {"at": at, "dwell": GAZE_DWELL_S, "advance": "dwell"}
    if at_z is not None:
        gaze["at_z"] = at_z
    return {"gaze": gaze, "face": False}


def _on_segment(p: Point, a: Point, b: Point) -> bool:
    return abs(math.dist(a, p) + math.dist(p, b) - math.dist(a, b)) < 1e-6


def _walk(sample: Sample, placement: Placement) -> dict[str, object]:
    """The walking steps of the route; with a named robot the gaze alternates between goal and robot, then settles on its screen until a body clear past the encounter."""
    route = placement.ped_route()
    legs = list(zip(route, route[1:], strict=False))
    if sample.robot is None or not legs or not _on_segment(placement.meet, *legs[0]):
        return {f"to_{i}": _go_to(b, _heading(a, b)) for i, (a, b) in enumerate(legs, start=1)}
    camera = cameras.robot_camera(sample.robot)
    target = f"robot:{sample.robot}"
    (a, b), meet = legs[0], placement.meet
    marks: list[tuple[Point, dict[str, object] | None]] = []
    approach, leg = math.dist(a, meet), math.dist(a, b)
    v = ((b[0] - a[0]) / leg, (b[1] - a[1]) / leg)
    if approach > SETTLE_M + GLANCE_MIN_M:
        marks.append((_along(meet, v, -SETTLE_M), _gaze(["goal", target], None)))
    past = min(approach + ROBOT_RADIUS + PED_RADIUS + CLEARANCE, leg)
    release = _along(a, v, past)
    marks.append((release, _gaze([target], camera.screen_z)))
    if past < leg:
        marks.append((b, None))
    marks.extend((end, None) for _, end in legs[1:])
    steps: dict[str, object] = {}
    previous = a
    for i, (point, attention) in enumerate(marks, start=1):
        step = _go_to(point, _heading(previous, point))
        if attention is not None:
            step["attention"] = attention
        steps[f"to_{i}"] = step
        previous = point
    return steps


def build(sample: Sample, placement: Placement, notes: Sequence[str] = ()) -> Generated:
    """The scenario, its agent types and the provenance of one placed sample."""
    rng = random.Random(f"{sample.world_key}:{sample.scenario_key}")
    files = TypeFiles(base_dir=Path())
    ref = files.standing(sample.agent_type, PED_NAME)
    timeline: list[dict[str, object]] = []
    if placement.release is not None:
        steps = _walk(sample, placement)
        steps["stay"] = dict(STAND_STEP)
        ref = files.switching(ref, need=GO, to="walk", steps=steps)
        stimulus = [{"agents": [PED_NAME], "need": GO}]
        if placement.release <= 0.0:
            timeline.append({"at": release_time(sample, placement), "stimulus": stimulus})
        else:
            point, radius = release_point([placement.robot.start, placement.robot.end], placement.release)
            timeline.append({"when": within(radius, point), "stimulus": stimulus})
    if sample.pedestrian is Pedestrian.FIXED:
        files.docs[ref]["local_planner"] = FIXED_PLANNER
    human = {
        "name": PED_NAME,
        "model": mesh_for(profile(sample.agent_type), rng),
        "pose": _pose(placement.spawn, placement.facing),
        "agent": {"agent_type": ref, "desired_velocity": round(sample.ped_speed, 2)},
        "waypoints": [[round(placement.spawn[0], 2), round(placement.spawn[1], 2), 0.0]],
        "waypoint_mode": "once",
    }
    robot = placement.robot
    scenario: dict[str, object] = {
        "format": SCENARIO_FORMAT,
        "humans": [human],
        "robots": [{"start": _pose(robot.start, robot.heading), "phases": [{"goto": _pose(robot.end, robot.heading)}]}],
    }
    if timeline:
        scenario["timeline"] = timeline
    parse_scenario(scenario)
    provenance: dict[str, object] = {
        "sample": sample.to_dict(),
        "design": {
            "robot_start": list(_pose(robot.start, robot.heading)),
            "robot_goal": list(_pose(robot.end, robot.heading)),
            "ped_route": [[round(x, 3), round(y, 3)] for x, y in placement.ped_route()],
            "meet": [round(placement.meet[0], 3), round(placement.meet[1], 3)],
            "release_arc": None if placement.release is None else round(placement.release, 3),
            "release_time": None if placement.release is None else release_time(sample, placement),
            "meet_time": meet_time(sample, placement),
            "episode_time": episode_time(sample, placement),
        },
        "notes": list(notes),
    }
    framed = [robot.start, robot.end, *placement.ped_route()]
    rig = cameras.rig(PED_NAME, framed, robot.heading, cameras.duration(meet_time(sample, placement), episode_time(sample, placement)), sample.robot, sample.ped_fov)
    return Generated(scenario=scenario, types={ref[2:]: doc for ref, doc in files.docs.items()}, provenance=provenance, cameras={cameras.RIG: rig})
