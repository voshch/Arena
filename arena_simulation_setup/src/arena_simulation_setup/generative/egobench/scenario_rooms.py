"""Encounters in a rooms world: an oncoming pass through a door, on the line square to it through its centre."""

from __future__ import annotations

import shapely

from arena_simulation_setup.generative.core.bodies import CLEARANCE, ROBOT_RADIUS
from arena_simulation_setup.generative.core.generated import Generated, Rejected, summary
from arena_simulation_setup.generative.world.layout import Layout
from arena_simulation_setup.shared.pathing import Point

from .encounter import Leg, Placement, build, fits, walked
from .manifest import Encounter
from .sampler import Sample

END_GAP_M = 0.05  # kept between a leg's end and the wall beyond the bodies' clearance


def doors(layout: Layout) -> list[shapely.Polygon | shapely.MultiPolygon]:
    """The door openings: the areas that lie inside no room."""
    rooms = [region.polygon for region in layout.regions]
    return [area.polygon for area in layout.areas if not any(room.contains(area.polygon) for room in rooms)]


def through(door: shapely.Polygon | shapely.MultiPolygon, free: shapely.geometry.base.BaseGeometry, margin: float) -> tuple[Leg, float] | None:
    """The leg square to `door` through its centre, `margin` short of the walls at both ends, and the door's arc along it."""
    minx, miny, maxx, maxy = door.bounds
    centre: Point = ((minx + maxx) / 2, (miny + maxy) / 2)
    reach = sum(free.bounds[2:]) - sum(free.bounds[:2])
    if maxx - minx < maxy - miny:
        line = shapely.LineString([(centre[0] - reach, centre[1]), (centre[0] + reach, centre[1])])
    else:
        line = shapely.LineString([(centre[0], centre[1] - reach), (centre[0], centre[1] + reach)])
    pieces = free.intersection(line)
    for piece in pieces.geoms if isinstance(pieces, shapely.MultiLineString | shapely.GeometryCollection) else [pieces]:
        if isinstance(piece, shapely.LineString) and piece.buffer(1e-6).contains(shapely.Point(centre)) and piece.length > 2 * margin:
            a, b = piece.coords[0], piece.coords[-1]
            leg = Leg(start=(a[0], a[1]), end=(b[0], b[1])).sub(margin, piece.length - margin)
            return leg, shapely.Point(leg.start).distance(shapely.Point(centre))
    return None


def _oncoming(sample: Sample, leg: Leg, door_arc: float) -> Placement | Rejected:
    """The pedestrian on the robot's own line, meeting it `lateral_offset` past the door plane on the pedestrian's side."""
    meet_arc = door_arc + sample.lateral_offset
    if not 0 < meet_arc < leg.length:
        return Rejected(f"an encounter {sample.lateral_offset:+.2f} m from the door lies off the {leg.length:.2f} m leg")
    u = leg.direction
    return walked(sample, leg, leg.at(meet_arc), meet_arc, (-u[0], -u[1]), [leg.start])


def generate(layout: Layout, sample: Sample) -> Generated | Rejected:
    """The first placement of `sample` through a door of the rooms world that fits, else why none did."""
    if sample.encounter is not Encounter.ONCOMING:
        return Rejected(f"a rooms world places only an oncoming pass through a door, not {sample.encounter.value}")
    free = layout.geometry()
    margin = ROBOT_RADIUS + CLEARANCE + END_GAP_M
    reasons: list[str] = []
    for door in doors(layout):
        found = through(door, free, margin)
        if found is None:
            reasons.append("no straight line through the door reaches both rooms")
            continue
        leg, door_arc = found
        for driven, arc in ((leg, door_arc), (Leg(start=leg.end, end=leg.start), leg.length - door_arc)):
            placement = _oncoming(sample, driven, arc)
            if isinstance(placement, Rejected):
                reasons.append(placement.reason)
                continue
            why = fits(placement, free)
            if why is None:
                return build(sample, placement, notes=[f"door at {arc:.2f} m of a {driven.length:.2f} m leg"])
            reasons.append(why)
    return Rejected(summary(reasons) or "the rooms world has no door")
