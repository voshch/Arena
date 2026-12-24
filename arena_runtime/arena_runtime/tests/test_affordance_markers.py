from __future__ import annotations

import math

import pytest
from arena_simulation_setup.utils.affordance import AffordanceKind, PlacedVolume, placed_slots
from builtin_interfaces.msg import Time
from visualization_msgs.msg import Marker

from arena_runtime.env.affordance_markers import _BLOCKED_COLOR, _KIND_COLORS, _OCCUPIED_COLOR, affordance_markers, slot_markers, volume_markers
from arena_runtime.shared import Orientation, Pose, Position

SLOTS = placed_slots(
    {
        "sit": [
            {"bbox": [[-0.46, 0.48], [0.03, 0.72], [0.0, 0.47]], "yaw": "-y"},
            {"bbox": [[0.59, 1.36], [-1.06, -0.38], [0.0, 0.45]], "yaw": ["-x", "+x", "-y"]},
        ]
    }
)
TURNED = Pose(Position(2.0, 1.0, 0.0), Orientation.parse(math.pi / 2))


def test_overlay_clears_then_draws_a_box_and_an_arrow_per_facing():
    markers = affordance_markers([("sofa", TURNED, SLOTS, [])], Time())
    clears = markers[: len(AffordanceKind)]
    assert [(marker.action, marker.ns) for marker in clears] == [(Marker.DELETEALL, "sit"), (Marker.DELETEALL, "place")]
    drawn = markers[len(AffordanceKind) :]
    assert [marker.type for marker in drawn] == [Marker.LINE_LIST, Marker.ARROW, Marker.LINE_LIST, Marker.ARROW, Marker.ARROW, Marker.ARROW]
    assert len(drawn[0].points) == 28
    assert {marker.ns for marker in drawn} == {"sit"}


def test_arrow_starts_on_the_box_edge_and_points_along_the_facing_in_the_map_frame():
    _, arrow = slot_markers("sofa", TURNED, SLOTS[0], Time())
    start, end = arrow.points
    assert (start.x, start.y, start.z) == pytest.approx((2.0 - 0.03, 1.0 + 0.01, 0.47))
    assert (end.x - start.x, end.y - start.y) == pytest.approx((0.25, 0.0))


def test_marker_ids_are_stable_per_object_and_slot():
    first = [marker.id for marker in slot_markers("sofa", TURNED, SLOTS[1], Time())]
    again = [marker.id for marker in slot_markers("sofa", Pose(Position(0.0, 0.0, 0.0)), SLOTS[1], Time())]
    other = [marker.id for marker in slot_markers("couch", TURNED, SLOTS[1], Time())]
    assert first == again
    assert len(set(first)) == len(first)
    assert not set(first) & set(other)


def test_held_seat_marks_its_slot_occupied_and_overlapping_slots_blocked():
    slots = placed_slots(
        {
            "sit": [
                {"bbox": [[0.0, 0.5], [0.0, 0.5], [0.0, 0.45]], "yaw": "-y"},
                {"bbox": [[0.3, 0.9], [0.0, 0.5], [0.0, 0.45]], "yaw": "-y"},
                {"bbox": [[1.0, 1.5], [0.0, 0.5], [0.0, 0.45]], "yaw": "-y"},
            ]
        }
    )
    boxes = [marker for marker in affordance_markers([("bench", TURNED, slots, [0])], Time()) if marker.type == Marker.LINE_LIST]
    assert [box.color for box in boxes] == [_OCCUPIED_COLOR, _BLOCKED_COLOR, _KIND_COLORS["sit"]]


def test_held_seat_outside_the_slots_claims_nothing():
    boxes = [marker for marker in affordance_markers([("sofa", TURNED, SLOTS, [9])], Time()) if marker.type == Marker.LINE_LIST]
    assert all(box.color == _KIND_COLORS["sit"] for box in boxes)


def test_closed_volume_draws_floor_ceiling_and_edges_in_the_map_frame():
    volume = PlacedVolume(owner="shelf", index=1, pose=TURNED, bbox=((-0.4, 0.4), (-0.2, 0.2), (0.4, 0.8)))
    (outline,) = volume_markers(volume, Time())
    assert (outline.ns, outline.type, len(outline.points)) == ("place", Marker.LINE_LIST, 24)
    assert {round(point.z, 6) for point in outline.points} == {0.4, 0.8}
    assert min(point.x for point in outline.points) == pytest.approx(2.0 - 0.2)
    assert max(point.y for point in outline.points) == pytest.approx(1.0 + 0.4)


def test_open_top_volume_draws_its_floor_and_rising_edges_only():
    volume = PlacedVolume(owner="table", index=0, pose=TURNED, bbox=((-0.5, 0.5), (-0.3, 0.3), (0.75, math.inf)))
    (outline,) = volume_markers(volume, Time())
    assert len(outline.points) == 16
    assert {round(point.z, 6) for point in outline.points} == {0.75, 1.05}


def test_polygon_volume_draws_one_edge_per_corner_at_floor_ceiling_and_side():
    volume = PlacedVolume(owner="corner", index=0, pose=TURNED, bbox=((0.0, 0.6), (0.0, 0.6), (0.7, 1.0)), polygon=((0.0, 0.0), (0.6, 0.0), (0.0, 0.6)))
    (outline,) = volume_markers(volume, Time())
    assert len(outline.points) == 18
    assert {round(point.z, 6) for point in outline.points} == {0.7, 1.0}


def test_holed_polygon_volume_draws_its_hole_ring_at_floor_ceiling_and_side():
    square = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    hole = ((0.4, 0.4), (0.4, 0.6), (0.6, 0.6), (0.6, 0.4))
    solid = PlacedVolume(owner="frame", index=0, pose=TURNED, bbox=((0.0, 1.0), (0.0, 1.0), (0.7, 1.0)), polygon=square)
    holed = PlacedVolume(owner="frame", index=0, pose=TURNED, bbox=((0.0, 1.0), (0.0, 1.0), (0.7, 1.0)), polygon=square, holes=(hole,))
    (without,) = volume_markers(solid, Time())
    (outline,) = volume_markers(holed, Time())
    assert (len(without.points), len(outline.points)) == (24, 48)


def test_overlay_draws_volumes_after_the_slots_with_ids_per_owner_and_index():
    volumes = [PlacedVolume(owner="shelf", index=index, pose=TURNED, bbox=((-0.4, 0.4), (-0.2, 0.2), (0.4 * index, 0.4 * index + 0.3))) for index in range(2)]
    markers = affordance_markers([("sofa", TURNED, SLOTS, [])], Time(), volumes)
    placed = [marker for marker in markers if marker.ns == "place" and marker.action == Marker.ADD]
    assert len(placed) == 2
    assert all(marker.color == _KIND_COLORS["place"] for marker in placed)
    assert len({marker.id for marker in placed}) == 2
