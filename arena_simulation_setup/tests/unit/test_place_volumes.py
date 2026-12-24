from __future__ import annotations

import math

import attrs
import numpy as np
import pytest
import shapely

from arena_simulation_setup.utils.affordance import (
    AffordanceKind,
    Affordances,
    PlacedVolume,
    Resting,
    Volume,
    place,
    polygon_area,
    posed_volumes,
    structure_affordances,
    unstructure_affordances,
)
from arena_simulation_setup.utils.articulation import Articulation
from arena_simulation_setup.utils.geometry import Orientation, Pose, Position, Scale

TABLE = {"bbox": [[-0.5, 0.5], [-0.3, 0.3], [0.75, None]]}
BOARD = {"bbox": [[-0.4, 0.4], [-0.2, 0.2], [0.4, 0.8]], "access": ["+x", "-y"]}
CUBE = ((-0.05, 0.05), (-0.05, 0.05), (0.0, 0.1))
ORIGIN = Pose(Position(0.0, 0.0, 0.0), Orientation.identity())


def table_volume(pose: Pose = ORIGIN) -> PlacedVolume:
    return posed_volumes("table", [Volume.parse(TABLE)], pose)[0]


def test_place_block_round_trips_with_a_null_ceiling_and_keeps_sit_slots():
    block = {"sit": [{"bbox": [[1.0, 1.5], [0.0, 0.5], [0.0, 0.45]], "yaw": "-y"}], "place": [TABLE, BOARD, {"bbox": [[-0.2, 0.2], [-0.1, 0.1]], "link": "drawer"}]}
    affordances = structure_affordances(block)
    assert isinstance(affordances, Affordances)
    assert [volume.open_top for volume in affordances.place] == [True, False, False]
    assert [volume.built for volume in affordances.place] == [True, True, False]
    assert affordances.place[0].bbox[2] == (0.75, math.inf)
    assert unstructure_affordances(affordances) == block | {"place": [TABLE, BOARD, {"bbox": [[-0.2, 0.2], [-0.1, 0.1]], "link": "drawer"}]}


def test_empty_block_is_falsy_and_unstructures_to_nothing():
    assert not structure_affordances({})
    assert unstructure_affordances(structure_affordances(None)) == {}


def test_volume_over_a_sit_slot_is_refused():
    block = {"sit": [{"bbox": [[0.0, 0.5], [0.0, 0.5], [0.0, 0.45]], "yaw": "-y"}], "place": [{"bbox": [[0.4, 0.9], [0.0, 0.5], [0.45, None]]}]}
    with pytest.raises(ValueError, match="place volume 0 overlaps sit slot 0"):
        structure_affordances(block)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"bbox": [[0.0, 1.0], [0.0, 1.0], [0.5, 0.5]]}, "ceiling > floor"),
        ({"bbox": [[0.0, 1.0], [0.0, 1.0], [0.5, None]], "access": ["up"]}, "access sides"),
        ({"bbox": [[0.0, 1.0], [0.0, 1.0]], "shelf": 2}, "unknown shelf"),
        ({"yaw": "+x"}, "exactly one of bbox, polygon or circle"),
        ({"bbox": [[0.0, 1.0], [0.0, 1.0]], "circle": {"center": [0, 0], "r": 1}}, "exactly one of bbox, polygon or circle"),
        ({"bbox": [[0.0, 1.0], [0.0, 1.0]], "z": [0.5, None]}, "z goes with polygon and circle"),
        ({"polygon": [[0, 0], [1, 1], [1, 0], [0, 1]], "z": [0.5, None]}, "edges cross"),
        ({"polygon": [[0, 0], [1, 0], [1, 1], [0, 1]], "holes": [[[2, 2], [3, 2], [3, 3]]], "z": [0.5, None]}, "leaves it"),
        ({"bbox": [[0.0, 1.0], [0.0, 1.0]], "holes": [[[0.2, 0.2], [0.4, 0.2], [0.4, 0.4]]]}, "holes go with polygon"),
        ({"polygon": [[0, 0], [1, 0], [2, 0]], "z": [0.5, None]}, "enclosing an area"),
        ({"polygon": [[0, 0], [1, 0], [0, 1]], "z": [0.5, 0.5]}, "ceiling > floor"),
        ({"circle": {"center": [0, 0], "r": 0}, "z": [0.5, None]}, "radius > 0"),
    ],
)
def test_malformed_volumes_are_refused(entry, message):
    with pytest.raises(ValueError, match=message):
        structure_affordances({"place": [entry]})


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="known: sit, place"):
        structure_affordances({"stack": []})


def test_items_land_inside_the_area_resting_on_the_floor():
    volume = table_volume(Pose(Position(2.0, 1.0, 0.0), Orientation.from_yaw(math.pi / 2)))
    rng = np.random.default_rng(3)
    for _ in range(50):
        pose, resting = place(volume, CUBE, [], rng)
        local = volume.local(pose.position)
        assert (local.x, local.y) == pytest.approx((resting.x, resting.y))
        assert (resting.floor, resting.top) == pytest.approx((0.75, 0.85))
        assert pose.position.z == pytest.approx(0.755)
        (x_min, x_max), (y_min, y_max) = resting.footprint
        assert -0.5 <= x_min and x_max <= 0.5 and -0.3 <= y_min and y_max <= 0.3


def test_an_item_too_big_for_the_area_does_not_fit():
    assert place(table_volume(), ((-0.6, 0.6), (-0.6, 0.6), (0.0, 0.1)), [], np.random.default_rng(0)) is None


def test_items_stack_only_where_the_item_below_holds_their_center():
    volume = PlacedVolume(owner="tray", index=0, pose=ORIGIN, bbox=((0.0, 0.3), (0.0, 0.3), (0.5, math.inf)))
    narrow = Resting(((-0.04, 0.04), (-0.15, 0.15), (0.0, 0.1)), 0.04, 0.15, 0.0, 0.5)
    rng = np.random.default_rng(0)
    heights = set()
    for _ in range(200):
        _, resting = place(volume, CUBE, [narrow], rng)
        heights.add(round(resting.floor, 6))
        assert (resting.below is narrow) == (resting.floor == pytest.approx(0.6))
        assert resting.below is None or 0.01 <= resting.center[0] <= 0.07
    assert heights == {0.5, 0.6}


def test_the_empty_corner_beside_a_turned_item_carries_nothing():
    plank = Resting(((-0.3, 0.3), (-0.05, 0.05), (0.0, 0.1)), 0.0, 0.0, math.pi / 4, 0.5)
    (x_min, x_max), (y_min, y_max) = plank.footprint
    assert x_min < 0.2 < x_max and y_min < -0.2 < y_max
    assert plank.carries((0.2, 0.2))
    assert not plank.carries((0.2, -0.2))


def test_a_tower_keeps_every_center_on_every_item_below():
    volume = PlacedVolume(owner="tray", index=0, pose=ORIGIN, bbox=((0.0, 0.2), (0.0, 0.2), (0.5, math.inf)))
    rng = np.random.default_rng(6)
    tallest = 0
    for _ in range(40):
        occupied: list[Resting] = []
        while len(occupied) < 4 and (placed := place(volume, CUBE, occupied, rng)) is not None:
            occupied.append(placed[1])
        for resting in occupied:
            depth, below = 0, resting.below
            while below is not None:
                assert below.carries(resting.center)
                depth, below = depth + 1, below.below
            tallest = max(tallest, depth)
    assert tallest >= 2


def test_a_closed_volume_refuses_items_reaching_its_ceiling():
    volume = posed_volumes("shelf", [Volume.parse(BOARD)], ORIGIN)[0]
    rng = np.random.default_rng(2)
    assert place(volume, ((-0.05, 0.05), (-0.05, 0.05), (0.0, 0.45)), [], rng) is None
    full = Resting(((-0.4, 0.4), (-0.2, 0.2), (0.0, 0.35)), 0.0, 0.0, 0.0, 0.4)
    assert place(volume, CUBE, [full], rng) is None
    assert place(volume, CUBE, [], rng) is not None


def test_the_same_seed_gives_the_same_poses():
    def run(seed: int) -> list[tuple[float, float, float]]:
        rng = np.random.default_rng(seed)
        occupied = []
        poses = []
        for _ in range(5):
            pose, resting = place(table_volume(), CUBE, occupied, rng)
            occupied.append(resting)
            poses.append((pose.position.x, pose.position.y, pose.orientation.to_yaw()))
        return poses

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_facing_restricts_the_item_yaw():
    volume = posed_volumes("shelf", [Volume.parse(BOARD | {"yaw": "+x"})], Pose(Position(0.0, 0.0, 0.0), Orientation.from_yaw(math.pi / 2)))[0]
    pose, _ = place(volume, CUBE, [], np.random.default_rng(4))
    assert pose.orientation.to_yaw() == pytest.approx(math.pi / 2)


def test_scale_stretches_the_volume_and_unbuilt_volumes_are_skipped():
    volumes = [Volume.parse(BOARD), Volume.parse({"bbox": [[0.0, 1.0], [0.0, 1.0]]})]
    (placed,) = posed_volumes("shelf", volumes, ORIGIN, Scale(2.0, 1.0, 0.5))
    assert placed.bbox == ((-0.8, 0.8), (-0.2, 0.2), (0.2, 0.4))


def test_link_volumes_ride_their_link_at_the_given_joint_values():
    articulation = Articulation.parse(
        {
            "links": {"base": [], "drawer": []},
            "joints": [{"name": "drawer", "type": "prismatic", "parent": "base", "child": "drawer", "origin": [0.0, 0.0, 0.6], "axis": [0, -1, 0], "limit": [0.0, 0.4]}],
            "states": {"closed": {"drawer": 0.0}, "open": {"drawer": 0.35}},
        }
    )
    volume = Volume.parse({"bbox": [[-0.2, 0.2], [-0.15, 0.15], [0.02, 0.14]], "link": "drawer"})
    pose = Pose(Position(1.0, 0.0, 0.0), Orientation.identity())
    closed = posed_volumes("cabinet", [volume], pose, None, articulation.link_poses(articulation.resolve(None)))[0]
    opened = posed_volumes("cabinet", [volume], pose, None, articulation.link_poses(articulation.resolve("open")))[0]
    assert (closed.pose.position.x, closed.pose.position.y, closed.pose.position.z) == pytest.approx((1.0, 0.0, 0.0))
    assert (opened.pose.position.x, opened.pose.position.y, opened.pose.position.z) == pytest.approx((1.0, -0.35, 0.0))
    with pytest.raises(ValueError, match="names link 'drawer'"):
        posed_volumes("cabinet", [volume], pose)


def test_distance_is_zero_inside_and_grows_outside_in_the_volume_plane():
    volume = table_volume(Pose(Position(2.0, 1.0, 0.0), Orientation.from_yaw(math.pi / 2)))
    assert volume.distance(Position(2.0, 1.0, 5.0)) == 0.0
    assert volume.distance(Position(2.0, 2.5, 0.0)) == pytest.approx(1.0)
    assert AffordanceKind("place") is AffordanceKind.PLACE


TRIANGLE = {"polygon": [[0.0, 0.0], [0.6, 0.0], [0.0, 0.6]], "z": [0.75, None]}
L_SHAPE = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.4], [0.4, 0.4], [0.4, 1.0], [0.0, 1.0]]


def test_polygon_and_circle_volumes_round_trip_as_convex_prisms():
    affordances = structure_affordances({"place": [TRIANGLE, {"circle": {"center": [2.0, 0.0], "r": 0.5}, "z": [0.7, 1.1]}, TABLE]})
    triangle, circle, table = affordances.place
    assert triangle.bbox == ((0.0, 0.6), (0.0, 0.6), (0.75, math.inf))
    assert len(circle.corners) == 24
    assert all(math.dist(corner, (2.0, 0.0)) == pytest.approx(0.5) for corner in circle.corners)
    assert circle.bbox[2] == (0.7, 1.1)
    assert table.polygon is None and len(table.corners) == 4
    block = unstructure_affordances(affordances)
    assert block["place"][0] == {"polygon": [[0.0, 0.0], [0.6, 0.0], [0.0, 0.6]], "z": [0.75, None]}
    assert block["place"][1] == {"circle": {"center": [2.0, 0.0], "r": 0.5}, "z": [0.7, 1.1]}
    assert block["place"][2] == TABLE
    assert unstructure_affordances(structure_affordances(block)) == block
    expanded = circle.expanded().unstructure()
    assert set(expanded) == {"polygon", "z"} and len(expanded["polygon"]) == 24
    assert Volume.parse(expanded).corners == circle.corners


def test_a_clockwise_rectangle_polygon_is_stored_as_a_bbox():
    (volume,) = structure_affordances({"place": [{"polygon": [[0, 0], [0, 1], [1, 1], [1, 0]], "z": [0.5, None]}]}).place
    assert volume.polygon is None
    assert volume.unstructure() == {"bbox": [[0.0, 1.0], [0.0, 1.0], [0.5, None]]}


def test_an_l_polygon_stays_one_volume_whose_footprint_area_is_the_ls():
    (volume,) = structure_affordances({"place": [{"polygon": L_SHAPE, "z": [0.75, None], "access": ["-y"]}]}).place
    assert volume.footprint.area == pytest.approx(0.64)
    assert polygon_area(volume.corners) == pytest.approx(0.64)
    assert volume.access == ("-y",) and volume.bbox == ((0.0, 1.0), (0.0, 1.0), (0.75, math.inf))
    assert Volume.parse({"polygon": L_SHAPE, "z": [0.75, None]}).footprint.equals(volume.footprint)


def test_region_normalizes_orientation_and_refuses_unusable_polygons():
    clockwise = shapely.Polygon([(0, 0), (0, 1), (0.5, 1), (1, 1), (1, 0)])
    volume = Volume.region(clockwise, (0.5, 0.9))
    assert volume.polygon is None and volume.bbox == ((0.0, 1.0), (0.0, 1.0), (0.5, 0.9))
    with pytest.raises(ValueError, match="one polygon"):
        Volume.region(shapely.MultiPolygon([shapely.box(0, 0, 1, 1), shapely.box(2, 0, 3, 1)]))
    with pytest.raises(ValueError, match="enclosing an area"):
        Volume.region(shapely.Polygon())
    with pytest.raises(ValueError, match="edges cross"):
        Volume.region(shapely.Polygon([(0, 0), (1, 1), (1, 0), (0, 1)]))


def test_a_polygon_beside_a_seat_is_kept_where_its_bbox_would_overlap():
    seat = {"bbox": [[0.45, 0.9], [0.45, 0.9], [0.0, 0.45]], "yaw": "-y"}
    assert len(structure_affordances({"sit": [seat], "place": [TRIANGLE]}).place) == 1
    with pytest.raises(ValueError, match="place volume 0 overlaps sit slot 0"):
        structure_affordances({"sit": [seat], "place": [{"bbox": [[0.0, 0.6], [0.0, 0.6], [0.75, None]]}]})


def test_items_in_a_triangle_keep_every_corner_inside_it():
    volume = posed_volumes("corner_table", [Volume.parse(TRIANGLE)], ORIGIN)[0]
    rng = np.random.default_rng(5)
    placed = 0
    for _ in range(100):
        found = place(volume, CUBE, [], rng)
        if found is None:
            continue
        placed += 1
        assert volume.footprint.buffer(-0.0099).contains(shapely.Polygon(found[1].corners))
    assert placed >= 90


def test_items_cover_the_whole_triangle_not_a_corner_of_it():
    volume = posed_volumes("corner_table", [Volume.parse(TRIANGLE)], ORIGIN)[0]
    rng = np.random.default_rng(9)
    centers = [resting.center for _, resting in (place(volume, ((-0.01, 0.01), (-0.01, 0.01), (0.0, 0.1)), [], rng) for _ in range(400))]
    xs, ys = [x for x, _ in centers], [y for _, y in centers]
    assert np.mean(xs) == pytest.approx(0.2, abs=0.02) and np.mean(ys) == pytest.approx(0.2, abs=0.02)


def test_polygon_volumes_scale_with_their_object_and_measure_distance_to_the_polygon():
    (volume,) = posed_volumes("corner_table", [Volume.parse(TRIANGLE)], ORIGIN, Scale(2.0, 1.0, 1.0))
    assert volume.polygon == ((0.0, 0.0), (1.2, 0.0), (0.0, 0.6))
    assert volume.distance(Position(0.1, 0.1, 0.0)) == 0.0
    assert volume.distance(Position(1.2, 0.6, 0.0)) == pytest.approx(1.2 * 0.6 / math.hypot(1.2, 0.6))


def test_a_curved_band_is_one_volume_covering_the_band():
    steps = [math.pi / 2 * k / 12 for k in range(13)]
    band = [[1.2 * math.cos(a), 1.2 * math.sin(a)] for a in steps] + [[0.9 * math.cos(a), 0.9 * math.sin(a)] for a in reversed(steps)]
    (volume,) = structure_affordances({"place": [{"polygon": band, "z": [1.1, None]}]}).place
    assert volume.footprint.area == pytest.approx(polygon_area([tuple(point) for point in band]))
    assert len(volume.corners) == 26


FRAME = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
HOLE = [[0.3, 0.3], [0.3, 0.7], [0.7, 0.7], [0.7, 0.3]]
HOLED = {"polygon": FRAME, "holes": [HOLE], "z": [0.5, None], "access": ["+x"]}


def test_holes_round_trip_and_leave_the_footprint_area_around_them():
    block = unstructure_affordances(structure_affordances({"place": [HOLED]}))
    (volume,) = structure_affordances(block).place
    assert block["place"][0]["polygon"] == FRAME
    assert block["place"][0]["holes"] == [[[0.3, 0.3], [0.3, 0.7], [0.7, 0.7], [0.7, 0.3]]]
    assert unstructure_affordances(structure_affordances(block)) == block
    assert volume.polygon == tuple(tuple(point) for point in FRAME)
    assert volume.footprint.area == pytest.approx(0.84)
    assert shapely.Polygon(volume.holes[0]).exterior.is_ccw is False
    (placed,) = posed_volumes("table", [volume], ORIGIN, Scale(2.0, -1.0, 1.0))
    assert placed.footprint.area == pytest.approx(0.84 * 2.0)
    assert placed.distance(Position(1.0, -0.5, 0.0)) == pytest.approx(0.2)


def test_distance_to_a_holed_volume_counts_the_hole_as_outside():
    (volume,) = posed_volumes("table", [Volume.parse(HOLED)], ORIGIN)
    assert volume.distance(Position(0.1, 0.1, 0.0)) == 0.0
    assert volume.distance(Position(0.5, 0.5, 0.0)) == pytest.approx(0.2)


def test_an_item_never_lands_in_a_hole():
    (volume,) = posed_volumes("table", [Volume.parse(HOLED)], ORIGIN)
    rng = np.random.default_rng(11)
    hole = shapely.Polygon(HOLE)
    for _ in range(200):
        found = place(volume, CUBE, [], rng)
        assert found is not None
        item = shapely.Polygon(found[1].corners)
        assert not item.intersects(hole)
        assert volume.footprint.contains(item)


def test_an_l_footprint_gets_items_in_both_arms_and_never_outside():
    (volume,) = posed_volumes("l_table", [Volume.parse({"polygon": L_SHAPE, "z": [0.75, None]})], ORIGIN)
    rng = np.random.default_rng(13)
    arms = set()
    for _ in range(200):
        found = place(volume, CUBE, [], rng)
        assert found is not None
        assert volume.footprint.buffer(-0.0099).contains(shapely.Polygon(found[1].corners))
        x, y = found[1].center
        arms.add("horizontal" if x > 0.5 else "vertical" if y > 0.5 else "corner")
    assert {"horizontal", "vertical"} <= arms


def test_a_concave_polygon_beside_a_sit_slot_is_refused_only_when_overlapping():
    l_place = {"polygon": L_SHAPE, "z": [0.75, None]}
    notch = {"bbox": [[0.5, 0.9], [0.5, 0.9], [0.0, 0.45]], "yaw": "-y"}
    arm = {"bbox": [[0.6, 0.9], [0.1, 0.3], [0.0, 0.45]], "yaw": "-y"}
    assert len(structure_affordances({"sit": [notch], "place": [l_place]}).place) == 1
    with pytest.raises(ValueError, match="place volume 0 overlaps sit slot 0"):
        structure_affordances({"sit": [arm], "place": [l_place]})


def test_unbuilt_volumes_survive_evolve_and_polygons_without_z_stay_unbuilt():
    unbuilt = Volume.parse({"bbox": [[0.0, 1.0], [0.0, 1.0]]})
    assert not attrs.evolve(unbuilt, link="drawer").built
    triangle = Volume.parse({"polygon": [[0.0, 0.0], [0.6, 0.0], [0.0, 0.6]]})
    assert not triangle.built and triangle.unstructure() == {"polygon": [[0.0, 0.0], [0.6, 0.0], [0.0, 0.6]]}
    assert not Volume.parse({"circle": {"center": [0, 0], "r": 0.4}}).expanded().built
