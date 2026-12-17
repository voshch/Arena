from __future__ import annotations

import math

import numpy as np
import pytest

from arena_simulation_setup.utils.affordance import AffordanceKind, Affordances, PlacedVolume, Resting, Volume, place, posed_volumes, structure_affordances, unstructure_affordances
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
        ({"yaw": "+x"}, "needs a bbox"),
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
    rng = np.random.default_rng(1)
    heights = set()
    for _ in range(60):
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
