from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

CUBE = [[-0.05, 0.05], [-0.05, 0.05], [0.0, 0.1]]
SLAB = {"bbox": [[-0.065, 0.065], [-0.065, 0.065], [0.5, 0.95]], "yaw": "+x"}
BOARDS = [{"bbox": [[-0.4, 0.4], [-0.15, 0.15], [0.1, 0.5]]}, {"bbox": [[-0.4, 0.4], [-0.15, 0.15], [0.6, 1.0]]}]
OPEN_TOP = {"bbox": [[-0.5, 0.5], [-0.3, 0.3], [0.75, None]]}


@pytest.fixture
def assets(tmp_path: Path):
    from arena_simulation_setup.tree import DynamicPaths
    from arena_simulation_setup.tree.World.view import point_world_assets

    previous = DynamicPaths.WORLD.path, list(DynamicPaths.LINKED.paths)
    point_world_assets(tmp_path, [])

    def model(name: str, bounding_box: list | None = None, place: list | None = None) -> str:
        folder = tmp_path / "assets" / "Common" / "Object" / name
        folder.mkdir(parents=True, exist_ok=True)
        annotation: dict = {"name": name}
        if bounding_box is not None:
            annotation["bounding_box"] = bounding_box
        if place is not None:
            annotation["affordances"] = {"place": place}
        (folder / "annotation.yaml").write_text(yaml.safe_dump(annotation))
        return name

    yield model
    DynamicPaths.WORLD.path, DynamicPaths.LINKED.paths = previous


def _obstacle(name: str, model: str, **kwargs):
    from arena_runtime.shared import Obstacle, Pose

    if "pose" in kwargs:
        kwargs["pose"] = Pose.parse(kwargs["pose"])
    return Obstacle(name=name, model=model, **kwargs)


def _resolve(objects, world_objects=(), seed: int = 0, level_of=lambda _obj: ""):
    from task_generator.tasks.placement import resolve_on

    return asyncio.run(resolve_on(objects, world_objects, np.random.default_rng(seed), level_of))


def _by_name(objects):
    return {obj.name: obj for obj in objects}


def test_items_stack_on_the_earlier_items_of_a_volume(assets):
    table = assets("slab_table", place=[SLAB])
    cube = assets("cube", bounding_box=CUBE)
    objects = [_obstacle("desk", table, pose=[1.0, 2.0, 0.0])] + [_obstacle(f"cube_{i}", cube, on="desk") for i in range(3)]
    placed = _by_name(_resolve(objects))
    assert [round(placed[f"cube_{i}"].pose.position.z, 6) for i in range(3)] == [0.505, 0.605, 0.705]
    for i in range(3):
        position = placed[f"cube_{i}"].pose.position
        assert abs(position.x - 1.0) <= 0.065 and abs(position.y - 2.0) <= 0.065


def test_a_placed_item_leaves_on_and_volume_and_keeps_its_name_and_listing_order(assets):
    table = assets("table", place=[OPEN_TOP])
    cube = assets("cube", bounding_box=CUBE)
    resolved = _resolve([_obstacle("desk", table, pose=[0.0, 0.0, 0.0]), _obstacle("cube", cube, on="desk")])
    assert [obj.name for obj in resolved] == ["desk", "cube"]
    assert (resolved[1].on, resolved[1].volume) == (None, None)
    assert resolved[1].pose.position.z == pytest.approx(0.755)


def test_explicit_volume_index_picks_that_board(assets):
    shelf = assets("shelf", place=BOARDS)
    cube = assets("cube", bounding_box=CUBE)
    for seed in range(10):
        placed = _by_name(_resolve([_obstacle("shelf", shelf, pose=[3.0, 0.0, 0.0]), _obstacle("cube", cube, on="shelf", volume=1)], seed=seed))
        position = placed["cube"].pose.position
        assert position.z == pytest.approx(0.605)
        assert abs(position.x - 3.0) <= 0.4 and abs(position.y) <= 0.15


def test_unindexed_item_draws_among_the_volumes(assets):
    shelf = assets("shelf", place=BOARDS)
    cube = assets("cube", bounding_box=CUBE)
    heights = {round(_by_name(_resolve([_obstacle("shelf", shelf, pose=[0.0, 0.0, 0.0]), _obstacle("cube", cube, on="shelf")], seed=seed))["cube"].pose.position.z, 3) for seed in range(30)}
    assert heights == {0.105, 0.605}


def test_a_full_volume_sends_the_item_to_the_next_one(assets):
    shelf = assets("shelf", place=[SLAB, {"bbox": [[-0.065, 0.065], [-0.065, 0.065], [0.0, 0.15]], "yaw": "+x"}])
    cube = assets("cube", bounding_box=CUBE)
    objects = [_obstacle("shelf", shelf, pose=[0.0, 0.0, 0.0])] + [_obstacle(f"cube_{i}", cube, on="shelf") for i in range(5)]
    heights = sorted(round(obj.pose.position.z, 3) for obj in _resolve(objects, seed=4) if obj.on is None and obj.name != "shelf")
    assert heights == [0.005, 0.505, 0.605, 0.705, 0.805]


def test_same_seed_gives_the_same_poses_and_another_seed_other_ones(assets):
    table = assets("table", place=[OPEN_TOP])
    cube = assets("cube", bounding_box=CUBE)

    def poses(seed: int):
        objects = [_obstacle("desk", table, pose=[1.0, 1.0, 0.0])] + [_obstacle(f"cube_{i}", cube, on="desk") for i in range(4)]
        return [tuple(obj.pose.position) + (obj.pose.orientation.to_yaw(),) for obj in _resolve(objects, seed=seed)[1:]]

    assert poses(7) == poses(7)
    assert poses(7) != poses(8)


def test_item_scale_scales_its_box(assets):
    table = assets("wide_table", place=[{"bbox": [[-0.13, 0.13], [-0.13, 0.13], [0.5, 0.95]], "yaw": "+x"}])
    cube = assets("cube", bounding_box=CUBE)
    from arena_simulation_setup.utils.geometry import Scale

    objects = [_obstacle("desk", table, pose=[0.0, 0.0, 0.0]), _obstacle("big", cube, on="desk", scale=Scale(x=2.0, y=2.0, z=2.0)), _obstacle("small", cube, on="desk")]
    placed = _by_name(_resolve(objects))
    assert placed["small"].pose.position.z == pytest.approx(0.5 + 0.2 + 0.005)


def test_target_pose_turns_and_moves_the_volume(assets):
    shelf = assets("shelf", place=[OPEN_TOP])
    cube = assets("cube", bounding_box=CUBE)
    target = _obstacle("shelf", shelf, pose=[5.0, -2.0, 0.3, 0.0, 0.0, math.pi / 2])
    placed = _by_name(_resolve([target, _obstacle("cube", cube, on="shelf")], seed=3))["cube"]
    local = target.pose.inverse() * placed.pose.position
    assert abs(local.x) <= 0.5 and abs(local.y) <= 0.3
    assert placed.pose.position.z == pytest.approx(0.3 + 0.755)


def test_world_object_target_gives_its_level_to_the_item(assets):
    table = assets("table", place=[OPEN_TOP])
    cube = assets("cube", bounding_box=CUBE)
    world = _obstacle("desk", table, pose=[2.0, 2.0, 0.0], level="1")
    placed = _resolve([_obstacle("cube", cube, on="desk")], [world])[0]
    assert placed.level == "1"
    assert abs(placed.pose.position.x - 2.0) <= 0.5 and abs(placed.pose.position.y - 2.0) <= 0.3


def test_scenario_object_replaces_a_world_object_of_the_same_name(assets):
    table = assets("table", place=[OPEN_TOP])
    plain = assets("plain", bounding_box=CUBE)
    cube = assets("cube", bounding_box=CUBE)
    world = _obstacle("desk", table, pose=[2.0, 2.0, 0.0])
    with pytest.raises(ValueError, match="no built place volumes"):
        _resolve([_obstacle("desk", plain, pose=[0.0, 0.0, 0.0]), _obstacle("cube", cube, on="desk")], [world])


def test_scenario_target_level_comes_from_level_of_and_zone_survives(assets):
    table = assets("table", place=[OPEN_TOP])
    cube = assets("cube", bounding_box=CUBE)
    desk = _obstacle("desk", table, pose=[0.0, 0.0, 0.0], level="2")
    zoned = _obstacle("zoned", table, pose=[9.0, 9.0, 0.0])
    zoned.extra["placement_zone"] = "lobby"
    placed = _by_name(_resolve([desk, zoned, _obstacle("a", cube, on="desk"), _obstacle("b", cube, on="zoned")], level_of=lambda obj: "" if obj.placement_zone else obj.level))
    assert (placed["a"].level, placed["a"].placement_zone) == ("2", "")
    assert (placed["b"].level, placed["b"].placement_zone) == ("", "lobby")


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("unknown", r"object 'cube' is on 'ghost'.*neither an earlier scenario object nor a world object, known: \['desk'\]"),
        ("later", r"object 'cube' is on 'desk'.*known: \[\]"),
        ("bare", r"object 'cube' is on 'desk', whose model .* has no built place volumes"),
        ("index", r"object 'cube' is on 'desk' volume 5, the model has built place volumes \[0, 1\]"),
        ("fit", r"object 'cube' does not fit on 'desk' volume \[0\]"),
        ("box", r"object 'cube' has no bounding_box"),
    ],
)
def test_unplaceable_items_fail_naming_the_object_target_and_volume(assets, setup: str, message: str):
    cube = assets("cube", bounding_box=CUBE)
    desk_model = assets("desk", place=BOARDS if setup == "index" else [OPEN_TOP])
    desk = _obstacle("desk", desk_model, pose=[0.0, 0.0, 0.0])
    item = _obstacle("cube", cube, on="desk")
    match setup:
        case "unknown":
            objects = [desk, _obstacle("cube", cube, on="ghost")]
        case "later":
            objects = [item, desk]
        case "bare":
            objects = [_obstacle("desk", assets("bare", bounding_box=CUBE), pose=[0.0, 0.0, 0.0]), item]
        case "index":
            objects = [desk, _obstacle("cube", cube, on="desk", volume=5)]
        case "fit":
            tiny = assets("tiny", place=[{"bbox": [[-0.04, 0.04], [-0.04, 0.04], [0.5, None]]}])
            objects = [_obstacle("desk", tiny, pose=[0.0, 0.0, 0.0]), item]
        case "box":
            objects = [desk, _obstacle("cube", assets("blob"), on="desk")]
    with pytest.raises(ValueError, match=message):
        _resolve(objects)


def test_an_object_without_on_passes_through_untouched(assets):
    cube = assets("cube", bounding_box=CUBE)
    obj = _obstacle("cube", cube, pose=[1.0, 2.0, 0.0])
    assert _resolve([obj]) == [obj]


def _tables(assets):
    table = assets("table", place=[OPEN_TOP])
    return [_obstacle("near", table, pose=[0.0, 0.0, 0.0]), _obstacle("far", table, pose=[10.0, 0.0, 0.0])]


def _place_on(obstacles, item, seed: int = 0, **kwargs):
    from task_generator.tasks.placement import place_on

    return asyncio.run(place_on(obstacles, item, np.random.default_rng(seed), **kwargs))


def test_place_on_keeps_to_volumes_within_reach_of_the_point(assets):
    from arena_runtime.shared import Position

    obstacles = _tables(assets)
    cube = _obstacle("cube", assets("cube", bounding_box=CUBE))
    for seed in range(20):
        placed = _place_on(obstacles, cube, seed, near=Position(10.8, 0.0, 0.0), reach=0.5)
        assert placed is not None and abs(placed.pose.position.x - 10.0) <= 0.5
    assert _place_on(obstacles, cube, near=Position(5.0, 0.0, 0.0), reach=1.0) is None


def test_place_on_without_a_target_draws_over_every_obstacle(assets):
    obstacles = _tables(assets)
    cube = _obstacle("cube", assets("cube", bounding_box=CUBE))
    assert {round(_place_on(obstacles, cube, seed).pose.position.x / 10.0) for seed in range(30)} == {0, 1}


def test_place_on_target_limits_the_obstacle(assets):
    obstacles = _tables(assets)
    cube = _obstacle("cube", assets("cube", bounding_box=CUBE))
    assert all(_place_on(obstacles, cube, seed, target="far").pose.position.x > 9.0 for seed in range(20))
    with pytest.raises(ValueError, match="no obstacle named 'ghost'"):
        _place_on(obstacles, cube, target="ghost")


def test_place_on_stacks_through_the_occupancy_it_is_given(assets):
    table = assets("slab_table", place=[SLAB])
    cube = _obstacle("cube", assets("cube", bounding_box=CUBE))
    obstacles = [_obstacle("desk", table, pose=[0.0, 0.0, 0.0])]
    occupied: dict = {}
    heights = [round(_place_on(obstacles, cube, seed, occupied=occupied).pose.position.z, 3) for seed in range(3)]
    assert heights == [0.505, 0.605, 0.705]
    assert len(occupied[("desk", 0)]) == 3


def test_place_on_returns_the_item_on_the_target_level(assets):
    table = assets("table", place=[OPEN_TOP])
    cube = _obstacle("cube", assets("cube", bounding_box=CUBE))
    placed = _place_on([_obstacle("desk", table, pose=[0.0, 0.0, 0.0], level="3")], cube)
    assert placed.level == "3" and placed.name == "cube"


@pytest.mark.parametrize("kwargs", [{"reach": 1.0}, {"near": "point"}])
def test_place_on_needs_near_and_reach_together(assets, kwargs: dict):
    from arena_runtime.shared import Position

    cube = _obstacle("cube", assets("cube", bounding_box=CUBE))
    kwargs = {key: Position(0.0, 0.0, 0.0) if value == "point" else value for key, value in kwargs.items()}
    with pytest.raises(ValueError, match="near and reach go together"):
        _place_on([], cube, **kwargs)


def test_place_gallery_scenario_places_every_item_on_its_surface_for_any_seed():
    from arena_simulation_setup.tree.World import WorldView, world_assets
    from arena_simulation_setup.tree.World.Scenario import ScenarioView

    world = Path(__file__).resolve().parents[3] / "arena_simulation_setup" / "worlds" / "map_empty"
    view = WorldView(world)
    scenario = ScenarioView(world / "scenarios" / "place_gallery").load()
    bounds = {"gallery_table": ((7.4, 8.6), (11.65, 12.35), 0.74), "gallery_counter": ((15.2, 16.8), (11.7, 12.3), 0.9)}
    with world_assets(view):
        for seed in range(20):
            placed = _by_name(_resolve(scenario.objects, seed=seed))
            assert all(obj.on is None for obj in placed.values())
            for name, (x, y, floor) in bounds.items():
                for obj in (obj for obj in scenario.objects if obj.on == name):
                    position = placed[obj.name].pose.position
                    assert x[0] <= position.x <= x[1] and y[0] <= position.y <= y[1] and position.z >= floor + 0.005 - 1e-9
            assert placed["shelf_cube_mid"].pose.position.z == pytest.approx(0.445)
            assert placed["shelf_book_low"].pose.position.z >= 0.045 - 1e-9
            assert 11.6 <= placed["shelf_cube_any"].pose.position.x <= 12.4
            assert placed["cabinet_crate"].pose.position.z == pytest.approx(0.755)
            crate, yaw = placed["cabinet_crate"].pose.position, placed["cabinet_crate"].pose.orientation.to_yaw()
            corners = [(crate.x + x * math.cos(yaw) - y * math.sin(yaw), crate.y + x * math.sin(yaw) + y * math.cos(yaw)) for x in (-0.1, 0.1) for y in (-0.07, 0.07)]
            assert all(math.hypot(x - 20.0, y - 12.0) <= 0.24 - 0.01 + 1e-9 for x, y in corners)
            for name in ("counter_cube", "counter_book", "counter_crate"):
                position = placed[name].pose.position
                assert not (position.x > 16.3 and position.y > 12.0)
            for name in ("drawer_cube", "drawer_book"):
                position = placed[name].pose.position
                assert 19.75 <= position.x <= 20.25 and 11.4 <= position.y <= 11.84 and 0.47 - 1e-9 <= position.z <= 0.62


def _near(objects, robots=None, seed: int = 0, is_free=None):
    from task_generator.tasks.placement import RobotStart, resolve_on

    starts = {name: RobotStart(pose, radius) for name, (pose, radius) in (robots or {}).items()}
    return asyncio.run(resolve_on(objects, (), np.random.default_rng(seed), lambda _obj: "", robots=lambda _obj: starts, is_free=is_free))


def test_near_places_beside_robots_and_objects_and_chains_with_on_both_ways(assets):
    from arena_runtime.shared import Pose

    table = assets("table", bounding_box=[[-0.5, 0.5], [-0.3, 0.3], [0.0, 0.75]], place=[OPEN_TOP])
    cube = assets("cube", bounding_box=CUBE)
    objects = [
        _obstacle("desk", table, near="jackal", offset=[2.0, 0.0, 0.0]),
        _obstacle("mug", cube, on="desk"),
        _obstacle("box", cube, near="mug", offset={"x": 1.0, "y": 0.0, "yaw": 1.5708}),
        _obstacle("wall_crate", cube, pose=[1.0, 4.4, 0.0]),
    ]
    placed = _by_name(_near(objects, robots={"jackal": (Pose.parse([1.0, 1.0, 1.5708]), 0.3)}))
    assert list(placed) == ["desk", "mug", "box", "wall_crate"]
    assert all(obj.near is None and obj.on is None and obj.offset is None for obj in placed.values())
    desk, mug, box = placed["desk"].pose, placed["mug"].pose, placed["box"].pose
    assert (desk.position.x, desk.position.y, desk.position.z, desk.orientation.to_yaw()) == pytest.approx((1.0, 3.0, 0.0, 1.5708), abs=1e-4)
    assert abs(mug.position.x - 1.0) <= 0.3 and abs(mug.position.y - 3.0) <= 0.5 and mug.position.z == pytest.approx(0.755)
    turn = mug.orientation.to_yaw()
    assert (box.position.x, box.position.y, box.position.z) == pytest.approx((mug.position.x + math.cos(turn), mug.position.y + math.sin(turn), 0.0), abs=1e-6)
    assert math.remainder(box.orientation.to_yaw() - turn - 1.5708, 2 * math.pi) == pytest.approx(0.0, abs=1e-6)


def test_near_keeps_clear_of_a_fixed_object_listed_later(assets):
    cube = assets("cube", bounding_box=CUBE)
    objects = [_obstacle("anchor", cube, pose=[0.0, 0.0, 0.0]), _obstacle("crate", cube, near="anchor", offset=[1.0, 0.0, 0.0], spread=[0.3, 0.0, 0.0]), _obstacle("post", cube, pose=[1.0, 0.0, 0.0])]
    for seed in range(10):
        assert abs(_near(objects, seed=seed)[1].pose.position.x - 1.0) >= 0.1 - 1e-9


def test_near_spread_draws_the_same_free_poses_for_the_same_seed(assets):
    cube = assets("cube", bounding_box=CUBE)
    objects = [_obstacle("anchor", cube, pose=[0.0, 0.0, 0.0])] + [_obstacle(f"crate_{i}", cube, near="anchor", offset=[1.0, 0.0, 0.0], spread=[0.4, 0.4, 3.1]) for i in range(4)]

    def poses(seed: int) -> list[tuple[float, float, float]]:
        return [(obj.pose.position.x, obj.pose.position.y, obj.pose.orientation.to_yaw()) for obj in _near(objects, seed=seed)[1:]]

    assert poses(3) == poses(3) and poses(3) != poses(4)
    for x, y, _ in poses(3):
        assert 0.6 - 1e-9 <= x <= 1.4 + 1e-9 and -0.4 - 1e-9 <= y <= 0.4 + 1e-9
    xy = poses(3)
    assert all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 0.1 - 1e-6 for i, a in enumerate(xy) for b in xy[i + 1 :] if abs(a[2]) < 1e-9 and abs(b[2]) < 1e-9)


@pytest.mark.parametrize(
    ("near", "robots", "is_free", "message"),
    [
        ("ghost", {}, None, "neither an earlier scenario object, a world object nor a robot"),
        ("jackal", {"jackal": 1.5}, None, "finds no free pose in 50 draw"),
        ("anchor", {}, False, "finds no free pose in 50 draw"),
    ],
)
def test_near_without_room_or_target_fails_naming_the_object(assets, near: str, robots: dict, is_free, message: str):
    from arena_runtime.shared import Pose

    cube = assets("cube", bounding_box=CUBE)
    objects = [_obstacle("anchor", cube, pose=[0.0, 0.0, 0.0]), _obstacle("crate", cube, near=near, offset=[0.5, 0.0, 0.0], spread=[0.2, 0.2, 0.0])]
    starts = {name: (Pose.parse([0.0, 0.0, 0.0]), radius) for name, radius in robots.items()}
    with pytest.raises(ValueError, match=f"object 'crate'.*{message}"):
        _near(objects, robots=starts, is_free=None if is_free is None else lambda _position, _level: is_free)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"near": "a", "pose": [0, 0]}, "takes one of pose, on and near"),
        ({"near": "a", "on": "b"}, "takes one of pose, on and near"),
        ({"offset": [1, 0, 0], "pose": [0, 0]}, "offset or spread without near"),
        ({"near": "a", "spread": "zone"}, "offset and spread are"),
        ({"near": "a"}, "needs an offset or a spread"),
    ],
)
def test_near_parse_refuses_mixed_or_stray_keys(raw: dict, message: str):
    from arena_runtime.shared import Obstacle

    with pytest.raises(ValueError, match=message):
        Obstacle.parse({"name": "crate", "model": "cube", **raw})
