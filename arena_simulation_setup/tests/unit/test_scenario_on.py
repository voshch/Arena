from __future__ import annotations

import asyncio

import numpy as np
import pytest
import yaml

from arena_simulation_setup.shared.entities import Obstacle
from arena_simulation_setup.tree.World import WorldFormatError, parse_world
from arena_simulation_setup.tree.World.model import Level
from arena_simulation_setup.tree.World.Scenario import parse_scenario
from arena_simulation_setup.utils.cattrs import converter
from arena_simulation_setup.utils.geometry import PointResolver, Pose, Position

ZONE = {"name": "room", "polygon": [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]}


def _scenario(*objects: dict):
    return parse_scenario({"format": "arena-scenario/2", "objects": list(objects)})


def _world(*objects: dict):
    return parse_world({"format": "arena-world/2", "levels": [{"id": "0", "zones": [ZONE], "objects": list(objects)}]})


def test_object_on_another_needs_no_pose():
    desk, cube = _scenario({"name": "desk", "model": "place_table", "pose": [1.0, 2.0]}, {"name": "cube", "model": "place_cube", "on": "desk"}).objects
    assert (cube.on, cube.volume, cube.pose) == ("desk", None, Pose())
    assert desk.on is None


def test_object_on_a_volume_keeps_its_index():
    (cube,) = _scenario({"name": "cube", "model": "place_cube", "on": "shelf", "volume": 2}).objects
    assert (cube.on, cube.volume) == ("shelf", 2)


def test_volume_zero_is_an_index():
    (cube,) = _scenario({"name": "cube", "model": "place_cube", "on": "shelf", "volume": 0}).objects
    assert cube.volume == 0


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"on": "desk", "pose": [0.0, 0.0]}, "takes one of pose, on and near, got pose and on"),
        ({"volume": 1, "pose": [0.0, 0.0]}, "volume without on"),
        ({"volume": 1}, "volume without on"),
        ({}, "needs a pose, an on or a near"),
        ({"on": ""}, "on names the object"),
        ({"on": "desk", "volume": -1}, "non-negative index"),
        ({"on": "desk", "volume": 1.5}, "non-negative index"),
        ({"on": "desk", "volume": True}, "non-negative index"),
    ],
)
def test_malformed_on_is_refused(entry: dict, message: str):
    with pytest.raises(ValueError, match=message):
        _scenario({"name": "cube", "model": "place_cube", **entry})


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"near": ""}, "near names an object or a robot"),
        ({"near": 3, "offset": [1.0, 0.0, 0.0]}, "near names an object or a robot"),
        ({"near": "desk", "on": "shelf", "offset": [1.0, 0.0, 0.0]}, "takes on or near, not both"),
        ({"offset": [1.0, 0.0, 0.0]}, "offset or spread without near"),
        ({"spread": [0.5, 0.5, 0.0]}, "offset or spread without near"),
        ({"near": "desk"}, "needs an offset or a spread"),
    ],
)
def test_malformed_near_is_refused_on_an_object_built_in_code(fields: dict, message: str):
    with pytest.raises(ValueError, match=message):
        Obstacle(name="cube", model="place_cube", **fields)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"pose": [0.0, 0.0], "offset": [1.0, 0.0, 0.0]}, "offset or spread without near"),
        ({"near": "desk", "offset": "room"}, "not a zone"),
        ({"near": "desk", "pose": [0.0, 0.0], "offset": [1.0, 0.0, 0.0]}, "takes one of pose, on and near, got pose and near"),
    ],
)
def test_malformed_near_is_refused_in_a_scenario(entry: dict, message: str):
    with pytest.raises(ValueError, match=message):
        _scenario({"name": "cube", "model": "place_cube", **entry})


def test_an_object_built_in_code_near_another_keeps_its_offset_and_spread():
    cube = Obstacle(name="cube", model="place_cube", near="desk", offset=[1.0, 0.5, 0.0], spread={"x": 0.2, "y": 0.1, "yaw": 0.3})
    assert (cube.near, cube.offset.position.x, cube.offset.position.y, cube.spread.position.x) == ("desk", 1.0, 0.5, 0.2)
    assert cube.spread.orientation.to_yaw() == pytest.approx(0.3)


def test_the_error_names_the_object_and_its_index():
    with pytest.raises(ValueError, match=r"objects\[1\].*cube"):
        _scenario({"name": "desk", "model": "place_table", "pose": [0.0, 0.0]}, {"name": "cube", "model": "place_cube", "on": "desk", "pose": [0.0, 0.0]})


def test_world_object_with_on_is_refused_with_its_path():
    with pytest.raises(WorldFormatError, match=r"objects\[1\].*'desk'.*resolved per episode"):
        _world({"name": "desk", "model": "place_table", "pose": [1.0, 1.0]}, {"name": "cube", "model": "place_cube", "on": "desk"})


def test_world_object_with_volume_is_refused():
    with pytest.raises(WorldFormatError, match="volume without on"):
        _world({"name": "cube", "model": "place_cube", "pose": [1.0, 1.0], "volume": 1})


def test_world_object_with_near_is_refused():
    with pytest.raises(WorldFormatError, match="near 'desk' is resolved per episode by a scenario"):
        _world({"name": "cube", "model": "place_cube", "near": "desk", "offset": [1.0, 0.0, 0.0]})


def test_world_object_still_needs_a_pose():
    with pytest.raises(WorldFormatError, match="needs a pose, an on or a near"):
        _world({"name": "cube", "model": "place_cube"})


def test_world_object_keeps_its_recorded_extra():
    box = [[-0.2, 0.2], [-0.8, 0.8], [0.0, 1.8]]
    (cabinet,) = _world({"name": "cabinet", "model": "place_cube", "pose": [1.0, 1.0], "extra": {"bbox": box}}).levels["0"].objects
    assert cabinet.extra == {"bbox": box}
    with pytest.raises(WorldFormatError, match="needs a pose, an on or a near"):
        _world({"name": "cabinet", "model": "place_cube", "extra": {"bbox": box}})
    with pytest.raises(WorldFormatError, match="unknown keys"):
        _world({"name": "cabinet", "model": "place_cube", "pose": [1.0, 1.0], "extra": {}, "colour": "red"})


def test_object_posed_by_a_zone_name_keeps_the_zone():
    zoned = converter.copy()
    zoned.set_resolver(PointResolver(lookup={"room": [Position(1.0, 2.0)]}.get, rng=np.random.default_rng(0)))
    cube = zoned.structure({"name": "cube", "model": "place_cube", "pose": "room"}, Obstacle)
    assert (cube.placement_zone, cube.pose.position) == ("room", Position(1.0, 2.0))


@pytest.mark.parametrize(("fields", "message"), [({"on": ""}, "on names the object"), ({"on": 3}, "on names the object"), ({"volume": 1}, "volume 1 without on")])
def test_obstacle_built_in_code_refuses_a_malformed_on(fields: dict, message: str):
    with pytest.raises(ValueError, match=message):
        Obstacle(name="cube", model="place_cube", **fields)


def test_an_object_without_a_resolvable_model_offers_no_volumes():
    assert asyncio.run(Obstacle(name="ghost", model="no_such_model_anywhere", pose=Pose()).placed_volumes()) == []


def test_level_built_in_code_refuses_on():
    cube = Obstacle(name="cube", model="place_cube", on="desk")
    with pytest.raises(ValueError, match="only a scenario places objects on others"):
        Level(id="0", objects=[cube])


def test_on_round_trips_without_a_pose_and_a_pose_keeps_an_identity_pose():
    on_desk, standing = _scenario({"name": "cube", "model": "place_cube", "on": "desk", "volume": 1}, {"name": "origin", "model": "place_cube", "pose": [0.0, 0.0]}).objects
    written = on_desk.serialize()
    assert (written["on"], written["volume"], "pose" in written) == ("desk", 1, False)
    assert Obstacle.parse(written).on == "desk"
    assert Obstacle.parse(standing.serialize()).pose == Pose()
    assert "on" not in standing.serialize()


def test_unquoted_on_key_survives_yaml_reading_it_as_a_boolean():
    raw = yaml.safe_load("format: arena-scenario/2\nobjects:\n- {name: cube, model: place_cube, on: desk, volume: 1}\n")
    (cube,) = parse_scenario(raw).objects
    assert (cube.on, cube.volume) == ("desk", 1)
    with pytest.raises(WorldFormatError, match="resolved per episode"):
        _world(yaml.safe_load("{name: cube, model: place_cube, on: desk}"))
