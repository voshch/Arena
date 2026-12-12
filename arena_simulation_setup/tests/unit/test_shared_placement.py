"""`place` instructions parse, serialise and resolve without touching the world."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from arena_simulation_setup.shared.placement import PlacementSpec
from arena_simulation_setup.utils.geometry import Orientation, Pose, Position


class RecordingRng:
    """A numpy-like Generator that records the spreads it is asked to sample."""

    def __init__(self, values: Sequence[float] = ()) -> None:
        self._values = iter(values)
        self.calls: list[tuple[float, float]] = []

    def uniform(self, low: float, high: float) -> float:
        self.calls.append((low, high))
        return next(self._values)


def test_defaults_are_a_deterministic_map_placement():
    spec = PlacementSpec.parse({})

    assert spec.anchor == 'map'
    assert spec.offset == Position(0.0, 0.0, 0.0)
    assert spec.x_spread == spec.y_spread == spec.z_spread == (0.0, 0.0)
    assert spec.yaw == 0.0
    assert spec.yaw_spread == (0.0, 0.0)


def test_parse_reads_every_field():
    spec = PlacementSpec.parse(
        {
            'anchor': 'robot:lead',
            'offset': {'x': 1.0, 'y': 2.0, 'z': 0.3},
            'x_spread': [-0.1, 0.1],
            'y_spread': [-0.2, 0.2],
            'z_spread': [0.0, 0.4],
            'yaw': 0.5,
            'yaw_spread': [-0.1, 0.1],
        },
    )

    assert spec.anchor == 'robot:lead'
    assert spec.offset == Position(1.0, 2.0, 0.3)
    assert spec.x_spread == (-0.1, 0.1)
    assert spec.y_spread == (-0.2, 0.2)
    assert spec.z_spread == (0.0, 0.4)
    assert spec.yaw == pytest.approx(0.5)
    assert spec.yaw_spread == (-0.1, 0.1)


@pytest.mark.parametrize('anchor', ['', 'map:x', 'robot:', 'object', 'zone', 'world', 'robot: '])
def test_parse_rejects_a_bad_anchor(anchor: str):
    with pytest.raises(ValueError, match='place.anchor'):
        PlacementSpec.parse({'anchor': anchor})


@pytest.mark.parametrize('offset', [[1.0], [1.0, 2.0, 3.0, 4.0], 'here', {'x': 1.0}, {'x': 1.0, 'y': 2.0, 'z': 3.0, 'w': 4.0}])
def test_parse_rejects_a_bad_offset(offset: object):
    with pytest.raises(ValueError, match='place.offset'):
        PlacementSpec.parse({'offset': offset})


@pytest.mark.parametrize('key', ['x_spread', 'y_spread', 'z_spread', 'yaw_spread'])
@pytest.mark.parametrize('value', [[1.0], [1.0, 2.0, 3.0], [2.0, 1.0]])
def test_parse_rejects_a_bad_spread(key: str, value: object):
    with pytest.raises(ValueError, match=f'place.{key}'):
        PlacementSpec.parse({key: value})


@pytest.mark.parametrize('key', ['yaw'])
def test_parse_rejects_a_non_numeric_yaw(key: str):
    with pytest.raises(ValueError, match=f'place.{key}'):
        PlacementSpec.parse({key: 'left'})


def test_parse_rejects_unknown_keys():
    with pytest.raises(ValueError, match='unknown keys'):
        PlacementSpec.parse({'around': 'robot'})


@pytest.mark.parametrize('value', ['map', ['anchor', 'map'], 1, None])
def test_parse_requires_a_mapping(value: object):
    with pytest.raises(TypeError, match='place must be a mapping'):
        PlacementSpec.parse(value)


def test_resolve_samples_x_y_z_yaw_in_that_order():
    spec = PlacementSpec(anchor='map', x_spread=(1.0, 3.0), y_spread=(4.0, 6.0), z_spread=(7.0, 9.0), yaw=0.5, yaw_spread=(0.1, 0.3))
    rng = RecordingRng([2.0, 5.0, 8.0, 0.2])

    pose = spec.resolve(Pose(), rng)

    assert rng.calls == [(1.0, 3.0), (4.0, 6.0), (7.0, 9.0), (0.1, 0.3)]
    assert (pose.position.x, pose.position.y, pose.position.z) == pytest.approx((2.0, 5.0, 8.0))
    assert pose.orientation.to_yaw() == pytest.approx(0.7)


def test_a_deterministic_spec_consumes_no_randomness():
    spec = PlacementSpec(anchor='map', offset=(1.0, 2.0, 3.0), yaw=0.4)
    rng = RecordingRng([])

    pose = spec.resolve(Pose(), rng)

    assert rng.calls == []
    assert (pose.position.x, pose.position.y, pose.position.z) == pytest.approx((1.0, 2.0, 3.0))
    assert pose.orientation.to_yaw() == pytest.approx(0.4)


def test_resolve_is_relative_to_the_anchor_pose():
    anchor = Pose(position=Position(10.0, 20.0), orientation=Orientation.from_yaw(math.pi / 2))
    spec = PlacementSpec(anchor='robot', offset=(1.0, 0.0))

    pose = spec.resolve(anchor, RecordingRng([]))

    assert (pose.position.x, pose.position.y) == pytest.approx((10.0, 21.0))
    assert pose.orientation.to_yaw() == pytest.approx(math.pi / 2)


def test_serialize_omits_defaults():
    assert PlacementSpec.parse({}).serialize() == {}


def test_serialize_keeps_every_non_default_field():
    spec = PlacementSpec.parse(
        {
            'anchor': 'object:desk',
            'offset': [1.0, 2.0, 0.3],
            'x_spread': [-0.1, 0.1],
            'z_spread': [0.0, 0.4],
            'yaw': 0.5,
            'yaw_spread': [-0.1, 0.1],
        },
    )

    assert spec.serialize() == {
        'anchor': 'object:desk',
        'offset': [1.0, 2.0, 0.3],
        'x_spread': [-0.1, 0.1],
        'z_spread': [0.0, 0.4],
        'yaw': 0.5,
        'yaw_spread': [-0.1, 0.1],
    }


def test_a_flat_offset_serializes_without_z():
    assert PlacementSpec.parse({'offset': [1.0, 2.0]}).serialize() == {'offset': [1.0, 2.0]}


@pytest.mark.parametrize(
    'value',
    [
        {},
        {'anchor': 'robot'},
        {'anchor': 'robot:lead', 'offset': [0.5, -0.5, 1.0]},
        {'offset': [1.0, 2.0], 'x_spread': [-0.2, 0.2], 'y_spread': [0.1, 0.3], 'z_spread': [0.0, 0.1], 'yaw': 1.2, 'yaw_spread': [-0.4, 0.4]},
    ],
)
def test_serialize_round_trips(value: dict):
    spec = PlacementSpec.parse(value)
    assert PlacementSpec.parse(spec.serialize()) == spec
