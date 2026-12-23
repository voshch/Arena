import pytest

from arena_runtime.env.robot_manager.collision_tracker import overflies


@pytest.mark.parametrize(("bottom", "expected"), [(2.25, True), (2.0, True), (1.75, False)])
def test_overflight_compares_drone_bottom_with_pedestrian_head(bottom, expected):
    assert overflies(bottom, ped_feet_z=0.25, head_height=1.75) is expected
