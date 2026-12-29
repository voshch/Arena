import numpy as np
import pytest
import shapely

from arena_runtime.env.robot_manager.collision_tracker import CollisionTrackerNode, _Ped, overflies


@pytest.mark.parametrize(("bottom", "expected"), [(2.25, True), (2.0, True), (1.75, False)])
def test_overflight_compares_drone_bottom_with_pedestrian_head(bottom, expected):
    assert overflies(bottom, ped_feet_z=0.25, head_height=1.75) is expected


def test_overflight_clears_the_body_and_device_intersections_of_only_the_cleared_person():
    tracker = CollisionTrackerNode.__new__(CollisionTrackerNode)
    footprint = shapely.Point(0.0, 0.0).buffer(0.2)
    peds = [_Ped("lower", 0.0, 0.0, "cane", 0.0, "adult"), _Ped("raised", 0.0, 0.0, "cane", 0.25, "adult")]
    shapes = np.array([[footprint, footprint], [footprint, footprint]], dtype=object)
    tracker._shapes = peds, shapes
    tracker._head_heights = {"adult": 1.75}

    _, _, planar = tracker._pedestrian_contacts(footprint, None)
    _, _, in_flight = tracker._pedestrian_contacts(footprint, 1.75)

    assert planar.tolist() == [[True, True], [True, True]]
    assert in_flight.tolist() == [[False, True], [False, True]]
    assert not tracker._hits_pedestrian(footprint, 2.0)
