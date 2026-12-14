"""Encounter scenario generators: placement per encounter type in corridor, open and rooms worlds."""

import math

import pytest
import shapely
from arena_simulation_setup.generative.egobench import cameras, scenario_corridor, scenario_open, scenario_rooms
from arena_simulation_setup.generative.core.bodies import CLEARANCE, PED_RADIUS, ROBOT_RADIUS
from arena_simulation_setup.generative.core.generated import Generated, Rejected
from arena_simulation_setup.generative.egobench.encounter import FIXED_PLANNER, MIN_RELEASE_M, SETTLE_M
from arena_simulation_setup.generative.egobench.manifest import Encounter, Pedestrian, Space
from arena_simulation_setup.generative.egobench.sampler import Sample
from arena_simulation_setup.generative.egobench.scenario_corridor import runs
from arena_simulation_setup.generative.world import WorldGenerator, WorldGeneratorType
from arena_simulation_setup.generative.world.layout import Area, Layout, Segment
from arena_simulation_setup.tree.World.Scenario import parse_scenario


def sample(encounter: Encounter, space: Space = Space.CORRIDOR, pedestrian: Pedestrian = Pedestrian.FIXED, robot: str | None = None, **overrides: float) -> Sample:
    values = {"lateral_offset": 1.2, "robot_speed": 0.5, "ped_speed": 1.2}
    values.update(overrides)
    return Sample(space=space, world={}, world_seed=0, encounter=encounter, pedestrian=pedestrian, agent_type="adult", robot=robot, **values)


def corridor(width: float = 3.0, arm: float = 0.0) -> Layout:
    """A 20 m corridor along +x, with a side branch `arm` m long leaving its middle towards +y."""
    segments = [Segment(a=(0.0, 0.0), b=(10.0, 0.0), width=width), Segment(a=(10.0, 0.0), b=(20.0, 0.0), width=width)]
    if arm:
        segments.append(Segment(a=(10.0, 0.0), b=(10.0, arm), width=width))
    return Layout(segments=segments)


def open_field(side: float = 20.0) -> Layout:
    return Layout(areas=[Area(polygon=shapely.box(0, 0, side, side))])


def generated(result: Generated | Rejected) -> Generated:
    assert isinstance(result, Generated), result
    return result


def design(result: Generated | Rejected) -> dict:
    return generated(result).provenance["design"]


def lane_distance(d: dict) -> float:
    """Distance of the pedestrian's spawn from the line of the robot's leg."""
    (sx, sy, _), (gx, gy, _) = d["robot_start"], d["robot_goal"]
    px, py = d["ped_route"][0]
    return abs((gx - sx) * (sy - py) - (sx - px) * (gy - sy)) / math.dist((sx, sy), (gx, gy))


def test_collinear_segments_join_into_one_run_with_its_branch():
    found = runs(corridor(arm=6.0))
    assert found[0].leg.length == pytest.approx(20.0)
    assert [(a.arc, a.direction) for a in found[0].arms] == [(pytest.approx(10.0), (0.0, 1.0))]
    assert found[1].leg.length == pytest.approx(6.0)


def test_an_offset_wider_than_the_corridor_is_rejected():
    result = scenario_corridor.generate(corridor(width=2.0), sample(Encounter.ONCOMING))
    assert isinstance(result, Rejected)
    assert "does not fit a 2.00 m corridor" in result.reason


def test_an_oncoming_pedestrian_walks_the_lane_at_the_lateral_offset():
    d = design(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING)))
    assert lane_distance(d) == pytest.approx(1.2)
    robot_dx = d["robot_goal"][0] - d["robot_start"][0]
    ped_dx = d["ped_route"][1][0] - d["ped_route"][0][0]
    assert robot_dx * ped_dx < 0


def test_a_negative_offset_puts_the_pedestrian_on_the_right():
    d = design(scenario_corridor.generate(corridor(), sample(Encounter.STANDING, lateral_offset=-1.2)))
    (sx, sy, theta), (px, py) = d["robot_start"], d["ped_route"][0]
    assert math.cos(theta) * (py - sy) - math.sin(theta) * (px - sx) < 0


def ped_type(result: Generated) -> dict:
    return result.types[result.scenario["humans"][0]["agent"]["agent_type"].removeprefix("./")]


def test_a_reactive_pedestrian_is_released_when_the_robot_has_driven_its_lead():
    result = generated(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING, pedestrian=Pedestrian.REACTIVE)))
    assert result.provenance["design"]["release_arc"] >= MIN_RELEASE_M
    (entry,) = result.scenario["timeline"]
    assert entry["when"].startswith("robot within ")
    assert entry["stimulus"] == [{"agents": ["ped_0"], "need": "go"}]
    assert "local_planner" not in ped_type(result)


def test_a_fixed_pedestrian_starts_when_the_robot_reaches_the_release_whatever_its_speed():
    result = generated(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING)))
    design = result.provenance["design"]
    (entry,) = result.scenario["timeline"]
    assert entry["when"].startswith("robot within ")
    assert "at" not in entry
    assert design["release_arc"] >= MIN_RELEASE_M


def test_a_fixed_pedestrian_ignores_the_robot():
    assert ped_type(generated(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING))))["local_planner"] == FIXED_PLANNER


def test_both_pedestrian_kinds_walk_the_same_route():
    fixed, reactive = (design(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING, pedestrian=kind))) for kind in Pedestrian)
    assert fixed["ped_route"] == reactive["ped_route"]
    assert fixed["robot_start"] == reactive["robot_start"]


def test_a_standing_pedestrian_faces_the_robot_and_is_never_released():
    result = generated(scenario_corridor.generate(corridor(), sample(Encounter.STANDING)))
    assert "timeline" not in result.scenario
    robot_theta = result.provenance["design"]["robot_start"][2]
    ped_theta = result.scenario["humans"][0]["pose"][2]
    assert math.cos(ped_theta - robot_theta) == pytest.approx(-1.0)


def test_a_slower_robot_cannot_overtake():
    result = scenario_corridor.generate(corridor(), sample(Encounter.OVERTAKE))
    assert isinstance(result, Rejected)
    assert "is not overtaken" in result.reason


def test_an_overtaking_pedestrian_starts_behind_the_robot():
    d = design(scenario_corridor.generate(corridor(), sample(Encounter.OVERTAKEN)))
    heading = d["robot_start"][2]
    behind = (d["ped_route"][0][0] - d["robot_start"][0]) * math.cos(heading) + (d["ped_route"][0][1] - d["robot_start"][1]) * math.sin(heading)
    assert behind < 0


def test_a_followed_pedestrian_walks_from_the_start():
    result = generated(scenario_corridor.generate(corridor(), sample(Encounter.FOLLOW)))
    assert result.scenario["timeline"] == [{"at": 0.0, "stimulus": [{"agents": ["ped_0"], "need": "go"}]}]


def test_a_crossing_comes_out_of_the_side_branch():
    d = design(scenario_corridor.generate(corridor(arm=8.0), sample(Encounter.CROSSING_LEFT)))
    spawn = d["ped_route"][0]
    assert spawn[0] == pytest.approx(10.0)
    assert spawn[1] > 1.5


def test_a_crossing_takes_the_branch_that_leaves_the_pedestrian_its_whole_lead_in():
    main = [Segment(a=(0.0, 0.0), b=(3.0, 0.0), width=3.0), Segment(a=(3.0, 0.0), b=(14.0, 0.0), width=3.0), Segment(a=(14.0, 0.0), b=(20.0, 0.0), width=3.0)]
    branches = [Segment(a=(3.0, 0.0), b=(3.0, 8.0), width=3.0), Segment(a=(14.0, 0.0), b=(14.0, 8.0), width=3.0)]
    d = design(scenario_corridor.generate(Layout(segments=main + branches), sample(Encounter.CROSSING_LEFT, robot_speed=1.0, lateral_offset=1.0)))
    assert d["ped_route"][0][0] == pytest.approx(14.0)
    assert d["ped_route"][0][1] == pytest.approx(5.0)


def test_a_crossing_from_the_right_drives_the_run_the_other_way():
    d = design(scenario_corridor.generate(corridor(arm=8.0), sample(Encounter.CROSSING_RIGHT)))
    assert d["robot_start"][0] > d["robot_goal"][0]
    assert d["ped_route"][0][1] > 1.5


def test_a_crossing_without_a_side_branch_is_rejected():
    result = scenario_corridor.generate(corridor(), sample(Encounter.CROSSING_LEFT))
    assert isinstance(result, Rejected)
    assert "no side branch" in result.reason


def test_an_open_crossing_is_square_to_the_robot_and_from_its_left():
    d = design(scenario_open.generate(open_field(), sample(Encounter.CROSSING_LEFT, Space.OPEN)))
    (sx, sy, theta), ((ax, ay), (bx, by)) = d["robot_start"], d["ped_route"]
    assert (bx - ax) * math.cos(theta) + (by - ay) * math.sin(theta) == pytest.approx(0.0, abs=1e-2)
    assert math.cos(theta) * (ay - sy) - math.sin(theta) * (ax - sx) > 0


def test_an_open_field_too_small_for_a_chord_is_rejected():
    result = scenario_open.generate(open_field(side=5.0), sample(Encounter.ONCOMING, Space.OPEN))
    assert isinstance(result, Rejected)
    assert "no straight chord" in result.reason


@pytest.mark.parametrize("encounter", list(Encounter))
def test_every_encounter_fits_an_open_field_and_parses(encounter: Encounter):
    speed = 0.3 if encounter is Encounter.OVERTAKE else 1.2
    result = generated(scenario_open.generate(open_field(), sample(encounter, Space.OPEN, ped_speed=speed)))
    parsed = parse_scenario(result.scenario)
    assert [h.name for h in parsed.humans] == ["ped_0"]
    agent_type = result.scenario["humans"][0]["agent"]["agent_type"]
    assert agent_type.removeprefix("./") in result.types


def test_a_generated_corridor_world_places_an_oncoming_pedestrian():
    generator = WorldGenerator(WorldGeneratorType.CORRIDOR, {"branches": 4, "corridor_width": 3.0}, seed=3)
    generator.compute()
    layout = generator.layout()
    assert layout is not None
    generated(scenario_corridor.generate(layout, sample(Encounter.ONCOMING)))


@pytest.mark.parametrize("encounter", list(Encounter))
def test_every_encounter_films_the_pedestrian_eyes_the_robot_and_overhead_through_the_sim(encounter: Encounter):
    speed = 0.3 if encounter is Encounter.OVERTAKE else 1.2
    result = generated(scenario_open.generate(open_field(), sample(encounter, Space.OPEN, ped_speed=speed)))
    views = result.cameras[cameras.RIG]["cameras"]
    assert views["pedestrian"]["timeline"][0]["pov"]["face"] == "${face.ped_0}"
    assert views["robot"]["mount"]["frame"] == "${robot}"
    assert "look" in views["overhead"]["timeline"][0]
    assert {view["source"] for view in views.values() if "timeline" in view} == {"sim"}


def test_the_rig_stops_filming_a_tail_after_a_nominal_robot_meets_the_pedestrian():
    result = generated(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING)))
    d = result.provenance["design"]
    assert d["meet_time"] + cameras.TAIL_S < d["episode_time"]
    assert result.cameras[cameras.RIG]["params"]["duration"] == math.floor((d["meet_time"] + cameras.TAIL_S) * 10) / 10


def test_the_rig_never_films_past_the_episode_end():
    assert cameras.duration(meet=23.0, episode=24.3) == 24.3


def test_an_oncoming_pedestrian_meets_a_nominal_robot_halfway_through_the_episode():
    d = design(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING)))
    assert d["meet_time"] == pytest.approx(d["episode_time"] / 2, abs=0.01)


@pytest.mark.parametrize("encounter", [Encounter.ONCOMING, Encounter.CROSSING_LEFT])
def test_the_overhead_view_frames_the_robot_leg_and_the_pedestrian_route(encounter: Encounter):
    result = generated(scenario_open.generate(open_field(), sample(encounter, Space.OPEN)))
    d = result.provenance["design"]
    look = result.cameras[cameras.RIG]["cameras"]["overhead"]["timeline"][0]["look"]
    (ex, ey, height), (tx, ty, tz) = look["eye"], look["target"]
    heading = d["robot_start"][2]
    ux, uy = math.cos(heading), math.sin(heading)
    reach = (height - tz) * math.tan(cameras.FOV / 2)
    for x, y in [d["robot_start"][:2], d["robot_goal"][:2], *d["ped_route"]]:
        assert abs((x - tx) * ux + (y - ty) * uy) <= reach
        assert abs(-(x - tx) * uy + (y - ty) * ux) <= reach / cameras.ASPECT
    assert math.dist((ex, ey), (tx, ty)) == pytest.approx(cameras.TILT * height, abs=0.02)


def two_rooms(door_width: float = 1.2) -> Layout:
    generator = WorldGenerator(WorldGeneratorType.ROOMS, {"rows": 1, "cols": 2, "room_min": 8.0, "room_max": 8.0, "door_width": door_width}, seed=0)
    generator.compute()
    layout = generator.layout()
    assert layout is not None
    return layout


@pytest.mark.parametrize("offset", [0.6, 0.8, 1.0, 1.2, 1.4])
def test_a_door_pass_runs_both_bodies_through_the_door_on_one_line(offset: float):
    layout = two_rooms()
    (door,) = scenario_rooms.doors(layout)
    d = design(scenario_rooms.generate(layout, sample(Encounter.ONCOMING, Space.ROOMS, lateral_offset=offset)))
    start = d["robot_start"][:2]
    assert shapely.LineString([start, d["robot_goal"][:2]]).intersects(door)
    assert lane_distance(d) == pytest.approx(0.0, abs=1e-3)
    centre = door.centroid
    assert math.dist(d["meet"], start) - math.dist((centre.x, centre.y), start) == pytest.approx(offset, abs=1e-3)


def test_a_crossing_in_a_rooms_world_is_rejected():
    result = scenario_rooms.generate(two_rooms(), sample(Encounter.CROSSING_LEFT, Space.ROOMS))
    assert isinstance(result, Rejected)
    assert "only an oncoming pass through a door" in result.reason


def test_a_door_too_narrow_for_the_robot_is_rejected():
    assert isinstance(scenario_rooms.generate(two_rooms(door_width=0.5), sample(Encounter.ONCOMING, Space.ROOMS)), Rejected)


def test_temi_films_from_its_screen_top_camera():
    result = generated(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING, robot="temi")))
    mount = result.cameras[cameras.RIG]["cameras"]["robot"]["mount"]
    assert mount["at"] == [-0.026, 0.0, 1.022]
    assert mount["fov"] == pytest.approx(1.211)


def test_the_pedestrian_view_films_at_the_sample_field_of_view():
    result = generated(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING, ped_fov=1.9199)))
    assert result.cameras[cameras.RIG]["cameras"]["pedestrian"]["timeline"][0]["pov"]["fov"] == pytest.approx(1.9199)


def test_an_unnamed_robot_keeps_the_generic_mount_and_no_gaze():
    result = generated(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING)))
    assert result.cameras[cameras.RIG]["cameras"]["robot"]["mount"]["at"] == list(cameras.GENERIC.at)
    steps = ped_type(result)["sequences"]["walk"]["steps"]
    assert not any("attention" in step for step in steps.values())


def test_the_pedestrian_looks_between_goal_and_robot_then_settles_on_the_screen_before_the_encounter():
    result = generated(scenario_corridor.generate(corridor(), sample(Encounter.ONCOMING, robot="temi")))
    d = result.provenance["design"]
    steps = ped_type(result)["sequences"]["walk"]["steps"]
    alternate, settle = steps["to_1"]["attention"]["gaze"], steps["to_2"]["attention"]["gaze"]
    assert alternate["at"] == ["goal", "robot:temi"]
    assert "at_z" not in alternate
    assert settle == {"at": ["robot:temi"], "dwell": 1.0, "advance": "dwell", "at_z": 0.98}
    settle_point = (steps["to_1"]["target_pose"]["x"], steps["to_1"]["target_pose"]["y"])
    released = (steps["to_2"]["target_pose"]["x"], steps["to_2"]["target_pose"]["y"])
    assert math.dist(settle_point, tuple(d["meet"])) == pytest.approx(SETTLE_M, abs=0.01)
    assert math.dist(tuple(d["meet"]), released) == pytest.approx(ROBOT_RADIUS + PED_RADIUS + CLEARANCE, abs=0.01)
    assert "attention" not in steps["to_3"]
    assert (steps["to_3"]["target_pose"]["x"], steps["to_3"]["target_pose"]["y"]) == pytest.approx(tuple(d["ped_route"][1]), abs=0.01)


def test_a_short_approach_starts_with_the_gaze_on_the_screen():
    result = generated(scenario_corridor.generate(corridor(arm=8.0), sample(Encounter.CROSSING_LEFT, robot="temi", robot_speed=2.0)))
    first = ped_type(result)["sequences"]["walk"]["steps"]["to_1"]["attention"]["gaze"]
    assert first["at"] == ["robot:temi"]
    assert first["at_z"] == pytest.approx(0.98)


def test_no_crossing_waypoint_lies_in_the_robot_lane():
    result = generated(scenario_corridor.generate(corridor(arm=8.0), sample(Encounter.CROSSING_LEFT, robot="temi")))
    d = result.provenance["design"]
    (sx, sy, _), (gx, gy, _) = d["robot_start"], d["robot_goal"]
    for step in ped_type(result)["sequences"]["walk"]["steps"].values():
        if "target_pose" in step:
            px, py = step["target_pose"]["x"], step["target_pose"]["y"]
            lane = abs((gx - sx) * (sy - py) - (sx - px) * (gy - sy)) / math.dist((sx, sy), (gx, gy))
            assert lane >= ROBOT_RADIUS + PED_RADIUS + CLEARANCE - 0.01


def test_gaze_keeps_the_designed_route():
    plain, gazing = (design(scenario_corridor.generate(corridor(arm=8.0), sample(Encounter.CROSSING_LEFT, robot=robot))) for robot in (None, "temi"))
    assert plain["ped_route"] == gazing["ped_route"]
