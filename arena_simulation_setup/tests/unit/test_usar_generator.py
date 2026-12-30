"""USAR task generator: hidden callers placed by corner count in rooms worlds, written as search scenarios with a held-out test split."""

import itertools
import math
import random
from pathlib import Path

import pydantic
import pytest
import yaml
from arena_simulation_setup.generative.core.generated import Rejected
from arena_simulation_setup.generative.scenario.materialize import is_generated
from arena_simulation_setup.generative.usar import cli
from arena_simulation_setup.generative.usar.manifest import CallLevel, Hiding, Manifest
from arena_simulation_setup.generative.usar.placement import MIN_DISTANCE_M, Hideout, corners_of, hide
from arena_simulation_setup.generative.usar.sampler import held_out, tasks
from arena_simulation_setup.generative.world import WorldGenerator, WorldGeneratorType
from arena_simulation_setup.tree.World import World
from arena_simulation_setup.tree.World.Scenario import ScenarioView

MVP = Path(__file__).parents[2] / "configs" / "usar" / "mvp.yaml"


def manifest(**overrides: object) -> Manifest:
    data: dict[str, object] = {"name": "unit", "world": {"rows": 3, "cols": 3}, "world_variants": 2, "spots_per_world": 3, "corners": [0, 1, 2]}
    data.update(overrides)
    return Manifest.model_validate(data)


ROOMS_3X3: dict[str, object] = {"world": {"rows": 3, "cols": 3}, "world_variants": 2, "corners": [0, 1]}


def groups(*entries: dict[str, object], **overrides: object) -> Manifest:
    return Manifest.model_validate({"name": "unit", "spots_per_world": 2, "worlds": list(entries), **overrides})


def rooms(seed: int) -> World:
    return WorldGenerator(WorldGeneratorType.ROOMS, {"rows": 3, "cols": 4, "loops": 1}, seed).compute()


def group_of(world: World, corners: int, hiding: Hiding, people: int, seed: int = 0) -> tuple[Hideout, ...]:
    hideouts = hide(world, corners, hiding, random.Random(seed), people)
    assert not isinstance(hideouts, Rejected), hideouts
    return hideouts


def placed(world: World, corners: int, hiding: Hiding, seed: int = 0) -> Hideout:
    (hideout,) = group_of(world, corners, hiding, 1, seed)
    return hideout


def test_a_straight_route_has_no_corner():
    assert corners_of([(0.0, 0.0), (2.0, 0.0), (5.0, 0.0)]) == 0


def test_a_right_angle_is_one_corner_and_a_slight_bend_none():
    assert corners_of([(0.0, 0.0), (2.0, 0.0), (2.0, 3.0)]) == 1
    assert corners_of([(0.0, 0.0), (2.0, 0.0), (4.0, 2.0 * math.tan(math.radians(20.0)))]) == 0


@pytest.mark.parametrize("corners", [0, 1, 2])
def test_the_person_hides_at_the_requested_corner_count(corners: int):
    hideout = placed(rooms(1), corners, Hiding.RANDOM)
    assert corners_of(hideout.route) == hideout.corners == corners
    assert hideout.route[0] == hideout.start and hideout.route[-1] == hideout.person


@pytest.mark.parametrize("seed", range(10))
def test_an_adversarial_spot_misleads_at_least_as_much_as_a_random_one_from_the_same_spots(seed: int):
    world = rooms(2)
    assert placed(world, 1, Hiding.ADVERSARIAL, seed).misdirection >= placed(world, 1, Hiding.RANDOM, seed).misdirection - 1e-9


@pytest.mark.parametrize("hiding", list(Hiding))
@pytest.mark.parametrize("seed", range(5))
def test_people_hide_in_different_rooms_apart_from_each_other_at_the_same_corner_count(hiding: Hiding, seed: int):
    people = group_of(rooms(1), 1, hiding, 3, seed)
    assert len(people) == len({hideout.zone for hideout in people}) == 3
    assert {corners_of(hideout.route) for hideout in people} == {1}
    assert all(math.dist(a.person, b.person) >= MIN_DISTANCE_M for a, b in itertools.combinations(people, 2))


@pytest.mark.parametrize("hiding", list(Hiding))
def test_a_smaller_group_is_the_start_of_a_larger_one(hiding: Hiding):
    groups = [group_of(rooms(1), 1, hiding, people) for people in (1, 2, 3)]
    assert groups[0] == groups[1][:1] and groups[1] == groups[2][:2]


def test_more_people_than_rooms_at_the_corner_count_are_rejected():
    rejected = hide(rooms(1), 1, Hiding.RANDOM, random.Random(0), 13)
    assert isinstance(rejected, Rejected)
    assert "of 13 people" in rejected.reason


def test_an_unreachable_corner_count_is_rejected():
    assert isinstance(hide(rooms(0), 40, Hiding.RANDOM, random.Random(0), 1), Rejected)


def test_the_spot_axes_rotate_across_worlds_with_corners_fastest():
    items = tasks(manifest(call_levels=["weak"], spots_per_world=2))
    assert [item.corners for item in items] == [0, 1, 2, 0]
    assert {item.call_level for item in items} == {CallLevel.WEAK}


def test_every_spot_comes_once_per_call_level():
    items = tasks(manifest(spots_per_world=2))
    assert [(item.corners, item.call_level) for item in items[:4]] == [(0, CallLevel.WEAK), (0, CallLevel.LOUD), (1, CallLevel.WEAK), (1, CallLevel.LOUD)]
    assert items[0].spot_key == items[1].spot_key != items[2].spot_key
    assert items[0].scenario_key != items[1].scenario_key


def test_one_spot_per_combination_covers_every_combination_on_every_world():
    items = tasks(manifest(spots_per_world=6, hiding=["random", "adversarial"], call_levels=["weak"]))
    by_world: dict[str, set[tuple[int, Hiding]]] = {}
    for item in items:
        by_world.setdefault(item.world_key, set()).add((item.corners, item.hiding))
    assert all(combos == {(c, h) for c in (0, 1, 2) for h in Hiding} for combos in by_world.values())


def without_volume(scenario: dict) -> dict:
    sounds = [{**sound, "semantics": [{**semantic, "params": {k: v for k, v in semantic["params"].items() if k != "volume_db"}} for semantic in sound["semantics"]]} for sound in scenario["sounds"]]
    return {**scenario, "sounds": sounds}


def test_the_call_levels_of_a_spot_share_the_person_and_differ_only_in_volume(tmp_path: Path):
    report = cli.run(manifest(spots_per_world=2), out=tmp_path, write=True)
    pairs: dict[tuple[str, str], dict[CallLevel, dict]] = {}
    for outcome in report.outcomes:
        if outcome.reason is not None:
            continue
        root = report.worlds[outcome.item.world_key] / "scenarios" / outcome.item.scenario_key
        docs: dict = {name: yaml.safe_load((root / f"{name}.yaml").read_text()) for name in ("scenario", "provenance")}
        docs["types"] = {str(path.relative_to(root)): path.read_bytes() for path in (root / "types").rglob("*") if path.is_file()}
        pairs.setdefault((outcome.item.world_key, outcome.item.spot_key), {})[outcome.item.call_level] = docs
    assert pairs
    for levels in pairs.values():
        weak, loud = levels[CallLevel.WEAK], levels[CallLevel.LOUD]
        assert without_volume(weak["scenario"]) == without_volume(loud["scenario"])
        assert weak["types"] and weak["types"] == loud["types"]
        assert (weak["scenario"]["sounds"][0]["semantics"][0]["params"]["volume_db"], loud["scenario"]["sounds"][0]["semantics"][0]["params"]["volume_db"]) == (50.0, 70.0)
        assert {k: v for k, v in weak["provenance"]["design"].items() if k != "call_db"} == {k: v for k, v in loud["provenance"]["design"].items() if k != "call_db"}
        assert (weak["provenance"]["design"]["call_db"], loud["provenance"]["design"]["call_db"]) == (50.0, 70.0)
        assert weak["provenance"]["task"]["spot"] == loud["provenance"]["task"]["spot"]


def test_the_test_split_follows_from_the_world_keys_alone():
    keys = sorted({item.world_key for item in tasks(manifest(world_variants=3))})
    assert held_out(manifest(world_variants=3, test_worlds=1)) == {keys[0]}
    assert held_out(manifest(world_variants=3, test_worlds=2)) == set(keys[:2])


def test_a_limited_run_keeps_the_full_runs_split():
    full = {o.item.world_key: o.split for o in cli.run(manifest(world_variants=3, test_worlds=1)).outcomes}
    for limit in range(1, len(tasks(manifest(world_variants=3, test_worlds=1))) + 1):
        report = cli.run(manifest(world_variants=3, test_worlds=1), limit=limit)
        assert {o.item.world_key: o.split for o in report.outcomes}.items() <= full.items()


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_a_limit_counts_spots_and_keeps_every_call_level_of_each(limit: int):
    levels: dict[tuple[str, str], list[CallLevel]] = {}
    for outcome in cli.run(manifest(), limit=limit).outcomes:
        levels.setdefault((outcome.item.world_key, outcome.item.spot_key), []).append(outcome.item.call_level)
    assert len(levels) == limit
    assert all(found == [CallLevel.WEAK, CallLevel.LOUD] for found in levels.values())


def test_a_repeated_call_level_is_refused():
    with pytest.raises(pydantic.ValidationError, match="call_levels"):
        manifest(call_levels=["weak", "weak"])


def test_holding_out_every_world_is_allowed_and_more_is_refused():
    assert held_out(manifest(test_worlds=2)) == {item.world_key for item in tasks(manifest(test_worlds=2))}
    with pytest.raises(pydantic.ValidationError, match="test worlds"):
        manifest(test_worlds=3)


def test_the_short_form_is_one_group_with_the_same_tasks():
    short = manifest(test_worlds=1)
    long = groups({"world": {"rows": 3, "cols": 3}, "world_variants": 2, "corners": [0, 1, 2], "test_worlds": 1}, spots_per_world=3)
    assert len(short.worlds) == 1
    assert [item.to_dict() for item in tasks(short)] == [item.to_dict() for item in tasks(long)]
    assert held_out(short) == held_out(long)


def test_the_short_form_and_a_group_list_together_are_refused():
    with pytest.raises(pydantic.ValidationError, match="not both"):
        manifest(worlds=[ROOMS_3X3])


def test_without_a_suite_block_the_stages_keep_the_default_robot_episodes_timeout_and_find_test():
    suite = manifest().suite
    assert (suite.robot, suite.episodes, suite.timeout) == ("auto", 3, "300s")
    assert suite.search.model_dump() == {"radius": 1.0, "line_of_sight": True, "dwell_s": 0.0}


@pytest.mark.parametrize("suite", [{"robto": "x"}, {"episodes": 0}, {"search": {"radius": 0}}, {"search": {"dwell_s": -1}}, {"search": {"range": 2}}])
def test_a_suite_block_with_an_unknown_key_or_a_value_out_of_range_is_refused(suite: dict[str, object]):
    with pytest.raises(pydantic.ValidationError, match="suite"):
        manifest(suite=suite)


@pytest.mark.parametrize("data", [{"name": "unit"}, {"name": "unit", "worlds": []}])
def test_a_manifest_without_worlds_is_refused(data: dict[str, object]):
    with pytest.raises(pydantic.ValidationError):
        Manifest.model_validate(data)


def test_a_world_in_two_groups_is_refused():
    with pytest.raises(pydantic.ValidationError, match="two groups"):
        groups(ROOMS_3X3, ROOMS_3X3)


def test_a_world_twice_in_one_group_is_refused():
    with pytest.raises(pydantic.ValidationError, match="twice in a group"):
        groups({"world": {"rows": 3, "cols": [3, 3]}, "corners": [0]})


def test_each_group_holds_out_its_own_worlds_and_cycles_its_own_corners():
    m = groups({**ROOMS_3X3, "test_worlds": 2}, {"world": {"rows": 1, "cols": 6}, "corners": [0], "test_worlds": 0})
    corridor = {item.world_key for item in tasks(m) if item.world["rows"] == 1}
    assert len(corridor) == 1 and not corridor & held_out(m)
    assert len(held_out(m)) == 2
    assert {item.corners for item in tasks(m) if item.world["rows"] == 1} == {0}


def test_an_unknown_world_axis_in_a_group_is_refused():
    with pytest.raises(pydantic.ValidationError, match="no configuration field"):
        groups({"world": {"floors": 2}, "corners": [0]})


def test_an_unknown_world_axis_is_refused():
    with pytest.raises(pydantic.ValidationError, match="no configuration field"):
        manifest(world={"floors": 2})


@pytest.mark.parametrize("overrides", [{"seed": -1}, {"world_variants": 1001}])
def test_seeds_that_would_leave_the_world_seed_range_are_refused(overrides: dict[str, object]):
    with pytest.raises(pydantic.ValidationError):
        manifest(**overrides)


def test_a_dry_run_writes_nothing(tmp_path: Path):
    report = cli.run(manifest(), out=tmp_path)
    assert report.placed and not report.worlds and not any(tmp_path.iterdir())


def test_a_written_task_runs_the_search_mode_on_a_marked_scenario(tmp_path: Path):
    report = cli.run(manifest(spots_per_world=1), out=tmp_path, write=True)
    outcome = next(o for o in report.outcomes if o.reason is None)
    scenario_dir = report.worlds[outcome.item.world_key] / "scenarios" / outcome.item.scenario_key
    assert is_generated(scenario_dir / "scenario.yaml")
    scenario = ScenarioView(scenario_dir).load()
    assert [robot.phases for robot in scenario.robots] == [[]]
    assert [human.name for human in scenario.humans] == ["caller"]
    assert [sound.name for sound in scenario.sounds] == ["call"]
    provenance = yaml.safe_load((scenario_dir / "provenance.yaml").read_text())
    assert provenance["run"]["task.robots"] == "search"
    assert provenance["design"]["corners"] == outcome.item.corners


def test_the_index_puts_each_world_in_exactly_one_split(tmp_path: Path):
    report = cli.run(manifest(test_worlds=1), out=tmp_path, write=True)
    splits = report.index(manifest(test_worlds=1))["worlds"]
    assert isinstance(splits, dict)
    assert len(splits["test"]) == 1 and not set(splits["test"]) & set(splits["tune"])


def test_a_rejected_spot_is_rejected_at_every_call_level():
    by_spot: dict[tuple[str, str], set[bool]] = {}
    for outcome in cli.run(manifest(spots_per_world=6)).outcomes:
        by_spot.setdefault((outcome.item.world_key, outcome.item.spot_key), set()).add(outcome.reason is None)
    assert all(len(placed) == 1 for placed in by_spot.values())


def test_the_mvp_manifest_places_all_of_its_120_scenarios():
    report = cli.run(Manifest.load(MVP))
    assert len(report.outcomes) == 120
    assert report.placed == 120


ANSWERING: dict[str, object] = {"world": {"rows": 3, "cols": 4, "loops": 1}, "world_variants": 1, "spots_per_world": 1, "corners": [1], "call_levels": ["weak"], "callers": [1, 3], "answer_delays": [0, 2.5, "random"]}


def scenarios(m: Manifest, out: Path) -> dict[tuple[int | None, float | str | None], dict]:
    """The written scenario of every task, by its number of callers and answer delay."""
    report = cli.run(m, out=out, write=True)
    assert report.placed == len(report.outcomes)
    return {(o.item.callers, o.item.answer_delay_s): yaml.safe_load((report.worlds[o.item.world_key] / "scenarios" / o.item.scenario_key / "scenario.yaml").read_text()) for o in report.outcomes}


def test_a_spot_comes_once_per_caller_count_answer_delay_and_call_level():
    items = tasks(manifest(**{**ANSWERING, "call_levels": ["weak", "loud"]}))
    assert len({item.spot_key for item in items}) == 1
    assert {(item.callers, item.answer_delay_s, item.call_level) for item in items} == set(itertools.product((1, 3), (0.0, 2.5, "random"), CallLevel))
    assert len({item.scenario_key for item in items}) == len(items) == 12


def test_the_scenario_name_carries_the_caller_count_and_the_delay_without_a_dot():
    names = [item.scenario_key for item in tasks(manifest(**ANSWERING))]
    assert names == [f"t00__c1__random__weak__n{people}__a{delay}" for people in (1, 3) for delay in ("0", "2p5", "random")]


def test_without_the_caller_axes_a_task_names_neither():
    item = tasks(manifest())[0]
    assert item.scenario_key == "t00__c0__random__weak"
    assert not {"callers", "answer_delay_s"} & set(item.to_dict())


def test_the_answer_delays_of_a_spot_share_everything_but_the_delay(tmp_path: Path):
    found = scenarios(manifest(**ANSWERING), tmp_path)
    for people in (1, 3):
        docs = [found[people, delay] for delay in (0.0, 2.5, "random")]
        assert [{caller.pop("answer_delay_s") for caller in doc["callers"]} for doc in docs] == [{0.0}, {2.5}, {"random"}]
        assert docs[0] == docs[1] == docs[2]


def test_a_smaller_task_holds_the_first_people_of_a_larger_one(tmp_path: Path):
    found = scenarios(manifest(**ANSWERING), tmp_path)
    one, three = found[1, 0.0], found[3, 0.0]
    for key in ("humans", "sounds", "callers"):
        assert (len(one[key]), len(three[key])) == (1, 3)
        assert one[key] == three[key][:1]


def test_the_callers_call_out_of_step_and_no_timeline_switches_them(tmp_path: Path):
    m = manifest(**{**ANSWERING, "answer_delays": []})
    report = cli.run(m, out=tmp_path, write=True)
    outcome = next(o for o in report.outcomes if o.item.callers == 3)
    scenario = ScenarioView(report.worlds[outcome.item.world_key] / "scenarios" / outcome.item.scenario_key).load()
    assert scenario.timeline == []
    assert [caller.answer_delay_s for caller in scenario.callers] == [None] * 3
    assert {(caller.period_s, caller.on_s) for caller in scenario.callers} == {(m.call_period_s, m.call_on_s)}
    offsets = [caller.offset_s for caller in scenario.callers]
    assert len(set(offsets)) == 3 and all(0.0 <= offset < m.call_period_s for offset in offsets)


def test_the_provenance_records_where_every_caller_hides(tmp_path: Path):
    report = cli.run(manifest(**ANSWERING), out=tmp_path, write=True)
    outcome = next(o for o in report.outcomes if o.item.callers == 3)
    design = yaml.safe_load((report.worlds[outcome.item.world_key] / "scenarios" / outcome.item.scenario_key / "provenance.yaml").read_text())["design"]
    assert [entry["name"] for entry in design["callers"]] == ["caller", "caller_2", "caller_3"]
    assert {entry["corners"] for entry in design["callers"]} == {1}
    assert design["callers"][0]["person"] == design["person"]


def test_a_limit_keeps_every_caller_count_and_delay_of_a_spot():
    assert len(cli.run(manifest(**{**ANSWERING, "spots_per_world": 2}), limit=1).outcomes) == 6


@pytest.mark.parametrize("overrides", [{"callers": [0]}, {"callers": [2, 2]}, {"answer_delays": [-1]}, {"answer_delays": [1, 1.0]}, {"answer_delays": ["soon"]}, {"answer_delays": [float("inf")]}])
def test_caller_counts_and_delays_out_of_range_or_repeated_are_refused(overrides: dict[str, object]):
    with pytest.raises(pydantic.ValidationError, match=next(iter(overrides))):
        manifest(**overrides)


def test_call_outs_without_callers_are_refused():
    with pytest.raises(pydantic.ValidationError, match="callout_every_s"):
        manifest(suite={"callout_every_s": 10})


def test_call_outs_in_step_with_the_own_calls_are_refused():
    with pytest.raises(pydantic.ValidationError, match="same moment"):
        manifest(**{**ANSWERING, "call_period_s": 10.0, "suite": {"callout_every_s": 20}})
    assert manifest(**{**ANSWERING, "call_period_s": 10.0, "suite": {"callout_every_s": 23}}).suite.callout_every_s == 23.0


def test_everyone_but_the_first_calls_at_a_phase_drawn_per_spot(tmp_path: Path):
    report = cli.run(manifest(**{**ANSWERING, "spots_per_world": 2, "callers": [2], "answer_delays": [0]}), out=tmp_path, write=True)
    offsets = {o.item.spot_key: [c["offset_s"] for c in yaml.safe_load((report.worlds[o.item.world_key] / "scenarios" / o.item.scenario_key / "scenario.yaml").read_text())["callers"]] for o in report.outcomes}
    first, second = offsets.values()
    assert first[0] == second[0] == 1.0
    assert first[1] != second[1]


def test_only_a_task_with_answers_records_the_hearing_launch_key(tmp_path: Path):
    for answer_delays, hears in (([0], True), ([], None)):
        report = cli.run(manifest(**{**ANSWERING, "callers": [1], "answer_delays": answer_delays}), out=tmp_path / str(hears), write=True)
        (outcome,) = report.outcomes
        run = yaml.safe_load((report.worlds[outcome.item.world_key] / "scenarios" / outcome.item.scenario_key / "provenance.yaml").read_text())["run"]
        assert run.get("auditory.pedestrian_listeners.enabled") is hears
