"""M2-B semantics write path and scenario timeline on a real EpisodeNode."""

from __future__ import annotations

import asyncio
import contextlib
import typing

import pytest
from arena_runtime.testing.env_host import NodeLog, release_node
from semantics_rig import Placer, installed_cabinet, on_running_env, spawn_cabinet, start_episode


@pytest.fixture
def assets() -> typing.Iterator[dict]:
    with installed_cabinet() as model:
        yield {"cabinet": model}


# ---------------------------------------------------------------------------
# environment_manager kind grouping
# ---------------------------------------------------------------------------


def test_route_semantics_splits_gate_and_plate_off_door() -> None:
    from arena_simulation_setup.shared.semantics import parse_semantics

    from arena_runtime.env.environment_manager import _route_semantics

    cfgs = parse_semantics(
        [
            {"preset": "gate", "params": {"authorized": [], "unlock_on": "alarm"}},
            {"preset": "pressure_plate", "params": {"position": [1.0, 2.0]}},
        ],
    )
    extras = _route_semantics(cfgs, "door")
    assert sorted(extras) == ["gate", "pressure_plate"]
    assert {c.name for c in extras["gate"]} == {"locked", "blocked"}
    assert {c.name for c in extras["pressure_plate"]} == {"pressed"}


def test_route_semantics_splits_plate_off_elevator() -> None:
    from arena_simulation_setup.shared.semantics import parse_semantics

    from arena_runtime.env.environment_manager import _route_semantics

    cfgs = parse_semantics([{"preset": "pressure_plate", "params": {"position": [1.0, 2.0]}}])
    extras = _route_semantics(cfgs, "elevator")
    assert sorted(extras) == ["pressure_plate"]
    assert {c.name for c in extras["pressure_plate"]} == {"pressed"}


def test_plate_position_and_driven_door_are_realized_and_other_kinds_stay() -> None:
    from arena_simulation_setup.shared.semantics import parse_semantics

    from arena_runtime.env.environment_manager import _attachments, _route_semantics
    from arena_runtime.env.realizer import Realizer

    realizer = Realizer(Realizer._Configuration(x=5.0, y=-3.0, prefix="env_2"))
    cfgs = parse_semantics(
        [
            {"preset": "gate", "params": {"authorized": [], "unlock_on": "alarm"}},
            {"preset": "pressure_plate", "params": {"position": [1.0, 2.0], "radius": 0.5, "drives": "lab_door"}},
        ],
    )
    attached = dict(_attachments(realizer, _route_semantics(cfgs, "door"), ""))
    assert [c.params["position"] for c in attached["pressure_plate"]] == [[6.0, -1.0]]
    assert [c.params["drives"] for c in attached["pressure_plate"]] == [realizer.prefix("lab_door", "")]
    assert [c.params["radius"] for c in attached["pressure_plate"]] == [0.5]
    assert attached["gate"] == _route_semantics(cfgs, "door")["gate"]


def test_route_semantics_base_vocabulary_field_on_door_raises() -> None:
    """Door state publishes intrinsically now: annotating a door-vocabulary field is stale."""
    from arena_simulation_setup.shared.semantics import parse_semantics

    from arena_runtime.env.environment_manager import _route_semantics

    cfgs = parse_semantics([{"state": "progress"}])
    with pytest.raises(ValueError, match="every door publishes 'progress' intrinsically"):
        _route_semantics(cfgs, "door")


def test_route_semantics_unknown_field_raises() -> None:
    from arena_simulation_setup.shared.semantics import parse_semantics

    from arena_runtime.env.environment_manager import _route_semantics

    cfgs = parse_semantics([{"state": "not_a_real_field"}])
    with pytest.raises(ValueError, match="is not attachable to a door host"):
        _route_semantics(cfgs, "door")


# ---------------------------------------------------------------------------
# sound semantics write path (M2 engine dispatch through the real chain)
# ---------------------------------------------------------------------------


def test_fire_timeline_entry_writes_sound_sounding_predicate(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    async def body(env: typing.Any, rig: typing.Any) -> None:
        entry = TimelineEntry(set=[{"entity": "ward_siren", "field": "sounding", "value": "true"}], at=0.0)
        env.register_timeline([entry], 7)
        env._fire_timeline_entry(0, entry)
        (snap,) = [s for s in env._simulator.semantics_snapshot() if s.entity == env._semantic_names["ward_siren"]]
        assert snap.predicates["sounding"] is True

    asyncio.run(on_running_env(body, world="mechanisms_regimes"))


async def _fire_and_drain(env: typing.Any, entry: typing.Any) -> None:
    env.register_timeline([entry], 7)
    env._fire_timeline_entry(0, entry)
    while env._stimulus_tasks:
        await asyncio.gather(*env._stimulus_tasks, return_exceptions=True)
        await asyncio.sleep(0)


async def _stimulus_warnings(log: NodeLog) -> list[str]:
    from rcl_interfaces.msg import Log

    await log.settle()
    return [line for line in log.lines(Log.WARN) if line.startswith("timeline stimulus")]


def _timeline_fields(env: typing.Any) -> dict[str, str]:
    state = env._timeline_semantic_state()
    return dict(zip(state.discrete_names, state.discrete_values, strict=True))


def test_fire_timeline_entry_sends_one_stimulus_per_agent(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    entry = TimelineEntry.parse({"at": 8.0, "stimulus": [{"agents": ["d_1", "d_2"], "need": "form"}, {"agents": ["edge_0"], "need": "go", "intensity": 0.5}]})

    async def body(env: typing.Any, rig: typing.Any) -> None:
        log = NodeLog(rig.probe, env)
        await _fire_and_drain(env, entry)
        assert env._human_simulator.stimuli == [("d_1", "form", 1.0), ("d_2", "form", 1.0), ("edge_0", "go", 0.5)]
        assert await _stimulus_warnings(log) == []

    asyncio.run(on_running_env(body, recording=True))


def test_refused_or_failing_stimulus_is_logged_not_raised(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    entry = TimelineEntry.parse({"at": 0.0, "stimulus": [{"agents": ["ghost", "broken", "d_1"], "need": "go"}]})

    async def body(env: typing.Any, rig: typing.Any) -> None:
        log = NodeLog(rig.probe, env)
        human = env._human_simulator
        human.outcomes = {"ghost": False, "broken": RuntimeError("service down")}
        fired_at = env._sample.t
        await _fire_and_drain(env, entry)
        assert [agent for agent, _, _ in human.stimuli] == ["ghost", "broken", "d_1"]
        assert sorted(await _stimulus_warnings(log)) == sorted(
            [
                "timeline stimulus 'go' for 'ghost' was not taken",
                "timeline stimulus 'go' for 'broken' failed: RuntimeError('service down')",
            ],
        )
        assert env._stimulus_tasks == set()
        assert list(env._stimuli_fired) == ["stimulus.d_1.go"]
        assert env._stimuli_fired["stimulus.d_1.go"] >= fired_at

    asyncio.run(on_running_env(body, recording=True))


def test_reset_cancels_a_stimulus_still_in_flight(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    entry = TimelineEntry.parse({"at": 0.0, "stimulus": [{"agents": ["edge_0"], "need": "go"}]})

    async def body(env: typing.Any, rig: typing.Any) -> None:
        log = NodeLog(rig.probe, env)
        env._human_simulator.outcomes = {"edge_0": asyncio.Event()}
        env.register_timeline([entry], 7)
        env._fire_timeline_entry(0, entry)
        await asyncio.sleep(0)
        tasks = list(env._stimulus_tasks)
        env.reset_timeline()
        await asyncio.gather(*tasks, return_exceptions=True)
        assert [agent for agent, _, _ in env._human_simulator.stimuli] == ["edge_0"]
        assert env._stimulus_tasks == set()
        assert env._stimuli_fired == {}
        assert await _stimulus_warnings(log) == []

    asyncio.run(on_running_env(body, recording=True))


def test_a_stimulus_answered_before_a_reset_is_not_recorded_after_it(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    entry = TimelineEntry.parse({"at": 0.0, "stimulus": [{"agents": ["edge_0"], "need": "go"}]})

    async def body(env: typing.Any, rig: typing.Any) -> None:
        log = NodeLog(rig.probe, env)
        await _fire_and_drain(env, entry)
        assert list(env._stimuli_fired) == ["stimulus.edge_0.go"]
        env.reset_timeline()
        assert env._human_simulator.stimuli == [("edge_0", "go", 1.0)]
        assert env._stimuli_fired == {}
        assert await _stimulus_warnings(log) == []

    asyncio.run(on_running_env(body, recording=True))


def test_accepted_stimulus_records_the_sim_time_of_its_firing_tick(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    entry = TimelineEntry.parse({"at": 0.0, "stimulus": [{"agents": ["edge_0", "ghost"], "need": "go"}]})

    async def body(env: typing.Any, rig: typing.Any) -> None:
        env._human_simulator.outcomes = {"ghost": False}
        fired_at = env._sample.t
        env.register_timeline([entry], 7)
        env._fire_timeline_entry(0, entry)
        while env._stimulus_tasks:
            await asyncio.gather(*env._stimulus_tasks, return_exceptions=True)
            await asyncio.sleep(0)
        state = env._timeline_semantic_state()
        assert (state.entity, state.kind) == (env._realizer.prefix("timeline"), "timeline")
        assert _timeline_fields(env) == {"stimulus.edge_0.go": str(fired_at)}

    asyncio.run(on_running_env(body, recording=True))


def test_a_stimulus_fired_again_keeps_its_first_firing_time(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    go = TimelineEntry.parse({"at": 0.0, "stimulus": [{"agents": ["edge_0"], "need": "go"}]})
    form = TimelineEntry.parse({"at": 0.0, "stimulus": [{"agents": ["edge_0"], "need": "form"}]})

    async def body(env: typing.Any, rig: typing.Any) -> None:
        await _fire_and_drain(env, go)
        first = _timeline_fields(env)["stimulus.edge_0.go"]
        while env._sample.t <= float(first):
            await asyncio.sleep(0.02)
        await _fire_and_drain(env, go)
        await _fire_and_drain(env, form)
        fields = _timeline_fields(env)
        assert fields["stimulus.edge_0.go"] == first
        assert float(fields["stimulus.edge_0.form"]) > float(first)

    asyncio.run(on_running_env(body, recording=True))


def test_semantic_snapshot_carries_the_timeline_entity(rclpy_context: object, fake_task_layer: object) -> None:
    import arena_runtime_msgs.msg
    import rclpy.qos
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    entry = TimelineEntry.parse({"at": 0.0, "stimulus": [{"agents": ["d_1"], "need": "form"}]})

    async def body(env: typing.Any, rig: typing.Any) -> None:
        received: list = []
        qos = rclpy.qos.QoSProfile(depth=50, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
        rig.probe.create_subscription(arena_runtime_msgs.msg.SemanticSnapshot, f"{env.get_fully_qualified_name()}/state/semantics", received.append, qos)
        timeline = env._realizer.prefix("timeline")

        def latest() -> list:
            return [(e.entity, e.kind, list(e.discrete_names)) for m in received[-1:] for e in m.entities if e.entity == timeline]

        await until(lambda: latest() == [(timeline, "timeline", [])], "the empty timeline entity")
        await _fire_and_drain(env, entry)
        await until(lambda: latest() == [(timeline, "timeline", ["stimulus.d_1.form"])], "the fired stimulus in the snapshot")

    asyncio.run(on_running_env(body, recording=True))


async def until(pred: typing.Callable[[], bool], what: str, timeout: float = 30.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not pred():
        assert loop.time() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------
# value coercion / stringification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "value", "coerced"),
    [
        ("predicate", "true", True),
        ("predicate", "False", False),
        ("continuous", "1.5", 1.5),
        ("discrete", "lobby", "lobby"),
    ],
)
def test_coerce_zone_value(kind: str, value: str, coerced: object) -> None:
    from arena_runtime.env.episode_node import EpisodeNode

    assert EpisodeNode._coerce_zone_value(kind, value) == coerced


@pytest.mark.parametrize(("kind", "value"), [("predicate", "maybe"), ("continuous", "fast")])
def test_coerce_zone_value_malformed(kind: str, value: str) -> None:
    from arena_runtime.env.episode_node import EpisodeNode

    with pytest.raises(ValueError, match="malformed value"):
        EpisodeNode._coerce_zone_value(kind, value)


def test_norm_token_booleans_render_lowercase() -> None:
    from arena_runtime.env.episode_node import EpisodeNode

    assert EpisodeNode._norm_token(True) == "true"
    assert EpisodeNode._norm_token(False) == "false"
    assert EpisodeNode._norm_token(1.5) == "1.5"


# ---------------------------------------------------------------------------
# timeline value resolution (seeded determinism)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _bare_node() -> typing.Iterator[typing.Any]:
    import uuid

    from arena_runtime.env.episode_node import EpisodeNode

    loop = asyncio.new_event_loop()

    async def build() -> typing.Any:
        return EpisodeNode(namespace=f"/writepath_{uuid.uuid4().hex[:8]}")

    node = loop.run_until_complete(build())
    try:
        yield node
    finally:
        node._heartbeat_stop.set()
        release_node(node)
        loop.close()


def _armed(node: typing.Any, entries: list, seed: int = 7) -> None:
    node.register_timeline(entries, seed)


def _resolved(seed: int, value: str) -> str:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    with _bare_node() as node:
        _armed(node, [TimelineEntry(set=[{"entity": "a", "field": "x", "value": value}], at=0.0)], seed)
        return node._resolve_timeline_value(value, 0)


@pytest.mark.parametrize("value", ["true", "a..b"])
def test_resolve_timeline_value_verbatim(value: str, rclpy_context: object, fake_task_layer: object) -> None:
    assert _resolved(5, value) == value


def test_resolve_timeline_value_range_is_seeded(rclpy_context: object, fake_task_layer: object) -> None:
    a = _resolved(5, "1.0..2.0")
    b = _resolved(5, "1.0..2.0")
    assert a == b
    assert 1.0 <= float(a) <= 2.0


def test_resolve_timeline_value_range_differs_by_seed(rclpy_context: object, fake_task_layer: object) -> None:
    assert _resolved(5, "0.0..1000.0") != _resolved(6, "0.0..1000.0")


# ---------------------------------------------------------------------------
# timeline evaluation (at / every / when)
# ---------------------------------------------------------------------------


def test_timeline_at_fires_once(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    async def body(node: typing.Any, rig: typing.Any) -> None:
        _armed(node, [TimelineEntry(set=[{"entity": "a", "field": "x", "value": "1"}], at=12.0)])
        state = node._timeline_state[0]
        node._evaluate_timeline(100.0)
        assert not state["fired"]
        node._evaluate_timeline(111.0)
        assert not state["fired"]
        node._evaluate_timeline(112.5)
        assert state["fired"]
        node._evaluate_timeline(200.0)
        assert state["fired"]

    asyncio.run(on_running_env(body))


def test_timeline_every_fires_each_period(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    async def body(node: typing.Any, rig: typing.Any) -> None:
        _armed(node, [TimelineEntry(set=[{"entity": "a", "field": "x", "value": "1"}], every=5.0)])
        state = node._timeline_state[0]
        node._evaluate_timeline(0.0)
        node._evaluate_timeline(4.0)
        assert state["next"] == 5.0
        node._evaluate_timeline(5.0)
        assert state["next"] == 10.0
        node._evaluate_timeline(10.0)
        assert state["next"] == 15.0

    asyncio.run(on_running_env(body))


def test_timeline_every_first_fires_at_offset(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    async def body(node: typing.Any, rig: typing.Any) -> None:
        _armed(node, [TimelineEntry(set=[{"entity": "a", "field": "x", "value": "1"}], every=6.0, offset=2.0)])
        state = node._timeline_state[0]
        node._evaluate_timeline(0.0)
        node._evaluate_timeline(1.9)
        assert state["next"] == 2.0
        node._evaluate_timeline(2.0)
        assert state["next"] == 8.0
        node._evaluate_timeline(7.9)
        assert state["next"] == 8.0
        node._evaluate_timeline(8.0)
        assert state["next"] == 14.0

    asyncio.run(on_running_env(body))


def test_timeline_every_respects_until(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    async def body(node: typing.Any, rig: typing.Any) -> None:
        _armed(node, [TimelineEntry(set=[{"entity": "a", "field": "x", "value": "1"}], every=5.0, until=6.0)])
        state = node._timeline_state[0]
        node._evaluate_timeline(0.0)
        node._evaluate_timeline(5.0)
        assert state["next"] == 10.0
        node._evaluate_timeline(20.0)
        assert state["next"] == 10.0

    asyncio.run(on_running_env(body))


def _at_once() -> typing.Any:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    return TimelineEntry.parse({"at": 0.0, "stimulus": [{"agents": ["edge_0"], "need": "go"}]})


def _when_entry(when: object) -> typing.Any:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    return TimelineEntry.parse({"when": when, "stimulus": [{"agents": ["edge_0"], "need": "go"}]})


async def _fired(env: typing.Any) -> int:
    await asyncio.sleep(0.6)
    return len(env._human_simulator.stimuli)


async def _set(env: typing.Any, entity: str, field: str, value: str) -> None:
    import arena_runtime_msgs.srv

    response = await env._cb_set_semantic(arena_runtime_msgs.srv.SetSemantic.Request(entity=entity, field=field, value=value), arena_runtime_msgs.srv.SetSemantic.Response())
    assert response.success, response.error_msg


def test_timeline_when_fires_on_rising_edge(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: typing.Any, rig: typing.Any) -> None:
        siren = env._semantic_names["ward_siren"]
        await _set(env, siren, "volume_db", "0.0")
        episode = await start_episode(env)
        env.register_timeline([_when_entry({"entity": "ward_siren", "field": "volume_db", "is": 1})], 7)
        assert await _fired(env) == 0
        await _set(env, siren, "volume_db", "1.0")
        assert await _fired(env) == 1
        assert await _fired(env) == 1
        fake_task_layer.task.finished = True
        await asyncio.wait_for(episode, 60.0)

    asyncio.run(on_running_env(body, recording=True, world="mechanisms_regimes"))


def test_timeline_when_takes_a_structured_family_node_with_a_hold(assets: dict, rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: typing.Any, rig: typing.Any) -> None:
        episode = await start_episode(env)
        cabinet = await spawn_cabinet(env, assets["cabinet"])
        env.register_timeline([_when_entry({"some": f"{cabinet}.openness", "ge": 0.9, "for": 2})], 7)
        assert await _fired(env) == 0
        assert env._set_semantic(cabinet, "target", "open")
        await until(lambda: env._semantic_value(cabinet, "state") == "open", "the cabinet to open")
        assert len(env._human_simulator.stimuli) == 0
        await until(lambda: len(env._human_simulator.stimuli) == 1, "the hold to elapse")
        assert await _fired(env) == 1
        fake_task_layer.task.finished = True
        await asyncio.wait_for(episode, 60.0)

    asyncio.run(on_running_env(body, recording=True))


async def _robots_episode(env: typing.Any, rig: typing.Any, entry: typing.Any, robots: dict[str, tuple[float, float]]) -> tuple[typing.Any, asyncio.Task]:
    placer = Placer(env, rig)
    for name, (x, y) in robots.items():
        await placer.place("jackal", name, x, y)
    episode = await start_episode(env)
    env.register_timeline([entry], 7)
    return placer, episode


def test_timeline_robot_within_a_point_fires_for_a_robot_named_after_its_model(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: typing.Any, rig: typing.Any) -> None:
        placer, episode = await _robots_episode(env, rig, _when_entry("robot within 2.0 of 5.0,0.0"), {"jackal": (0.0, 0.0)})
        assert await _fired(env) == 0
        placer.move("jackal", 3.5, 0.0)
        assert await _fired(env) == 1
        assert await _fired(env) == 1
        fake_task_layer.task.finished = True
        placer.stop()
        await asyncio.wait_for(episode, 60.0)

    asyncio.run(on_running_env(body, recording=True))


def test_timeline_robot_within_fires_when_any_robot_of_the_env_holds(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: typing.Any, rig: typing.Any) -> None:
        entry = _when_entry("robot within 1.0 of 0.0,0.0")
        placer, episode = await _robots_episode(env, rig, entry, {"jackal": (5.0, 0.0), "burger": (4.0, 0.0)})
        assert await _fired(env) == 0
        placer.move("burger", 0.5, 0.0)
        assert await _fired(env) == 1
        fake_task_layer.task.finished = True
        placer.stop()
        await asyncio.wait_for(episode, 60.0)

    asyncio.run(on_running_env(body, recording=True))


def test_timeline_not_robot_within_fires_once_the_robot_leaves(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: typing.Any, rig: typing.Any) -> None:
        placer, episode = await _robots_episode(env, rig, _when_entry("not robot within 3.0 of 0.0,0.0"), {"jackal": (1.0, 0.0)})
        assert await _fired(env) == 0
        placer.move("jackal", 4.0, 0.0)
        assert await _fired(env) == 1
        fake_task_layer.task.finished = True
        placer.stop()
        await asyncio.wait_for(episode, 60.0)

    asyncio.run(on_running_env(body, recording=True))


def test_timeline_robot_atom_without_a_placed_robot_does_not_fire(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: typing.Any, rig: typing.Any) -> None:
        episode = await start_episode(env)
        env.register_timeline([_when_entry("not robot within 3.0 of 0.0,0.0")], 7)
        assert await _fired(env) == 0
        assert await _fired(env) == 0
        fake_task_layer.task.finished = True
        await asyncio.wait_for(episode, 60.0)

    asyncio.run(on_running_env(body, recording=True))


def test_reset_timeline_clears_state(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    entry = TimelineEntry.parse({"at": 1.0, "stimulus": [{"agents": ["edge_0"], "need": "go"}]})

    async def body(env: typing.Any, rig: typing.Any) -> None:
        await _fire_and_drain(env, entry)
        env.register_sound_levels({"env_0/alarm_sound": 88.0})
        assert env._stimuli_fired != {}
        env.reset_timeline()
        assert env._stimuli_fired == {}
        assert env._timeline == []
        assert env._timeline_state == []
        assert env._timeline_t0 is None
        assert env._sound_levels == {}

    asyncio.run(on_running_env(body, recording=True))


def test_register_conditions_sets_episode_conditions(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.shared.conditions import EpisodeCondition

    cond = EpisodeCondition.parse({"op": "eventually", "p": "robot in ward_a"})
    with _bare_node() as node:
        node.register_conditions([cond])
        assert node._episode_conditions == [cond]


def test_reset_timeline_clears_episode_conditions(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.shared.conditions import EpisodeCondition
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    with _bare_node() as node:
        _armed(node, [TimelineEntry(set=[{"entity": "a", "field": "x", "value": "1"}], at=1.0)])
        node.register_conditions([EpisodeCondition.parse({"op": "never", "p": "robot in pharmacy"})])
        node.reset_timeline()
        assert node._episode_conditions == []


def test_record_to_msg_serializes_episode_conditions(rclpy_context: object, fake_task_layer: object) -> None:
    import json

    from arena_simulation_setup.shared.conditions import EpisodeCondition

    from arena_runtime.env.task_layer import EpisodeRecord

    with _bare_node() as node:
        node.register_conditions([EpisodeCondition.parse({"op": "eventually", "p": "robot in ward_a", "text": "Deliver the package."})])
        msg = node._record_to_msg(EpisodeRecord(), {})
        assert json.loads(msg.conditions) == [{"op": "eventually", "p": "robot in ward_a", "text": "Deliver the package."}]


def test_record_to_msg_empty_conditions_serializes_empty_list(rclpy_context: object, fake_task_layer: object) -> None:
    import json

    from arena_runtime.env.task_layer import EpisodeRecord

    with _bare_node() as node:
        msg = node._record_to_msg(EpisodeRecord(), {})
        assert json.loads(msg.conditions) == []


def test_record_to_msg_carries_the_modes_and_the_full_name_params_of_the_record(rclpy_context: object, fake_task_layer: object) -> None:
    from rcl_interfaces.msg import ParameterType, ParameterValue

    from arena_runtime.env.task_layer import EpisodeRecord, decode_modes

    record = EpisodeRecord(episode_id=4, modes={"robots": ["fake_robots"], "obstacles": ["fake_obstacles"], "modules": ["a", "b"]})
    value = ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=3)
    with _bare_node() as node:
        msg = node._record_to_msg(record, {"task.fake_robots.n": value, "task.fake_obstacles.m": value})
        layer = node._task_layer_param.value

    assert decode_modes(msg.modes) == record.modes
    assert sorted(p.name for p in msg.params) == ["task.fake_obstacles.m", "task.fake_robots.n"]
    assert msg.task_layer == layer


def test_record_to_msg_carries_the_axes_of_a_runtime_with_other_axes(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime.env.task_layer import EpisodeRecord, decode_modes

    with _bare_node() as node:
        msg = node._record_to_msg(EpisodeRecord(modes={"patrol": ["loop"]}), {})

    assert decode_modes(msg.modes) == {"patrol": ["loop"]}


def test_timeline_waits_for_the_episode_to_run(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: typing.Any, rig: typing.Any) -> None:
        env.register_timeline([_at_once()], 7)
        await asyncio.sleep(0.6)
        assert env._human_simulator.stimuli == []
        episode = await start_episode(env)
        env.register_timeline([_at_once()], 7)
        async with env._reset_lock:
            await asyncio.sleep(0.6)
            assert env._human_simulator.stimuli == []
        await until(lambda: len(env._human_simulator.stimuli) >= 1, "the timeline to run after the reset lock is released")
        fake_task_layer.task.finished = True
        await asyncio.wait_for(episode, 60.0)

    asyncio.run(on_running_env(body, recording=True))


def test_added_timeline_entries_run_beside_the_scenario_timeline_in_either_order(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    scenario, added = (TimelineEntry(set=[{"entity": name, "field": "found", "value": "true"}], at=1.0) for name in ("scenario", "added"))
    with _bare_node() as node:
        node.add_timeline([added])
        _armed(node, [scenario])
        assert node._timeline == [scenario, added]
        node.reset_timeline()
        assert node._timeline == []
        _armed(node, [scenario])
        assert node._timeline == [scenario]
        node.add_timeline([added])
        assert node._timeline == [scenario, added]
        assert len(node._timeline_state) == 2
