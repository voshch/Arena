"""The callers module drives sounds and caller entities of a running dummy sim."""

from __future__ import annotations

import asyncio
import types
import uuid
from collections.abc import Awaitable, Callable

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_people_msgs.msg")

from arena_simulation_setup.tree.World.Scenario import parse_scenario

ANN = {"person": "ann", "sound": "call_ann", "period_s": 10.0, "on_s": 2.0, "offset_s": 100.0}


def _scenario(*callers: dict, x: float = 0.0):
    return parse_scenario(
        {
            "format": "arena-scenario/2",
            "humans": [{"name": "ann", "model": "Common/adult_male_casual", "pose": [x, 0.0, 0.0]}, {"name": "ben", "model": "Common/adult_male_casual", "pose": [5.0, 0.0, 0.0]}],
            "sounds": [{"name": f"call_{name}", "asset_id": "greeting", "position": [0.0, 0.0], "semantics": [{"preset": "sound", "params": {"sounding": False}}]} for name in ("ann", "ben")],
            "callers": list(callers),
        }
    )


class _People:
    """The environment manager's hearing side, reports fed by the test."""

    def __init__(self, *, deaf: bool = False) -> None:
        self.deaf = deaf
        self.listeners: list[Callable[[str, str, bool], None]] = []

    def on_person_heard(self, heard: Callable[[str, str, bool], None]) -> Callable[[], None] | None:
        if self.deaf:
            return None
        self.listeners.append(heard)
        return lambda: self.listeners.remove(heard)

    def report(self, person: str, source: str, audible: bool) -> None:
        for heard in list(self.listeners):
            heard(person, source, audible)


class _Rig:
    def __init__(self, module, ctx, clock: list[float]) -> None:
        self.module, self.ctx, self.clock = module, ctx, clock

    def value(self, entity: str, field: str) -> object:
        (snap,) = [snap for snap in self.ctx.simulator.semantics_snapshot() if snap.entity == entity]
        return snap.predicates.get(field, snap.continuous.get(field))

    async def at(self, t: float) -> None:
        self.clock[0] = 50.0 + t
        await self.module.tick()


def _on_rig(body: Callable[[_Rig], Awaitable[None]], *callers: dict, hearing: bool = True, deaf: bool = False, world: str = "house", x: float = 0.0, seed: int = 3, timeout: float = 300.0, params: dict[str, object] | None = None) -> None:
    import rclpy
    from arena_rclpy_mixins.shared import Namespace
    from arena_runtime.env.constants.rng import EpisodeRng
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.sim.dummy_simulator import DummySimulator
    from arena_rclpy_mixins.ROSParamServer import ROSParamServer
    from arena_rclpy_mixins.Time import Time
    from task_generator.tasks.modules.callers.impl import Mod_Callers
    from task_generator.tasks.registry import MODULE_MODES
    from task_generator.modes import Modes

    clock = [50.0]

    class _Node(ROSParamServer):
        @property
        def sim_time(self) -> Time:
            return Time.from_nanoseconds(int(clock[0] * 1e9))

    async def main() -> None:
        suffix = uuid.uuid4().hex[:8]
        overrides = [rclpy.Parameter(name, value=value) for name, value in (params or {}).items()]
        node = _Node(f"callers_{suffix}", start_parameter_services=False, parameter_overrides=overrides)
        try:
            realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix=""))
            rng = EpisodeRng()
            rng.reseed(seed)
            ctx = types.SimpleNamespace(
                realizer=realizer,
                simulator=DummySimulator(node=node, namespace=Namespace(f"/test/{suffix}"), realizer=realizer),
                environment_manager=_People(deaf=deaf),
                world_manager=types.SimpleNamespace(loaded_world=world),
                robots={"rob": types.SimpleNamespace(name="rob", base_frame="rob/base_link")},
                conf=types.SimpleNamespace(TIMEOUT=types.SimpleNamespace(value=timeout), PEDESTRIANS_HEAR=types.SimpleNamespace(value=hearing), RNG=rng),
            )
            task = types.SimpleNamespace(scenario=_scenario(*callers, x=x))
            meta = MODULE_MODES.meta(Modes.TM_Module.CALLERS)
            module = Mod_Callers(node=node, ctx=ctx, namespace=meta.namespace, task=task)
            module.after_reset()
            for sound in [*task.scenario.sounds, *module.episode_sounds()]:
                ctx.simulator.attach_semantics("sound", sound.name, sound.semantics)
            await body(_Rig(module, ctx, clock))
            module.teardown()
            assert ctx.environment_manager.listeners == []
            assert [snap for snap in ctx.simulator.semantics_snapshot() if snap.kind == "caller"] == []
            await ctx.simulator.stop_mechanisms()
        finally:
            node.destroy_node()

    asyncio.run(main())


def test_a_heard_call_out_is_switched_off_and_answered_after_the_delay(rclpy_context) -> None:
    async def body(rig: _Rig) -> None:
        await rig.at(0.0)
        rig.ctx.simulator.set_semantic_value("callout_rob", "sounding", "true")
        await rig.at(1.0)
        rig.ctx.environment_manager.report("ann", "callout_rob", True)
        await rig.at(3.0)
        assert rig.value("callout_rob", "sounding") is False
        assert rig.value("call_ann", "sounding") is False
        await rig.at(4.0)
        assert rig.value("call_ann", "sounding") is True
        assert rig.value("ann", "answering") is True
        await rig.at(6.0)
        assert rig.value("call_ann", "sounding") is False
        assert rig.value("ann", "answering") is False

    _on_rig(body, {**ANN, "answer_delay_s": 1.0})


def test_an_inaudible_call_out_or_another_sound_is_not_answered(rclpy_context) -> None:
    async def body(rig: _Rig) -> None:
        await rig.at(0.0)
        rig.ctx.simulator.set_semantic_value("callout_rob", "sounding", "true")
        await rig.at(1.0)
        rig.ctx.environment_manager.report("ann", "callout_rob", False)
        rig.ctx.environment_manager.report("ann", "call_ben", True)
        await rig.at(3.0)
        await rig.at(4.5)
        assert rig.value("call_ann", "sounding") is False

    _on_rig(body, {**ANN, "answer_delay_s": 1.0})


def test_a_found_person_is_switched_off(rclpy_context) -> None:
    async def body(rig: _Rig) -> None:
        await rig.at(0.0)
        await rig.at(1.0)
        assert rig.value("call_ann", "sounding") is True
        rig.ctx.simulator.set_semantic_value("ann", "found", "true")
        await rig.at(1.1)
        assert rig.value("call_ann", "sounding") is False

    _on_rig(body, {**ANN, "offset_s": 0.5})


@pytest.mark.parametrize(("timeout", "missed"), [(300.0, 300.0), (float("inf"), -1.0)])
def test_a_missed_person_reads_the_episode_timeout(rclpy_context, timeout: float, missed: float) -> None:
    async def body(rig: _Rig) -> None:
        await rig.at(0.0)
        assert rig.value("ann", "find_s") == missed

    _on_rig(body, ANN, timeout=timeout)


def test_answers_without_pedestrian_hearing_are_refused(rclpy_context) -> None:
    async def body(rig: _Rig) -> None:
        raise AssertionError("the reset went through")

    with pytest.raises(ValueError, match="auditory.pedestrian_listeners.enabled"):
        _on_rig(body, {**ANN, "answer_delay_s": 1.0}, hearing=False)


def test_callers_that_never_answer_need_no_pedestrian_hearing(rclpy_context) -> None:
    async def body(rig: _Rig) -> None:
        await rig.at(0.0)

    _on_rig(body, ANN, hearing=False)


def test_a_scenario_without_callers_adds_nothing(rclpy_context) -> None:
    async def body(rig: _Rig) -> None:
        await rig.at(0.0)
        assert rig.module.episode_sounds() == []
        assert rig.value("call_ann", "sounding") is False

    _on_rig(body, hearing=False)


def test_each_robot_carries_a_call_out_sound_with_the_set_level(rclpy_context) -> None:
    async def body(rig: _Rig) -> None:
        (sound,) = rig.module.episode_sounds()
        assert (sound.name, sound.frame, sound.asset_id) == ("callout_rob", "rob/base_link", "greeting")
        assert rig.value("callout_rob", "volume_db") == 80.0
        await rig.at(0.0)
        await rig.at(5.0)
        assert rig.value("callout_rob", "sounding") is True

    _on_rig(body, ANN, params={"task.callers.callout_db": 80.0, "task.callers.callout_every_s": 5.0})


def test_answers_without_anyone_reporting_what_people_hear_are_refused(rclpy_context) -> None:
    async def body(rig: _Rig) -> None:
        raise AssertionError("the reset went through")

    with pytest.raises(ValueError, match="acoustics:=arena"):
        _on_rig(body, {**ANN, "answer_delay_s": 1.0}, deaf=True)


def _random_delays(*others: dict, **rig: object) -> list[float]:
    delays: list[float] = []

    async def body(rig: _Rig) -> None:
        delays.extend(rig.module._voices.delay("ann") for _ in range(3))

    _on_rig(body, *others, {**ANN, "answer_delay_s": "random"}, **rig)
    return delays


def test_random_delays_belong_to_the_episode_the_person_the_spot_and_the_world(rclpy_context) -> None:
    ben = {**ANN, "person": "ben", "sound": "call_ben", "answer_delay_s": "random"}
    alone = _random_delays()
    assert alone == _random_delays() == _random_delays(ben)
    assert alone != _random_delays(seed=4)
    assert alone != _random_delays(x=2.0)
    assert alone != _random_delays(world="barn")
