"""Callers, sounds and the task together: what reaches the acoustics over two episodes of an env with a prefix."""

from __future__ import annotations

import asyncio
import shutil
import types
import uuid

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_people_msgs.msg")

from arena_simulation_setup.tree.World.Scenario import Scenario, parse_scenario

WORLD = """\
format: arena-world/2
levels:
- id: '0'
  zones:
  - name: room
    polygon: [[0, 0], [4, 0], [4, 4], [0, 4]]
"""


def _scenario() -> Scenario:
    return parse_scenario(
        {
            "format": "arena-scenario/2",
            "humans": [{"name": "ann", "model": "Common/adult_male_casual", "pose": [1.0, 1.0, 0.0]}],
            "sounds": [{"name": "call_ann", "asset_id": "greeting", "position": [1.0, 1.0], "semantics": [{"preset": "sound", "params": {"sounding": False}}]}],
            "callers": [{"person": "ann", "sound": "call_ann", "period_s": 10.0, "on_s": 2.0, "offset_s": 100.0, "answer_delay_s": 1.0}],
        }
    )


def test_a_call_out_and_its_answer_reach_the_acoustics_in_every_episode(rclpy_context) -> None:
    import rclpy
    from arena_rclpy_mixins.Async import AsyncNode
    from arena_rclpy_mixins.ROSParamServer import ROSParamServer
    from arena_rclpy_mixins.ServiceNamespace import ServiceNamespace
    from arena_rclpy_mixins.shared import Namespace
    from arena_rclpy_mixins.Time import Time
    from arena_runtime.acoustics import SoundEmission
    from arena_runtime.acoustics.noop import NoopAcousticsSimulator
    from arena_runtime.env.constants.rng import EpisodeRng
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.sim.dummy_simulator import DummySimulator
    from arena_simulation_setup.tree import local_root
    from task_generator.modes import Modes
    from task_generator.tasks.obstacles.scenario.impl import TM_Scenario
    from task_generator.tasks.task import Task

    now = [0.0]
    emitted: list[SoundEmission] = []
    listeners: list = []

    class _Node(ServiceNamespace, ROSParamServer, AsyncNode):
        @property
        def sim_time(self) -> Time:
            return Time.from_nanoseconds(int(now[0] * 1e9))

    class _Acoustics(NoopAcousticsSimulator):
        def emit_sounds(self, sounds: list[SoundEmission]) -> None:
            emitted[:] = sounds

    class _Loaded(TM_Scenario):
        """The obstacle mode of an episode whose scenario is loaded."""

        def __init__(self, scenario: Scenario) -> None:
            self.scenario = scenario

    class _Robots:
        async def tick(self, ended: dict, assigned: list) -> None:
            del ended, assigned

    def on_person_heard(heard):
        listeners.append(heard)
        return lambda: listeners.remove(heard)

    suffix = uuid.uuid4().hex[:8]
    ns = Namespace(f"/test/callers_{suffix}")
    world = f"callers_{suffix}"
    world_dir = local_root() / "worlds" / world
    world_dir.mkdir(parents=True)
    (world_dir / "world.yaml").write_text(WORLD)

    async def main() -> None:
        node = _Node(f"callers_{suffix}", namespace=str(ns), parameter_overrides=[rclpy.Parameter("task.callers.callout_every_s", value=20.0)])
        realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix="env_7"))
        simulator = DummySimulator(node=node, namespace=ns, realizer=realizer)
        value = types.SimpleNamespace
        ctx = value(
            realizer=realizer,
            simulator=simulator,
            acoustics_simulator=_Acoustics(node=node, namespace=ns),
            environment_manager=value(on_person_heard=on_person_heard),
            world_manager=value(loaded_world=world),
            robots={"rob": value(name="rob", base_frame="rob/base_link")},
            conf=value(KG_DERIVE=value(value="auto"), TIMEOUT=value(value=300.0), PEDESTRIANS_HEAR=value(value=True), RNG=EpisodeRng()),
            episode=value(register_sound_levels=lambda levels: None),
        )
        try:
            task = Task(node=node, ctx=ctx, params=value())
            task._Task__tm_obstacles = _Loaded(_scenario())
            task._Task__tm_robots = _Robots()
            task._bind_modules([Modes.TM_Module.CALLERS, Modes.TM_Module.SOUNDS])
            sounds = task._Task__module_instances[Modes.TM_Module.SOUNDS]

            async def sounding(t: float) -> set[str]:
                now[0] = start + t
                await task.tick({}, [])
                await sounds._publish_sources()
                return {sound.entity for sound in emitted if sound.active}

            for start in (50.0, 400.0):
                ctx.conf.RNG.reseed(0)
                for module in task._Task__modules:
                    module.before_reset()
                task.after_reset()
                assert await sounding(0.0) == set()
                assert await sounding(20.0) == {"env_7/callout_rob"}
                for heard in listeners:
                    heard("ann", "env_7/callout_rob", True)
                assert await sounding(22.0) == set()
                assert await sounding(23.0) == {"env_7/call_ann"}
                assert next(sound.frame_id for sound in emitted if sound.entity == "env_7/callout_rob") == "env_7/rob/base_link"
                simulator.set_semantic_value("env_7/ann", "found", "true")
                assert await sounding(23.5) == set()
            task._bind_modules([])
            assert listeners == []
        finally:
            await simulator.stop_mechanisms()
            node.destroy_node()

    try:
        asyncio.run(main())
    finally:
        shutil.rmtree(world_dir)
