"""Every simulator body of a walker is deleted with its walker."""

from __future__ import annotations

import asyncio
import itertools
import typing

import numpy as np
import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_humansim_msgs.srv")

from arena_humansim_msgs.msg import AgentFrame, AgentMeta
from arena_people_msgs.msg import Pedestrian, PedestrianFrame, Pedestrians
from humansim_bridge_rig import BridgeRig
from arena_runtime.humans.crowd import Crowd
from arena_runtime.humans.gait import GaitGenerator
from arena_runtime.humans.wire import frame_pedestrians
from arena_runtime.shared import DynamicObstacle, Pose, Position, Region
from arena_runtime.sim.dummy_simulator import DummySimulator
from std_msgs.msg import Header


class _Simulator(DummySimulator):
    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)
        self.deleted: list[list[str]] = []
        self.spawned: list[list[str]] = []
        self.updated: list[list[str]] = []
        self.batches: list[Pedestrians] = []
        self.expected: list[str] = []

    async def pedestrian_delete(self, pedestrians: typing.Sequence[typing.Any]) -> typing.Sequence[bool]:
        self.deleted.append([pedestrian.sim_path for pedestrian in pedestrians])
        return await super().pedestrian_delete(pedestrians)

    async def pedestrian_spawn(self, pedestrians: typing.Sequence[typing.Any]) -> typing.Sequence[bool]:
        self.spawned.append([pedestrian.sim_path for pedestrian in pedestrians])
        return await super().pedestrian_spawn(pedestrians)

    def pedestrian_expect(self, pedestrians: typing.Sequence[typing.Any]) -> bool:
        self.expected = [pedestrian.model.name for pedestrian in pedestrians]
        return bool(pedestrians)

    async def pedestrian_update(self, frame: PedestrianFrame) -> typing.Sequence[bool]:
        self.updated.append(list(frame.name))
        self.batches.append(Pedestrians(header=frame.header, pedestrians=frame_pedestrians(frame)))
        return await super().pedestrian_update(frame)


def _walker(name: str, spawn_delay: float = 0.0) -> DynamicObstacle:
    walker = DynamicObstacle(name=name, model="arenian", pose=Pose(Position(0.0, 0.0)), waypoints=[], spawn_delay=spawn_delay)
    walker.sim_path = f"env_0/{name}"
    return walker


@pytest.fixture
def rig() -> typing.Iterator[BridgeRig]:
    with BridgeRig(simulator=_Simulator) as rig:
        yield rig


def _frame(*agent_ids: int) -> AgentFrame:
    count = len(agent_ids)
    return AgentFrame(agent_id=list(agent_ids), x=[1.0] * count, y=[2.0] * count, theta=[0.0] * count, vx=[0.0] * count, vy=[0.0] * count, animation_state=[0] * count, desired_velocity=[1.2] * count)


def _walkers(rig: BridgeRig, flow: set[int], bridge: dict[int, str]) -> None:
    """Scenario walkers spawned under the given engine ids, flow walkers spawned from the engine frame."""
    for agent_id, name in sorted(bridge.items()):
        rig.engine.ids = itertools.count(agent_id)
        rig.run(rig.bridge.spawn_dynamic_obstacles([_walker(name)]))
    if not flow:
        return
    rig.bridge._agent_meta_callback(AgentMeta(agent_id=sorted(flow), agent_type=["adult"] * len(flow)))
    rig.bridge._agent_states_callback(_frame(*sorted(flow)))

    async def spawn_flow() -> None:
        task = asyncio.create_task(rig.bridge._pedestrian_update_loop())
        try:
            async with asyncio.timeout(10.0):
                while not {rig.realizer.prefix(f"flow_{aid}") for aid in flow} <= set(rig.bridge._agent_ids()):
                    await asyncio.sleep(0.02)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    rig.run(spawn_flow())
    rig.simulator.deleted.clear()


def _name_is_known(rig: BridgeRig, name: str) -> bool:
    return rig.run(rig.bridge.pedestrian_teleport({name: (0.0, 0.0)}))


def test_a_reset_deletes_the_bodies_of_the_flow_agents_it_removed(rig: BridgeRig) -> None:
    _walkers(rig, flow={1220, 7, 31}, bridge={100: "scenario_ped_100"})
    assert rig.run(rig.bridge._remove_pedestrians_impl())
    assert rig.simulator.deleted == [[rig.realizer.prefix(f"flow_{aid}") for aid in (7, 31, 1220)]]
    assert not _name_is_known(rig, rig.realizer.prefix("flow_7"))


def test_a_reset_without_flow_agents_deletes_nothing(rig: BridgeRig) -> None:
    _walkers(rig, flow=set(), bridge={100: "scenario_ped_100"})
    assert rig.run(rig.bridge._remove_pedestrians_impl())
    assert rig.simulator.deleted == []


def test_the_bodies_go_even_when_the_engine_reports_a_failed_removal() -> None:
    with BridgeRig(simulator=_Simulator, removed=False) as rig:
        _walkers(rig, flow={4}, bridge={})
        assert not rig.run(rig.bridge._remove_pedestrians_impl())
        assert rig.simulator.deleted == [[rig.realizer.prefix("flow_4")]]


def _crowd(*peds: tuple[int, str]) -> Crowd:
    n = len(peds)
    ids, names = [agent_id for agent_id, _ in peds], [name for _, name in peds]
    flat = np.zeros(n)
    return Crowd(Header(frame_id="map"), ids, names, [""] * n, [None] * n, np.zeros((n, 3)), np.zeros((n, 4)), np.zeros((n, 3)), [0] * n, flat, flat, flat, [-1] * n, [0] * n)


def _ped(agent_id: int, name: str) -> Pedestrian:
    return Pedestrian(id=agent_id, name=name)


def test_the_simulator_gets_a_walker_only_under_the_name_of_its_body(rig: BridgeRig) -> None:
    _walkers(rig, flow={7}, bridge={100: "scenario_ped_100"})
    named = rig.bridge._named(_crowd((7, "env_0/flow_7"), (8, "8"), (7, "7"), (100, "env_0/scenario_ped_100")))
    assert [ped.name for ped in named.pedestrians] == ["env_0/flow_7", "env_0/scenario_ped_100"]
    assert named.header.frame_id == "map"


def test_an_update_pass_never_hands_the_simulator_a_walker_under_its_bare_id(rig: BridgeRig) -> None:
    rig.bridge._agent_meta_callback(AgentMeta(agent_id=[8], agent_type=["adult"]))
    rig.bridge._agent_states_callback(_frame(8))

    async def update_once() -> None:
        task = asyncio.create_task(rig.bridge._pedestrian_update_loop())
        try:
            async with asyncio.timeout(10.0):
                while not rig.simulator.updated:
                    await asyncio.sleep(0.02)
        finally:
            task.cancel()
            await task

    rig.run(update_once())
    body_name = rig.realizer.prefix("flow_8")
    assert rig.simulator.spawned == [[body_name]] and _name_is_known(rig, body_name)
    assert rig.simulator.updated == [[]]


def test_a_possessed_walker_reaches_the_simulator_with_a_body_pose_from_its_streamed_gait(rig: BridgeRig) -> None:
    _walkers(rig, flow=set(), bridge={100: "scenario_ped_100"})
    name = "env_0/scenario_ped_100"
    gait = GaitGenerator()
    streamed = _ped(100, name)
    streamed.animation_state = Pedestrian.WALKING
    streamed.twist.linear.x = 1.0
    streamed.joint_state = gait.joint_state(gait.compute(100, Pedestrian.WALKING, 1.0, 0.05))
    batch = Pedestrians(pedestrians=[streamed])
    batch.header.frame_id = "map"
    batch.header.stamp.sec = 1
    rig.run(rig.bridge._on_human_stream(batch))
    [relayed] = rig.simulator.batches[-1].pedestrians
    assert relayed.name == name
    assert 4 * len(relayed.body.joints) == len(relayed.body.rotations) > 0
    assert not set(relayed.joint_state.name) & set(GaitGenerator.JOINT_NAMES)

    rig.run(rig.bridge.relay_pedestrian_update(Pedestrians(pedestrians=[_ped(100, name), _ped(7, "env_0/flow_7")])))
    possessed, free = rig.simulator.batches[-1].pedestrians
    assert possessed.body.joints and not free.body.joints


def test_the_published_roster_holds_only_walkers_named_by_their_body(rig: BridgeRig) -> None:
    _walkers(rig, flow=set(), bridge={7: "ped_7"})
    received: list[PedestrianFrame] = []
    rig.node.create_subscription(PedestrianFrame, str(rig.namespace("arena_peds")), received.append, 10)
    rig.bridge._agent_states_callback(
        AgentFrame(
            agent_id=[7, 8],
            x=[1.0, 2.0],
            y=[1.0, 2.0],
            theta=[0.0, 0.0],
            vx=[0.0, 0.0],
            vy=[0.0, 0.0],
            animation_state=[0, 0],
            desired_velocity=[1.2, 1.2],
        )
    )
    rig.wait_for(lambda: bool(received), "the published roster")
    assert list(received[0].name) == ["env_0/ped_7"]
    assert [ped.name for ped in rig.bridge._arena_pedestrians.pedestrians] == ["env_0/ped_7", "8"]


_STAMPS = itertools.count(1)


def _listed(rig: BridgeRig, *agent_ids: int) -> None:
    frame = _frame(*agent_ids)
    frame.header.stamp.sec = next(_STAMPS)
    rig.bridge._agent_states_callback(frame)
    rig.run(rig.bridge._delete_departed())


def test_a_delayed_walker_gets_its_body_when_the_engine_takes_it_in(rig: BridgeRig) -> None:
    rig.run(rig.bridge.spawn_dynamic_obstacles([_walker("late", spawn_delay=3.0), _walker("now")]))
    assert rig.simulator.spawned == [["env_0/now"]]
    rig.run(rig.bridge._step_peds(2.9))
    assert rig.simulator.spawned == [["env_0/now"]]
    rig.run(rig.bridge._step_peds(3.0))
    assert rig.simulator.spawned == [["env_0/now"], ["env_0/late"]]


def test_a_delayed_walker_the_engine_refuses_gets_no_body(rig: BridgeRig) -> None:
    rig.run(rig.bridge.spawn_dynamic_obstacles([_walker("late", spawn_delay=3.0)]))
    rig.engine.spawns = False
    rig.run(rig.bridge._step_peds(3.0))
    assert rig.simulator.spawned == []


def test_a_walker_the_engine_drops_loses_its_body_once(rig: BridgeRig) -> None:
    _walkers(rig, flow=set(), bridge={5: "ped_5", 6: "ped_6"})
    _listed(rig, 6)
    assert rig.simulator.deleted == []
    _listed(rig, 5, 6)
    _listed(rig, 6)
    _listed(rig, 6)
    assert rig.simulator.deleted == [["env_0/ped_5"]]
    assert rig.bridge._named(_crowd((5, "env_0/ped_5"), (6, "env_0/ped_6"))).name == ["env_0/ped_6"]


def test_a_body_its_walker_lost_comes_back_at_the_next_episode(rig: BridgeRig) -> None:
    _walkers(rig, flow=set(), bridge={5: "ped_5"})
    _listed(rig, 5)
    _listed(rig)
    rig.run(rig.bridge.unuse_obstacles())
    rig.simulator.spawned.clear()
    rig.run(rig.bridge.spawn_dynamic_obstacles([_walker("ped_5")]))
    assert rig.simulator.spawned == [["env_0/ped_5"]]


def test_a_reused_walker_that_now_waits_loses_its_old_body_until_it_enters(rig: BridgeRig) -> None:
    rig.run(rig.bridge.spawn_dynamic_obstacles([_walker("ped")]))
    rig.run(rig.bridge.unuse_obstacles())
    rig.simulator.spawned.clear()
    rig.run(rig.bridge.spawn_dynamic_obstacles([_walker("ped", spawn_delay=2.0)]))
    assert (rig.simulator.deleted, rig.simulator.spawned) == ([["env_0/ped"]], [])
    rig.run(rig.bridge._step_peds(2.0))
    assert rig.simulator.spawned == [["env_0/ped"]]


def test_the_people_of_limited_sources_are_announced_before_the_episode(rig: BridgeRig) -> None:
    def source(name: str, **config: typing.Any) -> Region:
        return Region(name=name, type="source", polygon=[Position(0.0, 0.0), Position(1.0, 0.0), Position(1.0, 1.0)], config=config)

    for region in (
        source("visitors", max_concurrent=3, agent={"agent_type": "adult"}),
        source("guests", max_concurrent=5, max_total=2, agent={"agent_type": "elder"}),
        source("crowd", agent={"agent_type": "adult"}),
        source("wheelchairs", max_concurrent=4, agent={"agent_type": "wheelchair_manual"}),
    ):
        rig.bridge._known_regions[region.name] = region
    rig.run(rig.bridge.spawn_dynamic_obstacles([]))
    (shown,) = rig.run(rig.bridge._ensure_spawnable([_walker("adult")]))
    assert rig.simulator.expected == [shown.model.name] * 5
    assert rig.simulator.spawned == [[]]
    rig.bridge._known_regions.clear()
    rig.run(rig.bridge.spawn_dynamic_obstacles([]))
    assert rig.simulator.expected == []
    assert rig.simulator.spawned == [[]]
