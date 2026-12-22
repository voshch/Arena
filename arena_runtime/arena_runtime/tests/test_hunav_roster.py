"""Pedestrians on their way from HuNav to arena_peds and back into HuNav's next step."""

from __future__ import annotations

import asyncio
import typing

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("hunav_msgs")

from arena_people_msgs.msg import PedestrianFrame
from hunav_msgs.srv import ComputeAgents
from humansim_bridge_rig import BridgeRig
from std_srvs.srv import Trigger

from arena_runtime.humans.hunav.agent import HunavDynamicObstacle
from arena_runtime.humans.hunav.hunav import HunavHumanSimulator
from arena_runtime.shared import DynamicObstacle

STEP = (0.004, 0.0031)
VELOCITY = (0.6, -0.2)


class HuNav:
    """The HuNav agent manager's two services, moving every agent it is given by STEP and reporting VELOCITY."""

    def __init__(self, node: typing.Any) -> None:
        self.steps = 0
        self.sent: list[tuple[float, float]] = []
        node.create_service(ComputeAgents, str(node.service_namespace(HunavHumanSimulator.SERVICE_COMPUTE_AGENTS)), self._compute)
        node.create_service(Trigger, str(node.service_namespace(HunavHumanSimulator.SERVICE_CLEAR_AGENTS)), self._clear)

    def _compute(self, request: ComputeAgents.Request, response: ComputeAgents.Response) -> ComputeAgents.Response:
        self.sent.extend((agent.velocity.linear.x, agent.velocity.linear.y) for agent in request.current_agents.agents)
        response.updated_agents = request.current_agents
        for agent in response.updated_agents.agents:
            agent.position.position.x += STEP[0]
            agent.position.position.y += STEP[1]
            agent.velocity.linear.x, agent.velocity.linear.y = VELOCITY
        self.steps += 1
        return response

    @staticmethod
    def _clear(request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        del request
        response.success = True
        return response


def test_a_slow_walker_moves_by_every_step_hunav_takes() -> None:
    with BridgeRig(x=0.0, y=0.0) as rig:
        bridge = rig.build(HunavHumanSimulator)
        hunav = HuNav(rig.node)
        walker = DynamicObstacle.parse({"name": "walker", "model": "arenian", "pose": [1.0, 2.0, 0.0], "waypoints": [[5.0, 2.0]]})
        walker.sim_path = "env_0/walker"
        rig.run(bridge._spawn_dynamic_obstacles_impl([walker]))

        async def start() -> asyncio.Task:
            return asyncio.create_task(bridge._publish_arena_peds_loop())

        rig.run(start())
        for tick in range(1, 13):
            rig.set_clock(tick / 10)
            rig.wait_for(lambda tick=tick: hunav.steps >= tick, "HuNav's step")
        rig.wait_for(lambda: not bridge._agents_lock.locked(), "the roster")
        position = bridge._arena_pedestrians_container.pedestrians[0].pose.position
        assert (position.x, position.y) == pytest.approx((1.0 + hunav.steps * STEP[0], 2.0 + hunav.steps * STEP[1]), abs=1.5 * STEP[0])


def test_an_empty_crowd_is_sent_on_every_tick_of_the_loop() -> None:
    with BridgeRig(x=0.0, y=0.0) as rig:
        bridge = rig.build(HunavHumanSimulator)
        frames: list[tuple[float, int]] = []
        rig.node.create_subscription(PedestrianFrame, str(bridge._namespace("arena_peds")), lambda msg: frames.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, len(msg.id))), 10)

        async def start() -> asyncio.Task:
            return asyncio.create_task(bridge._publish_arena_peds_loop())

        rig.run(start())
        for tick in range(1, 4):
            rig.set_clock(tick / 10)
            rig.wait_for(lambda tick=tick: any(stamp == pytest.approx(tick / 10) for stamp, _ in frames), "the frame of this tick")
        assert {people for _, people in frames} == {0}


def test_every_pedestrian_frame_carries_the_radius_hunav_walks_with() -> None:
    with BridgeRig(x=0.0, y=0.0) as rig:
        bridge = rig.build(HunavHumanSimulator)
        HuNav(rig.node)
        frames: list[dict[str, float]] = []
        rig.node.create_subscription(PedestrianFrame, str(bridge._namespace("arena_peds")), lambda msg: frames.append(dict(zip(msg.name, msg.radius, strict=True))), 10)
        walkers = [
            DynamicObstacle.parse({"name": "plain", "model": "arenian", "pose": [1.0, 2.0, 0.0], "waypoints": [[5.0, 2.0]]}),
            DynamicObstacle.parse({"name": "broad", "model": "arenian", "pose": [1.0, 4.0, 0.0], "waypoints": [[5.0, 4.0]], "hunav": {"radius": 0.45}}),
        ]
        for walker in walkers:
            walker.sim_path = f"env_0/{walker.name}"
        rig.run(bridge._spawn_dynamic_obstacles_impl(walkers))

        async def start() -> asyncio.Task:
            return asyncio.create_task(bridge._publish_arena_peds_loop())

        rig.run(start())
        for tick in range(1, 4):
            rig.set_clock(tick / 10)
            rig.wait_for(lambda tick=tick: len(frames) >= tick, "the frame of this tick")
        default = HunavDynamicObstacle._default.radius
        assert default > 0.0
        assert frames[-1] == pytest.approx({"env_0/plain": default, "env_0/broad": 0.45})


def test_each_step_starts_from_the_velocity_hunav_reported() -> None:
    with BridgeRig(x=0.0, y=0.0) as rig:
        bridge = rig.build(HunavHumanSimulator)
        hunav = HuNav(rig.node)
        walker = DynamicObstacle.parse({"name": "walker", "model": "arenian", "pose": [1.0, 2.0, 0.0], "waypoints": [[5.0, 2.0]]})
        walker.sim_path = "env_0/walker"
        rig.run(bridge._spawn_dynamic_obstacles_impl([walker]))
        spawn_steps = hunav.steps

        async def start() -> asyncio.Task:
            return asyncio.create_task(bridge._publish_arena_peds_loop())

        rig.run(start())
        for tick in range(1, 5):
            rig.set_clock(tick / 10)
            rig.wait_for(lambda tick=tick: hunav.steps >= spawn_steps + tick, "HuNav's step")
        rig.wait_for(lambda: not bridge._agents_lock.locked(), "the roster")
        after_first = hunav.sent[spawn_steps + 1 :]
        assert after_first
        assert all(sent == pytest.approx(VELOCITY) for sent in after_first)
        twist = bridge._arena_pedestrians_container.pedestrians[0].twist.linear
        assert (twist.x, twist.y) == pytest.approx(VELOCITY)
