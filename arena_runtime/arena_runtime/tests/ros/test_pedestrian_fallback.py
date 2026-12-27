from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _ros_gate():
    pytest.importorskip("rclpy")
    pytest.importorskip("arena_people_msgs.msg")
    pytest.importorskip("arena_runtime.sim.dummy_simulator")


def test_without_the_asset_store_every_pedestrian_is_the_mannequin(capfd: pytest.CaptureFixture[str]) -> None:
    from arena_rclpy_mixins.Async import AsyncNode
    from arena_rclpy_mixins.shared import Namespace
    from arena_simulation_setup.tree.assets.Human import HumanIdentifier

    from arena_runtime.acoustics.noop import NoopAcousticsSimulator
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.humans.noop import NoopHumanSimulator
    from arena_runtime.shared import DynamicObstacle, Pose, Position
    from arena_runtime.sim.dummy_simulator import DummySimulator

    async def spawnable() -> tuple[list[str], dict[str, str]]:
        ns = Namespace(f"/test/t_{uuid.uuid4().hex[:8]}")
        node = AsyncNode(f"fallback_{uuid.uuid4().hex[:8]}", namespace=str(ns))
        try:
            realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix=""))
            human = NoopHumanSimulator(node=node, namespace=ns, simulator=DummySimulator(node=node, namespace=ns, realizer=realizer), realizer=realizer, acoustics=NoopAcousticsSimulator(node=node, namespace=ns))
            peds = [DynamicObstacle(name=name, model=HumanIdentifier.parse("no_such_human"), pose=Pose(Position(0.0, 0.0))) for name in ("a", "b")]
            return [ped.model.name for ped in await human._ensure_spawnable(peds)], dict(human._ped_model_uris)
        finally:
            node.destroy_node()

    models, uris = asyncio.run(spawnable())
    assert models == ["mannequin", "mannequin"]
    assert all(Path(uri).is_file() for uri in uris.values())
    assert capfd.readouterr().err.count("shown as 'mannequin'") == 1
