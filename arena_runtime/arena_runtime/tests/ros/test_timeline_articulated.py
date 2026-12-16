from __future__ import annotations

import asyncio
import pytest
from semantics_rig import installed_cabinet, on_running_env, spawn_cabinet


@pytest.fixture
def assets():
    with installed_cabinet() as model:
        yield {"cabinet": model}


async def until(pred, what: str, timeout: float = 30.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not pred():
        assert loop.time() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.05)


def test_a_timeline_set_drives_the_object_and_the_judge_reads_its_state(assets, rclpy_context, fake_task_layer):
    from arena_simulation_setup.shared.conditions import parse_atom
    from arena_simulation_setup.shared.judge import atom_holds
    from arena_simulation_setup.tree.World.Scenario import TimelineEntry

    async def body(env, rig):
        cabinet = await spawn_cabinet(env, assets["cabinet"])

        def holds(atom: str) -> bool | None:
            return atom_holds(parse_atom(atom.replace("cabinet", cabinet)), env._sample, {})

        await until(lambda: holds("cabinet.state == closed"), "the cabinet to be closed")
        entry = TimelineEntry(set=[{"entity": cabinet, "field": "target", "value": "open"}], at=0.0)
        env.register_timeline([entry], 7)
        env._fire_timeline_entry(0, entry)
        await until(lambda: holds("cabinet.target == open"), "the target to read open")
        await until(lambda: holds("cabinet.state == open"), "the cabinet to open")
        assert env._semantic_value(cabinet, "q.door") == "1.5"
        assert env._semantic_value(cabinet, "openness.door") == "1.0"
        await until(lambda: holds("cabinet.moving == false"), "the cabinet to stop")

    asyncio.run(on_running_env(body))
