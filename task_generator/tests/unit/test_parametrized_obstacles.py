"""Parametrized obstacle mode: what an entry of the XML config becomes."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from arena_runtime.env.constants.rng import EpisodeRng
from robot_fakes import BAY, World, ctx, namespace, node


class SpotWorld(World):
    def get_position_on_map(self, safe_dist: float, *, polygon: object = None) -> object:
        return self.get_positions_on_map(1, safe_dist, polygon=polygon)[0]


def _entry(kind: str, count: int, *, human_type: str = "", zone: str = "bay") -> str:
    return f'<{kind}><obstacle min="{count}" max="{count}" type="{human_type}" model="arenian" zone="{zone}"/></{kind}>'


def _reset(tmp_path: Path, *entries: str) -> tuple[list, list]:
    from task_generator.tasks.obstacles.parametrized.impl import TM_Parametrized

    config = tmp_path / "crowd.xml"
    config.write_text(f"<random>{''.join(entries)}</random>")
    rng = EpisodeRng()
    rng.reseed(3)
    mode = TM_Parametrized(ctx=ctx(SpotWorld(rng, {"bay": BAY}), [], rng), namespace=namespace(), node=node(file=str(config)))
    return asyncio.run(mode.reset(seed=3))


def test_the_type_of_a_dynamic_entry_is_the_agent_type_of_its_people(tmp_path: Path) -> None:
    pytest.importorskip("rclpy")
    _, humans = _reset(tmp_path, _entry("dynamic", 2, human_type="elder"), _entry("dynamic", 1))
    assert [human.agent for human in humans] == [{"agent_type": "elder"}] * 2 + [None]


def test_entries_of_one_model_get_distinct_names(tmp_path: Path) -> None:
    pytest.importorskip("rclpy")
    objects, humans = _reset(tmp_path, _entry("static", 2), _entry("static", 1), _entry("interactive", 1), _entry("dynamic", 2), _entry("dynamic", 1))
    names = [entity.name for entity in (*objects, *humans)]
    assert len(names) == 7
    assert len(set(names)) == 7
    assert names[:2] == ["S_arenian_1", "S_arenian_2"]
