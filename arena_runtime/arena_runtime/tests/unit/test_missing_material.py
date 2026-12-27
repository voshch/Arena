"""A surface whose material no source has still spawns, plain, with one warning that names the material."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest
from arena_simulation_setup.tree.assets.Material import MaterialIdentifier

from arena_runtime.sim import BaseSim


class _Log:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, message: str) -> None:
        self.warnings.append(message)


def _sim(cls: type[BaseSim]) -> tuple[BaseSim, _Log]:
    class Bare(cls):
        _logger = _Log()

        def __init__(self) -> None:
            self._missing_materials = set()

    Bare.__abstractmethods__ = frozenset()
    sim = Bare()
    return sim, sim._logger


def test_a_missing_material_is_warned_about_once_with_the_places_it_was_looked_for() -> None:
    sim, log = _sim(BaseSim)

    async def resolve() -> list[object]:
        return [await sim._material(MaterialIdentifier('No_Such_Material')) for _ in range(3)] + [await sim._material(MaterialIdentifier('Neither'))]

    assert asyncio.run(resolve()) == [None] * 4
    assert ['No_Such_Material' in message for message in log.warnings] == [True, False]
    assert 'looked in' in log.warnings[0]


@pytest.mark.parametrize('name', ['mujoco', 'isaac'])
def test_the_message_of_a_missing_material_names_none(name: str) -> None:
    pytest.importorskip({'mujoco': 'arena_mujoco_msgs', 'isaac': 'isaacsim_msgs'}[name])
    to_msg: Callable = __import__(f'arena_runtime.sim.{name}_simulator', fromlist=['material_to_msg']).material_to_msg
    assert (to_msg(None).name, to_msg(None).path) == ('', '')
