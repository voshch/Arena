"""The wait for Gazebo's render engine, and the world model that makes Gazebo load it at its own start."""

from __future__ import annotations

import asyncio
import threading
import time
import typing
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytest.importorskip("gz.transport13")

import gz.transport13
from ament_index_python.packages import get_package_share_directory
from arena_runtime.sim import SimUnavailable
from arena_runtime.sim.gazebo_simulator import gazebo_simulator
from gz.msgs10.empty_pb2 import Empty


async def _with_the_model() -> list[str]:
    return ["ground_plane", gazebo_simulator._RENDER_MODEL]


async def _without_the_model() -> list[str]:
    return ["ground_plane"]


def _wait(topic: str, list_models: typing.Callable[[], typing.Awaitable[list[str]]], limit: float) -> bool | None:
    return asyncio.run(gazebo_simulator.render_engine_up(gz.transport13.Node(), topic, list_models, limit))


def test_the_wait_ends_when_the_topic_gets_a_publisher() -> None:
    topic, node, publishers = f"/render_ready_{uuid.uuid4().hex}", gz.transport13.Node(), []
    announce = threading.Timer(1.0, lambda: publishers.append(node.advertise(topic, Empty)))
    announce.start()
    started = time.monotonic()
    assert _wait(topic, _with_the_model, 20.0) is True
    assert time.monotonic() - started >= 0.9
    announce.join()


def test_the_wait_gives_up_at_its_limit() -> None:
    assert _wait(f"/render_ready_{uuid.uuid4().hex}", _with_the_model, 0.6) is False


def test_a_world_without_the_model_is_not_waited_for_once_gz_lists_its_models() -> None:
    answers = [SimUnavailable("gz is not up yet"), SimUnavailable("gz is not up yet")]

    async def list_models() -> list[str]:
        if answers:
            raise answers.pop()
        return await _without_the_model()

    started = time.monotonic()
    assert _wait(f"/render_ready_{uuid.uuid4().hex}", list_models, 20.0) is None
    assert not answers and time.monotonic() - started < 10.0


def test_the_model_is_one_unseen_lidar_on_the_topic_the_runtime_waits_for() -> None:
    model = ET.parse(Path(get_package_share_directory("arena_bringup")) / "configs" / "gazebo" / "render_engine.sdf").getroot().find("model")
    assert model is not None and model.get("name") == gazebo_simulator._RENDER_MODEL
    assert [t.text for t in model.iter("topic")] == [gazebo_simulator._RENDER_TOPIC]
    assert not list(model.iter("visual")) and not list(model.iter("collision"))
