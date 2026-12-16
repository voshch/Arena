"""The env node's camera play against a stand-in camera server, resolving through real scenario tiers."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
import yaml

pytest.importorskip("rclpy")
pytest.importorskip("arena_cam_msgs.srv")

from arena_runtime.env.episode_node import take_label
from arena_simulation_setup.tree.assets import Camera
from arena_simulation_setup.tree.World import point_scenario_assets

TIMEOUT = 60.0


class _CameraServer:
    """The `cam/play` service of an env's camera server: records what it is sent and answers with `refuse` as its refusal."""

    def __init__(self, env: object, rig: object, *, refuse: str = "") -> None:
        from arena_cam_msgs.srv import Play

        self.sent: list = []
        self._refuse = refuse
        rig.probe.create_service(Play, f"{env.get_namespace().rstrip('/')}/cam/play", self._on_play)

    def _on_play(self, request: object, response: object) -> object:
        self.sent.append(request)
        response.success = not self._refuse
        response.message = self._refuse
        return response


class _Cam:
    """The env node's own `cam/play` service as a client, and the lines the env node logged."""

    def __init__(self, env: object, rig: object) -> None:
        from arena_cam_msgs.srv import Play

        from arena_runtime.testing.env_host import NodeLog

        self.client = rig.probe.create_client(Play, f"{env.get_fully_qualified_name()}/cam/play")
        self.log = NodeLog(rig.probe, env)

    async def play(self, root: str, params: str = "") -> tuple[bool, str]:
        from arena_cam_msgs.srv import Play

        from arena_runtime.testing.env_host import register_as_ros_future

        assert await asyncio.to_thread(self.client.wait_for_service, 10.0)
        response = await asyncio.wait_for(asyncio.wrap_future(register_as_ros_future(self.client.call_async(Play.Request(root=root, params=params)))), TIMEOUT)
        return response.success, response.message


async def _until(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.02)


class _Episode:
    """One episode of the env on its fake task, running until `end`."""

    def __init__(self, env: object, task: object) -> None:
        self.env = env
        self.task = task
        self.run: asyncio.Task | None = None

    async def begin(self) -> None:
        self.task.finished = False
        before = len(self.task.ticks)
        self.run = asyncio.create_task(self.env._run_episode())
        await _until(lambda: len(self.task.ticks) > before, "the episode running")

    async def end(self) -> None:
        self.task.finished = True
        assert self.run is not None
        await asyncio.wait_for(self.run, TIMEOUT)


@contextlib.asynccontextmanager
async def _env(fake_task_layer: object, *, setup: str = "", refuse: str = "", server: bool = True) -> AsyncIterator[tuple[object, _Episode, _Cam, _CameraServer | None]]:
    from arena_runtime.testing.env_host import episode_on_dummy

    overrides = {"cam.setup": setup} if setup else {}
    async with episode_on_dummy(overrides, on_taken=pytest.skip) as (env, rig):
        camera = _CameraServer(env, rig, refuse=refuse) if server else None
        yield env, _Episode(env, fake_task_layer.task), _Cam(env, rig), camera


def _scenario(directory: Path, **specs: dict) -> Path:
    (directory / "cameras").mkdir(parents=True)
    for name, spec in specs.items():
        (directory / "cameras" / f"{name}.yaml").write_text(yaml.safe_dump(spec))
    return directory


@pytest.fixture(autouse=True)
def _scenario_tier(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(Camera, "_NETWORK", [])
    monkeypatch.setattr(Camera, "_LISTED", {})
    yield
    point_scenario_assets(None)


def test_the_scenario_asset_and_what_it_reaches_are_sent(tmp_path: Path, fake_task_layer: object) -> None:
    wide = {"timeline": [{"part": {"slice": [0, 1]}}, {"hold": {"duration": 1.0}}]}
    fake_task_layer.task.scenario_assets = _scenario(tmp_path / "scenario", wide=wide, part={"timeline": [{"hold": {"duration": 2.0}}]})

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, episode, cam, camera):
            await episode.begin()
            assert await cam.play("wide", "{radius: 3}") == (True, "wide")
            (play,) = camera.sent
            assert play.root == "wide"
            assert sorted(yaml.safe_load(play.bundle)) == ["part", "wide"]
            assert play.params == "{radius: 3}"
            await episode.end()

    asyncio.run(scenario())


def test_a_scenario_swap_sends_the_new_scenarios_asset(tmp_path: Path, fake_task_layer: object) -> None:
    first = _scenario(tmp_path / "first", wide={"params": {"tag": "first"}, "timeline": []})
    second = _scenario(tmp_path / "second", wide={"params": {"tag": "second"}, "timeline": []})

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, episode, cam, camera):
            for assets in (first, second):
                fake_task_layer.task.scenario_assets = assets
                await episode.begin()
                await cam.play("wide")
                await episode.end()
            assert [yaml.safe_load(play.bundle)["wide"]["params"]["tag"] for play in camera.sent] == ["first", "second"]

    asyncio.run(scenario())


def test_a_rigs_camera_order_survives_the_wire(tmp_path: Path, fake_task_layer: object) -> None:
    (tmp_path / "scenario" / "cameras").mkdir(parents=True)
    (tmp_path / "scenario" / "cameras" / "rig.yaml").write_text("cameras:\n  zebra: {timeline: []}\n  apple: {timeline: []}\n")
    fake_task_layer.task.scenario_assets = tmp_path / "scenario"

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, episode, cam, camera):
            await episode.begin()
            await cam.play("rig")
            assert list(yaml.safe_load(camera.sent[0].bundle)["rig"]["cameras"]) == ["zebra", "apple"]
            await episode.end()

    asyncio.run(scenario())


def test_a_name_a_swapped_scenario_lacks_falls_back_to_its_first(tmp_path: Path, fake_task_layer: object) -> None:
    fake_task_layer.task.scenario_assets = _scenario(tmp_path / "scenario", front={"timeline": []})

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, episode, cam, camera):
            await episode.begin()
            assert await cam.play("wide") == (True, "front")
            await episode.end()

    asyncio.run(scenario())


def test_an_index_picks_from_the_scenario(tmp_path: Path, fake_task_layer: object) -> None:
    fake_task_layer.task.scenario_assets = _scenario(tmp_path / "scenario", a={"timeline": []}, b={"timeline": []})

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, episode, cam, camera):
            await episode.begin()
            assert await cam.play("1") == (True, "b")
            await episode.end()

    asyncio.run(scenario())


def test_a_missing_server_is_logged_once(tmp_path: Path, fake_task_layer: object) -> None:
    from rcl_interfaces.msg import Log

    fake_task_layer.task.scenario_assets = _scenario(tmp_path / "scenario", wide={"timeline": []})

    async def scenario() -> None:
        async with _env(fake_task_layer, server=False) as (env, episode, cam, camera):
            await episode.begin()
            assert await cam.play("wide") == (False, "no camera server")
            assert await cam.play("wide") == (False, "no camera server")
            await cam.log.settle()
            assert len([line for line in cam.log.lines(Log.WARN) if "no camera server" in line]) == 1
            await episode.end()

    asyncio.run(scenario())


def test_a_play_between_episodes_resolves_nothing(tmp_path: Path, fake_task_layer: object) -> None:
    fake_task_layer.task.scenario_assets = _scenario(tmp_path / "scenario", wide={"timeline": []})

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, episode, cam, camera):
            success, message = await cam.play("wide")
            assert not success
            assert "next episode start" in message
            assert camera.sent == []

    asyncio.run(scenario())


def test_a_refused_play_comes_back_with_its_message(tmp_path: Path, fake_task_layer: object) -> None:
    fake_task_layer.task.scenario_assets = _scenario(tmp_path / "scenario", wide={"timeline": []})

    async def scenario() -> None:
        async with _env(fake_task_layer, refuse="bad shot") as (env, episode, cam, camera):
            await episode.begin()
            assert await cam.play("wide") == (False, "bad shot")
            await episode.end()

    asyncio.run(scenario())


def test_the_episode_start_play_carries_world_scenario_and_episode_as_its_take(tmp_path: Path, fake_task_layer: object) -> None:
    fake_task_layer.task.scenario_assets = _scenario(tmp_path / "oncoming", wide={"timeline": []})

    async def scenario() -> None:
        async with _env(fake_task_layer, setup="wide") as (env, episode, cam, camera):
            await episode.begin()
            await _until(lambda: camera.sent, "the episode start play")
            assert camera.sent[0].take == "map_empty/oncoming/ep001"
            await episode.end()

    asyncio.run(scenario())


def test_a_play_forwarded_during_an_episode_carries_no_take(tmp_path: Path, fake_task_layer: object) -> None:
    fake_task_layer.task.scenario_assets = _scenario(tmp_path / "oncoming", wide={"timeline": []})

    async def scenario() -> None:
        async with _env(fake_task_layer) as (env, episode, cam, camera):
            await episode.begin()
            success, _ = await cam.play("wide")
            assert success
            assert camera.sent[0].take == ""
            await episode.end()

    asyncio.run(scenario())


def test_a_take_without_a_scenario_skips_its_segment() -> None:
    assert take_label("corridor", "", 12) == "corridor/ep012"


def test_a_take_numbers_past_999_episodes() -> None:
    assert take_label("w", "s", 1234) == "w/s/ep1234"
