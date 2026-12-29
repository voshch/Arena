from __future__ import annotations

import asyncio
import shutil
import types
import uuid
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _ros_gate():
    pytest.importorskip("rclpy")
    pytest.importorskip("arena_runtime_msgs.msg")


WORLD = """\
format: arena-world/2
levels:
- id: '0'
  zones:
  - name: room
    polygon: [[0, 0], [4, 0], [4, 4], [0, 4]]
"""


def _with_module(body, *, static_sounds: str = ""):
    from arena_rclpy_mixins.Async import AsyncNode
    from arena_rclpy_mixins.ServiceNamespace import ServiceNamespace
    from arena_rclpy_mixins.shared import Namespace
    from arena_runtime.sim.dummy_simulator import DummySimulator
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.acoustics.noop import NoopAcousticsSimulator
    from arena_simulation_setup.tree import local_root
    import rclpy
    from task_generator.tasks.modules.sounds.impl import Mod_Sounds

    class _Node(ServiceNamespace, AsyncNode):
        pass

    suffix = f"t_{uuid.uuid4().hex[:8]}"
    ns = Namespace(f"/test/{suffix}")

    world = f"static_volume_{suffix}"
    world_dir = local_root() / "worlds" / world
    world_dir.mkdir(parents=True)
    (world_dir / "world.yaml").write_text(WORLD)

    async def main():
        overrides = [rclpy.Parameter("auditory.static_sounds", value=static_sounds)] if static_sounds else []
        node = _Node(f"sounds_volume_{suffix}", namespace=str(ns), parameter_overrides=overrides, automatically_declare_parameters_from_overrides=True)
        try:
            realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix=""))
            ctx = types.SimpleNamespace(
                realizer=realizer,
                simulator=DummySimulator(node=node, namespace=ns, realizer=realizer),
                acoustics_simulator=NoopAcousticsSimulator(node=node, namespace=ns),
                world_manager=types.SimpleNamespace(loaded_world=world),
                conf=types.SimpleNamespace(KG_DERIVE=types.SimpleNamespace(value="auto")),
                episode=types.SimpleNamespace(register_sound_levels=lambda levels: None),
            )
            module = Mod_Sounds(node=node, ctx=ctx, namespace=ns, task=types.SimpleNamespace(scenario=None, module_sounds=[]))
            return await body(ctx, module)
        finally:
            node.destroy_node()

    try:
        return asyncio.run(main())
    finally:
        shutil.rmtree(world_dir)


def _launch_sound(entry: str):
    import yaml
    from arena_simulation_setup.shared import Sound
    from arena_simulation_setup.utils.cattrs import converter
    from task_generator.tasks.modules.sounds.impl import _sounding_by_default

    return _sounding_by_default(converter.structure(yaml.safe_load(entry), list[Sound])[0])


def _emitted(entry: str):
    async def body(ctx, module):
        module.after_reset()
        (emission,) = await module._emissions()
        await module._publish_sources()
        return emission

    return _with_module(body, static_sounds=entry)


def test_configured_static_sound_without_a_volume_emits_at_the_catalog_reference_level(rclpy_context, radio_loop) -> None:
    emission = _emitted("[{name: radio, asset_id: radio_loop, position: {x: 1.0, y: 2.0}}]")
    assert emission.active
    assert emission.level_db == pytest.approx(radio_loop.level_db)
    assert (emission.entity, emission.name, emission.asset_id, emission.kind) == ("radio", "radio", "radio_loop", radio_loop.kind)
    assert emission.position == pytest.approx((1.0, 2.0, 0.0))
    assert emission.frame_id == "map"


@pytest.mark.parametrize(
    "manifest",
    [
        {"version": 2, "kind": "music", "normalize_dbfs": -12.5, "variants": [{"id": "broken_01", "file": "broken.wav"}]},
        {"version": 2, "kind": "music", "level_db": 62.0, "normalize_dbfs": -12.5, "variants": [{"id": "broken_01", "file": "broken.wav"}]},
    ],
    ids=["missing_level_db", "missing_wav"],
)
def test_sound_with_an_unresolvable_asset_stays_silent(rclpy_context, tmp_path: Path, manifest: dict) -> None:
    import yaml

    directory = tmp_path / "world" / "assets" / "Common" / "Sound" / "tmp_broken"
    directory.mkdir(parents=True)
    (directory / "tmp_broken.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    async def body(_node, module):
        module._library.use_world(tmp_path / "world")
        try:
            sound = _launch_sound("[{name: broken, asset_id: tmp_broken, position: {x: 1.0, y: 2.0}}]")
            return module._resolve_and_build(sound, {}, "", sound.name)
        finally:
            module._library.use_world(None)

    assert _with_module(body) is None


def _radio(semantics: list):
    from arena_simulation_setup.shared import Position, Sound

    return Sound(name="radio", asset_id="radio_loop", position=Position(1.0, 2.0, 1.2), semantics=semantics)


def test_build_resolved_takes_kind_tags_level_and_model_from_the_asset(rclpy_context) -> None:
    from arena_simulation_setup.tree.assets.sound_catalog import SoundAsset, Variant
    from geometry_msgs.msg import Point

    asset = SoundAsset(
        id="radio_loop",
        kind="music",
        tags=("loop",),
        level_db=62.0,
        normalize_dbfs=-12.5,
        variants=(Variant(id="radio_loop_01", model="wav", tags=("radio", "music")),),
    )

    async def body(ctx, module):
        return module._build_resolved(_radio([{"preset": "sound"}]), asset, "env_0/radio", Point(x=1.0, y=2.0, z=1.2), 0.5, "map")

    resolved = _with_module(body)
    assert (resolved.asset_id, resolved.kind, resolved.variant_id, resolved.model) == ("radio_loop", "music", "radio_loop_01", "wav")
    assert resolved.tags == ("radio", "music")
    assert resolved.level_db == 62.0
    assert (resolved.frame_id, resolved.yaw) == ("map", 0.5)


def test_build_resolved_known_catalog_asset(rclpy_context, radio_loop) -> None:
    from geometry_msgs.msg import Point

    async def body(ctx, module):
        return module._build_resolved(_radio([{"preset": "sound"}]), radio_loop, "env_0/radio", Point(), 0.0, "map")

    resolved = _with_module(body)
    assert resolved.kind == "music"
    assert resolved.tags == ("radio", "music")
