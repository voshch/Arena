from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

PRELOAD = [sys.executable, '-c', 'from arena_simulation_setup.preload_world import main; main()']


def _model(world: Path, name: str) -> Path:
    model = world / 'assets' / 'Common' / 'Object' / name
    model.mkdir(parents=True)
    (model / 'annotation.yaml').write_text(yaml.safe_dump({'name': name, 'path': f'Object/{name}'}), encoding='utf-8')
    return model


def _world(directory: Path, *levels: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'world.yaml').write_text(yaml.safe_dump({'format': 'arena-world/2', 'levels': list(levels)}), encoding='utf-8')
    return directory


def test_world_local_and_linked_assets_resolve_from_their_worlds(tmp_path: Path) -> None:
    floor = _world(tmp_path / 'preload_house' / 'floors' / 'ground', {'id': '0', 'zones': [{'name': 'hall', 'polygon': [[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]}], 'objects': [{'name': 'shelf', 'model': 'Preload_Linked_Shelf', 'pose': [1.0, 1.0]}]})
    house = _world(tmp_path / 'preload_house', {'from': './floors/ground'}, {'id': '1', 'zones': [{'name': 'loft', 'polygon': [[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]}], 'objects': [{'name': 'desk', 'model': 'Preload_Own_Desk', 'pose': [2.0, 2.0]}]})
    own = _model(house, 'Preload_Own_Desk')
    linked = _model(floor, 'Preload_Linked_Shelf')
    result = subprocess.run(
        [*PRELOAD, 'preload_house', '--no-scenarios'],
        env={**os.environ, 'ARENA_WORLD_PATH': str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f'-> {own}' in result.stdout
    assert f'-> {linked}' in result.stdout


def _preload(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, 'ARENA_WORLD_PATH': str(tmp_path), 'ARENA_BUCKETS': ','}
    return subprocess.run([*PRELOAD, *args], env=env, capture_output=True, text=True, timeout=300, check=False)


def test_a_dry_run_probes_world_local_assets_and_names_the_missing(tmp_path: Path) -> None:
    house = _world(tmp_path / 'preload_dry', {'id': '0', 'zones': [], 'objects': [{'name': 'desk', 'model': 'Preload_Dry_Desk', 'pose': [2.0, 2.0]}, {'name': 'lamp', 'model': 'Preload_Dry_Missing', 'pose': [1.0, 1.0]}]})
    own = _model(house, 'Preload_Dry_Desk')
    result = _preload(tmp_path, 'preload_dry', '--no-scenarios', '--dry-run')
    assert result.returncode == 1, result.stdout + result.stderr
    assert f'OK   Common/Object/Preload_Dry_Desk -> {own}' in result.stdout
    assert 'MISS Common/Object/Preload_Dry_Missing' in result.stdout
    assert 'resolved 1/2' in result.stdout


def test_sounds_adds_the_default_sound_of_every_kind(tmp_path: Path) -> None:
    from arena_simulation_setup.tree.assets.Sound import SoundIdentifier
    from arena_simulation_setup.tree.assets.sound_catalog import SoundLibrary

    defaults = {SoundIdentifier.parse(kind.default_asset).shortname for kind in SoundLibrary.default().kinds().values() if kind.default_asset}
    assert defaults
    result = _preload(tmp_path, '--sounds', '--dry-run')
    assert f'world (none): {len(defaults)} unique asset(s)' in result.stdout, result.stdout + result.stderr
    assert {line.split()[2] for line in result.stdout.splitlines() if ' MISS ' in line or ' OK ' in line} == defaults


def test_a_named_scenario_leaves_the_other_scenarios_out(tmp_path: Path) -> None:
    house = _world(tmp_path / 'preload_pick', {'id': '0', 'zones': [], 'objects': [{'name': 'desk', 'model': 'Preload_Pick_Desk', 'pose': [2.0, 2.0]}]})
    for name in ('day', 'night'):
        scenario = house / 'scenarios' / name
        scenario.mkdir(parents=True)
        (scenario / 'scenario.yaml').write_text(yaml.safe_dump({'format': 'arena-scenario/2', 'objects': [{'name': name, 'model': f'Preload_Pick_{name}', 'pose': [1.0, 1.0]}]}), encoding='utf-8')
    result = _preload(tmp_path, 'preload_pick', '--scenario', 'day', '--dry-run')
    assert 'MISS Common/Object/Preload_Pick_Desk' in result.stdout, result.stdout + result.stderr
    assert 'MISS Common/Object/Preload_Pick_day' in result.stdout
    assert 'Preload_Pick_night' not in result.stdout
    named = _preload(tmp_path, 'preload_pick', '--no-scenarios', '--object', 'Preload_Pick_Desk', '--object', 'Preload_Pick_Lamp', '--human', 'Preload_Pick_Guest', '--dry-run')
    assert 'world preload_pick: 3 unique asset(s)' in named.stdout, named.stdout + named.stderr
    assert 'MISS Common/Object/Preload_Pick_Lamp' in named.stdout
    assert 'MISS Common/Human/Preload_Pick_Guest' in named.stdout
    unknown = _preload(tmp_path, 'preload_pick', '--scenario', 'dusk', '--dry-run')
    assert unknown.returncode == 1
    assert "has no scenario 'dusk'" in unknown.stderr
    assert 'Known scenarios: day, night' in unknown.stderr


def test_the_record_names_every_cut_mesh_and_leaves_its_pieces_alone(tmp_path: Path) -> None:
    pytest.importorskip('arena_mujoco')
    house = _world(tmp_path / 'preload_record', {'id': '0', 'zones': [], 'objects': [{'name': 'crate', 'model': 'Preload_Record_Crate', 'pose': [2.0, 2.0]}]})
    folder = _model(house, 'Preload_Record_Crate') / 'Preload_Record_Crate.sdf'
    folder.mkdir()
    corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    faces = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    (folder / 'crate.obj').write_text(''.join(f'v {x} {y} {z}\n' for x, y, z in corners) + ''.join(f'f {a} {b} {c}\nf {a} {c} {d}\n' for a, b, c, d in faces))
    (folder / 'Preload_Record_Crate.sdf').write_text('<sdf version="1.7"><model name="crate"><link name="link"><collision name="c"><geometry><mesh><uri>crate.obj</uri></mesh></geometry></collision></link></model></sdf>')
    record = tmp_path / 'records' / 'house.yaml'
    env = {**os.environ, 'ARENA_WORLD_PATH': str(tmp_path), 'ARENA_BUCKETS': ',', 'ARENA_DATA_DIR': str(tmp_path / 'data')}
    outputs = [subprocess.run([*PRELOAD, 'preload_record', '--no-scenarios', '--record', str(record)], env=env, capture_output=True, text=True, timeout=300, check=True).stdout for _ in range(2)]
    assert [(mesh['mesh'], mesh['method'], mesh['pieces']) for mesh in yaml.safe_load(record.read_text())['meshes']] == [('crate.obj', 'cut', 1)]
    assert 'cutting the collision shapes of 1 mesh(es)' in outputs[0]
    assert 'cutting' not in outputs[1]
