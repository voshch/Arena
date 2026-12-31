"""Preload all assets referenced by a world via the standard arena_models resolvers.

Resolves every identifier that the world description and its scenarios reference,
with --sounds also the default sound asset of every sound kind.
The normal resolver chain (world-local → shared local → network provider) downloads
any missing assets to disk under ``ARENA_ASSETS_DIR/<provider>``. With MuJoCo installed
it also cuts the collision pieces and converts the meshes and rigs it has none of yet.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import yaml

from arena_assets import hulls
from arena_assets.hulls import Shape
from arena_simulation_setup.tree import Identifier, Verdict
from arena_simulation_setup.tree.assets.Human import HumanIdentifier
from arena_simulation_setup.tree.assets.Object import ObjectIdentifier
from arena_simulation_setup.tree.assets.Sound import SoundIdentifier
from arena_simulation_setup.tree.assets.sound_catalog import SoundLibrary
from arena_simulation_setup.tree.World import WorldIdentifier, WorldView, world_assets
from arena_simulation_setup.utils.models import ModelType
from arena_simulation_setup.utils.models.meshes import MESH_MODEL_TYPES, collision_meshes, visual_meshes


async def _resolve_all(identifiers: list[Identifier]) -> tuple[int, int]:
    if not identifiers:
        return 0, 0

    total = len(identifiers)
    width = len(str(total))

    async def _resolve_one(ident: Identifier) -> tuple[Identifier, Path | BaseException]:
        try:
            return ident, await ident.resolve_path()
        except BaseException as exc:
            return ident, exc

    n_done = 0
    n_ok = 0
    for coro in asyncio.as_completed([_resolve_one(ident) for ident in identifiers]):
        ident, result = await coro
        n_done += 1
        if isinstance(result, BaseException):
            print(f'[{n_done:>{width}d}/{total}] MISS {ident.shortname}: {result}', flush=True)
        else:
            print(f'[{n_done:>{width}d}/{total}] OK   {ident.shortname} -> {result}', flush=True)
            n_ok += 1
    return n_ok, total


async def _probe_all(identifiers: list[Identifier]) -> tuple[int, int]:
    total = len(identifiers)
    width = len(str(total))
    n_ok = 0
    for n_done, ident in enumerate(identifiers, start=1):
        hit = next((v for v in await ident.probe() if v.verdict is Verdict.HIT), None)
        if hit is None:
            print(f'[{n_done:>{width}d}/{total}] MISS {ident.shortname}', flush=True)
        else:
            print(f'[{n_done:>{width}d}/{total}] OK   {ident.shortname} -> {hit.path}', flush=True)
            n_ok += 1
    return n_ok, total


async def _solids(identifiers: list[Identifier]) -> dict[Shape, list[Path]]:
    """Meshes the objects among identifiers collide with, by the shape their pieces take."""
    found: dict[Shape, list[Path]] = {shape: [] for shape in Shape}
    for ident in identifiers:
        if not isinstance(ident, ObjectIdentifier):
            continue
        with contextlib.suppress(Exception):
            view = await ident.resolve()
            links = [view.link(name) for name in view.articulation.links] if view.articulation is not None else []
            for bundle in links or [view]:
                with contextlib.suppress(FileNotFoundError):
                    found[view.collision] += collision_meshes(await bundle.model.get(MESH_MODEL_TYPES))
    return found


async def _drawn(identifiers: list[Identifier]) -> tuple[list[Path], list[Path]]:
    """Mesh files the objects and actor SDFs the humans among identifiers are drawn with."""
    meshes: list[Path] = []
    actors: list[Path] = []
    for ident in identifiers:
        with contextlib.suppress(Exception):
            if isinstance(ident, ObjectIdentifier):
                meshes += [path for _, path in visual_meshes(await (await ident.resolve()).model.get(MESH_MODEL_TYPES))]
            elif isinstance(ident, HumanIdentifier) and (path := (await (await ident.resolve()).model.get(ModelType.SDF)).path) is not None:
                actors.append(path)
    return meshes, actors


def _write_record(path: Path, solids: dict[Shape, list[Path]]) -> None:
    """Write the cutter version and how each mesh of solids was cut to path."""
    from arena_mujoco.mesh_mat import refused

    meshes = []
    for shape, sources in solids.items():
        for source in dict.fromkeys(sources):
            kept = hulls.pieces(source, shape) if source.is_file() else None
            pieces_file = hulls.find(source, shape) if kept else None
            if kept is not None and pieces_file is not None and refused(str(pieces_file)):
                kept = hulls.Hulls((np.concatenate(kept.pieces),), 'fallback hull, MuJoCo refuses a piece')
            meshes.append({'mesh': source.name, 'key': hulls.key(source, shape) if source.is_file() else None, 'shape': shape.value, 'method': kept.method if kept else 'none', 'pieces': len(kept.pieces) if kept else 0})
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(f'.{path.name}.{os.getpid()}')
    stage.write_text(yaml.safe_dump({'cutter': hulls.VERSION, 'meshes': meshes}, sort_keys=False))
    stage.replace(path)


def _prepare(identifiers: list[Identifier], dry_run: bool, record: Path | None) -> None:
    """Cut the collision pieces and convert the meshes and rigs of identifiers MuJoCo does not have yet."""
    from arena_mujoco.prepare import prepare

    solids = asyncio.run(_solids(identifiers))
    for shape, meshes in solids.items():
        if dry_run:
            print(f'{len(hulls.missing(meshes, shape))} mesh(es) without {shape.value} collision pieces')
        else:
            hulls.prepare(meshes, shape, lambda line: print(line, flush=True))
    if record is not None:
        _write_record(record, solids)
    if not dry_run:
        prepare(*asyncio.run(_drawn(identifiers)), report=lambda line: print(line, flush=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('world_name', nargs='?', help='Name of the world to preload, optional with --sounds.')
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--no-scenarios', action='store_true', help='Skip scenario assets.')
    choice.add_argument('--scenario', action='append', metavar='NAME', help='Only the assets of this scenario, repeatable.')
    parser.add_argument('--human', action='append', default=[], metavar='NAME', type=HumanIdentifier.parse, help='Also this human, repeatable.')
    parser.add_argument('--object', action='append', default=[], metavar='NAME', type=ObjectIdentifier.parse, help='Also this object, repeatable.')
    parser.add_argument('--dry-run', action='store_true', help='Report what is missing without downloading.')
    parser.add_argument('--sounds', action='store_true', help='Also preload the default sound asset of every sound kind.')
    parser.add_argument('--no-pieces', action='store_true', help='Skip the collision pieces and converted meshes MuJoCo needs.')
    parser.add_argument('--record', type=Path, metavar='FILE', help='Write how each collision mesh was cut to this YAML file.')
    args = parser.parse_args()
    if args.world_name is None and not args.sounds:
        parser.error('give a world name, --sounds, or both')

    identifiers: list[Identifier] = []
    with contextlib.ExitStack() as stack:
        if args.world_name is not None:
            try:
                world: WorldView = WorldIdentifier(args.world_name).resolve_sync()
            except FileNotFoundError as exc:
                print(exc, file=sys.stderr)
                return 1

            for name in args.scenario or ():
                try:
                    world.scenario(name).resolve_sync()
                except FileNotFoundError as exc:
                    known = sorted({*(scenario.name for scenario in world.scenario.listall()), *world.stored_scenarios()})
                    print(f'{exc}. Known scenarios: {", ".join(known) or "none"}', file=sys.stderr)
                    return 1

            try:
                stack.enter_context(world_assets(world))
                identifiers = list(world.identifiers(scenarios=args.scenario or not args.no_scenarios))
                identifiers = list({(type(ident), ident.shortname): ident for ident in (*identifiers, *args.human, *args.object)}.values())
            except Exception:
                print(f'failed to load {world.path}:', file=sys.stderr)
                traceback.print_exc()
                return 1

        if args.sounds:
            try:
                kinds = SoundLibrary.default().kinds().values()
            except (ValueError, OSError, yaml.YAMLError) as exc:
                print(f'sound kinds unreadable, default sounds not preloaded: {exc}', file=sys.stderr)
                kinds = ()
            named = {ident.shortname for ident in identifiers}
            for kind in kinds:
                if kind.default_asset and (default := SoundIdentifier.parse(kind.default_asset)).shortname not in named:
                    named.add(default.shortname)
                    identifiers.append(default)

        print(f'world {args.world_name or "(none)"}: {len(identifiers)} unique asset(s)')

        n_ok, n_total = asyncio.run(_probe_all(identifiers) if args.dry_run else _resolve_all(identifiers))
        print(f'resolved {n_ok}/{n_total}')
        if not args.no_pieces and importlib.util.find_spec('arena_mujoco') is not None:
            _prepare(identifiers, args.dry_run, args.record)
    return 0 if n_ok == n_total else 1
