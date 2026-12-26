import sys
from collections.abc import Mapping
from pathlib import Path

from arena_simulation_setup.tree.World import World, WorldIdentifier, WorldView

from . import WorldGenerator, WorldGeneratorType

__all__ = ['WorldGenerator', 'WorldGeneratorType', 'save_generated']


def save_generated(view: WorldView, world: World, files: Mapping[str, bytes]) -> Path:
    """Save a generated world in format 2 plus the generator's auxiliary files by relative path."""
    root = view.save(world).resolve()
    for name, content in files.items():
        target = (root / name).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f'generated file {name!r} lies outside the world directory')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return view.path


def test_generate(out: str, name: str, config: dict) -> Path:
    gen = WorldGenerator(WorldGeneratorType(name), config)
    return save_generated(WorldIdentifier(out).resolve_write_sync(), gen.compute(), gen.files())


def main(argv: list[str] = sys.argv) -> None:
    import argparse
    import json

    names = sorted(kind.value for kind in WorldGenerator.available())
    parser = argparse.ArgumentParser(prog='generate_world', description='Run one of the world generators in process and save the world in format 2 under the writable world root.')
    parser.add_argument('world_name', help='name of the world to write')
    parser.add_argument('generator', choices=names, metavar='generator', help=f'one of: {", ".join(names)}')
    parser.add_argument('config', nargs='?', default='{}', help="the generator's configuration as a JSON object, its defaults when omitted")
    if len(argv) < 2:
        parser.print_help(sys.stderr)
        sys.exit(2)
    args = parser.parse_args(argv[1:])
    try:
        config = json.loads(args.config)
    except json.JSONDecodeError as e:
        parser.error(f'config {args.config!r} is not JSON: {e}')
    if not isinstance(config, dict):
        parser.error(f'config {args.config!r} is not a JSON object')
    result = test_generate(args.world_name, args.generator, config)
    print(f'Generated world saved to {result}')


if __name__ == '__main__':
    main()
