import os
from collections.abc import Iterator

from setuptools import find_namespace_packages, setup

package_name = 'arena_simulation_setup'
python_root = 'src'


def _walk_data_files(*roots: str) -> Iterator[tuple[str, list[str]]]:
    # os.path.isfile filters out dangling symlinks. colcon --symlink-install
    # populates the build dir with per-file symlinks into source and does not
    # prune them when source files are deleted, so os.walk would otherwise
    # hand setuptools broken symlinks and the copy step would abort.
    for root in roots:
        for base, _dirs, files in os.walk(root):
            kept = [os.path.join(base, f) for f in files if os.path.isfile(os.path.join(base, f))]
            if kept:
                yield (os.path.join('share', package_name, base), kept)


def _walk_data_files_into(
    root: str,
    destination: str,
    *,
    skip_if_present_in: str | None = None,
) -> Iterator[tuple[str, list[str]]]:
    """Install a source tree below a different package-share directory.

    When two source trees intentionally overlay the same installed tree,
    ``skip_if_present_in`` gives the overlay precedence without asking
    setuptools to create two symlinks at one destination.
    """
    for base, _dirs, files in os.walk(root):
        relative = os.path.relpath(base, root)
        kept = [
            os.path.join(base, name)
            for name in files
            if os.path.isfile(os.path.join(base, name))
            and name != '.DS_Store'
            and not (
                skip_if_present_in is not None
                and os.path.isfile(os.path.join(skip_if_present_in, relative, name))
            )
            and '__pycache__' not in base.split(os.sep)
        ]
        if kept:
            target = destination if relative == '.' else os.path.join(destination, relative)
            yield (os.path.join('share', package_name, target), kept)


setup(
    name=package_name,
    version='1.0.0',
    packages=find_namespace_packages(
        where=python_root,
    ),
    package_dir={'': python_root},
    package_data={
        f'{package_name}.kg': ['packages/*.toml'],
        f'{package_name}.generative.scenario': ['agent_types/*.yaml', 'promptgen/*.yaml', 'promptgen/*.md', 'promptgen/prompts/*.yaml'],
    },
    data_files=[
        ('share/' + package_name, ['package.xml']),
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        *_walk_data_files('configs', 'launch', 'assets'),
        *_walk_data_files_into(
            'worlds',
            'worlds',
            skip_if_present_in='acoustics/worlds',
        ),
        *_walk_data_files_into('acoustics/worlds', 'worlds'),
    ],
    install_requires=[
        'setuptools',
        'requests',
        'attrs',
        'shapely',
        'pillow',
        'numpy',
        'pyyaml',
        'scipy',
        'google-genai',
        'openai',
        'httpx',
    ],
    extras_require={
        'test': ['pytest>=7', 'hypothesis>=6'],
    },
    zip_safe=True,
    maintainer='voshch',
    maintainer_email='dev@voshch.dev',
    description='arena_simulation_setup.',
    license='MIT',
    scripts=[
        'scripts/model_staging',
        'scripts/touch_world',
    ],
    entry_points={
        'console_scripts': [
            f'generate_scenario = {package_name}.generative.scenario.cli:main',
            f'generate_egobench = {package_name}.generative.egobench.cli:main',
            f'generate_usar = {package_name}.generative.usar.cli:main',
            f'generate_world = {package_name}.generative.world.world_generator:main',
            f'animation_retarget = {package_name}.adapters.arena_animation_retarget.cli:main',
            f'nav_at_r = {package_name}.metrics.nav_at_r:main',
            f'preload_world = {package_name}.preload_world:main',
            f'rig_human = {package_name}.tree.assets.human_rig:main',
            f'world_generator = {package_name}.nodes:world_generator',
        ],
        'arena_mcp.domains': [
            f'airchitect = {package_name}.mcp.airchitect:domain',
            f'assets = {package_name}.mcp.assets:domain',
            f'worldgen = {package_name}.mcp.worldgen:domain',
            f'worlds = {package_name}.mcp.worlds:domain',
        ],
    },
)
