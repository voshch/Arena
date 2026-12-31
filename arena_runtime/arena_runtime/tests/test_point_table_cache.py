from __future__ import annotations

from pathlib import Path

from point_table_cache import bake_sources, cached_table, installed_version, table_key

ARGS = {"az_step": 30.0, "el_step": 15.0, "el_max": 75.0}


def test_the_key_covers_the_modules_the_bake_computes_with():
    pointing = {f"arena_runtime.humans.pointing.{name}" for name in ("table", "generator", "skeleton", "contract")}
    others = {"arena_runtime.humans.gait", "arena_runtime.humans.profile", "arena_assets.utils.geom", "arena_simulation_setup.testing", "arena_simulation_setup.utils.geometry", "arena_simulation_setup.tree.assets.Animation"}
    assert pointing | others <= set(bake_sources())


def test_a_changed_bake_argument_or_library_version_builds_a_new_table(tmp_path: Path):
    built: list[str] = []

    def table_for(key: str) -> str:
        def build() -> Path:
            directory = tmp_path / f"build{len(built)}"
            directory.mkdir()
            (directory / "table").write_text(key)
            built.append(key)
            return directory

        target = tmp_path / "target"
        cached_table(tmp_path / "cache", key, target, build)
        return (target / "table").read_text()

    keys = [
        table_key(ARGS),
        table_key({**ARGS, "el_max": 60.0}),
        table_key(ARGS, version=lambda name: "0" if name == "scipy" else installed_version(name)),
    ]
    assert len(set(keys)) == 3
    assert table_key(ARGS) == keys[0]
    assert [table_for(key) for key in [*keys, *keys]] == [*keys, *keys]
    assert built == keys
