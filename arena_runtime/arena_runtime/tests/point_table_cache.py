"""The baked test point table, kept across runs under a hash of what computes it."""

from __future__ import annotations

import ast
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import shutil
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

_ROOTS = ("arena_runtime.humans.pointing.table", "arena_simulation_setup.testing")
_PACKAGES = frozenset({"arena_runtime", "arena_simulation_setup", "arena_assets"})
_DISTRIBUTIONS = ("numpy", "scipy", "mujoco")


def installed_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def _source(module: str) -> Path | None:
    """The source file of `module`, found without importing it."""
    package, *parts = module.split(".")
    spec = importlib.util.find_spec(package)
    assert spec is not None and spec.submodule_search_locations, package
    for location in spec.submodule_search_locations:
        base = Path(location).joinpath(*parts)
        for path in (base / "__init__.py", base.with_name(f"{base.name}.py")):
            if path.is_file():
                return path
    return None


def _imports(module: str, path: Path) -> set[str]:
    """Every name `module` imports anywhere in its source, submodules of a `from` import included."""
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def bake_sources() -> dict[str, Path]:
    """The Arena sources the bake and its template import, and the package inits above them."""
    found: dict[str, Path] = {}
    pending = list(_ROOTS)
    seen: set[str] = set()
    while pending:
        module = pending.pop()
        if module in seen or module.partition(".")[0] not in _PACKAGES:
            continue
        seen.add(module)
        path = _source(module)
        if path is None:
            continue
        found[module] = path
        pending.extend(_imports(module, path))
    for module in list(found):
        while "." in module:
            module = module.rpartition(".")[0]
            path = _source(module)
            if path is not None:
                found[module] = path
    return found


def table_key(bake_args: Mapping[str, float], version: Callable[[str], str] = installed_version) -> str:
    """Hash of the bake arguments, the numeric libraries and the sources of `bake_sources`."""
    digest = hashlib.sha256(repr((sorted(bake_args.items()), [(name, version(name)) for name in _DISTRIBUTIONS])).encode())
    for module, path in sorted(bake_sources().items()):
        content = path.read_bytes()
        digest.update(f"{module}:{len(content)}:".encode())
        digest.update(content)
    return digest.hexdigest()


def cached_table(cache: Path, key: str, target: Path, build: Callable[[], Path]) -> None:
    """Fill `target` with the table of `key`, calling `build` for its directory only when the cache has none."""
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache / key
    with open(f"{entry}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not entry.is_dir():
            staging = Path(tempfile.mkdtemp(dir=cache))
            shutil.copytree(build(), staging, dirs_exist_ok=True)
            staging.rename(entry)
        shutil.copytree(entry, target, dirs_exist_ok=True)
