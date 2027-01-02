"""robots feature: per-robot submodule management."""

import argparse
import configparser
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from arena_cli import common, complete
from arena_cli.common import Verb, make_verb
from arena_cli.complete import Flags, LaunchArgs, Static, Union
from arena_cli.features import Health, Steps

_NAME = "robots"

DESCRIPTION = (
    "Per-robot/component submodule management (mesh assets + upstream deps).\n\n"
    "\b\n"
    "  add <name...>        clone robot/component (<type>/<name>) submodules (alias: install)\n"
    "  rm <name...|--all>   deinit robot/component submodules (alias: uninstall <name...>)\n"
    "  ls                   list robots and components, [x] ready, [ ] pending\n"
    "  check [--all]        verify all package://arena_robots/... URIs resolve\n"
    "  check --sim [--lanes N] <name...|--all>  short start-and-drive preflight per robot via the benchmark runner, over N lanes with --lanes, each in its own fork\n"
    "  update               refresh initialized robot submodules\n"
    "  uninstall            deinit all robot submodules"
)

_SDK_SUBDIR = "arena_robots"
ROBOTS_PREFIX = "arena_robots/arena_robots/robots"
COMPONENTS_PREFIX = "arena_robots/arena_robots/components"

VARIANTS_RE = re.compile(r"^variants:\s*\[([^\]]*)\]", re.MULTILINE)
DEFAULT_VARIANT_RE = re.compile(r"\bvariant:\s*([\w.-]+)")


MESH_URI_RE = re.compile(r'package://arena_robots/([^\s"\'<>\)\}\$]+)')
FIND_URI_RE = re.compile(r'\$\(find\s+arena_robots\)/([^\s"\'<>\)\}\$]+)')
DYN_RE = re.compile(r'\$\{|\$\(')
XML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
SCAN_EXTS = {".urdf", ".xacro", ".yaml", ".xml", ".launch", ".py", ".sdf", ".world"}


def submodule_status(arena: Path) -> dict[str, str]:
    """{path: 'init'|'uninit'} per arena_robots/.gitmodules entry (relative to Arena), 'init' when the path holds a `.git`."""
    cfg = configparser.ConfigParser()
    cfg.read(arena / _SDK_SUBDIR / ".gitmodules")
    status: dict[str, str] = {}
    for section in cfg.sections():
        path = cfg[section].get("path", "").strip()
        if section.startswith("submodule ") and path:
            rel = f"{_SDK_SUBDIR}/{path}"
            status[rel] = "init" if (arena / rel / ".git").exists() else "uninit"
    return status


def robot_submodules(arena: Path) -> dict[str, list[str]]:
    """{name: [paths-relative-to-arena]} from the SDK submodule's .gitmodules `robot = <name>`
    and `component = <type>/<name>` tags (component refs keep the slash, so the two
    namespaces cannot collide). Paths in the SDK's gitmodules are relative to the SDK;
    we prepend `arena_robots/` for callers. Both tags may list multiple
    whitespace-separated names (shared upstream dep). Robots additionally inherit the
    paths of every component their assembly.yaml mounts by default."""
    sdk_gitmodules = arena / _SDK_SUBDIR / ".gitmodules"
    if not sdk_gitmodules.is_file():
        return {}
    cfg = configparser.ConfigParser()
    cfg.read(sdk_gitmodules)
    out: dict[str, list[str]] = {}
    for section in cfg.sections():
        if not section.startswith("submodule "):
            continue
        sub_path = cfg[section].get("path", "").strip()
        if not sub_path:
            continue
        path = f"{_SDK_SUBDIR}/{sub_path}"
        names = cfg[section].get("robot", "").split() + cfg[section].get("component", "").split()
        if not names:
            rel = path.removeprefix(f"{ROBOTS_PREFIX}/")
            if rel == path:
                continue
            names = [rel.split("/", 1)[0]]
        for name in names:
            out.setdefault(name, []).append(path)
    _inherit_assembly_defaults(arena, out)
    _inherit_presets(arena, out)
    return out


def submodule_sparse(arena: Path) -> dict[str, str]:
    """{path-relative-to-arena: sparse-checkout dirs} from `sparse = <dir...>` tags, for
    submodules whose repo carries packages we must keep out of the colcon workspace.
    Applied after every init/update since sparse config does not propagate via clone."""
    sdk_gitmodules = arena / _SDK_SUBDIR / ".gitmodules"
    if not sdk_gitmodules.is_file():
        return {}
    cfg = configparser.ConfigParser()
    cfg.read(sdk_gitmodules)
    return {f"{_SDK_SUBDIR}/{cfg[section].get('path', '').strip()}": sparse for section in cfg.sections() if section.startswith("submodule ") and (sparse := cfg[section].get("sparse", "").strip())}


def _apply_sparse(arena: Path, path: str) -> None:
    sparse = submodule_sparse(arena).get(path)
    if sparse and (arena / path / ".git").exists():
        _git(["update-index", "-q", "--refresh"], arena / path, check=False)
        _git(["sparse-checkout", "set", *sparse.split()], arena / path, check=False)


def apply_sparse(arena: Path) -> None:
    """Limit every checked-out submodule with a `sparse` tag to the directories it names."""
    for path in submodule_sparse(arena):
        _apply_sparse(arena, path)


def component_families(arena: Path) -> set[str]:
    """{'<type>/<name>'} for every catalog component (dirs holding a component.yaml)."""
    root = arena / COMPONENTS_PREFIX
    if not root.is_dir():
        return set()
    return {f"{type_dir.name}/{fam.name}" for type_dir in root.iterdir() if type_dir.is_dir() for fam in type_dir.iterdir() if (fam / "component.yaml").is_file()}


def resolve_component_ref(arena: Path, ref: str) -> str | None:
    """Resolve a slashed ref to its family: exact family passes through, a variant ref
    (e.g. arm/ur5e) maps via the family's `variants:` list. None if unknown."""
    families = component_families(arena)
    if ref in families:
        return ref
    ctype, _, variant = ref.partition("/")
    for fam in families:
        if not fam.startswith(f"{ctype}/"):
            continue
        match = VARIANTS_RE.search((arena / COMPONENTS_PREFIX / fam / "component.yaml").read_text(errors="ignore"))
        if match and variant in {v.strip() for v in match.group(1).split(",")}:
            return fam
    return None


def assembly_defaults(robot_dir: Path) -> set[str]:
    """{'<type>/<variant>'} from the `defaults:` block of a robot's assembly.yaml."""
    path = robot_dir / "assembly.yaml"
    if not path.is_file():
        return set()
    out: set[str] = set()
    ctype: str | None = None
    base: int | None = None
    in_defaults = False
    for line in path.read_text(errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            in_defaults = stripped == "defaults:"
            ctype, base = None, None
            continue
        if not in_defaults:
            continue
        if base is None:
            base = indent
        if indent == base and stripped.endswith(":"):
            ctype = stripped[:-1]
        elif ctype and (match := DEFAULT_VARIANT_RE.search(stripped)):
            out.add(f"{ctype}/{match.group(1)}")
    return out


def _inherit_assembly_defaults(arena: Path, subs: dict[str, list[str]]) -> None:
    """Append each robot's default components' submodule paths to its own entry."""
    root = arena / ROBOTS_PREFIX
    if not root.is_dir():
        return
    families = component_families(arena)
    for robot_dir in sorted(root.iterdir()):
        if not robot_dir.is_dir():
            continue
        for ref in sorted(assembly_defaults(robot_dir)):
            family = ref if ref in families else resolve_component_ref(arena, ref)
            if family is None:
                continue
            paths = subs.get(family, [])
            if not paths:
                continue
            entry = subs.setdefault(robot_dir.name, [])
            entry.extend(path for path in paths if path not in entry)


def preset_request(robot_dir: Path) -> tuple[str, set[str]] | None:
    """(base robot, {'<type>/<variant>'}) of a robot directory's preset.yaml, None when it holds none."""
    import yaml

    path = robot_dir / "preset.yaml"
    if not path.is_file():
        return None
    data = yaml.safe_load(path.read_text()) or {}
    refs: set[str] = set()
    for lhs, raw in (data.get("parts") or {}).items():
        for value in raw if isinstance(raw, list) else [raw]:
            variant, _, nested = str(value).partition("[")
            if variant.strip() != "none":
                refs.add(variant.strip() if "/" in variant else f"{lhs}/{variant.strip()}")
            refs.update(ref.strip() for ref in re.findall(r"=\s*([a-z_]+/[^\[\],=]+)", nested))
    return str(data["robot"]), refs


def _inherit_presets(arena: Path, subs: dict[str, list[str]]) -> None:
    """Give each preset the submodule paths of its base robot and of the components its parts place."""
    root = arena / ROBOTS_PREFIX
    if not root.is_dir():
        return
    for robot_dir in sorted(root.iterdir()):
        request = preset_request(robot_dir) if robot_dir.is_dir() else None
        if request is None:
            continue
        base, refs = request
        paths = list(subs.get(base, []))
        for ref in sorted(refs):
            family = resolve_component_ref(arena, ref)
            paths.extend(subs.get(family, []) if family is not None else [])
        entry = subs.setdefault(robot_dir.name, [])
        entry.extend(path for path in dict.fromkeys(paths) if path not in entry)


def _path_robots(arena: Path) -> dict[str, set[str]]:
    """{path: {robots tagging it}}: reverse of robot_submodules for sharing checks."""
    out: dict[str, set[str]] = {}
    for robot, paths in robot_submodules(arena).items():
        for p in paths:
            out.setdefault(p, set()).add(robot)
    return out


def all_robots(arena: Path) -> list[str]:
    robots = {r for r in robot_submodules(arena) if "/" not in r}
    root = arena / ROBOTS_PREFIX
    if root.is_dir():
        robots |= {p.name for p in root.iterdir() if p.is_dir()}
    return sorted(robots)


def _git(args: list[str], arena: Path, *, check: bool = True) -> int:
    return subprocess.run(["git", *args], cwd=arena, check=check).returncode


def cmd_ls(arena: Path, _args: argparse.Namespace) -> int:
    subs = robot_submodules(arena)
    status = submodule_status(arena)
    components = component_families(arena) | {n for n in subs if "/" in n}
    for name in all_robots(arena) + sorted(components):
        pending = not all(status.get(p) == "init" for p in subs.get(name, []))
        print(f"{'[ ]' if pending else '[x]'} {name}")
    return 0


def _normalize_names(arena: Path, names: list[str]) -> list[str] | None:
    """Map slashed component refs to their family, keeping order. None on unknown ref."""
    out: list[str] = []
    for name in names:
        if "/" not in name:
            out.append(name)
            continue
        family = resolve_component_ref(arena, name)
        if family is None:
            print(f"robots: unknown component '{name}'", file=sys.stderr)
            return None
        if family != name:
            print(f"robots: resolving '{name}' to component family '{family}'")
        out.append(family)
    return out


def cmd_add(arena: Path, args: argparse.Namespace) -> int:
    subs = robot_submodules(arena)
    if args.all:
        if args.names:
            print("robots: --all is mutually exclusive with robot names", file=sys.stderr)
            return 2
        names = sorted(subs)
    else:
        if not args.names:
            print("robots: specify robot/component name(s) or --all", file=sys.stderr)
            return 2
        names = _normalize_names(arena, args.names)
        if names is None:
            return 2
    for robot in names:
        paths = subs.get(robot)
        if not paths:
            print(f"robots: '{robot}' has no submodules (nothing to install)")
            continue
        _git(["-c", "protocol.file.allow=always", "submodule", "update", "--init", "--checkout", _SDK_SUBDIR], arena)
        sdk = arena / _SDK_SUBDIR
        for p in paths:
            sub_path = Path(p).relative_to(_SDK_SUBDIR).as_posix()
            _git(["-c", "protocol.file.allow=always", "submodule", "update", "--init", "--recursive", "--checkout", sub_path], sdk)
            _apply_sparse(arena, p)
    return 0


def cmd_rm(arena: Path, args: argparse.Namespace) -> int:
    subs = robot_submodules(arena)
    if args.all:
        if args.names:
            print("robots: --all is mutually exclusive with robot names", file=sys.stderr)
            return 2
        names = sorted(subs)
    else:
        if not args.names:
            print("robots: specify robot/component name(s) or --all", file=sys.stderr)
            return 2
        names = _normalize_names(arena, args.names)
        if names is None:
            return 2
    remove_set = set(names)
    shared = _path_robots(arena)
    sdk = arena / _SDK_SUBDIR
    done: set[str] = set()
    for robot in names:
        paths = subs.get(robot)
        if not paths:
            print(f"robots: '{robot}' has no submodules (nothing to remove)")
            continue
        for p in paths:
            if p in done:
                continue
            # keep a shared path only if some robot outside this removal batch still tags it
            others = shared.get(p, set()) - remove_set
            if others and not args.force:
                print(f"robots: keeping '{p}' (still tagged by: {', '.join(sorted(others))})")
                continue
            if others:
                print(f"robots: force-removing '{p}' (also tagged by: {', '.join(sorted(others))})")
            sub_path = Path(p).relative_to(_SDK_SUBDIR).as_posix()
            _git(["submodule", "deinit", "-f", sub_path], sdk, check=False)
            done.add(p)
    return 0


def _checked_out_paths(arena: Path) -> list[str]:
    """Robot and component submodule paths that are checked out."""
    status = submodule_status(arena)
    return sorted({p for paths in robot_submodules(arena).values() for p in paths if status.get(p) == "init"})


def cmd_update(arena: Path, _args: argparse.Namespace) -> int:
    sdk = arena / _SDK_SUBDIR
    if not (sdk / ".gitmodules").is_file():
        return 0
    failed = []
    # --checkout overrides update=none
    for p in _checked_out_paths(arena):
        sub_path = Path(p).relative_to(_SDK_SUBDIR).as_posix()
        if _git(["-c", "protocol.file.allow=always", "submodule", "update", "--init", "--recursive", "--checkout", sub_path], sdk, check=False):
            failed.append(sub_path)
        _apply_sparse(arena, p)
    code = _git(["submodule", "update", "--recursive"], sdk, check=False)
    if failed:
        print(f"robots: could not update {', '.join(failed)}, keeping current checkouts", file=sys.stderr)
    return 1 if failed else code


def cmd_uninstall(arena: Path, _args: argparse.Namespace) -> int:
    subs = robot_submodules(arena)
    status = submodule_status(arena)
    sdk = arena / _SDK_SUBDIR
    for p in (p for ps in subs.values() for p in ps):
        if status.get(p) == "init":
            sub_path = Path(p).relative_to(_SDK_SUBDIR).as_posix()
            _git(["submodule", "deinit", "-f", sub_path], sdk, check=False)
    return 0


def _uninit_mesh_paths(arena: Path) -> dict[str, set[Path]]:
    """Robots and component refs whose mesh submodule(s) are uninitialized, with paths
    rewritten relative to arena_robots/arena_robots (matching URI layout)."""
    subs = robot_submodules(arena)
    status = submodule_status(arena)
    prefixes = (f"{ROBOTS_PREFIX}/", f"{COMPONENTS_PREFIX}/")
    out: dict[str, set[Path]] = {}
    for owner, paths in subs.items():
        for p in paths:
            if status.get(p) != "uninit" or not p.startswith(prefixes):
                continue
            out.setdefault(owner, set()).add(Path(p).relative_to("arena_robots/arena_robots"))
    return out


def _uri_owner(rel: str) -> str | None:
    """Owner of a `package://arena_robots/<rel>` path: robot name, or `<type>/<name>` component ref."""
    parts = rel.split("/")
    if parts[0] == "robots" and len(parts) > 2:
        return parts[1]
    if parts[0] == "components" and len(parts) > 3:
        return f"{parts[1]}/{parts[2]}"
    return None


def cmd_check(arena: Path, args: argparse.Namespace) -> int:
    sdk = arena / "arena_robots" / "arena_robots"
    roots = [sdk / "robots", sdk / "components"]
    if not roots[0].is_dir():
        print(f"error: {roots[0]} not found", file=sys.stderr)
        return 1
    uninit = {} if args.all else _uninit_mesh_paths(arena)

    misses: dict[str, dict[str, set[str]]] = {}
    dynamic: set[str] = set()
    files = [p for root in roots if root.is_dir() for p in root.rglob("*") if p.is_file() and (p.suffix.lower() in SCAN_EXTS or ".urdf." in p.name)]
    for f in files:
        try:
            txt = XML_COMMENT_RE.sub("", f.read_text(errors="ignore"))
        except OSError:
            continue
        for line in txt.splitlines():
            hits = list(MESH_URI_RE.finditer(line)) + list(FIND_URI_RE.finditer(line))
            if not hits:
                continue
            line_dynamic = bool(DYN_RE.search(line))
            for m in hits:
                rel = m.group(1).rstrip('-"\'')
                if line_dynamic:
                    dynamic.add(rel)
                    continue
                owner = _uri_owner(rel)
                if owner and any(Path(rel).is_relative_to(sm) for sm in uninit.get(owner, ())):
                    continue
                if not (sdk / rel).is_file():
                    src = str(f.relative_to(sdk.parent))
                    misses.setdefault(owner or "<other>", {}).setdefault(rel, set()).add(src)

    if not args.quiet:
        if uninit:
            print(f"skipping uninitialized: {', '.join(sorted(uninit))}")
        print(f"dynamic refs: {len(dynamic)}, not statically checkable")

    total = sum(len(v) for v in misses.values())
    if total == 0:
        if not args.quiet:
            print("OK: every concrete package://arena_robots/... URI resolves")
        return 0

    print(f"\nFAIL: {total} unresolved path(s) in {len(misses)} owner(s):")
    for owner in sorted(misses):
        print(f"\n  [{owner}]")
        for rel in sorted(misses[owner]):
            print(f"    {rel}")
            for src in sorted(misses[owner][rel]):
                print(f"      ← {src}")
    return 1


def request_refs(arena: Path, spec: str) -> tuple[str, list[str]]:
    """Base robot and the component families a `name[mount=type/variant,...]` request places."""
    base, _, _ = spec.partition("[")
    refs: list[str] = []
    for lhs, rhs in re.findall(r"([^\[\],=]+)=([^\[\],=]+)", spec):
        rhs = rhs.strip()
        if rhs == "none":
            continue
        family = resolve_component_ref(arena, rhs if "/" in rhs else f"{lhs.strip()}/{rhs}")
        if family is not None:
            refs.append(family)
    return base.strip(), refs


def _spec_ready(arena: Path, spec: str, ready: list[str]) -> bool:
    base, refs = request_refs(arena, spec)
    status = submodule_status(arena)
    subs = robot_submodules(arena)
    return base in ready and all(status.get(p) == "init" for ref in refs for p in subs.get(ref, []))


def _ready_robots(arena: Path) -> list[str]:
    subs = robot_submodules(arena)
    status = submodule_status(arena)
    ready: list[str] = []
    for robot in all_robots(arena):
        if not all(status.get(p) == "init" for p in subs.get(robot, [])):
            continue
        ready.append(robot)
    return ready


def _deps_build() -> int:
    return common._resourced("arena deps && arena build")


def _names() -> list[str]:
    arena = Path(common._env("ARENA_DIR"))
    return sorted({*all_robots(arena), *component_families(arena)})


_ALL = Flags({"--all": "every robot and component"})
_SELECT = Union(Static(_names), _ALL)


def add(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="robots add")
    ap.add_argument("names", nargs="*", help="robot names and/or component refs (<type>/<name>), a robot also pulls the components its assembly mounts by default and those of its brackets, `go1[top=arm/wx250s[tool=gripper/wx250s]]`")
    ap.add_argument("--all", action="store_true", help="fetch every robot and component")
    args = ap.parse_args(argv)
    os.environ.setdefault("GIT_SSH_COMMAND", common._git_ssh_command())
    arena = Path(common._env("ARENA_DIR"))
    args.names = [name for spec in args.names for base, refs in [request_refs(arena, spec)] for name in (base, *refs)]
    rc = cmd_add(arena, args)
    complete.invalidate(common._env("ARENA_WS_DIR"))
    sys.exit(_deps_build() or rc)


def _fetch() -> int:
    os.environ.setdefault("GIT_SSH_COMMAND", common._git_ssh_command())
    rc = cmd_update(Path(common._env("ARENA_DIR")), argparse.Namespace())
    complete.invalidate(common._env("ARENA_WS_DIR"))
    return rc


def update(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="robots update")
    ap.parse_args(argv)
    rc = _fetch()
    built = _deps_build()
    sys.exit(rc or built)


def rm(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="robots rm")
    ap.add_argument("names", nargs="*", help="robot names and/or component refs (<type>/<name>)")
    ap.add_argument("--all", action="store_true", help="remove every robot and component")
    ap.add_argument("-f", "--force", action="store_true", help="deinit shared paths too, co-tagged robots become pending")
    args = ap.parse_args(argv)
    os.environ.setdefault("GIT_SSH_COMMAND", common._git_ssh_command())
    rc = cmd_rm(Path(common._env("ARENA_DIR")), args)
    complete.invalidate(common._env("ARENA_WS_DIR"))
    sys.exit(rc)


def ls(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="robots ls")
    args = ap.parse_args(argv)
    sys.exit(cmd_ls(Path(common._env("ARENA_DIR")), args))


def _check_sim(argv: list[str]) -> None:
    """Preflight robots in the simulator through the benchmark runner."""
    from arena_cli import evaluation, fork
    from arena_cli.features import planners

    lanes, argv = fork.split_lanes(argv)
    head, rest = argv, []
    for i, a in enumerate(argv):
        if a.startswith("--") and a != "--all":
            head, rest = argv[:i], argv[i:]
            break
    names = [a for a in head if ":=" not in a and not a.startswith("-")]
    rest = [a for a in head if ":=" in a] + rest
    arena = Path(common._env("ARENA_DIR"))
    ready = _ready_robots(arena)
    if "--all" in head:
        if names:
            raise common.CLIError("robots check --sim: --all is mutually exclusive with robot names")
        names = ready
        if not names:
            raise common.CLIError("robots check --sim: no ready robots, see 'arena feature robots ls'")
    elif not names:
        raise common.CLIError(f"robots check --sim: specify robot name(s) or --all, ready: {', '.join(ready) or 'none'}")
    unknown = [name for name in names if not _spec_ready(arena, name, ready)]
    if unknown:
        raise common.CLIError(f"robots check --sim: not ready: {', '.join(unknown)}, run 'arena feature robots add {' '.join(unknown)}' (ready: {', '.join(ready) or 'none'})")
    suite = planners.preflight_suite(list(dict.fromkeys(names)))
    evaluation.benchmark(["--suite", json.dumps(suite), "--contest", '[{"name": "default"}]', *planners.PREFLIGHT_VERDICT, *rest, *(["--lanes", str(lanes)] if lanes else [])])


def check(argv: list[str]) -> None:
    """Verify every package://arena_robots/... URI resolves, or preflight robots in the simulator with --sim.

    `arena feature robots check [--all] [-q]`: static URI check, `--all` includes robots whose mesh submodules are not checked out.
    `arena feature robots check --sim [--lanes N] <name...|--all> [sim:=...] [KEY:=VALUE ...]`: per robot two episodes of
    map_empty's `preflight` scenario under its default planner, verdict wedged/weak/ok, exit 3 on either.
    A name may carry a morphology request, `rbkairos[top=arm/fr3]`, which needs the base robot and each placed component fetched.
    """
    if "--sim" in argv:
        _check_sim([a for a in argv if a != "--sim"])
        return
    ap = argparse.ArgumentParser(prog="arena feature robots check", description="Verify every package://arena_robots/... URI resolves.", epilog="--sim [--lanes N] <name...|--all> [sim:=...] [KEY:=VALUE ...] preflights robots in the simulator instead, see 'arena planners test --preflight' for the verdict")
    ap.add_argument("--all", action="store_true", help="also check robots whose mesh submodules are not checked out")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only failures")
    args = ap.parse_args(argv)
    sys.exit(cmd_check(Path(common._env("ARENA_DIR")), args))


def install(argv: list[str]) -> None:
    add(argv)


def uninstall(argv: list[str]) -> None:
    if argv:
        rm(argv)
        return
    ap = argparse.ArgumentParser(prog="robots uninstall")
    args = ap.parse_args([])
    os.environ.setdefault("GIT_SSH_COMMAND", common._git_ssh_command())
    cmd_uninstall(Path(common._env("ARENA_DIR")), args)
    complete.invalidate(common._env("ARENA_WS_DIR"))
    sys.exit(0)


def health() -> Health:
    if cmd_check(Path(common._env("ARENA_DIR")), argparse.Namespace(all=False, quiet=True)):
        return False, "robot definitions do not resolve, see 'arena feature robots check'"
    return True, "ok"


STEPS = Steps(_fetch)

COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        make_verb("add", add, passthrough=True, help_text="clone robot/component submodules (alias: install)", complete=_SELECT),
        make_verb("update", update, passthrough=True, help_text="refresh initialized submodules"),
        make_verb("rm", rm, passthrough=True, help_text="deinit robot/component submodules (alias: uninstall <name...>)", complete=Union(_SELECT, Flags({"-f": "deinit shared paths too"}))),
        make_verb("ls", ls, passthrough=True, help_text="list robots and components, [x] ready, [ ] pending"),
        make_verb("check", check, passthrough=True, complete=Union(_SELECT, Flags({"-q": "quiet", "--sim": "preflight robots in the simulator", "--lanes": "spread the robots over N lanes, each in its own fork"}), LaunchArgs("arena_bringup", "arena_runtime.launch.py"))),
        make_verb("install", install, passthrough=True, help_text="clone robot/component submodules (alias for add)", complete=_SELECT),
        make_verb("uninstall", uninstall, passthrough=True, help_text="deinit all submodules (alias: rm --all)", complete=Static(_names)),
    ]
}
