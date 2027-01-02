"""Workspace updater: pull repos/submodules/features, apply patches, refresh rosdep and python deps."""

import importlib
import os
import re
import shutil
import site
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Callable
from pathlib import Path

from arena_cli import depcheck, features, rewritten, upstream
from arena_cli.common import CLIError, _cli, _env, _row

CORE_SUBMODULES = ("arena_assets", "arena_evaluation", "arena_planners", "arena_robots", "humansim", "utils/arena_rclpy_mixins")
GENERATED_DIRS = ("__pycache__", ".pytest_cache", ".hypothesis", ".ruff_cache", ".mypy_cache")
INCOMPLETE = 2
SUMMARY = "update summary"
DPKG_CHANGED = "C /var/lib/dpkg/status"
OVERLAY_STATE = ("arena-overlay.patch", "arena-overlay.source", "arena-overlay.ignores")
PATCHED = "patched onto "


def clear_generated_leftovers(root: str, paths: tuple[str, ...]) -> list[str]:
    """Remove each path that is no git checkout and holds only generated files, returning the ones that hold anything else."""

    def generated(file: Path, top: Path) -> bool:
        parts = file.relative_to(top).parts
        return file.suffix == ".pyc" or any(part in GENERATED_DIRS or part.endswith(".egg-info") for part in parts[:-1])

    kept: list[str] = []
    for rel in paths:
        top = Path(root, rel)
        if top.is_symlink() or not top.is_dir() or (top / ".git").exists():
            continue
        if all(generated(file, top) for file in top.rglob("*") if not file.is_dir()):
            shutil.rmtree(top)
        else:
            kept.append(rel)
    return kept


def pull_checkout(root: str, env: dict[str, str]) -> bool:
    """Fast-forward root to its upstream, or follow it when it was rewritten and no commit here is the user's own, fetching no submodule."""
    git = rewritten.git_in(root, env)
    with upstream.fetching(root):
        if subprocess.run(["git", "fetch", "--recurse-submodules=no"], cwd=root, env=env, check=False).returncode:
            return False
        branch = git("branch", "--show-current").stdout.strip()
        tracking = git("rev-parse", "--symbolic-full-name", "@{u}").stdout.strip()
        name = tracking.removeprefix("refs/remotes/")
        lost, own = rewritten.dropped(git, branch, tracking, tracking)
        if lost and not own:
            note, ok = rewritten.follow(git, root, branch, tracking, tracking, len(lost))
            print(note, file=sys.stdout if ok else sys.stderr)
        elif len(own) < len(lost):
            print(f"{name} was rewritten, and {len(own)} commits of {branch} were never seen on it, nothing was changed. If they are yours, rebase them onto {name}:\n{rewritten.names(git, own)}", file=sys.stderr)
            return False
        else:
            ok = subprocess.run(["git", "merge", "--ff-only", "--autostash", tracking], cwd=root, env=env, check=False).returncode == 0
            if not ok and own:
                print(f"{len(own)} commits of {branch} were never seen on {name}, nothing was changed. If they are yours, rebase them onto {name}:\n{rewritten.names(git, own)}", file=sys.stderr)
        if ok:
            rewritten.record(git, branch, tracking)
        return ok


def update_submodules(root: str, env: dict[str, str]) -> list[str]:
    """Check out every initialized submodule of root at its pin, recursively, each by itself, returning the paths that failed."""
    listed = subprocess.run(["git", "submodule", "status"], cwd=root, env=env, capture_output=True, text=True, check=False)
    if listed.returncode:
        print(listed.stderr.strip(), file=sys.stderr)
    paths = [line[1:].split()[1] for line in listed.stdout.splitlines() if line and not line.startswith("-")]
    failed = [path for path in paths if subprocess.run(["git", "submodule", "update", "--checkout", "--recursive", "--", path], cwd=root, env=env, check=False).returncode]
    return [*failed, "(git submodule status)"] if listed.returncode else failed


def restore_branches(root: str, env: dict[str, str]) -> bool:
    """Put every pinned submodule back on its .gitmodules branch, printing each one that keeps unpushed commits instead."""
    listing = 'printf "%s\\t%s\\t%s\\n" "$displaypath" "$PWD" "$(git config -f "$toplevel/.gitmodules" "submodule.$name.branch")"'
    proc = subprocess.run(["git", "submodule", "foreach", "--quiet", "--recursive", listing], cwd=root, env=env, capture_output=True, text=True, check=False)
    ok = proc.returncode == 0
    for line in proc.stdout.splitlines():
        name, path, branch = line.split("\t")
        if not branch:
            continue
        note, attached = attach_branch(path, branch, env)
        ok = ok and attached
        if note:
            print(f"  {name}: {note}")
    return ok


def attach_branch(repo: str, branch: str, env: dict[str, str]) -> tuple[str, bool]:
    """Move branch onto the checked-out pin, or switch to it when it holds unpushed commits the pin lacks."""

    git = rewritten.git_in(repo, env)
    tracking = f"refs/remotes/origin/{branch}"
    if git("rev-parse", "-q", "--verify", f"refs/heads/{branch}").returncode == 0:
        lost, own = rewritten.dropped(git, branch, tracking, "HEAD", "--remotes")
        if lost and not own:
            return rewritten.follow(git, repo, branch, tracking, "HEAD", len(lost))
        unpushed = len(own)
        if unpushed:
            if git("merge-base", "--is-ancestor", "HEAD", f"refs/heads/{branch}").returncode:
                pin = git("rev-parse", "--short", "HEAD").stdout.strip()
                return f"left detached at the pin {pin}, {branch} has {unpushed} unpushed commits not in it, rebase them onto it", True
            switched = git("switch", branch)
            if switched.returncode:
                return f"could not switch to {branch} ({unpushed} unpushed commits ahead of the pin): {switched.stderr.strip()}", False
            return f"kept {branch}, {unpushed} unpushed commits ahead of the pin", True
    reset = git("switch", "-C", branch, "HEAD")
    if reset.returncode:
        return f"could not reset branch {branch}: {reset.stderr.strip()}", False
    rewritten.record(git, branch, tracking)
    return "", True


def apply_patches(arena_dir: str, env: dict[str, str]) -> list[str]:
    """Run every _meta/patches script that has no .done marker beside it, returning the names that failed."""
    patches_dir = os.path.join(arena_dir, "_meta", "patches")
    if not os.path.isdir(patches_dir):
        return []
    try:
        names = sorted(os.listdir(patches_dir))
    except OSError as e:
        print(f"patches: {e}", file=sys.stderr)
        return ["_meta/patches"]
    failed: list[str] = []
    for name in names:
        path = os.path.join(patches_dir, name)
        if name.startswith(".") or name.endswith((".done", ".md")) or not os.path.isfile(path) or os.path.exists(path + ".done"):
            continue
        print(f"applying patch {name}...", flush=True)
        try:
            rc = subprocess.run([path], cwd=arena_dir, env=env, stdin=subprocess.DEVNULL, check=False).returncode
            if rc == 0:
                Path(path + ".done").touch()
        except OSError as e:
            print(f"patch {name}: {e}", file=sys.stderr)
            rc = 1
        if rc:
            failed.append(name)
    return failed


def overlay_patches(arena_dir: str) -> dict[str, Path]:
    """Each overlay clone, relative to the workspace src, and the patch _meta/repos/overlays carries for it."""
    root = Path(arena_dir, "_meta", "repos", "overlays").resolve()
    return {str(patch.relative_to(root).with_suffix("")): patch for patch in sorted(root.rglob("*.patch"))}


def _patched_files(patch: str) -> list[str]:
    """The paths a git patch touches."""
    return sorted({match.group(1) for match in re.finditer(r"^diff --git a/(\S+) b/", patch, re.MULTILINE)})


def _packages(clone: Path) -> dict[str, str]:
    """Every package of a clone as {package dir relative to the clone: package name}."""
    found: dict[str, str] = {}
    for manifest in clone.rglob("package.xml"):
        rel = manifest.parent.relative_to(clone)
        if any(part.startswith(".") for part in rel.parts):
            continue
        name = re.search(r"<name>\s*([^<\s]+)\s*</name>", manifest.read_text(errors="replace"))
        if name:
            found[rel.as_posix()] = name.group(1)
    return found


def _patched_packages(clone: Path, patch: str) -> dict[str, str]:
    """The packages of a clone a patch touches, as {package dir: package name}."""
    packages = _packages(clone)
    touched: dict[str, str] = {}
    for file in _patched_files(patch):
        owners = [rel for rel in packages if rel == "." or file.startswith(rel + "/")]
        if owners:
            rel = max(owners, key=len)
            touched[rel] = packages[rel]
    return touched


def _apt_release(deb: str, env: dict[str, str]) -> str | None:
    """Upstream version of an apt package, installed or else candidate, None when apt knows neither."""
    proc = subprocess.run(["apt-cache", "policy", deb], env={**env, "LC_ALL": "C"}, capture_output=True, text=True, check=False)
    fields = dict(re.findall(r"^\s*(Installed|Candidate):\s*(\S+)", proc.stdout, re.MULTILINE))
    for key in ("Installed", "Candidate"):
        version = fields.get(key, "(none)")
        if version != "(none)":
            return re.sub(r"-[^-]*$", "", version.split(":", 1)[-1])
    return None


def overlay_pins(arena_dir: str) -> dict[str, str]:
    """The version overlays.repos pins for each clone it lists."""
    import yaml

    repos = Path(arena_dir, "_meta", "repos", "overlays.repos")
    if not repos.is_file():
        return {}
    listed = (yaml.safe_load(repos.read_text()) or {}).get("repositories") or {}
    return {rel: str(repo["version"]) for rel, repo in listed.items() if repo.get("version")}


def overlay_releases(arena_dir: str, ws_src: str, distro: str, env: dict[str, str]) -> dict[str, str | None]:
    """The release each overlay clone follows: apt's of the first patched package it knows, else the version overlays.repos pins, None without either."""
    pins = overlay_pins(arena_dir)
    releases: dict[str, str | None] = {}
    for rel, patch in overlay_patches(arena_dir).items():
        clone = Path(ws_src, rel)
        names = sorted(_patched_packages(clone, patch.read_text()).values()) if clone.is_dir() else []
        releases[rel] = next((version for name in names if (version := _apt_release(f"ros-{distro}-{name.replace('_', '-')}", env))), pins.get(rel))
    return releases


def overlay_packages(arena_dir: str, ws_src: str) -> list[str]:
    """Names of the packages the overlay clones build, those their patches touch."""
    clones = {Path(ws_src, rel): patch for rel, patch in overlay_patches(arena_dir).items()}
    return sorted({name for clone, patch in clones.items() if clone.is_dir() for name in _patched_packages(clone, patch.read_text()).values()})


def apply_overlays(arena_dir: str, ws_dir: str, releases: dict[str, str | None], env: dict[str, str], ws_src: str | None = None) -> dict[str, tuple[bool, str]]:
    """Put every overlay clone at its release with its patch merged on, returning per clone whether no step failed and its state."""
    states: dict[str, tuple[bool, str]] = {}
    for rel, patch in overlay_patches(arena_dir).items():
        clone = Path(ws_src if ws_src is not None else os.path.join(ws_dir, "src"), rel)
        if not clone.is_dir():
            print(f"overlay {rel}: no clone at {clone}", file=sys.stderr)
            states[rel] = (False, "no clone")
            continue
        states[rel] = _apply_overlay(clone, patch, releases.get(rel), Path(ws_dir), env)
    return states


def unpatched_overlays(states: dict[str, tuple[bool, str]]) -> list[str]:
    """Each overlay clone that does not carry its patch, with its state."""
    return [f"{rel}: {state}" for rel, (ok, state) in states.items() if not ok or not state.startswith(PATCHED)]


def _apply_overlay(clone: Path, patch: Path, release: str | None, ws_dir: Path, env: dict[str, str]) -> tuple[bool, str]:
    """Patch the clone at its release or leave it clean to apt, returning whether no step failed and the state."""

    def git(*args: str, stdin: str | None = None, index: str | None = None) -> subprocess.CompletedProcess[str]:
        run_env = {**env, "GIT_INDEX_FILE": index} if index else env
        return subprocess.run(["git", "-C", str(clone), *args], env=run_env, input=stdin, capture_output=True, text=True, check=False)

    located = git("rev-parse", "--show-toplevel", "--absolute-git-dir")
    paths = located.stdout.splitlines()
    if located.returncode or len(paths) != 2 or Path(paths[0]).resolve() != clone.resolve():
        print(f"overlay {clone.name}: {clone} is no git checkout, move it away so arena update clones it again", file=sys.stderr)
        return False, "no git checkout"
    stored, source_copy, ignores = (Path(paths[1], name) for name in OVERLAY_STATE)
    reset = f"reset it with git -C {clone} reset --hard"
    source = patch.read_text()
    tag = f"refs/tags/{release}^{{commit}}" if release else ""

    def rev(ref: str) -> str:
        return git("rev-parse", "-q", "--verify", ref).stdout.strip()

    if release and source_copy.is_file() and source_copy.read_text() == source and stored.is_file() and rev(tag) and rev(tag) == rev("HEAD") and git("diff", "--binary", "HEAD").stdout == stored.read_text():
        _ignore_packages(clone, ws_dir, _patched_packages(clone, source), ignores)
        return True, f"{PATCHED}{release}"

    print(f"applying overlay {clone.name} onto {release or 'no apt release'}...", flush=True)
    if stored.is_file():
        reverted = git("diff", "--quiet", "HEAD")
        if reverted.returncode:
            reverted = git("apply", "-R", "--index", str(stored))
        if reverted.returncode:
            print(f"overlay {clone.name}: could not take the previous patch back off, {reset}: {reverted.stderr.strip()}", file=sys.stderr)
            _leave_to_apt(clone, ws_dir, ignores)
            return False, "apt, the previous patch did not come off"
        stored.unlink()
    source_copy.unlink(missing_ok=True)

    if not release:
        print(f"overlay {clone.name}: apt has no release of the packages its patch touches, using apt", file=sys.stderr)
        _leave_to_apt(clone, ws_dir, ignores)
        return True, "apt, no apt release"
    if not rev(tag):
        fetched = git("fetch", "--quiet", "--tags", "origin")
        if fetched.returncode:
            print(f"overlay {clone.name}: could not fetch the tags to find {release}, using apt: {fetched.stderr.strip()}", file=sys.stderr)
            _leave_to_apt(clone, ws_dir, ignores)
            return False, f"apt, the fetch of {release} failed"
    if not rev(tag):
        print(f"overlay {clone.name}: no tag {release} in the clone, using apt", file=sys.stderr)
        _leave_to_apt(clone, ws_dir, ignores)
        return True, f"apt, no tag {release}"
    checkout = git("checkout", "--quiet", "--detach", f"refs/tags/{release}")
    if checkout.returncode:
        print(f"overlay {clone.name}: could not check out {release}: {checkout.stderr.strip()}", file=sys.stderr)
        _leave_to_apt(clone, ws_dir, ignores)
        return False, f"apt, {release} did not check out"

    with tempfile.TemporaryDirectory() as tmp:
        index = os.path.join(tmp, "index")
        git("read-tree", "HEAD", index=index)
        merged = git("apply", "--cached", "--3way", str(patch), index=index)
        if merged.returncode:
            errors = [line for line in (merged.stderr + merged.stdout).splitlines() if line.startswith(("error", "U "))]
            print(f"overlay {clone.name}: the patch does not apply to {release}: {', '.join(errors)}", file=sys.stderr)
            _leave_to_apt(clone, ws_dir, ignores)
            return True, f"apt, the patch does not apply to {release}"
        rebased = git("diff", "--cached", "--binary", "HEAD", index=index).stdout
    stored.write_text(rebased)
    applied = git("apply", "--index", stdin=rebased)
    if applied.returncode:
        stored.unlink()
        print(f"overlay {clone.name}: could not apply the merged patch, {reset}: {applied.stderr.strip()}", file=sys.stderr)
        _leave_to_apt(clone, ws_dir, ignores)
        return False, "apt, the merged patch did not apply"
    source_copy.write_text(source)
    _ignore_packages(clone, ws_dir, _patched_packages(clone, source), ignores)
    return True, f"{PATCHED}{release}"


def _leave_to_apt(clone: Path, ws_dir: Path, ignores: Path) -> None:
    """Ignore every package of the clone, so the workspace uses apt's."""
    _ignore_packages(clone, ws_dir, None, ignores)


def _ignore_packages(clone: Path, ws_dir: Path, keep: dict[str, str] | None, ignores: Path) -> None:
    """COLCON_IGNORE every package of the clone outside keep (all when keep is None), drop their workspace builds, and lift the ignores this left before."""
    previous = set(ignores.read_text().split()) if ignores.is_file() else set()
    packages = _packages(clone)
    wanted = {rel for rel in packages if keep is None or rel not in keep}
    for rel in previous - wanted:
        Path(clone, rel, "COLCON_IGNORE").unlink(missing_ok=True)
    owned = previous & wanted
    for rel in sorted(wanted - previous):
        marker = Path(clone, rel, "COLCON_IGNORE")
        if marker.exists():
            continue
        marker.touch()
        owned.add(rel)
        for base in ("build", "install"):
            shutil.rmtree(ws_dir / base / packages[rel], ignore_errors=True)
    ignores.write_text("".join(f"{rel}\n" for rel in sorted(owned)))


def restart_command(argv: list[str], skipped: list[str]) -> tuple[list[str], dict[str, str]]:
    """Command and environment that rerun this update on the freshly pulled code, carrying the steps skipped so far."""
    return [sys.executable, "-m", "arena_cli", "update", *argv], {**os.environ, "ARENA_UPDATE_RESTARTED": ",".join(skipped)}


def restarted_skips() -> list[str] | None:
    """Steps the run before a restart skipped, None when this run is not a restart."""
    carried = os.environ.pop("ARENA_UPDATE_RESTARTED", None)
    return None if carried is None else [step for step in carried.split(",") if step]


def pull_main(argv: list[str]) -> int:
    """Pull Arena repos/submodules/features, apply patches and refresh rosdep and python deps, 2 when a step was skipped, 3 when only packages did not build. Chdirs to ARENA_DIR for the duration."""
    from arena_cli.common import UNBUILT, _git_ssh_command, _reg_pull
    from arena_cli.features import robots

    do_commit = parse_args(argv)
    arena_dir = _env("ARENA_DIR")
    arena_ws_dir = _env("ARENA_WS_DIR")

    do_python = os.environ.get("PYTHON", "1") == "1"
    do_git = os.environ.get("GIT", "1") == "1"
    do_rosdep = os.environ.get("ROSDEP", "1") == "1"

    carried = restarted_skips()
    os.environ.setdefault("GIT_SSH_COMMAND", _git_ssh_command())
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["ROSDEP_EXCLUDES"] = depcheck.skip_keys()

    skipped: list[str] = carried or []
    unbuilt = False
    fetched: dict[str, features.Steps] = {}
    packages_before = depcheck.dpkg_packages()
    prev_cwd = os.getcwd()
    os.chdir(arena_dir)
    try:
        if carried is None and subprocess.run(["sudo", "apt", "update"], env=env, check=False).returncode:
            print("apt update failed, continuing with stale package lists", file=sys.stderr)
            skipped.append("apt update")

        if do_git:
            print("updating Arena...")
            has_upstream = subprocess.run(["git", "rev-parse", "--verify", "-q", "@{u}"], env=env, check=False, capture_output=True).returncode == 0
            if has_upstream:
                before = subprocess.run(["git", "rev-parse", "HEAD"], env=env, capture_output=True, text=True, check=False).stdout
                if not pull_checkout(arena_dir, env):
                    print("Arena pull failed, continuing with current checkout", file=sys.stderr)
                    skipped.append("Arena pull")
                if carried is None and subprocess.run(["git", "rev-parse", "HEAD"], env=env, capture_output=True, text=True, check=False).stdout != before:
                    print("Arena moved, rerunning the update on the pulled code...", flush=True)
                    sys.stderr.flush()
                    cmd, restart_env = restart_command(argv, skipped)
                    os.execvpe(cmd[0], cmd, restart_env)
            else:
                print("no upstream for current branch, skipping Arena pull")

            for rel in clear_generated_leftovers(arena_dir, CORE_SUBMODULES):
                print(f"{rel} is no checkout and holds files besides caches, move them away so it can be initialized", file=sys.stderr)
            if subprocess.run(["git", "submodule", "update", "--init", "--checkout", *CORE_SUBMODULES], env=env, check=False).returncode:
                print(f"failed to init/update {', '.join(CORE_SUBMODULES)}, ignoring")
                skipped.append("core submodules")

            if failed := update_submodules(arena_dir, env):
                print(f"submodule checkout had issues in {', '.join(failed)}, resolve manually")
                skipped.append(f"recursive submodules in {' '.join(failed)}")

            robots.apply_sparse(Path(arena_dir))

            if not restore_branches(arena_dir, env):
                print("submodule branch reset had issues, ignoring")

        skipped.extend(f"patch {name}" for name in apply_patches(arena_dir, env))

        rosdep_ok = do_rosdep and subprocess.run(["rosdep", "update", "--rosdistro", _env("ARENA_ROS_DISTRO")], env=env, check=False).returncode == 0

        overlays = "none" if do_git else "not run (GIT=0)"
        if do_git:
            repos_file = os.path.join(arena_dir, "_meta", "repos", "arena.repos")
            ws_src = os.path.join(arena_ws_dir, "src")
            if subprocess.run(["vcs", "import", "--input", repos_file, "--recursive", "--ff", "--add-existing", ws_src], env=env, check=False).returncode:
                print("failed to pull all arena repos, ignoring")
                skipped.append("arena.repos")

            deps_dir = os.path.join(ws_src, "deps")
            if not os.path.isdir(deps_dir) or not os.listdir(deps_dir):
                print(f"no repos imported into {deps_dir} (vcs: {shutil.which('vcs')}), the workspace cannot build", file=sys.stderr)
                return 1

            overlays_file = os.path.join(arena_dir, "_meta", "repos", "overlays.repos")
            if os.path.isfile(overlays_file):
                if subprocess.run(["vcs", "import", "--input", overlays_file, "--skip-existing", ws_src], env=env, check=False).returncode:
                    print("failed to clone the overlay repos, ignoring", file=sys.stderr)
                    skipped.append("overlays.repos")
                releases = overlay_releases(arena_dir, ws_src, _env("ARENA_ROS_DISTRO"), env)
                states = apply_overlays(arena_dir, arena_ws_dir, releases, env)
                skipped.extend(f"overlay {rel}" for rel, (ok, _) in states.items() if not ok)
                overlays = ", ".join(f"{rel} {state}" for rel, (_, state) in states.items()) or "none"

            if do_python and sync_python(arena_dir, env):
                print("python deps are not up to date for the feature updates, continuing", file=sys.stderr)

            steps = feature_steps()
            for name in steps:
                if _reg_pull(name):
                    skipped.append(f"{name}.repos")
            fetched = {name: step for name, step in steps.items() if run_step(name, step.fetch) == 0}
            skipped.extend(f"feature {name}" for name in steps if name not in fetched)

        missing = "not checked (ROSDEP=0)"
        if do_rosdep and not rosdep_ok:
            print("rosdep update failed, system dependencies not installed", file=sys.stderr)
            skipped.append("rosdep")
            missing = "not checked, rosdep update failed"
        elif do_rosdep:
            missing = install_system_deps(Path(arena_ws_dir), env)
            if missing:
                skipped.append("rosdep")

        fastdds = settle_fastdds(env, upgrade=do_rosdep)
        if fastdds:
            print(fastdds, file=sys.stderr)
            skipped.append("fastdds")

        python = "not run (PYTHON=0)"
        if do_python:
            rc = sync_python(arena_dir, env)
            if rc:
                return rc
            ok, python = depcheck.python(Path(arena_dir), Path(_env("ARENA_VENV_DIR")))
            if not ok:
                print(f"python: {python}", file=sys.stderr)
                skipped.append("python requirements")

        print("Updating links...")
        rc = subprocess.run([os.path.join(arena_dir, "_meta", "tools", "create_links")], env=env, check=False).returncode
        if rc:
            return rc

        if do_git:
            failed, unbuilt = build_features(fetched)
            skipped.extend(failed)

        installed = sorted(depcheck.dpkg_packages() - packages_before)
        image = persist(installed, commit=do_commit)
        if image.startswith("failed"):
            skipped.append("image commit")

        note_skipped(Path(arena_ws_dir), skipped)
        if skipped:
            print("\033[0;33m")
            print("update incomplete, skipped: " + ", ".join(skipped))
            print("\033[0m")

        print(SUMMARY)
        _row("system", f"installed {len(installed)}: {depcheck.shown(installed)}" if installed else "installed none")
        _row("rosdep", missing or "every package present")
        _row("fastdds", fastdds or "ok")
        _row("python", python)
        _row("overlays", overlays)
        _row("image", image)
        _row("skipped", ", ".join(skipped) or "none")
        if unbuilt or not do_git:
            _row("next", "arena build")
        return INCOMPLETE if skipped else UNBUILT if unbuilt else 0
    finally:
        os.chdir(prev_cwd)


def note_skipped(ws_dir: Path, skipped: list[str]) -> None:
    """Leave what this update skipped for the host verb it ran in, which ends with it."""
    note = ws_dir / "build" / ".update-skipped"
    if skipped:
        note.parent.mkdir(exist_ok=True)
        note.write_text(", ".join(skipped) + "\n")
    else:
        note.unlink(missing_ok=True)


def run_step(name: str, step: Callable[[], int]) -> int:
    """One step of a feature's update, 1 when it raises."""
    from arena_cli.common import UNBUILT, _reg_lock

    try:
        with _reg_lock(name):
            rc = step()
    except (CLIError, OSError, subprocess.SubprocessError) as exc:
        print(f"{name}: {exc}", file=sys.stderr)
        rc = 1
    if rc not in (0, UNBUILT):
        print(f"failed to update feature {name}, ignoring", file=sys.stderr)
    return rc


def feature_steps() -> dict[str, features.Steps]:
    """The update steps of every installed feature and of those they require, which get registered here."""
    from arena_cli.common import _reg_add, _reg_begin, _reg_has, _reg_list

    names = _reg_list()
    steps = {}
    for name in names:
        module = features.load(name)
        if module is None or name == "docker":
            continue
        steps[name] = module.STEPS
        for needed in module.STEPS.requires:
            if not _reg_has(needed):
                _reg_begin(needed)
                _reg_add(needed)
                names.append(needed)
    return steps


def build_features(steps: dict[str, features.Steps]) -> tuple[list[str], bool]:
    """Build what the features compile themselves around one build of the workspace, returning the steps that failed and whether packages are left unbuilt."""
    from arena_cli.common import UNBUILT, _reg_finish
    from arena_cli.features import planners

    codes = {name: run_step(name, step.prepare) for name, step in steps.items() if step.prepare}
    whole = planners.build_workspace()
    for name, step in steps.items():
        if step.finish and codes.get(name, 0) in (0, UNBUILT):
            codes[name] = run_step(name, step.finish) or codes.get(name, 0)
    failed = [name for name, code in codes.items() if code not in (0, UNBUILT)]
    for name in steps:
        if name not in failed:
            _reg_finish(name)
    return [f"feature {name}" for name in failed] + (["arena build"] if whole not in (0, UNBUILT) else []), UNBUILT in (whole, *codes.values())


def sync_python(arena_dir: str, env: dict[str, str]) -> int:
    """Compose the uv workspace of the checked-out packages and install it into the active venv, importable in this process too."""
    print("updating python deps...", flush=True)
    rc = subprocess.run([sys.executable, os.path.join(arena_dir, "_meta", "tools", "uv_workspace.py"), "compose"], env=env, check=False).returncode
    rc = rc or subprocess.run(depcheck.uv_sync_argv(Path(arena_dir)), env=env, check=False).returncode
    site.addsitedir(sysconfig.get_path("purelib", "venv", {"base": _env("ARENA_VENV_DIR")}))
    importlib.invalidate_caches()
    return rc


def install_system_deps(ws_dir: Path, env: dict[str, str]) -> str:
    """rosdep install, then checked: what is still wrong, empty when nothing is."""
    subprocess.run(depcheck.rosdep_argv("install", "-r", "-y"), env=env, cwd=ws_dir, check=False)
    failures = []
    try:
        after = depcheck.rosdep_missing(ws_dir)
    except CLIError as exc:
        failures.append(str(exc))
    else:
        if after:
            failures.append(f"{len(after)} still missing after rosdep install: {depcheck.shown(after)}")
    for failure in failures:
        print(failure, file=sys.stderr)
    return "; ".join(failures)


def settle_fastdds(env: dict[str, str], upgrade: bool) -> str:
    """Upgrade a Fast DDS below its floor when apt work is allowed: what is still wrong, empty when nothing is."""
    distro = _env("ARENA_ROS_DISTRO")
    package = depcheck.fastdds_package(distro)
    short = depcheck.fastdds_below_floor(depcheck.installed_version(package))
    if not short:
        return ""
    if not upgrade:
        return f"{short}, not upgraded with ROSDEP=0, run 'arena update' without it"
    argv = depcheck.fastdds_upgrade_argv(distro)
    subprocess.run(argv, env=env, check=False)
    short = depcheck.fastdds_below_floor(depcheck.installed_version(package))
    return f"{short} after '{' '.join(argv)}'" if short else ""


def persist(installed: list[str], commit: bool) -> str:
    """Commit the container to its image when asked and its layer holds system packages the image lacks, returning the image row."""
    from arena_cli import features

    if os.environ.get("ARENA_FORK"):
        return f"not committed, {depcheck.persist_hint()}" if installed or commit else "unchanged"
    if not commit:
        return "not committed, run 'arena feature docker commit' to keep the system packages in the image" if installed else "unchanged"
    ids = features.containers("arena")
    if not ids:
        return "failed, no running arena container of this project to commit"
    image = os.environ.get("ARENA_IMAGE", "")
    base = (features.engine_output(["inspect", "--format", "{{.Image}}", ids[0]]) or "").strip()
    current = (features.engine_output(["image", "inspect", "--format", "{{.Id}}", image]) or "").strip()
    layer = features.engine_output(["diff", ids[0]]) or ""
    if not installed and (base != current or DPKG_CHANGED not in layer.splitlines()):
        return f"unchanged, {image} holds this container's system packages"
    if _cli("feature", "docker", "commit"):
        return f"failed, 'arena feature docker commit' did not commit to {image}"
    committed = (features.engine_output(["image", "inspect", "--format", "{{.Id}}", image]) or "").strip()
    return f"committed {committed[:19]} as {image}"


def parse_args(argv: list[str]) -> bool:
    """Whether --commit was given."""
    commit = False
    for arg in argv:
        if arg == "--commit":
            commit = True
        else:
            raise CLIError(f"unknown argument '{arg}', expected --commit (commit the container to its image when it gained system packages)")
    return commit


if __name__ == "__main__":
    sys.exit(pull_main(sys.argv[1:]))
