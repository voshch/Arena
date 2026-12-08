"""Workspace updater: pull repos/submodules/features, apply patches, refresh rosdep and python deps."""

import os
import sys
from pathlib import Path

from arena_cli import depcheck
from arena_cli.common import CLIError, _cli, _env, _row

CORE_SUBMODULES = ("arena_assets", "arena_evaluation", "arena_planners", "arena_robots", "humansim", "utils/arena_rclpy_mixins")
GENERATED_DIRS = ("__pycache__", ".pytest_cache", ".hypothesis", ".ruff_cache", ".mypy_cache")
INCOMPLETE = 2
SUMMARY = "update summary"
DPKG_CHANGED = "C /var/lib/dpkg/status"


def clear_generated_leftovers(root: str, paths: tuple[str, ...]) -> list[str]:
    """Remove each path that is no git checkout and holds only generated files, returning the ones that hold anything else."""
    import shutil
    from pathlib import Path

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


def restore_branches(root: str, env: dict[str, str]) -> bool:
    """Put every pinned submodule back on its .gitmodules branch, printing each one that keeps unpushed commits instead."""
    import subprocess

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
    import subprocess

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", repo, *args], env=env, capture_output=True, text=True, check=False)

    if git("rev-parse", "-q", "--verify", f"refs/heads/{branch}").returncode == 0:
        unpushed = int(git("rev-list", "--count", f"refs/heads/{branch}", "--not", "HEAD", "--remotes").stdout)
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
    return "", True


def apply_patches(arena_dir: str, env: dict[str, str]) -> list[str]:
    """Run every _meta/patches script that has no .done marker beside it, returning the names that failed."""
    import subprocess
    from pathlib import Path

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


def restart_command(argv: list[str], skipped: list[str]) -> tuple[list[str], dict[str, str]]:
    """Command and environment that rerun this update on the freshly pulled code, carrying the steps skipped so far."""
    return [sys.executable, "-m", "arena_cli", "update", *argv], {**os.environ, "ARENA_UPDATE_RESTARTED": ",".join(skipped)}


def restarted_skips() -> list[str] | None:
    """Steps the run before a restart skipped, None when this run is not a restart."""
    carried = os.environ.pop("ARENA_UPDATE_RESTARTED", None)
    return None if carried is None else [step for step in carried.split(",") if step]


def pull_main(argv: list[str]) -> int:
    """Pull Arena repos/submodules/features, apply patches and refresh rosdep and python deps, 2 when a step was skipped. Chdirs to ARENA_DIR for the duration."""
    import shutil
    import subprocess

    from arena_cli import features
    from arena_cli.common import _git_ssh_command, _reg_list, _reg_pull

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
                if subprocess.run(["git", "pull", "--ff-only", "--autostash"], env=env, check=False).returncode:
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

            if subprocess.run(["git", "submodule", "update", "--checkout", "--recursive"], env=env, check=False).returncode:
                print("submodule checkout had issues, resolve manually")
                skipped.append("recursive submodules")

            if not restore_branches(arena_dir, env):
                print("submodule branch reset had issues, ignoring")

        skipped.extend(f"patch {name}" for name in apply_patches(arena_dir, env))

        rosdep_ok = do_rosdep and subprocess.run(["rosdep", "update", "--rosdistro", _env("ARENA_ROS_DISTRO")], env=env, check=False).returncode == 0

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

            for name in _reg_list():
                if features.load(name) is None:
                    continue
                if _reg_pull(name):
                    skipped.append(f"{name}.repos")
                if _cli("feature", name, "update"):
                    print(f"failed to update feature {name}, ignoring", file=sys.stderr)
                    skipped.append(f"feature {name}")

        missing = "not checked (ROSDEP=0)"
        if do_rosdep and not rosdep_ok:
            print("rosdep update failed, system dependencies not installed", file=sys.stderr)
            skipped.append("rosdep")
            missing = "not checked, rosdep update failed"
        elif do_rosdep:
            missing = install_system_deps(Path(arena_ws_dir), env)
            if missing:
                skipped.append("rosdep")

        python = "not run (PYTHON=0)"
        if do_python:
            print("updating python deps...")
            rc = subprocess.run([sys.executable, os.path.join(arena_dir, "_meta", "tools", "uv_workspace.py"), "compose"], env=env, check=False).returncode
            if rc:
                return rc
            rc = subprocess.run(depcheck.uv_sync_argv(Path(arena_dir)), env=env, check=False).returncode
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

        installed = sorted(depcheck.dpkg_packages() - packages_before)
        image = persist(installed, commit=do_commit)
        if image.startswith("failed"):
            skipped.append("image commit")

        if skipped:
            print("\033[0;33m")
            print("update incomplete, skipped: " + ", ".join(skipped))
            print("\033[0m")

        print(SUMMARY)
        _row("system", f"installed {len(installed)}: {depcheck.shown(installed)}" if installed else "installed none")
        _row("rosdep", missing or "every package present")
        _row("python", python)
        _row("image", image)
        _row("skipped", ", ".join(skipped) or "none")
        _row("next", "arena build")
        return INCOMPLETE if skipped else 0
    finally:
        os.chdir(prev_cwd)


def install_system_deps(ws_dir: Path, env: dict[str, str]) -> str:
    """rosdep install, then a rosdep check: what is still missing, empty when every package is present."""
    import subprocess

    subprocess.run(depcheck.rosdep_argv("install", "-r", "-y"), env=env, cwd=ws_dir, check=False)
    try:
        after = depcheck.rosdep_missing(ws_dir)
    except CLIError as exc:
        print(exc, file=sys.stderr)
        return str(exc)
    if after:
        failure = f"{len(after)} still missing after rosdep install: {depcheck.shown(after)}"
        print(failure, file=sys.stderr)
        return failure
    return ""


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
