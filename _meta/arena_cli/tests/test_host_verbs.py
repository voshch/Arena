"""Tests for the host verb table, the helper container command and the checkout half of `arena upgrade`, on real git repos."""

import json
import os
import pty
import subprocess
import sys
from pathlib import Path

import pytest
from arena_cli import host, settings, upgrade
from arena_cli.build import own_packages, unbuilt_packages
from arena_cli.common import CLIError

META = Path(__file__).resolve().parents[2]

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "protocol.file.allow", "GIT_CONFIG_VALUE_0": "always"}

HANDOVER = '#!/bin/bash\nprintf "%s\\n" "$@" > "$ARENA_WS_DIR/handover.argv"\n'


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], env={**os.environ, **GIT_ENV}, capture_output=True, text=True, check=True).stdout.strip()


def _commit(repo: Path, name: str, text: str = "x") -> None:
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", name)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace whose Arena clone holds one submodule and tracks an origin with old, new that an upgrade can arrive on, and plain that it cannot."""
    for key, value in GIT_ENV.items():
        monkeypatch.setenv(key, value)
    sub_origin = tmp_path / "origin" / "sub"
    sub_origin.mkdir(parents=True)
    _git(sub_origin, "init", "-q", "-b", "main")
    _commit(sub_origin, "a")
    seed = tmp_path / "seed"
    seed.mkdir()
    _git(seed, "init", "-q", "-b", "old")
    _git(seed, "submodule", "add", "-q", str(sub_origin), "sub")
    _commit(seed, ".ros-distro", "old\n")
    _git(seed, "switch", "-q", "-c", "new")
    _commit(seed, "_meta/docker/source", HANDOVER)
    _commit(seed, ".ros-distro", "new\n")
    _commit(seed, "_meta/arena_cli/upgrade.py", "def arrive(path: str) -> int: ...\n")
    _git(seed, "switch", "-q", "-c", "plain", "old")
    _commit(seed, ".ros-distro", "plain\n")
    _git(seed, "switch", "-q", "old")
    origin = tmp_path / "origin" / "arena.git"
    _git(tmp_path, "clone", "-q", "--bare", str(seed), str(origin))
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    _git(ws / "src", "clone", "-q", "--recurse-submodules", "-b", "old", str(origin), "Arena")
    monkeypatch.setenv("ARENA_WS_DIR", str(ws))
    monkeypatch.setenv("ARENA_DIR", str(ws / "src" / "Arena"))
    monkeypatch.setenv("INSTALLED", str(ws / "src" / "Arena" / ".installed"))
    monkeypatch.setenv("ARENA_ROS_DISTRO", "old")
    monkeypatch.setenv("ARENA_IMAGE", "arena:arena-ws")
    monkeypatch.setenv("ARENA_PROJECT_NAME", "arena-ws")
    monkeypatch.delenv("ARENA_CONTAINER", raising=False)
    monkeypatch.delenv("HOST_ARENA_WS_DIR", raising=False)
    return ws


@pytest.mark.parametrize(
    ("argv", "path"),
    [
        (["upgrade"], ("upgrade",)),
        (["upgrade", "lyrical", "--dry-run"], ("upgrade",)),
        (["settings", "gpu", "on"], ("settings", "gpu")),
        (["feature", "docker", "gpu", "off"], ("feature", "docker", "gpu")),
        (["settings", "gpu"], None),
        (["upgrade", "--help"], None),
        (["settings", "net", "lan"], None),
        (["update"], None),
    ],
)
def test_only_the_table_rows_with_their_arguments_are_host_verbs(argv: list[str], path: tuple[str, ...] | None) -> None:
    found = host.match(argv)
    assert (found.path if found else None) == path


def test_a_host_verb_runs_in_place_outside_the_dev_container(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARENA_CONTAINER", raising=False)
    assert host.intercept(["upgrade", "lyrical"]) is None


def test_the_helper_sees_the_workspace_and_the_engine_as_the_host_does(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOST_ARENA_WS_DIR", "/home/u/arena_ws")
    origin = {"HOST_UID": "1000", "HOST_GID": "100", "HOST_ARENA_DATA_DIR": "/data/arena", "ARENA_DOCKER_SOCK": "/run/user/1000/podman/podman.sock", "ARENA_CONTAINER_USER": "0", "ROS_DOMAIN_ID": "7", "DISPLAY": ""}
    command = host.helper_command(["settings", "gpu", "on"], origin, "sha256:abc", False, ["/dev/dri", "/dev/snd"], {"HOST_VIDEO_GID": "44", "HOST_RENDER_GID": "990"})
    mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "-v"]
    env = dict(command[i + 1].split("=", 1) for i, arg in enumerate(command) if arg == "-e")
    assert mounts == ["/run/user/1000/podman/podman.sock:/var/run/docker.sock", "/home/u/arena_ws:/home/u/arena_ws", "/data/arena:/data/arena", "/dev/dri:/dev/dri:ro", "/dev/snd:/dev/snd:ro"]
    assert env == {
        "ARENA_HOST_HELPER": "1",
        "ARENA_WS_DIR": "/home/u/arena_ws",
        "HOST_UID": "1000",
        "HOST_GID": "100",
        "ARENA_DATA_DIR": "/data/arena",
        "ARENA_SCREENSHOTS_DIR": "/data/arena/screenshots",
        "ARENA_GPU": "0",
        "ARENA_DOCKER_SOCK": "/run/user/1000/podman/podman.sock",
        "ARENA_CONTAINER_USER": "0",
        "ROS_DOMAIN_ID": "7",
        "HOST_VIDEO_GID": "44",
        "HOST_RENDER_GID": "990",
    }
    assert command[command.index("--name") + 1] == "arena-ws-host"
    assert command[command.index("--user") + 1] == "0"
    assert command[-5:] == ["sha256:abc", "/home/u/arena_ws/src/Arena/_meta/docker/source", "settings", "gpu", "on"]


def test_the_device_groups_come_from_the_dev_container_when_inside() -> None:
    assert host._device_gids({"GroupAdd": ["sudo", "audio", "44", "990"]}, "100") == {"HOST_VIDEO_GID": "44", "HOST_RENDER_GID": "990"}


def test_the_device_groups_fall_back_to_the_users_group_as_the_host_script_does() -> None:
    assert host._device_gids({"GroupAdd": ["sudo", "audio"]}, "100") == {"HOST_VIDEO_GID": "100", "HOST_RENDER_GID": "100"}
    on_host = host._device_gids(None, "100")
    assert on_host["HOST_VIDEO_GID"].isdigit() and on_host["HOST_RENDER_GID"].isdigit()


def test_a_host_verb_typed_in_a_fork_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_CONTAINER", "1")
    monkeypatch.setenv("ARENA_FORK", "p1")
    with pytest.raises(CLIError, match="this is fork p1, 'arena settings gpu' changes the dev container: run it from the dev container"):
        host.intercept(["settings", "gpu", "on"])


def test_a_clean_tree_at_its_pins_has_no_blockers(workspace: Path) -> None:
    assert upgrade.submodules() == ["sub"]
    assert upgrade.blockers(["sub"]) == []


def test_a_pin_fetched_by_sha_alone_is_not_unpushed_work(workspace: Path) -> None:
    sub = workspace / "src" / "Arena" / "sub"
    for ref in _git(sub, "for-each-ref", "--format=%(refname)", "refs/remotes").splitlines():
        _git(sub, "update-ref", "-d", ref)
    assert upgrade.blockers(["sub"]) == []


def test_changes_and_local_commits_block_the_upgrade(workspace: Path) -> None:
    arena = workspace / "src" / "Arena"
    (arena / ".ros-distro").write_text("edited\n")
    _commit(arena / "sub", "local")
    assert upgrade.blockers(["sub"]) == ["Arena: 1 uncommitted change(s)", "Arena/sub: 1 commit(s) on no remote"]


def test_a_repo_git_cannot_read_blocks_the_upgrade_with_its_error(workspace: Path) -> None:
    sub = workspace / "src" / "Arena" / "sub"
    Path(_git(sub, "rev-parse", "--absolute-git-dir"), "HEAD").write_text("ref: refs/heads/gone\n")
    _, found = upgrade.refusals()
    assert len(found) == 1 and found[0].startswith("Arena/sub: git rev-list failed: ")
    with pytest.raises(CLIError, match="refusing to upgrade.*\n  Arena/sub: git rev-list failed"):
        upgrade.run(["new"])
    assert _git(workspace / "src" / "Arena", "rev-parse", "--abbrev-ref", "HEAD") == "old"


def test_a_fork_blocks_the_upgrade(workspace: Path) -> None:
    (workspace / "build" / ".forks" / "releases").mkdir(parents=True)
    (workspace / "build" / ".forks" / "p1").mkdir()
    assert upgrade.forks() == ["p1"]


SCREEN = """checking the workspace...
Upgrade this workspace from old to new. This will:
  - keep your data, worlds and settings
  - move the old build aside
  - build the new image, then all packages
  - reinstall your features and run the health check
"""


def test_without_a_terminal_it_says_how_to_start_and_changes_nothing(workspace: Path) -> None:
    command = [sys.executable, "-m", "arena_cli", "upgrade", "new"]
    result = subprocess.run(command, env={**os.environ, "PYTHONPATH": str(META)}, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    assert (result.returncode, result.stdout) == (1, f"{SCREEN}nothing was changed, there is no terminal to ask in: 'arena upgrade new --yes' starts it\n")
    assert not (workspace / host.STATE_DIR).exists()


@pytest.mark.parametrize(("answer", "started"), [("y", True), ("", False), ("n", False)])
def test_only_a_yes_starts_the_upgrade(workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], answer: str, started: bool) -> None:
    monkeypatch.setattr(upgrade, "TARGET", "new")
    terminal, typed = pty.openpty()
    os.write(terminal, f"{answer}\n".encode())
    monkeypatch.setattr(sys, "stdin", os.fdopen(typed))
    if started:
        with pytest.raises(CLIError, match="no arena image to run the host verb from"):
            upgrade.run([])
    else:
        assert upgrade.run([]) == 1
    out = capsys.readouterr().out
    assert out.startswith(SCREEN) and out.endswith("nothing was changed\n") != started
    assert not (workspace / host.STATE_DIR).exists()


@pytest.mark.parametrize(("answer", "started"), [("anyway", True), ("y", False), ("", False)])
def test_a_terminal_that_cannot_follow_starts_the_upgrade_only_on_a_typed_anyway(workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], answer: str, started: bool) -> None:
    monkeypatch.setenv("ARENA_CONTAINER", "1")
    monkeypatch.delenv(host.HALF_ENV, raising=False)
    terminal, typed = pty.openpty()
    os.write(terminal, f"{answer}\n".encode())
    monkeypatch.setattr(sys, "stdin", os.fdopen(typed))
    if started:
        with pytest.raises(CLIError, match="no arena image to run the host verb from"):
            upgrade.ask("old", "new")
    else:
        assert upgrade.ask("old", "new") == 1
    out = capsys.readouterr().out
    assert host.CANNOT_FOLLOW in out and "Type 'anyway' to start it without the log, Enter stops" in out
    assert out.endswith("nothing was changed\n") != started


def test_a_dry_run_names_the_steps_and_how_to_run_them(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert upgrade.run(["new", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "arena upgrade: old to new" in out
    assert "commit the container to arena:arena-ws-old, or to arena:arena-ws-old-<time> when that image exists" in out
    assert "nothing was changed, run 'arena upgrade new' to do it" in out
    assert _git(workspace / "src" / "Arena", "rev-parse", "--abbrev-ref", "HEAD") == "old"


def test_an_unknown_branch_names_the_branches_to_upgrade_to(workspace: Path) -> None:
    with pytest.raises(CLIError, match=r"cannot upgrade to 'rolling': origin gave no such branch\. From old this workspace can go to: new$"):
        upgrade.run(["rolling"])


@pytest.mark.parametrize("argv", [["plain"], ["plain", "--dry-run"], ["old"]])
def test_a_branch_without_the_arriving_half_is_refused_before_anything_changes(workspace: Path, argv: list[str]) -> None:
    with pytest.raises(CLIError, match=rf"cannot upgrade to '{argv[0]}': that branch has no \.ros-distro or no upgrade code of its own to hand over to\. From old this workspace can go to: new$"):
        upgrade.run(argv)
    assert _git(workspace / "src" / "Arena", "rev-parse", "--abbrev-ref", "HEAD") == "old"
    assert not (workspace / host.STATE_DIR).exists()


@pytest.mark.parametrize("argv", [["new"], ["new", "--dry-run"], []])
def test_a_branch_of_the_distro_the_workspace_is_on_is_refused_before_anything_changes(workspace: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    arena = workspace / "src" / "Arena"
    _git(arena, "switch", "-q", "-c", "new", "--track", "origin/new")
    monkeypatch.setenv("ARENA_ROS_DISTRO", "new")
    monkeypatch.setattr(upgrade, "TARGET", "new")
    path = _seed_state(workspace, stage="done", to="other")
    before = path.read_text()
    with pytest.raises(CLIError, match=r"cannot upgrade to 'new': this workspace is on new already\. From new this workspace can go to: no branch of origin$"):
        upgrade.run(argv)
    assert _git(arena, "rev-parse", "--abbrev-ref", "HEAD") == "new"
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]
    assert path.read_text() == before


def test_a_bad_argument_says_what_is_expected(workspace: Path) -> None:
    with pytest.raises(CLIError, match=r"expected 'arena upgrade \[BRANCH\] \[--yes \| --dry-run\]'"):
        upgrade.run(["--force"])


def test_a_dirty_tree_is_refused_with_the_list(workspace: Path) -> None:
    (workspace / "src" / "Arena" / ".ros-distro").write_text("edited\n")
    with pytest.raises(CLIError, match=r"refusing to upgrade.*\n  Arena: 1 uncommitted change\(s\)"):
        upgrade.run(["new"])
    assert _git(workspace / "src" / "Arena", "rev-parse", "--abbrev-ref", "HEAD") == "old"


def test_the_upgrade_switches_the_checkout_and_hands_over_to_the_new_branch(workspace: Path) -> None:
    (workspace / "src" / "Arena" / ".installed").write_text("flatsim\n")
    env = {**os.environ, "PYTHONPATH": str(META)}
    result = subprocess.run([sys.executable, "-m", "arena_cli", "upgrade", "new", "--yes"], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    state_path = workspace / host.STATE_DIR / upgrade.STATE_FILE
    assert (workspace / "handover.argv").read_text().splitlines() == ["upgrade", upgrade.ARRIVE, str(state_path)]
    assert _git(workspace / "src" / "Arena", "rev-parse", "--abbrev-ref", "HEAD") == "new"
    state = json.loads(state_path.read_text())
    assert {key: state[key] for key in ("format", "stage", "from", "from_branch", "to", "image", "features", "submodules")} == {
        "format": "arena-upgrade/1",
        "stage": "departed",
        "from": "old",
        "from_branch": "old",
        "to": "new",
        "image": "arena:arena-ws",
        "features": ["planners", "robots", "flatsim"],
        "submodules": ["sub"],
    }


def test_a_state_file_of_another_format_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "upgrade.json"
    path.write_text('{"format": "arena-upgrade/0"}')
    with pytest.raises(CLIError, match="is not an arena-upgrade/1 file"):
        upgrade.read_state(str(path))


def _seed_state(workspace: Path, **fields: object) -> Path:
    path = workspace / host.STATE_DIR / upgrade.STATE_FILE
    path.parent.mkdir(exist_ok=True)
    state = {"format": "arena-upgrade/1", "stage": "done", "from": "old", "from_branch": "old", "to": "new", "image": "arena:arena-ws", "features": [], "submodules": ["sub"], "started": "20260101-000000", **fields}
    path.write_text(json.dumps(state))
    return path


def test_an_upgrade_that_stopped_halfway_is_resumed_with_its_original_state(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arena = workspace / "src" / "Arena"
    _git(arena, "switch", "-q", "-c", "new", "--track", "origin/new")
    path = _seed_state(workspace, stage="failed", kept_image="arena:arena-ws-old", aside="old-20260101-000000", trees=["build"])
    before = path.read_text()
    env = {**os.environ, "PYTHONPATH": str(META), "ARENA_ROS_DISTRO": "new"}
    result = subprocess.run([sys.executable, "-m", "arena_cli", "upgrade", "new", "--yes"], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "resuming the upgrade from old to new started 20260101-000000 (stage failed)" in result.stdout
    assert path.read_text() == before
    assert (workspace / "handover.argv").read_text().splitlines() == ["upgrade", upgrade.ARRIVE, str(path)]


def test_a_resume_typed_in_the_dev_container_finds_the_state_only_the_host_sees(store: Path, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _git(workspace / "src" / "Arena", "switch", "-q", "-c", "new", "--track", "origin/new")
    monkeypatch.setenv("ARENA_ROS_DISTRO", "new")
    monkeypatch.setenv("ARENA_CONTAINER", "1")
    monkeypatch.setenv("HOST_ARENA_WS_DIR", str(tmp_path / "host"))
    (tmp_path / "host").mkdir()
    _seed_state(tmp_path / "host", stage="failed", failed=["arena build"])
    monkeypatch.setattr(sys, "stdin", open(os.devnull))
    assert upgrade.run(["new"]) == 1
    assert "resuming the upgrade from old to new" in capsys.readouterr().out


def test_a_finished_upgrade_is_not_started_again_over_what_it_kept(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arena = workspace / "src" / "Arena"
    _git(arena, "switch", "-q", "-c", "new", "--track", "origin/new")
    monkeypatch.setenv("ARENA_ROS_DISTRO", "new")
    path = _seed_state(workspace, stage="done")
    before = path.read_text()
    with pytest.raises(CLIError, match="was upgraded from old to new on 20260101-000000 and still keeps the old trees and image. Run 'arena upgrade --clean' to drop them, then upgrade again"):
        upgrade.run(["new"])
    assert path.read_text() == before


def test_a_finished_state_of_another_upgrade_is_kept_under_its_own_name(workspace: Path) -> None:
    path = _seed_state(workspace, stage="done", to="other")
    before = path.read_text()
    env = {**os.environ, "PYTHONPATH": str(META)}
    result = subprocess.run([sys.executable, "-m", "arena_cli", "upgrade", "new", "--yes"], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(path.read_text())["to"] == "new"
    assert (path.parent / "upgrade.20260101-000000.json").read_text() == before


def test_the_old_trees_move_aside_and_empty_ones_take_their_place(workspace: Path) -> None:
    for name in ("build", "install", "log", "src/Arena/.venv"):
        (workspace / name).mkdir(parents=True, exist_ok=True)
        (workspace / name / "marker").write_text(name)
    aside, moved = upgrade.set_aside("old", "20260101-000000")
    assert Path(aside) == workspace / host.STATE_DIR / "old-20260101-000000"
    assert moved == ["build", "install", "log", "venv"]
    assert (Path(aside) / "venv" / "marker").read_text() == "src/Arena/.venv"
    assert all((workspace / name).is_dir() and not any((workspace / name).iterdir()) for name in ("build", "install", "log", "src/Arena/.venv"))


def test_only_the_trees_that_hold_something_move_aside_also_under_a_path_with_a_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "my ws"
    (ws / "build").mkdir(parents=True)
    (ws / "build" / "marker").write_text("old build")
    (ws / "install").mkdir()
    monkeypatch.setenv("ARENA_WS_DIR", str(ws))
    aside, moved = upgrade.set_aside("old", "1")
    assert moved == ["build"] and sorted(path.name for path in Path(aside).iterdir()) == ["build"]
    assert (Path(aside) / "build" / "marker").read_text() == "old build"
    assert all((ws / name).is_dir() and not any((ws / name).iterdir()) for name in ("build", "install", "log", "src/Arena/.venv"))


def test_a_tree_is_not_moved_over_one_already_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    (ws / "build").mkdir(parents=True)
    (ws / "build" / "marker").write_text("old")
    monkeypatch.setenv("ARENA_WS_DIR", str(ws))
    aside, _ = upgrade.set_aside("old", "1")
    (ws / "build" / "marker").write_text("new")
    with pytest.raises(CLIError, match="build exists, refusing to move"):
        upgrade.set_aside("old", "1")
    assert (ws / "build" / "marker").read_text() == "new" and (Path(aside) / "build" / "marker").read_text() == "old"


def test_the_submodules_move_to_the_pins_of_the_branch_switched_to(workspace: Path, tmp_path: Path) -> None:
    arena = workspace / "src" / "Arena"
    _commit(tmp_path / "origin" / "sub", "b")
    pin = _git(tmp_path / "origin" / "sub", "rev-parse", "HEAD")
    _git(arena / "sub", "fetch", "-q", "origin")
    _git(arena, "update-index", "--cacheinfo", f"160000,{pin},sub")
    _git(arena, "commit", "-q", "-m", "pin")
    assert _git(arena / "sub", "rev-parse", "HEAD") != pin
    upgrade.sync_submodules()
    assert _git(arena / "sub", "rev-parse", "HEAD") == pin and (arena / "sub" / "b").exists()


def test_a_pin_no_remote_has_stops_the_upgrade_before_anything_is_kept(workspace: Path) -> None:
    arena = workspace / "src" / "Arena"
    _git(arena, "update-index", "--cacheinfo", f"160000,{'1' * 40},sub")
    _git(arena, "commit", "-q", "-m", "pin")
    with pytest.raises(CLIError, match="could not move the submodules to the pins of the new branch"):
        upgrade.sync_submodules()


def test_a_recorded_submodule_the_new_tree_left_out_is_checked_out_again(workspace: Path) -> None:
    arena = workspace / "src" / "Arena"
    _git(arena, "submodule", "deinit", "-q", "-f", "sub")
    assert upgrade.submodules() == []
    assert upgrade.restore_submodules({"submodules": ["sub", "gone"]}) == ["sub"]
    assert upgrade.submodules() == ["sub"]


def test_the_closing_notes_name_what_was_kept_and_the_verb_that_removes_it(workspace: Path) -> None:
    (workspace / "build").mkdir()
    (workspace / "build" / "marker").write_text("x")
    aside, moved = upgrade.set_aside("old", "20260101-000000")
    kept, clean = upgrade.leftovers({"from": "old", "aside": Path(aside).name, "trees": moved, "kept_image": "arena:arena-ws-old"})
    assert kept.startswith(f"kept of old: the trees build in {aside} (") and kept.endswith("and the image arena:arena-ws-old")
    assert clean == "to remove what is kept once this works: arena upgrade --clean"


STORE = """#!/bin/sh
images="$ENGINE_DIR/images"
case "$1 $2" in
    "image inspect") case "$4" in "{{.Id}} "*) cat "$ENGINE_DIR/layers" 2>/dev/null ;; *) grep -qx "$5" "$images" ;; esac ;;
    "image ls") case "$3" in --no-trunc) cat "$ENGINE_DIR/listing" 2>/dev/null ;; *) cat "$images" ;; esac ;;
    "image rm") echo "$3" >> "$ENGINE_DIR/removed"; grep -vx "$3" "$images" > "$images.new"; mv "$images.new" "$images" ;;
    "tag "*) echo "$3" >> "$images" ;;
    "commit "*) for last; do :; done; echo "$last" >> "$images"; echo "$last from a container" >> "$ENGINE_DIR/commits" ;;
    "inspect --format") echo "$NETWORK" ;;
    "run --rm") for last; do :; done; cat "$last" ;;
    "exec -e") tree="$ARENA_WS_DIR/src/${5#/opt/arena_ws/src/}"; shift 6; cd "$tree" && exec "$@" ;;
esac
"""


@pytest.fixture
def store(workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in engine that keeps its image names in a file, with no dev container unless CONTAINERS names one."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(STORE)
    (bin_dir / "docker").chmod(0o755)
    (tmp_path / "images").write_text("arena:arena-ws\n")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("ENGINE_DIR", str(tmp_path))
    monkeypatch.setenv("BASH_FUNC_arena_docker%%", '() { docker "$@"; }')
    monkeypatch.setenv("BASH_FUNC_arena_containers%%", '() { printf "%s" "${CONTAINERS:-}"; }')
    return tmp_path


def test_a_kept_image_is_never_overwritten(store: Path) -> None:
    assert upgrade.free_image_name("arena:arena-ws", "old", "20260101-000000") == "arena:arena-ws-old"
    upgrade.keep_image("arena:arena-ws", "arena:arena-ws-old")
    assert upgrade.free_image_name("arena:arena-ws", "old", "20260101-000000") == "arena:arena-ws-old-20260101-000000"
    with pytest.raises(CLIError, match="the image arena:arena-ws-old exists, refusing to overwrite it"):
        upgrade.keep_image("arena:arena-ws", "arena:arena-ws-old")
    assert (store / "images").read_text().splitlines() == ["arena:arena-ws", "arena:arena-ws-old"]


def test_the_old_container_is_kept_with_what_was_installed_into_it(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTAINERS", "c0ffee")
    upgrade.keep_image("arena:arena-ws", "arena:arena-ws-old")
    assert (store / "commits").read_text().splitlines() == ["arena:arena-ws-old from a container"]


@pytest.mark.parametrize(
    ("container", "network", "named", "after"),
    [
        ("c0ffee", "host", "", "ARENA_NET=local\n"),
        ("c0ffee", "arena-ws", "", ""),
        ("", "host", "", ""),
        ("c0ffee", "host", "ARENA_NET=lan\n", "ARENA_NET=lan\n"),
        ("c0ffee", "host", "ARENA_NET=isolated\n", "ARENA_NET=isolated\n"),
        ("c0ffee", "host", "ARENA_GPU=1\n", "ARENA_GPU=1\nARENA_NET=local\n"),
    ],
)
def test_an_upgraded_workspace_keeps_the_host_network_its_container_was_on(store: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch, container: str, network: str, named: str, after: str) -> None:
    monkeypatch.setenv("CONTAINERS", container)
    monkeypatch.setenv("NETWORK", network)
    monkeypatch.delenv("ARENA_ENV_FILE", raising=False)
    (workspace / ".env").write_text(named)
    assert upgrade.keep_network() == (after != named)
    assert (workspace / ".env").read_text() == after
    assert "local" in settings.NET_MODES


def test_a_resume_after_a_stopped_attempt_moves_aside_what_it_built(store: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("BASH_FUNC_arena_container_rm%%", "() { return 0; }")
    monkeypatch.setenv("BASH_FUNC_arena_compose_build%%", "() { return 1; }")
    root = workspace / host.STATE_DIR
    (root / "old-20260101-000000" / "build").mkdir(parents=True)
    (root / "old-20260101-000000" / "build" / "marker").write_text("old build")
    for name in ("build", "src/Arena/.venv"):
        (workspace / name).mkdir(parents=True, exist_ok=True)
        (workspace / name / "marker").write_text("failed attempt")
    (store / "images").write_text("arena:arena-ws\narena:arena-ws-old\n")
    path = _seed_state(workspace, stage="aside", kept_image="arena:arena-ws-old", aside="old-20260101-000000", trees=["build"])
    assert upgrade.arrive(str(path)) == 1
    state = json.loads(path.read_text())
    (attempt,) = state["attempts"]
    assert attempt.startswith("failed-") and f"moved what the attempt before built (build, venv) to {root / attempt}" in capsys.readouterr().out
    assert (root / attempt / "build" / "marker").read_text() == "failed attempt" and (root / attempt / "venv" / "marker").read_text() == "failed attempt"
    assert not any((workspace / "build").iterdir()) and not any((workspace / "src" / "Arena" / ".venv").iterdir())
    assert (state["aside"], state["trees"], state["kept_image"]) == ("old-20260101-000000", ["build"], "arena:arena-ws-old")
    assert (root / "old-20260101-000000" / "build" / "marker").read_text() == "old build"
    dirs, _, alike, needed = upgrade.kept_things()
    assert dirs == [] and alike == [] and needed[str(root / attempt)] == "arena upgrade new"
    assert upgrade.arrive(str(path)) == 1
    assert json.loads(path.read_text())["attempts"] == [attempt]
    state["stage"] = "done"
    path.write_text(json.dumps(state))
    assert str(root / attempt) in upgrade.kept_things()[0]


def test_a_resume_after_an_attempt_that_failed_in_its_build_keeps_what_it_built(store: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("BASH_FUNC_arena_container_rm%%", "() { return 0; }")
    monkeypatch.setenv("BASH_FUNC_arena_compose_build%%", "() { return 1; }")
    for name in ("build", "src/Arena/.venv"):
        (workspace / name).mkdir(parents=True, exist_ok=True)
        (workspace / name / "marker").write_text("failed attempt")
    stopped = workspace / host.STATE_DIR / "failed-20260101-010000"
    (stopped / "build").mkdir(parents=True)
    path = _seed_state(workspace, stage="failed", failed=["arena build"], kept_image="arena:arena-ws-old", aside="old-20260101-000000", trees=[])
    assert upgrade.arrive(str(path)) == 1
    out = capsys.readouterr().out
    assert "the attempt before failed in arena build, keeping what it built (build, venv) and building what is missing" in out
    assert f"kept of attempts that stopped: failed-20260101-010000 (" in out and f") in {workspace / host.STATE_DIR}" in out
    assert (workspace / "build" / "marker").read_text() == "failed attempt" and (workspace / "src" / "Arena" / ".venv" / "marker").read_text() == "failed attempt"
    assert "attempts" not in json.loads(path.read_text()) and stopped.is_dir()


BUILD_BEGAN = 1_000_000_000.0


def _package(workspace: Path, folder: str, name: str, *needs: str, rc: int | None = None, log: str = "", before: bool = False) -> None:
    (workspace / "src" / folder).mkdir(parents=True)
    (workspace / "src" / folder / "package.xml").write_text(f"<package><name>{name}</name>{''.join(f'<depend>{need}</depend>' for need in needs)}</package>")
    if rc is not None:
        (workspace / "build" / name).mkdir(parents=True)
        (workspace / "build" / name / "colcon_build.rc").write_text(f"{rc}\n")
        if before:
            os.utime(workspace / "build" / name / "colcon_build.rc", (BUILD_BEGAN - 60, BUILD_BEGAN - 60))
    if log:
        (workspace / "log" / "latest_build" / name).mkdir(parents=True)
        (workspace / "log" / "latest_build" / name / "stderr.log").write_text(log)


@pytest.fixture
def planners(workspace: Path) -> Path:
    """A workspace after a build that left its core package as built before and failed in the first of the two packages of the planner slow."""
    root = workspace / "src" / "Arena" / "arena_planners"
    root.mkdir()
    (root / ".gitmodules").write_text('[submodule "planners/slow"]\n\tpath = planners/slow\n\tplanner = slow slow-edge\n[submodule "planners/fine"]\n\tpath = planners/fine\n\tplanner = fine\n')
    _package(workspace, "Arena/core", "core", rc=0, before=True)
    _package(workspace, "Arena/arena_planners/arena_planners", "arena_planners", "core", rc=0)
    _package(workspace, "Arena/arena_planners/planners/fine", "fine_planner", rc=0)
    _package(workspace, "Arena/arena_planners/planners/slow/src/msgs", "slow_msgs", rc=2, log="warning: old flag\nCMake Error at FindG2O.cmake:76 (message):\n  Could not find libg2o!\ngmake: *** [all] Error 2\n")
    _package(workspace, "Arena/arena_planners/planners/slow/src/planner", "slow_planner", "slow_msgs")
    _package(workspace, "Arena/arena_planners/planners/slow/docs", "slow_docs", rc=2)
    (workspace / "src" / "Arena" / "arena_planners" / "planners" / "slow" / "docs" / "COLCON_IGNORE").touch()
    return workspace


def test_every_unbuilt_package_is_named_with_its_error_and_only_arenas_own_count(planners: Path) -> None:
    _package(planners, "deps/old_clone", "old_clone", rc=1, log="old.cpp:3: error: no such type\n")
    _package(planners, "Arena/arena_robots/deps/arm", "arm", rc=1)
    left = unbuilt_packages(BUILD_BEGAN)
    assert left == {"slow_msgs": "CMake Error at FindG2O.cmake:76 (message): Could not find libg2o!", "slow_planner": "it needs slow_msgs", "old_clone": "old.cpp:3: error: no such type", "arm": "no build log"}
    assert own_packages(left) == []
    _package(planners, "Arena/arena_runtime", "arena_runtime", "old_clone")
    _package(planners, "Arena/arena_bringup", "arena_bringup", "arena_runtime")
    left = unbuilt_packages(BUILD_BEGAN)
    assert left is not None and sorted(own_packages(left)) == ["arena_bringup", "arena_runtime"]
    assert left["arena_runtime"] == left["arena_bringup"] == "it needs old_clone"


def test_a_failure_of_the_attempt_before_is_no_result_of_a_build_that_never_ran(planners: Path) -> None:
    os.utime(planners / "build" / "slow_msgs" / "colcon_build.rc", (BUILD_BEGAN - 60, BUILD_BEGAN - 60))
    assert unbuilt_packages(BUILD_BEGAN) is None


def test_an_upgrade_without_a_package_ends_done_and_names_it_with_the_way_out(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _seed_state(workspace, stage="aside", kept_image="arena:arena-ws-old", aside="old-20260101-000000", trees=[], unbuilt={"old_clone": "error: no wheel", "arm": "it needs old_clone", "hand": "it needs old_clone"})
    (workspace / host.STATE_DIR / "old-20260101-000000").mkdir()
    assert upgrade.close(str(path), json.loads(path.read_text()), []) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[:4] == [
        "arena upgrade: old to new: done without old_clone, arm, hand, every healthcheck passed",
        "  not built: old_clone: error: no wheel",
        "  not built: arm, hand: it needs old_clone",
        "  to build them again: arena build, to remove a planner: arena planners rm <planner>",
    ]
    assert json.loads(path.read_text())["stage"] == "done"


@pytest.mark.parametrize(
    ("package", "update", "healthy", "failed"),
    [
        ("deps/old_clone", 3, 0, []),
        ("deps/old_clone", 2, 0, ["arena update"]),
        ("deps/old_clone", 3, 1, ["arena healthcheck"]),
        ("Arena/arena_runtime", 3, 0, ["arena build"]),
    ],
)
def test_the_healthcheck_decides_and_an_unbuilt_dependency_does_not(store: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch, package: str, update: int, healthy: int, failed: list[str]) -> None:
    monkeypatch.setenv("CONTAINERS", "c0ffee")
    for name in ("arena_container_rm", "arena_compose_build"):
        monkeypatch.setenv(f"BASH_FUNC_{name}%%", "() { return 0; }")
    monkeypatch.setattr(host, "recreate", lambda force=False: 0)
    name = package.rpartition("/")[2]
    _package(workspace, package, name)
    monkeypatch.setenv(
        "BASH_FUNC_arena_docker_compose%%",
        f"""() {{ shift 11; echo "$*" >> "$ENGINE_DIR/inside"; case "$*" in "arena update") return {update};; *"arena build") mkdir -p "$ARENA_WS_DIR/build/{name}"; echo 1 > "$ARENA_WS_DIR/build/{name}/colcon_build.rc"; return 3;; *healthcheck*) return {healthy};; esac; }}""",
    )
    path = _seed_state(workspace, stage="departed")
    assert upgrade.arrive(str(path)) == (1 if failed else 0)
    state = json.loads(path.read_text())
    assert (state["stage"], state["failed"], state["unbuilt"]) == ("failed" if failed else "done", failed, {name: "no build log"})


@pytest.mark.parametrize(("healthy", "stage", "failed"), [(0, "done", []), (1, "failed", ["arena healthcheck"])])
def test_a_resume_after_a_complete_build_runs_only_the_healthcheck_that_failed(store: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], healthy: int, stage: str, failed: list[str]) -> None:
    monkeypatch.setenv("CONTAINERS", "c0ffee")
    monkeypatch.setenv("HEALTHY", str(healthy))
    monkeypatch.setenv("BASH_FUNC_arena_docker_compose%%", '() { shift 11; echo "$*" >> "$ENGINE_DIR/inside"; return "$HEALTHY"; }')
    for name in ("build", "install"):
        (workspace / name).mkdir()
        (workspace / name / "marker").write_text("this attempt")
    path = _seed_state(workspace, stage="failed", failed=["arena healthcheck"], kept_image="arena:arena-ws-old", aside="old-20260101-000000", trees=["build"], built=upgrade.commits())
    assert set(upgrade.commits()) == {"", "sub"}
    assert upgrade.arrive(str(path)) == healthy
    assert (store / "inside").read_text().splitlines() == ["arena healthcheck"]
    state = json.loads(path.read_text())
    assert (state["stage"], state["failed"], "attempts" in state) == (stage, failed, False)
    assert (workspace / "build" / "marker").read_text() == "this attempt" and (workspace / "install" / "marker").read_text() == "this attempt"
    assert "the attempt before built everything and failed in arena healthcheck, going on from there" in capsys.readouterr().out


@pytest.mark.parametrize("moved", ["", "sub", None])
def test_a_resume_builds_again_when_the_commits_it_built_are_not_checked_out(store: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch, moved: str | None) -> None:
    monkeypatch.setenv("CONTAINERS", "c0ffee")
    for name in ("build", "install"):
        (workspace / name).mkdir()
        (workspace / name / "marker").write_text("this attempt")
    built = {} if moved is None else {**upgrade.commits(), moved: "0" * 40}
    state = {"stage": "failed", "failed": ["arena healthcheck"], **({"built": built} if built else {})}
    assert not upgrade.past_build(state)
    assert upgrade.past_build({**state, "built": upgrade.commits()})


@pytest.mark.parametrize("argv", [["--back"], ["--back", "--dry-run"], ["--frobnicate"]])
def test_an_unknown_flag_gets_the_usage_error_and_changes_nothing(workspace: Path, argv: list[str]) -> None:
    path = _seed_state(workspace, kept_image="arena:arena-ws-old", aside="old-20260101-000000", trees=["build"])
    before = path.read_text()
    with pytest.raises(CLIError, match=r"expected 'arena upgrade \[BRANCH\] \[--yes \| --dry-run\]' or 'arena upgrade --clean'"):
        upgrade.run(argv)
    assert path.read_text() == before and _git(workspace / "src" / "Arena", "rev-parse", "--abbrev-ref", "HEAD") == "old"


def test_clean_lists_what_is_kept_and_removes_it_only_with_yes(store: Path, workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    aside = workspace / host.STATE_DIR / "old-20260101-000000"
    (aside / "build").mkdir(parents=True)
    (store / "images").write_text("arena:arena-ws\narena:arena-ws-old\n")
    path = _seed_state(workspace, kept_image="arena:arena-ws-old", aside=aside.name, trees=["build"])
    assert upgrade.run(["--clean"]) == 0
    out = capsys.readouterr().out
    assert f"trees  {aside} (" in out and "image  arena:arena-ws-old" in out
    assert "nothing was removed, run 'arena upgrade --clean --yes' to remove the trees and images listed" in out
    assert aside.is_dir() and path.exists()
    assert upgrade.run(["--clean", "--yes"]) == 0
    assert not aside.exists() and not path.exists() and (path.parent / "upgrade.20260101-000000.json").exists()
    assert (store / "images").read_text().splitlines() == ["arena:arena-ws"]


def _engine_holds(store: Path, *rows: tuple[str, str, str, str]) -> None:
    (store / "listing").write_text("".join(f"sha256:{ident} {name} {size}\n" for ident, name, size, _ in rows))
    (store / "layers").write_text("".join(f"{ident} {layers}\n" for ident, _, _, layers in rows))


def test_the_images_a_workspace_is_built_on_are_its_own_and_their_bases(store: Path) -> None:
    _engine_holds(store, ("a" * 64, "arena:arena-ws", "7 GB", "l1,l2,l3"), ("b" * 64, "ros:old", "4 GB", "l1,l2"), ("c" * 64, "<none>:<none>", "1 GB", "l1"), ("d" * 64, "other:arena-next", "9 GB", "l1,x"), ("e" * 64, "sim:arena-ws", "20 GB", "s1"))
    assert upgrade.built_on(upgrade.engine_images()) == ["a" * 64, "b" * 64, "c" * 64, "e" * 64]


def test_an_upgrade_records_what_the_workspace_was_built_on_before_it_builds(store: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BASH_FUNC_arena_container_rm%%", "() { return 0; }")
    monkeypatch.setenv("BASH_FUNC_arena_compose_build%%", "() { return 1; }")
    _engine_holds(store, ("a" * 64, "arena:arena-ws", "7 GB", "l1,l2"), ("b" * 64, "ros:old", "4 GB", "l1"), ("c" * 64, "other:latest", "1 GB", "x"))
    path = _seed_state(workspace, stage="departed")
    assert upgrade.arrive(str(path)) == 1
    assert json.loads(path.read_text())["built_on"] == ["a" * 64, "b" * 64]


def test_clean_lists_the_images_left_behind_and_removes_only_the_named(store: Path, workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old, base, shared = "0" * 64, "1" * 64, "2" * 64
    _engine_holds(store, ("9" * 64, "arena:arena-ws", "7 GB", "s1,n1"), (shared, "ubuntu:any", "1 GB", "s1"), (base, "ros:old", "4.2 GB", "o1"), (old, "<none>:<none>", "21.3 GB", "o1,o2"))
    _seed_state(workspace, built_on=[old, base, shared])
    assert upgrade.run(["--clean"]) == 0
    out = capsys.readouterr().out
    assert "image  ros:old (4.2 GB), used before the upgrade and not now, another workspace may use it: 'arena upgrade --clean --yes ros:old' removes it" in out
    assert f"image  {old[:12]} (21.3 GB), used before the upgrade and not now" in out and "ubuntu:any" not in out
    assert upgrade.run(["--clean", "--yes"]) == 0 and not (store / "removed").exists()
    for argv in (["--clean", "ros:old"], ["--clean", "--yes", "ubuntu:any"]):
        with pytest.raises(upgrade.CLIError, match=f"IMAGE is one of: {old[:12]}, ros:old"):
            upgrade.run(argv)
    assert upgrade.run(["--clean", "--yes", "ros:old", old[:12]]) == 0
    assert (store / "removed").read_text().split() == ["ros:old", old[:12]]


def test_clean_leaves_a_neighbor_workspaces_image_and_unrecorded_folders_alone(store: Path, workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = workspace / host.STATE_DIR
    for name in ("old-20260101-000000", "older-20250101-000000", "notes"):
        (root / name / "build").mkdir(parents=True)
    (store / "images").write_text("arena:arena-ws\narena:arena-ws-old\narena:arena-ws-older\narena:arena-ws-lyrical\narena:arena-ws-test\n")
    _seed_state(workspace, kept_image="arena:arena-ws-old", aside="old-20260101-000000", trees=["build"])
    (root / "upgrade.20250101-000000.json").write_text(json.dumps({"format": "arena-upgrade/1", "kept_image": "arena:arena-ws-older", "aside": "older-20250101-000000", "started": "20250101-000000"}))
    assert upgrade.run(["--clean", "--yes"]) == 0
    out = capsys.readouterr().out
    for name in (str(root / "notes"), "arena:arena-ws-lyrical", "arena:arena-ws-test"):
        assert f"not recorded by an upgrade of this workspace, left alone: {name}" in out
    assert sorted(path.name for path in root.iterdir() if path.is_dir()) == ["notes"]
    assert (store / "images").read_text().splitlines() == ["arena:arena-ws", "arena:arena-ws-lyrical", "arena:arena-ws-test"]


def test_clean_refuses_what_an_unfinished_upgrade_still_needs_and_cleans_the_older_ones(store: Path, workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = workspace / host.STATE_DIR
    for name in ("old-20260101-000000", "older-20250101-000000", "failed-20260101-010000"):
        (root / name / "build").mkdir(parents=True)
    (store / "images").write_text("arena:arena-ws\narena:arena-ws-old\narena:arena-ws-older\n")
    path = _seed_state(workspace, stage="failed", kept_image="arena:arena-ws-old", aside="old-20260101-000000", trees=["build"], attempts=["failed-20260101-010000"])
    (root / "upgrade.20250101-000000.json").write_text(json.dumps({"format": "arena-upgrade/1", "stage": "done", "kept_image": "arena:arena-ws-older", "aside": "older-20250101-000000", "started": "20250101-000000"}))
    with pytest.raises(CLIError, match="refusing to remove what an unfinished upgrade still needs, finish it first with 'arena upgrade new'"):
        upgrade.run(["--clean", "--yes"])
    out = capsys.readouterr().out
    for name in (str(root / "old-20260101-000000"), str(root / "failed-20260101-010000"), "arena:arena-ws-old"):
        assert f"still needed, not removed: {name}" in out
    assert path.exists() and (root / "old-20260101-000000" / "build").is_dir() and (root / "failed-20260101-010000").is_dir() and not (root / "older-20250101-000000").exists()
    assert (store / "images").read_text().splitlines() == ["arena:arena-ws", "arena:arena-ws-old"]
    with pytest.raises(CLIError, match="refusing to remove"):
        upgrade.run(["--clean", "--yes"])


def test_clean_never_follows_a_recorded_path_out_of_the_state_folder(store: Path, workspace: Path) -> None:
    outside = workspace / "data"
    outside.mkdir()
    _seed_state(workspace, kept_image="arena:arena-ws", aside="../data", trees=[])
    assert upgrade.run(["--clean", "--yes"]) == 0
    assert outside.is_dir() and (store / "images").read_text().splitlines() == ["arena:arena-ws"]


ENGINE = """#!/bin/sh
case "$1" in
    logs) if [ "$2" = --timestamps ]; then sed 's/^/2027-01-02T12:00:00Z /' "$ENGINE_DIR/log"; else cat "$ENGINE_DIR/log"; fi ;;
    exec) exit "$(cat "$ENGINE_DIR/setup_ended" 2>/dev/null || echo 1)" ;;
    inspect) n=$(cat "$ENGINE_DIR/polls"); echo $((n + 1)) > "$ENGINE_DIR/polls"; if [ "$n" -ge "$HEALTHY_AFTER" ]; then echo "healthy running"; else echo "starting running"; echo "line $n" >> "$ENGINE_DIR/log"; fi ;;
esac
"""


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in engine whose container prints one more line per poll and turns healthy after HEALTHY_AFTER polls."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(ENGINE)
    (bin_dir / "docker").chmod(0o755)
    (tmp_path / "log").write_text("boot\n")
    (tmp_path / "polls").write_text("0\n")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("ENGINE_DIR", str(tmp_path))
    monkeypatch.setenv("BASH_FUNC_arena_docker%%", '() { docker "$@"; }')
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    return tmp_path


def test_the_first_boot_output_is_shown_as_it_grows_until_the_container_is_healthy(engine: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("HEALTHY_AFTER", "2")
    assert host._wait_first_boot("c0ffee", 60) == 0
    assert capsys.readouterr().out.splitlines() == ["boot", "line 0", "line 1"]


def test_a_first_boot_that_never_turns_healthy_ends_with_where_to_look(engine: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("HEALTHY_AFTER", "1000000")
    assert host._wait_first_boot("c0ffee", 0) == 1
    out = capsys.readouterr().out
    assert "the first boot is not done after 0 min (ARENA_FIRST_BOOT_TIMEOUT sets the limit in seconds)" in out
    assert "see 'docker logs c0ffee'" in out


def test_a_first_boot_whose_setup_ended_without_finishing_fails_at_once_with_the_log_tail(engine: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("HEALTHY_AFTER", "1000000")
    (engine / "setup_ended").write_text("0\n")
    assert host._wait_first_boot("c0ffee", 3600) == 1
    out = capsys.readouterr().out
    assert "the first boot ended without finishing (its update failed), the last lines of the container:" in out
    assert "  line 0" in out and "see 'docker logs c0ffee'" in out
    assert int((engine / "polls").read_text()) == 2
