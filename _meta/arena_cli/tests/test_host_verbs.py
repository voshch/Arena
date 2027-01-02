"""Tests for the host verb table, the helper container command and `arena upgrade` up to its handover, on real git repos."""

import json
import os
import pty
import subprocess
import sys
from pathlib import Path

import pytest
from arena_cli import host, upgrade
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
        (["settings", "gpu", "on"], None),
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
    command = host.helper_command(["upgrade", "lyrical"], origin, "sha256:abc", False, True, {"HOST_VIDEO_GID": "44", "HOST_RENDER_GID": "990"})
    mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "-v"]
    env = dict(command[i + 1].split("=", 1) for i, arg in enumerate(command) if arg == "-e")
    assert mounts == ["/run/user/1000/podman/podman.sock:/var/run/docker.sock", "/home/u/arena_ws:/home/u/arena_ws", "/data/arena:/data/arena", "/dev/dri:/dev/dri:ro"]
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
    assert command[-4:] == ["sha256:abc", "/home/u/arena_ws/src/Arena/_meta/docker/source", "upgrade", "lyrical"]


def test_the_device_groups_come_from_the_dev_container_when_inside() -> None:
    assert host._device_gids({"GroupAdd": ["sudo", "audio", "44", "990"]}, "100") == {"HOST_VIDEO_GID": "44", "HOST_RENDER_GID": "990"}


def test_the_device_groups_fall_back_to_the_users_group_as_the_host_script_does() -> None:
    assert host._device_gids({"GroupAdd": ["sudo", "audio"]}, "100") == {"HOST_VIDEO_GID": "100", "HOST_RENDER_GID": "100"}
    on_host = host._device_gids(None, "100")
    assert on_host["HOST_VIDEO_GID"].isdigit() and on_host["HOST_RENDER_GID"].isdigit()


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


ENGINE = """#!/bin/sh
case "$1" in
    logs) cat "$ENGINE_DIR/log" ;;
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


def test_a_host_verb_typed_in_a_fork_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_CONTAINER", "1")
    monkeypatch.setenv("ARENA_FORK", "p1")
    with pytest.raises(CLIError, match="this is fork p1, 'arena upgrade' changes the dev container: run it from the dev container"):
        host.intercept(["upgrade", "lyrical"])


@pytest.mark.parametrize("verb", ["--arrive", "--clean"])
def test_the_verbs_of_the_branch_upgraded_to_are_refused_on_this_branch(verb: str) -> None:
    with pytest.raises(CLIError, match="belongs to the branch upgraded to"):
        upgrade.run([verb])


def test_an_unknown_flag_gets_the_usage_error(workspace: Path) -> None:
    with pytest.raises(CLIError, match=r"expected 'arena upgrade \[BRANCH\] \[--yes \| --dry-run\]', BRANCH"):
        upgrade.run(["--back"])
