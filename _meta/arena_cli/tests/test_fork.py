"""Tests for fork releases, pruning, domain allocation and lane arguments against real trees and git repos."""

import fcntl
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator

import pytest

from arena_cli import evaluation, fork
from arena_cli.common import CLIError

STORE_ENTRY = "0f" * 32
GIT_ENV = {
    **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], env=GIT_ENV, capture_output=True, text=True, check=True).stdout.strip()


def write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def ws(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """A workspace with a committed repo in src, a planner venv in build, an install and a venv, set as ARENA_WS_DIR with the repo as ARENA_DIR."""
    root = tmp_path / "ws"
    repo = root / "src" / "Arena"
    write(repo / "pkg" / "a.py", "a = 1\n")
    write(repo / "pkg" / "b.py", "b = 2\n")
    write(repo / "_assets" / "big.bin", "asset\n")
    write(repo / ".venv" / "ignored", "x\n")
    git(repo, "init", "-q", "-b", "jazzy")
    git(repo, "add", "pkg")
    git(repo, "commit", "-q", "-m", "init")
    write(root / ".uv" / "venvs" / STORE_ENTRY / "pyvenv.cfg", "home = /usr\n")
    (root / "build" / "planner").mkdir(parents=True)
    (root / "build" / "planner" / "venv").symlink_to(f"/opt/arena_ws/.venvs/{STORE_ENTRY}")
    write(root / "build" / "plain" / "colcon_build.rc", "0\n")
    write(root / "build" / ".uv-cache" / "blob", "cache\n")
    write(root / "install" / "pkg" / "share" / "pkg" / "package.xml", "<package/>\n")
    write(root / "venv" / "bin" / "python3", "py\n")
    (root / ".uv-python").mkdir()
    keys = ("ARENA_WS_DIR", "ARENA_DIR", "ARENA_VENV_DIR", "ARENA_FORK", "ARENA_FORK_DOMAIN_BASE", "ARENA_FORK_DOMAINS", "ARENA_FORK_DOMAINS_DENY", "ARENA_IMAGE_TAG", "ARENA_RELEASE", "ARENA_FORKS_DIR")
    saved = {k: os.environ.get(k) for k in keys}
    os.environ.update({"ARENA_WS_DIR": str(root), "ARENA_DIR": str(repo), "ARENA_VENV_DIR": str(root / "venv")})
    for key in ("ARENA_FORK", "ARENA_FORK_DOMAIN_BASE", "ARENA_FORK_DOMAINS", "ARENA_FORK_DOMAINS_DENY", "ARENA_RELEASE", "ARENA_FORKS_DIR"):
        os.environ.pop(key, None)
    os.environ["ARENA_IMAGE_TAG"] = saved["ARENA_IMAGE_TAG"] or "arena-test"
    try:
        yield root
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def releases(ws: pathlib.Path) -> pathlib.Path:
    return ws / "build" / ".forks" / "releases"


def age(release: pathlib.Path) -> None:
    old = time.time() - 2 * fork._PRUNE_GRACE_S
    os.utime(release / "release.json", (old, old))


def same_inode(a: pathlib.Path, b: pathlib.Path) -> bool:
    return os.path.samestat(os.lstat(a), os.lstat(b))


def add_fork(ws: pathlib.Path, name: str, release: str, domain: int, kept: bool = True) -> None:
    root = ws / "build" / ".forks" / name
    write(root / "release", f"{release}\n")
    write(root / "domain", f"{domain}\n")
    if kept:
        (root / "kept").touch()


def test_freeze_hardlinks_files_unchanged_since_previous_release(tmp_path: pathlib.Path) -> None:
    src, prev, dst = tmp_path / "src", tmp_path / "prev", tmp_path / "dst"
    write(src / "same.txt", "same\n")
    write(src / "edited.txt", "new content\n")
    fork._freeze(str(src), str(prev), None, fork._walk(str(src)), True)
    write(src / "edited.txt", "newer content, longer\n")
    part = fork._freeze(str(src), str(dst), str(prev), fork._walk(str(src)), True)
    assert same_inode(dst / "same.txt", prev / "same.txt")
    assert not same_inode(dst / "edited.txt", prev / "edited.txt")
    assert (dst / "edited.txt").read_text() == "newer content, longer\n"
    assert (part.files, part.changed, part.bytes) == (2, 1, len("newer content, longer\n"))


def test_freeze_detects_same_size_edit_by_content(tmp_path: pathlib.Path) -> None:
    src, prev, dst = tmp_path / "src", tmp_path / "prev", tmp_path / "dst"
    write(src / "f.txt", "aaaa\n")
    fork._freeze(str(src), str(prev), None, fork._walk(str(src)), True)
    write(src / "f.txt", "bbbb\n")
    os.utime(src / "f.txt", ns=(0, 0))
    part = fork._freeze(str(src), str(dst), str(prev), fork._walk(str(src)), True)
    assert (dst / "f.txt").read_text() == "bbbb\n"
    assert part.changed == 1


def test_freeze_by_mtime_carries_a_touched_stamp_newer_than_its_sources(tmp_path: pathlib.Path) -> None:
    src, prev, dst = tmp_path / "src", tmp_path / "prev", tmp_path / "dst"
    write(src / "venv_build.stamp", "")
    os.utime(src / "venv_build.stamp", ns=(10**18, 10**18))
    fork._freeze(str(src), str(prev), None, fork._walk(str(src)), False)
    os.utime(src / "venv_build.stamp", ns=(2 * 10**18, 2 * 10**18))
    part = fork._freeze(str(src), str(dst), str(prev), fork._walk(str(src)), False)
    assert not same_inode(dst / "venv_build.stamp", prev / "venv_build.stamp")
    assert (dst / "venv_build.stamp").stat().st_mtime_ns == 2 * 10**18
    assert part.changed == 1


def test_freeze_by_content_links_a_touched_unchanged_file(tmp_path: pathlib.Path) -> None:
    src, prev, dst = tmp_path / "src", tmp_path / "prev", tmp_path / "dst"
    write(src / "weights.yaml", "w\n")
    fork._freeze(str(src), str(prev), None, fork._walk(str(src)), True)
    os.utime(src / "weights.yaml", ns=(2 * 10**18, 2 * 10**18))
    part = fork._freeze(str(src), str(dst), str(prev), fork._walk(str(src)), True)
    assert same_inode(dst / "weights.yaml", prev / "weights.yaml")
    assert part.changed == 0


def test_freeze_recreates_symlinks_without_following_them(tmp_path: pathlib.Path) -> None:
    src, dst = tmp_path / "src", tmp_path / "dst"
    write(tmp_path / "store" / "entry" / "lib.so", "lib\n")
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "venv").symlink_to(tmp_path / "store" / "entry")
    write(src / "plain.txt", "plain\n")
    (src / "link").symlink_to("plain.txt")
    part = fork._freeze(str(src), str(dst), None, fork._walk(str(src)), True)
    assert os.readlink(dst / "pkg" / "venv") == str(tmp_path / "store" / "entry")
    assert not same_inode(dst / "plain.txt", src / "plain.txt")
    assert os.readlink(dst / "link") == "plain.txt"
    assert (part.files, part.changed, part.bytes) == (3, 3, len("plain\n"))


def test_freeze_without_destination_only_counts(tmp_path: pathlib.Path) -> None:
    src, prev = tmp_path / "src", tmp_path / "prev"
    write(src / "f.txt", "f\n")
    fork._freeze(str(src), str(prev), None, fork._walk(str(src)), True)
    write(src / "g.txt", "g\n")
    part = fork._freeze(str(src), None, str(prev), fork._walk(str(src)), True)
    assert (part.files, part.changed) == (2, 1)
    assert sorted(os.listdir(tmp_path)) == ["prev", "src"]


def test_freeze_leaves_pycache_and_git_out_of_counts(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "src"
    write(src / "__pycache__" / "m.pyc", "c\n")
    write(src / ".git" / "HEAD", "ref\n")
    write(src / "m.py", "m\n")
    part = fork._freeze(str(src), str(tmp_path / "dst"), None, fork._walk(str(src)), True)
    assert (part.files, part.changed) == (1, 1)
    assert (tmp_path / "dst" / "__pycache__" / "m.pyc").is_file()


def test_walk_prunes_tool_dirs_and_top_level_skips(tmp_path: pathlib.Path) -> None:
    for rel in (".venv/x", ".ruff_cache/x", "Arena/_assets/x", "Arena/keep/x", "Arena/.pytest_cache/x", "deep/Arena/_assets/x"):
        write(tmp_path / rel, "x\n")
    files = sorted(rel for rel, is_dir in fork._walk(str(tmp_path), skip_top=frozenset({"Arena/_assets"})) if not is_dir)
    assert files == ["Arena/keep/x", "deep/Arena/_assets/x"]


def test_without_git_stores_drops_objects_and_worktrees_and_records_stores(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "Arena"
    sub = repo / "sub"
    git(tmp_path, "init", "-q", str(repo))
    git(tmp_path, "init", "-q", str(sub))
    write(repo / ".git" / "worktrees" / "wt" / "HEAD", "x\n")
    write(repo / "objects" / "plain.txt", "not a git store\n")
    stores: list[str] = []
    kept = [rel for rel, _ in fork._without_git_stores(str(tmp_path), fork._walk(str(tmp_path)), stores)]
    assert sorted(stores) == ["Arena/.git/objects", "Arena/sub/.git/objects"]
    assert "Arena/.git/objects" in kept
    assert not any(rel.startswith(("Arena/.git/objects/", "Arena/.git/worktrees")) for rel in kept)
    assert "Arena/objects/plain.txt" in kept
    assert "Arena/.git/HEAD" in kept


def test_without_git_stores_keeps_object_stores_whole_for_a_fork(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "Arena"
    git(tmp_path, "init", "-q", str(repo))
    write(repo / ".git" / "worktrees" / "wt" / "HEAD", "x\n")
    write(repo / ".git" / "objects" / "info" / "alternates", "/opt/arena_ws/.dev-src/Arena/.git/objects\n")
    write(repo / ".git" / "objects" / "ab" / "cdef", "object\n")
    stores: list[str] = []
    kept = [rel for rel, _ in fork._without_git_stores(str(tmp_path), fork._walk(str(tmp_path)), stores, keep_objects=True)]
    assert stores == []
    assert {"Arena/.git/objects/ab/cdef", "Arena/.git/objects/info/alternates"} <= set(kept)
    assert not any(rel.startswith("Arena/.git/worktrees") for rel in kept)


def as_fork(ws: pathlib.Path, name: str, release: str) -> None:
    os.environ.update({"ARENA_FORK": name, "ARENA_RELEASE": release, "ARENA_FORKS_DIR": str(ws / "build" / ".forks")})


def test_release_of_a_fork_keeps_its_commits_and_leaves_latest_alone(ws: pathlib.Path) -> None:
    dev = fork._release()
    as_fork(ws, "a", dev)
    repo = ws / "src" / "Arena"
    write(repo / "pkg" / "a.py", "a = 10\n")
    git(repo, "commit", "-q", "-am", "fork commit")
    write(repo / "pkg" / "c.py", "c = 3\n")
    made = fork._release()
    rel = releases(ws) / made
    meta = json.loads((rel / "release.json").read_text())
    assert (meta["from"], meta["parent"]) == ("a", dev)
    assert fork._latest() == dev
    assert git(rel / "src" / "Arena", "log", "-1", "--format=%s") == "fork commit"
    assert (rel / "src" / "Arena" / "pkg" / "c.py").read_text() == "c = 3\n"
    assert same_inode(rel / "src" / "Arena" / "pkg" / "b.py", releases(ws) / dev / "src" / "Arena" / "pkg" / "b.py")
    assert fork._release_ids() == sorted([dev, made])


def test_release_of_an_unchanged_fork_is_its_own_release_not_the_latest(ws: pathlib.Path) -> None:
    first = fork._release()
    a = ws / "src" / "Arena" / "pkg" / "a.py"
    write(a, "a = 10\n")
    second = fork._release()
    assert fork._latest() == second
    write(a, "a = 1\n")
    as_fork(ws, "a", first)
    assert fork._release() == first
    assert fork._latest() == second


def test_release_inside_a_fork_without_the_forks_mount_is_refused(ws: pathlib.Path) -> None:
    as_fork(ws, "old", "20200101-000000")
    os.environ["ARENA_FORKS_DIR"] = str(ws / "no-mount")
    with pytest.raises(CLIError, match="does not see"):
        fork._release()


def mounted_parts(ws: pathlib.Path, at: pathlib.Path) -> dict[str, str]:
    """Copy the workspace's parts to one root each under at, as the snapshot helper mounts a fork's volumes."""
    parts = {"src": ws / "src", "build": ws / "build", "install": ws / "install", "venv": ws / "venv", "uv-python": ws / ".uv-python"}
    for part, path in parts.items():
        shutil.copytree(path, at / part, symlinks=True)
    return {part: str(at / part) for part in parts}


def test_snapshot_of_mounted_fork_parts_keeps_its_commits_and_edits(ws: pathlib.Path, tmp_path: pathlib.Path) -> None:
    dev = fork._release()
    roots = mounted_parts(ws, tmp_path / "mounted")
    repo = pathlib.Path(roots["src"]) / "Arena"
    write(repo / "pkg" / "a.py", "a = 10\n")
    git(repo, "commit", "-q", "-am", "fork commit")
    write(repo / "pkg" / "c.py", "c = 3\n")
    with fork._releases_lock():
        made = fork._snapshot(roots, dev, "old")
    rel = releases(ws) / made
    meta = json.loads((rel / "release.json").read_text())
    assert (meta["from"], meta["parent"]) == ("old", dev)
    assert meta["repos"] == {"Arena": {"head": git(repo, "rev-parse", "HEAD"), "dirty": False}}
    assert fork._latest() == dev
    assert git(rel / "src" / "Arena", "log", "-1", "--format=%s") == "fork commit"
    assert (rel / "src" / "Arena" / "pkg" / "c.py").read_text() == "c = 3\n"
    assert same_inode(rel / "build" / "plain" / "colcon_build.rc", releases(ws) / dev / "build" / "plain" / "colcon_build.rc")
    assert (rel / "src" / "Arena" / ".venv" / "bin" / "python3").read_text() == "py\n"
    assert not (rel / "build" / ".uv-cache").exists()
    assert (rel / ".built").is_file()


def test_snapshot_of_unchanged_mounted_fork_parts_is_the_fork_release(ws: pathlib.Path, tmp_path: pathlib.Path) -> None:
    dev = fork._release()
    roots = mounted_parts(ws, tmp_path / "mounted")
    with fork._releases_lock():
        assert fork._snapshot(roots, dev, "old") == dev
    assert fork._release_ids() == [dev]


def test_split_from_takes_the_source_out_of_the_arguments() -> None:
    assert fork._split_from(["b", "--from", "a"]) == ("a", ["b"])
    assert fork._split_from(["--from=a", "b"]) == ("a", ["b"])
    assert fork._split_from(["b"]) == (None, ["b"])
    with pytest.raises(CLIError, match="needs a value"):
        fork._split_from(["b", "--from"])


def test_new_inside_a_fork_refuses_another_source_and_stray_arguments(ws: pathlib.Path) -> None:
    as_fork(ws, "a", "20200101-000000")
    with pytest.raises(CLIError, match="this is fork a, it forks only itself"):
        fork.new(["b", "--from", "other"])
    with pytest.raises(CLIError, match="unexpected argument --lanes"):
        fork.new(["b", "--lanes", "2"])
    with pytest.raises(CLIError, match="unexpected argument c"):
        fork.new(["b", "c"])


def test_new_from_a_fork_only_creates(ws: pathlib.Path) -> None:
    add_fork(ws, "a", "20200101-000000", 20)
    add_fork(ws, "b", "20200101-000000", 21)
    with pytest.raises(CLIError, match="no fork 'zz' to fork from"):
        fork.new(["c", "--from", "zz"])
    with pytest.raises(CLIError, match="fork b exists, --from only creates"):
        fork.new(["b", "--from", "a"])


def test_release_freezes_every_part_and_reuses_a_matching_release(ws: pathlib.Path) -> None:
    first = fork._release()
    rel = releases(ws) / first
    meta = json.loads((rel / "release.json").read_text())
    assert fork._latest() == first
    assert (meta["parent"], meta["format"]) == (None, fork._FORMAT)
    assert meta["repos"] == {"Arena": {"head": git(ws / "src" / "Arena", "rev-parse", "HEAD"), "dirty": False}}
    assert (rel / "src" / "Arena" / "pkg" / "a.py").read_text() == "a = 1\n"
    assert os.listdir(rel / "src" / "Arena" / "_assets") == []
    assert not (rel / "src" / "Arena" / ".venv" / "ignored").exists()
    assert os.listdir(rel / "src" / "Arena" / ".git" / "objects") == ["info"]
    assert (rel / "src" / "Arena" / ".git" / "objects" / "info" / "alternates").read_text() == f"{fork._DEV_SRC}/Arena/.git/objects\n"
    assert os.readlink(rel / "build" / "planner" / "venv") == f"/opt/arena_ws/.venvs/{STORE_ENTRY}"
    assert not same_inode(rel / "build" / "plain" / "colcon_build.rc", ws / "build" / "plain" / "colcon_build.rc")
    assert not (rel / ".uv").exists()
    assert not (rel / "build" / ".uv-cache").exists()
    assert not (rel / "build" / ".forks").exists()
    assert (rel / "src" / "Arena" / ".venv" / "bin" / "python3").read_text() == "py\n"
    assert (rel / "install" / "pkg" / "share" / "pkg" / "package.xml").is_file()
    assert (rel / ".built").is_file()
    assert fork._release() == first
    assert fork._release_ids() == [first]


def test_release_after_edit_links_unchanged_files_and_prunes_the_unused_parent(ws: pathlib.Path) -> None:
    first = fork._release()
    age(releases(ws) / first)
    write(ws / "src" / "Arena" / "pkg" / "a.py", "a = 10\n")
    second = fork._release()
    assert second != first
    rel = releases(ws) / second
    assert json.loads((rel / "release.json").read_text())["parent"] == first
    assert json.loads((rel / "release.json").read_text())["repos"]["Arena"]["dirty"]
    assert (rel / "src" / "Arena" / "pkg" / "a.py").read_text() == "a = 10\n"
    assert os.stat(rel / "src" / "Arena" / "pkg" / "b.py").st_nlink == 1
    assert fork._release_ids() == [second]
    assert fork._latest() == second


def test_prune_keeps_a_fresh_unused_release_and_drops_it_once_aged(ws: pathlib.Path) -> None:
    first = fork._release()
    write(ws / "src" / "Arena" / "pkg" / "a.py", "a = 10\n")
    second = fork._release()
    assert fork._release_ids() == [first, second]
    age(releases(ws) / first)
    with fork._releases_lock():
        fork._prune()
    assert fork._release_ids() == [second]


def test_release_after_edit_shares_inodes_with_a_parent_a_fork_holds(ws: pathlib.Path) -> None:
    first = fork._release()
    add_fork(ws, "mine", first, 20)
    write(ws / "src" / "Arena" / "pkg" / "a.py", "a = 10\n")
    second = fork._release()
    assert fork._release_ids() == [first, second]
    old, new = releases(ws) / first / "src" / "Arena" / "pkg", releases(ws) / second / "src" / "Arena" / "pkg"
    assert same_inode(old / "b.py", new / "b.py")
    assert not same_inode(old / "a.py", new / "a.py")
    assert (old / "a.py").read_text() == "a = 1\n"


def test_release_sees_untracked_files_and_deletions(ws: pathlib.Path) -> None:
    first = fork._release()
    add_fork(ws, "mine", first, 20)
    write(ws / "src" / "Arena" / "pkg" / "new.py", "n = 1\n")
    second = fork._release()
    assert second != first
    assert (releases(ws) / second / "src" / "Arena" / "pkg" / "new.py").is_file()
    add_fork(ws, "mine2", second, 21)
    (ws / "build" / "plain" / "colcon_build.rc").unlink()
    third = fork._release()
    assert third not in (first, second)
    assert not (releases(ws) / third / "build" / "plain" / "colcon_build.rc").exists()


def test_release_follows_a_new_commit(ws: pathlib.Path) -> None:
    first = fork._release()
    add_fork(ws, "mine", first, 20)
    git(ws / "src" / "Arena", "commit", "-q", "--allow-empty", "-m", "next")
    second = fork._release()
    assert second != first
    assert json.loads((releases(ws) / second / "release.json").read_text())["repos"]["Arena"]["head"] == git(ws / "src" / "Arena", "rev-parse", "HEAD")


def test_release_clears_an_abandoned_freeze(ws: pathlib.Path) -> None:
    first = fork._release()
    age(releases(ws) / first)
    write(releases(ws) / ".tmp-20200101-000000" / "src" / "half.txt", "half\n")
    write(ws / "src" / "Arena" / "pkg" / "a.py", "a = 10\n")
    second = fork._release()
    assert second != first
    assert sorted(os.listdir(releases(ws))) == [".lock", second, "latest"]


def test_prune_keeps_latest_and_releases_forks_use(ws: pathlib.Path) -> None:
    for rid in ("20200101-000000", "20200101-000001", "20200101-000002"):
        (releases(ws) / rid).mkdir(parents=True)
    os.symlink("20200101-000002", releases(ws) / "latest")
    add_fork(ws, "old", "20200101-000000", 20)
    fork._prune()
    assert fork._release_ids() == ["20200101-000000", "20200101-000002"]


def test_free_domain_skips_domains_forks_hold(ws: pathlib.Path) -> None:
    add_fork(ws, "a", "r", 20)
    add_fork(ws, "b", "r", 21, kept=False)
    add_fork(ws, "c", "r", 23)
    used = set(fork._held_domains())
    domain = fork._free_domain()
    assert domain >= 22
    assert domain not in {20, 21, 23} | used
    assert all(d in {20, 21, 23} | used for d in range(20, domain))


def test_free_domain_starts_at_the_configured_base_and_stops_at_232(ws: pathlib.Path) -> None:
    os.environ["ARENA_FORK_DOMAIN_BASE"] = "200"
    used = set(fork._held_domains())
    assert fork._free_domain() == min(set(range(200, 233)) - used)
    os.environ["ARENA_FORK_DOMAIN_BASE"] = "233"
    with pytest.raises(CLIError, match="no free ROS domain"):
        fork._free_domain()


def test_free_domain_skips_a_domain_a_ros_process_has_bound(ws: pathlib.Path) -> None:
    taken = fork._dds_domains()
    base = int(os.environ.get("ARENA_TEST_DOMAIN_BASE", "0"))
    workers = range(base, base + int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "0")))
    domain = next(d for d in range(60, 100) if d not in taken and d not in workers)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 7400 + 250 * domain + 10))
        assert domain in fork._dds_domains()
        os.environ["ARENA_FORK_DOMAIN_BASE"] = str(domain)
        assert fork._free_domain() > domain
    assert domain not in fork._dds_domains()


def test_an_isolated_fork_takes_a_domain_only_other_forks_do_not_have(ws: pathlib.Path) -> None:
    add_fork(ws, "a", "r", 60)
    os.environ["ARENA_FORK_DOMAIN_BASE"] = "60"
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 7400 + 250 * 61 + 10))
        assert fork._free_domain("isolated") == 61
        assert fork._free_domain("host") > 61


def test_an_isolated_fork_holds_no_domain_of_the_host(ws: pathlib.Path) -> None:
    add_fork(ws, "a", "r", 131)
    add_fork(ws, "b", "r", 132)
    write(ws / "build" / ".forks" / "b" / "net", "isolated\n")
    held = fork._held_domains()
    assert "fork a" in held[131]
    assert 132 not in held or "fork b" not in held[132]
    assert fork._fork_env("a")["ARENA_FORK_NET"] == "host"
    assert fork._fork_env("b")["ARENA_FORK_NET"] == "isolated"


@pytest.mark.parametrize(("argv", "net", "rest"), [(["a"], None, ["a"]), (["a", "--net", "host"], "host", ["a"]), (["--net=isolated", "a", "--from", "b"], "isolated", ["a", "--from", "b"])])
def test_the_net_option_is_taken_out_of_the_arguments(argv: list[str], net: str | None, rest: list[str]) -> None:
    assert fork._split_net(argv) == (net, rest)
    with pytest.raises(CLIError, match="--net is"):
        fork._split_net(["a", "--net", "lan"])


@pytest.mark.parametrize(("args", "net"), [([], "isolated"), (["sim.render.shared:="], "isolated"), (["--suite", "x", "sim.render.shared:=99"], "host")])
def test_lanes_that_show_in_a_shared_renderer_run_on_the_hosts_network(args: list[str], net: str) -> None:
    assert fork._lanes_net(args) == net


def test_free_domain_takes_the_lowest_allowed_domain_no_fork_holds(ws: pathlib.Path) -> None:
    add_fork(ws, "a", "r", 150)
    os.environ["ARENA_FORK_DOMAINS"] = "150-152, 160"
    used = set(fork._held_domains())
    assert fork._free_domain() == min({151, 152, 160} - used)


def test_free_domain_skips_denied_domains_and_ranges(ws: pathlib.Path) -> None:
    os.environ["ARENA_FORK_DOMAIN_BASE"] = "150"
    os.environ["ARENA_FORK_DOMAINS_DENY"] = "150-153,155"
    used = set(fork._held_domains())
    assert fork._free_domain() == min(set(range(154, 233)) - {155} - used)


def test_free_domain_refuses_when_deny_covers_every_allowed_domain(ws: pathlib.Path) -> None:
    os.environ["ARENA_FORK_DOMAINS"] = "200-210"
    os.environ["ARENA_FORK_DOMAINS_DENY"] = "195-215"
    with pytest.raises(CLIError, match="no free ROS domain in ARENA_FORK_DOMAINS"):
        fork._free_domain()


def test_host_scan_reports_claim_files_and_process_domains(tmp_path: pathlib.Path) -> None:
    for name in ("papers__lane-b__d141.claim", "drl__d142.claim", "notes.txt", "x__dx.claim"):
        write(tmp_path / "tmp" / "box-lanes" / name, "")

    def scan() -> str:
        return subprocess.run([sys.executable, "-c", fork._HOST_SCAN, str(tmp_path), "tmp/box-lanes", "/proc"], capture_output=True, text=True, check=True).stdout

    taken = fork._scan_holders(scan())
    domain = next(d for d in range(143, 233) if d not in taken)
    with subprocess.Popen(["sleep", "30"], env={**os.environ, "ROS_DOMAIN_ID": str(domain)}) as proc:
        environ = pathlib.Path(f"/proc/{proc.pid}/environ")
        deadline = time.monotonic() + 10.0
        while not environ.read_bytes() and time.monotonic() < deadline:
            time.sleep(0.01)
        out = scan()
        proc.kill()
    held = fork._scan_holders(out)
    assert held[141] == ["claim papers__lane-b__d141.claim"]
    assert held[142] == ["claim drl__d142.claim"]
    assert held[domain] == ["1 process"]


def test_host_scan_skips_lanes_claims_whose_launch_died(tmp_path: pathlib.Path) -> None:
    claims = tmp_path / "tmp" / "box-lanes"
    write(claims / "arena-lanes-5__d143.claim", "arena-lanes-5 training lanes, pid 5\n")
    write(claims / "arena-lanes-6__d144.claim", "arena-lanes-6 training lanes, pid 6\n")
    with open(claims / "arena-lanes-6__d144.claim", "rb") as live:
        fcntl.flock(live, fcntl.LOCK_EX)
        out = subprocess.run([sys.executable, "-c", fork._HOST_SCAN, str(tmp_path), "tmp/box-lanes", "/proc"], capture_output=True, text=True, check=True).stdout
    held = fork._scan_holders(out)
    assert 143 not in held
    assert held[144] == ["claim arena-lanes-6__d144.claim"]


def test_host_scan_without_a_claims_dir_reports_no_claims(tmp_path: pathlib.Path) -> None:
    out = subprocess.run([sys.executable, "-c", fork._HOST_SCAN, str(tmp_path), "missing", "/proc"], capture_output=True, text=True, check=True).stdout
    assert all(line.startswith(("process ", "port ")) for line in out.splitlines())


def test_scan_holders_skips_malformed_lines() -> None:
    assert fork._scan_holders("claim notes.txt\nprocess abc 2\nprocess 7\nprocess 9 3\nclaim a__b__d5.claim\n") == {9: ["3 processes"], 5: ["claim a__b__d5.claim"]}


def test_domains_lists_what_holds_each_domain_inside_a_fork_too(ws: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    add_fork(ws, "a", "r", 150)
    add_fork(ws, "b", "r", 151)
    os.environ["ARENA_FORK"] = "a"
    fork.domains([])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["DOMAIN", "HELD", "BY"]
    assert lines.index(next(line for line in lines if line.startswith("150 "))) < lines.index(next(line for line in lines if line.startswith("151 ")))
    assert "fork a" in next(line for line in lines if line.startswith("150 "))
    with pytest.raises(CLIError, match="usage: arena fork domains"):
        fork.domains(["--all"])


@pytest.mark.parametrize("entry", ["x", "70-", "90-80", "233", "20-300", "-5"])
def test_domain_ranges_reject_entries_that_are_no_domain_or_range(ws: pathlib.Path, entry: str) -> None:
    os.environ["ARENA_FORK_DOMAINS_DENY"] = f"20,{entry}"
    with pytest.raises(CLIError, match=f"ARENA_FORK_DOMAINS_DENY: '{re.escape(entry)}' is no ROS domain or range"):
        fork._free_domain()


def test_forks_lists_complete_fork_dirs_by_kind(ws: pathlib.Path) -> None:
    add_fork(ws, "kept1", "r1", 20)
    add_fork(ws, "p1", "r1", 21, kept=False)
    write(ws / "build" / ".forks" / "half" / "release", "r1\n")
    add_fork(ws, "Bad", "r1", 22)
    (releases(ws)).mkdir(parents=True)
    forks = fork._forks()
    assert list(forks) == ["kept1", "p1"]
    assert {n: (f["kind"], f["release"], f["domain"]) for n, f in forks.items()} == {"kept1": ("kept", "r1", "20"), "p1": ("pool", "r1", "21")}


def test_fork_verbs_but_new_refuse_inside_a_fork(ws: pathlib.Path) -> None:
    os.environ["ARENA_FORK"] = "p1"
    for verb in (fork.ls, fork.down, fork.exec_):
        with pytest.raises(CLIError, match="this is fork p1"):
            verb([])
    with pytest.raises(CLIError, match="fork p1 does not see"):
        fork.new([])


@pytest.mark.parametrize("name", ["Upper", "-dash", "releases", "a" * 64, "sp ace"])
def test_new_rejects_bad_fork_names(ws: pathlib.Path, name: str) -> None:
    with pytest.raises(CLIError, match="must be 1-63 lowercase"):
        fork.new([name])


def test_down_rejects_flags_and_unknown_forks(ws: pathlib.Path) -> None:
    add_fork(ws, "kept1", "r1", 20)
    with pytest.raises(CLIError, match="unexpected argument --every"):
        fork.down(["--every"])
    with pytest.raises(CLIError, match="unexpected argument --every"):
        fork.down(["--all", "--every"])
    with pytest.raises(CLIError, match="no fork nope, forks: kept1"):
        fork.down(["nope"])
    with pytest.raises(CLIError, match="--all deletes every fork, drop it to delete only kept1"):
        fork.down(["--all", "--force", "kept1"])
    for flag in ("--force", "-f"):
        with pytest.raises(CLIError, match=f"{flag} goes with --all"):
            fork.down([flag, "kept1"])
    assert list(fork._forks()) == ["kept1"]


def test_down_all_refuses_without_a_terminal(ws: pathlib.Path) -> None:
    add_fork(ws, "kept1", "r1", 20)
    code = "from arena_cli import fork; fork.down(['--all'])"
    meta = pathlib.Path(fork.__file__).parents[1]
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(meta)}, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    assert done.returncode != 0
    assert "nothing deleted, there is no terminal to ask in: 'arena fork down --all --force'" in done.stderr
    assert list(fork._forks()) == ["kept1"]


def test_only_in_counts_work_the_dev_tree_and_the_remotes_lack(ws: pathlib.Path, tmp_path: pathlib.Path) -> None:
    dev, src = ws / "src", tmp_path / "fork-src"
    shutil.copytree(dev, src)
    assert fork._only_in(str(src), str(dev)) == (0, 0)
    repo = src / "Arena"
    write(repo / "pkg" / "a.py", "a = 2\n")
    write(repo / "pkg" / "new.py", "n = 1\n")
    (repo / "pkg" / "b.py").unlink()
    assert fork._only_in(str(src), str(dev)) == (3, 0)
    write(dev / "Arena" / "pkg" / "new.py", "n = 1\n")
    assert fork._only_in(str(src), str(dev)) == (2, 0)
    git(repo, "add", "pkg")
    git(repo, "commit", "-q", "-m", "edit")
    assert fork._only_in(str(src), str(dev)) == (0, 1)
    git(repo, "update-ref", "refs/remotes/origin/jazzy", "HEAD")
    assert fork._only_in(str(src), str(dev)) == (0, 0)


def test_busy_names_everything_but_idle_shells() -> None:
    ps = f"""STAT COMMAND
Ss+  bash
S    bash --rcfile {fork._RCFILE} -i
Z    [ros2] <defunct>
Rs   ps -eo stat,args -ww
S    bash --norc -c sleep 9
Sl   /opt/venv/bin/python3 -m arena_cli build
Sl   /opt/venv/bin/python3 -c from x import main;main(16)
S    python3 /opt/arena_ws/run.py --fast
S    /usr/bin/gz sim
"""
    assert fork._busy(ps) == ["bash", "arena_cli", "python3", "run.py", "gz"]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--suite", "s", "--lanes", "3", "--x"], (3, ["--suite", "s", "--x"])),
        (["--lanes=2", "--suite", "s"], (2, ["--suite", "s"])),
        (["--suite", "s"], (None, ["--suite", "s"])),
    ],
)
def test_split_lanes_takes_the_lane_count_out(argv: list[str], expected: tuple[int | None, list[str]]) -> None:
    assert fork.split_lanes(argv) == expected


@pytest.mark.parametrize("argv", [["--lanes"], ["--lanes", "0"], ["--lanes=x"], ["--lanes", "-1"]])
def test_split_lanes_rejects_bad_counts(argv: list[str]) -> None:
    with pytest.raises(CLIError, match="--lanes takes a lane count"):
        fork.split_lanes(argv)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--suite", "s", "--viz", "--x"], (True, None, ["--suite", "s", "--x"])),
        (["--viz-port", "9000", "--viz", "--suite", "s"], (True, "9000", ["--suite", "s"])),
        (["--viz-port=9001", "--suite", "s"], (False, "9001", ["--suite", "s"])),
        (["--suite", "s"], (False, None, ["--suite", "s"])),
    ],
)
def test_split_viz_takes_the_dashboard_flags_out(argv: list[str], expected: tuple[bool, str | None, list[str]]) -> None:
    assert fork.split_viz(argv) == expected


@pytest.mark.parametrize(("argv", "match"), [(["--viz", "--viz-port"], "--viz-port needs a value"), (["--viz-port=x"], "--viz-port takes a port number")])
def test_split_viz_rejects_a_missing_or_bad_port(argv: list[str], match: str) -> None:
    with pytest.raises(CLIError, match=match):
        fork.split_viz(argv)


def test_flag_reads_both_spellings_and_needs_a_value() -> None:
    assert fork._flag(["--run-id", "r1"], "--run-id") == "r1"
    assert fork._flag(["--run-id=r2"], "--run-id") == "r2"
    assert fork._flag(["--suite", "s"], "--run-id") is None
    with pytest.raises(CLIError, match="--resume needs a value"):
        fork._flag(["--resume", "--x"], "--resume")


def test_run_shared_refuses_explicit_shared_and_a_bare_resume(ws: pathlib.Path) -> None:
    with pytest.raises(CLIError, match="--lanes sets --shared itself"):
        fork.run_shared(2, ["--shared", "tok"])
    with pytest.raises(CLIError, match="--resume needs a value"):
        fork.run_shared(2, ["--resume"])


BOX = [[(c, c + 16) for c in range(0, 8)], [(c, c + 16) for c in range(8, 16)]]


@pytest.mark.parametrize("text", ["0-3,16-19", "5", "0,2,4", "8-15,24-31"])
def test_cpu_lists_round_trip(text: str) -> None:
    assert fork._cpu_text(fork._cpu_list(text)) == text


@pytest.mark.parametrize("text", ["", "a-b", "0-", "1,,2", "0 1"])
def test_cpu_list_rejects_what_is_no_kernel_cpu_list(text: str) -> None:
    with pytest.raises(CLIError, match="no CPU list"):
        fork._cpu_list(text)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (1, ["0-31"]),
        (2, ["0-7,16-23", "8-15,24-31"]),
        (4, ["0-3,16-19", "8-11,24-27", "4-7,20-23", "12-15,28-31"]),
        (3, ["0-3,16-19", "8-15,24-31", "4-7,20-23"]),
    ],
)
def test_lane_cpusets_spread_lanes_over_the_l3_caches(n: int, expected: list[str]) -> None:
    assert fork.lane_cpusets(n, BOX) == expected


def test_lane_cpusets_deal_whole_l3_caches_while_caches_outnumber_lanes() -> None:
    caches = [[(c, c + 1)] for c in range(0, 8, 2)]
    assert fork.lane_cpusets(3, caches) == ["0-1,6-7", "2-3", "4-5"]


def test_lane_cpusets_give_every_lane_whole_cores_and_no_lane_shares_one() -> None:
    sets = [fork._cpu_list(s) for s in fork.lane_cpusets(16, BOX)]
    assert all(len(s) == 2 and s[1] == s[0] + 16 for s in sets)
    assert sorted(c for s in sets for c in s) == list(range(32))


def test_lane_cpusets_share_cores_once_lanes_outnumber_them() -> None:
    sets = fork.lane_cpusets(40, BOX)
    assert len(sets) == 40
    assert all(sets)
    assert sets[0] == sets[32] == "0,16"


def test_topology_groups_cores_by_l3_cache_with_their_siblings(tmp_path: pathlib.Path) -> None:
    for cpu in range(8):
        core, l3 = cpu % 4, "0-1,4-5" if cpu % 4 < 2 else "2-3,6-7"
        write(tmp_path / f"cpu{cpu}" / "topology" / "thread_siblings_list", f"{core},{core + 4}\n")
        write(tmp_path / f"cpu{cpu}" / "cache" / "index3" / "shared_cpu_list", f"{l3}\n")
    assert fork._topology(range(8), str(tmp_path)) == [[(0, 4), (1, 5)], [(2, 6), (3, 7)]]
    assert fork._topology([0, 1, 2], str(tmp_path)) == [[(0,), (1,)], [(2,)]]


def test_topology_of_this_machine_covers_the_affinity_once() -> None:
    groups = fork._topology()
    cpus = [c for group in groups for core in group for c in core]
    assert sorted(cpus) == sorted(os.sched_getaffinity(0))


def _usable(n: int) -> list[int]:
    usable = sorted(os.sched_getaffinity(0))
    if len(usable) < n:
        pytest.skip(f"needs {n} usable CPUs")
    return usable[:n]


@pytest.mark.parametrize("form", ["separate", "joined"])
def test_split_lane_cpus_takes_the_option_out(form: str) -> None:
    a, b = _usable(2)
    option = ["--lane-cpus", f"{a}/{b}"] if form == "separate" else [f"--lane-cpus={a}/{b}"]
    assert fork.split_lane_cpus(2, ["--suite", "s", *option]) == ([str(a), str(b)], ["--suite", "s"])
    sets, rest = fork.split_lane_cpus(2, ["--suite", "s"])
    assert rest == ["--suite", "s"]
    assert sets is not None and len(sets) == 2


def test_split_lane_cpus_reads_explicit_lists_and_off() -> None:
    a, b, c = _usable(3)
    assert fork.split_lane_cpus(2, ["--lane-cpus", f"{b},{a}/{c}"]) == ([fork._cpu_text([a, b]), str(c)], [])
    assert fork.split_lane_cpus(2, ["--lane-cpus", "off"]) == (None, [])


def test_split_lane_cpus_rejects_a_wrong_count_or_a_bad_list() -> None:
    with pytest.raises(CLIError, match="2 CPU lists for 3 lanes.*'auto'.*'off'"):
        fork.split_lane_cpus(3, ["--lane-cpus", "0-3/4-7"])
    with pytest.raises(CLIError, match="no CPU list"):
        fork.split_lane_cpus(2, ["--lane-cpus", "0-3/x"])
    with pytest.raises(CLIError, match="needs a value"):
        fork.split_lane_cpus(2, ["--lane-cpus"])
    with pytest.raises(CLIError, match="needs a value.*'auto'.*'off'"):
        fork.split_lane_cpus(2, ["--lane-cpus="])


def test_split_lane_cpus_rejects_cpus_out_of_reach_or_shared_by_lanes() -> None:
    (a,) = _usable(1)
    absent = max(os.sched_getaffinity(0)) + 1000
    with pytest.raises(CLIError, match=f"CPUs {absent} this process may not run on"):
        fork.split_lane_cpus(2, ["--lane-cpus", f"{a}/{absent}"])
    with pytest.raises(CLIError, match=f"CPUs {a} to more than one lane"):
        fork.split_lane_cpus(2, ["--lane-cpus", f"{a}/{a}"])


def test_lane_cpus_without_lanes_is_refused_before_the_runner_starts() -> None:
    with pytest.raises(CLIError, match="--lane-cpus pins the lanes of a --lanes run"):
        evaluation.benchmark(["--suite", "s", "--lane-cpus", "off"])


_HOLD_AND_WAIT = """
import sys, time
from arena_cli import fork
fork._hold_lane(sys.argv[1], "p1", "0-1")
fork._hold_lane(sys.argv[1], "p2", None)
print("held", flush=True)
time.sleep(600)
"""


def test_a_lanes_run_holds_its_forks_and_cpus_until_it_dies(tmp_path: pathlib.Path) -> None:
    write(tmp_path / "p3" / "lane", "4-5\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    child = subprocess.Popen([sys.executable, "-c", _HOLD_AND_WAIT, str(tmp_path)], stdout=subprocess.PIPE, text=True, env=env)
    try:
        assert child.stdout is not None and child.stdout.readline() == "held\n"
        assert fork._lane_holds(str(tmp_path)) == {"p1": [0, 1], "p2": []}
    finally:
        child.kill()
        child.wait()
    assert fork._lane_holds(str(tmp_path)) == {}


_START_CLIENT_AND_WAIT = """
import os, sys, time
from arena_cli import fork
client = fork._lane_client(["sleep", "600"], dict(os.environ), fork._hold_lane(sys.argv[1], "p1", "0"))
print(client.pid, flush=True)
time.sleep(600)
"""


def test_a_lane_client_keeps_its_lane_held_after_the_cli_is_killed(tmp_path: pathlib.Path) -> None:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    cli = subprocess.Popen([sys.executable, "-c", _START_CLIENT_AND_WAIT, str(tmp_path)], stdout=subprocess.PIPE, text=True, env=env)
    assert cli.stdout is not None
    client = int(cli.stdout.readline())
    try:
        cli.kill()
        cli.wait()
        assert fork._lane_holds(str(tmp_path)) == {"p1": [0]}
    finally:
        os.kill(client, signal.SIGKILL)
    deadline = time.monotonic() + 10
    while fork._lane_holds(str(tmp_path)) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert fork._lane_holds(str(tmp_path)) == {}


def test_pool_forks_skip_kept_and_busy_forks() -> None:
    forks = {"p1": {"kind": "kept"}, "p2": {"kind": "pool"}, "p3": {"kind": "pool"}}
    assert fork._pool_forks(3, forks, {"p3"}) == ["p2", "p4", "p5"]


def test_auto_lane_cpus_avoid_the_cpus_other_lanes_runs_hold() -> None:
    usable = sorted(os.sched_getaffinity(0))
    if len(usable) < 2:
        pytest.skip("needs two usable CPUs")
    assert fork.split_lane_cpus(1, ["--suite", "s"], usable[:-1]) == ([str(usable[-1])], ["--suite", "s"])
    with pytest.raises(CLIError, match="held by other --lanes runs"):
        fork.split_lane_cpus(1, [], usable)


def test_lane_command_runs_the_lane_on_its_cpus_and_prints_the_affinity() -> None:
    cpu = min(os.sched_getaffinity(0))
    argv = [sys.executable, "-c", "import os; print(sorted(os.sched_getaffinity(0)))"]
    out = subprocess.run(["bash", "-c", 'eval "$1"', "bash", fork.lane_command(argv, str(cpu))], capture_output=True, text=True, check=True).stdout.splitlines()
    assert re.fullmatch(rf"lanes: pid \d+'s current affinity list: {cpu}", out[0])
    assert out[1] == f"[{cpu}]"


def test_lane_command_runs_an_exported_shell_function_on_its_cpus() -> None:
    cpu = min(os.sched_getaffinity(0))
    shell = 'lane_probe() { "$LANE_PY" -c "import os, sys; print(sorted(os.sched_getaffinity(0)), sys.argv[1:])" "$@"; }; export -f lane_probe; bash -c \'eval "$1"\' bash "$1"'
    run = subprocess.run(["bash", "-c", shell, "bash", fork.lane_command(["lane_probe", "a b"], str(cpu))], capture_output=True, text=True, env={**os.environ, "LANE_PY": sys.executable})
    assert run.returncode == 0, run.stderr
    out = run.stdout.splitlines()
    assert re.fullmatch(rf"lanes: pid \d+'s current affinity list: {cpu}", out[0])
    assert out[1] == f"[{cpu}] ['a b']"


def test_lane_command_without_cpus_runs_argv_as_is() -> None:
    assert fork.lane_command(["arena", "evaluation", "benchmark", "--suite", "a b"], None) == "arena evaluation benchmark --suite 'a b'"


def test_missing_weights_names_the_absent_files_of_each_checked_out_planner(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("arena_planners.weights")
    monkeypatch.setenv("ARENA_WEIGHTS_CACHE", str(tmp_path / "cache"))
    planners = tmp_path / "src" / "Arena" / "arena_planners" / "planners"
    blob = b"weights\n"
    manifest = f"files:\n  - url: https://example.org/w.bin\n    dest: model/w.bin\n    sha256: {hashlib.sha256(blob).hexdigest()}\n"
    for name, text in (("held", manifest), ("lacking", manifest), ("broken", "weights: []\n")):
        write(planners / name / "planner.py", "")
        write(planners / name / "weights.yaml", text)
    write(planners / "classical" / "planner.py", "")
    (planners / "held" / "model").mkdir()
    (planners / "held" / "model" / "w.bin").write_bytes(blob)
    assert fork._missing_weights(str(tmp_path)) == {"broken": ["weights.yaml"], "lacking": ["model/w.bin"]}
