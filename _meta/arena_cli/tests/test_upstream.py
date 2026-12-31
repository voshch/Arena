"""What `source arena` knows about updates, and its fetch in the background, on real repositories."""

import fcntl
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest
from arena_cli import upstream

HEADS = "refs/heads/jazzy"


def _git(root: Path, *args: str) -> str:
    identity = {f"GIT_{who}_{what}": "t" for who in ("AUTHOR", "COMMITTER") for what in ("NAME", "EMAIL")}
    return subprocess.run(["git", "-C", str(root), *args], env={**os.environ, **identity}, capture_output=True, text=True, check=True).stdout.strip()


def _commit(root: Path) -> str:
    _git(root, "commit", "-q", "--allow-empty", "-m", "x")
    return _git(root, "rev-parse", "HEAD")


def _wait(root: Path) -> None:
    """Until no fetch of root is under way."""
    with open(root / ".git" / upstream.LOCK, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)


def _due(root: Path) -> None:
    os.utime(root / ".git" / upstream.LOCK, (1, 1))


@pytest.fixture
def repos(tmp_path: Path) -> tuple[Path, Path]:
    source, work = tmp_path / "source", tmp_path / "work"
    source.mkdir()
    _git(source, "init", "-q", "-b", "jazzy")
    _commit(source)
    _git(tmp_path, "clone", "-q", str(source), str(work))
    return source, work


def test_a_new_upstream_commit_is_available_after_the_background_fetch(repos: tuple[Path, Path]) -> None:
    source, work = repos
    assert upstream.available(str(work), "jazzy") == (False, "origin", HEADS)
    _commit(source)
    _git(source, "tag", "v9")
    _git(source, "branch", "more")
    head = _git(work, "rev-parse", "HEAD")
    upstream.refresh(str(work), "origin", HEADS)
    _wait(work)
    assert upstream.available(str(work), "jazzy")[0]
    assert _git(work, "rev-parse", "HEAD") == head
    assert _git(work, "tag") == ""
    assert "more" not in _git(work, "for-each-ref", "refs/remotes")
    assert not (work / ".git" / "FETCH_HEAD").exists()


def test_a_second_fetch_waits_for_its_interval(repos: tuple[Path, Path]) -> None:
    source, work = repos
    upstream.refresh(str(work), "origin", HEADS)
    _wait(work)
    tip = _commit(source)
    upstream.refresh(str(work), "origin", HEADS)
    _wait(work)
    assert _git(work, "rev-parse", "origin/jazzy") != tip
    _due(work)
    upstream.refresh(str(work), "origin", HEADS)
    _wait(work)
    assert _git(work, "rev-parse", "origin/jazzy") == tip


def test_only_commits_of_the_upstream_count(repos: tuple[Path, Path]) -> None:
    _, work = repos
    _commit(work)
    assert not upstream.available(str(work), "jazzy")[0]
    _git(work, "switch", "-q", "-c", "local")
    assert upstream.available(str(work), "local") == (False, "", "")


def test_a_silent_server_holds_up_nobody_and_leaves_no_lock(repos: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    _, work = repos
    monkeypatch.setattr(upstream, "LIMIT_S", 1)
    with socket.create_server(("127.0.0.1", 0)) as server:
        _git(work, "remote", "set-url", "origin", f"http://127.0.0.1:{server.getsockname()[1]}/x.git")
        start = time.monotonic()
        upstream.refresh(str(work), "origin", HEADS)
        assert time.monotonic() - start < 0.8
        with upstream.fetching(str(work)):
            assert time.monotonic() - start > 0.8
    assert not list((work / ".git").rglob("*.lock"))


def test_no_repository_is_no_update(tmp_path: Path) -> None:
    assert upstream.available(str(tmp_path), "jazzy") == (False, "", "")
    upstream.refresh(str(tmp_path), "origin", HEADS)
