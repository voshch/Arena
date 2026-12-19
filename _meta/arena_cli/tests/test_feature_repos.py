"""Tests for pulling a feature's repos with vcs against real git repos."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from arena_cli.common import _reg_pull

GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def _vcs_fast_forwards() -> bool:
    if shutil.which("vcs") is None:
        return False
    usage = subprocess.run(["vcs", "import", "--help"], capture_output=True, text=True, check=False).stdout
    return "--ff" in usage and "--add-existing" in usage


pytestmark = pytest.mark.skipif(not _vcs_fast_forwards(), reason="vcs import has no --ff and --add-existing")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def commit(repo: Path, name: str) -> str:
    (repo / name).write_text(name)
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", name)
    return git(repo, "rev-parse", "HEAD")


class Workspace:
    """An upstream repo and the workspace whose demo feature pulls it."""

    def __init__(self, root: Path) -> None:
        self.upstream = root / "upstream"
        self.upstream.mkdir()
        git(self.upstream, "init", "-q", "-b", "jazzy")
        for name in ("one", "two"):
            commit(self.upstream, name)
        self.url = f"file://{self.upstream}"
        self.repos = root / "ws/src/Arena/_meta/repos/demo.repos"
        self.repos.parent.mkdir(parents=True)
        self.clone = root / "ws/src/demo/plugin"

    def pin(self, version: str) -> None:
        self.repos.write_text(f"repositories:\n  demo/plugin:\n    type: git\n    url: {self.url}\n    version: {version}\n")

    def add_clone(self, *flags: str) -> None:
        self.clone.parent.mkdir()
        subprocess.run(["git", "clone", "-q", *flags, self.url, str(self.clone)], check=True)

    def head(self) -> str:
        return git(self.clone, "rev-parse", "HEAD")


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    for name, value in GIT_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ARENA_WS_DIR", str(tmp_path / "ws"))
    monkeypatch.setenv("ARENA_DIR", str(tmp_path / "ws/src/Arena"))
    workspace = Workspace(tmp_path)
    workspace.pin("jazzy")
    return workspace


def test_first_clone_is_shallow_and_follows_the_moved_branch(ws):
    assert _reg_pull("demo") == 0
    assert git(ws.clone, "rev-list", "--count", "HEAD") == "1"
    commit(ws.upstream, "three")
    tip = commit(ws.upstream, "four")
    assert _reg_pull("demo") == 0
    assert ws.head() == tip


def test_full_clone_follows_the_moved_branch_and_keeps_its_history(ws):
    ws.add_clone()
    commit(ws.upstream, "three")
    tip = commit(ws.upstream, "four")
    assert _reg_pull("demo") == 0
    assert ws.head() == tip
    assert git(ws.clone, "rev-list", "--count", "HEAD") == "4"


def test_single_branch_clone_follows_a_pin_to_another_branch(ws):
    ws.add_clone("--depth", "1", "-b", "jazzy")
    git(ws.upstream, "switch", "-q", "-c", "speedup")
    commit(ws.upstream, "three")
    git(ws.upstream, "branch", "-D", "jazzy")
    ws.pin("speedup")
    assert _reg_pull("demo") == 0
    tip = commit(ws.upstream, "four")
    assert _reg_pull("demo") == 0
    assert (ws.head(), git(ws.clone, "branch", "--show-current")) == (tip, "speedup")


def test_clone_pinned_to_a_commit_moves_to_the_new_pin(ws):
    ws.pin(git(ws.upstream, "rev-parse", "HEAD"))
    _reg_pull("demo")
    tip = commit(ws.upstream, "three")
    ws.pin(tip)
    _reg_pull("demo")
    assert ws.head() == tip


@pytest.mark.parametrize("flags", [("--depth", "1", "-b", "jazzy"), ()], ids=["shallow", "full"])
def test_local_commits_and_edits_survive_a_moved_branch(ws, flags):
    ws.add_clone(*flags)
    local = commit(ws.clone, "local")
    (ws.clone / "two").write_text("edited")
    commit(ws.upstream, "three")
    assert _reg_pull("demo") != 0
    assert ws.head() == local
    assert (ws.clone / "two").read_text() == "edited"


def test_local_edits_ride_along_with_the_moved_branch(ws):
    ws.add_clone("--depth", "1", "-b", "jazzy")
    (ws.clone / "two").write_text("edited")
    tip = commit(ws.upstream, "three")
    assert _reg_pull("demo") == 0
    assert ws.head() == tip
    assert (ws.clone / "two").read_text() == "edited"
