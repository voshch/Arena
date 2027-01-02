"""arena update behind a force-push: the branch follows when every commit it gives up was published, and stays when one may be the user's own."""

import os
import subprocess
from pathlib import Path

import pytest

from arena_cli.pull import attach_branch, pull_checkout

ENV = {
    **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], env=ENV, capture_output=True, text=True, check=True).stdout.strip()


def commit(repo: Path, name: str, text: str, *flags: str) -> str:
    (repo / name).write_text(text)
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", f"{name} {text}", *flags)
    return git(repo, "rev-parse", "HEAD")


def backups(repo: Path) -> list[str]:
    return git(repo, "for-each-ref", "--format=%(objectname)", "refs/backup").split()


def state(repo: Path) -> tuple[str, ...]:
    return git(repo, "rev-parse", "HEAD"), git(repo, "branch", "--show-current"), git(repo, "status", "--porcelain"), git(repo, "diff"), git(repo, "diff", "--cached")


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    repo = tmp_path / "remote"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "jazzy")
    for name in ("base", "kept", "gone"):
        commit(repo, name, "1")
    return repo


@pytest.fixture
def work(tmp_path: Path, remote: Path) -> Path:
    git(tmp_path, "clone", "-q", str(remote), "work")
    return tmp_path / "work"


def rewrite(remote: Path) -> str:
    """Drop the last published commit and put two others in its place."""
    git(remote, "reset", "-q", "--hard", "HEAD~1")
    commit(remote, "new", "1")
    return commit(remote, "new", "2")


def test_a_rewritten_upstream_is_followed_and_the_old_tip_can_be_had_back(remote: Path, work: Path, capfd: pytest.CaptureFixture[str]) -> None:
    old, new = git(work, "rev-parse", "HEAD"), rewrite(remote)
    assert pull_checkout(str(work), ENV)
    assert state(work)[:3] == (new, "jazzy", "")
    assert git(work, "rev-parse", "--abbrev-ref", "@{u}") == "origin/jazzy"
    assert backups(work) == [old]
    told = capfd.readouterr().out
    assert old[:9] in told and new[:9] in told and "1 commits went away" in told
    back = told.strip().splitlines()[-1].split()
    subprocess.run(back, env=ENV, check=True, capture_output=True)
    assert state(work)[:2] == (old, "jazzy")


def test_an_upstream_cut_back_to_an_older_commit_is_followed(remote: Path, work: Path) -> None:
    old = git(work, "rev-parse", "HEAD")
    git(remote, "reset", "-q", "--hard", "HEAD~2")
    assert pull_checkout(str(work), ENV)
    assert state(work)[0] == git(remote, "rev-parse", "HEAD")
    assert backups(work) == [old]


def test_a_second_force_push_on_one_day_keeps_both_old_tips(remote: Path, work: Path) -> None:
    first = git(work, "rev-parse", "HEAD")
    second = rewrite(remote)
    assert pull_checkout(str(work), ENV)
    git(remote, "commit", "-q", "--amend", "-m", "again")
    assert pull_checkout(str(work), ENV)
    assert sorted(backups(work)) == sorted([first, second])


def test_a_commit_of_ones_own_on_top_stops_it(remote: Path, work: Path, capfd: pytest.CaptureFixture[str]) -> None:
    mine = commit(work, "mine", "1")
    rewrite(remote)
    before = state(work)
    assert not pull_checkout(str(work), ENV)
    assert state(work) == before and backups(work) == []
    told = capfd.readouterr().err
    assert "origin/jazzy was rewritten" in told and git(work, "log", "-1", "--format=%h %s", mine) in told and "gone 1" not in told


def test_an_amended_commit_stops_it(remote: Path, work: Path) -> None:
    commit(work, "gone", "amended", "--amend")
    rewrite(remote)
    before = state(work)
    assert not pull_checkout(str(work), ENV)
    assert state(work) == before and backups(work) == []


def test_uncommitted_edits_beside_the_rewrite_move_along(remote: Path, work: Path) -> None:
    (work / "base").write_text("staged")
    git(work, "add", "base")
    (work / "base").write_text("edited")
    (work / "untracked").write_text("mine")
    new, before = rewrite(remote), state(work)
    assert pull_checkout(str(work), ENV)
    assert state(work) == (new, *before[1:])
    assert (work / "untracked").read_text() == "mine"


def test_a_file_touched_without_a_change_is_not_in_the_way(remote: Path, work: Path) -> None:
    new = rewrite(remote)
    os.utime(work / "gone", (1, 1))
    assert pull_checkout(str(work), ENV)
    assert state(work)[0] == new


@pytest.mark.parametrize("name", ["gone", "new"])
def test_an_uncommitted_edit_in_the_way_stops_it(remote: Path, work: Path, capfd: pytest.CaptureFixture[str], name: str) -> None:
    (work / name).write_text("mine")
    rewrite(remote)
    before = state(work)
    assert not pull_checkout(str(work), ENV)
    assert state(work) == before and backups(work) == []
    assert (work / name).read_text() == "mine"
    assert "uncommitted edits are in the way" in capfd.readouterr().err


def test_without_a_record_of_the_old_tip_it_stops(remote: Path, work: Path, capfd: pytest.CaptureFixture[str]) -> None:
    rewrite(remote)
    git(work, "fetch", "-q")
    git(work, "reflog", "expire", "--expire=all", "refs/remotes/origin/jazzy")
    before = state(work)
    assert not pull_checkout(str(work), ENV)
    assert state(work) == before and backups(work) == []
    assert "never seen on origin/jazzy" in capfd.readouterr().err


def test_the_recorded_pull_proves_it_when_the_reflog_has_expired(remote: Path, work: Path) -> None:
    assert pull_checkout(str(work), ENV)
    new = rewrite(remote)
    git(work, "fetch", "-q")
    git(work, "reflog", "expire", "--expire=all", "refs/remotes/origin/jazzy")
    assert pull_checkout(str(work), ENV)
    assert state(work)[0] == new


def test_unpublished_commits_ahead_of_an_upstream_that_only_moved_on_stay(remote: Path, work: Path) -> None:
    mine = commit(work, "mine", "1")
    assert pull_checkout(str(work), ENV)
    commit(remote, "new", "1")
    assert not pull_checkout(str(work), ENV)
    assert state(work)[0] == mine and backups(work) == []


def test_a_normal_pull_makes_no_backup(remote: Path, work: Path) -> None:
    new = commit(remote, "new", "1")
    assert pull_checkout(str(work), ENV)
    assert state(work)[0] == new and backups(work) == []


def test_a_submodule_branch_follows_its_rewritten_remote_onto_the_pin(remote: Path, work: Path) -> None:
    old, pin = git(work, "rev-parse", "HEAD"), rewrite(remote)
    git(work, "fetch", "-q")
    git(work, "switch", "-q", "--detach", pin)
    note, ok = attach_branch(str(work), "jazzy", ENV)
    assert ok and "origin/jazzy was rewritten" in note
    assert state(work)[:2] == (pin, "jazzy") and backups(work) == [old]


def test_a_submodule_branch_with_a_commit_of_ones_own_stays_beside_the_pin(remote: Path, work: Path) -> None:
    mine = commit(work, "mine", "1")
    pin = rewrite(remote)
    git(work, "fetch", "-q")
    git(work, "switch", "-q", "--detach", pin)
    note, ok = attach_branch(str(work), "jazzy", ENV)
    assert ok and "1 unpushed" in note
    assert state(work)[:2] == (pin, "") and git(work, "rev-parse", "jazzy") == mine and backups(work) == []


def test_a_shallow_submodule_is_moved_and_saved_without_claiming_a_rewrite(tmp_path: Path, remote: Path) -> None:
    git(tmp_path, "clone", "-q", "--depth=1", f"file://{remote}", "shallow")
    shallow = tmp_path / "shallow"
    old, pin = git(shallow, "rev-parse", "HEAD"), rewrite(remote)
    git(shallow, "fetch", "-q", "--depth=1")
    git(shallow, "switch", "-q", "--detach", pin)
    note, ok = attach_branch(str(shallow), "jazzy", ENV)
    assert ok and "may only have moved on" in note
    assert state(shallow)[:2] == (pin, "jazzy") and backups(shallow) == [old]


def test_a_shallow_submodule_with_a_commit_of_ones_own_stays(tmp_path: Path, remote: Path) -> None:
    git(tmp_path, "clone", "-q", "--depth=1", f"file://{remote}", "shallow")
    shallow = tmp_path / "shallow"
    mine, pin = commit(shallow, "mine", "1"), rewrite(remote)
    git(shallow, "fetch", "-q", "--depth=1")
    git(shallow, "switch", "-q", "--detach", pin)
    _, ok = attach_branch(str(shallow), "jazzy", ENV)
    assert ok and git(shallow, "rev-parse", "jazzy") == mine and backups(shallow) == []
