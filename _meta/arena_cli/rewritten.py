"""Following an upstream branch whose history was rewritten, as long as no commit can be the user's own."""

import datetime
import subprocess
from collections.abc import Callable

LISTED = 5

Git = Callable[..., subprocess.CompletedProcess[str]]


def git_in(repo: str, env: dict[str, str]) -> Git:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", repo, *args], env=env, capture_output=True, text=True, check=False)

    return git


def _pulled(branch: str) -> str:
    return f"refs/arena/pulled/{branch}"


def record(git: Git, branch: str, tracking: str) -> None:
    """Keep the tip `tracking` has now as published, for when its reflog has expired."""
    git("update-ref", _pulled(branch), tracking)


def published(git: Git, branch: str, tracking: str) -> list[str]:
    """Every tip `tracking` is known to have had, by its reflog and the last recorded pull, that is still in the repo."""
    tips = git("reflog", "show", "--format=%H", tracking, "--").stdout.split()
    if tips:
        tips += git("rev-parse", "-q", "--verify", f"{tracking}@{{{len(tips)}}}").stdout.split()
    tips += git("rev-parse", "-q", "--verify", _pulled(branch)).stdout.split()
    return [tip for tip in dict.fromkeys(tips) if git("cat-file", "-e", f"{tip}^{{commit}}").returncode == 0]


def dropped(git: Git, branch: str, tracking: str, target: str, *kept: str) -> tuple[list[str], list[str]]:
    """The commits of `branch` that `target` and the `kept` refs lack, and those of them never seen on `tracking`."""
    local = f"refs/heads/{branch}"
    lost = git("rev-list", local, "--not", target, *kept).stdout.split()
    own = git("rev-list", local, "--not", target, *kept, *published(git, branch, tracking)).stdout.split() if lost else []
    return lost, own


def names(git: Git, commits: list[str]) -> str:
    """One line per commit, at most LISTED."""
    lines = [f"    {git('log', '-1', '--format=%h %s', commit).stdout.strip()}" for commit in commits[:LISTED]]
    return "\n".join([*lines, *([f"    and {len(commits) - LISTED} more"] if len(commits) > LISTED else [])])


def _save(git: Git, branch: str, tip: str) -> str:
    """A new backup ref at `tip`, empty when it could not be made."""
    name = f"refs/backup/force-push-{branch.replace('/', '-')}-{datetime.date.today().isoformat()}"
    for ref in (name, *(f"{name}-{count}" for count in range(2, 100))):
        if git("rev-parse", "-q", "--verify", ref).stdout.strip() == tip or git("update-ref", ref, tip, "0" * 40).returncode == 0:
            return ref
    return ""


def follow(git: Git, repo: str, branch: str, tracking: str, target: str, lost: int) -> tuple[str, bool]:
    """Save the tip of `branch`, which is checked out or stands beside a detached `target`, and move it to `target` with every uncommitted edit, or change nothing when an edit is in the way."""
    short = tracking.removeprefix("refs/remotes/")
    old = git("rev-parse", f"refs/heads/{branch}").stdout.strip()
    new = git("rev-parse", f"{target}^{{commit}}").stdout.strip()
    git("update-index", "-q", "--refresh")
    blocked = git("read-tree", "-n", "-m", "-u", "HEAD", new)
    if blocked.returncode:
        return f"{short} was rewritten, but uncommitted edits are in the way, nothing was changed. Commit or move them and run it again:\n{blocked.stderr.strip()}", False
    saved = _save(git, branch, old)
    if not saved:
        return f"{short} was rewritten, but the old {branch} could not be saved, nothing was changed", False
    moved = git("switch", "--no-recurse-submodules", "-C", branch, new)
    if moved.returncode:
        return f"{short} was rewritten, but {branch} could not be moved, it still stands at {old[:9]}: {moved.stderr.strip()}", False
    cut = ", its history is cut off here, so it may only have moved on" if git("rev-parse", "--is-shallow-repository").stdout.strip() == "true" else ""
    return f"{short} was rewritten{cut}: moved {branch} from {old[:9]} to {new[:9]}, {lost} commits went away, none of them yours. Saved as {saved}, back with\n    git -C {repo} switch -C {branch} {saved}", True
