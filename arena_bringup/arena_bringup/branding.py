"""Arena's name and version."""

import os

NAME = "Arena"


def head() -> tuple[str, str]:
    """Branch and short commit of the checked out Arena, read from its git files, without a branch when it is detached."""
    git = os.path.join(os.environ.get("ARENA_DIR", ""), ".git")
    try:
        if os.path.isfile(git):
            with open(git) as f:
                git = f.read().partition(":")[2].strip()
        with open(os.path.join(git, "HEAD")) as f:
            at = f.read().strip()
        if not at.startswith("ref: "):
            return "", at[:9]
        ref = at.removeprefix("ref: ")
        branch = ref.removeprefix("refs/heads/")
        shared = git
        if os.path.exists(os.path.join(git, "commondir")):
            with open(os.path.join(git, "commondir")) as f:
                shared = os.path.join(git, f.read().strip())
        if os.path.exists(os.path.join(shared, ref)):
            with open(os.path.join(shared, ref)) as f:
                return branch, f.read()[:9]
        with open(os.path.join(shared, "packed-refs")) as f:
            return branch, next((row[:9] for row in f if row.rstrip().endswith(f" {ref}")), "")
    except OSError:
        return "", ""


def version() -> str:
    """Branch and short commit in one word group."""
    return " ".join(part for part in head() if part)
