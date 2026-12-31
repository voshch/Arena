"""What the last fetch knows about the checkout's upstream, and the quiet fetch that keeps it fresh."""

import contextlib
import fcntl
import os
import subprocess
import time
from collections.abc import Iterator

LOCK = "arena-fetch"
EVERY_S = 4 * 3600
LIMIT_S = 60


def _git(root: str, *args: str) -> str:
    done = subprocess.run(["git", "-C", root, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    return done.stdout.rstrip("\n") if done.returncode == 0 else ""


def _lock(root: str) -> int:
    common = _git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if not common:
        raise FileNotFoundError(root)
    return os.open(os.path.join(common, LOCK), os.O_RDWR | os.O_CREAT, 0o666)


@contextlib.contextmanager
def fetching(root: str) -> Iterator[None]:
    """Keep the quiet fetch of root out, after the one under way."""
    try:
        fd = _lock(root)
    except OSError:
        yield
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
        os.utime(fd)
    finally:
        os.close(fd)


def available(root: str, branch: str) -> tuple[bool, str, str]:
    """Whether the upstream of branch has commits the branch lacks, with the remote and the ref it is fetched from."""
    known = _git(root, "for-each-ref", "--format=%(upstream:track)%09%(upstream:remotename)%09%(upstream:remoteref)", f"refs/heads/{branch}")
    track, _, source = known.partition("\t")
    remote, _, ref = source.partition("\t")
    return "behind" in track, remote, ref


def refresh(root: str, remote: str, ref: str) -> None:
    """Fetch one branch of a remote into its remote-tracking ref, detached, silent and at most every EVERY_S."""
    if remote in ("", ".") or not ref.startswith("refs/heads/"):
        return
    try:
        fd = _lock(root)
    except OSError:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen = os.fstat(fd)
        if seen.st_size and time.time() - seen.st_mtime < EVERY_S:
            return
        os.pwrite(fd, b"\n", 0)
        os.utime(fd)
        ssh = os.environ.get("GIT_SSH_COMMAND") or _git(root, "config", "core.sshCommand") or "ssh"
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "false", "SSH_ASKPASS": "false", "SSH_ASKPASS_REQUIRE": "never", "GIT_SSH_COMMAND": f"{ssh} -o BatchMode=yes -o ConnectTimeout=10"}
        settings = [arg for pair in ("credential.helper=", "gc.auto=0", "maintenance.auto=false") for arg in ("-c", pair)]
        flags = ["--quiet", "--no-tags", "--no-prune", "--no-recurse-submodules", "--no-write-fetch-head", "--refmap="]
        tracking = f"+{ref}:refs/remotes/{remote}/{ref.removeprefix('refs/heads/')}"
        command = ["timeout", str(LIMIT_S), "git", "-C", root, *settings, "fetch", *flags, remote, tracking]
        subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, pass_fds=(fd,))
    except OSError:
        return
    finally:
        os.close(fd)
