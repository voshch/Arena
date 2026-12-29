"""A temporary folder per launch, deleted by a later launch once no process holds it."""

import contextlib
import fcntl
import os
import shutil
import subprocess
import tempfile

PREFIX = "arena-launch-"
LOCK = ".lock"


def _free(folder: str) -> bool:
    """Whether folder is of a launch that is gone."""
    try:
        with open(os.path.join(folder, LOCK)) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _sweep(root: str) -> None:
    """Delete the folders of launches that are gone, those with files of the Isaac container's root through sudo."""
    for entry in os.scandir(root):
        if not entry.name.startswith(PREFIX) or not entry.is_dir(follow_symlinks=False) or not _free(entry.path):
            continue
        shutil.rmtree(entry.path, ignore_errors=True)
        if os.path.isdir(entry.path) and shutil.which("sudo"):
            subprocess.run(["sudo", "-n", "rm", "-rf", "--", entry.path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def own() -> int:
    """Point TMPDIR at a new folder, or keep the one of the launch this process belongs to, and return the descriptor that holds it, which survives exec."""
    root = tempfile.gettempdir()
    if os.path.basename(root).startswith(PREFIX):
        return _hold(root)
    with open(os.path.join(root, f".{PREFIX}{os.getuid()}"), "a") as sweeping:
        fcntl.flock(sweeping, fcntl.LOCK_EX)
        with contextlib.suppress(OSError):
            _sweep(root)
        folder = tempfile.mkdtemp(prefix=PREFIX, dir=root)
        fd = _hold(folder)
    os.environ["TMPDIR"] = folder
    tempfile.tempdir = None
    return fd


def _hold(folder: str) -> int:
    fd = os.open(os.path.join(folder, LOCK), os.O_RDONLY | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_SH)
    os.set_inheritable(fd, True)
    return fd
