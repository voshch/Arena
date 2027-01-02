"""Shared plumbing for arena CLI modules."""

import contextlib
import dataclasses
import fcntl
import os
import sys
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from arena_cli.complete import Spec


class CLIError(Exception):
    """User-facing CLI failure, printed as `Error: <message>`."""


@dataclasses.dataclass
class Verb:
    """One CLI verb. `run` receives the raw argv after the verb name and returns an exit code (None means 0).

    `passthrough` verbs forward unknown tokens verbatim, so -h/--help only
    triggers help when it appears before the first non-option token.
    """

    name: str
    run: Callable[[list[str]], int | None]
    short: str
    help: str
    hidden: bool = False
    passthrough: bool = False
    complete: "Spec | None" = None
    title: str = ""
    subtitles: dict[str, str] = dataclasses.field(default_factory=dict)


def make_verb(
    name: str,
    run: Callable[[list[str]], int | None],
    *,
    hidden: bool = False,
    passthrough: bool = False,
    help_text: str | None = None,
    complete: "Spec | None" = None,
    title: str = "",
    subtitles: dict[str, str] | None = None,
) -> Verb:
    text = (help_text if help_text is not None else run.__doc__) or ""
    text = "\n".join(line.strip() for line in text.replace("\b", "").strip().splitlines())
    short = text.splitlines()[0] if text else ""
    return Verb(name, run, short, text, hidden, passthrough, complete, title, subtitles or {})


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise CLIError(f"${name} is not set, run 'source arena' from the workspace first")
    return value


def _env_file() -> str:
    """The workspace .env, bind-mounted into the container as a single file."""
    return os.environ.get("ARENA_ENV_FILE") or os.path.join(_env("ARENA_WS_DIR"), ".env")


def _env_set(key: str, value: str) -> None:
    """Rewrite key in the workspace .env, truncating in place."""
    path = _env_file()
    kept = ""
    if os.path.exists(path):
        with open(path) as f:
            kept = "".join(line for line in f if not line.lstrip().startswith(f"{key}="))
    if kept and not kept.endswith("\n"):
        kept += "\n"
    with open(path, "w") as f:
        f.write(f"{kept}{key}={value}\n")


def _host_path(path: str) -> str:
    """Rewrite a container path to the host path the user knows it by."""
    ws, host = os.environ.get("ARENA_WS_DIR", ""), os.environ.get("HOST_ARENA_WS_DIR", "")
    return host + path[len(ws) :] if ws and host and path.startswith(ws) else path


def _row(label: str, text: str) -> None:
    print(f"{label + ':':<11}{text}")


def _exec(*argv: str) -> NoReturn:
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.execvp(argv[0], list(argv))
    except OSError as e:
        raise CLIError(f"{argv[0]}: {e}") from e


def _exec_launch(*argv: str) -> NoReturn:
    """_exec with a temporary folder of its own, held until the launch ends."""
    from arena_cli import launch_tmp

    launch_tmp.own()
    _exec(*argv)


def _git_ssh_command() -> str:
    """ssh that fails fast on unreachable hosts and never blocks on a prompt."""
    opts = "-o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new"
    if not sys.stdin.isatty():
        opts += " -o BatchMode=yes"
    return f"ssh {opts}"


def _run(*argv: str) -> int:
    import subprocess

    return subprocess.run(list(argv), check=False).returncode


def _cli(*argv: str, env: dict[str, str] | None = None) -> int:
    """Re-run an arena verb in a subprocess."""
    import subprocess

    return subprocess.run(
        [sys.executable, "-m", "arena_cli", *argv],
        cwd=_env("ARENA_WS_DIR"),
        env=env,
        check=False,
    ).returncode


def _resourced(cmd: str) -> int:
    """Run a shell command in a freshly re-sourced arena environment."""
    import shlex
    import subprocess

    src = _env("SOURCE_FILE")
    return subprocess.run(
        [os.environ.get("SHELL", "/bin/bash"), "-c", f"source {shlex.quote(src)} > /dev/null 2>&1 && {cmd}"],
        cwd=_env("ARENA_WS_DIR"),
        check=False,
    ).returncode


# installed-features registry, backed by the $INSTALLED file, and beside it $INSTALLED.unfinished with the features an install or uninstall is at work on


BUILTIN_FEATURES = ("planners", "robots")
UNBUILT = 3  # exit code of arena build, a feature update and arena update when only packages did not build


def _reg_file(suffix: str = "") -> list[str]:
    try:
        with open(_env("INSTALLED") + suffix) as f:
            return [line.strip() for line in f if line.strip()]
    except OSError:
        return []


def _reg_list() -> list[str]:
    return [*BUILTIN_FEATURES, *(n for n in _reg_file() if n not in BUILTIN_FEATURES)]


def _reg_has(name: str) -> bool:
    return name in _reg_list()


def _reg_require(name: str) -> None:
    if not _reg_has(name):
        raise CLIError(f"{name} is not installed, run 'arena feature {name} install' first")


def _reg_add(name: str) -> None:
    if not _reg_has(name):
        with open(_env("INSTALLED"), "a") as f:
            f.write(name + "\n")


def _reg_remove(name: str) -> None:
    _reg_drop(name)
    _reg_finish(name)


def _reg_drop(name: str, suffix: str = "") -> None:
    kept = [n for n in _reg_file(suffix) if n != name]
    with open(_env("INSTALLED") + suffix, "w") as f:
        f.writelines(n + "\n" for n in kept)


_UNFINISHED = ".unfinished"


@contextlib.contextmanager
def _reg_lock(name: str) -> Iterator[None]:
    """Hold the feature while it is installed, updated or uninstalled, refused while another process holds it."""
    with open(f"{_env('INSTALLED')}.{name}.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CLIError(f"another terminal is installing, updating or uninstalling {name}, try again once it is done") from None
        yield


def _reg_begin(name: str) -> None:
    """Mark the feature unfinished until _reg_finish or _reg_remove."""
    if name not in _reg_file(_UNFINISHED):
        with open(_env("INSTALLED") + _UNFINISHED, "a") as f:
            f.write(name + "\n")


def _reg_finish(name: str) -> None:
    if name in _reg_file(_UNFINISHED):
        _reg_drop(name, _UNFINISHED)


def _reg_done(name: str) -> bool:
    """Whether the feature is registered and no install or uninstall of it stopped half way."""
    return _reg_has(name) and name not in _reg_file(_UNFINISHED)


def _follows_branch(clone: str, repo: dict[str, str], env: dict[str, str]) -> bool:
    """Whether an existing clone is pinned to a branch, which a single-branch clone then fetches."""
    import subprocess

    def git(*args: str) -> list[str]:
        return subprocess.run(["git", "-C", clone, *args], env=env, stdout=subprocess.PIPE, text=True, check=False).stdout.splitlines()

    if not os.path.exists(os.path.join(clone, ".git")):
        return False
    branch = repo["version"].partition("@")[0]
    if not git("ls-remote", repo["url"], f"refs/heads/{branch}"):
        return False
    for remote in git("remote"):
        if git("config", "--get", f"remote.{remote}.url") != [repo["url"]]:
            continue
        sources = {spec.lstrip("+").partition(":")[0] for spec in git("config", "--get-all", f"remote.{remote}.fetch")}
        if not sources & {"refs/heads/*", f"refs/heads/{branch}"}:
            git("remote", "set-branches", remote, branch)
    return True


def _reg_pull(name: str) -> int:
    import subprocess

    import yaml

    repos = os.path.join(_env("ARENA_DIR"), "_meta", "repos", f"{name}.repos")
    if not os.path.isfile(repos):
        return 0
    with open(repos) as f:
        listed = (yaml.safe_load(f) or {}).get("repositories") or {}
    src = os.path.join(_env("ARENA_WS_DIR"), "src")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    branches = {path: repo for path, repo in listed.items() if _follows_branch(os.path.join(src, path), repo, env)}
    others = {path: repo for path, repo in listed.items() if path not in branches}
    rc = 0
    for group, depth in ((branches, []), (others, ["--shallow"])):
        if group:
            command = ["vcs", "import", *depth, "--recursive", "--ff", "--add-existing", src]
            rc = subprocess.run(command, env=env, input=yaml.safe_dump({"repositories": group}), text=True, check=False).returncode or rc
    if rc:
        print(f"failed to pull all {name} repos, ignoring", file=sys.stderr)
    return rc
