"""Host verbs: commands that run outside the dev container, in a helper container on the host's engine."""

import dataclasses
import hashlib
import json
import os
import sys
import time

from arena_cli import features, hostlog
from arena_cli.common import CLIError, _env


@dataclasses.dataclass(frozen=True)
class HostVerb:
    """One command that escapes the dev container, taken when argv starts with `path` and carries at least `min_args` more."""

    path: tuple[str, ...]
    description: str
    min_args: int = 0
    fork_safe: bool = False


HOST_VERBS: tuple[HostVerb, ...] = (
    HostVerb(("upgrade",), "move the workspace to another distro branch: new image, fresh builds, features back, healthcheck"),
    HostVerb(("settings", "gpu"), "set NVIDIA GPU passthrough and recreate the container with it", min_args=1),
    HostVerb(("feature", "docker", "gpu"), "same as 'settings gpu'", min_args=1),
)

HELPER_ENV = "ARENA_HOST_HELPER"
FOLLOWED_ENV = "ARENA_FOLLOWED"
HALF_ENV = "ARENA_HOST_HALF"
STATE_DIR = ".arena-host"
REENTER = "reenter"
LOG = "last.log"
FIRST_BOOT_ENV = "ARENA_FIRST_BOOT_TIMEOUT"
FIRST_BOOT_LIMIT = 3 * 3600

_PASSED = ("DISPLAY", "HOST_SSH_AGENT_DIR", "HOST_GCLOUD_CONFIG", "ARENA_DOCKER_SOCK", "ARENA_USERNS_MODE", "ARENA_CONTAINER_USER", "ROS_DOMAIN_ID", "LLM_API_ENDPOINT")


def match(argv: list[str]) -> HostVerb | None:
    """The host verb argv names, None for anything else and for a help request."""
    for verb in HOST_VERBS:
        rest = argv[len(verb.path) :]
        if tuple(argv[: len(verb.path)]) == verb.path and len(rest) >= verb.min_args and not {"-h", "--help"} & set(rest):
            return verb
    return None


def listing() -> list[tuple[str, str]]:
    return [(" ".join(verb.path), verb.description) for verb in HOST_VERBS]


def outside() -> bool:
    """True on the host and in the helper container, False in the dev container."""
    return not features.in_container()


def workspace() -> str:
    """The workspace as the host names it."""
    return os.environ.get("HOST_ARENA_WS_DIR") or _env("ARENA_WS_DIR")


def state_dir() -> str:
    path = os.path.join(_env("ARENA_WS_DIR"), STATE_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def helper_name() -> str:
    return f"{_env('ARENA_PROJECT_NAME')}-host"


def _container_env(container: str) -> dict[str, str]:
    out = features.engine_output(["inspect", "--format", "{{json .Config.Env}}", container])
    return dict(entry.split("=", 1) for entry in json.loads(out or "[]") if "=" in entry)


def _host_config(container: str) -> dict:
    out = features.engine_output(["inspect", "--format", "{{json .HostConfig}}", container])
    return json.loads(out or "{}") or {}


def _device_gids(host_config: dict | None, gid: str) -> dict[str, str]:
    """The groups of the host's /dev/dri nodes as _meta/docker/lib derives them: card0's and renderD128's, else the user's group and then the video group. Inside the dev container the nodes show mapped ids, so the numeric groups it was given count."""
    if host_config is not None:
        gids = [group for group in host_config.get("GroupAdd") or [] if group.isdigit()] or [gid]
        return {"HOST_VIDEO_GID": gids[0], "HOST_RENDER_GID": gids[-1]}
    video = str(os.stat("/dev/dri/card0").st_gid) if os.path.exists("/dev/dri/card0") else gid
    render = str(os.stat("/dev/dri/renderD128").st_gid) if os.path.exists("/dev/dri/renderD128") else video
    return {"HOST_VIDEO_GID": video, "HOST_RENDER_GID": render}


def helper_command(argv: list[str], origin: dict[str, str], image: str, gpu: bool | None, devices: list[str], gids: dict[str, str]) -> list[str]:
    """The engine arguments that start the helper: the host's view of the workspace, the engine socket and the environment `source arena` computes on the host."""
    ws = workspace()
    data = origin.get("HOST_ARENA_DATA_DIR") or os.path.join(ws, "data")
    uid, gid = origin.get("HOST_UID") or str(os.getuid()), origin.get("HOST_GID") or str(os.getgid())
    env = {
        HELPER_ENV: "1",
        "ARENA_WS_DIR": ws,
        "HOST_UID": uid,
        "HOST_GID": gid,
        "ARENA_DATA_DIR": data,
        "ARENA_SCREENSHOTS_DIR": origin.get("HOST_ARENA_SCREENSHOTS_DIR") or os.path.join(data, "screenshots"),
        **({"ARENA_DOMAIN_CLAIMS_DIR": origin["HOST_ARENA_CLAIMS_DIR"]} if origin.get("HOST_ARENA_CLAIMS_DIR") else {}),
        **({"ARENA_GPU": "1" if gpu else "0"} if gpu is not None else {}),
        **{key: origin[key] for key in _PASSED if origin.get(key)},
        **({FIRST_BOOT_ENV: os.environ[FIRST_BOOT_ENV]} if os.environ.get(FIRST_BOOT_ENV) else {}),
        **gids,
    }
    mounts = [f"{origin.get('ARENA_DOCKER_SOCK') or '/var/run/docker.sock'}:/var/run/docker.sock", f"{ws}:{ws}"]
    if os.path.commonpath([ws, data]) != ws:
        mounts.append(f"{data}:{data}")
    mounts += [f"{device}:{device}:ro" for device in devices]
    return [
        "run",
        "-d",
        "--name",
        helper_name(),
        "--label",
        f"arena.host={_env('ARENA_PROJECT_NAME')}",
        "--label",
        "com.docker.compose.project=",
        "--network",
        "host",
        "--log-driver",
        "json-file",
        "--user",
        origin.get("ARENA_CONTAINER_USER") or uid,
        "--group-add",
        "sudo",
        "--entrypoint",
        "bash",
        *(arg for mount in mounts for arg in ("-v", mount)),
        *(arg for key, value in env.items() for arg in ("-e", f"{key}={value}")),
        image,
        os.path.join(ws, "src", "Arena", "_meta", "docker", "source"),
        *argv,
    ]


CANNOT_FOLLOW = "This terminal cannot follow it: the log stops here when the container is replaced. To see it to the end: 'exit', 'source arena', then the same command again."


def terminal_follows() -> bool:
    """Whether the terminal this process runs in shows a host verb past the end of the container: always on the host, in the container only under a `source arena` that names its version."""
    return outside() or bool(os.environ.get(HALF_ENV))


def outdated_half() -> bool:
    """Whether the `source arena` that opened this shell was read from other files than the checkout holds now."""
    if outside() or os.environ.get("ARENA_FORK") or os.environ.get(hostlog.RUN_ENV):
        return False
    half = hashlib.sha1(usedforsecurity=False)
    for name in ("source", "lib"):
        with open(os.path.join(_env("ARENA_DIR"), "_meta", "docker", name), "rb") as f:
            half.update(f.read())
    return os.environ.get(HALF_ENV) != half.hexdigest()


def _finished() -> bool:
    """Whether the last host verb got to its closing line."""
    last, started = (os.path.join(state_dir(), name) for name in ("last", "started"))
    return os.path.exists(last) and os.path.exists(started) and os.path.getmtime(last) >= os.path.getmtime(started)


def shown_by() -> str:
    """Which command shows the running host verb, from where this process runs."""
    return f"'docker logs -f {helper_name()}' shows it again" if features.in_container() else "'source arena' shows it again"


def escape(argv: list[str]) -> int:
    """Run argv in the helper container and follow its output, the helper outlives this process and the dev container. An upgrade asks here first, the helper has no terminal."""
    if argv[0] == "upgrade" and not {"--yes", "--clean"} & set(argv):
        from arena_cli import upgrade

        return upgrade.run(argv[1:])
    name = helper_name()
    running = features.engine_output(["inspect", "--format", "{{.State.Running}}", name])
    if running is not None and running.strip() == "true":
        raise CLIError(f"a host verb is already running in {name}. {shown_by()}")
    if running is not None:
        features.engine_output(["rm", name])
    ids = features.containers("arena", all_states=True)
    from arena_cli.features import docker

    inner = features.in_container()
    host_config = _host_config(ids[0]) if ids else None
    origin = _container_env(ids[0]) if ids and inner else dict(os.environ)
    image = (features.engine_output(["inspect", "--format", "{{.Image}}", ids[0]]) or "").strip() if ids else _env("ARENA_IMAGE")
    gpu = docker._reserves_gpu(host_config) if host_config is not None else None
    gids = _device_gids(host_config if inner else None, origin.get("HOST_GID") or str(os.getgid()))
    if not image or features.engine_output(["image", "inspect", "--format", "{{.Id}}", image]) is None:
        raise CLIError("no arena image to run the host verb from, run 'source arena' once first")
    if features.engine_output(helper_command(argv, origin, image, gpu, [path for path in ("/dev/dri", "/dev/snd") if os.path.isdir(path)], gids)) is None:
        raise CLIError(f"could not start the helper container {name}")
    log = os.path.join(workspace(), STATE_DIR, LOG)
    print(f"arena: running outside the container in {name}, log {log}", flush=True)
    if not terminal_follows():
        print(f"arena: {CANNOT_FOLLOW}", flush=True)
    try:
        features.engine(["logs", "-f", name])
        code = (features.engine_output(["wait", name]) or "1").strip()
    except KeyboardInterrupt:
        print(f"\narena: stopped following, {name} goes on. {shown_by()}, the whole log is {log}")
        return 130
    if code == "0" and not inner:
        print("arena: 'source arena' enters the container")
    if code != "0" and not inner and not _finished():
        print(f"arena: {name} was stopped before it finished, the same command again goes on from there, the log is {log}")
    return int(code) if code.isdigit() else 1


def intercept(argv: list[str]) -> int | None:
    """The exit code of a host verb typed in the dev container after it ran outside, None when argv runs here."""
    verb = match(argv)
    if outside() or verb is None:
        return None
    fork = os.environ.get("ARENA_FORK")
    if fork and not verb.fork_safe:
        raise CLIError(f"this is fork {fork}, 'arena {' '.join(verb.path)}' changes the dev container: run it from the dev container")
    return escape(argv)


def replacing() -> None:
    """Say what becomes of the shells in the dev container before it is replaced, with time for the line to reach them."""
    print("arena: the dev container is replaced now and the shells in it end. This goes on, 'source arena' on the host shows it again", flush=True)
    time.sleep(1)


def mark_reenter() -> None:
    """Tell the `source arena` whose shell is about to end to follow this helper and enter the new container."""
    with open(os.path.join(state_dir(), REENTER), "w") as f:
        f.write(helper_name() + "\n")


def inside(*command: str) -> int:
    """Run a command in the dev container's arena environment, on a terminal of its own unless it draws its rows for a follower itself."""
    script = '"$@"' if command == ("arena", "healthcheck") else 'PYTHONPATH="$ARENA_DIR/_meta${PYTHONPATH:+:$PYTHONPATH}" python3 -m arena_cli.hostlog --run bash -c \'"$@"\' bash "$@"'
    return features.compose(["exec", "-T", "-e", f"{FOLLOWED_ENV}=1", "arena", "/entrypoint.sh", "bash", "--norc", "-c", f"source /opt/arena_ws/source > /dev/null; {script}", "bash", *command])


BOOT_LOCK = "/tmp/arena-first-boot.lock"


def _setup_ended(container: str) -> bool:
    """Whether the entrypoint's first-boot setup is over: its lock exists and nothing holds it."""
    return features.engine(["exec", container, "sh", "-c", f"test -e {BOOT_LOCK} && ! test -e /.built && flock -n {BOOT_LOCK} true"]) == 0


class _Printed:
    """Prints what a container printed since the last call. Podman refuses to follow a journald log through its socket, so the log is read from the last time on."""

    def __init__(self, container: str) -> None:
        self.container = container
        self.last = ""
        self.shown = 0

    def __call__(self) -> None:
        skip = self.shown
        for when, text in features.engine_log(self.container, self.last):
            if when == self.last and skip:
                skip -= 1
                continue
            self.shown = self.shown + 1 if when == self.last else 1
            self.last = when
            print(text, flush=True)


STATE_EVERY = 5


def _wait_first_boot(container: str, limit: float) -> int:
    """Print what the container prints until it is healthy, 1 when it exits, its setup ends without finishing, or the limit passes."""
    ended, deadline = 0, time.monotonic() + limit
    printed = _Printed(container)
    while True:
        state = (features.engine_output(["inspect", "--format", "{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} {{.State.Status}}", container]) or "").split()
        printed()
        if len(state) != 2 or state[1] not in ("running", "restarting", "created"):
            print(f"arena: the container stopped during its first boot ({' '.join(state) or 'gone'}), see 'docker logs {container}'", flush=True)
            return 1
        if state == ["healthy", "running"] or state == ["none", "running"]:
            return 0
        ended = ended + 1 if _setup_ended(container) else 0
        if ended >= 2:
            print("arena: the first boot ended without finishing (its update failed), the last lines of the container:", flush=True)
            print("\n".join(f"  {line}" for line in (features.engine_output(["logs", "--tail", "25", container]) or "").splitlines()), flush=True)
            print(f"arena: see 'docker logs {container}', then enter it with 'source arena' and run 'arena update' and 'arena build' by hand", flush=True)
            return 1
        if time.monotonic() > deadline:
            print(f"arena: the first boot is not done after {limit / 60:.0f} min ({FIRST_BOOT_ENV} sets the limit in seconds), the container keeps running", flush=True)
            print(f"arena: see 'docker logs {container}', then enter it with 'source arena' and run 'arena update' and 'arena build' by hand", flush=True)
            return 1
        for _ in range(STATE_EVERY):
            time.sleep(1)
            printed()


def recreate(force: bool = False) -> int:
    """Bring the dev container up from the current compose state and show its first boot, 0 once it is healthy."""
    mark_reenter()
    if features.containers("arena"):
        replacing()
    rc = features.compose(["up", "-d", "--timeout", "0", *(["--force-recreate"] if force else []), "arena"])
    if rc:
        return rc
    ids = features.containers("arena", all_states=True)
    if not ids:
        return 1
    return _wait_first_boot(ids[0], float(os.environ.get(FIRST_BOOT_ENV) or FIRST_BOOT_LIMIT))


def main(argv: list[str]) -> int:
    """`is ARGV...` exits 0 for a host verb, `escape ARGV...` runs one from the host."""
    if len(argv) < 2 or argv[0] not in ("is", "escape"):
        print("usage: python3 -m arena_cli.host is|escape VERB [ARGS]...", file=sys.stderr)
        return 2
    if argv[0] == "is":
        return 0 if match(argv[1:]) else 1
    if match(argv[1:]) is None:
        print("Error: not a host verb, the host verbs are:\n" + "\n".join(f"  {name}  {text}" for name, text in listing()), file=sys.stderr)
        return 2
    try:
        return escape(argv[1:])
    except CLIError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
