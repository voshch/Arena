"""docker feature: container lifecycle via docker compose."""

import os
import sys

from arena_cli import depcheck, features, host
from arena_cli.common import CLIError, Verb, _env_set, _host_path, _row, make_verb
from arena_cli.complete import Static

NAME = "docker"

DESCRIPTION = "Container lifecycle and gpu passthrough for the arena container."


def build(argv: list[str]) -> None:
    """Build the arena container image."""
    if argv:
        raise CLIError("unexpected arguments")
    if fork := os.environ.get("ARENA_FORK"):
        print(f"not built, fork {fork} runs on the shared image {os.environ.get('ARENA_IMAGE', '')}, build it in the dev container")
        return
    sys.exit(features.build(["arena"]))


def commit_to(container_id: str, image: str) -> int:
    """Commit a container to an image, with its compose labels emptied."""
    labels = features.engine_output(["inspect", "--format", "{{range $k, $v := .Config.Labels}}{{println $k}}{{end}}", container_id]) or ""
    changes = [arg for key in labels.split() if key.startswith("com.docker.compose.") for arg in ("--change", f"LABEL {key}=")]
    print(f"committing container {container_id} to image {image}...")
    return features.engine(["commit", "--no-pause", *changes, container_id, image])


def commit(argv: list[str]) -> None:
    """Commit the running arena container back to its image, with its compose labels emptied."""
    if argv:
        raise CLIError("unexpected arguments")
    if os.environ.get("ARENA_FORK"):
        print(f"not committed, {depcheck.persist_hint()}")
        return
    ids = features.containers("arena", all_states=True)
    rc = commit_to(ids[0] if ids else "", os.environ.get("ARENA_IMAGE", ""))
    if rc:
        sys.exit(rc)
    print("done")


def _teardown(remove: bool) -> int:
    """Stop or remove the containers this tree's compose started, from a labeled sibling container so it survives this one's death."""
    project = os.environ.get("ARENA_PROJECT_NAME", "")
    sock = os.environ.get("ARENA_DOCKER_SOCK", "/var/run/docker.sock")
    own = features.own_containers()
    if not own:
        print(f"no containers of {project} to {'remove' if remove else 'stop'}")
        return 0
    ids = " ".join(sorted(own, key=[*features.containers("vllm", all_states=True), *features.containers("arena", all_states=True)].__contains__))
    if remove:
        script = f"rc=0; for id in {ids}; do docker rm --force $id || rc=1; done; docker network ls -q --filter label=com.docker.compose.project={project} | xargs -r docker network rm > /dev/null 2>&1; exit $rc"
    else:
        script = f"docker stop --time 0 {ids}"
    return features.engine(["run", "--rm", "--label", f"arena.down={project}", "-v", f"{sock}:/var/run/docker.sock", "docker.io/library/docker:cli", "sh", "-c", script])


def stop(argv: list[str]) -> None:
    """Stop the containers this tree's compose started."""
    if argv:
        raise CLIError("unexpected arguments")
    print("Stopping containers...")
    sys.exit(_teardown(remove=False))


def down(argv: list[str]) -> None:
    """Stop and remove the containers this tree's compose started."""
    if argv:
        raise CLIError("unexpected arguments")
    print("Stopping and removing containers...")
    sys.exit(_teardown(remove=True))


def compose(argv: list[str]) -> None:
    """Run docker compose with the project's compose files."""
    sys.exit(features.compose(argv))


def _gpu() -> tuple[str, str, str]:
    """The value of ARENA_GPU, where it came from, and whether it reads as on, off or invalid.

    The rule for what counts as on lives in _meta/docker/lib, which the compose gate also uses.
    """
    import subprocess

    p = subprocess.run(["bash", "-c", "arena_gpu"], capture_output=True, text=True, check=False)
    if p.returncode == 127:
        raise CLIError("the arena shell functions are not loaded, run 'source arena' first")
    fields = p.stdout.rstrip("\n").split("\t")
    if len(fields) != 3:
        raise CLIError("could not resolve ARENA_GPU")
    return fields[0], fields[1], fields[2]


def _reserves_gpu(host_config: dict) -> bool:
    """Docker records the nvidia reservation as a device request, podman as /dev/nvidia* devices."""
    requests = host_config.get("DeviceRequests") or []
    devices = host_config.get("Devices") or []
    return any(r["Driver"] == "nvidia" for r in requests) or any(d["PathInContainer"].startswith("/dev/nvidia") for d in devices)


def _container_gpu() -> str:
    """Whether the running arena container reserves a gpu: 'yes', 'no', 'down' or 'unknown'."""
    import json

    ids = features.containers("arena")
    if not ids:
        return "down"
    out = features.engine_output(["inspect", "--format", "{{json .HostConfig}}", ids[0]])
    if out is None:
        return "unknown"
    return "yes" if _reserves_gpu(json.loads(out or "{}") or {}) else "no"


def _gpu_status(hint: bool) -> None:
    """Report the resolved setting and where it came from, warning only when something needs acting on."""
    value, source, state = _gpu()
    on = state == "on"
    env_file = os.environ.get("ARENA_ENV_FILE", "")

    _row("gpu", "on" if on else "off")
    _row("source", _host_path(source) if source not in ("unset", "environment") else source)
    if state == "invalid":
        _row("warning", f"{value!r} is not a recognized value, so it counts as off")
    if os.path.exists(env_file):
        with open(env_file) as f:
            declared = sum(1 for line in f if line.lstrip().startswith("ARENA_GPU="))
        if declared > 1:
            _row("warning", f"{declared} ARENA_GPU lines in {_host_path(env_file)}, the last one wins")

    container = _container_gpu()
    if container == "unknown":
        _row("warning", "could not inspect the running container")
    elif container in ("yes", "no") and (container == "yes") != on:
        _row("warning", "the running container is stale, run 'source arena' to recreate it")

    if hint and not on:
        print("run 'arena feature docker gpu on' to enable it")


def gpu(argv: list[str]) -> None:
    """Show or set NVIDIA GPU passthrough, recreating the arena container from outside when it differs."""
    if len(argv) > 1:
        raise CLIError(f"expected at most one argument, got {len(argv)}")
    if not argv:
        _gpu_status(hint=True)
        return
    action = argv[0]
    if action not in ("on", "off"):
        raise CLIError(f"unknown argument '{action}', expected one of: on, off")
    _env_set("ARENA_GPU", "1" if action == "on" else "0")
    if host.outside() and _container_gpu() == ("no" if action == "on" else "yes"):
        print("recreating the arena container...")
        rc = host.recreate()
        if rc:
            sys.exit(rc)
    _gpu_status(hint=False)


def health() -> features.Health:
    _, _, state = _gpu()
    container = _container_gpu()
    if container in ("yes", "no") and (container == "yes") != (state == "on"):
        return False, "the container's gpu passthrough does not match ARENA_GPU, run 'source arena' to recreate it"
    return True, "ok"


def update(argv: list[str]) -> None:
    """No-op."""
    if argv:
        raise CLIError("unexpected arguments")


def uninstall(argv: list[str]) -> None:
    """No-op."""
    if argv:
        raise CLIError("unexpected arguments")


COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        make_verb("build", build),
        make_verb("commit", commit),
        make_verb("stop", stop),
        make_verb("down", down),
        make_verb("compose", compose, passthrough=True),
        make_verb("gpu", gpu, complete=Static({"on": "enable gpu passthrough", "off": "disable gpu passthrough"})),
        make_verb("update", update, hidden=True),
        make_verb("uninstall", uninstall, hidden=True),
    ]
}
