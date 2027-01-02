"""vllm feature: local LLM inference containers."""

import os
import sys

from arena_cli import common, features
from arena_cli.common import CLIError, Verb, make_verb
from arena_cli.features import source_verb

NAME = "vllm"

DESCRIPTION = "Local LLM inference (vllm + litellm proxy containers)."

_SERVICES = ("vllm", "vllm-proxy")


def _config() -> dict:
    import yaml

    with open(os.path.join(features.assets_dir(NAME), "config.yaml")) as f:
        return yaml.safe_load(f)


def _config_env() -> dict[str, str]:
    env = dict(os.environ)
    for k, v in _config().items():
        env[f"VLLM_{k.upper()}"] = str(v)
    return env


def _fetch() -> int:
    return features.compose(["--profile", "vllm", "pull", *_SERVICES], env=_config_env())


def _start() -> int:
    return features.compose(["--profile", "vllm", "up", "-d", *_SERVICES], env=_config_env()) or features.wait_healthy(*_SERVICES)


def _update() -> int:
    return _fetch() or _start()


@common._reg_lock(NAME)
def install(argv: list[str]) -> None:
    """Install the feature (pull repos, register, run its update)."""
    if argv:
        raise CLIError("unexpected arguments")
    sys.exit(features.default_install(NAME, _update))


@common._reg_lock(NAME)
def update(argv: list[str]) -> None:
    """Update the feature to the latest state."""
    if argv:
        raise CLIError("unexpected arguments")
    common._reg_require(NAME)
    rc = _update()
    if rc == 0:
        common._reg_finish(NAME)
    sys.exit(rc)


@common._reg_lock(NAME)
def uninstall(argv: list[str]) -> None:
    """Uninstall and unregister the feature."""
    if argv:
        raise CLIError("unexpected arguments")
    common._reg_begin(NAME)
    features.compose(["--profile", "vllm", "down", "--volumes", *_SERVICES], env=_config_env())
    common._reg_remove(NAME)


def _shell_source() -> str:
    import shlex

    lines = [f"export VLLM_{k.upper()}={shlex.quote(str(v))}" for k, v in _config().items()]
    lines += [
        'export LLM_API_ENDPOINT="http://$(arena_vllm_host):${VLLM_PROXY_PORT}"',
        'if [ -z "${ARENA_FORK:-}" ] && { [ "$(arena_container_health vllm)" != healthy ] || [ "$(arena_container_health vllm-proxy)" != healthy ] ; } ; then',
        "    arena_docker_compose --profile vllm up -d vllm vllm-proxy && arena_container_wait vllm vllm-proxy",
        "fi",
    ]
    return "\n".join(lines)


def health() -> features.Health:
    down = [service for service in _SERVICES if not features.containers(service)]
    if down:
        return False, f"{', '.join(down)} not running, run 'arena feature vllm update'"
    return True, "ok"


STEPS = features.Steps(_fetch, prepare=_start)

COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        make_verb("install", install),
        make_verb("update", update),
        make_verb("uninstall", uninstall),
        source_verb(_shell_source),
    ]
}
