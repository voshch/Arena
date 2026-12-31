"""Doors: relay containers that publish ports of a container with a network of its own on the host's 127.0.0.1."""

import argparse
import os
import signal
import socket
import subprocess
import sys
from collections.abc import Sequence
from types import FrameType

from arena_cli.common import CLIError

TRIES = 50
ENGINE_TIMEOUT_S = 60

RELAY = """
import asyncio, os, sys

START_S, GONE_S, PROBE_S = 180, 20, 5

def connect(target):
    return asyncio.open_unix_connection(target) if "/" in target else asyncio.open_connection(*target.rsplit(":", 1))

async def pipe(reader, writer):
    try:
        while data := await reader.read(262144):
            writer.write(data)
            await writer.drain()
    except OSError:
        pass
    finally:
        writer.close()

async def listen(address, target):
    async def client(reader, writer):
        try:
            far_reader, far_writer = await connect(target)
        except OSError:
            writer.close()
            return
        await asyncio.gather(pipe(reader, far_writer), pipe(far_reader, writer))

    if "/" not in address:
        return await asyncio.start_server(client, "0.0.0.0", int(address))
    if os.path.exists(address):
        os.unlink(address)
    os.umask(0o177)
    server = await asyncio.start_unix_server(client, f"{address}.new")
    os.rename(f"{address}.new", address)
    return server

async def answers(target):
    try:
        _, writer = await connect(target)
    except OSError:
        return False
    writer.close()
    return True

async def until_gone(target):
    waited, limit = 0, START_S
    while waited < limit:
        if await answers(target):
            waited, limit = 0, GONE_S
        else:
            waited += PROBE_S
        await asyncio.sleep(PROBE_S)

async def until_eof():
    await asyncio.get_running_loop().run_in_executor(None, sys.stdin.read)

async def main():
    pairs = [pair.split("=") for pair in sys.argv[2:]]
    servers = [await listen(*pair) for pair in pairs]
    await (until_gone(pairs[0][1]) if sys.argv[1] == "until-gone" else until_eof())
    for address, _ in pairs:
        if "/" in address:
            os.unlink(address)
    os._exit(0)

asyncio.run(main())
"""


def isolated() -> bool:
    """Whether this container has a network of its own."""
    return os.environ.get("ARENA_ISOLATED") == "1"


def listen_host(host: str = "127.0.0.1") -> str:
    """The address a program behind a door binds: every address of an isolated container, else `host`."""
    return "0.0.0.0" if isolated() else host


def _docker(*args: str, timeout: float | None = ENGINE_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run([*os.environ.get("arena_compose_sudo", "").split(), "docker", *args], capture_output=True, text=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise CLIError(f"docker {args[0]} gave no answer in {ENGINE_TIMEOUT_S} s") from error


def _name(ports: Sequence[int]) -> str:
    return f"{os.environ['ARENA_PROJECT_NAME']}-door-{ports[0]}"


def door_argv(ports: Sequence[int]) -> list[str]:
    """The engine arguments that create the door of `ports`, the same numbers on the host and in this container."""
    project = os.environ["ARENA_PROJECT_NAME"]
    return [
        *("create", "--rm", "--name", _name(ports), "--network", os.environ["ARENA_NETWORK"]),
        *("--label", f"arena.door={project}", "--label", "com.docker.compose.project=", "--label", "com.docker.compose.service="),
        *(arg for port in ports for arg in ("-p", f"127.0.0.1:{port}:{port}")),
        *("--entrypoint", "python3", os.environ["ARENA_IMAGE"], "-c", RELAY, "until-gone"),
        *(f"{port}={project}-arena-1:{port}" for port in ports),
    ]


def _bound(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((listen_host(), port))
        except OSError:
            return True
    return False


def _taken(error: str) -> bool:
    return any(text in error.lower() for text in ("already allocated", "already in use", "address in use"))


def open_door(ports: Sequence[int]) -> str | None:
    """Publish `ports` of this container on the host's 127.0.0.1, returning None, or why one of them is not free there. The door ends by itself once the program on the first port is gone."""
    if not isolated():
        return None
    done = _docker(*door_argv(ports))
    if done.returncode == 0:
        done = _docker("start", _name(ports))
        if done.returncode == 0:
            return None
        _docker("container", "rm", _name(ports))
    if _taken(done.stderr):
        return f"port {' or '.join(map(str, ports))} is taken on the host"
    raise CLIError(f"no door for port {' '.join(map(str, ports))}: {done.stderr.strip()}")


def open_free(ports: Sequence[int]) -> list[int]:
    """`ports`, each raised by the same lowest number that makes all of them free here and on the host, with their door open."""
    for step in range(TRIES):
        moved = [port + step for port in ports]
        if not any(_bound(port) for port in moved) and open_door(moved) is None:
            return moved
    raise CLIError(f"no free port in {', '.join(f'{port}-{port + TRIES - 1}' for port in ports)}")


def close_door(ports: Sequence[int]) -> None:
    if isolated():
        _docker("stop", "--time", "0", _name(ports))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="arena proxy",
        description="Publish ports of this container on the host's 127.0.0.1 under the same numbers, until Ctrl-C or until the program on the first port is gone for 20 s. The program has to listen on 0.0.0.0. "
        "arena web, rerun views and the evaluation dashboard open theirs themselves. A container on the host's network needs none.",
    )
    parser.add_argument("ports", type=int, nargs="+", metavar="PORT", help="port to publish")
    parser.add_argument("--free", action="store_true", help="take the next free numbers when one is taken, print them and return, leaving the door open")
    args = parser.parse_args(argv)
    if args.free:
        print(*open_free(args.ports))
        return 0
    if not isolated():
        print("arena proxy: this container shares the host's network, its ports are already there")
        return 0
    if problem := open_door(args.ports):
        raise CLIError(f"{problem}, --free takes the next one")
    print(*(f"door: http://127.0.0.1:{port}" for port in args.ports), sep="\n", flush=True)

    def stop(signum: int, frame: FrameType | None) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        _docker("wait", _name(args.ports), timeout=None)
        print("arena proxy: the program is gone, door closed")
    except KeyboardInterrupt:
        close_door(args.ports)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except CLIError as error:
        print(f"arena proxy: {error}", file=sys.stderr)
        sys.exit(1)
