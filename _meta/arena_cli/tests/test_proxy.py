"""The relay behind `arena proxy` and `arena web`, on real sockets, and the engine arguments of a door."""

import http.client
import http.server
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from arena_cli import proxy, web


@pytest.fixture
def page() -> Iterator[int]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "5")
            self.end_headers()
            self.wfile.write(b"hello")

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _wait(condition: object, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():  # type: ignore[operator]
            return True
        time.sleep(0.05)
    return False


def _get(connection: http.client.HTTPConnection) -> bytes:
    connection.request("GET", "/")
    return connection.getresponse().read()


SLOW_LISTEN = """
import socket, time
listen_now = socket.socket.listen
socket.socket.listen = lambda *args: (time.sleep(0.3), listen_now(*args))[1]
"""


def test_the_hub_reads_a_dashboard_through_a_socket_file_until_stdin_closes(page: int, tmp_path: Path) -> None:
    path = tmp_path / "web.sock"
    with subprocess.Popen([sys.executable, "-c", SLOW_LISTEN + proxy.RELAY, "until-eof", f"{path}=127.0.0.1:{page}"], stdin=subprocess.PIPE) as relay:
        assert _wait(path.is_socket)
        target = web.Target(container="c", name="a", kind="fork", state="running", port=page, socket=path)
        assert [_get(target.connection(5.0)) for _ in range(3)] == [b"hello"] * 3
        assert path.stat().st_mode & 0o077 == 0
        assert relay.stdin is not None
        relay.stdin.close()
        assert relay.wait(10) == 0
    assert not path.exists()


def test_a_door_closes_once_its_program_is_gone(page: int, tmp_path: Path) -> None:
    fast = proxy.RELAY.replace("START_S, GONE_S, PROBE_S = 180, 20, 5", "START_S, GONE_S, PROBE_S = 2, 1, 0.2")
    assert fast != proxy.RELAY
    path = tmp_path / "door.sock"
    with subprocess.Popen([sys.executable, "-c", fast, "until-gone", f"{path}=127.0.0.1:{page}"]) as relay:
        time.sleep(3)
        assert relay.poll() is None
        relay.kill()
    with subprocess.Popen([sys.executable, "-c", fast, "until-gone", f"{path}=127.0.0.1:9"]) as relay:
        assert relay.wait(15) == 0


def test_a_door_publishes_on_loopback_only_under_the_same_number(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_PROJECT_NAME", "arena-ws-a")
    monkeypatch.setenv("ARENA_NETWORK", "arena-ws")
    monkeypatch.setenv("ARENA_IMAGE", "arena:arena-ws")
    argv = proxy.door_argv([9090, 9876])
    published = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-p"]
    assert published == ["127.0.0.1:9090:9090", "127.0.0.1:9876:9876"]
    assert argv[-2:] == ["9090=arena-ws-a-arena-1:9090", "9876=arena-ws-a-arena-1:9876"]
    assert argv[argv.index("--network") + 1] == "arena-ws"


def test_a_container_on_the_hosts_network_opens_no_door(monkeypatch: pytest.MonkeyPatch, page: int) -> None:
    monkeypatch.delenv("ARENA_ISOLATED", raising=False)
    assert proxy.open_door([page]) is None
    assert proxy.listen_host() == "127.0.0.1"
    assert proxy.open_free([page]) == [page + 1] or proxy.open_free([page])[0] > page


def test_targets_know_whether_they_have_a_network_of_their_own() -> None:
    def entry(name: str, *env: str) -> dict[str, object]:
        return {"Name": f"/{name}", "Config": {"Env": list(env)}, "State": {"Status": "running"}}

    dev, isolated, old = web.parse_containers([entry("d", "HOST_ARENA_WS_DIR=/w"), entry("a", "ARENA_FORK=a", "ARENA_ISOLATED=1"), entry("b", "ARENA_FORK=b")])
    assert (dev.isolated, isolated.isolated, old.isolated) == (False, True, False)
    assert dev.workspace == "/w"
