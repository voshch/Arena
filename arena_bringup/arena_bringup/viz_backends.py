"""Backend dispatch for the arena_viz layer (rviz, rerun, ...).

Shared by `arena_bringup.supervisor` (used during `arena launch`) and
`_meta/arena_cli/viz.py` (used by `arena viz`).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Callable

from arena_bringup.defaults import anon_arg, resolve_theme

DEFAULT_WEB_PORT = 9090
DEFAULT_GRPC_PORT = 9876

BackendFn = Callable[[str, int, dict[str, str]], list[tuple[str, list[str]]]]


def fleet_size(ns: str) -> int:
    """Probe RobotFleet on `ns/state/robots`; fall back to 1 if unknown."""
    import rclpy
    import rclpy.qos
    from arena_runtime_msgs.msg import RobotFleet

    own_init = not rclpy.ok()
    seen: list[int] = []
    if own_init:
        rclpy.init(args=[])
    try:
        node = rclpy.create_node('arena_viz_fleet_probe')

        def on_fleet(m: RobotFleet) -> None:
            seen.append(len(m.robots))

        qos = rclpy.qos.QoSProfile(
            depth=1,
            durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
        )
        sub = node.create_subscription(
            RobotFleet,
            f'{ns}/state/robots',
            on_fleet,
            qos,
        )
        deadline = time.monotonic() + 5.0
        while not seen and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        node.destroy_subscription(sub)
        node.destroy_node()
    finally:
        if own_init:
            rclpy.shutdown()
    return seen[0] if seen else 1


def env_idx_from_ns(ns: str) -> int:
    """Parse the env index from a namespace (`/arena/env_3/arena_env_node` → 3). 0 on failure."""
    for part in reversed(ns.strip('/').split('/')):
        head, _, tail = part.rpartition('_')
        if head and tail.isdigit():
            return int(tail)
    return 0


def _rviz_commands(ns: str, env_idx: int, args: dict[str, str]) -> list[tuple[str, list[str]]]:
    del env_idx
    robot = args.get('robot', '0')
    extras = [f'{k}:={v}' for k, v in args.items() if k != 'robot']
    base = ['ros2', 'launch', 'rviz_utils', 'rviz_config.launch.py', f'ns:={ns}', *extras]
    if robot == 'all':
        return [(f'rviz_{ns}_r{i}', [*base, f'robot:={i}']) for i in range(fleet_size(ns))]
    return [(f'rviz_{ns}', [*base, f'robot:={robot}'])]


def open_doors(*ports: int) -> list[int]:
    """`ports`, all raised to the next numbers free here and on the host, published on the host's 127.0.0.1 by `arena proxy`."""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([os.path.join(os.environ['ARENA_DIR'], '_meta'), os.environ.get('PYTHONPATH', '')])}
    done = subprocess.run([sys.executable, '-m', 'arena_cli.proxy', '--free', *map(str, ports)], env=env, capture_output=True, text=True, check=False)
    if done.returncode:
        raise RuntimeError(done.stderr.strip())
    return [int(port) for port in done.stdout.split()]


def rerun_launch_argv(ns: str, web_port: int, grpc_port: int, extras: list[str] | None = None) -> list[str]:
    return ['ros2', 'launch', 'rerun_utils', 'rerun_bridge.launch.py', f'ns:={ns}', f'web_port:={web_port}', f'grpc_port:={grpc_port}', *(extras or [])]


def _rerun_commands(ns: str, env_idx: int, args: dict[str, str]) -> list[tuple[str, list[str]]]:
    web = int(args.get('web_port', DEFAULT_WEB_PORT)) + env_idx
    grpc = int(args.get('grpc_port', DEFAULT_GRPC_PORT)) + env_idx
    if os.environ.get('ARENA_ISOLATED') == '1':
        web, grpc = open_doors(web, grpc)
    extras = [f'{k}:={v}' for k, v in args.items() if k not in ('web_port', 'grpc_port')]
    return [(f'rerun_{ns}', rerun_launch_argv(ns, web, grpc, extras))]


def _cam_command(ns: str, env_idx: int, request: str, record: str = '') -> tuple[str, list[str]]:
    """The env's camera server playing `request` and recording every take under `record`, with the sim camera on env 0."""
    cmd = ['ros2', 'run', 'arena_cam', 'cam', 'serve', '--env', str(env_idx), f'--setup={request}', *([f'--record={record}'] if record else [])]
    return (f'cam_{ns}', [*cmd, '--sim'] if env_idx == 0 else cmd)


BACKENDS: dict[str, BackendFn] = {
    "rviz": _rviz_commands,
    "rerun": _rerun_commands,
}


def resolve_backends(args: dict[str, str]) -> list[str]:
    """Pop `backend` from args; return the list of backend names. Defaults to
    `$ARENA_VIZ_BACKEND` then `rviz`. Raises ValueError on unknown names."""
    raw = args.pop('backend', os.environ.get('ARENA_VIZ_BACKEND', 'rviz'))
    backends = [b.strip() for b in raw.split(',') if b.strip()]
    unknown = [b for b in backends if b not in BACKENDS]
    if unknown:
        raise ValueError(f"unknown backend(s) {unknown!r} (known: {sorted(BACKENDS)})")
    return backends


def viz_commands(ns: str, env_idx: int, viz_args: dict[str, str]) -> list[tuple[str, list[str]]]:
    """Expand viz_args into one or more (label, cmd) tuples per backend, `anon` and `theme` filled in from the saved settings when missing.
    `viz_args` is not mutated."""
    args = {**viz_args, 'anon': anon_arg(viz_args.get('anon', '')), 'theme': resolve_theme(viz_args.get('theme', ''))}
    cam = args.pop('cam', None)
    record = args.pop('cam.record', '')
    backends = resolve_backends(args)
    out: list[tuple[str, list[str]]] = []
    for bk in backends:
        out.extend(BACKENDS[bk](ns, env_idx, args))
    if cam:
        out.append(_cam_command(ns, env_idx, cam, record))
    return out
