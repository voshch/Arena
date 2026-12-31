"""Process supervisor for `arena launch`.

Spawns arena_runtime + N envs (+ viz / human panel per env),
discovers readiness via rclpy graph queries, and stops them in order: lockstep,
then the envs and viewers, those the runtime spawned included, then the runtime with
its simulator, escalating to
the entire process tree of each child via process-group signaling.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import pathlib
import select
import signal
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Iterable, Mapping

import rclpy
import rclpy.client
import rclpy.logging
import rclpy.node
import rclpy.qos
import rclpy.task
from arena_runtime_msgs.msg import EnvRecord, EnvRegistry, Heartbeat, ShutdownRequest
from arena_runtime_msgs.srv import DespawnEnv
from rcl_interfaces.srv import GetParameters
from std_srvs.srv import Trigger

from arena_bringup.constants import GAVE_UP_REASON
from arena_bringup.overview import Overview
from arena_bringup.reaper import GRACE_INT_S, GRACE_KILL_S, GRACE_TERM_S, Reaper, adopt_orphans, descendants, group_alive, process_alive, stop

REGISTER_ENV_SERVICE = '/arena/register_env'
LOCKSTEP_STOP_SERVICE = '/arena/sim_lifecycle/lockstep/stop'
LOCKSTEP_STOP_TIMEOUT_S = 2.0
ENVS_TOPIC = '/arena/state/envs'
DESPAWN_ENV_SERVICE = '/arena/despawn_env'
SHUTDOWN_REQUEST_TOPIC = '/arena/shutdown_request'
HEARTBEAT_TIMEOUT_REASON = 'heartbeat_timeout'
ENVS_READ_S = 1.0
ENV_STOP_S = 20.0
ENV_ANSWER_S = 1.0
ORPHAN_SIGNALS = ((0.0, signal.SIGINT), (5.0, signal.SIGTERM), (8.0, signal.SIGKILL))
LAUNCH = ('ros2', 'launch', '--noninteractive')
VIZ_MANIFEST_SUFFIX = '/state/viz_manifest'

SPIN_CALLBACKS = 4
RUNTIME_DISCOVERY_QUIET_S = 5.0
RUNTIME_DISCOVERY_MAX_S = 15.0
_DEPRECATED_KNOBS = {'env_n': 'env.n'}


def _warn_deprecated(old: str, new: str) -> None:
    sys.stderr.write(f"\033[33marena launch: '{old}' is deprecated, use '{new}'\033[0m\n")


def discovers(node: rclpy.node.Node, service: str, quiet_s: float, within_s: float, stopped: Callable[[], bool] = lambda: False) -> bool:
    """Whether service shows up before the ROS graph stops growing for quiet_s, waiting at most within_s and not once stopped holds."""
    start = changed = time.monotonic()
    count = -1
    while True:
        names = node.get_service_names_and_types()
        if any(name == service for name, _ in names):
            return True
        now = time.monotonic()
        if len(names) != count:
            count, changed = len(names), now
        if now - changed >= quiet_s or now - start >= within_s or stopped():
            return False
        time.sleep(0.1)


def runtime_up() -> bool:
    """Whether a runtime serves /arena/register_env on this ROS domain, by the discovery a launch attaches on."""
    context = rclpy.Context()
    rclpy.init(args=[], context=context)
    try:
        node = rclpy.create_node('arena_runtime_probe', context=context)
        try:
            return discovers(node, REGISTER_ENV_SERVICE, RUNTIME_DISCOVERY_QUIET_S, RUNTIME_DISCOVERY_MAX_S)
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown(context=context)


def node_processes() -> dict[str, int]:
    """Pid of each process on this machine and ROS domain that got a node name and namespace on its command line, by the node's full name."""
    domain = os.environ.get('ROS_DOMAIN_ID', '0')
    found: dict[str, int] = {}
    for entry in os.scandir('/proc'):
        if not entry.name.isdigit():
            continue
        try:
            with open(f'{entry.path}/cmdline', 'rb') as f:
                remaps = dict(arg.split(':=', 1) for arg in f.read().decode(errors='replace').split('\0') if arg.startswith(('__node:=', '__ns:=')))
            if len(remaps) < 2:
                continue
            with open(f'{entry.path}/environ', 'rb') as f:
                environ = dict(item.split('=', 1) for item in f.read().decode(errors='replace').split('\0') if '=' in item)
        except OSError:
            continue
        if environ.get('ROS_DOMAIN_ID', '0') == domain:
            found[f'{remaps["__ns"].rstrip("/")}/{remaps["__node"]}'] = int(entry.name)
    return found


def launch_log(pid: int) -> str:
    """The log file of the `ros2 launch` with this pid, its log directory when there is none."""
    logs = pathlib.Path(rclpy.logging.get_logging_directory())
    return str(next(logs.glob(f'*-{pid}/launch.log'), logs))


def _named(processes: Mapping[int, str]) -> str:
    return ', '.join(f'{command[:60]} [{pid}]' for pid, command in processes.items())


class Supervisor:
    def __init__(self, node: rclpy.node.Node, view: Overview | None = None) -> None:
        self._node = node
        self._view = view
        self._children: dict[str, subprocess.Popen] = {}
        self._signal_count = 0
        adopt_orphans()
        self._reaper = Reaper()
        if view is not None:
            self._reaper.restore_terminal(view.terminal_modes())
        self._swept: set[str] = set()
        self._interrupted: set[int] = set()
        self._orphaned: dict[int, tuple[float, int]] = {}
        self._woken, self._wake = os.pipe()
        self._envs: dict[int, EnvRecord] = {}
        self._beats: dict[str, float] = {}
        self._listed: set[str] = set()
        self._env_roles: dict[str, str] = {}
        self._evicted: set[str] = set()
        node.create_subscription(EnvRegistry, ENVS_TOPIC, self._note_envs, rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL))
        node.create_subscription(ShutdownRequest, SHUTDOWN_REQUEST_TOPIC, self._note_shutdown_request, 10)
        self.stopping = False
        self.survivors: dict[int, str] = {}

    def spawn(self, role: str, cmd: list[str]) -> subprocess.Popen:
        if self._view is None:
            proc = subprocess.Popen(cmd, start_new_session=True)
        else:
            output = self._view.output(role)
            try:
                proc = subprocess.Popen(cmd, start_new_session=True, stdout=output, stderr=output)
            finally:
                os.close(output)
            self._view.spawned(role, proc)
        self._reaper.watch(proc.pid)
        self._children[role] = proc
        sys.stderr.write(f'arena launch: spawned {role} (pid={proc.pid})\n')
        return proc

    def runtime(self) -> subprocess.Popen | None:
        return self._children.get('runtime')

    def alive(self) -> list[tuple[str, subprocess.Popen]]:
        """Children whose process group still has a member, an exited leader's orphans included."""
        return [(r, p) for r, p in self._children.items() if p.poll() is None or group_alive(p.pid)]

    def env_failure(self) -> tuple[str, int] | None:
        """The first env child whose launch exited non-zero without an eviction, with its exit code."""
        for role, proc in self._children.items():
            if role.startswith('env_') and role not in self._evicted and proc.poll() not in (None, 0):
                return role, proc.returncode
        return None

    def _note_envs(self, registry: EnvRegistry) -> None:
        self._envs.update({record.env_id: record for record in registry.envs})
        self._listed = {record.fqn for record in registry.envs}
        new = self._listed - self._env_roles.keys()
        if not new:
            return
        processes = {name: pid for name, pid in node_processes().items() if name in new}
        for role, proc in self._children.items():
            if role.startswith('env_') and processes:
                below = descendants(proc.pid)
                for name in (name for name, pid in processes.items() if pid in below):
                    self._env_roles[name] = role
                    self._node.create_subscription(Heartbeat, f'{name}/state/heartbeat', functools.partial(self._note_heartbeat, name), 10)

    def _note_heartbeat(self, env: str, heartbeat: Heartbeat) -> None:
        self._beats[env] = heartbeat.stamp.sec + heartbeat.stamp.nanosec / 1e9

    def _note_shutdown_request(self, request: ShutdownRequest) -> None:
        """Name and stop an env child the runtime gave up for its silence, or that gave itself up."""
        record = self._envs.get(request.env_id)
        role = None if record is None else self._env_roles.get(record.fqn)
        gave_up = request.reason.removeprefix(f'{GAVE_UP_REASON}: ') if request.reason.startswith(f'{GAVE_UP_REASON}: ') else None
        if record is None or role is None or role in self._evicted or (gave_up is None and request.reason != HEARTBEAT_TIMEOUT_REASON):
            return
        self._evicted.add(role)
        proc = self._children[role]
        if gave_up is None:
            silent = time.time() - self._beats.get(record.fqn, record.last_heartbeat.sec)
            why = f'was evicted after {silent:.0f} s without a heartbeat'
        else:
            why = f'gave up: {gave_up}'
        sys.stderr.write(f'arena launch: env_{record.env_id} {why}, log: {launch_log(proc.pid)}\n')
        self._swept.add(role)
        threading.Thread(target=stop, args=([proc.pid],), daemon=True).start()

    def left_empty(self) -> bool:
        """Whether an eviction took the last env, those other launches added to this runtime counted."""
        for _ in range(SPIN_CALLBACKS):
            rclpy.spin_once(self._node, timeout_sec=0)
        if not self._evicted:
            return False
        if any(role.startswith('env_') and role not in self._evicted and proc.poll() is None for role, proc in self._children.items()):
            return False
        return self.runtime() is None or all(self._env_roles.get(name) in self._evicted for name in self._listed)

    def sweep_exited(self) -> None:
        """Stop the process group of every child whose leader exited, in the background."""
        for role, proc in self._children.items():
            if role in self._swept or proc.poll() is None:
                continue
            self._swept.add(role)
            threading.Thread(target=stop, args=([proc.pid],), daemon=True).start()

    def signal_handler(self, signum: int, _frame: types.FrameType | None) -> None:
        self._signal_count += 1
        n = self._signal_count
        if n == 1:
            self.stopping = True
            os.write(self._wake, b'\0')
            if self._view is not None:
                self._view.stopping()
            sys.stderr.write(f'arena launch: stopping {len(self.alive())} child(ren), the runtime last (Ctrl-C again to escalate)\n')
            return
        snap = self.alive()
        if n == 2:
            sig, label = signal.SIGTERM, 'SIGTERM'
        elif n == 3:
            sig, label = signal.SIGKILL, 'SIGKILL'
        else:
            if self._view is not None:
                self._view.restore()
            os._exit(130)
        sys.stderr.write(f'arena launch: {label} -> {len(snap)} child(ren) (Ctrl-C again to escalate)\n')
        self._signal_pgs(snap, sig)

    def pause(self, seconds: float) -> None:
        """Sleep, but not past the first signal."""
        select.select([self._woken], [], [], seconds)

    def release(self) -> None:
        self._reaper.release()

    def cleanup(self) -> None:
        """Stop the children, then what they left behind."""
        if self._view is not None and self.alive():
            self._view.stopping(asked=self.stopping)
        self._stop_children()
        self._stop_leftovers()

    def _stop_leftovers(self) -> None:
        """SIGTERM and then SIGKILL every process still below this one, whatever group it is in, naming each, `survivors` are those that outlive that."""
        leftovers = descendants(os.getpid(), skip=(self._reaper.pid,))
        if leftovers:
            sys.stderr.write(f'arena launch: ending {len(leftovers)} process(es) the launch left behind: {_named(leftovers)}\n')
        for sig, grace in ((signal.SIGTERM, GRACE_TERM_S), (signal.SIGKILL, GRACE_KILL_S)):
            for pid in leftovers:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, sig)
            deadline = time.monotonic() + grace
            while leftovers and time.monotonic() < deadline:
                time.sleep(0.05)
                leftovers = descendants(os.getpid(), skip=(self._reaper.pid,))
        self.survivors = leftovers
        if leftovers:
            sys.stderr.write(f'arena launch: {len(leftovers)} process(es) still run: {_named(leftovers)}\n')

    def _stop_children(self) -> None:
        """Stop lockstep, then the envs and viewers and the envs the runtime spawned while the simulator runs, then the runtime, then SIGTERM and SIGKILL what is left."""
        runtime = [(r, p) for r, p in self.alive() if r == 'runtime']
        others = [(r, p) for r, p in self.alive() if r != 'runtime']
        if runtime and others:
            self.stop_lockstep()
        if others:
            self._interrupt(others)
            self._wait(others, min(ENV_STOP_S, GRACE_INT_S))
        if runtime:
            self.despawn_envs(min(ENV_STOP_S, GRACE_INT_S))
            self._interrupt(runtime)
            self._wait(runtime, GRACE_INT_S)
        snap = self.alive()
        if not snap:
            return
        sys.stderr.write('arena launch: graceful timeout, sending SIGTERM\n')
        self._signal_pgs(snap, signal.SIGTERM)
        if self._wait(snap, GRACE_TERM_S):
            return
        sys.stderr.write('arena launch: TERM timeout, sending SIGKILL\n')
        self._signal_pgs(snap, signal.SIGKILL)
        self._wait(snap, GRACE_KILL_S)

    def stop_lockstep(self) -> None:
        """Stop the runtime's lockstep, so that it steps no simulator on its way down and sim time runs while the envs stop."""
        cli = self._node.create_client(Trigger, LOCKSTEP_STOP_SERVICE)
        try:
            if cli.wait_for_service(timeout_sec=LOCKSTEP_STOP_TIMEOUT_S):
                future = cli.call_async(Trigger.Request())
                rclpy.spin_until_future_complete(self._node, future, timeout_sec=LOCKSTEP_STOP_TIMEOUT_S)
        finally:
            self._node.destroy_client(cli)

    def _registered_envs(self) -> dict[str, int]:
        """Env id of each env the runtime lists whose node is still up, by the node's name."""
        if not self._node.count_publishers(ENVS_TOPIC):
            return {}
        received: list[EnvRegistry] = []
        latched = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
        subscription = self._node.create_subscription(EnvRegistry, ENVS_TOPIC, received.append, latched)
        try:
            deadline = time.monotonic() + ENVS_READ_S
            while not received and time.monotonic() < deadline:
                rclpy.spin_once(self._node, timeout_sec=0.05)
        finally:
            self._node.destroy_subscription(subscription)
        up = self._nodes()
        return {record.fqn: record.env_id for record in received[-1].envs if record.fqn in up} if received else {}

    def _nodes(self) -> set[str]:
        return {f'{namespace.rstrip("/")}/{name}' for name, namespace in self._node.get_node_names_and_namespaces()}

    def despawn_envs(self, timeout: float) -> None:
        """Stop lockstep, despawn the envs the runtime still lists and wait until their processes ended, or until a second signal. An env without a process on this machine counts while its node answers."""
        envs = self._registered_envs()
        processes = {name: pid for name, pid in node_processes().items() if name in envs}
        probes = {name: self._node.create_client(GetParameters, f'{name}/get_parameters') for name in envs.keys() - processes.keys()}

        def up(names: Iterable[str]) -> set[str]:
            local = {name for name in names if name in processes and process_alive(processes[name])}
            return local | self._answering({name: probes[name] for name in names if name in probes})

        try:
            waiting = up(envs)
            if not waiting:
                return
            sys.stderr.write(f'arena launch: stopping {len(waiting)} env(s) of the runtime\n')
            self.stop_lockstep()
            self._request_despawn([envs[name] for name in waiting])
            deadline = time.monotonic() + timeout
            while waiting and self._signal_count < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
                waiting = up(waiting)
        finally:
            for probe in probes.values():
                self._node.destroy_client(probe)

    def _request_despawn(self, env_ids: Iterable[int]) -> None:
        cli = self._node.create_client(DespawnEnv, DESPAWN_ENV_SERVICE)
        try:
            if cli.wait_for_service(timeout_sec=ENVS_READ_S):
                for env_id in env_ids:
                    rclpy.spin_until_future_complete(self._node, cli.call_async(DespawnEnv.Request(env_id=env_id)), timeout_sec=ENVS_READ_S)
        finally:
            self._node.destroy_client(cli)

    def _answering(self, probes: Mapping[str, rclpy.client.Client]) -> set[str]:
        """The nodes that answer their probe within ENV_ANSWER_S. A killed node stays in the graph without answering."""
        calls: dict[str, rclpy.task.Future] = {}
        answered: set[str] = set()
        deadline = time.monotonic() + ENV_ANSWER_S
        while time.monotonic() < deadline:
            pending = (probes.keys() - answered) & self._nodes()
            if not pending:
                break
            for name in pending - calls.keys():
                if probes[name].service_is_ready():
                    calls[name] = probes[name].call_async(GetParameters.Request())
            rclpy.spin_once(self._node, timeout_sec=0.02)
            answered |= {name for name, call in calls.items() if call.done()}
        return answered

    def attached(self, physics: str | None) -> None:
        if self._view is not None:
            self._view.attached(physics)

    def kill(self, proc: subprocess.Popen) -> None:
        """End a child's process group at once."""
        self._signal_pgs([('', proc)], signal.SIGKILL)
        proc.wait()

    def _interrupt(self, children: Iterable[tuple[str, subprocess.Popen]]) -> None:
        """SIGINT each child once: a launch through its leader, which stops its own processes, any other child and an orphaned group through the group."""
        for role, proc in children:
            if proc.pid in self._interrupted:
                continue
            self._interrupted.add(proc.pid)
            if self._view is not None:
                self._view.interrupted(role)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                if proc.poll() is None and (role == 'runtime' or role.startswith('env_')):
                    os.kill(proc.pid, signal.SIGINT)
                else:
                    if proc.poll() is not None:
                        self._orphaned[proc.pid] = (time.monotonic(), 1)
                    os.killpg(proc.pid, signal.SIGINT)

    @staticmethod
    def _signal_pgs(children: Iterable[tuple[str, subprocess.Popen]], sig: int) -> None:
        for _, proc in children:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, sig)

    def _stop_orphans(self, children: Iterable[tuple[str, subprocess.Popen]]) -> None:
        """Signal what an exited leader left running, each of ORPHAN_SIGNALS once its delay has passed."""
        for _, proc in children:
            if proc.poll() is None or not group_alive(proc.pid):
                continue
            since, sent = self._orphaned.setdefault(proc.pid, (time.monotonic(), 0))
            if sent < len(ORPHAN_SIGNALS) and time.monotonic() - since >= ORPHAN_SIGNALS[sent][0]:
                self._orphaned[proc.pid] = (since, sent + 1)
                self._signal_pgs([('', proc)], ORPHAN_SIGNALS[sent][1])

    def _wait(self, children: Iterable[tuple[str, subprocess.Popen]], timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while any(p.poll() is None or group_alive(p.pid) for _, p in children):
            self._stop_orphans(children)
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def has_service(self, service: str) -> bool:
        return any(name == service for name, _ in self._node.get_service_names_and_types())

    def discovers(self, service: str, quiet_s: float, within_s: float) -> bool:
        return discovers(self._node, service, quiet_s, within_s, lambda: self.stopping)

    def viz_namespaces(self) -> set[str]:
        return {name[: -len(VIZ_MANIFEST_SUFFIX)] for name, _ in self._node.get_topic_names_and_types() if name.endswith(VIZ_MANIFEST_SUFFIX)}

    def get_param_string(self, node_name: str, param: str, timeout_s: float = 5.0) -> str | None:
        cli = self._node.create_client(GetParameters, f'{node_name}/get_parameters')
        try:
            if not cli.wait_for_service(timeout_sec=timeout_s):
                return None
            future = cli.call_async(GetParameters.Request(names=[param]))
            rclpy.spin_until_future_complete(self._node, future, timeout_sec=timeout_s)
            if not future.done():
                return None
            result = future.result()
            if not result or not result.values:
                return None
            return result.values[0].string_value or None
        finally:
            self._node.destroy_client(cli)


from arena_bringup import logo, overview, viz_backends
from arena_bringup.constants import SimSimulator
from arena_bringup.defaults import anon_arg, default_human, default_physics, default_sim, gz_discovery_env, resolve_overview, resolve_theme
from arena_bringup.substitutions import DEPRECATED_LAUNCH_ARGS, resolve_deprecated_args


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Forward every k:=v to both runtime and env. Supervisor-only knobs: env.n / viz / viz.* / human.steering, overview, `anon` and `viz.theme` go to the runtime and every viewer."""
    env_n = 1
    headless = False
    viz = True
    viz_set = False
    steering = 'auto'
    sim: str | None = None
    human: str | None = None
    anon = ''
    tidy = ''
    runtime_args: list[str] = []
    env_args: list[str] = []
    viz_args: dict[str, str] = {}

    kv: dict[str, str] = {}
    for arg in argv:
        if ':=' not in arg:
            env_args.append(arg)
            continue
        key, _, value = arg.partition(':=')
        kv[key] = value
    resolve_deprecated_args(kv, _warn_deprecated, {**_DEPRECATED_KNOBS, **DEPRECATED_LAUNCH_ARGS})

    for key, value in kv.items():
        arg = f'{key}:={value}'
        if key == 'env.n':
            env_n = int(value)
            continue
        if key == 'viz':
            viz_set = True
            viz = value.lower() in ('true', '1')
            continue
        if key == 'human.steering':
            steering = {'1': 'true', '0': 'false'}.get(value.lower(), value.lower())
            if steering not in ('auto', 'true', 'false'):
                sys.stderr.write(f'arena launch: human.steering must be auto|true|false, got {value!r}\n')
                raise SystemExit(2)
            continue
        if key == 'anon':
            anon = value
            continue
        if key == 'overview':
            tidy = value
            continue
        if key == 'viz.anon':
            sys.stderr.write('arena launch: anon covers every window at once, use anon:=true|false\n')
            raise SystemExit(2)
        if key.startswith('viz.'):
            viz_args[key[len('viz.') :]] = value
            continue
        if key == 'sim':
            sim = value
        elif key == 'human':
            human = value
        elif key == 'headless':
            headless = value.lower() in ('true', '1')
        runtime_args.append(arg)
        env_args.append(arg)

    if headless and not viz_set:
        viz = False

    try:
        anon = anon_arg(anon)
        shows_overview = resolve_overview(tidy)
        theme = viz_args['theme'] = resolve_theme(viz_args.get('theme', '')) if anon == 'true' else logo.theme(viz_args.get('theme', ''))
    except ValueError as exc:
        sys.stderr.write(f'arena launch: {exc}\n')
        raise SystemExit(2) from None
    runtime_args += [f'anon:={anon}', f'viz.theme:={theme}']
    viz_args['anon'] = anon

    return argparse.Namespace(
        anon=anon == 'true',
        theme=theme,
        overview=shows_overview,
        world=kv.get('world', ''),
        env_n=env_n,
        headless=headless,
        viz=viz,
        steering=steering,
        sim=sim,
        human=human,
        runtime_args=runtime_args,
        env_args=env_args,
        viz_args=viz_args,
        named=[kv[key] for key in ('world', 'robot') if kv.get(key)],
        render_shared=kv.get('sim.render.shared', ''),
    )


def env_failed(sup: Supervisor) -> int | None:
    """Exit code to end the launch with when an env child failed or an eviction left it without envs, after saying which."""
    if sup.left_empty():
        sys.stderr.write('arena launch: no env is left, shutting down\n')
        return 1
    failure = sup.env_failure()
    if failure is None:
        return None
    role, rc = failure
    sys.stderr.write(f'arena launch: {role} exited with rc={rc}, shutting down\n')
    return rc


def wait_until(
    predicate: Callable[[], bool],
    *,
    sup: Supervisor,
    runtime_proc: subprocess.Popen | None,
    label: str,
    period_s: float = 0.1,
) -> int | None:
    """None once predicate holds, else the exit code the launch ends with."""
    began = time.monotonic()
    report_s = 10
    while not predicate():
        if sup.stopping:
            return 130
        if runtime_proc is not None and runtime_proc.poll() is not None:
            sys.stderr.write(f'arena launch: runtime exited before {label} (rc={runtime_proc.returncode})\n')
            return 1
        if (rc := env_failed(sup)) is not None:
            return rc
        sup.pause(period_s)
        if time.monotonic() - began >= report_s:
            sys.stderr.write(f'arena launch: waiting for {label} ({report_s}s elapsed)\n')
            report_s += 10
    return None


def needs_pieces(physics: str | None) -> bool:
    """Whether a physics simulator collides with the cut pieces, one that is not known counts."""
    return physics in (None, SimSimulator.MUJOCO.value)


def spawn_preload(args: argparse.Namespace, sup: Supervisor, physics: str | None) -> subprocess.Popen | None:
    """Warm the asset cache once, before N envs race the same cold fetch, with the collision pieces when MuJoCo runs the physics. None without assets to fetch."""
    world = next((a.split(':=', 1)[1].partition('[')[0] for a in (*args.runtime_args, *args.env_args) if a.startswith('world:=')), None)
    sounds = 'acoustics:=arena' in args.env_args
    if not world and not sounds:
        return None
    return sup.spawn('preload', ['ros2', 'run', 'arena_simulation_setup', 'preload_world', *([world] if world else []), *(['--sounds'] if sounds else []), *([] if needs_pieces(physics) else ['--no-pieces'])])


def await_preload(preload: subprocess.Popen, sup: Supervisor) -> int | None:
    """Wait until the assets are there. Returns like `wait_until`."""
    if (rc := wait_until(lambda: preload.poll() is not None, sup=sup, runtime_proc=sup.runtime(), label='the assets')) is not None:
        return rc
    if preload.returncode != 0:
        sys.stderr.write('arena launch: preload of the assets incomplete, continuing\n')
    return None


def launch_physics(args: argparse.Namespace) -> str:
    """The physics simulator of the runtime args start."""
    given = next((a.split(':=', 1)[1] for a in args.runtime_args if a.startswith('sim.physics:=')), '')
    return given or default_physics(args.sim or default_sim())


def run(args: argparse.Namespace, sup: Supervisor) -> int:
    physics = launch_physics(args)
    preload = spawn_preload(args, sup, physics)
    attach = sup.discovers(REGISTER_ENV_SERVICE, RUNTIME_DISCOVERY_QUIET_S, RUNTIME_DISCOVERY_MAX_S)
    if sup.stopping:
        return 130
    if attach:
        if args.env_n == 0:
            sys.stderr.write(f'arena launch: a runtime is already up on this ROS domain ({REGISTER_ENV_SERVICE} answers) and env.n:=0 adds nothing to it\n')
            return 1
        if args.sim is not None:
            existing = sup.get_param_string('/arena', 'sim')
            if existing and existing != args.sim:
                sys.stderr.write(f'arena launch: sim mismatch (running: {existing}, requested: {args.sim}); shut down the runtime first\n')
                return 1
        sys.stderr.write('arena launch: attaching to existing runtime\n')
        runtime = None
        running = sup.get_param_string('/arena', 'sim.physics') or sup.get_param_string('/arena', 'sim')
        sup.attached(running)
        if preload is not None and needs_pieces(running) != needs_pieces(physics):
            sup.kill(preload)
            preload = spawn_preload(args, sup, running)
    else:
        sup.spawn(
            'runtime',
            [
                *LAUNCH,
                'arena_bringup',
                'arena_runtime.launch.py',
                *args.runtime_args,
            ],
        )
        runtime = sup.runtime()
        if (
            rc := wait_until(
                lambda: sup.has_service(REGISTER_ENV_SERVICE),
                sup=sup,
                runtime_proc=runtime,
                label='/arena/register_env',
            )
        ) is not None:
            return rc

    existing_ns = sup.viz_namespaces()
    target_count = len(existing_ns) + args.env_n

    if preload is not None and (rc := await_preload(preload, sup)) is not None:
        return rc

    for i in range(args.env_n):
        if sup.stopping:
            return 130
        sup.spawn(
            f'env_{i}',
            [
                *LAUNCH,
                'arena_runtime',
                'env.launch.py',
                *args.env_args,
            ],
        )

    if args.steering == 'auto':
        resolved_human = args.human or (default_human(args.sim) if args.sim else None)
        panel = resolved_human == 'dummy' and not args.headless
    else:
        panel = args.steering == 'true'

    if args.viz or panel:
        if (
            rc := wait_until(
                lambda: len(sup.viz_namespaces()) >= target_count,
                sup=sup,
                runtime_proc=runtime,
                label=f'{target_count} env(s)',
            )
        ) is not None:
            return rc
        for ns in sorted(sup.viz_namespaces() - existing_ns):
            if args.viz:
                for role, cmd in viz_backends.viz_commands(ns, viz_backends.env_idx_from_ns(ns), args.viz_args):
                    sup.spawn(role, cmd)
            if panel:
                sup.spawn(
                    f'human_{viz_backends.env_idx_from_ns(ns)}',
                    ['rqt', '--standalone', 'human_steering', '--args', '--ns', ns, *(['--anon'] if args.anon else ['--theme', args.theme])],
                )

    while (runtime.poll() is None if runtime is not None else sup.alive()) and not sup.stopping:
        if (rc := env_failed(sup)) is not None:
            return rc
        sup.sweep_exited()
        sup.pause(1.0)
    if runtime is not None:
        sup.cleanup()
        return runtime.returncode
    return env_failed(sup) or 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    args = parse_args(argv)
    logo.at_launch(args.anon, [args.sim or default_sim(), *args.named])

    os.environ.update(gz_discovery_env(int(os.environ.get('ROS_DOMAIN_ID', '0')), args.render_shared))
    view = overview.create(args.overview, theme=args.theme, sim=args.sim or default_sim(), physics=launch_physics(args), world=args.world.partition('[')[0], env_n=args.env_n)
    if view is None:
        return supervise(args, None)
    view.start()
    rc = 1
    try:
        rc = supervise(args, view)
    except Exception:
        view.note_exception()
        raise
    finally:
        view.close(rc)
    return rc


def supervise(args: argparse.Namespace, view: Overview | None) -> int:
    """Run the launch to its end and return its exit code."""
    rclpy.init(args=[])
    node = rclpy.create_node('arena_supervisor')
    if view is not None:
        view.watch(node)
    sup = Supervisor(node, view)

    signal.signal(signal.SIGINT, sup.signal_handler)
    signal.signal(signal.SIGTERM, sup.signal_handler)

    try:
        rc = run(args, sup)
    finally:
        sup.cleanup()
        sup.release()
        if view is not None:
            view.unwatch()
        with contextlib.suppress(Exception):
            node.destroy_node()
        with contextlib.suppress(Exception):
            rclpy.shutdown()
    return rc or int(bool(sup.survivors))


if __name__ == '__main__':
    sys.exit(main())
