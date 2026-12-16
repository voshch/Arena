from __future__ import annotations

import asyncio
import contextlib
import shutil
import typing
import uuid

import pytest
import yaml
from arena_runtime.env.episode_node import EpisodeNode
from arena_runtime.humans.dummy import DummyHumanSimulator

TIMEOUT = 60.0


class RecordingHuman(DummyHumanSimulator):
    """The dummy human simulator recording the stimuli and semantic changes it is handed."""

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)
        self.stimuli: list[tuple[int | str, str, float]] = []
        self.changes: list[tuple[str, str, str]] = []
        self.outcomes: dict[str, object] = {}

    async def notify_stimulus(self, agent: int | str, stimulus: str, intensity: float) -> bool:
        self.stimuli.append((agent, stimulus, intensity))
        outcome = self.outcomes.get(str(agent), True)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, asyncio.Event):
            await outcome.wait()
        return bool(outcome)

    def notify_semantic_change(self, entity: str, field: str, value: str) -> None:
        self.changes.append((entity, field, value))


class RecordingEpisodeNode(EpisodeNode):
    async def _build_human_simulator(self, realizer: typing.Any) -> RecordingHuman:
        return RecordingHuman(
            node=self,
            namespace=self._namespace,
            simulator=self._simulator,
            realizer=realizer,
            acoustics=self._acoustics_simulator,
            robots_visible=self.conf.Human.ROBOTS_VISIBLE.value,
        )


async def on_running_env(body: typing.Callable[[typing.Any, typing.Any], typing.Awaitable[None]], *, recording: bool = False, **params: object) -> None:
    """A real EpisodeNode set up on the dummy sim of a real ArenaRuntimeNode, `params` overriding its parameters."""
    import rclpy.parameter

    from arena_runtime.testing.env_host import arena_on_dummy, release_node

    async with arena_on_dummy(on_taken=pytest.skip) as rig:
        values: dict[str, object] = {
            "env_id": rig.env_id,
            "world": "map_empty",
            "sim": "dummy",
            "human": "dummy",
            "acoustics": "none",
            "task.episode.auto_reset": False,
            **params,
        }
        overrides = [rclpy.parameter.Parameter(name, value=value) for name, value in values.items()]
        env = (RecordingEpisodeNode if recording else EpisodeNode)(namespace=f"/{rig.namespace}", parameter_overrides=overrides)
        rig.executor.add_node(env)
        try:
            await asyncio.wait_for(env.setup(), TIMEOUT)
            env.trigger_activate()
            try:
                await body(env, rig)
            finally:
                await asyncio.wait_for(env.teardown(), TIMEOUT)
        finally:
            rig.executor.remove_node(env)
            release_node(env)


async def start_episode(env: typing.Any) -> asyncio.Task:
    """Run an episode of a never finishing fake task and return once it is RUNNING."""
    import arena_runtime_msgs.msg

    episode = asyncio.ensure_future(env._run_episode())
    for _ in range(600):
        if env._episodes.current.outcome_state == arena_runtime_msgs.msg.EpisodeRecord.RUNNING:
            return episode
        await asyncio.sleep(0.1)
    raise AssertionError("the episode never started running")


class Placer:
    """Publishes the map to base_link transform of each placed robot, the way a simulator would."""

    def __init__(self, env: typing.Any, rig: typing.Any) -> None:
        import tf2_ros

        self._env = env
        self._rig = rig
        self._broadcaster = tf2_ros.TransformBroadcaster(rig.probe)
        self._poses: dict[str, typing.Any] = {}
        self._managers: dict[str, typing.Any] = {}
        self._timer = rig.probe.create_timer(0.05, self._publish)

    def _publish(self) -> None:
        import geometry_msgs.msg

        for name, pose in list(self._poses.items()):
            transform = geometry_msgs.msg.TransformStamped()
            transform.header.stamp = self._env.sim_time.to_msg()
            transform.header.frame_id = "map"
            transform.child_frame_id = self._managers[name].frame("base_link").raw()
            transform.transform.translation.x = pose.position.x
            transform.transform.translation.y = pose.position.y
            transform.transform.rotation.z = pose.orientation.z
            transform.transform.rotation.w = pose.orientation.w
            self._broadcaster.sendTransform(transform)

    async def place(self, model: str, name: str, x: float, y: float) -> None:
        from arena_runtime.env.adapters import ResetContext
        from arena_runtime.testing.env_host import spawn_robot

        if name not in self._managers:
            self._managers[name] = await spawn_robot(self._env, self._rig, model, name, {"mobile.adapter": "none"})
        self.move(name, x, y)
        if not self._managers[name].placed:
            import random

            await self._managers[name].reset(ResetContext(rng=random.Random(0)))

    def move(self, name: str, x: float, y: float) -> None:
        from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

        self._poses[name] = self._env._realizer.realize(Pose(Position(x, y), Orientation.identity()))

    def stop(self) -> None:
        self._rig.probe.destroy_timer(self._timer)


CABINET_LINKS = {
    "body": [[-0.5, 0.5], [-0.3, 0.3], [0.0, 1.0]],
    "door": [[-0.5, 0.5], [-0.32, -0.3], [0.0, 0.5]],
    "drawer": [[-0.45, 0.45], [-0.3, 0.25], [0.6, 0.8]],
}
CABINET = {
    "links": {"body": ["body"], "door": ["door"], "drawer": ["drawer"], "knob": []},
    "joints": [
        {"name": "door", "type": "revolute", "parent": "body", "child": "door", "origin": [0.5, -0.3, 0.0], "axis": [0, 0, 1], "limit": [0.0, 1.6]},
        {"name": "drawer", "type": "prismatic", "parent": "body", "child": "drawer", "axis": [0, -1, 0], "limit": [0.0, 0.4], "velocity": 0.2},
        {"name": "knob", "type": "continuous", "parent": "door", "child": "knob", "origin": [0.0, -0.32, 0.25], "axis": [0, 1, 0]},
    ],
    "states": {"closed": {"door": 0.0, "drawer": 0.0}, "open": {"door": 1.5, "drawer": 0.4}},
    "swept": [[-0.5, 0.52], [-1.32, 0.3], [0.0, 1.0]],
}


@contextlib.contextmanager
def installed_cabinet() -> typing.Iterator[str]:
    """An articulated cabinet in the local asset root, the model name unique per call."""
    from arena_simulation_setup.tree import local_root

    cabinet = local_root() / "Kitchen" / "Object" / f"Cabinet{uuid.uuid4().hex[:8]}"
    for link, box in CABINET_LINKS.items():
        (cabinet / "links" / link).mkdir(parents=True)
        (cabinet / "links" / link / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": box}))
    (cabinet / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": CABINET_LINKS["body"], "articulation": CABINET}))
    try:
        yield f"Kitchen/{cabinet.name}"
    finally:
        shutil.rmtree(cabinet)


async def spawn_cabinet(env, model: str) -> str:
    import arena_runtime_msgs.srv

    request = arena_runtime_msgs.srv.SpawnStatic.Request(model=model, use_pose=False)
    response = await env._cb_spawn_static(request, arena_runtime_msgs.srv.SpawnStatic.Response())
    assert response.success, response.error_msg
    return response.id.removeprefix(f"{env._realizer.prefix()}/")
