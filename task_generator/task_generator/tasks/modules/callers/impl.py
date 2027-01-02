import math
import typing
from collections.abc import Sequence

import numpy as np
from arena_simulation_setup.shared import DynamicObstacle, Position, Sound
from arena_simulation_setup.shared.semantics import parse_semantics

from task_generator.tasks.modules import TM_Module, TM_ModuleKwargs
from task_generator.tasks.modules.callers import CallersParams
from task_generator.tasks.modules.callers.logic import Voices

CALLOUT_PREFIX = "callout_"
CALLOUT_HEIGHT_M = 0.5
NO_BUDGET_S = -1.0  # find_s of a missed person without an episode timeout


class Mod_Callers(TM_Module):
    """Lets the scenario's callers call, hear the robots' call-outs and answer them."""

    def __init__(self, **kwargs: typing.Unpack[TM_ModuleKwargs]) -> None:
        super().__init__(**kwargs)
        self._params = CallersParams(self.node, namespace=self.namespace())
        self._voices: Voices | None = None
        self._sounds: list[Sound] = []
        self._persons: list[str] = []
        self._t0: float | None = None
        self._stop_hearing = self._ctx.environment_manager.on_person_heard(self._on_heard)

    def teardown(self) -> None:
        if self._stop_hearing is not None:
            self._stop_hearing()
        self._forget()

    def _forget(self) -> None:
        for person in self._persons:
            self._ctx.simulator.detach_semantics(self._entity(person))
        self._voices = None
        self._sounds = []
        self._persons = []
        self._t0 = None

    def _entity(self, name: str) -> str:
        return self._ctx.realizer.prefix(name)

    def before_reset(self) -> None:
        self._forget()

    def after_reset(self) -> None:
        self._forget()
        scenario = self._task.scenario
        if scenario is None or not scenario.callers:
            return
        hear = self._stop_hearing is not None and self._ctx.conf.PEDESTRIANS_HEAR.value
        if not hear and any(caller.answer_delay_s is not None for caller in scenario.callers):
            raise ValueError("the scenario's callers answer call-outs, which needs human:=arena, acoustics:=arena and auditory.pedestrian_listeners.enabled:=true")
        self._sounds = [self._callout(robot.name, robot.base_frame) for robot in self._ctx.robots.values()]
        self._persons = [caller.person for caller in scenario.callers]
        timeout = self._ctx.conf.TIMEOUT.value
        budget = timeout if math.isfinite(timeout) else NO_BUDGET_S
        for person in self._persons:
            self._ctx.simulator.attach_semantics("caller", self._entity(person), parse_semantics([{"preset": "caller", "params": {"budget_s": budget}}]))
        self._voices = Voices(
            callers=scenario.callers,
            callouts=[sound.name for sound in self._sounds],
            draws={human.name: self._draws(human) for human in scenario.humans},
            callout_s=self._params.CALLOUT_S.value,
            callout_every_s=self._params.CALLOUT_EVERY_S.value,
        )

    def _draws(self, person: DynamicObstacle) -> np.random.Generator:
        """The person's own random stream, the same in every scenario that has them at this spot of the world."""
        spot = person.pose.position
        return self._ctx.conf.RNG.stream("modules", "callers", self._ctx.world_manager.loaded_world, person.name, f"{spot.x:.3f}", f"{spot.y:.3f}")

    def _callout(self, robot: str, frame: str) -> Sound:
        return Sound(
            name=f"{CALLOUT_PREFIX}{robot}",
            asset_id=self._params.CALLOUT_ASSET.value,
            frame=frame,
            offset=Position(0.0, 0.0, CALLOUT_HEIGHT_M),
            semantics=parse_semantics([{"preset": "sound", "params": {"sounding": False, "volume_db": self._params.CALLOUT_DB.value}}]),
        )

    def episode_sounds(self) -> Sequence[Sound]:
        return self._sounds

    def _on_heard(self, person: str, source: str, audible: bool) -> None:
        if self._voices is None or not audible:
            return
        for sound in self._sounds:
            if source == self._entity(sound.name):
                self._voices.hear(person, sound.name)

    async def tick(self) -> None:
        if self._voices is None:
            return
        now = self.node.sim_time.to_seconds()
        if self._t0 is None:
            self._t0 = now
        on = {(snap.entity, field) for snap in self._ctx.simulator.semantics_snapshot() for field, value in snap.predicates.items() if value}
        owned = [*(sound.name for sound in self._sounds), *(caller.sound for caller in self._voices.callers)]
        wanted = self._voices.tick(
            now - self._t0,
            sounding={name for name in owned if (self._entity(name), "sounding") in on},
            found={person for person in self._persons if (self._entity(person), "found") in on},
        )
        for names, field, active in ((owned, "sounding", wanted.sounding), (self._persons, "answering", wanted.answering)):
            for name in names:
                if (name in active) != ((self._entity(name), field) in on):
                    self._ctx.simulator.set_semantic_value(self._entity(name), field, "true" if name in active else "false")
