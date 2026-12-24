"""The pedestrians of one engine frame as columns, messages only for the rows that need one."""

from __future__ import annotations

from collections.abc import Sequence

import attrs
import numpy as np
from arena_people_msgs.msg import Gesture, Pedestrian, PedestrianFrame
from std_msgs.msg import Header


def _taken[T](column: list[T], rows: Sequence[int]) -> list[T]:
    return [column[row] for row in rows]


@attrs.define(eq=False)
class Crowd:
    """One entry per pedestrian in every column, `gestures` and `resting` (on a seat or bed) by row."""

    header: Header
    id: list[int]
    name: list[str]
    agent_type: list[str]
    interaction: list[str | None]  # the name `BaseHumanSimulator._interaction` gives it
    position: np.ndarray  # (N, 3)
    orientation: np.ndarray  # (N, 4) x y z w
    linear: np.ndarray  # (N, 3)
    animation_state: list[int]
    gait_phase: np.ndarray
    gait_cadence: np.ndarray
    radius: np.ndarray
    interaction_id: list[int]
    interaction_type: list[int]
    gestures: dict[int, list[Gesture]] = attrs.field(factory=dict)
    resting: frozenset[int] = frozenset()
    published: PedestrianFrame | None = None  # what `publish_crowd` sent of it

    @classmethod
    def empty(cls, frame_id: str) -> Crowd:
        none = np.zeros(0)
        return cls(Header(frame_id=frame_id), [], [], [], [], np.zeros((0, 3)), np.zeros((0, 4)), np.zeros((0, 3)), [], none, none, none, [], [])

    def __len__(self) -> int:
        return len(self.id)

    def same_as(self, other: Crowd) -> bool:
        """Whether both hold the same pedestrians in the same state at the same stamp."""
        return (
            self.header == other.header
            and (self.id, self.name, self.agent_type, self.interaction, self.animation_state) == (other.id, other.name, other.agent_type, other.interaction, other.animation_state)
            and (self.interaction_id, self.interaction_type, self.gestures, self.resting) == (other.interaction_id, other.interaction_type, other.gestures, other.resting)
            and all(np.array_equal(getattr(self, column), getattr(other, column)) for column in ("position", "orientation", "linear", "gait_phase", "gait_cadence", "radius"))
        )

    def select(self, rows: Sequence[int]) -> Crowd:
        """The crowd of these rows only, itself when that is all of them."""
        if len(rows) == len(self):
            return self
        index = np.asarray(rows, dtype=np.intp)
        return Crowd(
            header=self.header,
            id=_taken(self.id, rows),
            name=_taken(self.name, rows),
            agent_type=_taken(self.agent_type, rows),
            interaction=_taken(self.interaction, rows),
            position=self.position[index],
            orientation=self.orientation[index],
            linear=self.linear[index],
            animation_state=_taken(self.animation_state, rows),
            gait_phase=self.gait_phase[index],
            gait_cadence=self.gait_cadence[index],
            radius=self.radius[index],
            interaction_id=_taken(self.interaction_id, rows),
            interaction_type=_taken(self.interaction_type, rows),
            gestures={i: self.gestures[row] for i, row in enumerate(rows) if row in self.gestures},
            resting=frozenset(i for i, row in enumerate(rows) if row in self.resting),
        )

    def messages(self, rows: Sequence[int]) -> list[Pedestrian]:
        """These rows as new messages."""
        out: list[Pedestrian] = []
        for row in rows:
            ped = Pedestrian(name=self.name[row], id=self.id[row], animation_state=self.animation_state[row], agent_type=self.agent_type[row], interaction_id=self.interaction_id[row], interaction_type=self.interaction_type[row])
            p, o, v = ped.pose.position, ped.pose.orientation, ped.twist.linear
            p.x, p.y, p.z = self.position[row].tolist()
            o.x, o.y, o.z, o.w = self.orientation[row].tolist()
            v.x, v.y, v.z = self.linear[row].tolist()
            ped.gait_phase, ped.gait_cadence, ped.radius = float(self.gait_phase[row]), float(self.gait_cadence[row]), float(self.radius[row])
            ped.gestures = list(self.gestures.get(row, ()))
            out.append(ped)
        return out

    @property
    def pedestrians(self) -> list[Pedestrian]:
        return self.messages(range(len(self)))
