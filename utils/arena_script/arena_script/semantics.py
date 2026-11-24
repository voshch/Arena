from __future__ import annotations

from collections.abc import Collection, Mapping

from arena_runtime_msgs.msg import SemanticSnapshot
from arena_simulation_setup.utils.articulation import family_members

WORLD_ENTITY_PREFIX = "world_"


def authored_name(realized: str, level_ids: Collection[str]) -> str:
    """The scenario's name of an entity or pedestrian the env publishes as `<env>/<name>[/<level>]`."""
    parts = realized.split("/")
    if len(parts) > 1 and parts[-1] in level_ids:
        return parts[-2]
    return parts[-1]


class Semantics:
    """Semantic fields of the env by authored entity name, as strings the judge compares."""

    def __init__(self) -> None:
        self._entities: dict[str, Mapping[str, str]] = {}
        self._by_level: tuple[frozenset[str], dict[str, Mapping[str, str]]] = (frozenset(), {})

    def update(self, msg: SemanticSnapshot) -> None:
        self._entities = {
            state.entity: {
                **{name: "true" if value else "false" for name, value in zip(state.predicate_names, state.predicate_values, strict=True)},
                **{name: str(float(value)) for name, value in zip(state.continuous_names, state.continuous_values, strict=True)},
                **dict(zip(state.discrete_names, state.discrete_values, strict=True)),
            }
            for state in msg.entities
        }
        self._by_level = (self._by_level[0], self._index(self._by_level[0]))

    def _index(self, level_ids: frozenset[str]) -> dict[str, Mapping[str, str]]:
        index: dict[str, dict[str, str]] = {}
        for realized, fields in self._entities.items():
            bare = authored_name(realized, level_ids)
            for name in {realized, realized.partition("/")[2] or realized, bare, bare.removeprefix(WORLD_ENTITY_PREFIX)}:
                index.setdefault(name, {}).update(fields)
        return dict(index)

    def _fields(self, entity: str, level_ids: frozenset[str]) -> Mapping[str, str] | None:
        if self._by_level[0] != level_ids:
            self._by_level = (level_ids, self._index(level_ids))
        return self._by_level[1].get(entity)

    def field(self, entity: str, field: str, level_ids: frozenset[str]) -> str | None:
        fields = self._fields(entity, level_ids)
        return None if fields is None else fields.get(field)

    def family(self, entity: str, family: str, level_ids: frozenset[str]) -> dict[str, str] | None:
        fields = self._fields(entity, level_ids)
        return None if fields is None else family_members(fields, family)

    def holding(self, robots: Mapping[str, str], level_ids: frozenset[str]) -> dict[str, frozenset[str]] | None:
        """The objects each robot holds by its sample name, `robots` mapping sample names to entity names, None when the env measures no holding."""
        held = {name: value for name, entity in robots.items() if (value := self.field(entity, "holding", level_ids)) is not None}
        if not held:
            return None
        return {name: frozenset(item for item in value.split(",") if item) for name, value in held.items()}
