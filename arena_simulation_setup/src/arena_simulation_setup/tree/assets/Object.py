from __future__ import annotations

import copy
from functools import cached_property, lru_cache
from pathlib import Path

import attrs
import yaml

from arena_assets.hulls import Shape
from arena_simulation_setup.tree import (
    DomainAssetIdentifier,
    DynamicPaths,
    NetResolver,
    PathView,
)
from arena_simulation_setup.utils.affordance import AffordanceSlot, Volume, placed_slots, structure_affordances
from arena_simulation_setup.utils.articulation import Articulation, Box, structure_articulation
from arena_simulation_setup.utils.models import ModelWrapper
from arena_simulation_setup.utils.models.model_loader import (
    ModelProvider_OBJ,
    ModelProvider_SDF,
    ModelProvider_USD,
)


@lru_cache(maxsize=4096)
def _parsed(path: Path, mtime_ns: int, size: int) -> dict | None:
    return yaml.safe_load(path.read_text())


class ObjectView(PathView):
    """View around a resolved Object asset directory.

    Exposes typed accessors over the asset contents (model + bounds), keeping
    asset-format details out of consumers. Mirrors the Map/ScenarioView/World
    pattern used elsewhere in the tree.
    """

    @cached_property
    def model(self) -> ModelWrapper:
        return ModelWrapper(
            self.path.name,
            {
                **ModelProvider_USD.asdict(self.path, self.path.name),
                **ModelProvider_SDF.asdict(self.path, self.path.name),
                **ModelProvider_OBJ.asdict(self.path, self.path.name),
            },
        )

    @cached_property
    def annotation(self) -> dict | None:
        """Parsed annotation.yaml contents, or None if absent. The file is parsed again only when its date or size changed."""
        ann_path = self.path / 'annotation.yaml'
        try:
            stat = ann_path.stat()
        except FileNotFoundError:
            return None
        return copy.deepcopy(_parsed(ann_path, stat.st_mtime_ns, stat.st_size))

    @cached_property
    def collision(self) -> Shape:
        """How closely the pieces it collides as follow its mesh, `collision:` in the annotation, exact by default."""
        return Shape((self.annotation or {}).get('collision', Shape.EXACT))

    @cached_property
    def affordances(self) -> list[AffordanceSlot]:
        """Placed affordance slots in the obstacle-local frame, empty when unannotated."""
        return placed_slots((self.annotation or {}).get('affordances') or {})

    @cached_property
    def volumes(self) -> list[Volume]:
        """Place volumes in the object frame or their link's, empty when unannotated."""
        return structure_affordances((self.annotation or {}).get('affordances') or {}).place

    @cached_property
    def articulation(self) -> Articulation | None:
        """The links, joints and states of an articulated object, its root weighing what the links leave of its `mass`, None for a rigid one."""
        articulation = structure_articulation((self.annotation or {}).get('articulation'))
        if articulation is None or self.mass is None:
            return articulation
        return articulation.with_total(self.mass)

    @cached_property
    def mass(self) -> float | None:
        """Mass in kg of a loose object, the total of an articulated one, None for one that stays where it is placed."""
        mass = (self.annotation or {}).get('mass')
        if mass is None:
            return None
        if isinstance(mass, bool) or not isinstance(mass, (int, float)) or not mass > 0:
            raise ValueError(f"object {self.path} annotates mass {mass!r}, a positive number of kg")
        return float(mass)

    @cached_property
    def of_interest(self) -> bool:
        """Whether the object is loose or articulated, so its pose matters to whoever acts on it."""
        return self.mass is not None or self.articulation is not None

    def link(self, name: str) -> ObjectView:
        """The static object bundle of one link, its geometry in the model frame."""
        path = self.path / 'links' / name
        if not path.is_dir():
            links = sorted(child.name for child in path.parent.iterdir() if child.is_dir()) if path.parent.is_dir() else []
            raise FileNotFoundError(f"object {self.path} has no link bundle {name!r}, links: {', '.join(links) or 'none'}")
        return ObjectView(path)

    @cached_property
    def extent(self) -> Box | None:
        """Annotated box in the obstacle-local frame, swept over every joint value for an articulated object, None without one."""
        ann = self.annotation
        if ann is None:
            return None
        swept = (ann.get('articulation') or {}).get('swept')
        box = swept if swept is not None else ann.get('bounding_box')
        if box is None:
            return None
        (min_x, max_x), (min_y, max_y), (min_z, max_z) = box
        return (float(min_x), float(max_x)), (float(min_y), float(max_y)), (float(min_z), float(max_z))

    @cached_property
    def bounds(self) -> list[tuple[float, float]] | None:
        """2D footprint corners of `extent` in obstacle-local frame (pre-rotation), None without one."""
        if self.extent is None:
            return None
        (min_x, max_x), (min_y, max_y), _ = self.extent
        return [(min_x, min_y), (min_x, max_y), (max_x, max_y), (max_x, min_y)]

    @cached_property
    def bbox(self) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        """3D bounding box as (size, center) in obstacle-local frame, or None if
        annotation.yaml is absent or lacks a bounding_box."""
        ann = self.annotation
        if ann is None:
            return None
        bbox = ann.get('bounding_box')
        if bbox is None:
            return None
        (min_x, max_x), (min_y, max_y), (min_z, max_z) = bbox
        size = (max_x - min_x, max_y - min_y, max_z - min_z)
        center = ((min_x + max_x) / 2, (min_y + max_y) / 2, (min_z + max_z) / 2)
        return size, center


@attrs.define(eq=False, hash=False)
class ObjectIdentifier(DomainAssetIdentifier[ObjectView]):
    """Represents an identifier referencing a 3D model asset."""

    _asset_type = 'Object'

    def load(self, path: Path, /, **kwargs: object) -> ObjectView:
        del kwargs  # unused
        return ObjectView(path)


ObjectIdentifier.use(*DynamicPaths.as_resolvers(ObjectIdentifier))
ObjectIdentifier.use(*NetResolver.all(ObjectIdentifier))
