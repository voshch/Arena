"""The mesh files an object model is drawn with and collides with."""

from __future__ import annotations

from pathlib import Path

from arena_assets.hulls import obj_collision_file, sdf_collision_files, sdf_meshes
from arena_simulation_setup.utils.models import Model, ModelType

MESH_MODEL_TYPES = (ModelType.SDF, ModelType.OBJ)


def visual_meshes(model: Model) -> list[tuple[str, Path]]:
    """(visual name, mesh file) of an SDF or OBJ model, empty for any other."""
    if model.path is None:
        return []
    if model.type is ModelType.OBJ:
        return [('visual', model.path)]
    return sdf_meshes(model.description, model.path.parent, 'visual') if model.type is ModelType.SDF else []


def collision_meshes(model: Model) -> list[Path]:
    """Mesh files an SDF or OBJ model collides with, its own collider before what it is drawn with."""
    if model.path is None:
        return []
    if model.type is ModelType.OBJ:
        return [obj_collision_file(model.path)]
    return sdf_collision_files(model.description, model.path.parent) if model.type is ModelType.SDF else []
