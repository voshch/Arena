"""Body pose of a pedestrian on the wire as semantic angles or as joint positions of its RViz body."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence

import numpy as np
from arena_simulation_setup.shared.body import DEFAULT_STANCE, body_to_semantic, load_stance, semantic_to_body

from .urdf import body_positions


@functools.cache
def _stance(model_uri: str) -> Mapping[str, np.ndarray]:
    """Stance of a ped model, the default one when its rig file is rejected."""
    try:
        return load_stance(model_uri)
    except (OSError, ValueError):
        return DEFAULT_STANCE


def wire_rotations(joints: Sequence[str], rotations: np.ndarray) -> dict[str, tuple[float, float, float, float]]:
    """Local x y z w rotation of each posed joint, rows with a NaN quaternion keep their stance."""
    posed = np.asarray(~np.isnan(rotations).any(axis=1)).tolist()
    return {joint: (row[0], row[1], row[2], row[3]) for joint, row, keep in zip(joints, rotations.tolist(), posed, strict=True) if keep}


def wire_angles(joints: Sequence[str], rotations: np.ndarray, model_uri: str) -> dict[str, float]:
    """The semantic angles of a body pose, the digits included."""
    return body_to_semantic(wire_rotations(joints, rotations), _stance(model_uri))


def ped_positions(joints: Sequence[str], rotations: np.ndarray, root_offset: Sequence[float], body_id: str) -> dict[str, float]:
    """Joint positions of a ped's RViz body from its body pose."""
    return body_positions(body_id, wire_rotations(joints, rotations), tuple(root_offset))


def semantic_positions(angles: Mapping[str, float], model_uri: str, body_id: str) -> dict[str, float]:
    """Joint positions of an RViz body posed by semantic angles over a ped model's stance."""
    return body_positions(body_id, semantic_to_body(angles, _stance(model_uri)))
