"""Boundary-state utilities for body-fitted Euler meshes."""

from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas, conservative_to_primitive, primitive_to_conservative


def reflect_slip_state(state: np.ndarray, outward_normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return a ghost state with velocity reflected through a unit wall normal."""

    normal = np.asarray(outward_normal, dtype=float)
    primitive = conservative_to_primitive(state, gas).copy()
    if normal.shape[-1:] != (2,):
        raise ValueError("outward_normal must have final axis of length two")
    normal = np.broadcast_to(normal, primitive.shape[:-1] + (2,))
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(length == 0.0):
        raise ValueError("outward_normal must be nonzero")
    normal = normal / length
    normal_velocity = primitive[..., 1] * normal[..., 0] + primitive[..., 2] * normal[..., 1]
    primitive[..., 1] -= 2.0 * normal_velocity * normal[..., 0]
    primitive[..., 2] -= 2.0 * normal_velocity * normal[..., 1]
    return primitive_to_conservative(primitive, gas)
