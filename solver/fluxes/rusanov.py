"""Local Lax-Friedrichs (Rusanov) startup flux."""

from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas, conservative_to_primitive, normal_flux, sound_speed


def rusanov_flux(
    left_state: np.ndarray, right_state: np.ndarray, normal: np.ndarray, gas: IdealGas
) -> np.ndarray:
    """Return a vectorized local Lax-Friedrichs flux through ``normal``."""

    normal = np.asarray(normal, dtype=float)
    left = np.asarray(left_state, dtype=float)
    right = np.asarray(right_state, dtype=float)
    if normal.shape[-1:] != (2,):
        raise ValueError("normal must have final axis of length two")
    normal = np.broadcast_to(normal, left.shape[:-1] + (2,))
    left_primitive = conservative_to_primitive(left, gas)
    right_primitive = conservative_to_primitive(right, gas)
    left_speed = np.abs(left_primitive[..., 1] * normal[..., 0] + left_primitive[..., 2] * normal[..., 1]) + sound_speed(left, gas)
    right_speed = np.abs(right_primitive[..., 1] * normal[..., 0] + right_primitive[..., 2] * normal[..., 1]) + sound_speed(right, gas)
    maximum_speed = np.maximum(left_speed, right_speed)[..., None]
    return 0.5 * (normal_flux(left, normal, gas) + normal_flux(right, normal, gas)) - 0.5 * maximum_speed * (right - left)
