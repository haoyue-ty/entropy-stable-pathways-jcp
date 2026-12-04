"""HLLE Euler Riemann flux with Davis/Einfeldt wave bounds."""

from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas
from solver.fluxes.common import from_local_flux, local_physical_flux, local_primitives, to_local_state


def local_hlle_wave_speeds(left: np.ndarray, right: np.ndarray, gas: IdealGas) -> tuple[np.ndarray, np.ndarray]:
    """Return Davis/Einfeldt lower and upper signal-speed bounds in local coordinates."""

    _, left_un, _, _, left_a, _ = local_primitives(left, gas)
    _, right_un, _, _, right_a, _ = local_primitives(right, gas)
    return np.minimum(left_un - left_a, right_un - right_a), np.maximum(left_un + left_a, right_un + right_a)


def hlle_flux(left_state: np.ndarray, right_state: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return the vectorized HLLE flux through ``normal``."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    left_flux = local_physical_flux(left, gas)
    right_flux = local_physical_flux(right, gas)
    lower, upper = local_hlle_wave_speeds(left, right, gas)
    middle = (upper[..., None] * left_flux - lower[..., None] * right_flux + (lower * upper)[..., None] * (right - left)) / (upper - lower)[..., None]
    local_flux = np.where((lower >= 0.0)[..., None], left_flux, np.where((upper <= 0.0)[..., None], right_flux, middle))
    return from_local_flux(local_flux, normal)
