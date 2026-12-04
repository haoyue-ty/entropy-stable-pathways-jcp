"""HLLC Euler Riemann flux with contact-wave restoration."""

from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas
from solver.fluxes.common import from_local_flux, local_physical_flux, local_primitives, to_local_state
from solver.fluxes.hlle import local_hlle_wave_speeds


def _star_state(state: np.ndarray, speed: np.ndarray, contact_speed: np.ndarray, pressure_star: np.ndarray, gas: IdealGas) -> np.ndarray:
    rho, un, ut, pressure, _, _ = local_primitives(state, gas)
    energy = state[..., 3]
    rho_star = rho * (speed - un) / (speed - contact_speed)
    energy_star = ((speed - un) * energy - pressure * un + pressure_star * contact_speed) / (speed - contact_speed)
    return np.stack((rho_star, rho_star * contact_speed, rho_star * ut, energy_star), axis=-1)


def hllc_flux(left_state: np.ndarray, right_state: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return the vectorized HLLC flux through ``normal``."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    left_flux = local_physical_flux(left, gas)
    right_flux = local_physical_flux(right, gas)
    lower, upper = local_hlle_wave_speeds(left, right, gas)
    rho_l, un_l, _, pressure_l, _, _ = local_primitives(left, gas)
    rho_r, un_r, _, pressure_r, _, _ = local_primitives(right, gas)
    denominator = rho_l * (lower - un_l) - rho_r * (upper - un_r)
    contact = (pressure_r - pressure_l + rho_l * un_l * (lower - un_l) - rho_r * un_r * (upper - un_r)) / denominator
    pressure_star = pressure_l + rho_l * (lower - un_l) * (contact - un_l)
    left_star_flux = left_flux + lower[..., None] * (_star_state(left, lower, contact, pressure_star, gas) - left)
    right_star_flux = right_flux + upper[..., None] * (_star_state(right, upper, contact, pressure_star, gas) - right)
    local_flux = np.where(
        (lower >= 0.0)[..., None],
        left_flux,
        np.where((contact >= 0.0)[..., None], left_star_flux, np.where((upper > 0.0)[..., None], right_star_flux, right_flux)),
    )
    return from_local_flux(local_flux, normal)
