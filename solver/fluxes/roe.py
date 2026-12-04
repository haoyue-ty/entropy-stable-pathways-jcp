"""Roe Euler Riemann flux with Harten-Hyman acoustic entropy correction."""

from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas
from solver.fluxes.common import from_local_flux, local_physical_flux, local_primitives, to_local_state


def _entropy_absolute(eigenvalue: np.ndarray, left_edge: np.ndarray, right_edge: np.ndarray) -> np.ndarray:
    """Apply the Harten-Hyman quadratic correction when an acoustic fan crosses zero."""

    delta = np.maximum(right_edge - left_edge, 0.0)
    absolute = np.abs(eigenvalue)
    safe_delta = np.where(delta > 0.0, delta, 1.0)
    corrected = 0.5 * (eigenvalue * eigenvalue / safe_delta + delta)
    return np.where((delta > 0.0) & (absolute < delta), corrected, absolute)


def roe_flux(left_state: np.ndarray, right_state: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return the vectorized Roe flux through ``normal`` without positivity fallback."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    left_flux = local_physical_flux(left, gas)
    right_flux = local_physical_flux(right, gas)
    rho_l, un_l, ut_l, pressure_l, sound_l, enthalpy_l = local_primitives(left, gas)
    rho_r, un_r, ut_r, pressure_r, sound_r, enthalpy_r = local_primitives(right, gas)
    sqrt_l = np.sqrt(rho_l)
    sqrt_r = np.sqrt(rho_r)
    weight = sqrt_l + sqrt_r
    un = (sqrt_l * un_l + sqrt_r * un_r) / weight
    ut = (sqrt_l * ut_l + sqrt_r * ut_r) / weight
    enthalpy = (sqrt_l * enthalpy_l + sqrt_r * enthalpy_r) / weight
    sound_squared = (gas.gamma - 1.0) * (enthalpy - 0.5 * (un * un + ut * ut))
    if np.any(sound_squared <= 0.0):
        raise ValueError("Roe-averaged sound speed must be positive")
    sound = np.sqrt(sound_squared)
    rho_average = sqrt_l * sqrt_r
    delta_rho = rho_r - rho_l
    delta_un = un_r - un_l
    delta_ut = ut_r - ut_l
    delta_pressure = pressure_r - pressure_l
    alpha_minus = (delta_pressure - rho_average * sound * delta_un) / (2.0 * sound_squared)
    alpha_contact = delta_rho - delta_pressure / sound_squared
    alpha_shear = rho_average * delta_ut
    alpha_plus = (delta_pressure + rho_average * sound * delta_un) / (2.0 * sound_squared)
    lambda_minus = _entropy_absolute(un - sound, un_l - sound_l, un_r - sound_r)
    lambda_contact = np.abs(un)
    lambda_shear = np.abs(un)
    lambda_plus = _entropy_absolute(un + sound, un_l + sound_l, un_r + sound_r)
    kinetic = 0.5 * (un * un + ut * ut)
    r_minus = np.stack((np.ones_like(un), un - sound, ut, enthalpy - un * sound), axis=-1)
    r_contact = np.stack((np.ones_like(un), un, ut, kinetic), axis=-1)
    r_shear = np.stack((np.zeros_like(un), np.zeros_like(un), np.ones_like(un), ut), axis=-1)
    r_plus = np.stack((np.ones_like(un), un + sound, ut, enthalpy + un * sound), axis=-1)
    dissipation = (
        (lambda_minus * alpha_minus)[..., None] * r_minus
        + (lambda_contact * alpha_contact)[..., None] * r_contact
        + (lambda_shear * alpha_shear)[..., None] * r_shear
        + (lambda_plus * alpha_plus)[..., None] * r_plus
    )
    return from_local_flux(0.5 * (left_flux + right_flux - dissipation), normal)
