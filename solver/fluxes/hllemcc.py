"""Kemm (2018) HLLEMCC numerical flux for two-dimensional ideal-gas Euler.

The implementation follows the paper's Eq. 14--22 construction with the
original Einfeldt HLLEM correction (Eq. 15), not the alternate Roe-eigenvalue
coefficient in Eq. 16.  The directional Mach-number average is the project's
pre-production protocol completion: both normal velocity and sound speed use
the same Roe mean as the Rankine--Hugoniot residual.  Kemm does not uniquely
specify that averaging convention.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from solver.core.euler import IdealGas
from solver.fluxes.common import from_local_flux, local_physical_flux, local_primitives, to_local_state


HLLEMCC_ALPHA: Final[float] = 0.33
HLLEMCC_BETA: Final[float] = 0.33
HLLEMCC_EPSILON: Final[float] = 0.01


def _roe_average(
    left: np.ndarray,
    right: np.ndarray,
    gas: IdealGas,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Roe density, normal/tangential velocity, enthalpy, and sound speed."""

    rho_l, un_l, ut_l, _, _, enthalpy_l = local_primitives(left, gas)
    rho_r, un_r, ut_r, _, _, enthalpy_r = local_primitives(right, gas)
    sqrt_l = np.sqrt(rho_l)
    sqrt_r = np.sqrt(rho_r)
    weight = sqrt_l + sqrt_r
    un = (sqrt_l * un_l + sqrt_r * un_r) / weight
    ut = (sqrt_l * ut_l + sqrt_r * ut_r) / weight
    enthalpy = (sqrt_l * enthalpy_l + sqrt_r * enthalpy_r) / weight
    sound_squared = (gas.gamma - 1.0) * (enthalpy - 0.5 * (un * un + ut * ut))
    if np.any(sound_squared <= 0.0):
        raise ValueError("Roe-averaged sound speed must be positive")
    return sqrt_l * sqrt_r, un, ut, enthalpy, np.sqrt(sound_squared)


def _local_sensor(
    left: np.ndarray,
    right: np.ndarray,
    left_flux: np.ndarray,
    right_flux: np.ndarray,
    roe_un: np.ndarray,
    roe_sound: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Kemm's Eq. 17--20 residual sensor in local coordinates."""

    # Eq. 17--18: residual and sound-speed-normalised Euclidean indicator.
    residual = right_flux - left_flux - roe_un[..., None] * (right - left)
    theta = np.linalg.norm(residual, axis=-1) / roe_sound

    # Project protocol completion for Eq. 20: one internally consistent Roe mean.
    directional_mach = np.abs(roe_un) / roe_sound
    phi = np.minimum(
        1.0,
        (HLLEMCC_EPSILON * theta) ** HLLEMCC_BETA
        * np.maximum(0.0, 1.0 - directional_mach**HLLEMCC_ALPHA),
    )
    return theta, directional_mach, phi


def hllemcc_sensor(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(theta, M_u, phi)`` for diagnostics and manifest-locked logging."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    left_flux = local_physical_flux(left, gas)
    right_flux = local_physical_flux(right, gas)
    _, roe_un, _, _, roe_sound = _roe_average(left, right, gas)
    return _local_sensor(left, right, left_flux, right_flux, roe_un, roe_sound)


def hllemcc_flux(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> np.ndarray:
    """Return the source-locked HLLEMCC flux through ``normal``.

    The routine contains no positivity clipping, state repair, or fallback flux.
    Invalid thermodynamic states are rejected by the shared primitive utility.
    """

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    left_flux = local_physical_flux(left, gas)
    right_flux = local_physical_flux(right, gas)
    rho_l, un_l, ut_l, pressure_l, sound_l, _ = local_primitives(left, gas)
    rho_r, un_r, ut_r, pressure_r, sound_r, _ = local_primitives(right, gas)
    roe_density, roe_un, roe_ut, _, roe_sound = _roe_average(left, right, gas)

    # Eq. 14 Einfeldt envelope: Roe and both endpoint acoustic speeds, plus
    # zero so one-sided supersonic states reduce exactly to physical upwinding.
    lower = np.minimum.reduce(
        (roe_un - roe_sound, un_l - sound_l, un_r - sound_r, np.zeros_like(roe_un))
    )
    upper = np.maximum.reduce(
        (roe_un + roe_sound, un_l + sound_l, un_r + sound_r, np.zeros_like(roe_un))
    )
    denominator = upper - lower
    hlle_flux = (
        upper[..., None] * left_flux
        - lower[..., None] * right_flux
        + (lower * upper)[..., None] * (right - left)
    ) / denominator[..., None]

    # Eq. 15 and 17--22: original Einfeldt S_L/S_R coefficient and K with
    # contact/entropy and shear entries (1-phi)*delta.  Eq. 16 is not used.
    _, _, phi = _local_sensor(left, right, left_flux, right_flux, roe_un, roe_sound)
    sound_squared = roe_sound * roe_sound
    alpha_contact = right[..., 0] - left[..., 0] - (pressure_r - pressure_l) / sound_squared
    alpha_shear = roe_density * (ut_r - ut_l)
    kinetic = 0.5 * (roe_un * roe_un + roe_ut * roe_ut)
    contact_vector = np.stack(
        (np.ones_like(roe_un), roe_un, roe_ut, kinetic),
        axis=-1,
    )
    shear_vector = np.stack(
        (np.zeros_like(roe_un), np.zeros_like(roe_un), np.ones_like(roe_un), roe_ut),
        axis=-1,
    )
    linearly_degenerate_jump = (
        alpha_contact[..., None] * contact_vector + alpha_shear[..., None] * shear_vector
    )
    delta = 2.0 * (1.0 - np.abs(roe_un) / (roe_sound + np.abs(roe_un)))
    anti_diffusion_scale = (
        -0.5
        * lower
        * upper
        / denominator
        * (1.0 - phi)
        * delta
    )
    local_flux = hlle_flux + anti_diffusion_scale[..., None] * linearly_degenerate_jump

    return from_local_flux(local_flux, normal)
