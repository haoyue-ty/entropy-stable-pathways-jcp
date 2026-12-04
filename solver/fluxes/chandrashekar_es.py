"""Standalone Chandrashekar KEP-ES(Rus) entropy-stable Euler interface flux.

This module implements the source-exact entropy-conservative two-point flux
and its entropy-variable matrix Rusanov dissipation.  It is deliberately
separate from :mod:`solver.core.entropy`, whose existing function remains on
the Proposed path and is outside this baseline implementation task.
"""

from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas
from solver.fluxes.common import from_local_flux, local_primitives, to_local_state


def log_mean(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return the positive logarithmic mean with a near-equality series.

    For ``m=(a+b)/2`` and ``x=(b-a)/(a+b)``, the principal expression is
    ``m*x/atanh(x)``.  The series branch avoids cancellation around ``x=0``.
    """

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if np.any(left <= 0.0) or np.any(right <= 0.0):
        raise ValueError("logarithmic mean requires positive values")
    mean = 0.5 * (left + right)
    x = (right - left) / (right + left)
    x_squared = x * x
    series = mean * (1.0 - x_squared / 3.0 - 4.0 * x_squared * x_squared / 45.0 - 44.0 * x_squared * x_squared * x_squared / 945.0)
    # Direct logarithms retain a finite equivalent when a finite pair rounds
    # x to +/-1, while all ordinary faces use the specified atanh expression.
    small = np.abs(x) < 1.0e-4
    extreme = np.abs(x) >= 0.5
    atanh_argument = np.where((~small) & (~extreme), x, 0.5)
    atanh_expression = np.divide(
        mean * x,
        np.arctanh(atanh_argument),
        out=np.ones_like(mean),
        where=(~small) & (~extreme),
    )
    logarithmic_expression = np.divide(
        right - left,
        np.log(right) - np.log(left),
        out=np.ones_like(mean),
        where=(~small) & extreme,
    )
    regular = np.where(extreme, logarithmic_expression, atanh_expression)
    return np.where(small, series, regular)


def local_entropy_variables(local_state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return Euler entropy variables in local normal/tangent coordinates."""

    rho, un, ut, pressure, _, _ = local_primitives(local_state, gas)
    beta = rho / (2.0 * pressure)
    entropy = np.log(pressure) - gas.gamma * np.log(rho)
    velocity_squared = un * un + ut * ut
    return np.stack(
        (
            (gas.gamma - entropy) / (gas.gamma - 1.0) - beta * velocity_squared,
            2.0 * beta * un,
            2.0 * beta * ut,
            -2.0 * beta,
        ),
        axis=-1,
    )


def _local_ec_flux(left: np.ndarray, right: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return Chandrashekar's source-exact local entropy-conservative flux."""

    rho_left, un_left, ut_left, pressure_left, _, _ = local_primitives(left, gas)
    rho_right, un_right, ut_right, pressure_right, _, _ = local_primitives(right, gas)
    beta_left = rho_left / (2.0 * pressure_left)
    beta_right = rho_right / (2.0 * pressure_right)
    rho_log = log_mean(rho_left, rho_right)
    beta_log = log_mean(beta_left, beta_right)
    rho_bar = 0.5 * (rho_left + rho_right)
    beta_bar = 0.5 * (beta_left + beta_right)
    un_bar = 0.5 * (un_left + un_right)
    ut_bar = 0.5 * (ut_left + ut_right)
    speed_squared_bar = 0.5 * (un_left * un_left + ut_left * ut_left + un_right * un_right + ut_right * ut_right)

    mass = rho_log * un_bar
    pressure_tilde = rho_bar / (2.0 * beta_bar)
    normal_momentum = pressure_tilde + un_bar * mass
    tangential_momentum = ut_bar * mass
    energy = (
        1.0 / (2.0 * (gas.gamma - 1.0) * beta_log) - 0.5 * speed_squared_bar
    ) * mass + un_bar * normal_momentum + ut_bar * tangential_momentum
    return np.stack((mass, normal_momentum, tangential_momentum, energy), axis=-1)


def _local_face_data(left: np.ndarray, right: np.ndarray, gas: IdealGas) -> dict[str, np.ndarray]:
    """Build Chandrashekar's local averaged state and entropy dissipation."""

    rho_left, un_left, ut_left, pressure_left, sound_left, _ = local_primitives(left, gas)
    rho_right, un_right, ut_right, pressure_right, sound_right, _ = local_primitives(right, gas)
    beta_left = rho_left / (2.0 * pressure_left)
    beta_right = rho_right / (2.0 * pressure_right)
    rho_star = log_mean(rho_left, rho_right)
    beta_star = log_mean(beta_left, beta_right)
    un_star = 0.5 * (un_left + un_right)
    ut_star = 0.5 * (ut_left + ut_right)
    speed_squared_star = 0.5 * (un_left * un_left + ut_left * ut_left + un_right * un_right + ut_right * ut_right)
    sound_star = np.sqrt(gas.gamma / (2.0 * beta_star))
    pressure_star = rho_star * sound_star * sound_star / gas.gamma
    enthalpy_star = sound_star * sound_star / (gas.gamma - 1.0) + 0.5 * speed_squared_star
    lambda_star = np.abs(un_star) + sound_star

    ones = np.ones_like(un_star)
    zeros = np.zeros_like(un_star)
    eigenvectors = np.stack(
        (
            np.stack((ones, un_star - sound_star, ut_star, enthalpy_star - sound_star * un_star), axis=-1),
            np.stack((ones, un_star, ut_star, 0.5 * speed_squared_star), axis=-1),
            np.stack((zeros, zeros, ones, ut_star), axis=-1),
            np.stack((ones, un_star + sound_star, ut_star, enthalpy_star + sound_star * un_star), axis=-1),
        ),
        axis=-1,
    )
    scaling = np.stack(
        (
            rho_star / (2.0 * gas.gamma),
            (gas.gamma - 1.0) * rho_star / gas.gamma,
            pressure_star,
            rho_star / (2.0 * gas.gamma),
        ),
        axis=-1,
    )
    dissipation = np.einsum("...ik,...k,...jk->...ij", eigenvectors, lambda_star[..., None] * scaling, eigenvectors)
    return {
        "rho_left": rho_left,
        "rho_right": rho_right,
        "normal_velocity_left": un_left,
        "normal_velocity_right": un_right,
        "sound_speed_left": sound_left,
        "sound_speed_right": sound_right,
        "rho_star": rho_star,
        "beta_star": beta_star,
        "normal_velocity": un_star,
        "tangential_velocity": ut_star,
        "sound_speed": sound_star,
        "pressure_star": pressure_star,
        "enthalpy": enthalpy_star,
        "lambda": lambda_star,
        "dissipation_matrix": dissipation,
    }


def chandrashekar_face_data(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> dict[str, np.ndarray]:
    """Expose source-locked local face data for entropy verification tests."""

    return _local_face_data(to_local_state(left_state, normal), to_local_state(right_state, normal), gas)


def chandrashekar_ec_flux(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> np.ndarray:
    """Return the standalone Chandrashekar entropy-conservative flux."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    return from_local_flux(_local_ec_flux(left, right, gas), normal)


def chandrashekar_ec_ev_llf_flux(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> np.ndarray:
    """Return KEP-ES(Rus): EC flux plus entropy-variable matrix Rusanov EV."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    face = _local_face_data(left, right, gas)
    entropy_jump = local_entropy_variables(right, gas) - local_entropy_variables(left, gas)
    local_flux = _local_ec_flux(left, right, gas) - 0.5 * np.einsum(
        "...ij,...j->...i", face["dissipation_matrix"], entropy_jump
    )
    return from_local_flux(local_flux, normal)


def ec_entropy_residual(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> np.ndarray:
    """Return ``[v] dot f_EC - [rho*u_n]`` in the local normal frame."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    entropy_jump = local_entropy_variables(right, gas) - local_entropy_variables(left, gas)
    local_flux = _local_ec_flux(left, right, gas)
    rho_left, un_left, _, _, _, _ = local_primitives(left, gas)
    rho_right, un_right, _, _, _, _ = local_primitives(right, gas)
    return np.einsum("...i,...i->...", entropy_jump, local_flux) - (rho_right * un_right - rho_left * un_left)


def es_entropy_residual(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> np.ndarray:
    """Return the entropy-stable residual, which is non-positive analytically."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    entropy_jump = local_entropy_variables(right, gas) - local_entropy_variables(left, gas)
    face = _local_face_data(left, right, gas)
    return ec_entropy_residual(left_state, right_state, normal, gas) - 0.5 * np.einsum(
        "...i,...ij,...j->...", entropy_jump, face["dissipation_matrix"], entropy_jump
    )
