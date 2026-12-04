"""Two-parameter cross-mode extension of the SOS-v4 interface dissipation.

The original SOS-v4 jump protection acts only in the acoustic subspace.  This
first cross-mode version retains that construction but separates its two
roles: ``q_aa`` controls acoustic output dissipation, while ``q_at`` sends the
same acoustic jump sensor to the tangential output mode.  No contact or
off-diagonal Gram couplings are enabled here.
"""

from __future__ import annotations

import numpy as np

from solver.core.entropy import chandrashekar_flux, entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive, mach_number
from solver.fluxes.common import local_primitives, normalised_normal, to_local_state
from solver.fluxes.sos_v4 import BETA_A, C_TC, M_STAR, Q_S, _sos_d0_square_root, sos_v4_entropy_metric


DEFAULT_Q_AA = Q_S
DEFAULT_Q_AT = 0.0


def _nonnegative_coefficient(value: float, name: str) -> float:
    coefficient = float(value)
    if not np.isfinite(coefficient) or coefficient < 0.0:
        raise ValueError(f"{name} must be a finite non-negative scalar")
    return coefficient


def proposed_cross_mode_dissipation(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float = DEFAULT_Q_AA,
    q_at: float = DEFAULT_Q_AT,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    """Return entropy-variable dissipation with acoustic-to-tangential control.

    ``q_at`` multiplies ``chi_a P_t``, where
    ``chi_a = delta_p**2 + delta_n**2``.  Consequently it vanishes on the
    one-dimensional normal-shock submanifold (zero tangential entropy jump),
    while supplying a positive semidefinite tangential channel at a perturbed
    compressive interface.
    """

    q_aa = _nonnegative_coefficient(q_aa, "q_aa")
    q_at = _nonnegative_coefficient(q_at, "q_at")
    normal = normalised_normal(normal)
    primitive_left = conservative_to_primitive(left, gas)
    primitive_right = conservative_to_primitive(right, gas)
    rho_l, u_l, v_l, p_l = np.moveaxis(primitive_left, -1, 0)
    rho_r, u_r, v_r, p_r = np.moveaxis(primitive_right, -1, 0)
    rho = 0.5 * (rho_l + rho_r)
    u = 0.5 * (u_l + u_r)
    v = 0.5 * (v_l + v_r)
    p = 0.5 * (p_l + p_r)
    sound = np.sqrt(gas.gamma * p / rho)

    local_left = to_local_state(left, normal)
    local_right = to_local_state(right, normal)
    _, un_l, ut_l, _, _, _ = local_primitives(local_left, gas)
    _, un_r, ut_r, _, _, _ = local_primitives(local_right, gas)
    mu = (u * normal[..., 0] + v * normal[..., 1]) / sound
    m = np.maximum(np.maximum(mach_number(left, gas), mach_number(right, gas)), np.abs(mu))
    if np.any(m > M_STAR):
        raise ValueError(f"Cross-mode M_star domain exceeded: m={np.max(m)}")

    delta_p = (p_r - p_l) / (p_r + p_l)
    delta_n = (un_r - un_l) / sound
    delta_t = (ut_r - ut_l) / sound
    entropy_l = rho_l * p_l ** (-1.0 / gas.gamma)
    entropy_r = rho_r * p_r ** (-1.0 / gas.gamma)
    delta_c = (entropy_r - entropy_l) / (entropy_r + entropy_l)
    chi_a = delta_p * delta_p + delta_n * delta_n
    sensor_scale = (1.0 - m / M_STAR) ** 2
    jump_sensor = sensor_scale * chi_a

    root = _sos_d0_square_root(m, mu)
    background = np.zeros_like(root)
    background[..., 0, 0] = BETA_A
    background[..., 1, 1] = BETA_A
    background[..., 2, 2] = C_TC * m
    background[..., 3, 3] = C_TC * m
    modal_dissipation = root @ background @ np.swapaxes(root, -1, -2)
    modal_dissipation[..., 0, 0] += q_aa * jump_sensor
    modal_dissipation[..., 1, 1] += q_aa * jump_sensor
    modal_dissipation[..., 2, 2] += q_at * jump_sensor

    normal_basis = np.zeros(np.shape(m) + (4, 4))
    normal_basis[..., 0, 0] = 1.0
    normal_basis[..., 1, 1] = normal[..., 0]
    normal_basis[..., 1, 2] = -normal[..., 1]
    normal_basis[..., 2, 1] = normal[..., 1]
    normal_basis[..., 2, 2] = normal[..., 0]
    normal_basis[..., 3, 3] = 1.0
    metric = sos_v4_entropy_metric(left, right, gas)
    dissipation = metric @ normal_basis @ (sound[..., None, None] * modal_dissipation)
    dissipation = dissipation @ np.swapaxes(normal_basis, -1, -2) @ np.swapaxes(metric, -1, -2)
    dissipation = 0.5 * (dissipation + np.swapaxes(dissipation, -1, -2))
    diagnostics = {
        "m": m,
        "j": (delta_p, delta_n, delta_t, delta_c),
        "chi_a": chi_a,
        "jump_sensor": jump_sensor,
        "q_aa": q_aa,
        "q_at": q_at,
    }
    return dissipation, diagnostics


def proposed_cross_mode_flux_with_diagnostics(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float = DEFAULT_Q_AA,
    q_at: float = DEFAULT_Q_AT,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    """Return the cross-mode entropy-stable flux and interface diagnostics."""

    left = np.asarray(left)
    right = np.asarray(right)
    dissipation, diagnostics = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=q_at)
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    flux = chandrashekar_flux(left, right, normal, gas) - 0.5 * (dissipation @ entropy_jump[..., None])[..., 0]
    return flux, diagnostics


def proposed_cross_mode_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float = DEFAULT_Q_AA,
    q_at: float = DEFAULT_Q_AT,
) -> np.ndarray:
    """Return the two-parameter cross-mode numerical flux."""

    return proposed_cross_mode_flux_with_diagnostics(left, right, normal, gas, q_aa=q_aa, q_at=q_at)[0]
