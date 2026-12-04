"""Globally PSD O(m) unbounded-Mach two-parameter dissipation."""
from __future__ import annotations

import numpy as np

from solver.core.entropy import chandrashekar_flux, entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive, mach_number
from solver.fluxes.common import local_primitives, normalised_normal, to_local_state
from solver.fluxes.sos_v4 import sos_v4_entropy_metric


BETA_A = 11.0 / 20.0
C_TC = 1.0 / 5.0
DEFAULT_Q_AA = 66.0 / 5.0
DEFAULT_Q_AT = 0.0


def _nonnegative_coefficient(value: float, name: str) -> float:
    coefficient = float(value)
    if not np.isfinite(coefficient) or coefficient < 0.0:
        raise ValueError(f"{name} must be a finite non-negative scalar")
    return coefficient


def unbounded_acoustic_kernel(m: np.ndarray, mu: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if np.any(m < 0.0) or np.any(
        np.abs(mu)
        > m + 64.0 * np.finfo(float).eps * np.maximum(1.0, m)
    ):
        raise ValueError(
            "unbounded acoustic coordinates require m >= 0 and abs(mu) <= m"
        )
    r = (1.0 - m) / (1.0 + m)
    theta = m * np.sqrt(1.0 + r * r)
    d = 0.5 * m * r
    kernel = np.empty(np.shape(m) + (2, 2), dtype=float)
    kernel[..., 0, 0] = theta + d
    kernel[..., 0, 1] = mu
    kernel[..., 1, 0] = mu
    kernel[..., 1, 1] = theta - d
    return kernel


def _unbounded_d0_square_root(
    m: np.ndarray,
    mu: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    acoustic = unbounded_acoustic_kernel(m, mu)
    scale = np.max(np.abs(acoustic), axis=(-2, -1))
    nonzero_scale = scale > 0.0
    safe_scale = np.where(nonzero_scale, scale, 1.0)
    scaled_acoustic = acoustic / safe_scale[..., None, None]
    a11 = scaled_acoustic[..., 0, 0]
    a12 = scaled_acoustic[..., 0, 1]
    a22 = scaled_acoustic[..., 1, 1]
    trace = a11 + a22
    determinant = a11 * a22 - a12 * a12
    tolerance = 1.0e-12 * np.maximum(1.0, trace * trace)
    if np.any(determinant < -tolerance):
        raise ValueError("unbounded acoustic kernel lost PSD")
    determinant_root = np.sqrt(np.maximum(determinant, 0.0))
    denominator = np.sqrt(np.maximum(trace + 2.0 * determinant_root, 0.0))
    nonzero = (denominator > 0.0) & nonzero_scale
    root_scale = np.sqrt(scale)
    root = np.zeros(np.shape(m) + (4, 4), dtype=float)
    root[..., 0, 0] = np.divide(
        root_scale * (a11 + determinant_root),
        denominator,
        out=np.zeros_like(denominator),
        where=nonzero,
    )
    root[..., 0, 1] = np.divide(
        root_scale * a12,
        denominator,
        out=np.zeros_like(denominator),
        where=nonzero,
    )
    root[..., 1, 0] = root[..., 0, 1]
    root[..., 1, 1] = np.divide(
        root_scale * (a22 + determinant_root),
        denominator,
        out=np.zeros_like(denominator),
        where=nonzero,
    )
    root[..., 2, 2] = np.sqrt(m)
    root[..., 3, 3] = np.sqrt(m)
    minimum = 0.5 * scale * (
        trace - np.hypot(a11 - a22, 2.0 * a12)
    )
    maximum = 0.5 * scale * (
        trace + np.hypot(a11 - a22, 2.0 * a12)
    )
    return root, {
        "acoustic_min_eigenvalue": minimum,
        "acoustic_norm": maximum,
    }


def unbounded_cross_mode_dissipation(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float = DEFAULT_Q_AA,
    q_at: float = DEFAULT_Q_AT,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return the globally PSD unbounded-Mach entropy dissipation matrix."""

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
    m = np.maximum(
        np.maximum(mach_number(left, gas), mach_number(right, gas)),
        np.abs(mu),
    )

    delta_p = (p_r - p_l) / (p_r + p_l)
    delta_n = (un_r - un_l) / sound
    delta_t = (ut_r - ut_l) / sound
    entropy_l = rho_l * p_l ** (-1.0 / gas.gamma)
    entropy_r = rho_r * p_r ** (-1.0 / gas.gamma)
    delta_c = (entropy_r - entropy_l) / (entropy_r + entropy_l)

    t = m / (1.0 + m)
    delta_n_hat = delta_n / (1.0 + m)
    delta_t_hat = delta_t / (1.0 + m)
    chi_hat = delta_p * delta_p + delta_n_hat * delta_n_hat
    jump_scale = (1.0 + m) * chi_hat

    root, certificate = _unbounded_d0_square_root(m, mu)
    background = np.zeros_like(root)
    background[..., 0, 0] = BETA_A
    background[..., 1, 1] = BETA_A
    background[..., 2, 2] = C_TC * t
    background[..., 3, 3] = C_TC * t
    modal = root @ background @ np.swapaxes(root, -1, -2)
    modal[..., 0, 0] += q_aa * jump_scale
    modal[..., 1, 1] += q_aa * jump_scale
    modal[..., 2, 2] += q_at * jump_scale

    normal_basis = np.zeros(np.shape(m) + (4, 4))
    normal_basis[..., 0, 0] = 1.0
    normal_basis[..., 1, 1] = normal[..., 0]
    normal_basis[..., 1, 2] = -normal[..., 1]
    normal_basis[..., 2, 1] = normal[..., 1]
    normal_basis[..., 2, 2] = normal[..., 0]
    normal_basis[..., 3, 3] = 1.0
    metric = sos_v4_entropy_metric(left, right, gas)
    dissipation = metric @ normal_basis @ (sound[..., None, None] * modal)
    dissipation = (
        dissipation
        @ np.swapaxes(normal_basis, -1, -2)
        @ np.swapaxes(metric, -1, -2)
    )
    dissipation = 0.5 * (
        dissipation + np.swapaxes(dissipation, -1, -2)
    )
    diagnostics = {
        "m": m,
        "t": t,
        "r": (1.0 - m) / (1.0 + m),
        "j": (delta_p, delta_n, delta_t, delta_c),
        "j_hat": (delta_p, delta_n_hat, delta_t_hat, delta_c),
        "chi_hat": chi_hat,
        "jump_scale": jump_scale,
        "q_aa": q_aa,
        "q_at": q_at,
        **certificate,
    }
    return dissipation, diagnostics


def unbounded_cross_mode_flux_with_diagnostics(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float = DEFAULT_Q_AA,
    q_at: float = DEFAULT_Q_AT,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return the unbounded entropy-stable flux and interface diagnostics."""

    left = np.asarray(left)
    right = np.asarray(right)
    dissipation, diagnostics = unbounded_cross_mode_dissipation(
        left, right, normal, gas, q_aa=q_aa, q_at=q_at
    )
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    flux = chandrashekar_flux(left, right, normal, gas) - 0.5 * (
        dissipation @ entropy_jump[..., None]
    )[..., 0]
    return flux, diagnostics


def unbounded_cross_mode_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float = DEFAULT_Q_AA,
    q_at: float = DEFAULT_Q_AT,
) -> np.ndarray:
    """Return the two-parameter unbounded-Mach numerical flux."""

    return unbounded_cross_mode_flux_with_diagnostics(
        left, right, normal, gas, q_aa=q_aa, q_at=q_at
    )[0]
