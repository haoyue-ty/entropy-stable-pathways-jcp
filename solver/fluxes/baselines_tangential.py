"""Additive tangential-dissipation baselines and a posteriori modal entropy breakdowns.

This module leaves all frozen production flux modules untouched.  It provides:

1. Controlled tangential-pathway variants built on the identical frozen
   ``cross_mode_ec_unified_v1`` central EC + background + q_aa core:
   - M1  (``acoustic_es``): frozen acoustic-triggered ES pathway.
   - M2a (``pressure_es``): pure pressure-jump-gated ES tangential pathway.
   - M2b (``compression_pressure_es``): compression-pressure-gated ES tangential pathway.
   - M3  (``ungated_es``): ungated ES tangential pathway.
   - M4a (``classical_tav_cons``): conservative-momentum tangential artificial viscosity
     (can violate pointwise entropy positivity when density/temperature jumps occur).
   - M4b (``classical_tav_ns_pressure``): Beccantini/Rodionov-style Navier--Stokes
     tangential artificial viscosity with arithmetic-mean viscous work and pressure gate.
   - M4-J / TAV-Ac (``classical_tav_ns_acoustic``): work-consistent Navier--Stokes
     tangential artificial viscosity paired with the unbounded quadratic acoustic gate J
     (isolates mechanical impedance rho_bar vs. congruence thermodynamic weight 2*beta_bar*p_bar).
   - M4c (``classical_tav_mom_only``): pressure-gated momentum-only tangential AV
     (omitting viscous work; illustrates entropy-stability breakdown).
   - M5  (``normal_acoustic_only``): q_at = 0 control with matched total budget via q_aa.

2. Universal semi-discrete residual & facewise entropy-production observer, applicable to
   both PSD entropy-variable operators and non-PSD classical artificial viscosity fluxes.

3. Gouasmi (2022)-style a posteriori eigenmode entropy breakdown for monolithic
   entropy-stable fluxes (Chandrashekar KEP-ES(Rus) and matrix ES-Roe).
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np

from solver.core.boundary import BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.finite_volume import NumericalFlux, finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.fluxes.chandrashekar_es import (
    _local_ec_flux,
    _local_face_data,
    chandrashekar_ec_flux,
    local_entropy_variables,
)
from solver.fluxes.common import (
    from_local_flux,
    local_primitives,
    normalised_normal,
    to_local_state,
)
from solver.fluxes.cross_mode_ec_unified_v1 import (
    cross_mode_ec_unified_flux,
    cross_mode_ec_unified_flux_with_diagnostics,
)
from solver.fluxes.sos_v4 import sos_v4_entropy_metric


PRESSURE_EPS = 1.0e-14


def _local_tangential_es_vector(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the entropy-scaled tangential column vector t_w and scalar z_t = t_w^T Delta w."""
    unit = normalised_normal(normal)
    pl = conservative_to_primitive(left, gas)
    pr = conservative_to_primitive(right, gas)
    mean = 0.5 * (pl + pr)
    sound = np.sqrt(gas.gamma * mean[..., 3] / mean[..., 0])
    metric = sos_v4_entropy_metric(left, right, gas)
    tangent = np.zeros(np.shape(sound) + (4,), dtype=float)
    tangent[..., 1] = -unit[..., 1]
    tangent[..., 2] = unit[..., 0]
    vector = np.sqrt(sound)[..., None] * np.einsum("...ij,...j->...i", metric, tangent)
    jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    z_t = np.einsum("...i,...i->...", vector, jump)
    return vector, z_t


def _pressure_jump_gate(left: np.ndarray, right: np.ndarray, gas: IdealGas) -> np.ndarray:
    p_l = conservative_to_primitive(left, gas)[..., 3]
    p_r = conservative_to_primitive(right, gas)[..., 3]
    return np.abs(p_r - p_l) / (p_r + p_l + PRESSURE_EPS)


def _compression_pressure_gate(
    left: np.ndarray,
    right: np.ndarray,
    gas: IdealGas,
    m: np.ndarray,
    delta_n: np.ndarray,
) -> np.ndarray:
    """Compression-gated pressure sensor (1 + m) * |delta_p| * max(0, -delta_n/(1+m))."""
    gp = _pressure_jump_gate(left, right, gas)
    comp = np.maximum(0.0, -delta_n / (1.0 + m))
    return (1.0 + m) * gp * comp


def _classical_tav_local_flux(
    left_local: np.ndarray,
    right_local: np.ndarray,
    gas: IdealGas,
    *,
    c_tav: float,
    mode: str,
    gate_weight: np.ndarray,
) -> np.ndarray:
    """Return local-frame classical tangential artificial viscosity flux correction.

    Modes
    -----
    ``cons``:
        Conservative tangential-momentum damping ``-mu_c * Delta(rho * u_t)`` with
        arithmetic-mean velocity work ``-mu_c * u_t_bar * Delta(rho * u_t)``.
        Does not guarantee pointwise non-negative entropy production across strong
        density jumps.
    ``ns_work``:
        Beccantini (2024) / Rodionov (2017)-style Navier--Stokes tangential shear
        viscosity ``-mu_t * Delta(u_t)`` paired with consistent arithmetic-mean
        viscous work ``-mu_t * u_t_bar * Delta(u_t)``, where ``mu_t = c_tav * rho_bar * a * gate``.
    ``mom_only``:
        Momentum-only tangential artificial viscosity ``-mu_t * Delta(u_t)`` with
        zero energy flux (breaks entropy consistency when temperature jumps).
    """
    rho_l, _, ut_l, p_l, _, _ = local_primitives(left_local, gas)
    rho_r, _, ut_r, p_r, _, _ = local_primitives(right_local, gas)
    rho_bar = 0.5 * (rho_l + rho_r)
    p_bar = 0.5 * (p_l + p_r)
    sound = np.sqrt(gas.gamma * p_bar / rho_bar)
    ut_bar = 0.5 * (ut_l + ut_r)

    correction = np.zeros_like(left_local, dtype=float)
    if mode == "cons":
        nu = float(c_tav) * sound * gate_weight
        delta_mt = rho_r * ut_r - rho_l * ut_l
        correction[..., 2] = -nu * delta_mt
        correction[..., 3] = -nu * ut_bar * delta_mt
    elif mode == "ns_work":
        mu = float(c_tav) * rho_bar * sound * gate_weight
        delta_ut = ut_r - ut_l
        correction[..., 2] = -mu * delta_ut
        correction[..., 3] = -mu * ut_bar * delta_ut
    elif mode == "mom_only":
        mu = float(c_tav) * rho_bar * sound * gate_weight
        delta_ut = ut_r - ut_l
        correction[..., 2] = -mu * delta_ut
        correction[..., 3] = 0.0
    else:
        raise ValueError(f"Unknown classical TAV mode: {mode!r}")
    return correction


SUPPORTED_TANGENTIAL_METHODS = (
    "acoustic_es",
    "pressure_es",
    "compression_pressure_es",
    "ungated_es",
    "classical_tav_cons",
    "classical_tav_ns_pressure",
    "classical_tav_ns_acoustic",
    "classical_tav_ns_ungated",
    "classical_tav_mom_only",
    "normal_acoustic_only",
)


def tangential_baseline_flux_with_entropy(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    method: str,
    q_aa: float = 3.96,
    strength: float = 0.396,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate one controlled comparison method and exact facewise entropy production.

    For ``method == "normal_acoustic_only"``, ``strength`` overrides ``q_aa`` while
    disabling all tangential pathways.  For all other methods, ``q_aa`` is held fixed
    and ``strength`` scales the tangential pathway / artificial viscosity coefficient.

    Returns
    -------
    flux : ndarray
        Conservative numerical interface flux ``F_hat``.
    info : dict
        Contains exact facewise entropy production densities:
        ``pi_bg``, ``pi_aa``, ``pi_tan`` (signed for non-PSD methods!), ``pi_total``,
        and ``negative_tan_mask`` (boolean mask where ``pi_tan < -1e-15``).
    """
    if method not in SUPPORTED_TANGENTIAL_METHODS:
        raise ValueError(f"Unsupported tangential comparison method: {method!r}")
    if not np.isfinite(strength) or strength < 0.0:
        raise ValueError("strength must be finite and non-negative")

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    unit = normalised_normal(normal)
    jump_w = entropy_variables(right, gas) - entropy_variables(left, gas)
    ec_flux = chandrashekar_ec_flux(left, right, unit, gas)

    if method == "normal_acoustic_only":
        flux, diag = cross_mode_ec_unified_flux_with_diagnostics(
            left, right, unit, gas, q_aa=float(strength), q_at=0.0
        )
        pi_total = -np.einsum("...i,...i->...", jump_w, flux - ec_flux)
        base0, _ = cross_mode_ec_unified_flux_with_diagnostics(
            left, right, unit, gas, q_aa=0.0, q_at=0.0
        )
        pi_bg = -np.einsum("...i,...i->...", jump_w, base0 - ec_flux)
        pi_aa = pi_total - pi_bg
        pi_tan = np.zeros_like(pi_total)
        return flux, {
            "pi_bg": pi_bg,
            "pi_aa": pi_aa,
            "pi_tan": pi_tan,
            "pi_total": pi_total,
            "negative_tan_mask": pi_tan < -1.0e-15,
            "m": np.asarray(diag["m"], dtype=float),
        }

    # All remaining methods share the exact same frozen (q_aa, q_at=0) base flux.
    base_flux, diag = cross_mode_ec_unified_flux_with_diagnostics(
        left, right, unit, gas, q_aa=float(q_aa), q_at=0.0
    )
    bg_only_flux, _ = cross_mode_ec_unified_flux_with_diagnostics(
        left, right, unit, gas, q_aa=0.0, q_at=0.0
    )
    pi_bg = -np.einsum("...i,...i->...", jump_w, bg_only_flux - ec_flux)
    pi_aa = -np.einsum("...i,...i->...", jump_w, base_flux - bg_only_flux)

    m = np.asarray(diag["m"], dtype=float)
    delta_n = np.asarray(diag["j"][1], dtype=float)
    acoustic_j = np.asarray(diag["jump_scale"], dtype=float)

    if method == "acoustic_es":
        flux = cross_mode_ec_unified_flux(
            left, right, unit, gas, q_aa=float(q_aa), q_at=float(strength)
        )
        tan_flux = flux - base_flux
    elif method in ("pressure_es", "compression_pressure_es", "ungated_es"):
        vector, z_t = _local_tangential_es_vector(left, right, unit, gas)
        if method == "pressure_es":
            gate = _pressure_jump_gate(left, right, gas)
        elif method == "compression_pressure_es":
            gate = _compression_pressure_gate(left, right, gas, m, delta_n)
        else:
            gate = np.ones_like(acoustic_j)
        tan_flux = -0.5 * (float(strength) * gate * z_t)[..., None] * vector
        flux = base_flux + tan_flux
    else:
        left_loc = to_local_state(left, unit)
        right_loc = to_local_state(right, unit)
        if method == "classical_tav_cons":
            gate = _pressure_jump_gate(left, right, gas)
            loc_corr = _classical_tav_local_flux(
                left_loc, right_loc, gas, c_tav=strength, mode="cons", gate_weight=gate
            )
        elif method == "classical_tav_ns_pressure":
            gate = _pressure_jump_gate(left, right, gas)
            loc_corr = _classical_tav_local_flux(
                left_loc, right_loc, gas, c_tav=strength, mode="ns_work", gate_weight=gate
            )
        elif method == "classical_tav_ns_acoustic":
            gate = acoustic_j
            loc_corr = _classical_tav_local_flux(
                left_loc, right_loc, gas, c_tav=strength, mode="ns_work", gate_weight=gate
            )
        elif method == "classical_tav_ns_ungated":
            gate = np.ones_like(acoustic_j)
            loc_corr = _classical_tav_local_flux(
                left_loc, right_loc, gas, c_tav=strength, mode="ns_work", gate_weight=gate
            )
        elif method == "classical_tav_mom_only":
            gate = _pressure_jump_gate(left, right, gas)
            loc_corr = _classical_tav_local_flux(
                left_loc, right_loc, gas, c_tav=strength, mode="mom_only", gate_weight=gate
            )
        else:
            raise AssertionError(f"Unreachable method {method!r}")
        tan_flux = from_local_flux(loc_corr, unit)
        flux = base_flux + tan_flux

    # Exact facewise entropy production: Pi_f = -[w]^T (F_hat - F_EC).
    pi_tan = -np.einsum("...i,...i->...", jump_w, tan_flux)
    pi_total = -np.einsum("...i,...i->...", jump_w, flux - ec_flux)
    return flux, {
        "pi_bg": pi_bg,
        "pi_aa": pi_aa,
        "pi_tan": pi_tan,
        "pi_total": pi_total,
        "negative_tan_mask": pi_tan < -1.0e-15,
        "m": m,
    }


def make_tangential_baseline_flux(
    method: str,
    *,
    q_aa: float = 3.96,
    strength: float = 0.396,
) -> NumericalFlux:
    """Return a standard ``NumericalFlux`` callable for the chosen comparison method."""
    def _flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
        return tangential_baseline_flux_with_entropy(
            left, right, normal, gas, method=method, q_aa=q_aa, strength=strength
        )[0]
    return _flux


def evaluate_cartesian_entropy_budget(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    method: str,
    q_aa: float = 3.96,
    strength: float = 0.396,
    include_cell_map: bool = False,
) -> dict[str, object]:
    """Compute exact semi-discrete residual contraction G(U) and facewise budget D(U).

    Works identically for PSD and non-PSD fluxes so matched-total-budget comparisons
    are strictly method-agnostic.
    """
    flux_fn = make_tangential_baseline_flux(method, q_aa=q_aa, strength=strength)
    rhs = finite_volume_rhs(state, mesh, boundaries, flux_fn, gas)
    w = entropy_variables(state, gas)
    cell_area = mesh.dx * mesh.dy
    g_residual = float(cell_area * np.sum(w * rhs))

    ghost = with_ghost_cells(state, boundaries, gas)
    # Count periodic seams once to match telescoping domain sum; non-periodic x keeps both walls.
    x_slice = slice(0, -1) if boundaries.x_lower.kind == "periodic" else slice(None)
    y_slice = slice(0, -1) if boundaries.y_lower.kind == "periodic" else slice(None)

    _, x_info = tangential_baseline_flux_with_entropy(
        ghost[1:-1, :-1][:, x_slice],
        ghost[1:-1, 1:][:, x_slice],
        np.array([1.0, 0.0]),
        gas,
        method=method,
        q_aa=q_aa,
        strength=strength,
    )
    _, y_info = tangential_baseline_flux_with_entropy(
        ghost[:-1, 1:-1][y_slice, :],
        ghost[1:, 1:-1][y_slice, :],
        np.array([0.0, 1.0]),
        gas,
        method=method,
        q_aa=q_aa,
        strength=strength,
    )

    rates = {}
    for key in ("bg", "aa", "tan", "total"):
        rates[f"dotE_{key}"] = float(
            mesh.dy * np.sum(x_info[f"pi_{key}"]) + mesh.dx * np.sum(y_info[f"pi_{key}"])
        )

    neg_x = np.asarray(x_info["negative_tan_mask"], dtype=bool)
    neg_y = np.asarray(y_info["negative_tan_mask"], dtype=bool)
    total_faces = int(neg_x.size + neg_y.size)
    neg_faces = int(np.count_nonzero(neg_x) + np.count_nonzero(neg_y))
    min_pi_tan = min(float(np.min(x_info["pi_tan"])), float(np.min(y_info["pi_tan"])))
    neg_tan_integral = float(
        mesh.dy * np.sum(np.minimum(x_info["pi_tan"], 0.0))
        + mesh.dx * np.sum(np.minimum(y_info["pi_tan"], 0.0))
    )

    result: dict[str, object] = {
        "G_residual": g_residual,
        **rates,
        "min_pi_tan": min_pi_tan,
        "negative_tan_faces": neg_faces,
        "total_faces": total_faces,
        "negative_tan_face_fraction": neg_faces / max(total_faces, 1),
        "negative_tan_integral": neg_tan_integral,
    }
    if include_cell_map:
        # Allocate facewise pi_tan to cells preserving exact sum == dotE_tan.
        x_pi = x_info["pi_tan"]
        y_pi = y_info["pi_tan"]
        if boundaries.x_lower.kind == "periodic":
            cell = 0.5 * mesh.dy * (x_pi + np.roll(x_pi, -1, axis=1))
        else:
            cell = 0.5 * mesh.dy * (x_pi[:, :-1] + x_pi[:, 1:])
            cell[:, 0] += 0.5 * mesh.dy * x_pi[:, 0]
            cell[:, -1] += 0.5 * mesh.dy * x_pi[:, -1]
        if boundaries.y_lower.kind == "periodic":
            cell += 0.5 * mesh.dx * (y_pi + np.roll(y_pi, -1, axis=0))
        else:
            cell += 0.5 * mesh.dx * (y_pi[:-1, :] + y_pi[1:, :])
            cell[0, :] += 0.5 * mesh.dx * y_pi[0, :]
            cell[-1, :] += 0.5 * mesh.dx * y_pi[-1, :]
        result["cell_pi_tan"] = cell
    return result


# ---------------------------------------------------------------------------
# M6: Gouasmi (2022)-style a posteriori eigenmode entropy breakdown
# ---------------------------------------------------------------------------

def chandrashekar_es_roe_flux(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> np.ndarray:
    """Return Chandrashekar EC flux + matrix ES-Roe dissipation R |Lambda| S R^T [w]."""
    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    face = _local_face_data(left, right, gas)
    un = face["normal_velocity"]
    sound = face["sound_speed"]
    ut = face["tangential_velocity"]
    rho = face["rho_star"]
    p = face["pressure_star"]
    h = face["enthalpy"]
    q2 = 2.0 * (h - sound * sound / (gas.gamma - 1.0))

    ones = np.ones_like(un)
    zeros = np.zeros_like(un)
    eigenvectors = np.stack(
        (
            np.stack((ones, un - sound, ut, h - sound * un), axis=-1),
            np.stack((ones, un, ut, 0.5 * q2), axis=-1),
            np.stack((zeros, zeros, ones, ut), axis=-1),
            np.stack((ones, un + sound, ut, h + sound * un), axis=-1),
        ),
        axis=-1,
    )
    scaling = np.stack(
        (
            rho / (2.0 * gas.gamma),
            (gas.gamma - 1.0) * rho / gas.gamma,
            p,
            rho / (2.0 * gas.gamma),
        ),
        axis=-1,
    )
    wave_speeds = np.stack(
        (np.abs(un - sound), np.abs(un), np.abs(un), np.abs(un + sound)), axis=-1
    )
    dissipation = np.einsum("...ik,...k,...jk->...ij", eigenvectors, wave_speeds * scaling, eigenvectors)
    jump = local_entropy_variables(right, gas) - local_entropy_variables(left, gas)
    local_flux = _local_ec_flux(left, right, gas) - 0.5 * np.einsum("...ij,...j->...i", dissipation, jump)
    return from_local_flux(local_flux, normal)


def gouasmi_posteriori_modal_breakdown(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    scheme: str = "kep_es_rus",
) -> dict[str, np.ndarray]:
    """Perform a posteriori eigenfamily entropy breakdown (Gouasmi et al., 2022 perspective).

    Decomposes the interface entropy production of a monolithic entropy-stable flux
    (``kep_es_rus`` or ``es_roe``) after construction into:
    - ``pi_acoustic_minus`` (u_n - a wave),
    - ``pi_contact`` (entropy/contact wave),
    - ``pi_shear`` (tangential shear wave),
    - ``pi_acoustic_plus`` (u_n + a wave),
    - ``pi_acoustic`` = pi_acoustic_minus + pi_acoustic_plus,
    - ``pi_total`` = exact sum of all four wave families.

    Because the monolithic operator shares a single wave-speed scaling across families
    (Rusanov) or ties shear directly to |u_n| (ES-Roe), these modal shares can only be
    diagnosed a posteriori and cannot be independently actuated without modifying the
    full Riemann dissipation matrix.
    """
    if scheme not in ("kep_es_rus", "es_roe"):
        raise ValueError(f"Unsupported monolithic ES scheme: {scheme!r}")
    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    face = _local_face_data(left, right, gas)
    un = face["normal_velocity"]
    sound = face["sound_speed"]
    ut = face["tangential_velocity"]
    rho = face["rho_star"]
    p = face["pressure_star"]
    h = face["enthalpy"]
    q2 = 2.0 * (h - sound * sound / (gas.gamma - 1.0))

    ones = np.ones_like(un)
    zeros = np.zeros_like(un)
    eigenvectors = np.stack(
        (
            np.stack((ones, un - sound, ut, h - sound * un), axis=-1),
            np.stack((ones, un, ut, 0.5 * q2), axis=-1),
            np.stack((zeros, zeros, ones, ut), axis=-1),
            np.stack((ones, un + sound, ut, h + sound * un), axis=-1),
        ),
        axis=-1,
    )
    scaling = np.stack(
        (
            rho / (2.0 * gas.gamma),
            (gas.gamma - 1.0) * rho / gas.gamma,
            p,
            rho / (2.0 * gas.gamma),
        ),
        axis=-1,
    )
    if scheme == "kep_es_rus":
        lam = face["lambda"]
        wave_speeds = np.stack((lam, lam, lam, lam), axis=-1)
    else:
        wave_speeds = np.stack(
            (np.abs(un - sound), np.abs(un), np.abs(un), np.abs(un + sound)), axis=-1
        )

    jump = local_entropy_variables(right, gas) - local_entropy_variables(left, gas)
    # Modal projections alpha_k = (R^T [w])_k.
    proj = np.einsum("...ik,...i->...k", eigenvectors, jump)
    mode_pi = 0.5 * wave_speeds * scaling * (proj * proj)
    pi_am = mode_pi[..., 0]
    pi_c = mode_pi[..., 1]
    pi_s = mode_pi[..., 2]
    pi_ap = mode_pi[..., 3]
    pi_total = pi_am + pi_c + pi_s + pi_ap
    return {
        "pi_acoustic_minus": pi_am,
        "pi_contact": pi_c,
        "pi_shear": pi_s,
        "pi_acoustic_plus": pi_ap,
        "pi_acoustic": pi_am + pi_ap,
        "pi_total": pi_total,
    }
