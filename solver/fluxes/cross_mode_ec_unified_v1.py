"""Corrected B4.2A unified EC cross-modal final-candidate flux.

This is a NEW CORRECTED FINAL-CANDIDATE IMPLEMENTATION.  It is NOT
IDENTICAL TO HISTORICAL PRODUCTION IMPLEMENTATIONS: its central core binds
directly to the B2.1 source-exact Chandrashekar EC function, while its
unbounded cross-modal dissipation is the theory-selected PSD operator.
"""
from __future__ import annotations

import numpy as np

from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas
from solver.fluxes.chandrashekar_es import chandrashekar_ec_flux
from solver.fluxes.unbounded_cross_mode import unbounded_cross_mode_dissipation


METHOD_ID = "cross_mode_ec_unified_v1"
METHOD_CLASSIFICATION = "CORRECTED_UNIFIED_METHOD"
UNIFIED_CONFIGURATIONS = {
    "A_u": (13.2, 0.0),
    "B_u": (3.96, 0.0),
    "C_u": (13.2, 0.396),
    "D_u": (3.96, 0.396),
}


def cross_mode_ec_unified_central_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> np.ndarray:
    """Return the unmodified B2.1 source-exact Chandrashekar EC core."""

    return chandrashekar_ec_flux(left, right, normal, gas)


def cross_mode_ec_unified_dissipation(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return the selected unbounded PSD entropy-variable dissipation."""

    matrix, diagnostics = unbounded_cross_mode_dissipation(
        left, right, normal, gas, q_aa=q_aa, q_at=q_at
    )
    return matrix, {**diagnostics, "method_id": METHOD_ID}


def cross_mode_ec_unified_flux_with_diagnostics(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return ``F_EC - 0.5 D [v]`` for the corrected unified candidate."""

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    dissipation, diagnostics = cross_mode_ec_unified_dissipation(
        left, right, normal, gas, q_aa=q_aa, q_at=q_at
    )
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    central = cross_mode_ec_unified_central_flux(left, right, normal, gas)
    flux = central - 0.5 * (dissipation @ entropy_jump[..., None])[..., 0]
    return flux, {**diagnostics, "central_core": "B2.1 source-exact Chandrashekar EC"}


def cross_mode_ec_unified_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
) -> np.ndarray:
    """Return the corrected final-candidate numerical interface flux."""

    return cross_mode_ec_unified_flux_with_diagnostics(
        left, right, normal, gas, q_aa=q_aa, q_at=q_at
    )[0]
