"""Pure diagnostics for the frozen Case-8 flagship causal benchmark."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from solver.cases.flagship_cross_modal_case8 import InitialSetup
from solver.core.entropy import entropy_variables
from solver.core.euler import conservative_to_primitive, pressure
from solver.core.finite_volume import finite_volume_rhs
from solver.experiments.unbounded_variants import make_unbounded_method


def _coordinates(setup: InitialSetup) -> np.ndarray:
    return setup.mesh.xlim[0] + (np.arange(setup.mesh.nx) + 0.5) * setup.mesh.dx


def _crossings(x: np.ndarray, values: np.ndarray, level: float) -> np.ndarray:
    shifted = np.asarray(values, dtype=float) - float(level)
    found: list[float] = []
    for index, (left, right) in enumerate(zip(shifted[:-1], shifted[1:])):
        if left == 0.0:
            found.append(float(x[index]))
        elif left * right < 0.0:
            found.append(float(x[index] - left * (x[index + 1] - x[index]) / (right - left)))
    if shifted.size and shifted[-1] == 0.0:
        found.append(float(x[-1]))
    return np.asarray(found, dtype=float)


def local_front_widths(pressure_field: np.ndarray, setup: InitialSetup) -> dict[str, np.ndarray]:
    """Measure row-local p10--p90 widths anchored to the intended p50 front."""

    values = np.asarray(pressure_field, dtype=float)
    if values.shape != setup.mesh.shape:
        raise ValueError("pressure field must have Case-8 mesh shape")
    x = _coordinates(setup)
    levels = setup.pre[3] + (setup.post[3] - setup.pre[3]) * np.array((0.1, 0.5, 0.9))
    expected = setup.shock_front(setup.y)
    front = np.full(setup.mesh.ny, np.nan)
    width = np.full(setup.mesh.ny, np.nan)
    for row, target in enumerate(expected):
        crossings = [_crossings(x, values[row], level) for level in levels]
        if any(items.size == 0 for items in crossings):
            continue
        x50 = float(crossings[1][np.argmin(np.abs(crossings[1] - target))])
        x10 = float(crossings[0][np.argmin(np.abs(crossings[0] - x50))])
        x90 = float(crossings[2][np.argmin(np.abs(crossings[2] - x50))])
        if not (x10 <= x50 <= x90):
            continue
        front[row] = x50
        width[row] = x90 - x10
    mean_front = float(np.nanmean(front)) if np.any(np.isfinite(front)) else float("nan")
    return {"front": front, "width": width, "front_displacement": front - mean_front}


def fourier_amplitude(values: np.ndarray, y: np.ndarray, mode: int) -> float:
    """Return the absolute, mean-normalized Fourier coefficient of one mode."""

    values = np.asarray(values, dtype=float)
    y = np.asarray(y, dtype=float)
    if values.ndim != 1 or values.size != y.size:
        raise ValueError("Fourier values and y must be matching one-dimensional arrays")
    if not np.all(np.isfinite(values)):
        return float("nan")
    length = (y[-1] - y[0]) + (y[1] - y[0]) if y.size > 1 else 1.0
    phase = np.exp(-2.0j * np.pi * int(mode) * (y - y[0]) / length)
    return float(abs(np.mean(values * phase)))


def spectral_content(values: np.ndarray, y: np.ndarray, *, mode: int) -> dict[str, Any]:
    """Return normalized one-dimensional modal content, preserving seeded and high-k parts."""

    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0)
    spectrum = np.fft.rfft(values) / values.size
    energy = np.abs(spectrum) ** 2
    modes = np.arange(spectrum.size)
    total = float(np.sum(energy[1:]))
    high = float(np.sum(energy[int(mode) + 1 :]))
    return {
        "modes": modes,
        "amplitude": np.abs(spectrum),
        "energy": energy,
        "seeded_amplitude": float(abs(spectrum[int(mode)])),
        "high_k_energy": high,
        "high_k_fraction": high / total if total > 0.0 else 0.0,
        "spectral_centroid": float(np.sum(modes[1:] * energy[1:]) / total) if total > 0.0 else 0.0,
    }


def transverse_kinetic_energy(state: np.ndarray, setup: InitialSetup, *, shock_only: bool = True) -> float:
    primitive = conservative_to_primitive(state, setup.gas)
    mask = np.ones(setup.mesh.shape, dtype=bool)
    if shock_only:
        x = _coordinates(setup)
        mask = np.abs(x[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    return float(np.sum(0.5 * state[..., 0] * primitive[..., 2] ** 2 * mask) * setup.mesh.dx * setup.mesh.dy)


def _method_rhs(state: np.ndarray, setup: InitialSetup, *, q_aa: float, q_at: float) -> np.ndarray:
    method = make_unbounded_method("case8", q_aa=q_aa, q_at=q_at)
    return finite_volume_rhs(
        state,
        setup.mesh,
        setup.boundaries,
        lambda left, right, normal, gas: method.flux_with_diagnostics(left, right, normal, gas)[0],
        setup.gas,
    )


def _interface_production(left: np.ndarray, right: np.ndarray, setup: InitialSetup, *, q_aa: float, q_at: float) -> tuple[np.ndarray, dict[str, Any]]:
    method = make_unbounded_method("case8_budget", q_aa=q_aa, q_at=q_at)
    dissipation, diagnostics = method.dissipation(left, right, np.array([1.0, 0.0]), setup.gas)
    jump = entropy_variables(right, setup.gas) - entropy_variables(left, setup.gas)
    production = 0.5 * np.einsum("...i,...ij,...j->...", jump, dissipation, jump)
    return production, diagnostics


def dissipation_budgets(state: np.ndarray, setup: InitialSetup, *, q_aa: float, q_at: float) -> dict[str, float]:
    """Split x-interface entropy production into q_aa and q_at increments."""

    left, right = state[:, :-1], state[:, 1:]
    base, _ = _interface_production(left, right, setup, q_aa=0.0, q_at=0.0)
    aa, _ = _interface_production(left, right, setup, q_aa=q_aa, q_at=0.0)
    full, diagnostics = _interface_production(left, right, setup, q_aa=q_aa, q_at=q_at)
    x_faces = setup.mesh.xlim[0] + np.arange(1, setup.mesh.nx) * setup.mesh.dx
    region = np.abs(x_faces[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    measure = setup.mesh.dy
    return {
        "D_aa": float(np.sum(aa - base) * measure),
        "D_at": float(np.sum(full - aa) * measure),
        "D_total": float(np.sum(full) * measure),
        "D_aa_shock": float(np.sum((aa - base)[region]) * measure),
        "D_at_shock": float(np.sum((full - aa)[region]) * measure),
        "A_at_max": float(np.max(np.asarray(diagnostics["jump_scale"]) * np.asarray(diagnostics["j"])[2] ** 2)),
        "A_at_int": float(np.sum(np.asarray(diagnostics["jump_scale"]) * np.asarray(diagnostics["j"])[2] ** 2) * measure),
    }


def activation_audit(state: np.ndarray, setup: InitialSetup, *, q_aa: float, q_at: float) -> dict[str, Any]:
    """Verify that the exact initialized state drives the q_at channel above roundoff."""

    left, right = state[:, :-1], state[:, 1:]
    _, diagnostics = _interface_production(left, right, setup, q_aa=q_aa, q_at=q_at)
    primitive_left = conservative_to_primitive(left, setup.gas)
    primitive_right = conservative_to_primitive(right, setup.gas)
    tangent_jump = np.abs(primitive_right[..., 2] - primitive_left[..., 2])
    budgets = dissipation_budgets(state, setup, q_aa=q_aa, q_at=q_at)
    rhs_zero = _method_rhs(state, setup, q_aa=q_aa, q_at=0.0)
    rhs_low = _method_rhs(state, setup, q_aa=q_aa, q_at=q_at)
    rhs_difference = rhs_low - rhs_zero
    tangential = rhs_difference[..., 2]
    normal = rhs_difference[..., 1]
    tolerance = 256.0 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(rhs_zero))))
    result = {
        "max_chi_a": float(np.max(np.asarray(diagnostics["chi_hat"]))),
        "max_pt_delta_v_norm": float(np.max(tangent_jump)),
        "A_at_max": budgets["A_at_max"],
        "A_at_int": budgets["A_at_int"],
        "isolated_rhs_max": float(np.max(np.abs(rhs_difference))),
        "isolated_rhs_rms": float(np.sqrt(np.mean(rhs_difference * rhs_difference))),
        "isolated_rhs_integrated_norm": float(np.sum(np.linalg.norm(rhs_difference, axis=-1)) * setup.mesh.dx * setup.mesh.dy),
        "projected_tangential_rhs_norm": float(np.linalg.norm(tangential)),
        "projected_normal_rhs_norm": float(np.linalg.norm(normal)),
        "roundoff_tolerance": tolerance,
        "isolated_rhs_map": rhs_difference,
    }
    result["passed"] = bool(
        result["max_chi_a"] > 0.0
        and result["max_pt_delta_v_norm"] > 0.0
        and result["A_at_max"] > 0.0
        and result["A_at_int"] > 0.0
        and result["isolated_rhs_max"] > tolerance
    )
    return result


def entropy_psd_metrics(state: np.ndarray, setup: InitialSetup, *, q_aa: float, q_at: float) -> dict[str, float | bool]:
    production, diagnostics = _interface_production(state[:, :-1], state[:, 1:], setup, q_aa=q_aa, q_at=q_at)
    minimum_eigenvalue = float(np.min(np.asarray(diagnostics["acoustic_min_eigenvalue"])))
    minimum_production = float(np.min(production))
    tolerance = 1.0e-12
    return {
        "minimum_entropy_production": minimum_production,
        "minimum_acoustic_psd_eigenvalue": minimum_eigenvalue,
        "entropy_psd_passed": bool(minimum_production >= -tolerance and minimum_eigenvalue >= -tolerance),
        "entropy_psd_violation_count": int(np.count_nonzero(production < -tolerance)),
    }


def robustness_metrics(state: np.ndarray, setup: InitialSetup) -> dict[str, float | bool]:
    primitive = conservative_to_primitive(state, setup.gas)
    p = pressure(state, setup.gas)
    return {
        "rho_min": float(np.min(state[..., 0])), "rho_max": float(np.max(state[..., 0])),
        "p_min": float(np.min(p)), "p_max": float(np.max(p)), "finite": bool(np.all(np.isfinite(state))),
        "v_max": float(np.max(np.abs(primitive[..., 2]))),
    }


def factorial_effects(values: dict[str, float]) -> dict[str, float]:
    """Return the predeclared balanced 2x2 main effects and qaa/qat interaction."""

    required = ("A_original", "B_reduced_qaa", "C_original_qaa_low_qat", "D_reduced_qaa_low_qat")
    if set(values) != set(required):
        raise ValueError("factorial effects require exactly A/B/C/D")
    a, b, c, d = (float(values[name]) for name in required)
    return {
        "qaa_main_effect": 0.5 * ((b - a) + (d - c)),
        "qat_main_effect": 0.5 * ((c - a) + (d - b)),
        "interaction": (d - c) - (b - a),
    }
