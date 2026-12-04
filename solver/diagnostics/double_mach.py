"""Pure diagnostics for the historical-Mach-3 DMR causal experiment."""

from __future__ import annotations

import numpy as np

from solver.cases.double_mach import DMRSetup
from solver.core.entropy import entropy_variables
from solver.core.euler import conservative_to_primitive
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation


def _crossings(x: np.ndarray, values: np.ndarray, threshold: float) -> list[float]:
    shifted = np.asarray(values, dtype=float) - float(threshold)
    locations: list[float] = []
    for index, (left, right) in enumerate(zip(shifted[:-1], shifted[1:])):
        if left == 0.0:
            locations.append(float(x[index]))
        elif left * right < 0.0:
            locations.append(float(x[index] - left * (x[index + 1] - x[index]) / (right - left)))
    if shifted.size and shifted[-1] == 0.0:
        locations.append(float(x[-1]))
    return locations


def select_local_crossings(x: np.ndarray, normalized: np.ndarray, *, anchor_x: float, increasing: bool, segment_id: str) -> dict[str, object]:
    """Choose 10/50/90 crossings around one anchored front, never remote pairs."""

    x = np.asarray(x, dtype=float)
    normalized = np.asarray(normalized, dtype=float)
    candidates = {f"candidate_p{level}": _crossings(x, normalized, level / 100.0) for level in (10, 50, 90)}
    p50_values = candidates["candidate_p50"]
    if not p50_values:
        raise ValueError("missing local 50% crossing")
    p50 = min(p50_values, key=lambda item: abs(item - anchor_x))
    p10_values = candidates["candidate_p10"]
    p90_values = candidates["candidate_p90"]
    if increasing:
        left = [item for item in p10_values if item <= p50]
        right = [item for item in p90_values if item >= p50]
        if not left or not right:
            raise ValueError("missing physically ordered local 10/90 crossings")
        p10, p90 = max(left), min(right)
        ordered = p10 <= p50 <= p90
    else:
        left = [item for item in p90_values if item <= p50]
        right = [item for item in p10_values if item >= p50]
        if not left or not right:
            raise ValueError("missing physically ordered local 10/90 crossings")
        p90, p10 = max(left), min(right)
        ordered = p90 <= p50 <= p10
    if not ordered:
        raise ValueError("invalid local crossing ordering")
    return {**candidates, "segment_id": segment_id, "selected_p10": p10, "selected_p50": p50, "selected_p90": p90, "width": abs(p90 - p10), "rejected_candidates": {"p10": [item for item in p10_values if item != p10], "p50": [item for item in p50_values if item != p50], "p90": [item for item in p90_values if item != p90]}}


def select_pressure_shock(x: np.ndarray, pressure: np.ndarray, density: np.ndarray, *, anchor_x: float, segment_id: str) -> dict[str, object]:
    """Reject contact-only profiles before applying pressure shock crossings."""

    pressure = np.asarray(pressure, dtype=float)
    density = np.asarray(density, dtype=float)
    pressure_span = float(np.ptp(pressure))
    if pressure_span <= 1.0e-12 * max(1.0, float(np.max(np.abs(pressure)))):
        raise ValueError("pressure jump is too small: contact/slip line is not a shock")
    if float(np.ptp(density)) <= 1.0e-12 * max(1.0, float(np.max(np.abs(density)))):
        raise ValueError("density jump is too small for shock identification")
    normalized = (pressure - np.min(pressure)) / pressure_span
    gradient_index = int(np.argmax(np.abs(np.diff(pressure))))
    increasing = bool(pressure[gradient_index + 1] >= pressure[gradient_index])
    return select_local_crossings(x, normalized, anchor_x=anchor_x, increasing=increasing, segment_id=segment_id)


def front_metrics(coordinate: np.ndarray, front: np.ndarray, *, cell_size: float, fit_order: int = 1) -> dict[str, object]:
    """Detrend a local front identically for each variant and report HF RMS."""

    coordinate = np.asarray(coordinate, dtype=float)
    front = np.asarray(front, dtype=float)
    if coordinate.ndim != 1 or front.ndim != 1 or coordinate.size != front.size or coordinate.size <= fit_order:
        raise ValueError("front coordinate and positions must be matching one-dimensional arrays")
    coefficients = np.polyfit(coordinate, front, fit_order)
    residual = front - np.polyval(coefficients, coordinate)
    high_pass = residual - np.convolve(residual, np.ones(3) / 3.0, mode="same")
    return {"fit_order": fit_order, "coefficients": coefficients.tolist(), "front_position": front.tolist(), "residual": residual.tolist(), "high_pass": high_pass.tolist(), "hf_rms": float(np.sqrt(np.mean(high_pass * high_pass))), "hf_rms_cells": float(np.sqrt(np.mean(high_pass * high_pass)) / cell_size), "high_mode_energy": float(np.mean(np.abs(np.fft.rfft(residual))[max(1, residual.size // 3):] ** 2) / residual.size**2)}


def roi_mask(mesh: object, region: tuple[float, float, float, float]) -> np.ndarray:
    """Return a state-independent Cartesian ROI mask for a declared rectangle."""

    xmin, xmax, ymin, ymax = region
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    return (y[:, None] >= ymin) & (y[:, None] <= ymax) & (x[None, :] >= xmin) & (x[None, :] <= xmax)


def _entropy_production(left: np.ndarray, right: np.ndarray, normal: np.ndarray, setup: DMRSetup, q_aa: float, q_at: float) -> tuple[np.ndarray, dict[str, object]]:
    dissipation, info = proposed_cross_mode_dissipation(left, right, normal, setup.gas, q_aa=q_aa, q_at=q_at)
    jump = entropy_variables(right, setup.gas) - entropy_variables(left, setup.gas)
    return np.einsum("...i,...ij,...j->...", jump, dissipation, jump), info


def activation_budget(state: np.ndarray, setup: DMRSetup, *, q_aa: float, q_at: float) -> dict[str, float]:
    """Compute Cartesian-interface cross-modal opportunity and PSD budgets."""

    totals = {"A_at_max": 0.0, "A_at_int": 0.0, "D_at": 0.0, "D_aa": 0.0, "minimum_entropy_production": float("inf"), "minimum_psd_eigenvalue": float("inf")}
    for left, right, normal, measure in ((state[:, :-1], state[:, 1:], np.array([1.0, 0.0]), setup.mesh.dy), (state[:-1, :], state[1:, :], np.array([0.0, 1.0]), setup.mesh.dx)):
        production, info = _entropy_production(left, right, normal, setup, q_aa, q_at)
        zero, _ = _entropy_production(left, right, normal, setup, 0.0, 0.0)
        aa, _ = _entropy_production(left, right, normal, setup, q_aa, 0.0)
        primitive_left = conservative_to_primitive(left, setup.gas)
        primitive_right = conservative_to_primitive(right, setup.gas)
        tangent_index = 2 if normal[0] else 1
        sound = np.sqrt(setup.gas.gamma * 0.5 * (primitive_left[..., 3] + primitive_right[..., 3]) / (0.5 * (primitive_left[..., 0] + primitive_right[..., 0])))
        delta_t = (primitive_right[..., tangent_index] - primitive_left[..., tangent_index]) / sound
        opportunity = np.asarray(info["chi_a"]) * delta_t * delta_t
        totals["A_at_max"] = max(totals["A_at_max"], float(np.max(opportunity)))
        totals["A_at_int"] += float(np.sum(opportunity) * measure)
        totals["D_at"] += float(np.sum(production - aa) * measure)
        totals["D_aa"] += float(np.sum(aa - zero) * measure)
        totals["minimum_entropy_production"] = min(totals["minimum_entropy_production"], float(np.min(production)))
        totals["minimum_psd_eigenvalue"] = min(totals["minimum_psd_eigenvalue"], float(np.min(np.linalg.eigvalsh(proposed_cross_mode_dissipation(left, right, normal, setup.gas, q_aa=q_aa, q_at=q_at)[0]))))
    return totals
