"""Pure, predeclared diagnostics for the historical Shock-Vortex experiment."""

from __future__ import annotations

import numpy as np

from solver.core.mesh import CartesianMesh


def _crossings(x: np.ndarray, values: np.ndarray, threshold: float) -> list[float]:
    shifted = np.asarray(values, dtype=float) - float(threshold)
    result: list[float] = []
    for index, (left, right) in enumerate(zip(shifted[:-1], shifted[1:])):
        if left == 0.0:
            result.append(float(x[index]))
        elif left * right < 0.0:
            result.append(float(x[index] - left * (x[index + 1] - x[index]) / (right - left)))
    if shifted.size and shifted[-1] == 0.0:
        result.append(float(x[-1]))
    return result


def select_local_crossings(
    x: np.ndarray, normalized: np.ndarray, *, anchor_x: float, increasing: bool
) -> dict[str, object]:
    """Select one physical 10/50/90 front and retain all rejected alternatives."""

    x = np.asarray(x, dtype=float)
    normalized = np.asarray(normalized, dtype=float)
    candidates = {f"candidate_p{level}": _crossings(x, normalized, level / 100.0) for level in (10, 50, 90)}
    if not candidates["candidate_p50"]:
        raise ValueError("missing local 50% crossing")
    p50 = min(candidates["candidate_p50"], key=lambda value: abs(value - anchor_x))
    if increasing:
        left = [value for value in candidates["candidate_p10"] if value <= p50]
        right = [value for value in candidates["candidate_p90"] if value >= p50]
        if not left or not right:
            raise ValueError("missing physically ordered local 10/90 crossings")
        p10, p90 = max(left), min(right)
    else:
        left = [value for value in candidates["candidate_p90"] if value <= p50]
        right = [value for value in candidates["candidate_p10"] if value >= p50]
        if not left or not right:
            raise ValueError("missing physically ordered local 10/90 crossings")
        p90, p10 = max(left), min(right)
    selected = {"p10": p10, "p50": p50, "p90": p90}
    rejected = {
        name.removeprefix("candidate_"): [value for value in values if value != selected[name.removeprefix("candidate_")]]
        for name, values in candidates.items()
    }
    return {
        **candidates,
        "selected_p10": p10,
        "selected_p50": p50,
        "selected_p90": p90,
        "width": abs(p90 - p10),
        "rejected_candidates": rejected,
    }


def front_metrics(coordinate: np.ndarray, front: np.ndarray, *, cell_size: float, fit_order: int = 1) -> dict[str, object]:
    """Split front displacement into immutable smooth physical and HF residual parts."""

    coordinate = np.asarray(coordinate, dtype=float)
    front = np.asarray(front, dtype=float)
    if coordinate.ndim != 1 or front.ndim != 1 or coordinate.shape != front.shape or front.size <= fit_order:
        raise ValueError("front coordinate and positions must be matching one-dimensional arrays")
    coefficients = np.polyfit(coordinate, front, fit_order)
    smooth = np.polyval(coefficients, coordinate)
    residual = front - smooth
    high_pass = residual - np.convolve(residual, np.ones(3) / 3.0, mode="same")
    power = np.abs(np.fft.rfft(residual)) ** 2
    high = np.arange(power.size) >= max(1, power.size // 3)
    return {
        "fit_order": fit_order,
        "coefficients": coefficients.tolist(),
        "front_position": front.tolist(),
        "smooth_front": smooth.tolist(),
        "residual": residual.tolist(),
        "high_pass": high_pass.tolist(),
        "physical_low_mode_amplitude": float(np.max(smooth) - np.min(smooth)),
        "hf_rms": float(np.sqrt(np.mean(high_pass * high_pass))),
        "hf_rms_cells": float(np.sqrt(np.mean(high_pass * high_pass)) / cell_size),
        "high_mode_fraction": float(np.sum(power[high]) / np.sum(power)) if np.sum(power) else 0.0,
    }


def _coordinates(mesh: CartesianMesh) -> tuple[np.ndarray, np.ndarray]:
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    return np.meshgrid(x, y)


def vorticity(state: np.ndarray, mesh: CartesianMesh) -> np.ndarray:
    """Return cell-centred scalar vorticity from conserved Cartesian state."""

    state = np.asarray(state, dtype=float)
    rho = state[..., 0]
    if state.shape != mesh.shape + (4,) or np.any(rho <= 0.0):
        raise ValueError("state must be physical Cartesian conservative data")
    u, v = state[..., 1] / rho, state[..., 2] / rho
    return np.gradient(v, mesh.dx, axis=1) - np.gradient(u, mesh.dy, axis=0)


def tracked_vortex_metrics(
    interaction: np.ndarray,
    matched_control: np.ndarray,
    mesh: CartesianMesh,
    *,
    support_fraction: float = 0.05,
) -> dict[str, object]:
    """Measure the physical vortex from interaction-minus-matched-control vorticity."""

    physical = vorticity(interaction, mesh) - vorticity(matched_control, mesh)
    magnitude = np.abs(physical)
    if not np.any(magnitude > 0.0):
        return {"centroid": [float("nan"), float("nan")], "signed_circulation": 0.0, "enstrophy": 0.0, "vorticity_rms": 0.0, "peak_vorticity": 0.0, "core_radius": float("nan"), "support_cells": 0, "physical_vorticity": physical}
    support = magnitude >= support_fraction * float(np.max(magnitude))
    weight = magnitude * support
    xx, yy = _coordinates(mesh)
    total = float(np.sum(weight))
    cx = float(np.sum(xx * weight) / total)
    cy = float(np.sum(yy * weight) / total)
    radius2 = float(np.sum(((xx - cx) ** 2 + (yy - cy) ** 2) * weight) / total)
    area = mesh.dx * mesh.dy
    values = physical[support]
    return {
        "centroid": [cx, cy],
        "signed_circulation": float(np.sum(values) * area),
        "absolute_circulation": float(np.sum(np.abs(values)) * area),
        "enstrophy": float(0.5 * np.sum(values * values) * area),
        "vorticity_rms": float(np.sqrt(np.mean(values * values))),
        "peak_vorticity": float(np.max(np.abs(values))),
        "core_radius": float(np.sqrt(radius2)),
        "support_cells": int(np.sum(support)),
        "physical_vorticity": physical,
    }


def vorticity_spectrum(vorticity_field: np.ndarray) -> dict[str, object]:
    """Return a windowed vortex spectrum and its high-wave-number fraction."""

    field = np.asarray(vorticity_field, dtype=float)
    if field.ndim != 2 or min(field.shape) < 2:
        raise ValueError("vorticity spectrum requires a two-dimensional field")
    window = np.outer(np.hanning(field.shape[0]), np.hanning(field.shape[1]))
    spectrum = np.abs(np.fft.rfft2((field - np.mean(field)) * window)) ** 2
    ky = np.fft.fftfreq(field.shape[0])[:, None]
    kx = np.fft.rfftfreq(field.shape[1])[None, :]
    high = np.hypot(kx, ky) >= 1.0 / 3.0
    total = float(np.sum(spectrum))
    return {"spectrum": spectrum, "high_k_mask": high, "high_k_fraction": float(np.sum(spectrum[high]) / total) if total else 0.0}
