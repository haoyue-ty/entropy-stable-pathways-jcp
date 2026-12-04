"""Frozen centerline and symmetry diagnostics for the O-grid cylinder."""

from __future__ import annotations

import numpy as np

from solver.core.curvilinear_mesh import OGridMesh
from solver.core.euler import IdealGas, pressure


def _crossing_candidates(radius: np.ndarray, values: np.ndarray, target: float) -> list[dict[str, float | int]]:
    """Return every linearly interpolated threshold crossing in radial order."""

    candidates: list[dict[str, float | int]] = []
    for index in np.flatnonzero((values[:-1] - target) * (values[1:] - target) <= 0.0):
        lower, upper = float(values[index]), float(values[index + 1])
        if upper == lower:
            location = float(radius[index])
        else:
            location = float(radius[index] + (target - lower) * (radius[index + 1] - radius[index]) / (upper - lower))
        candidates.append({"radius": location, "segment": int(index), "slope": abs(upper - lower)})
    return candidates


def legacy_bow_shock_crossing(radius: np.ndarray, values: np.ndarray, *, far_pressure: float | None = None) -> dict[str, float]:
    """Return the old independent-last-crossing audit diagnostic, read-only."""

    radius = np.asarray(radius, dtype=float)
    values = np.asarray(values, dtype=float)
    far = float(values[-1] if far_pressure is None else far_pressure)
    wall = float(values[0])
    jump = wall - far
    if radius.ndim != 1 or values.ndim != 1 or radius.size != values.size or jump <= 1.0e-12 * max(abs(wall), abs(far), 1.0):
        return {"standoff_distance": float("nan"), "shock_width_10_90": float("nan")}
    selected: dict[float, float] = {}
    for fraction in (0.1, 0.5, 0.9):
        candidates = _crossing_candidates(radius, values, far + fraction * jump)
        selected[fraction] = float(candidates[-1]["radius"]) if candidates else float("nan")
    if not all(np.isfinite(value) for value in selected.values()):
        return {"standoff_distance": float("nan"), "shock_width_10_90": float("nan")}
    return {"standoff_distance": selected[0.5], "shock_width_10_90": abs(selected[0.1] - selected[0.9])}


def local_bow_shock_crossing(
    radius: np.ndarray, values: np.ndarray, *, far_pressure: float | None = None
) -> dict[str, object]:
    """Select an ordered p90--p50--p10 triplet tied to one local bow front.

    The radial convention is wall to far field, so a compressive bow front has
    p90 inside (smaller radius) and p10 outside (larger radius).  The p50
    candidate with the strongest containing segment is the local-front anchor;
    p90/p10 are then chosen as the nearest physically ordered neighbours.
    """

    radius = np.asarray(radius, dtype=float)
    values = np.asarray(values, dtype=float)
    blank: dict[str, object] = {
        "p10": float("nan"), "p50": float("nan"), "p90": float("nan"), "width": float("nan"),
        "selected_pair": {"p90": float("nan"), "p10": float("nan")},
        "candidates": {"p10": [], "p50": [], "p90": []},
    }
    if radius.ndim != 1 or values.ndim != 1 or radius.size != values.size or radius.size < 2:
        return blank
    far = float(values[-1] if far_pressure is None else far_pressure)
    wall = float(values[0])
    jump = wall - far
    if not np.all(np.isfinite(radius)) or not np.all(np.isfinite(values)) or jump <= 1.0e-12 * max(abs(wall), abs(far), 1.0):
        return blank
    candidates = {
        f"p{int(100 * fraction)}": _crossing_candidates(radius, values, far + fraction * jump)
        for fraction in (0.1, 0.5, 0.9)
    }
    blank["candidates"] = {name: [float(item["radius"]) for item in items] for name, items in candidates.items()}
    if not all(candidates[name] for name in candidates):
        return blank
    anchor = max(candidates["p50"], key=lambda item: (float(item["slope"]), -int(item["segment"])))
    p50 = float(anchor["radius"])
    inner = [item for item in candidates["p90"] if float(item["radius"]) <= p50]
    outer = [item for item in candidates["p10"] if float(item["radius"]) >= p50]
    if not inner or not outer:
        return blank
    p90 = float(max(inner, key=lambda item: float(item["radius"]))["radius"])
    p10 = float(min(outer, key=lambda item: float(item["radius"]))["radius"])
    if not p90 <= p50 <= p10:
        return blank
    blank.update({"p10": p10, "p50": p50, "p90": p90, "width": p10 - p90, "selected_pair": {"p90": p90, "p10": p10}})
    return blank


def historical_front_hf_rms_from_samples(
    angles: np.ndarray, front_radii: np.ndarray, local_radial_spacing: np.ndarray
) -> dict[str, np.ndarray | float]:
    """Paper-defined quadratic detrend + neighbouring three-point angular high-pass."""

    angles = np.asarray(angles, dtype=float)
    front_radii = np.asarray(front_radii, dtype=float)
    spacing = np.asarray(local_radial_spacing, dtype=float)
    if angles.ndim != 1 or front_radii.shape != angles.shape or spacing.shape != angles.shape or angles.size < 3:
        raise ValueError("front samples require at least three equally shaped one-dimensional arrays")
    if np.any(~np.isfinite(angles)) or np.any(~np.isfinite(front_radii)) or np.any(~np.isfinite(spacing)) or np.any(spacing <= 0.0):
        raise ValueError("front samples and local spacing must be finite, with positive spacing")
    # The upstream sector straddles theta=pi, whose stored polar angles wrap
    # from +pi to -pi.  Fit in the continuous angular coordinate rather than
    # creating a fictitious discontinuity at the bow centerline.
    continuous_angles = np.unwrap(angles)
    coefficients = np.polyfit(continuous_angles, front_radii, 2)
    smooth = np.polyval(coefficients, continuous_angles)
    residual = front_radii - smooth
    high_pass = np.zeros_like(residual)
    high_pass[1:-1] = residual[1:-1] - 0.5 * (residual[:-2] + residual[2:])
    normalized = high_pass[1:-1] / spacing[1:-1]
    rms = float(np.sqrt(np.mean(normalized * normalized)))
    if rms <= 128.0 * np.finfo(float).eps:
        rms = 0.0
        high_pass.fill(0.0)
    return {
        "quadratic_coefficients": coefficients,
        "smooth_front": smooth,
        "front_residual": residual,
        "high_pass_residual": high_pass,
        "rms_local_radial_cells": rms,
    }


def _local_radial_spacing(radius: np.ndarray, location: float) -> float:
    upper = int(np.searchsorted(radius, location, side="right"))
    lower = min(max(upper - 1, 0), radius.size - 2)
    return float(radius[lower + 1] - radius[lower])


def bow_shock_front_diagnostics(
    state: np.ndarray,
    mesh: OGridMesh,
    gas: IdealGas,
    *,
    far_pressure: float,
    sector_half_angle_degrees: float = 12.0,
    ray_count: int = 8,
) -> dict[str, object]:
    """Reproduce the paper's upstream-sector eight-ray front-HF diagnostic."""

    if ray_count != 8:
        raise ValueError("the historical cylinder front diagnostic uses exactly eight rays")
    if sector_half_angle_degrees != 12.0:
        raise ValueError("the historical cylinder front diagnostic uses exactly the +/-12 degree sector")
    polar_angles = np.arctan2(mesh.cell_centers[0, :, 1], mesh.cell_centers[0, :, 0])
    target_angles = np.pi + np.linspace(-np.deg2rad(sector_half_angle_degrees), np.deg2rad(sector_half_angle_degrees), ray_count)
    indices = np.array(
        [int(np.argmin(np.abs(np.angle(np.exp(1j * (polar_angles - target)))))) for target in target_angles], dtype=int
    )
    radius = np.linalg.norm(mesh.cell_centers[:, 0], axis=-1)
    field = pressure(state, gas)
    crossings = [local_bow_shock_crossing(radius, field[:, index], far_pressure=far_pressure) for index in indices]
    front_radii = np.asarray([float(crossing["p50"]) for crossing in crossings])
    if not np.all(np.isfinite(front_radii)):
        raise ValueError("one or more upstream-sector rays has no valid local p50 bow-shock crossing")
    spacing = np.asarray([_local_radial_spacing(radius, location) for location in front_radii])
    angular = polar_angles[indices]
    historical = historical_front_hf_rms_from_samples(angular, front_radii, spacing)
    residual = np.asarray(historical["front_residual"])
    modes = np.fft.rfft(residual)
    high_start = max(2, ray_count // 4)
    return {
        "ray_angles": angular,
        "ray_indices": indices,
        "front_radii": front_radii,
        "local_radial_spacing": spacing,
        "crossings": crossings,
        "front_high_mode_energy": float(np.sum(np.abs(modes[high_start:]) ** 2) / float(ray_count * ray_count)),
        **historical,
    }


def centerline_bow_shock_metrics(state: np.ndarray, mesh: OGridMesh, gas: IdealGas) -> dict[str, float]:
    """Extract 50% stand-off and 10--90% width on the upstream centerline."""

    polar_index = int(np.argmin(np.abs(np.arctan2(mesh.cell_centers[0, :, 1], mesh.cell_centers[0, :, 0]) - np.pi)))
    radius = np.linalg.norm(mesh.cell_centers[:, polar_index], axis=-1)
    profile = pressure(state, gas)[:, polar_index]
    corrected = local_bow_shock_crossing(radius, profile)
    legacy = legacy_bow_shock_crossing(radius, profile)
    p50 = float(corrected["p50"])
    return {
        "standoff_distance": p50 - mesh.r_inner if np.isfinite(p50) else float("nan"),
        "shock_width_10_90": float(corrected["width"]),
        "legacy_standoff_radius": float(legacy["standoff_distance"]),
        "legacy_shock_width_10_90": float(legacy["shock_width_10_90"]),
    }


def upper_lower_symmetry_error(state: np.ndarray) -> float:
    """Return a normalized reflection mismatch about the freestream x axis."""

    reflected = np.asarray(state, dtype=float)[:, ::-1].copy()
    reflected[..., 2] *= -1.0
    return float(np.max(np.abs(np.asarray(state) - reflected)) / max(np.max(np.abs(state)), 1.0))
