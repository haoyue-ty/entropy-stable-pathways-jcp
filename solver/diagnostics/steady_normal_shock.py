"""Dimensionless diagnostics for audited steady normal-shock solutions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from solver.core.euler import IdealGas, primitive_to_conservative


@dataclass(frozen=True)
class NormalShockReferenceScales:
    """Mach-specific scales frozen before parameter and startup-CFL scans."""

    state_scale: np.ndarray
    length_reference: float
    sound_speed_reference: float
    dimensionless_factor: float


@dataclass(frozen=True)
class ProfileComparison:
    """Aligned two-start profile differences and their gate decision."""

    passed: bool
    failure_code: str | None
    shock_position_difference: float
    width_relative_difference: float
    pressure_tv_relative_difference: float
    density_rms: float
    pressure_rms: float
    density_linf: float
    pressure_linf: float
    density_min_relative_difference: float
    pressure_min_relative_difference: float


@dataclass(frozen=True)
class EntropyPsdAudit:
    """Worst signed, scaled entropy-production and PSD margins."""

    passed: bool
    minimum_scaled_entropy_margin: float
    minimum_scaled_psd_margin: float
    entropy_interface_index: int
    psd_interface_index: int


def normal_shock_reference_scales(
    upstream: np.ndarray,
    downstream: np.ndarray,
    *,
    nx: int,
    x_min: float,
    x_max: float,
    gas: IdealGas,
) -> NormalShockReferenceScales:
    """Build the fixed component, length, and acoustic reference scales."""

    if isinstance(nx, bool) or not isinstance(nx, int) or nx <= 0:
        raise ValueError("nx must be a positive integer")
    left = np.asarray(upstream, dtype=float)
    right = np.asarray(downstream, dtype=float)
    if left.shape != (4,) or right.shape != (4,):
        raise ValueError("upstream and downstream must be primitive four-vectors")
    length = float(x_max) - float(x_min)
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("x_max must exceed x_min")
    upstream_conservative = primitive_to_conservative(left, gas)
    downstream_conservative = primitive_to_conservative(right, gas)
    component_scale = np.maximum(
        1.0,
        np.maximum(np.abs(upstream_conservative), np.abs(downstream_conservative)),
    )
    state_scale = np.broadcast_to(component_scale, (1, nx, 4)).copy()
    sound_speed = float(np.sqrt(gas.gamma * left[3] / left[0]))
    return NormalShockReferenceScales(
        state_scale=state_scale,
        length_reference=length,
        sound_speed_reference=sound_speed,
        dimensionless_factor=length / sound_speed,
    )


def _threshold_position(x: np.ndarray, normalized: np.ndarray, threshold: float) -> float:
    indices = np.flatnonzero(normalized >= threshold)
    if indices.size == 0:
        raise ValueError(f"profile never reaches threshold {threshold:g}")
    upper = int(indices[0])
    if upper == 0:
        return float(x[0])
    lower = upper - 1
    lower_value = float(normalized[lower])
    upper_value = float(normalized[upper])
    if upper_value == lower_value:
        return float(x[upper])
    fraction = (threshold - lower_value) / (upper_value - lower_value)
    return float(x[lower] + fraction * (x[upper] - x[lower]))


def _relative_extrema(
    values: np.ndarray, endpoint_a: float, endpoint_b: float
) -> tuple[float, float]:
    lower, upper = sorted((float(endpoint_a), float(endpoint_b)))
    jump = upper - lower
    if jump <= 0.0:
        raise ValueError("extrema normalization requires a non-zero jump")
    overshoot = max(float(np.max(values)) - upper, 0.0) / jump
    undershoot = max(lower - float(np.min(values)), 0.0) / jump
    return overshoot, undershoot


def _normalized_tv(values: np.ndarray, endpoint_a: float, endpoint_b: float) -> float:
    jump = abs(float(endpoint_b) - float(endpoint_a))
    if jump <= 0.0:
        raise ValueError("TV normalization requires a non-zero jump")
    return float(np.sum(np.abs(np.diff(values))) / jump)


def dimensionless_shock_metrics(
    x: np.ndarray,
    density: np.ndarray,
    pressure: np.ndarray,
    *,
    upstream: np.ndarray,
    downstream: np.ndarray,
    dx: float,
) -> dict[str, float]:
    """Compute the frozen dimensionless physical metrics for one profile."""

    coordinate = np.asarray(x, dtype=float)
    rho = np.asarray(density, dtype=float)
    p = np.asarray(pressure, dtype=float)
    left = np.asarray(upstream, dtype=float)
    right = np.asarray(downstream, dtype=float)
    if coordinate.ndim != 1 or rho.shape != coordinate.shape or p.shape != coordinate.shape:
        raise ValueError("x, density, and pressure must be equal-length one-dimensional arrays")
    if coordinate.size < 2 or not np.all(np.diff(coordinate) > 0.0):
        raise ValueError("x must be strictly increasing with at least two entries")
    cell_width = float(dx)
    if not np.isfinite(cell_width) or cell_width <= 0.0:
        raise ValueError("dx must be finite and positive")
    density_jump = float(right[0] - left[0])
    if density_jump <= 0.0:
        raise ValueError("normal-shock density must increase downstream")
    normalized_density = (rho - left[0]) / density_jump
    position_10 = _threshold_position(coordinate, normalized_density, 0.1)
    position_50 = _threshold_position(coordinate, normalized_density, 0.5)
    position_90 = _threshold_position(coordinate, normalized_density, 0.9)
    pressure_overshoot, pressure_undershoot = _relative_extrema(
        p, left[3], right[3]
    )
    density_overshoot, density_undershoot = _relative_extrema(
        rho, left[0], right[0]
    )
    pressure_tv = _normalized_tv(p, left[3], right[3])
    density_tv = _normalized_tv(rho, left[0], right[0])
    width = position_90 - position_10
    return {
        "shock_position_x": position_50,
        "shock_width_x": width,
        "shock_width_cells": width / cell_width,
        "pressure_overshoot": pressure_overshoot,
        "pressure_undershoot": pressure_undershoot,
        "density_overshoot": density_overshoot,
        "density_undershoot": density_undershoot,
        "pressure_tv": pressure_tv,
        "density_tv": density_tv,
        "pressure_tv_excess": max(pressure_tv - 1.0, 0.0),
        "density_tv_excess": max(density_tv - 1.0, 0.0),
        "density_min": float(np.min(rho)),
        "pressure_min": float(np.min(p)),
        "pressure_min_over_upstream": float(np.min(p) / left[3]),
    }


def overshoot_gate_limit(reference_overshoot: float) -> float:
    """Return the frozen relative/absolute overshoot gate."""

    reference = float(reference_overshoot)
    if not np.isfinite(reference) or reference < 0.0:
        raise ValueError("reference overshoot must be finite and non-negative")
    return max(1.05 * reference, 0.005)


def tv_excess_gate_limit(reference_excess: float) -> float:
    """Return the frozen relative/absolute TV-excess gate."""

    reference = float(reference_excess)
    if not np.isfinite(reference) or reference < 0.0:
        raise ValueError("reference TV excess must be finite and non-negative")
    return reference + max(0.05 * reference, 0.005)


def _relative_difference(first: float, second: float) -> float:
    denominator = max(abs(float(first)), abs(float(second)), np.finfo(float).tiny)
    return abs(float(first) - float(second)) / denominator


def compare_steady_profiles(
    x_first: np.ndarray,
    density_first: np.ndarray,
    pressure_first: np.ndarray,
    x_second: np.ndarray,
    density_second: np.ndarray,
    pressure_second: np.ndarray,
    *,
    upstream: np.ndarray,
    downstream: np.ndarray,
    dx: float,
) -> ProfileComparison:
    """Align profiles by their density midpoint and apply frozen shape gates."""

    x_a = np.asarray(x_first, dtype=float)
    x_b = np.asarray(x_second, dtype=float)
    rho_a = np.asarray(density_first, dtype=float)
    rho_b = np.asarray(density_second, dtype=float)
    p_a = np.asarray(pressure_first, dtype=float)
    p_b = np.asarray(pressure_second, dtype=float)
    metrics_a = dimensionless_shock_metrics(
        x_a, rho_a, p_a, upstream=upstream, downstream=downstream, dx=dx
    )
    metrics_b = dimensionless_shock_metrics(
        x_b, rho_b, p_b, upstream=upstream, downstream=downstream, dx=dx
    )
    left = np.asarray(upstream, dtype=float)
    right = np.asarray(downstream, dtype=float)
    density_jump = abs(float(right[0] - left[0]))
    pressure_jump = abs(float(right[3] - left[3]))
    normalized_rho_a = (rho_a - left[0]) / density_jump
    normalized_rho_b = (rho_b - left[0]) / density_jump
    normalized_p_a = (p_a - left[3]) / pressure_jump
    normalized_p_b = (p_b - left[3]) / pressure_jump
    xi_a = (x_a - metrics_a["shock_position_x"]) / float(dx)
    xi_b = (x_b - metrics_b["shock_position_x"]) / float(dx)
    overlap_min = max(float(xi_a[0]), float(xi_b[0]))
    overlap_max = min(float(xi_a[-1]), float(xi_b[-1]))
    if overlap_max <= overlap_min:
        raise ValueError("aligned profiles have no common overlap")
    step_a = float(np.median(np.diff(xi_a)))
    step_b = float(np.median(np.diff(xi_b)))
    point_count = max(2, int(np.floor((overlap_max - overlap_min) / min(step_a, step_b))) + 1)
    common_xi = np.linspace(overlap_min, overlap_max, point_count)
    aligned_rho_a = np.interp(common_xi, xi_a, normalized_rho_a)
    aligned_rho_b = np.interp(common_xi, xi_b, normalized_rho_b)
    aligned_p_a = np.interp(common_xi, xi_a, normalized_p_a)
    aligned_p_b = np.interp(common_xi, xi_b, normalized_p_b)
    density_difference = aligned_rho_a - aligned_rho_b
    pressure_difference = aligned_p_a - aligned_p_b
    density_rms = float(np.linalg.norm(density_difference) / np.sqrt(point_count))
    pressure_rms = float(np.linalg.norm(pressure_difference) / np.sqrt(point_count))
    density_linf = float(np.max(np.abs(density_difference)))
    pressure_linf = float(np.max(np.abs(pressure_difference)))
    width_difference = _relative_difference(
        metrics_a["shock_width_cells"], metrics_b["shock_width_cells"]
    )
    pressure_tv_difference = _relative_difference(
        metrics_a["pressure_tv"], metrics_b["pressure_tv"]
    )
    density_min_difference = _relative_difference(
        metrics_a["density_min"], metrics_b["density_min"]
    )
    pressure_min_difference = _relative_difference(
        metrics_a["pressure_min"], metrics_b["pressure_min"]
    )
    passed = bool(
        width_difference <= 1.0e-3
        and pressure_tv_difference <= 1.0e-3
        and density_rms <= 1.0e-5
        and pressure_rms <= 1.0e-5
        and density_linf <= 1.0e-4
        and pressure_linf <= 1.0e-4
        and density_min_difference <= 1.0e-5
        and pressure_min_difference <= 1.0e-5
    )
    return ProfileComparison(
        passed=passed,
        failure_code=None if passed else "steady_branch_mismatch",
        shock_position_difference=abs(
            metrics_a["shock_position_x"] - metrics_b["shock_position_x"]
        ),
        width_relative_difference=width_difference,
        pressure_tv_relative_difference=pressure_tv_difference,
        density_rms=density_rms,
        pressure_rms=pressure_rms,
        density_linf=density_linf,
        pressure_linf=pressure_linf,
        density_min_relative_difference=density_min_difference,
        pressure_min_relative_difference=pressure_min_difference,
    )


def entropy_psd_margins(
    *,
    entropy_production: np.ndarray,
    entropy_scale: np.ndarray,
    psd_eigenvalue: np.ndarray,
    psd_norm: np.ndarray,
    interface_indices: np.ndarray | None = None,
) -> EntropyPsdAudit:
    """Apply signed scale-aware entropy and PSD roundoff tolerances."""

    production = np.asarray(entropy_production, dtype=float).ravel()
    entropy_denominator = np.maximum(1.0, np.asarray(entropy_scale, dtype=float).ravel())
    eigenvalue = np.asarray(psd_eigenvalue, dtype=float).ravel()
    psd_denominator = np.maximum(1.0, np.asarray(psd_norm, dtype=float).ravel())
    if production.shape != entropy_denominator.shape:
        raise ValueError("entropy production and scale must have identical shapes")
    if eigenvalue.shape != psd_denominator.shape:
        raise ValueError("PSD eigenvalues and norms must have identical shapes")
    if production.size == 0 or eigenvalue.size == 0:
        raise ValueError("entropy and PSD audits require at least one interface")
    if not (
        np.all(np.isfinite(production))
        and np.all(np.isfinite(entropy_denominator))
        and np.all(np.isfinite(eigenvalue))
        and np.all(np.isfinite(psd_denominator))
    ):
        raise ValueError("entropy and PSD audit values must be finite")
    indices = (
        np.arange(max(production.size, eigenvalue.size), dtype=int)
        if interface_indices is None
        else np.asarray(interface_indices, dtype=int).ravel()
    )
    if indices.size < max(production.size, eigenvalue.size):
        raise ValueError("interface_indices is too short")
    scaled_entropy = production / entropy_denominator
    scaled_psd = eigenvalue / psd_denominator
    entropy_location = int(np.argmin(scaled_entropy))
    psd_location = int(np.argmin(scaled_psd))
    minimum_entropy = float(scaled_entropy[entropy_location])
    minimum_psd = float(scaled_psd[psd_location])
    return EntropyPsdAudit(
        passed=bool(minimum_entropy >= -1.0e-12 and minimum_psd >= -1.0e-11),
        minimum_scaled_entropy_margin=minimum_entropy,
        minimum_scaled_psd_margin=minimum_psd,
        entropy_interface_index=int(indices[entropy_location]),
        psd_interface_index=int(indices[psd_location]),
    )
