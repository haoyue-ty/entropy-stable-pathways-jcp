"""Pure diagnostics for the frozen historical Gresho causal benchmark.

The analytic field follows the manuscript protocol plus its audited continuous
radial-balance completion.  This module does not advance a state or modify a
numerical flux.
"""

from __future__ import annotations

import numpy as np

from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive, primitive_to_conservative
from solver.core.mesh import CartesianMesh
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation


GRESHO_RADIUS = 0.2
GRESHO_SPEED = 1.0
GRESHO_CENTRE = (0.5, 0.5)

_FROZEN_VARIANTS = {
    "A_original": (13.2, 0.0),
    "B_reduced_qaa": (3.96, 0.0),
    "D_reduced_qaa_low_qat": (3.96, 0.396),
}


def _nonnegative_radii(r: np.ndarray | float) -> np.ndarray:
    radii = np.asarray(r, dtype=float)
    if np.any(~np.isfinite(radii)) or np.any(radii < 0.0):
        raise ValueError("radii must be finite and non-negative")
    return radii


def pressure_profile(r: np.ndarray | float, *, mach: float = 1.0e-3, gamma: float = 1.4) -> np.ndarray:
    """Return the completed continuous radial-balance pressure profile."""

    radii = _nonnegative_radii(r)
    mach = float(mach)
    gamma = float(gamma)
    if not np.isfinite(mach) or mach <= 0.0:
        raise ValueError("mach must be a finite positive scalar")
    if not np.isfinite(gamma) or gamma <= 1.0:
        raise ValueError("gamma must be a finite scalar greater than one")
    s = radii / GRESHO_RADIUS
    dynamic = np.empty_like(s)
    inner = s < 1.0
    annular = (s >= 1.0) & (s < 2.0)
    dynamic[inner] = 0.5 * s[inner] * s[inner]
    annular_s = s[annular]
    dynamic[annular] = 0.5 * annular_s * annular_s - 4.0 * annular_s + 4.0 * np.log(annular_s) + 4.0
    dynamic[s >= 2.0] = 4.0 * np.log(2.0) - 2.0
    return 1.0 / (gamma * mach * mach) - 0.5 + dynamic


def tangential_velocity(r: np.ndarray | float) -> np.ndarray:
    """Return the exact piecewise tangential velocity."""

    s = _nonnegative_radii(r) / GRESHO_RADIUS
    return np.where(s < 1.0, GRESHO_SPEED * s, np.where(s < 2.0, GRESHO_SPEED * (2.0 - s), 0.0))


def _coordinates(mesh: CartesianMesh) -> tuple[np.ndarray, np.ndarray]:
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    return np.meshgrid(x, y)


def exact_gresho_fields(mesh: CartesianMesh, *, mach: float, gas: IdealGas) -> dict[str, np.ndarray]:
    """Return exact primitive, radial, and Cartesian cell-centre fields."""

    x, y = _coordinates(mesh)
    dx = x - GRESHO_CENTRE[0]
    dy = y - GRESHO_CENTRE[1]
    r = np.hypot(dx, dy)
    v_theta = tangential_velocity(r)
    inv_r = np.divide(1.0, r, out=np.zeros_like(r), where=r > 0.0)
    u = -v_theta * dy * inv_r
    v = v_theta * dx * inv_r
    u_r = (u * dx + v * dy) * inv_r
    rho = np.ones_like(r)
    p = pressure_profile(r, mach=mach, gamma=gas.gamma)
    return {
        "x": x,
        "y": y,
        "r": r,
        "dx": dx,
        "dy": dy,
        "rho": rho,
        "u": u,
        "v": v,
        "p": p,
        "v_theta": v_theta,
        "u_r": u_r,
    }


def gresho_initial_state(*, n: int, mach: float, gas: IdealGas) -> tuple[CartesianMesh, np.ndarray]:
    """Construct the square periodic-protocol mesh and positive state."""

    mesh = CartesianMesh(nx=n, ny=n, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    fields = exact_gresho_fields(mesh, mach=mach, gas=gas)
    primitive = np.stack((fields["rho"], fields["u"], fields["v"], fields["p"]), axis=-1)
    return mesh, primitive_to_conservative(primitive, gas)


def periodic_vorticity(u: np.ndarray, v: np.ndarray, mesh: CartesianMesh) -> np.ndarray:
    """Return ``dv/dx - du/dy`` using a periodic second-order central difference."""

    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if u.shape != mesh.shape or v.shape != mesh.shape:
        raise ValueError("velocity arrays must match the Cartesian mesh shape")
    dv_dx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * mesh.dx)
    du_dy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * mesh.dy)
    return dv_dx - du_dy


def vorticity_metrics(u: np.ndarray, v: np.ndarray, mesh: CartesianMesh) -> dict[str, float | np.ndarray]:
    """Return periodic vorticity and unit-area-cell enstrophy diagnostics."""

    vorticity = periodic_vorticity(u, v, mesh)
    x, y = _coordinates(mesh)
    radius = np.hypot(x - GRESHO_CENTRE[0], y - GRESHO_CENTRE[1])
    vortex = radius < 0.4
    density = 0.5 * vorticity * vorticity
    area = mesh.dx * mesh.dy
    return {
        "peak_abs_vorticity": float(np.max(np.abs(vorticity))),
        "vorticity_rms": float(np.sqrt(np.mean(vorticity * vorticity))),
        "enstrophy_global": float(np.sum(density) * area),
        "enstrophy_vortex": float(np.sum(density[vortex]) * area),
        "vorticity": vorticity,
        "radius": radius,
    }


def vortex_center(vorticity: np.ndarray, mesh: CartesianMesh) -> np.ndarray:
    """Return the vorticity-squared centroid over the fixed ``r < 0.4`` disk."""

    vorticity = np.asarray(vorticity, dtype=float)
    if vorticity.shape != mesh.shape:
        raise ValueError("vorticity must match the Cartesian mesh shape")
    x, y = _coordinates(mesh)
    radius = np.hypot(x - GRESHO_CENTRE[0], y - GRESHO_CENTRE[1])
    weights = np.where(radius < 0.4, vorticity * vorticity, 0.0)
    total = float(np.sum(weights))
    if total == 0.0:
        return np.array([np.nan, np.nan])
    return np.array([np.sum(x * weights) / total, np.sum(y * weights) / total])


def vorticity_spectrum(
    vorticity: np.ndarray,
    mesh: CartesianMesh | None = None,
) -> dict[str, float | np.ndarray]:
    """Return a full two-dimensional FFT power spectrum normalized to unit sum."""

    vorticity = np.asarray(vorticity, dtype=float)
    if vorticity.ndim != 2 or min(vorticity.shape) < 2:
        raise ValueError("vorticity spectrum requires a two-dimensional field")
    if mesh is not None and vorticity.shape != mesh.shape:
        raise ValueError("vorticity must match the Cartesian mesh shape")
    transform = np.fft.fft2(vorticity) / vorticity.size
    power = np.abs(transform) ** 2
    total_power = float(np.sum(power))
    spectrum = power / total_power if total_power > 0.0 else np.zeros_like(power)
    dx = mesh.dx if mesh is not None else 1.0
    dy = mesh.dy if mesh is not None else 1.0
    kx = np.fft.fftfreq(vorticity.shape[1], d=dx)
    ky = np.fft.fftfreq(vorticity.shape[0], d=dy)
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    return {
        "spectrum": spectrum,
        "total_power": total_power,
        "kx": kx_grid,
        "ky": ky_grid,
        "wave_number": np.hypot(kx_grid, ky_grid),
    }


def preservation_metrics(
    state: np.ndarray,
    initial_state: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
) -> dict[str, float | np.ndarray]:
    """Return exact-field preservation errors, integrals, and profile arrays."""

    state = np.asarray(state, dtype=float)
    initial_state = np.asarray(initial_state, dtype=float)
    if state.shape != mesh.shape + (4,) or initial_state.shape != state.shape:
        raise ValueError("current and initial states must match the Cartesian mesh")
    primitive = conservative_to_primitive(state, gas)
    initial_primitive = conservative_to_primitive(initial_state, gas)
    x, y = _coordinates(mesh)
    dx = x - GRESHO_CENTRE[0]
    dy = y - GRESHO_CENTRE[1]
    radius = np.hypot(dx, dy)
    inv_r = np.divide(1.0, radius, out=np.zeros_like(radius), where=radius > 0.0)
    u = primitive[..., 1]
    v = primitive[..., 2]
    u_r = (u * dx + v * dy) * inv_r
    v_theta = (-u * dy + v * dx) * inv_r
    initial_u = initial_primitive[..., 1]
    initial_v = initial_primitive[..., 2]
    velocity_error = np.hypot(u - initial_u, v - initial_v)
    pressure_error = primitive[..., 3] - initial_primitive[..., 3]
    area = mesh.dx * mesh.dy
    vortex = radius < 0.4

    def integral(values: np.ndarray, mask: np.ndarray | None = None) -> float:
        selected = values if mask is None else values[mask]
        return float(np.sum(selected) * area)

    def normalized(value: float, reference: float) -> float:
        if reference != 0.0:
            return value / reference
        return 1.0 if value == 0.0 else float("nan")

    kinetic = 0.5 * primitive[..., 0] * (u * u + v * v)
    initial_kinetic = 0.5 * initial_primitive[..., 0] * (initial_u * initial_u + initial_v * initial_v)
    angular = primitive[..., 0] * (dx * v - dy * u)
    initial_angular = initial_primitive[..., 0] * (dx * initial_v - dy * initial_u)
    ke_global = integral(kinetic)
    ke_initial_global = integral(initial_kinetic)
    ke_vortex = integral(kinetic, vortex)
    ke_initial_vortex = integral(initial_kinetic, vortex)
    momentum_global = integral(angular)
    momentum_initial_global = integral(initial_angular)
    momentum_vortex = integral(angular, vortex)
    momentum_initial_vortex = integral(initial_angular, vortex)
    result: dict[str, float | np.ndarray] = {
        "radius": radius,
        "rho": primitive[..., 0],
        "u": u,
        "v": v,
        "p": primitive[..., 3],
        "u_r": u_r,
        "v_theta": v_theta,
        "primitive": primitive,
        "initial_primitive": initial_primitive,
        "velocity_l1": float(np.mean(np.abs(velocity_error))),
        "velocity_l2": float(np.sqrt(np.mean(velocity_error * velocity_error))),
        "velocity_linf": float(np.max(np.abs(velocity_error))),
        "radial_velocity_rms": float(np.sqrt(np.mean(u_r * u_r))),
        "radial_velocity_max": float(np.max(np.abs(u_r))),
        "kinetic_energy_global": ke_global,
        "kinetic_energy_initial_global": ke_initial_global,
        "kinetic_energy_global_normalized": normalized(ke_global, ke_initial_global),
        "kinetic_energy_vortex": ke_vortex,
        "kinetic_energy_initial_vortex": ke_initial_vortex,
        "kinetic_energy_vortex_normalized": normalized(ke_vortex, ke_initial_vortex),
        "angular_momentum_global": momentum_global,
        "angular_momentum_initial_global": momentum_initial_global,
        "angular_momentum_global_normalized": normalized(momentum_global, momentum_initial_global),
        "angular_momentum_vortex": momentum_vortex,
        "angular_momentum_initial_vortex": momentum_initial_vortex,
        "angular_momentum_vortex_normalized": normalized(momentum_vortex, momentum_initial_vortex),
        "pressure_l1": float(np.mean(np.abs(pressure_error))),
        "pressure_l2": float(np.sqrt(np.mean(pressure_error * pressure_error))),
        "pressure_linf": float(np.max(np.abs(pressure_error))),
        "pressure_max_drift": float(np.max(primitive[..., 3]) - np.max(initial_primitive[..., 3])),
        "rho_min": float(np.min(primitive[..., 0])),
        "p_min": float(np.min(primitive[..., 3])),
    }
    return result


def radial_profile(
    values: np.ndarray,
    radii: np.ndarray,
    *,
    bin_edges: np.ndarray,
) -> dict[str, np.ndarray]:
    """Reduce values into fixed radial bins without empty-bin division."""

    values = np.asarray(values, dtype=float)
    radii = np.asarray(radii, dtype=float)
    edges = np.asarray(bin_edges, dtype=float)
    if values.shape != radii.shape:
        raise ValueError("values and radii must have identical shapes")
    if edges.ndim != 1 or edges.size < 2 or np.any(~np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
        raise ValueError("bin_edges must be a finite, strictly increasing one-dimensional array")
    flat_values = values.ravel()
    flat_radii = radii.ravel()
    bins = edges.size - 1
    counts = np.zeros(bins, dtype=int)
    means = np.full(bins, np.nan)
    standard_deviations = np.full(bins, np.nan)
    for index in range(bins):
        upper_test = flat_radii <= edges[index + 1] if index == bins - 1 else flat_radii < edges[index + 1]
        selected = (flat_radii >= edges[index]) & upper_test
        counts[index] = int(np.sum(selected))
        if counts[index]:
            means[index] = float(np.mean(flat_values[selected]))
            standard_deviations[index] = float(np.std(flat_values[selected]))
    return {
        "bin_edges": edges,
        "bin_centres": 0.5 * (edges[:-1] + edges[1:]),
        "counts": counts,
        "means": means,
        "standard_deviations": standard_deviations,
    }


def directional_anisotropy(
    values: np.ndarray,
    radii: np.ndarray,
    *,
    bin_edges: np.ndarray,
) -> dict[str, float | np.ndarray]:
    """Measure angular scatter as variance about each fixed radial-bin mean."""

    profile = radial_profile(values, radii, bin_edges=bin_edges)
    angular_variance = profile["standard_deviations"] ** 2
    counts = profile["counts"]
    populated = counts > 0
    total_count = int(np.sum(counts[populated]))
    mean_variance = (
        float(np.sum(angular_variance[populated] * counts[populated]) / total_count)
        if total_count
        else float("nan")
    )
    return {
        **profile,
        "angular_variance": angular_variance,
        "mean_angular_variance": mean_variance,
        "anisotropy_rms": float(np.sqrt(mean_variance)),
    }


def activation_metrics(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
) -> dict[str, float]:
    """Reduce one face batch into immutable cross-mode opportunity and PSD audits."""

    dissipation, diagnostics = proposed_cross_mode_dissipation(
        left, right, normal, gas, q_aa=q_aa, q_at=q_at
    )
    base, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=0.0, q_at=0.0)
    acoustic, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=0.0)
    jump = entropy_variables(right, gas) - entropy_variables(left, gas)

    def production(matrix: np.ndarray) -> np.ndarray:
        return np.einsum("...i,...ij,...j->...", jump, matrix, jump)

    full_production = production(dissipation)
    base_production = production(base)
    acoustic_production = production(acoustic)
    opportunity = np.asarray(diagnostics["chi_a"]) * np.asarray(diagnostics["j"][2]) ** 2
    return {
        "A_at_max": float(np.max(opportunity)),
        "A_at_int": float(np.sum(opportunity)),
        "D_at": float(np.sum(full_production - acoustic_production)),
        "D_aa": float(np.sum(acoustic_production - base_production)),
        "minimum_entropy_production": float(np.min(full_production)),
        "minimum_psd_eigenvalue": float(np.min(np.linalg.eigvalsh(dissipation))),
    }


def validate_variant_lock(name: str, q_aa: float, q_at: float) -> None:
    """Reject every coefficient pair outside the immutable A/B/D matrix."""

    candidate = (float(q_aa), float(q_at))
    if name not in _FROZEN_VARIANTS or candidate != _FROZEN_VARIANTS[name]:
        raise ValueError(f"not a frozen Gresho variant: {name!r} with {candidate!r}")
