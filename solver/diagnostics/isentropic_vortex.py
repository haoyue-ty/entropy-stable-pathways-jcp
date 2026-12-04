"""Pure diagnostics for canonical Case-7 isentropic-vortex preservation."""

from __future__ import annotations

from typing import Any

import numpy as np

from solver.cases.isentropic_vortex import BACKGROUND, DOMAIN, coordinates, exact_center, exact_fields, minimum_image
from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.boundary import BoundarySet
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_flux


def field_error_norms(numerical: np.ndarray, exact: np.ndarray, mesh: CartesianMesh) -> dict[str, float]:
    """Return volume-weighted L1/L2/L-infinity norms."""

    numerical = np.asarray(numerical, dtype=float)
    exact = np.asarray(exact, dtype=float)
    if numerical.shape != exact.shape or numerical.shape[:2] != mesh.shape:
        raise ValueError("numerical and exact fields must share the Cartesian mesh")
    magnitude = np.abs(numerical - exact)
    if magnitude.ndim == 3:
        magnitude = np.linalg.norm(numerical - exact, axis=-1)
    volume = mesh.dx * mesh.dy
    total_volume = mesh.nx * mesh.ny * volume
    return {
        "l1": float(np.sum(magnitude) * volume / total_volume),
        "l2": float(np.sqrt(np.sum(magnitude * magnitude) * volume / total_volume)),
        "linf": float(np.max(magnitude)),
    }


def conservation_metrics(state: np.ndarray, mesh: CartesianMesh, gas: IdealGas) -> dict[str, float]:
    primitive = conservative_to_primitive(state, gas)
    rho, u, v, _ = np.moveaxis(primitive, -1, 0)
    volume = mesh.dx * mesh.dy
    return {
        "mass": float(np.sum(rho) * volume),
        "momentum_x": float(np.sum(rho * u) * volume),
        "momentum_y": float(np.sum(rho * v) * volume),
        "total_kinetic_energy": float(np.sum(0.5 * rho * (u * u + v * v)) * volume),
        "total_energy": float(np.sum(np.asarray(state)[..., 3]) * volume),
        "perturbation_kinetic_energy": float(
            np.sum(0.5 * rho * ((u - BACKGROUND[2]) ** 2 + (v - BACKGROUND[3]) ** 2)) * volume
        ),
    }


def entropy_metrics(state: np.ndarray, mesh: CartesianMesh, gas: IdealGas) -> dict[str, float]:
    primitive = conservative_to_primitive(state, gas)
    rho, _, _, p = np.moveaxis(primitive, -1, 0)
    entropy = np.log(p / rho**gas.gamma)
    mean = float(np.mean(entropy))
    deviation = entropy - mean
    volume = mesh.dx * mesh.dy
    mathematical = -rho * entropy / (gas.gamma - 1.0)
    return {
        "mean_entropy": mean,
        "entropy_rms_variation": float(np.sqrt(np.mean(deviation * deviation))),
        "maximum_entropy_deviation": float(np.max(np.abs(entropy))),
        "maximum_entropy_deviation_from_mean": float(np.max(np.abs(deviation))),
        "total_mathematical_entropy": float(np.sum(mathematical) * volume),
    }


def periodic_vorticity(u: np.ndarray, v: np.ndarray, mesh: CartesianMesh) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if u.shape != mesh.shape or v.shape != mesh.shape:
        raise ValueError("velocity arrays must match the Cartesian mesh")
    dv_dx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * mesh.dx)
    du_dy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * mesh.dy)
    return dv_dx - du_dy


def circular_vortex_center(weights: np.ndarray, mesh: CartesianMesh) -> tuple[float, float]:
    """Return a periodic circular centroid from non-negative core weights."""

    weights = np.maximum(np.asarray(weights, dtype=float), 0.0)
    if weights.shape != mesh.shape or not np.all(np.isfinite(weights)):
        raise ValueError("weights must be a finite mesh field")
    total = float(np.sum(weights))
    if total <= 0.0:
        return float("nan"), float("nan")
    x, y = coordinates(mesh)

    def one(values: np.ndarray, lower: float, length: float) -> float:
        angle = 2.0 * np.pi * (values - lower) / length
        z = np.sum(weights * np.exp(1j * angle)) / total
        return float(lower + (np.angle(z) % (2.0 * np.pi)) * length / (2.0 * np.pi))

    return one(x, mesh.xlim[0], mesh.xlim[1] - mesh.xlim[0]), one(y, mesh.ylim[0], mesh.ylim[1] - mesh.ylim[0])


def anisotropy_metrics(weights: np.ndarray, mesh: CartesianMesh, center: tuple[float, float]) -> dict[str, float]:
    weights = np.maximum(np.asarray(weights, dtype=float), 0.0)
    if weights.shape != mesh.shape:
        raise ValueError("weights must match the Cartesian mesh")
    x, y = coordinates(mesh)
    dx = minimum_image(x - center[0], mesh.xlim[1] - mesh.xlim[0])
    dy = minimum_image(y - center[1], mesh.ylim[1] - mesh.ylim[0])
    total = float(np.sum(weights))
    if total <= 0.0:
        return {"principal_axis_ratio": float("nan"), "principal_axis_angle": float("nan"), "lambda_min": float("nan"), "lambda_max": float("nan")}
    tensor = np.array(
        [[np.sum(weights * dx * dx), np.sum(weights * dx * dy)], [np.sum(weights * dx * dy), np.sum(weights * dy * dy)]],
        dtype=float,
    ) / total
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    angle = float(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
    ratio = float(eigenvalues[1] / eigenvalues[0]) if eigenvalues[0] > 0.0 else float("inf")
    return {"principal_axis_ratio": ratio, "principal_axis_angle": angle, "lambda_min": float(eigenvalues[0]), "lambda_max": float(eigenvalues[1])}


def radial_profile(values: np.ndarray, radii: np.ndarray, bin_edges: np.ndarray) -> dict[str, np.ndarray]:
    values = np.asarray(values, dtype=float)
    radii = np.asarray(radii, dtype=float)
    edges = np.asarray(bin_edges, dtype=float)
    if values.shape != radii.shape:
        raise ValueError("values and radii must have identical shapes")
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0.0):
        raise ValueError("bin edges must be strictly increasing")
    indices = np.digitize(radii.ravel(), edges, right=False) - 1
    indices[radii.ravel() == edges[-1]] = edges.size - 2
    counts = np.zeros(edges.size - 1, dtype=int)
    means = np.full(edges.size - 1, np.nan)
    standard_deviations = np.full(edges.size - 1, np.nan)
    for index in range(edges.size - 1):
        selected = indices == index
        counts[index] = int(np.sum(selected))
        if counts[index]:
            means[index] = float(np.mean(values.ravel()[selected]))
            standard_deviations[index] = float(np.std(values.ravel()[selected]))
    return {"bin_edges": edges, "bin_centers": 0.5 * (edges[:-1] + edges[1:]), "counts": counts, "means": means, "standard_deviations": standard_deviations}


def _spectrum(field: np.ndarray, mesh: CartesianMesh) -> dict[str, Any]:
    transform = np.fft.fft2(np.asarray(field, dtype=float)) / field.size
    power = np.abs(transform) ** 2
    kx = np.fft.fftfreq(mesh.nx, d=mesh.dx)
    ky = np.fft.fftfreq(mesh.ny, d=mesh.dy)
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    wave_number = np.hypot(kx_grid, ky_grid)
    total = float(np.sum(power))
    fractions = power / total if total > 0.0 else np.zeros_like(power)
    cutoff = float(np.max(wave_number))
    low = wave_number <= 0.25 * cutoff
    intermediate = (wave_number > 0.25 * cutoff) & (wave_number <= 0.5 * cutoff)
    high = wave_number > 0.5 * cutoff
    return {
        "power": power,
        "power_fraction": fractions,
        "wave_number": wave_number,
        "total_power": total,
        "low_fraction": float(np.sum(fractions[low])),
        "intermediate_fraction": float(np.sum(fractions[intermediate])),
        "high_fraction": float(np.sum(fractions[high])),
        "spectral_centroid": float(np.sum(wave_number * fractions)),
        "fraction_sum": float(np.sum(fractions)),
    }


def spectral_metrics(perturbation_u: np.ndarray, perturbation_v: np.ndarray, vorticity: np.ndarray, mesh: CartesianMesh) -> dict[str, Any]:
    kinetic_u = _spectrum(perturbation_u, mesh)
    kinetic_v = _spectrum(perturbation_v, mesh)
    kinetic_power = kinetic_u["power"] + kinetic_v["power"]
    kinetic_total = float(np.sum(kinetic_power))
    kinetic_fraction = kinetic_power / kinetic_total if kinetic_total > 0.0 else np.zeros_like(kinetic_power)
    wave_number = kinetic_u["wave_number"]
    cutoff = float(np.max(wave_number))
    vort = _spectrum(vorticity, mesh)
    return {
        "wave_number": wave_number,
        "kinetic_power": kinetic_power,
        "kinetic_power_fraction": kinetic_fraction,
        "kinetic_power_fraction_sum": float(np.sum(kinetic_fraction)),
        "kinetic_low_fraction": float(np.sum(kinetic_fraction[wave_number <= 0.25 * cutoff])),
        "kinetic_intermediate_fraction": float(np.sum(kinetic_fraction[(wave_number > 0.25 * cutoff) & (wave_number <= 0.5 * cutoff)])),
        "kinetic_high_fraction": float(np.sum(kinetic_fraction[wave_number > 0.5 * cutoff])),
        "kinetic_spectral_centroid": float(np.sum(wave_number * kinetic_fraction)),
        "vorticity_power": vort["power"],
        "vorticity_power_fraction": vort["power_fraction"],
        "vorticity_power_fraction_sum": vort["fraction_sum"],
        "vorticity_low_fraction": vort["low_fraction"],
        "vorticity_intermediate_fraction": vort["intermediate_fraction"],
        "vorticity_high_fraction": vort["high_fraction"],
        "vorticity_spectral_centroid": vort["spectral_centroid"],
    }


def vortex_metrics(state: np.ndarray, initial: np.ndarray, mesh: CartesianMesh, time: float, gas: IdealGas) -> dict[str, float]:
    primitive = conservative_to_primitive(state, gas)
    initial_primitive = conservative_to_primitive(initial, gas)
    exact = exact_fields(mesh, time, gas)
    rho, u, v, p = np.moveaxis(primitive, -1, 0)
    exact_velocity = np.stack((exact["u"], exact["v"]), axis=-1)
    numerical_velocity = np.stack((u, v), axis=-1)
    result: dict[str, float] = {}
    for name, numerical, reference in (("density", rho, exact["rho"]), ("pressure", p, exact["p"]), ("u", u, exact["u"]), ("v", v, exact["v"]), ("velocity", numerical_velocity, exact_velocity)):
        for norm, value in field_error_norms(numerical, reference, mesh).items():
            result[f"{name}_{norm}"] = value
    current_conservation = conservation_metrics(state, mesh, gas)
    initial_conservation = conservation_metrics(initial, mesh, gas)
    for key, value in current_conservation.items():
        reference = initial_conservation[key]
        result[key] = value
        result[f"{key}_initial"] = reference
        result[f"{key}_drift"] = value - reference
        result[f"{key}_normalized"] = value / reference if reference != 0.0 else float("nan")
    numerical_omega = periodic_vorticity(u, v, mesh)
    exact_omega = periodic_vorticity(exact["u"], exact["v"], mesh)
    initial_omega = periodic_vorticity(initial_primitive[..., 1], initial_primitive[..., 2], mesh)
    volume = mesh.dx * mesh.dy
    enstrophy = float(0.5 * np.sum(numerical_omega**2) * volume)
    initial_enstrophy = float(0.5 * np.sum(initial_omega**2) * volume)
    result.update({f"vorticity_{k}": value for k, value in field_error_norms(numerical_omega, exact_omega, mesh).items()})
    result.update({"peak_abs_vorticity": float(np.max(np.abs(numerical_omega))), "vorticity_rms": float(np.sqrt(np.mean(numerical_omega**2))), "enstrophy": enstrophy, "enstrophy_initial": initial_enstrophy, "enstrophy_normalized": enstrophy / initial_enstrophy})
    center = circular_vortex_center(1.0 - rho, mesh)
    exact_c = exact_center(time)
    dcx = float(minimum_image(center[0] - exact_c[0], DOMAIN[1] - DOMAIN[0]))
    dcy = float(minimum_image(center[1] - exact_c[1], DOMAIN[1] - DOMAIN[0]))
    result.update({"center_x": center[0], "center_y": center[1], "exact_center_x": exact_c[0], "exact_center_y": exact_c[1], "center_error": float(np.hypot(dcx, dcy))})
    result.update({"rho_min": float(np.min(rho)), "rho_max": float(np.max(rho)), "p_min": float(np.min(p)), "p_max": float(np.max(p)), "maximum_velocity_perturbation": float(np.max(np.hypot(u - BACKGROUND[2], v - BACKGROUND[3]))), "density_deficit": float(1.0 - np.min(rho)), "pressure_deficit": float(1.0 - np.min(p))})
    exact_values = {"rho_min": float(np.min(exact["rho"])), "p_min": float(np.min(exact["p"])), "maximum_velocity_perturbation": float(np.max(exact["perturbation_speed"])), "peak_abs_vorticity": float(np.max(np.abs(exact_omega))), "density_deficit": float(1.0 - np.min(exact["rho"])), "pressure_deficit": float(1.0 - np.min(exact["p"]))}
    for key, reference in exact_values.items():
        result[f"exact_{key}"] = reference
        if key.endswith("deficit") or key.startswith("maximum") or key.startswith("peak"):
            result[f"{key}_retention"] = result[key] / reference
    result.update(entropy_metrics(state, mesh, gas))
    result.update(anisotropy_metrics(1.0 - rho, mesh, center))
    result["finite_state"] = float(np.all(np.isfinite(state)))
    return result


def activation_metrics(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas, *, q_aa: float, q_at: float) -> dict[str, float]:
    """Reduce cross-modal opportunity, channel production, entropy, and PSD evidence."""

    full, diagnostics = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=q_at)
    base, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=0.0, q_at=0.0)
    acoustic, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=0.0)
    jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    production = lambda matrix: np.einsum("...i,...ij,...j->...", jump, matrix, jump)
    full_p = production(full)
    base_p = production(base)
    acoustic_p = production(acoustic)
    opportunity = np.asarray(diagnostics["chi_a"]) * np.asarray(diagnostics["j"][2]) ** 2
    return {"A_at_max": float(np.max(opportunity)), "A_at_int": float(np.sum(opportunity)), "D_at": float(np.sum(full_p - acoustic_p)), "D_aa": float(np.sum(acoustic_p - base_p)), "D_total": float(np.sum(full_p)), "minimum_entropy_production": float(np.min(full_p)), "minimum_psd_eigenvalue": float(np.min(np.linalg.eigvalsh(full)))}


def activation_audit(
    state: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    include_isolated_rhs: bool = False,
) -> dict[str, Any]:
    """Audit both periodic face families and optionally isolate the fixed q_at RHS."""

    state = np.asarray(state, dtype=float)
    if state.shape != mesh.shape + (4,):
        raise ValueError("state must match the Cartesian mesh")
    x = activation_metrics(state, np.roll(state, -1, axis=1), np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at)
    y = activation_metrics(state, np.roll(state, -1, axis=0), np.array([0.0, 1.0]), gas, q_aa=q_aa, q_at=q_at)
    result: dict[str, Any] = {
        "A_at_max": max(x["A_at_max"], y["A_at_max"]),
        "A_at_int": x["A_at_int"] * mesh.dy + y["A_at_int"] * mesh.dx,
        "D_at": x["D_at"] * mesh.dy + y["D_at"] * mesh.dx,
        "D_aa": x["D_aa"] * mesh.dy + y["D_aa"] * mesh.dx,
        "D_total": x["D_total"] * mesh.dy + y["D_total"] * mesh.dx,
        "minimum_entropy_production": min(x["minimum_entropy_production"], y["minimum_entropy_production"]),
        "minimum_psd_eigenvalue": min(x["minimum_psd_eigenvalue"], y["minimum_psd_eigenvalue"]),
    }
    result["D_at_over_D_total"] = result["D_at"] / result["D_total"] if result["D_total"] != 0.0 else float("nan")
    result["D_at_over_D_aa"] = result["D_at"] / result["D_aa"] if result["D_aa"] != 0.0 else float("nan")
    if include_isolated_rhs:
        def rhs(candidate: np.ndarray, qat: float) -> np.ndarray:
            flux = lambda left, right, normal, local_gas: proposed_cross_mode_flux(
                left, right, normal, local_gas, q_aa=3.96, q_at=qat
            )
            return finite_volume_rhs(candidate, mesh, BoundarySet.periodic(), flux, gas)

        difference = rhs(state, 0.396) - rhs(state, 0.0)
        per_cell = np.linalg.norm(difference, axis=-1)
        volume = mesh.dx * mesh.dy
        result.update(
            {
                "isolated_qat_rhs_max": float(np.max(np.abs(difference))),
                "isolated_qat_rhs_rms": float(np.sqrt(np.mean(difference * difference))),
                "isolated_qat_rhs_integrated_norm": float(np.sum(per_cell) * volume),
                "isolated_qat_rhs_map": difference,
                "isolated_qat_entropy_production_contribution": result["D_at"],
            }
        )
    return result
