"""Pure diagnostics for periodic nonlinear Double Shear Layer states."""

from __future__ import annotations

import numpy as np

from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.mesh import CartesianMesh
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation


def conserved_integrals(state: np.ndarray, mesh: CartesianMesh, gas: IdealGas) -> dict[str, float]:
    primitive = conservative_to_primitive(state, gas)
    rho, u, v, p = np.moveaxis(primitive, -1, 0)
    area = mesh.dx * mesh.dy
    kinetic_x = 0.5 * rho * u * u
    kinetic_y = 0.5 * rho * v * v
    return {
        "mass": float(np.sum(rho) * area),
        "x_momentum": float(np.sum(rho * u) * area),
        "y_momentum": float(np.sum(rho * v) * area),
        "total_energy": float(np.sum(state[..., 3]) * area),
        "kinetic_energy": float(np.sum(kinetic_x + kinetic_y) * area),
        "streamwise_kinetic_energy": float(np.sum(kinetic_x) * area),
        "transverse_kinetic_energy": float(np.sum(kinetic_y) * area),
        "rho_min": float(np.min(rho)), "rho_max": float(np.max(rho)),
        "p_min": float(np.min(p)), "p_max": float(np.max(p)),
    }


def periodic_vorticity(u: np.ndarray, v: np.ndarray, mesh: CartesianMesh) -> np.ndarray:
    return ((np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * mesh.dx)
            - (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * mesh.dy))


def vorticity_metrics(vorticity: np.ndarray, mesh: CartesianMesh) -> dict[str, float]:
    area = mesh.dx * mesh.dy
    return {"enstrophy": float(0.5 * np.sum(vorticity * vorticity) * area),
            "peak_abs_vorticity": float(np.max(np.abs(vorticity))),
            "vorticity_rms": float(np.sqrt(np.mean(vorticity * vorticity)))}


def seeded_mode_amplitude(v: np.ndarray, mesh: CartesianMesh) -> float:
    """Amplitude of the streamwise k=1 vertical-velocity mode averaged over y."""
    mean_v = np.mean(np.asarray(v, dtype=float), axis=0)
    coefficient = np.fft.rfft(mean_v) / mesh.nx
    return float(2.0 * np.abs(coefficient[1]))


def shear_thickness(u: np.ndarray, mesh: CartesianMesh) -> dict[str, float]:
    profile = np.mean(u, axis=1)
    derivative = (np.roll(profile, -1) - np.roll(profile, 1)) / (2.0 * mesh.dy)
    y = (np.arange(mesh.ny) + 0.5) * mesh.dy
    results: dict[str, float] = {}
    for name, centre in (("lower", 0.25), ("upper", 0.75)):
        mask = np.abs(y - centre) < 0.15
        max_gradient = float(np.max(np.abs(derivative[mask])))
        results[f"{name}_vorticity_thickness"] = 2.0 / max_gradient if max_gradient > 0.0 else float("nan")
    return results


def isotropic_spectrum(values: np.ndarray, mesh: CartesianMesh) -> dict[str, np.ndarray | float]:
    transform = np.fft.fft2(values) / values.size
    power = np.abs(transform) ** 2
    kx, ky = np.meshgrid(np.fft.fftfreq(mesh.nx, mesh.dx), np.fft.fftfreq(mesh.ny, mesh.dy))
    radius = np.rint(np.hypot(kx, ky)).astype(int)
    bins = np.arange(radius.max() + 1)
    binned = np.bincount(radius.ravel(), weights=power.ravel(), minlength=bins.size)
    total = float(np.sum(power))
    high = radius >= max(2, int(0.5 * radius.max()))
    return {"wavenumber": bins, "power": binned, "total_power": total,
            "high_k_fraction": float(np.sum(power[high]) / total) if total else 0.0}


def directional_anisotropy(values: np.ndarray, mesh: CartesianMesh) -> float:
    spectrum = np.abs(np.fft.fft2(values) / values.size) ** 2
    kx, ky = np.meshgrid(np.fft.fftfreq(mesh.nx, mesh.dx), np.fft.fftfreq(mesh.ny, mesh.dy))
    x_energy = float(np.sum(spectrum[np.abs(kx) > np.abs(ky)]))
    y_energy = float(np.sum(spectrum[np.abs(ky) > np.abs(kx)]))
    return abs(x_energy - y_energy) / (x_energy + y_energy) if x_energy + y_energy else 0.0


def activation_budget(state: np.ndarray, mesh: CartesianMesh, gas: IdealGas, *, q_aa: float, q_at: float) -> dict[str, float]:
    totals = {"A_at_max": 0.0, "A_at_int": 0.0, "D_at": 0.0, "D_aa": 0.0,
              "minimum_entropy_production": float("inf"), "minimum_psd_eigenvalue": float("inf")}
    for left, right, normal, measure in ((state, np.roll(state, -1, 1), np.array([1.0, 0.0]), mesh.dy),
                                         (state, np.roll(state, -1, 0), np.array([0.0, 1.0]), mesh.dx)):
        full, info = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=q_at)
        acoustic, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=0.0)
        base, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=0.0, q_at=0.0)
        jump = entropy_variables(right, gas) - entropy_variables(left, gas)
        prod = lambda m: np.einsum("...i,...ij,...j->...", jump, m, jump)
        opportunity = np.asarray(info["chi_a"]) * np.asarray(info["j"][2]) ** 2
        totals["A_at_max"] = max(totals["A_at_max"], float(np.max(opportunity)))
        totals["A_at_int"] += float(np.sum(opportunity) * measure)
        totals["D_at"] += float(np.sum(prod(full) - prod(acoustic)) * measure)
        totals["D_aa"] += float(np.sum(prod(acoustic) - prod(base)) * measure)
        totals["minimum_entropy_production"] = min(totals["minimum_entropy_production"], float(np.min(prod(full))))
        totals["minimum_psd_eigenvalue"] = min(totals["minimum_psd_eigenvalue"], float(np.min(np.linalg.eigvalsh(full))))
    return totals
