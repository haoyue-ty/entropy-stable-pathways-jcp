"""One-dimensional stationary normal-shock ablation case.

The case uses exact ideal-gas Rankine--Hugoniot states on either side of an
initial interface.  It is deliberately first order so that changes in shock
thickness can be attributed to the interface dissipation rather than to a
reconstruction or limiter.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from solver.core.boundary import Boundary, BoundarySet
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
    sound_speed,
)
from solver.core.finite_volume import finite_volume_rhs
from solver.core.implicit_integrator import (
    DEFAULT_GMRES_MAXITER,
    DEFAULT_NEWTON_MAXITER,
    DEFAULT_NEWTON_TOLERANCE,
    ImplicitHistory,
    advance_backward_euler_jfnk,
    build_sparse_ilu_preconditioner,
)
from solver.core.jfnk import JfnkControls, solve_scaled_jfnk
from solver.core.mesh import CartesianMesh
from solver.core.steady_ptc import (
    PtcControls,
    PtcHistory,
    StateAudit,
    solve_steady_ptc,
    steady_residual_rms,
)
from solver.core.time_integrator import IntegrationHistory, advance_ssp_rk3
from solver.diagnostics.steady_normal_shock import (
    dimensionless_shock_metrics,
    entropy_psd_margins,
    normal_shock_reference_scales,
)
from solver.experiments.cross_mode_variants import CrossModeVariant, load_cross_mode_variant
from solver.fluxes.proposed_cross_mode import (
    proposed_cross_mode_dissipation,
    proposed_cross_mode_flux_with_diagnostics,
)
from solver.fluxes.unbounded_cross_mode import (
    unbounded_cross_mode_flux_with_diagnostics,
)


CONFIG_DIRECTORY = Path(__file__).parents[1] / "experiments" / "configs"


FluxWithDiagnostics = Callable[
    [np.ndarray, np.ndarray, np.ndarray, IdealGas],
    tuple[np.ndarray, dict[str, object]],
]
DissipationWithDiagnostics = Callable[
    [np.ndarray, np.ndarray, np.ndarray, IdealGas],
    tuple[np.ndarray, dict[str, object]],
]


@dataclass(frozen=True)
class NormalShockMethod:
    """Flux and dissipation functions bound to one named parameter choice."""

    name: str
    q_aa: float
    q_at: float
    flux_with_diagnostics: FluxWithDiagnostics
    dissipation: DissipationWithDiagnostics


@dataclass(frozen=True)
class NormalShockRun:
    """State and diagnostics from one normal-shock ablation run."""

    mach: float
    variant: CrossModeVariant
    mesh: CartesianMesh
    upstream: np.ndarray
    downstream: np.ndarray
    state: np.ndarray
    history: IntegrationHistory | ImplicitHistory | PtcHistory
    metrics: dict[str, float | str]
    time_integrator: str = "ssp_rk3"
    dt: float | None = None


@dataclass(frozen=True)
class NormalShockSuiteEntry:
    """Completed or failed member of the predeclared ablation suite."""

    mach: float
    variant_name: str
    status: str
    result: NormalShockRun | None
    error: str


def normal_shock_states(mach: float, gas: IdealGas) -> tuple[np.ndarray, np.ndarray]:
    """Return upstream and downstream primitive states for a fixed shock."""

    mach = float(mach)
    if not np.isfinite(mach) or mach <= 1.0:
        raise ValueError("normal-shock upstream Mach number must be finite and greater than one")
    gamma = gas.gamma
    density_ratio = (gamma + 1.0) * mach * mach / ((gamma - 1.0) * mach * mach + 2.0)
    pressure_ratio = 1.0 + 2.0 * gamma * (mach * mach - 1.0) / (gamma + 1.0)
    upstream_sound = np.sqrt(gamma)
    upstream = np.array([1.0, mach * upstream_sound, 0.0, 1.0])
    downstream = np.array([density_ratio, upstream[1] / density_ratio, 0.0, pressure_ratio])
    return upstream, downstream


def _threshold_position(x: np.ndarray, normalized: np.ndarray, threshold: float) -> float:
    indices = np.flatnonzero(normalized >= threshold)
    if indices.size == 0:
        raise ValueError(f"profile never reaches its {100.0 * threshold:g}% shock level")
    upper = int(indices[0])
    if upper == 0:
        return float(x[0])
    lower = upper - 1
    value_lower = float(normalized[lower])
    value_upper = float(normalized[upper])
    if value_upper == value_lower:
        return float(x[upper])
    fraction = (threshold - value_lower) / (value_upper - value_lower)
    return float(x[lower] + fraction * (x[upper] - x[lower]))


def _normalized_tv(values: np.ndarray, left: float, right: float) -> float:
    jump = abs(float(right) - float(left))
    if jump == 0.0:
        raise ValueError("total variation normalization requires a non-zero reference jump")
    return float(np.sum(np.abs(np.diff(values))) / jump)


def _relative_overshoot(values: np.ndarray, left: float, right: float) -> tuple[float, float]:
    lower, upper = sorted((float(left), float(right)))
    jump = upper - lower
    return max(float(np.max(values)) - upper, 0.0) / jump, max(lower - float(np.min(values)), 0.0) / jump


def profile_diagnostics(
    x: np.ndarray,
    density: np.ndarray,
    pressure_values: np.ndarray,
    *,
    upstream: np.ndarray,
    downstream: np.ndarray,
    dx: float,
) -> dict[str, float]:
    """Measure shock thickness, overshoot and normalized total variation."""

    x = np.asarray(x, dtype=float)
    density = np.asarray(density, dtype=float)
    pressure_values = np.asarray(pressure_values, dtype=float)
    if x.ndim != 1 or density.shape != x.shape or pressure_values.shape != x.shape:
        raise ValueError("x, density and pressure profiles must be one-dimensional arrays of equal length")
    density_jump = float(downstream[0] - upstream[0])
    if density_jump <= 0.0:
        raise ValueError("normal-shock density reference must increase from upstream to downstream")
    normalized_density = (density - upstream[0]) / density_jump
    x10 = _threshold_position(x, normalized_density, 0.1)
    x50 = _threshold_position(x, normalized_density, 0.5)
    x90 = _threshold_position(x, normalized_density, 0.9)
    width = x90 - x10
    pressure_overshoot, pressure_undershoot = _relative_overshoot(
        pressure_values, upstream[3], downstream[3]
    )
    density_overshoot, density_undershoot = _relative_overshoot(density, upstream[0], downstream[0])
    pressure_tv = _normalized_tv(pressure_values, upstream[3], downstream[3])
    density_tv = _normalized_tv(density, upstream[0], downstream[0])
    return {
        "shock_position_x": x50,
        "shock_width_x": width,
        "shock_width_cells": width / float(dx),
        "pressure_overshoot": pressure_overshoot,
        "pressure_undershoot": pressure_undershoot,
        "density_overshoot": density_overshoot,
        "density_undershoot": density_undershoot,
        "pressure_tv": pressure_tv,
        "density_tv": density_tv,
        "tv": pressure_tv,
        "tv_excess": max(pressure_tv - 1.0, 0.0),
    }


def _method_flux(method: NormalShockMethod, audit: dict[str, float]):
    def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
        value, diagnostics = method.flux_with_diagnostics(left, right, normal, gas)
        audit["m_max"] = max(audit["m_max"], float(np.max(diagnostics["m"])))
        if "acoustic_min_eigenvalue" in diagnostics:
            audit["acoustic_min_eigenvalue"] = min(
                audit["acoustic_min_eigenvalue"],
                float(np.min(diagnostics["acoustic_min_eigenvalue"])),
            )
        if "acoustic_norm" in diagnostics:
            audit["acoustic_norm_max"] = max(
                audit["acoustic_norm_max"],
                float(np.max(diagnostics["acoustic_norm"])),
            )
        return value

    return flux


def _entropy_production(state: np.ndarray, gas: IdealGas, method: NormalShockMethod) -> float:
    left = state[0, :-1]
    right = state[0, 1:]
    dissipation, _ = method.dissipation(left, right, np.array([1.0, 0.0]), gas)
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    production = 0.5 * np.einsum("...i,...ij,...j->...", entropy_jump, dissipation, entropy_jump)
    return float(np.sum(production))


def run_normal_shock_with_method(
    method: NormalShockMethod,
    mach: float,
    nx: int = 400,
    final_time: float = 0.1,
    cfl: float = 0.1,
    shock_position: float = 0.5,
    gas: IdealGas | None = None,
    time_integrator: str = "ssp_rk3",
    steps: int | None = None,
) -> NormalShockRun:
    """Run one fixed normal shock using an explicitly bound flux method."""

    gas = IdealGas() if gas is None else gas
    mesh = CartesianMesh(nx=nx, ny=1)
    upstream, downstream = normal_shock_states(mach, gas)
    x = mesh.xlim[0] + (np.arange(nx) + 0.5) * mesh.dx
    primitive = np.where((x < shock_position)[:, None], upstream, downstream)[None, ...]
    initial_state = primitive_to_conservative(primitive, gas)
    boundaries = BoundarySet(
        Boundary("inflow", upstream),
        Boundary("inflow", downstream),
        Boundary("periodic"),
        Boundary("periodic"),
    )
    audit = {
        "m_max": 0.0,
        "acoustic_min_eigenvalue": np.inf,
        "acoustic_norm_max": 0.0,
    }
    flux = _method_flux(method, audit)
    if time_integrator == "ssp_rk3":
        if steps is not None:
            raise ValueError("steps is only supported with time_integrator='backward_euler'")
        state, history = advance_ssp_rk3(
            initial_state, final_time, mesh, boundaries, flux, gas, cfl
        )
        dt = None
    elif time_integrator == "backward_euler":
        if steps is None:
            raise ValueError("steps is required with time_integrator='backward_euler'")

        def rhs(candidate: np.ndarray) -> np.ndarray:
            return finite_volume_rhs(candidate, mesh, boundaries, flux, gas)

        state, history = advance_backward_euler_jfnk(
            initial_state,
            final_time=final_time,
            steps=steps,
            rhs=rhs,
            gas=gas,
        )
        dt = final_time / steps
    else:
        raise ValueError("time_integrator must be 'ssp_rk3' or 'backward_euler'")
    final_primitive = conservative_to_primitive(state, gas)[0]
    metrics = profile_diagnostics(
        x,
        final_primitive[:, 0],
        final_primitive[:, 3],
        upstream=upstream,
        downstream=downstream,
        dx=mesh.dx,
    )
    residual = finite_volume_rhs(state, mesh, boundaries, flux, gas)
    metrics.update(
        {
            "entropy_production": _entropy_production(state, gas, method),
            "rho_min": float(np.min(state[..., 0])),
            "p_min": float(np.min(pressure(state, gas))),
            "transverse_velocity_max": float(np.max(np.abs(final_primitive[:, 2]))),
            "residual_l1": float(np.mean(np.abs(residual))),
            "m_max": audit["m_max"],
            "steps": float(len(history.times) - 1),
            "final_time": float(final_time),
        }
    )
    if np.isfinite(audit["acoustic_min_eigenvalue"]):
        metrics["acoustic_min_eigenvalue"] = audit["acoustic_min_eigenvalue"]
        metrics["acoustic_norm_max"] = audit["acoustic_norm_max"]
    if isinstance(history, ImplicitHistory):
        metrics.update(
            {
                "time_integrator": time_integrator,
                "dt": float(dt),
                "newton_iterations_total": float(sum(history.newton_iterations)),
                "gmres_inner_iterations_total": float(sum(history.gmres_iterations)),
                "scaled_nonlinear_residual_rms_max": float(
                    max(history.residual_norms, default=0.0)
                ),
                "newton_tolerance": DEFAULT_NEWTON_TOLERANCE,
                "newton_max_iterations": float(DEFAULT_NEWTON_MAXITER),
                "gmres_restart_cycle_limit": float(DEFAULT_GMRES_MAXITER),
            }
        )
    return NormalShockRun(
        mach=float(mach),
        variant=CrossModeVariant(name=method.name, q_aa=method.q_aa, q_at=method.q_at),
        mesh=mesh,
        upstream=upstream,
        downstream=downstream,
        state=state,
        history=history,
        metrics=metrics,
        time_integrator=time_integrator,
        dt=dt,
    )


def _steady_state_audit(state: np.ndarray, gas: IdealGas) -> StateAudit:
    """Return fail-closed finite, density, and pressure information."""

    candidate = np.asarray(state, dtype=float)
    finite = bool(np.all(np.isfinite(candidate)))
    density_min = (
        float(np.min(candidate[..., 0]))
        if candidate.shape[-1:] == (4,) and candidate.size
        else float("nan")
    )
    pressure_min = float("nan")
    if finite and density_min > 0.0:
        try:
            pressure_min = float(np.min(pressure(candidate, gas)))
        except ValueError:
            pressure_min = float("nan")
    physical = bool(
        finite
        and np.isfinite(density_min)
        and np.isfinite(pressure_min)
        and density_min > 0.0
        and pressure_min > 0.0
    )
    return StateAudit(
        finite=finite,
        physical=physical,
        density_min=density_min,
        pressure_min=pressure_min,
    )


def _final_entropy_psd_audit(
    state: np.ndarray, gas: IdealGas, method: NormalShockMethod
):
    """Audit signed interface entropy production and acoustic PSD margins."""

    left = state[0, :-1]
    right = state[0, 1:]
    dissipation, diagnostics = method.dissipation(
        left, right, np.array([1.0, 0.0]), gas
    )
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    production = 0.5 * np.einsum(
        "...i,...ij,...j->...", entropy_jump, dissipation, entropy_jump
    )
    entropy_scale = (
        0.5
        * np.sum(entropy_jump * entropy_jump, axis=-1)
        * np.linalg.norm(dissipation, ord=2, axis=(-2, -1))
    )
    eigenvalue = np.asarray(diagnostics["acoustic_min_eigenvalue"], dtype=float)
    acoustic_norm = np.asarray(diagnostics["acoustic_norm"], dtype=float)
    return entropy_psd_margins(
        entropy_production=production,
        entropy_scale=entropy_scale,
        psd_eigenvalue=eigenvalue,
        psd_norm=acoustic_norm,
        interface_indices=np.arange(left.shape[0]),
    )


def run_steady_normal_shock_with_method(
    method: NormalShockMethod,
    mach: float,
    *,
    nx: int,
    initial_cfl: float,
    ptc_controls: PtcControls = PtcControls(),
    jfnk_controls: JfnkControls = JfnkControls(),
) -> NormalShockRun:
    """Solve one frozen one-dimensional normal shock to audited steady state."""

    gas = IdealGas()
    mesh = CartesianMesh(nx=nx, ny=1)
    upstream, downstream = normal_shock_states(mach, gas)
    x = mesh.xlim[0] + (np.arange(nx) + 0.5) * mesh.dx
    primitive = np.where((x < 0.5)[:, None], upstream, downstream)[None, ...]
    initial_state = primitive_to_conservative(primitive, gas)
    boundaries = BoundarySet(
        Boundary("inflow", upstream),
        Boundary("inflow", downstream),
        Boundary("periodic"),
        Boundary("periodic"),
    )
    scales = normal_shock_reference_scales(
        upstream,
        downstream,
        nx=nx,
        x_min=mesh.xlim[0],
        x_max=mesh.xlim[1],
        gas=gas,
    )
    audit = {
        "m_max": 0.0,
        "acoustic_min_eigenvalue": np.inf,
        "acoustic_norm_max": 0.0,
    }
    flux = _method_flux(method, audit)

    def rhs(candidate: np.ndarray) -> np.ndarray:
        return finite_volume_rhs(candidate, mesh, boundaries, flux, gas)

    reference_audit = {
        "m_max": 0.0,
        "acoustic_min_eigenvalue": np.inf,
        "acoustic_norm_max": 0.0,
    }

    def saturated_reference_flux(left, right, normal, local_gas):
        value, diagnostics = unbounded_cross_mode_flux_with_diagnostics(
            left,
            right,
            normal,
            local_gas,
            q_aa=13.2,
            q_at=0.0,
        )
        reference_audit["m_max"] = max(
            reference_audit["m_max"], float(np.max(diagnostics["m"]))
        )
        return value

    def reference_rhs(candidate: np.ndarray) -> np.ndarray:
        return finite_volume_rhs(
            candidate, mesh, boundaries, saturated_reference_flux, gas
        )

    reference_residual = steady_residual_rms(
        initial_state,
        reference_rhs,
        scales.state_scale,
        scales.dimensionless_factor,
    )

    def spectral_radius(candidate: np.ndarray) -> float:
        physical = conservative_to_primitive(candidate, gas)
        return float(
            np.max(np.abs(physical[..., 1]) + sound_speed(candidate, gas))
        )

    def algebraic_solver(initial, residual, state_scale, attempt_context):
        return solve_scaled_jfnk(
            initial,
            residual,
            state_scale,
            gas,
            jfnk_controls,
            build_sparse_ilu_preconditioner,
            convergence_target=attempt_context.pseudo_be_target_rms,
        )

    state, history = solve_steady_ptc(
        initial_state,
        rhs=rhs,
        state_scale=scales.state_scale,
        dimensionless_factor=scales.dimensionless_factor,
        reference_residual=reference_residual,
        initial_cfl=initial_cfl,
        dx=mesh.dx,
        spectral_radius=spectral_radius,
        state_validator=lambda candidate: _steady_state_audit(candidate, gas),
        algebraic_solver=algebraic_solver,
        controls=ptc_controls,
    )
    final_primitive = conservative_to_primitive(state, gas)[0]
    metrics = dimensionless_shock_metrics(
        x,
        final_primitive[:, 0],
        final_primitive[:, 3],
        upstream=upstream,
        downstream=downstream,
        dx=mesh.dx,
    )
    interface_audit = _final_entropy_psd_audit(state, gas, method)
    metrics.update(
        {
            "r_abs": history.final_r_abs,
            "r_rel": history.final_r_rel,
            "r_run": history.final_r_run,
            "reference_residual": reference_residual,
            "rho_min": float(np.min(state[..., 0])),
            "p_min": float(np.min(pressure(state, gas))),
            "transverse_velocity_max": float(
                np.max(np.abs(final_primitive[:, 2]))
            ),
            "m_max": audit["m_max"],
            "acoustic_min_eigenvalue": audit["acoustic_min_eigenvalue"],
            "acoustic_norm_max": audit["acoustic_norm_max"],
            "minimum_scaled_entropy_margin": interface_audit.minimum_scaled_entropy_margin,
            "minimum_scaled_psd_margin": interface_audit.minimum_scaled_psd_margin,
            "entropy_interface_index": float(interface_audit.entropy_interface_index),
            "psd_interface_index": float(interface_audit.psd_interface_index),
            "entropy_psd_passed": float(interface_audit.passed),
            "accepted_ptc_steps": float(history.accepted_steps),
            "ptc_attempts": float(len(history.attempts)),
            "initial_cfl": float(initial_cfl),
            "time_integrator": "steady_ptc",
        }
    )
    return NormalShockRun(
        mach=float(mach),
        variant=CrossModeVariant(name=method.name, q_aa=method.q_aa, q_at=method.q_at),
        mesh=mesh,
        upstream=upstream,
        downstream=downstream,
        state=state,
        history=history,
        metrics=metrics,
        time_integrator="steady_ptc",
        dt=None,
    )


def run_normal_shock(
    *,
    mach: float,
    variant_name: str,
    nx: int = 400,
    final_time: float = 0.1,
    cfl: float = 0.1,
    shock_position: float = 0.5,
    gas: IdealGas | None = None,
    time_integrator: str = "ssp_rk3",
    steps: int | None = None,
) -> NormalShockRun:
    """Run one fixed normal shock using a named finite-domain ablation."""

    variant = load_cross_mode_variant(CONFIG_DIRECTORY / f"{variant_name}.yaml")
    method = NormalShockMethod(
        name=variant.name,
        q_aa=variant.q_aa,
        q_at=variant.q_at,
        flux_with_diagnostics=partial(
            proposed_cross_mode_flux_with_diagnostics,
            q_aa=variant.q_aa,
            q_at=variant.q_at,
        ),
        dissipation=partial(
            proposed_cross_mode_dissipation,
            q_aa=variant.q_aa,
            q_at=variant.q_at,
        ),
    )
    return run_normal_shock_with_method(
        method,
        mach,
        nx=nx,
        final_time=final_time,
        cfl=cfl,
        shock_position=shock_position,
        gas=gas,
        time_integrator=time_integrator,
        steps=steps,
    )


def run_normal_shock_suite(
    *,
    mach_values: tuple[float, ...] = (3.0, 10.0),
    variant_names: tuple[str, ...] = ("original", "reduced_qaa", "at_only", "proposed"),
    nx: int = 400,
    final_time: float = 0.1,
    cfl: float = 0.1,
) -> list[NormalShockSuiteEntry]:
    """Run every requested ablation and retain fail-closed outcomes."""

    entries: list[NormalShockSuiteEntry] = []
    for mach in mach_values:
        for variant_name in variant_names:
            try:
                result = run_normal_shock(
                    mach=mach,
                    variant_name=variant_name,
                    nx=nx,
                    final_time=final_time,
                    cfl=cfl,
                )
            except Exception as error:  # experiment failures belong in the result table
                entries.append(
                    NormalShockSuiteEntry(
                        mach=float(mach),
                        variant_name=variant_name,
                        status="failed",
                        result=None,
                        error=f"{type(error).__name__}: {error}",
                    )
                )
            else:
                entries.append(
                    NormalShockSuiteEntry(
                        mach=float(mach),
                        variant_name=variant_name,
                        status="completed",
                        result=result,
                        error="",
                    )
                )
    return entries


def _mach_label(mach: float) -> str:
    return f"{mach:g}".replace(".", "p")


def _summary_rows(entries: list[NormalShockSuiteEntry]) -> list[dict[str, str | float]]:
    rows: list[dict[str, str | float]] = []
    for entry in entries:
        variant = (
            entry.result.variant
            if entry.result is not None
            else load_cross_mode_variant(CONFIG_DIRECTORY / f"{entry.variant_name}.yaml")
        )
        row: dict[str, str | float] = {
            "mach": entry.mach,
            "variant": entry.variant_name,
            "q_aa": variant.q_aa,
            "q_at": variant.q_at,
            "status": entry.status,
            "error": entry.error,
        }
        if entry.result is not None:
            row.update(entry.result.metrics)
        rows.append(row)
    return rows


def _export_profiles(entries: list[NormalShockSuiteEntry], output_directory: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: list[Path] = []
    mach_values = sorted({entry.mach for entry in entries if entry.result is not None})
    for mach in mach_values:
        completed = [entry.result for entry in entries if entry.mach == mach and entry.result is not None]
        if not completed:
            continue
        first = completed[0]
        assert first is not None
        x = first.mesh.xlim[0] + (np.arange(first.mesh.nx) + 0.5) * first.mesh.dx
        columns: dict[str, np.ndarray] = {"x": x}
        figure, axes = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True, constrained_layout=True)
        for result in completed:
            assert result is not None
            primitive = conservative_to_primitive(result.state, IdealGas())[0]
            columns[f"{result.variant.name}_rho"] = primitive[:, 0]
            columns[f"{result.variant.name}_u"] = primitive[:, 1]
            columns[f"{result.variant.name}_v"] = primitive[:, 2]
            columns[f"{result.variant.name}_p"] = primitive[:, 3]
            axes[0].plot(x, primitive[:, 0], label=result.variant.name, linewidth=1.6)
            axes[1].plot(x, primitive[:, 3], label=result.variant.name, linewidth=1.6)
        axes[0].set_ylabel("Density")
        axes[1].set_ylabel("Pressure")
        axes[1].set_xlabel("x")
        axes[0].set_title(f"Stationary normal shock, Mach {mach:g}")
        for axis in axes:
            axis.grid(alpha=0.25)
            axis.set_xlim(0.44, 0.56)
        axes[0].legend(ncol=2, fontsize=8)
        profile_path = output_directory / f"normal_shock_M{_mach_label(mach)}_profiles.csv"
        with profile_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns.keys())
            writer.writerows(zip(*columns.values()))
        figure_path = output_directory / f"normal_shock_M{_mach_label(mach)}_profiles.png"
        figure.savefig(figure_path, dpi=200)
        plt.close(figure)
        paths.extend((profile_path, figure_path))
    return paths


def export_normal_shock_suite(
    entries: list[NormalShockSuiteEntry], output_directory: str | Path
) -> list[Path]:
    """Write the result table, profile data, plot and an audit manifest."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    rows = _summary_rows(entries)
    metric_fields = sorted({key for row in rows for key in row} - {"mach", "variant", "q_aa", "q_at", "status", "error"})
    fieldnames = ["mach", "variant", "q_aa", "q_at", "status", "error", *metric_fields]
    summary_path = output_directory / "normal_shock_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "case": "one-dimensional stationary ideal-gas normal shock",
        "discretization": "cell-centered first-order finite volume with SSP-RK3",
        "shock_width_definition": "density 10%-90% threshold distance with linear interpolation",
        "tv_definition": "sum(abs(diff(pressure))) divided by the exact pressure jump",
        "entropy_production_definition": "sum of 0.5*dw^T*D*dw over final interior interfaces",
        "domain_policy": "fail closed when the flux reports m > M_star",
        "entries": rows,
    }
    manifest_path = output_directory / "normal_shock_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    profile_paths = _export_profiles(entries, output_directory)
    return [summary_path, manifest_path, *profile_paths]
