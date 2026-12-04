"""Read-only forensic audit of the first explicit SSP-RK3 startup candidate.

The module deliberately evaluates candidate arrays only.  It never accepts a
step, retries a CFL, or calls the production time-integration/screening path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.euler import IdealGas, primitive_to_conservative, sound_speed
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.experiments.unbounded_variants import make_unbounded_method


CASES = ((3.0, 0.1), (3.0, 0.05), (10.0, 0.1), (10.0, 0.05))
OUTPUT_DIRECTORY = Path(
    "results/normal_shock/fast_physics_ssprk3/diagnostics_d3"
)
CONSERVATIVE_COMPONENTS = ("rho", "rho_u", "rho_v", "rho_E")
PRIMITIVE_COMPONENTS = ("rho", "u", "v", "p")


def _json_scalar(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def _named_components(values: np.ndarray, names: tuple[str, ...]) -> dict[str, float | None]:
    return {name: _json_scalar(value) for name, value in zip(names, values, strict=True)}


def _safe_primitive(values: np.ndarray, gas: IdealGas) -> dict[str, float | None]:
    """Serialize a conservative cell without calling conversion on invalid data."""

    rho, rho_u, rho_v, rho_e = (float(value) for value in values)
    result: dict[str, float | None] = {"rho": _json_scalar(rho), "u": None, "v": None, "p": None}
    if not all(np.isfinite(value) for value in (rho, rho_u, rho_v, rho_e)) or rho == 0.0:
        return result
    u, v = rho_u / rho, rho_v / rho
    pressure = (gas.gamma - 1.0) * (rho_e - 0.5 * (rho_u * rho_u + rho_v * rho_v) / rho)
    result["u"] = _json_scalar(u)
    result["v"] = _json_scalar(v)
    result["p"] = _json_scalar(pressure)
    return result


def _pressure_array(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    rho, rho_u, rho_v, rho_e = np.moveaxis(np.asarray(state, dtype=float), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return (gas.gamma - 1.0) * (rho_e - 0.5 * (rho_u * rho_u + rho_v * rho_v) / rho)


def _physical_mask(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    state = np.asarray(state, dtype=float)
    density = state[..., 0]
    pressure = _pressure_array(state, gas)
    return (
        np.all(np.isfinite(state), axis=-1)
        & np.isfinite(density)
        & np.isfinite(pressure)
        & (density > 0.0)
        & (pressure > 0.0)
    )


def _bound_flux(method: Any):
    """Adapt the method's existing diagnostics-bearing flux binding to FV."""

    def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
        value, _diagnostics = method.flux_with_diagnostics(left, right, normal, gas)
        return value

    return flux


def _x_interface_fluxes(
    state: np.ndarray,
    boundaries: BoundarySet,
    flux: Any,
    gas: IdealGas,
) -> np.ndarray:
    ghosted = with_ghost_cells(state, boundaries, gas)
    return flux(ghosted[1:-1, :-1], ghosted[1:-1, 1:], np.array([1.0, 0.0]), gas)


def _failure_modes(state: np.ndarray, gas: IdealGas) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    density = state[..., 0]
    pressure = _pressure_array(state, gas)
    density_invalid = ~np.isfinite(density) | (density <= 0.0)
    pressure_invalid = ~np.isfinite(pressure) | (pressure <= 0.0)
    return density_invalid | pressure_invalid, density_invalid, pressure_invalid


def _mode_names(
    density: float, pressure: float,
) -> list[str]:
    modes: list[str] = []
    if not np.isfinite(density):
        modes.append("density_nonfinite")
    elif density <= 0.0:
        modes.append("density_nonpositive")
    if not np.isfinite(pressure):
        modes.append("pressure_nonfinite")
    elif pressure <= 0.0:
        modes.append("pressure_nonpositive")
    return modes


def _first_invalid(candidate: np.ndarray, gas: IdealGas) -> tuple[int, int] | None:
    invalid, _density_invalid, _pressure_invalid = _failure_modes(candidate, gas)
    locations = np.argwhere(invalid)
    if locations.size == 0:
        return None
    y, x = locations[0]
    return int(y), int(x)


def initial_positivity_bound(
    state: np.ndarray,
    rhs: np.ndarray,
    gas: IdealGas,
    lambda_max: float,
    dx: float,
) -> dict[str, float | int | str]:
    """Find the initial-ray physical-state supremum without scanning CFL values."""

    state = np.asarray(state, dtype=float)
    rhs = np.asarray(rhs, dtype=float)
    density = state[..., 0]
    density_rhs = rhs[..., 0]
    negative_density_slope = density_rhs < 0.0
    if np.any(negative_density_slope):
        density_upper = float(np.min(-density[negative_density_slope] / density_rhs[negative_density_slope]))
    else:
        density_upper = float("inf")
    if not np.isfinite(density_upper) or density_upper <= 0.0:
        raise ValueError("initial ray must have a finite positive density boundary")

    lower, upper = 0.0, density_upper
    for _ in range(80):
        midpoint = 0.5 * (lower + upper)
        if bool(np.all(_physical_mask(state + midpoint * rhs, gas))):
            lower = midpoint
        else:
            upper = midpoint

    boundary = state + upper * rhs
    location = _first_invalid(boundary, gas)
    if location is None:
        # The exact density endpoint can be rounded back to positive.  The
        # limiting component is still the analytic density upper bound.
        density_limit = np.argwhere(negative_density_slope & np.isclose(-density / density_rhs, density_upper))[0]
        location = int(density_limit[0]), int(density_limit[1])
    y, x = location
    pressure = float(_pressure_array(boundary, gas)[y, x])
    modes = _mode_names(float(boundary[y, x, 0]), pressure)
    if not modes:
        candidate = state + density_upper * rhs
        pressure = float(_pressure_array(candidate, gas)[y, x])
        modes = _mode_names(float(candidate[y, x, 0]), pressure) or ["density_nonpositive"]
    alpha = float(lower)
    return {
        "alpha_max_estimate": alpha,
        "equivalent_cfl": float(alpha * lambda_max / dx),
        "density_alpha_upper_bound": density_upper,
        "limiting_cell_y": y,
        "limiting_cell_index": x,
        "limiting_mode": modes[0],
        "method_label": "initial_ray_bisection_not_cfl_scan",
    }


def _candidate_record(
    before: np.ndarray,
    candidate: np.ndarray,
    stage: int,
    residual: np.ndarray,
    x_flux: np.ndarray,
    lambda_values: np.ndarray,
    x_centers: np.ndarray,
    gas: IdealGas,
) -> dict[str, object]:
    location = _first_invalid(candidate, gas)
    if location is None:
        raise ValueError("candidate record requires an invalid candidate")
    y, x = location
    candidate_pressure = float(_pressure_array(candidate, gas)[y, x])
    before_pressure = float(_pressure_array(before, gas)[y, x])
    indices = [index for index in (x - 1, x, x + 1) if 0 <= index < before.shape[1]]
    local_residual = [
        {
            "cell_index": index,
            "x": float(x_centers[index]),
            "conservative": _named_components(residual[y, index], CONSERVATIVE_COMPONENTS),
        }
        for index in indices
    ]
    local_lambdas = [
        {"cell_index": index, "x": float(x_centers[index]), "lambda": float(lambda_values[y, index])}
        for index in indices
    ]
    failure = {
        "cell_index": x,
        "cell_index_y": y,
        "cell_index_yx": [y, x],
        "x": float(x_centers[x]),
        "failed_modes": _mode_names(float(candidate[y, x, 0]), candidate_pressure),
        "density": {
            "nonpositive": bool(np.isfinite(candidate[y, x, 0]) and candidate[y, x, 0] <= 0.0),
            "nonfinite": bool(not np.isfinite(candidate[y, x, 0])),
        },
        "pressure": {
            "nonpositive": bool(np.isfinite(candidate_pressure) and candidate_pressure <= 0.0),
            "nonfinite": bool(not np.isfinite(candidate_pressure)),
        },
    }
    return {
        "first_failing_stage": stage,
        "failure": failure,
        "before_state": {
            "conservative": _named_components(before[y, x], CONSERVATIVE_COMPONENTS),
            "primitive": _safe_primitive(before[y, x], gas),
            "pressure": _json_scalar(before_pressure),
        },
        "after_candidate_state": {
            "conservative": _named_components(candidate[y, x], CONSERVATIVE_COMPONENTS),
            "primitive": _safe_primitive(candidate[y, x], gas),
            "pressure": _json_scalar(candidate_pressure),
        },
        "local_residual": local_residual,
        "interfaces": {
            "left_flux": {
                "interface": f"F[{x - 0.5:g}]",
                "conservative": _named_components(x_flux[y, x], CONSERVATIVE_COMPONENTS),
            },
            "right_flux": {
                "interface": f"F[{x + 0.5:g}]",
                "conservative": _named_components(x_flux[y, x + 1], CONSERVATIVE_COMPONENTS),
            },
        },
        "local_wave_speeds": local_lambdas,
    }


def audit_startup_case(mach: float, cfl: float) -> dict[str, object]:
    """Audit only the first nonphysical SSP-RK3 candidate for one fixed case."""

    if (float(mach), float(cfl)) not in CASES:
        raise ValueError("cases are restricted to (M,CFL)=(3,0.1),(3,0.05),(10,0.1),(10,0.05)")
    gas = IdealGas()
    mesh = CartesianMesh(nx=200, ny=1)
    upstream, downstream = normal_shock_states(mach, gas)
    x_centers = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    primitive = np.where((x_centers < 0.5)[:, None], upstream, downstream)[None, ...]
    initial_state = primitive_to_conservative(primitive, gas)
    boundaries = BoundarySet(
        Boundary("inflow", upstream),
        Boundary("inflow", downstream),
        Boundary("periodic"),
        Boundary("periodic"),
    )
    method = make_unbounded_method("d3_saturated_qaa_13p2", q_aa=13.2, q_at=0.0)
    flux = _bound_flux(method)

    primitive_initial = np.stack(
        [
            initial_state[..., 0],
            initial_state[..., 1] / initial_state[..., 0],
            initial_state[..., 2] / initial_state[..., 0],
            _pressure_array(initial_state, gas),
        ],
        axis=-1,
    )
    lambda_values = np.abs(primitive_initial[..., 1]) + sound_speed(initial_state, gas)
    global_flat_index = int(np.argmax(lambda_values))
    global_y, global_x = (int(value) for value in np.unravel_index(global_flat_index, lambda_values.shape))
    lambda_max = float(lambda_values[global_y, global_x])
    actual_dt = float(cfl * mesh.dx / lambda_max)

    initial_residual = finite_volume_rhs(initial_state, mesh, boundaries, flux, gas)
    positivity_bound = initial_positivity_bound(
        initial_state, initial_residual, gas, lambda_max=lambda_max, dx=mesh.dx
    )

    stage_state = initial_state
    stage_residual = initial_residual
    for stage in (1, 2, 3):
        if stage == 1:
            candidate = initial_state + actual_dt * stage_residual
        elif stage == 2:
            candidate = 0.75 * initial_state + 0.25 * (stage_state + actual_dt * stage_residual)
        else:
            candidate = (initial_state + 2.0 * (stage_state + actual_dt * stage_residual)) / 3.0
        if (location := _first_invalid(candidate, gas)) is not None:
            x_flux = _x_interface_fluxes(stage_state, boundaries, flux, gas)
            stage_lambda_values = (
                np.abs(stage_state[..., 1] / stage_state[..., 0])
                + sound_speed(stage_state, gas)
            )
            record = _candidate_record(
                stage_state, candidate, stage, stage_residual, x_flux,
                stage_lambda_values, x_centers, gas,
            )
            record.update(
                {
                    "mach": float(mach),
                    "cfl": float(cfl),
                    "nx": mesh.nx,
                    "q_aa": method.q_aa,
                    "q_at": method.q_at,
                    "accepted_steps": 0,
                    "actual_dt": actual_dt,
                    "global_lambda": {
                        "max": lambda_max,
                        "cell_index_y": global_y,
                        "cell_index": global_x,
                        "x": float(x_centers[global_x]),
                    },
                    "positivity_bound": positivity_bound,
                    "conservative_components": list(CONSERVATIVE_COMPONENTS),
                    "primitive_components": list(PRIMITIVE_COMPONENTS),
                    "read_only_policy": "candidate_arrays_only_no_accepted_state_updates",
                }
            )
            return record
        stage_state = candidate
        stage_residual = finite_volume_rhs(stage_state, mesh, boundaries, flux, gas)
    raise RuntimeError("no invalid SSP-RK3 startup candidate found for fixed D3 case")


def _markdown_summary(rows: list[dict[str, object]]) -> str:
    lines = [
        "# D3 explicit startup audit",
        "",
        "Read-only SSP-RK3 candidate audit; no candidate was accepted.",
        "",
        "| Mach | CFL | first failing stage | cell | x | dt | alpha max | equivalent CFL | mode |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        failure = row["failure"]
        bound = row["positivity_bound"]
        assert isinstance(failure, dict) and isinstance(bound, dict)
        modes = ", ".join(failure["failed_modes"])
        lines.append(
            "| {mach:g} | {cfl:g} | {stage} | {cell} | {x:.6f} | {dt:.6e} | {alpha:.6e} | {equivalent:.6g} | {mode} |".format(
                mach=float(row["mach"]), cfl=float(row["cfl"]), stage=int(row["first_failing_stage"]),
                cell=int(failure["cell_index"]), x=float(failure["x"]), dt=float(row["actual_dt"]),
                alpha=float(bound["alpha_max_estimate"]), equivalent=float(bound["equivalent_cfl"]), mode=modes,
            )
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run exactly the four fixed audits and write their two diagnostic artifacts."""

    if argv:
        raise ValueError("D3 audit accepts no arguments; its cases are fixed")
    rows = [audit_startup_case(mach, cfl) for mach, cfl in CASES]
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIRECTORY / "d3_explicit_startup_audit.json"
    markdown_path = OUTPUT_DIRECTORY / "d3_explicit_startup_audit.md"
    json_path.write_text(json.dumps({"cases": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(_markdown_summary(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
