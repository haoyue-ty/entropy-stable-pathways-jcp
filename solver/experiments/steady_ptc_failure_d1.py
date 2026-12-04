"""Isolated diagnostics for the frozen steady-PTC qualification failure.

This module never writes into a Frozen Protocol v1.0 result directory and
does not participate in feasibility, selection, or any production rerun.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import IdealGas
from solver.core.finite_volume import finite_volume_rhs
from solver.core.implicit_integrator import build_sparse_ilu_preconditioner
from solver.core.jfnk import JfnkControls, JfnkFailure, solve_scaled_jfnk
from solver.core.mesh import CartesianMesh
from solver.core.steady_ptc import PtcFailure, steady_residual_rms
from solver.diagnostics.steady_normal_shock import normal_shock_reference_scales
from solver.experiments.unbounded_variants import make_unbounded_method
from solver.core.euler import primitive_to_conservative


SATURATED_IDENTITIES = tuple(
    (mach, cfl) for mach in (3.0, 10.0) for cfl in (0.05, 0.1)
)


def select_saturated_references(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return exactly the four frozen saturated Mach/startup identities."""

    selected = [
        dict(row)
        for row in rows
        if float(row.get("ratio", float("nan"))) == 1.0
        and float(row.get("q_aa", float("nan"))) == 13.2
        and float(row.get("q_at", float("nan"))) == 0.0
        and (float(row.get("mach", float("nan"))), float(row.get("initial_cfl", float("nan"))))
        in SATURATED_IDENTITIES
    ]
    selected.sort(key=lambda item: (float(item["mach"]), float(item["initial_cfl"])))
    identities = [(float(item["mach"]), float(item["initial_cfl"])) for item in selected]
    if identities != list(SATURATED_IDENTITIES):
        raise ValueError(f"expected exactly four saturated references, got {identities}")
    return selected


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(_json_value(payload), stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def production_input_hashes(production_directory: Path) -> dict[str, str]:
    """Hash every D1 input that must remain immutable."""

    names = ("decision.json", "startup_rows.json", "startup_rows.csv", "ptc_audits.json")
    return {name: _sha256(production_directory / name) for name in names}


def load_audits(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, list):
        raise ValueError(f"{path} must contain a JSON list")
    return [dict(item) for item in payload]


def _log_slope(values: np.ndarray) -> float | None:
    """Return the least-squares slope of log(residual) per accepted step."""

    finite_positive = np.isfinite(values) & (values > 0.0)
    if values.size < 2 or not np.all(finite_positive):
        return None
    return float(np.polyfit(np.arange(values.size, dtype=float), np.log(values), 1)[0])


def summarize_trajectory(
    attempts: Sequence[Mapping[str, Any]], *, dimensionless_factor: float
) -> dict[str, Any]:
    """Extract accepted-step observables from an immutable PTC audit history.

    The audit does not retain each state.  ``scaled_state_update_proxy`` is
    consequently derived from the accepted pseudo-BE equation,
    ``||Delta U/S|| ~= dtau * r_abs / (L_ref/a_ref)``; its report label
    deliberately preserves that qualification.
    """

    factor = float(dimensionless_factor)
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError("dimensionless_factor must be finite and positive")
    accepted = [dict(record) for record in attempts if bool(record.get("accepted", False))]
    r_abs = np.asarray([record["r_abs_out"] for record in accepted], dtype=float)
    dtau = np.asarray([record["dtau"] for record in accepted], dtype=float)
    cfl = np.asarray([record["cfl"] for record in accepted], dtype=float)
    lambda_max = np.asarray([record["lambda_max"] for record in accepted], dtype=float)
    newton = np.asarray(
        [record.get("algebraic_audit", {}).get("newton_iterations", np.nan) for record in accepted],
        dtype=float,
    )
    gmres = np.asarray(
        [record.get("algebraic_audit", {}).get("gmres_inner_iterations", np.nan) for record in accepted],
        dtype=float,
    )
    dimensionless_dtau = dtau / factor
    slopes = {
        str(window): _log_slope(r_abs[-window:])
        for window in (100, 500, 1000)
        if r_abs.size >= min(2, window)
    }
    slopes["all"] = _log_slope(r_abs)
    return {
        "accepted_steps": int(len(accepted)),
        "accepted_step_index": np.asarray(
            [record.get("accepted_step_index", index) for index, record in enumerate(accepted)],
            dtype=int,
        ),
        "r_abs": r_abs,
        "cfl": cfl,
        "dtau": dtau,
        "lambda_max": lambda_max,
        "dimensionless_dtau": dimensionless_dtau,
        "cumulative_dimensionless_pseudotime": float(np.sum(dimensionless_dtau)),
        "scaled_state_update_proxy": dtau * r_abs / factor,
        "newton_iterations": newton,
        "gmres_inner_iterations": gmres,
        "log_slope_per_step": slopes,
    }


def residual_decomposition(
    scaled_residual: np.ndarray, *, shock_cells: tuple[int, int]
) -> dict[str, Any]:
    """Partition a 1-D scaled residual into boundary, shock, and interior sets."""

    array = np.asarray(scaled_residual, dtype=float)
    if array.ndim != 3 or array.shape[0] != 1 or array.shape[-1] != 4:
        raise ValueError("scaled_residual must have shape (1, nx, 4)")
    if not np.all(np.isfinite(array)):
        raise ValueError("scaled_residual must be finite")
    nx = array.shape[1]
    shock = tuple(sorted({int(index) for index in shock_cells}))
    if len(shock) != 2 or shock[0] < 1 or shock[-1] > nx - 2:
        raise ValueError("shock cells must be two interior, distinct cell indices")
    partition = {
        "lower_boundary": [0],
        "shock": list(shock),
        "constant_region": [index for index in range(1, nx - 1) if index not in shock],
        "upper_boundary": [nx - 1],
    }
    total_entries = array.size
    regions: dict[str, dict[str, Any]] = {}
    for name, indices in partition.items():
        values = array[0, indices, :] if indices else np.empty((0, 4))
        regions[name] = {
            "cell_indices": indices,
            "global_rms_contribution": float(np.linalg.norm(values.ravel()) / np.sqrt(total_entries)),
            "component_global_rms_contribution": [
                float(np.linalg.norm(values[:, component]) / np.sqrt(total_entries))
                for component in range(4)
            ],
            "linf": float(np.max(np.abs(values))) if values.size else 0.0,
        }
    return {
        "global_rms": float(np.linalg.norm(array.ravel()) / np.sqrt(total_entries)),
        "component_global_rms": [
            float(np.linalg.norm(array[..., component].ravel()) / np.sqrt(total_entries))
            for component in range(4)
        ],
        "cell_partition": partition,
        "regions": regions,
    }


def direct_root_diagnostic(
    endpoint: np.ndarray,
    *,
    residual: Callable[[np.ndarray], np.ndarray],
    state_scale: np.ndarray,
    controls: JfnkControls = JfnkControls(),
) -> dict[str, Any]:
    """Attempt a local JFNK solve of a diagnostic steady residual from endpoint."""

    initial = np.asarray(endpoint, dtype=float).copy()
    scale = np.asarray(state_scale, dtype=float)
    initial_scaled = np.asarray(residual(initial), dtype=float) / scale
    residual_before = float(np.linalg.norm(initial_scaled.ravel()) / np.sqrt(initial.size))
    try:
        state, audit = solve_scaled_jfnk(
            initial,
            residual,
            scale,
            IdealGas(),
            controls,
            build_sparse_ilu_preconditioner,
        )
        return {
            "converged": bool(audit.converged),
            "failure_code": None,
            "residual_before": residual_before,
            "residual_after": float(audit.final_residual),
            "state": state,
            "audit": audit,
        }
    except JfnkFailure as error:
        return {
            "converged": False,
            "failure_code": error.code,
            "residual_before": residual_before,
            "residual_after": float(error.audit.final_residual),
            "state": initial,
            "audit": error.audit,
            "context": error.context,
        }


def build_steady_setup(*, mach: float, nx: int) -> dict[str, Any]:
    """Rebuild the frozen saturated normal-shock spatial operator for D1."""

    gas = IdealGas()
    mesh = CartesianMesh(nx=nx, ny=1)
    upstream, downstream = normal_shock_states(mach, gas)
    boundaries = BoundarySet(
        Boundary("inflow", upstream),
        Boundary("inflow", downstream),
        Boundary("periodic"),
        Boundary("periodic"),
    )
    method = make_unbounded_method("d1_saturated", q_aa=13.2, q_at=0.0)

    def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, local_gas: IdealGas) -> np.ndarray:
        value, _ = method.flux_with_diagnostics(left, right, normal, local_gas)
        return value

    def rhs(state: np.ndarray) -> np.ndarray:
        return finite_volume_rhs(state, mesh, boundaries, flux, gas)

    scales = normal_shock_reference_scales(
        upstream,
        downstream,
        nx=nx,
        x_min=mesh.xlim[0],
        x_max=mesh.xlim[1],
        gas=gas,
    )
    jump_face = nx // 2
    return {
        "mach": float(mach),
        "nx": int(nx),
        "gas": gas,
        "mesh": mesh,
        "upstream": upstream,
        "downstream": downstream,
        "rhs": rhs,
        "state_scale": scales.state_scale,
        "dimensionless_factor": scales.dimensionless_factor,
        "shock_cells": (jump_face - 1, jump_face),
    }


def piecewise_rankine_hugoniot_state(setup: Mapping[str, Any]) -> np.ndarray:
    """Return the exact cell-centred upstream/downstream RH initial state."""

    mesh = setup["mesh"]
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    primitive = np.where(
        (x < 0.5)[:, None], setup["upstream"], setup["downstream"]
    )[None, ...]
    return primitive_to_conservative(primitive, setup["gas"])


def scaled_spatial_residual(state: np.ndarray, setup: Mapping[str, Any]) -> np.ndarray:
    """Return exactly the componentwise quantity whose RMS is ``r_abs``."""

    rhs = np.asarray(setup["rhs"](np.asarray(state, dtype=float)), dtype=float)
    return float(setup["dimensionless_factor"]) * rhs / np.asarray(
        setup["state_scale"], dtype=float
    )


def reconstruct_production_endpoint(*, mach: float, initial_cfl: float) -> dict[str, Any]:
    """Replay one frozen reference solely to recover its unexported endpoint."""

    from solver.cases.normal_shock import run_steady_normal_shock_with_method

    method = make_unbounded_method("d1_saturated", q_aa=13.2, q_at=0.0)
    try:
        run_steady_normal_shock_with_method(
            method, mach, nx=200, initial_cfl=initial_cfl
        )
    except PtcFailure as error:
        if error.code != "steady_step_limit":
            raise
        return {
            "state": error.state,
            "history": error.history,
            "terminal_code": error.code,
        }
    raise RuntimeError("D1 expected the immutable production reference to hit steady_step_limit")


def _plot_trajectory(summary: Mapping[str, Any], *, title: str, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    step = np.asarray(summary["accepted_step_index"], dtype=int) + 1
    figure, axes = plt.subplots(3, 2, figsize=(11.0, 8.0), constrained_layout=True)
    axes[0, 0].semilogy(step, summary["r_abs"], linewidth=1.1)
    axes[0, 0].set(ylabel=r"$r_{abs}$", title=title)
    axes[0, 1].plot(step, summary["cfl"], linewidth=1.1)
    axes[0, 1].set(ylabel="CFL")
    axes[1, 0].semilogy(step, summary["dtau"], linewidth=1.1)
    axes[1, 0].set(ylabel=r"$\Delta\tau$")
    axes[1, 1].plot(step, summary["lambda_max"], linewidth=1.1)
    axes[1, 1].set(ylabel=r"$\lambda_{max}$")
    axes[2, 0].semilogy(step, np.maximum(summary["scaled_state_update_proxy"], np.finfo(float).tiny), linewidth=1.1)
    axes[2, 0].set(xlabel="accepted PTC step", ylabel="scaled update proxy")
    axes[2, 1].plot(step, summary["newton_iterations"], label="Newton", linewidth=1.0)
    axes[2, 1].plot(step, summary["gmres_inner_iterations"], label="GMRES inner", linewidth=1.0)
    axes[2, 1].set(xlabel="accepted PTC step", ylabel="iterations")
    axes[2, 1].legend(fontsize=8)
    for axis in axes.ravel():
        axis.grid(alpha=0.25)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _endpoint_decomposition(state: np.ndarray, setup: Mapping[str, Any]) -> dict[str, Any]:
    scaled = scaled_spatial_residual(state, setup)
    result = residual_decomposition(scaled, shock_cells=setup["shock_cells"])
    result["scaled_residual_by_cell_component"] = scaled[0].tolist()
    return result


def _metric_definition_audit() -> dict[str, Any]:
    return {
        "r_abs_formula": "|| (L_ref/a_ref) R(U) / S_U ||_2 / sqrt(4*nx)",
        "spatial_rhs_formula": "R_i=-(F_(i+1/2)-F_(i-1/2))/dx",
        "contains_inverse_dx": True,
        "length_reference": 1.0,
        "state_scale_mesh_dependent": False,
        "dimensionless_factor_mesh_dependent": False,
        "nx40_dx": 1.0 / 40.0,
        "nx200_dx": 1.0 / 200.0,
        "localized_residual_scaling_note": (
            "For O(1) shock cells with unscaled local R=O(1/dx), global RMS "
            "scales as O(sqrt(nx)); direct nx=40/nx=200 r_abs comparison is "
            "therefore not mesh-neutral until the spatial residual is near zero."
        ),
    }


def run_d1(*, production_directory: Path, pilot_directory: Path, output_directory: Path) -> dict[str, Any]:
    """Run all D1 diagnostics without mutating frozen v1.0 inputs."""

    before_hashes = production_input_hashes(production_directory)
    production = select_saturated_references(load_audits(production_directory / "ptc_audits.json"))
    pilot = select_saturated_references(load_audits(pilot_directory / "ptc_audits.json"))
    output_directory.mkdir(parents=True, exist_ok=True)
    trajectory: dict[str, Any] = {}
    for label, rows, nx in (("pilot_n40", pilot, 40), ("production_n200", production, 200)):
        for row in rows:
            mach = float(row["mach"])
            cfl = float(row["initial_cfl"])
            setup = build_steady_setup(mach=mach, nx=nx)
            summary = summarize_trajectory(
                row["history"]["attempts"],
                dimensionless_factor=float(setup["dimensionless_factor"]),
            )
            key = f"{label}_mach{mach:g}_cfl{cfl:g}".replace(".", "p")
            trajectory[key] = summary
            _plot_trajectory(summary, title=key, output=output_directory / f"{key}.png")

    endpoint_rows: dict[str, Any] = {}
    for row in production:
        mach = float(row["mach"])
        cfl = float(row["initial_cfl"])
        key = f"mach{mach:g}_cfl{cfl:g}".replace(".", "p")
        replay = reconstruct_production_endpoint(mach=mach, initial_cfl=cfl)
        setup = build_steady_setup(mach=mach, nx=200)
        endpoint = np.asarray(replay["state"], dtype=float)
        replay_r_abs = steady_residual_rms(
            endpoint,
            setup["rhs"],
            setup["state_scale"],
            setup["dimensionless_factor"],
        )
        audited_r_abs = float(row["history"]["final_r_abs"])
        direct = direct_root_diagnostic(
            endpoint,
            residual=lambda state, setup=setup: float(setup["dimensionless_factor"]) * setup["rhs"](state),
            state_scale=setup["state_scale"],
        )
        direct_after = steady_residual_rms(
            direct["state"],
            setup["rhs"],
            setup["state_scale"],
            setup["dimensionless_factor"],
        )
        endpoint_rows[key] = {
            "mach": mach,
            "initial_cfl": cfl,
            "replay_terminal_code": replay["terminal_code"],
            "replay_accepted_steps": replay["history"].accepted_steps,
            "audited_r_abs": audited_r_abs,
            "replayed_r_abs": replay_r_abs,
            "replay_r_abs_relative_difference": abs(replay_r_abs - audited_r_abs) / max(abs(audited_r_abs), np.finfo(float).tiny),
            "endpoint_residual_decomposition": _endpoint_decomposition(endpoint, setup),
            "rankine_hugoniot_residual_decomposition": _endpoint_decomposition(piecewise_rankine_hugoniot_state(setup), setup),
            "direct_root": {**direct, "spatial_r_abs_after": direct_after},
        }
    after_hashes = production_input_hashes(production_directory)
    result = {
        "audit": "Solver Qualification Failure Root-Cause Audit D1",
        "input_hashes_before": before_hashes,
        "input_hashes_after": after_hashes,
        "production_inputs_unchanged": before_hashes == after_hashes,
        "metric_definition_audit": _metric_definition_audit(),
        "trajectory_summary": trajectory,
        "endpoint_diagnostics": endpoint_rows,
    }
    _write_json(output_directory / "d1_diagnostics.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, default=Path("results/normal_shock/steady_ptc_qaa/production_n200"))
    parser.add_argument("--pilot", type=Path, default=Path("results/normal_shock/steady_ptc_qaa/pilot_n40"))
    parser.add_argument("--output", type=Path, default=Path("results/normal_shock/steady_ptc_qaa/diagnostics_d1"))
    args = parser.parse_args(argv)
    run_d1(production_directory=args.production, pilot_directory=args.pilot, output_directory=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
