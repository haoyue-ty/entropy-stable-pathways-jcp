"""Frozen A/B/D runner support for the historical Gresho causal experiment."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
import csv
from dataclasses import dataclass
import json
from math import pi
from pathlib import Path
from typing import Any

import numpy as np

from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.finite_volume import finite_volume_rhs
from solver.core.implicit_integrator import ImplicitStepFailure, advance_backward_euler_jfnk
from solver.core.mesh import CartesianMesh
from solver.diagnostics.gresho_causal import (
    activation_metrics,
    gresho_initial_state,
    validate_variant_lock,
)
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_flux_with_diagnostics


_LAUNCH_MATRIX = {
    "A_original": (13.2, 0.0),
    "B_reduced_qaa": (3.96, 0.0),
    "D_reduced_qaa_low_qat": (3.96, 0.396),
}

PRODUCTION_GRID = 128
PRODUCTION_MACH = 1.0e-3
PRODUCTION_FINAL_TIME = 0.4 * pi
PRODUCTION_STEPS = 161


@dataclass(frozen=True)
class SmallRunOverride:
    """Small-run override available only to direct Python test callers."""

    n: int
    mach: float
    final_time: float
    steps: int
    checkpoints: tuple[int, ...]

    def __post_init__(self) -> None:
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 2:
            raise ValueError("testing n must be an integer of at least two")
        if not np.isfinite(self.mach) or self.mach <= 0.0:
            raise ValueError("testing Mach must be finite and positive")
        if not np.isfinite(self.final_time) or self.final_time <= 0.0:
            raise ValueError("testing final_time must be finite and positive")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps <= 0:
            raise ValueError("testing steps must be a positive integer")
        if self.checkpoints != tuple(sorted(set(self.checkpoints))):
            raise ValueError("testing checkpoints must be unique and ordered")
        if not self.checkpoints or self.checkpoints[0] != 0 or self.checkpoints[-1] != self.steps:
            raise ValueError("testing checkpoints must span step zero through the final step")


def launch_matrix() -> dict[str, tuple[float, float]]:
    """Return a copy of the immutable ordered A/B/D coefficient matrix."""

    return dict(_LAUNCH_MATRIX)


def checkpoint_steps(steps: int = 161) -> list[int]:
    """Return the historical common checkpoints, rejecting another protocol."""

    if steps != 161:
        raise ValueError("the production Gresho protocol requires exactly 161 steps")
    return [0, 40, 80, 121, 161]


def validate_launch(name: str, *, q_aa: float, q_at: float) -> None:
    """Reject any launch outside the immutable A/B/D matrix."""

    validate_variant_lock(name, q_aa, q_at)


def make_periodic_rhs(
    mesh: CartesianMesh,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    diagnostic_accumulator: MutableMapping[str, float] | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Bind the frozen periodic FV RHS and optionally accumulate interface Mach."""

    frozen_q_aa = float(q_aa)
    frozen_q_at = float(q_at)

    def flux(
        left: np.ndarray,
        right: np.ndarray,
        normal: np.ndarray,
        local_gas: IdealGas,
    ) -> np.ndarray:
        value, diagnostics = proposed_cross_mode_flux_with_diagnostics(
            left,
            right,
            normal,
            local_gas,
            q_aa=frozen_q_aa,
            q_at=frozen_q_at,
        )
        if diagnostic_accumulator is not None:
            local_max = float(np.max(np.asarray(diagnostics["m"])))
            diagnostic_accumulator["m_max"] = max(
                float(diagnostic_accumulator.get("m_max", float("-inf"))),
                local_max,
            )
        return value

    def rhs(state: np.ndarray) -> np.ndarray:
        return finite_volume_rhs(state, mesh, BoundarySet.periodic(), flux, gas)

    return rhs


def activation_audit(
    state: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
) -> dict[str, float]:
    """Reduce raw activation evidence across both periodic face orientations."""

    x_metrics = activation_metrics(
        state,
        np.roll(state, -1, axis=1),
        np.array([1.0, 0.0]),
        gas,
        q_aa=q_aa,
        q_at=q_at,
    )
    y_metrics = activation_metrics(
        state,
        np.roll(state, -1, axis=0),
        np.array([0.0, 1.0]),
        gas,
        q_aa=q_aa,
        q_at=q_at,
    )
    rhs_b = make_periodic_rhs(mesh, gas, q_aa=3.96, q_at=0.0)
    rhs_d = make_periodic_rhs(mesh, gas, q_aa=3.96, q_at=0.396)
    isolated_qat_rhs_difference = float(np.max(np.abs(rhs_d(state) - rhs_b(state))))
    return {
        "A_at_max": max(x_metrics["A_at_max"], y_metrics["A_at_max"]),
        "A_at_int": x_metrics["A_at_int"] * mesh.dy + y_metrics["A_at_int"] * mesh.dx,
        "D_at": x_metrics["D_at"] * mesh.dy + y_metrics["D_at"] * mesh.dx,
        "D_aa": x_metrics["D_aa"] * mesh.dy + y_metrics["D_aa"] * mesh.dx,
        "minimum_entropy_production": min(
            x_metrics["minimum_entropy_production"],
            y_metrics["minimum_entropy_production"],
        ),
        "minimum_psd_eigenvalue": min(
            x_metrics["minimum_psd_eigenvalue"],
            y_metrics["minimum_psd_eigenvalue"],
        ),
        "isolated_qat_rhs_max_difference": isolated_qat_rhs_difference,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty source-data table")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_checkpoint(
    path: Path,
    state: np.ndarray,
    gas: IdealGas,
    *,
    time: float,
    step: int,
) -> None:
    primitive = conservative_to_primitive(state, gas)
    np.savez(
        path,
        conservative_state=state,
        density=primitive[..., 0],
        pressure=primitive[..., 3],
        velocity=primitive[..., 1:3],
        time=float(time),
        step=int(step),
    )


def run_variant(
    output_root: str | Path,
    name: str,
    *,
    q_aa: float,
    q_at: float,
    initial_state: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    final_time: float,
    steps: int,
    checkpoints: tuple[int, ...],
    advance: Callable[..., tuple[np.ndarray, Any]] = advance_backward_euler_jfnk,
) -> dict[str, Any]:
    """Run one validated variant using one fixed Backward-Euler call."""

    validate_launch(name, q_aa=q_aa, q_at=q_at)
    variant_directory = Path(output_root) / name
    variant_directory.mkdir(parents=True, exist_ok=False)
    for child in ("source_data", "activation", "checkpoints"):
        (variant_directory / child).mkdir()
    accumulator = {"m_max": float("-inf")}
    rhs = make_periodic_rhs(
        mesh,
        gas,
        q_aa=q_aa,
        q_at=q_at,
        diagnostic_accumulator=accumulator,
    )
    source_rows: list[dict[str, Any]] = []
    activation_rows: list[dict[str, Any]] = []
    checkpoint_set = set(checkpoints)

    def retain_state(state: np.ndarray, history: Any | None) -> None:
        step = 0 if history is None else len(history.times) - 1
        time = 0.0 if history is None else float(history.times[-1])
        rhs(state)
        primitive = conservative_to_primitive(state, gas)
        audit = activation_audit(state, mesh, gas, q_aa=q_aa, q_at=q_at)
        row = {
            "variant": name,
            "q_aa": float(q_aa),
            "q_at": float(q_at),
            "step": step,
            "time": time,
            "dt": final_time / steps,
            "rho_min": float(np.min(primitive[..., 0])),
            "p_min": float(np.min(primitive[..., 3])),
            "finite_state": bool(np.all(np.isfinite(state))),
            "m_max": float(accumulator["m_max"]),
            **audit,
            "newton_iterations": 0 if history is None else int(history.newton_iterations[-1]),
            "gmres_inner_iterations": 0 if history is None else int(history.gmres_iterations[-1]),
            "scaled_residual_rms": 0.0 if history is None else float(history.residual_norms[-1]),
        }
        source_rows.append(row)
        if step in checkpoint_set:
            activation_rows.append(row.copy())
            _write_checkpoint(
                variant_directory / "checkpoints" / f"step_{step:06d}.npz",
                state,
                gas,
                time=time,
                step=step,
            )

    retain_state(initial_state.copy(), None)
    try:
        final_state, history = advance(
            initial_state.copy(),
            final_time,
            steps,
            rhs,
            gas,
            on_accepted_step=retain_state,
        )
    except Exception as error:
        _write_csv(variant_directory / "source_data" / "trajectory.csv", source_rows)
        _write_csv(variant_directory / "activation" / "activation_audit.csv", activation_rows)
        structured = isinstance(error, ImplicitStepFailure)
        numerical_completion_limit = (
            structured and error.failure_phase != "accepted_step_callback"
        )
        accepted_step_count = (
            len(error.history.times) - 1 if structured else int(source_rows[-1]["step"])
        )
        failure = {
            "variant": name,
            "q_aa": float(q_aa),
            "q_at": float(q_at),
            "status": (
                "NUMERICAL_COMPLETION_LIMIT"
                if numerical_completion_limit
                else "EXECUTION_ARTIFACT_FAILURE"
            ),
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "accepted_step_count": accepted_step_count,
            "last_physical_stored_time": float(source_rows[-1]["time"]),
            "no_solver_rescue_attempted": "No solver rescue was attempted.",
        }
        if structured:
            failure.update(
                {
                    "failure_phase": error.failure_phase,
                    "failed_step": error.failed_step,
                    "step_accepted": error.step_accepted,
                    "original_reason_type": type(error.original_reason).__name__,
                    "original_reason_message": str(error.original_reason),
                }
            )
        if not numerical_completion_limit:
            failure["physical_causal_interpretation"] = (
                "None; this was an unexpected runner, diagnostic, or artifact failure."
            )
        _write_json(variant_directory / "source_data" / "status.json", failure)
        return failure
    del final_state, history
    _write_csv(variant_directory / "source_data" / "trajectory.csv", source_rows)
    _write_csv(variant_directory / "activation" / "activation_audit.csv", activation_rows)
    completed = {
        "variant": name,
        "q_aa": float(q_aa),
        "q_at": float(q_at),
        "status": "COMPLETED",
        "steps": steps,
        "dt": final_time / steps,
        "accepted_step_count": steps,
        "last_physical_stored_time": float(source_rows[-1]["time"]),
        "completion_metrics": source_rows[-1],
    }
    _write_json(variant_directory / "source_data" / "status.json", completed)
    return completed


def run_experiment(
    output_root: str | Path,
    *,
    testing_override: SmallRunOverride | None = None,
    advance: Callable[..., tuple[np.ndarray, Any]] = advance_backward_euler_jfnk,
) -> dict[str, Any]:
    """Run exactly A, then B, then D and write only a raw run manifest."""

    if testing_override is None and advance is not advance_backward_euler_jfnk:
        raise ValueError("advance callback injection is test-only and requires SmallRunOverride")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    existing_variants = [name for name in launch_matrix() if (root / name).exists()]
    if existing_variants:
        raise FileExistsError(
            "refusing to reuse existing Gresho variant directories: "
            + ", ".join(existing_variants)
        )
    if testing_override is None:
        n = PRODUCTION_GRID
        mach = PRODUCTION_MACH
        final_time = PRODUCTION_FINAL_TIME
        steps = PRODUCTION_STEPS
        checkpoints = tuple(checkpoint_steps())
    else:
        n = testing_override.n
        mach = testing_override.mach
        final_time = testing_override.final_time
        steps = testing_override.steps
        checkpoints = testing_override.checkpoints
    gas = IdealGas(gamma=1.4)
    mesh, initial_state = gresho_initial_state(n=n, mach=mach, gas=gas)
    rows = []
    for name, (q_aa, q_at) in launch_matrix().items():
        row = run_variant(
                root,
                name,
                q_aa=q_aa,
                q_at=q_at,
                initial_state=initial_state,
                mesh=mesh,
                gas=gas,
                final_time=final_time,
                steps=steps,
                checkpoints=checkpoints,
                advance=advance,
            )
        rows.append(row)
        if row["status"] != "COMPLETED":
            break
    manifest = {
        "protocol": {
            "grid": [n, n],
            "domain": [[0.0, 1.0], [0.0, 1.0]],
            "gamma": gas.gamma,
            "mach": mach,
            "final_time": final_time,
            "steps": steps,
            "dt": final_time / steps,
            "time_integrator": "backward_euler_jfnk",
            "checkpoints": list(checkpoints),
            "testing_override": testing_override is not None,
        },
        "variants": rows,
    }
    _write_json(root / "run_manifest.json", manifest)
    return manifest
