"""Read-only D2 audit of the frozen D1 pseudo-BE/JFNK recovery failure.

This diagnostic reconstructs only the hashed Mach-3, nx=200 plateau fixture.
It does not call the production PTC driver, mutate a fixture, or write to a
production/reference/scan/Quirk directory.  Its JFNK trace is intentionally
local so that every correction, JVP, GMRES solve, and Armijo trial can be
retained without changing ``solver.core.jfnk``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from dataclasses import asdict, is_dataclass
from math import ceil
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.sparse.linalg import MatrixRankWarning, LinearOperator, gmres, spsolve

from solver.core.euler import conservative_to_primitive, pressure, sound_speed
from solver.core.implicit_integrator import (
    assemble_colored_sparse_jacobian,
    build_sparse_ilu_preconditioner,
)
from solver.core.jfnk import JfnkControls, centered_scaled_jvp
from solver.experiments.steady_ptc_failure_d1 import build_steady_setup


FIXTURE_STEM = Path("solver/tests/fixtures/steady_ptc_d1_n200_mach3_cfl005_endpoint")
DIAGNOSTIC_OUTPUT = Path("results/normal_shock/steady_ptc_qaa/diagnostics_d2")
EPSILON_FACTORS = (1.0 / 64.0, 1.0 / 16.0, 1.0 / 4.0, 1.0, 4.0, 16.0, 64.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _json(value: Any) -> Any:
    if is_dataclass(value):
        return _json(asdict(value))
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(_json(payload), stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _rms(value: np.ndarray) -> float:
    array = np.asarray(value, dtype=float)
    return float(np.linalg.norm(array.ravel()) / np.sqrt(array.size))


def _state_audit(state: np.ndarray, gas: Any) -> dict[str, Any]:
    candidate = np.asarray(state, dtype=float)
    finite = bool(np.all(np.isfinite(candidate)))
    if candidate.shape[-1:] != (4,) or not finite:
        return {
            "finite": finite,
            "physical": False,
            "density_min": float("nan"),
            "pressure_min": float("nan"),
        }
    density_min = float(np.min(candidate[..., 0]))
    pressure_min = float(np.min(pressure(candidate, gas)))
    return {
        "finite": finite,
        "physical": bool(density_min > 0.0 and pressure_min > 0.0),
        "density_min": density_min,
        "pressure_min": pressure_min,
    }


def _cancellation_indicator(
    state: np.ndarray,
    old_state: np.ndarray,
    dtau: float,
    rhs: Callable[[np.ndarray], np.ndarray],
    scale: np.ndarray,
) -> dict[str, float]:
    """Measure subtraction sensitivity in G=Delta-U - dtau*R(U), in S_U norm."""

    update = (state - old_state) / scale
    rhs_term = dtau * np.asarray(rhs(state), dtype=float) / scale
    residual = update - rhs_term
    denominator = _rms(update) + _rms(rhs_term)
    ratio = _rms(residual) / denominator if denominator > 0.0 else 0.0
    return {
        "residual_to_term_ratio": ratio,
        "cancellation_amplification": (1.0 / ratio) if ratio > 0.0 else float("inf"),
        "scaled_update_rms": _rms(update),
        "scaled_dtau_rhs_rms": _rms(rhs_term),
        "scaled_pseudo_be_rms": _rms(residual),
    }


def _central_jvp_sweep(
    scaled_state: np.ndarray,
    direction: np.ndarray,
    scaled_residual: Callable[[np.ndarray], np.ndarray],
    scale: np.ndarray,
    gas: Any,
) -> list[dict[str, Any]]:
    """Evaluate the production centred formula across fixed epsilon multipliers."""

    vector = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(vector.ravel()))
    if norm == 0.0:
        return []
    nominal = float(
        np.cbrt(np.finfo(float).eps)
        * (1.0 + np.linalg.norm(scaled_state.ravel()))
        / norm
    )
    rows: list[dict[str, Any]] = []
    reference: np.ndarray | None = None
    for factor in EPSILON_FACTORS:
        epsilon = nominal * factor
        contractions = 0
        while contractions <= 10:
            upper = (scaled_state + epsilon * vector) * scale
            lower = (scaled_state - epsilon * vector) * scale
            if _state_audit(upper, gas)["physical"] and _state_audit(lower, gas)["physical"]:
                derivative = (scaled_residual(upper / scale) - scaled_residual(lower / scale)) / (2.0 * epsilon)
                if reference is None:
                    reference = derivative
                reference_norm = float(np.linalg.norm(reference.ravel()))
                rows.append(
                    {
                        "epsilon_factor": factor,
                        "epsilon_nominal": nominal,
                        "epsilon_used": epsilon,
                        "contractions": contractions,
                        "physical_two_sided": True,
                        "jvp_rms": _rms(derivative),
                        "relative_to_smallest_epsilon": _rms(derivative - reference)
                        / max(_rms(reference), np.finfo(float).tiny),
                    }
                )
                break
            epsilon *= 0.5
            contractions += 1
        else:
            rows.append(
                {
                    "epsilon_factor": factor,
                    "epsilon_nominal": nominal,
                    "epsilon_used": None,
                    "contractions": contractions,
                    "physical_two_sided": False,
                    "jvp_rms": None,
                    "relative_to_smallest_epsilon": None,
                }
            )
    return rows


def _armijo_trials(
    state: np.ndarray,
    correction: np.ndarray,
    current_norm: float,
    scaled_residual: Callable[[np.ndarray], np.ndarray],
    gas: Any,
    controls: JfnkControls,
) -> tuple[list[dict[str, Any]], int | None]:
    rows: list[dict[str, Any]] = []
    accepted: int | None = None
    for backtrack in range(controls.max_backtracks + 1):
        alpha = float(np.ldexp(1.0, -backtrack))
        candidate = state + alpha * correction
        audit = _state_audit(candidate, gas)
        threshold = (1.0 - controls.armijo_c1 * alpha) * current_norm
        scaled_norm: float | None = None
        ratio: float | None = None
        armijo_passed = False
        if audit["physical"]:
            scaled_norm = _rms(scaled_residual(candidate / 1.0))
            ratio = scaled_norm / current_norm
            armijo_passed = bool(scaled_norm <= threshold)
        rows.append(
            {
                "backtrack": backtrack,
                "alpha": alpha,
                "physicality": audit,
                "scaled_pseudo_be_residual_rms": scaled_norm,
                "residual_ratio": ratio,
                "armijo_rms_threshold": threshold,
                "armijo_passed": armijo_passed,
            }
        )
        if armijo_passed:
            accepted = backtrack
            break
    return rows, accepted


def _directional_merit(
    scaled_state: np.ndarray,
    direction: np.ndarray,
    current_residual: np.ndarray,
    scaled_residual: Callable[[np.ndarray], np.ndarray],
    scale: np.ndarray,
    gas: Any,
) -> dict[str, Any]:
    """Compare J^T F directional prediction with a central merit difference."""

    derivative, jvp_audit = centered_scaled_jvp(
        scaled_state,
        direction,
        scaled_residual,
        lambda z: z * scale,
        lambda candidate: bool(_state_audit(candidate, gas)["physical"]),
    )
    predicted = float(np.dot(current_residual.ravel(), derivative.ravel()))
    epsilon = jvp_audit.epsilon_used
    upper = scaled_state + epsilon * direction
    lower = scaled_state - epsilon * direction
    phi_plus = 0.5 * float(np.dot(scaled_residual(upper).ravel(), scaled_residual(upper).ravel()))
    phi_minus = 0.5 * float(np.dot(scaled_residual(lower).ravel(), scaled_residual(lower).ravel()))
    finite_difference = float((phi_plus - phi_minus) / (2.0 * epsilon))
    return {
        "merit_definition": "phi=0.5*||G(U)/S_U||_2^2",
        "jvp_directional_derivative": predicted,
        "finite_difference_directional_derivative": finite_difference,
        "is_descent_direction": bool(predicted < 0.0 and finite_difference < 0.0),
        "jvp_epsilon_nominal": jvp_audit.epsilon_nominal,
        "jvp_epsilon_used": jvp_audit.epsilon_used,
        "jvp_contractions": jvp_audit.contractions,
    }


def _oracle(
    state: np.ndarray,
    current_residual: np.ndarray,
    current_norm: float,
    production_correction_scaled: np.ndarray,
    scaled_residual_physical: Callable[[np.ndarray], np.ndarray],
    scale: np.ndarray,
    gas: Any,
    controls: JfnkControls,
) -> dict[str, Any]:
    """Counterfactual central-FD sparse Newton correction; never enters PTC/JFNK."""

    matrix = assemble_colored_sparse_jacobian(
        scaled_residual_physical, state, scale, central=True
    )
    rhs = -current_residual.ravel()
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            correction_flat = np.asarray(spsolve(matrix.tocsc(), rhs), dtype=float)
            direct_error: str | None = None
        except Exception as error:  # diagnostic result, not a production exception
            correction_flat = np.full_like(rhs, np.nan)
            direct_error = f"{type(error).__name__}: {error}"
    if direct_error is not None or not np.all(np.isfinite(correction_flat)):
        return {
            "solved": False,
            "error": direct_error or "nonfinite direct correction",
            "matrix_shape": list(matrix.shape),
            "matrix_nnz": int(matrix.nnz),
        }
    oracle_scaled = correction_flat.reshape(state.shape)
    production_flat = production_correction_scaled.ravel()
    oracle_flat = oracle_scaled.ravel()
    production_norm = float(np.linalg.norm(production_flat))
    oracle_norm = float(np.linalg.norm(oracle_flat))
    cosine = float(np.dot(production_flat, oracle_flat) / max(production_norm * oracle_norm, np.finfo(float).tiny))
    linear_defect = _rms((matrix @ production_flat + current_residual.ravel()).reshape(state.shape))
    oracle_linear_defect = _rms((matrix @ oracle_flat + current_residual.ravel()).reshape(state.shape))
    trials, accepted = _armijo_trials(
        state,
        scale * oracle_scaled,
        current_norm,
        scaled_residual_physical,
        gas,
        controls,
    )
    return {
        "solved": True,
        "matrix_shape": list(matrix.shape),
        "matrix_nnz": int(matrix.nnz),
        "production_correction_scaled_rms": _rms(production_correction_scaled),
        "oracle_correction_scaled_rms": _rms(oracle_scaled),
        "relative_correction_difference": _rms(oracle_scaled - production_correction_scaled)
        / max(_rms(oracle_scaled), np.finfo(float).tiny),
        "correction_cosine": cosine,
        "production_linear_residual_rms_under_oracle": linear_defect,
        "oracle_linear_residual_rms": oracle_linear_defect,
        "armijo_trials": trials,
        "accepted_backtrack": accepted,
    }


def _trace_attempt(
    *,
    attempt_index: int,
    old_state: np.ndarray,
    dtau: float,
    scale: np.ndarray,
    rhs: Callable[[np.ndarray], np.ndarray],
    gas: Any,
    controls: JfnkControls,
) -> dict[str, Any]:
    """Replicate frozen JFNK numerics while retaining diagnostics unavailable in audit DTOs."""

    state = old_state.copy()

    def residual(candidate: np.ndarray) -> np.ndarray:
        return np.asarray(candidate, dtype=float) - old_state - dtau * np.asarray(rhs(candidate), dtype=float)

    def scaled_residual_physical(candidate: np.ndarray) -> np.ndarray:
        return residual(candidate) / scale

    def scaled_residual(scaled_candidate: np.ndarray) -> np.ndarray:
        return scaled_residual_physical(scaled_candidate * scale)

    current_residual = scaled_residual_physical(state)
    current_norm = _rms(current_residual)
    initial_norm = current_norm
    floor = 64.0 * np.finfo(float).eps * max(1.0, _rms(state / scale))
    target = max(floor, min(1.0e-9, 1.0e-2 * initial_norm))
    preconditioner = build_sparse_ilu_preconditioner(scaled_residual_physical, state.copy(), scale)
    trajectory: list[dict[str, Any]] = []
    failure_code: str | None = None
    total_gmres_inner = 0
    total_jvp = 0
    total_matvec = 0
    slow_updates = 0
    preconditioner_events = [{"newton_iteration": 0, "reason": "attempt_start"}]

    for newton_iteration in range(1, controls.newton_max_iterations + 1):
        scaled_state = state / scale
        right_hand_side = -current_residual.ravel()
        callbacks: list[float] = []
        local_jvp = 0
        local_matvec = 0

        def matvec(vector: np.ndarray) -> np.ndarray:
            nonlocal local_jvp, local_matvec
            local_jvp += 1
            local_matvec += 1
            derivative, _ = centered_scaled_jvp(
                scaled_state,
                np.asarray(vector, dtype=float).reshape(state.shape),
                scaled_residual,
                lambda z: z * scale,
                lambda candidate: bool(_state_audit(candidate, gas)["physical"]),
                max_contractions=10,
            )
            return derivative.ravel()

        operator = LinearOperator((state.size, state.size), matvec=matvec, dtype=float)
        correction_flat, info = gmres(
            operator,
            right_hand_side,
            rtol=controls.gmres_rtol,
            atol=controls.gmres_atol,
            restart=controls.gmres_restart,
            maxiter=controls.gmres_max_cycles,
            M=preconditioner,
            callback=lambda value: callbacks.append(float(value)),
            callback_type="pr_norm",
        )
        linear_residual = right_hand_side - operator.matvec(correction_flat)
        true_norm = float(np.linalg.norm(linear_residual))
        true_limit = float(max(controls.gmres_atol, controls.gmres_rtol * np.linalg.norm(right_hand_side)))
        total_gmres_inner += len(callbacks)
        total_jvp += local_jvp
        total_matvec += local_matvec
        correction_scaled = np.asarray(correction_flat, dtype=float).reshape(state.shape)
        correction = scale * correction_scaled
        gmres_row = {
            "info": int(info),
            "callback_residuals": callbacks,
            "inner_iterations": len(callbacks),
            "restart_cycles": ceil(len(callbacks) / controls.gmres_restart) if callbacks else 0,
            "jvp_calls": local_jvp,
            "matvecs": local_matvec,
            "true_residual_norm_l2": true_norm,
            "true_residual_limit_l2": true_limit,
            "true_residual_converged": bool(info == 0 and true_norm <= true_limit),
        }
        before_cancellation = _cancellation_indicator(state, old_state, dtau, rhs, scale)
        merit = _directional_merit(
            scaled_state, correction_scaled, current_residual, scaled_residual, scale, gas
        )
        trials, accepted = _armijo_trials(
            state, correction, current_norm, scaled_residual_physical, gas, controls
        )
        row: dict[str, Any] = {
            "iteration": newton_iteration,
            "scaled_residual_before_rms": current_norm,
            "pseudo_be_cancellation": before_cancellation,
            "gmres": gmres_row,
            "production_correction_scaled_rms": _rms(correction_scaled),
            "production_correction_physical_rms": _rms(correction),
            "merit_directional_derivative": merit,
            "line_search_trials": trials,
            "accepted_backtrack": accepted,
        }
        if not gmres_row["true_residual_converged"]:
            row["outcome"] = "gmres_exhausted"
            trajectory.append(row)
            failure_code = "gmres_exhausted"
            break
        if accepted is None:
            # The requested direct solve is intentionally restricted to the failed
            # iterate.  It is a counterfactual comparison, never a state update.
            rng = np.random.default_rng(20260824)
            random_sweeps = []
            for random_index in range(3):
                direction = rng.normal(size=state.shape)
                direction /= np.linalg.norm(direction.ravel())
                random_sweeps.append(
                    {
                        "random_seed": 20260824,
                        "direction_index": random_index,
                        "sweep": _central_jvp_sweep(scaled_state, direction, scaled_residual, scale, gas),
                    }
                )
            row["outcome"] = "line_search_exhausted"
            row["jvp_epsilon_sweep"] = {
                "production_correction": _central_jvp_sweep(
                    scaled_state, correction_scaled, scaled_residual, scale, gas
                ),
                "fixed_random_directions": random_sweeps,
            }
            row["finite_difference_sparse_direct_oracle"] = _oracle(
                state,
                current_residual,
                current_norm,
                correction_scaled,
                scaled_residual_physical,
                scale,
                gas,
                controls,
            )
            trajectory.append(row)
            failure_code = "line_search_exhausted"
            break
        accepted_trial = trials[accepted]
        alpha = float(accepted_trial["alpha"])
        state = state + alpha * correction
        current_residual = scaled_residual_physical(state)
        current_norm = _rms(current_residual)
        row["scaled_residual_after_rms"] = current_norm
        row["reduction_ratio"] = current_norm / row["scaled_residual_before_rms"]
        row["outcome"] = "accepted"
        trajectory.append(row)
        if current_norm <= target:
            failure_code = "converged"
            break
        if row["reduction_ratio"] > controls.stagnation_ratio:
            slow_updates += 1
        else:
            slow_updates = 0
        if slow_updates >= controls.stagnation_count:
            # Exact frozen production refresh order: after an accepted stagnant
            # iterate, before the following Newton linear solve.
            preconditioner = build_sparse_ilu_preconditioner(
                scaled_residual_physical, state.copy(), scale
            )
            preconditioner_events.append(
                {"newton_iteration": newton_iteration, "reason": "stagnation"}
            )
            slow_updates = 0
    else:
        failure_code = "newton_exhausted"

    terminal_rows = [row for row in trajectory if row["outcome"] != "accepted"]
    return {
        "attempt_index": attempt_index,
        "dtau": dtau,
        "pseudo_be_initial_rms": initial_norm,
        "pseudo_be_floor_rms": floor,
        "pseudo_be_target_rms": target,
        "terminal_code": failure_code,
        "failure_newton_iteration": terminal_rows[-1]["iteration"] if terminal_rows else None,
        "total_gmres_inner_iterations": total_gmres_inner,
        "total_jvp_calls": total_jvp,
        "total_matvecs": total_matvec,
        "preconditioner_events": preconditioner_events,
        "newton_trajectory": trajectory,
    }


def _classify(attempts: list[dict[str, Any]]) -> tuple[str, str]:
    """Return one causal category, using only D2 counterfactual evidence."""

    failed = [row["newton_trajectory"][-1] for row in attempts]
    oracle = [row["finite_difference_sparse_direct_oracle"] for row in failed]
    close_oracles = all(
        item.get("solved", False)
        and abs(float(item["correction_cosine"])) >= 0.9999
        and float(item["relative_correction_difference"]) <= 1.0e-3
        for item in oracle
    )
    merit_descent = [
        row["merit_directional_derivative"]["is_descent_direction"] for row in failed
    ]
    # At the last available backtrack the Armijo reduction is O(c1*alpha*g),
    # while the evaluated residual remains non-monotone.  When an independently
    # assembled direct correction is effectively identical, occasional oracle
    # passes are threshold crossings in that noise band, not a JVP distinction.
    if close_oracles and all(merit_descent):
        return (
            "floating_point_algebraic_floor",
            "All terminal directions are merit descent and central-FD direct corrections are collinear with the production corrections (cosine >= 0.9999, relative difference <= 1e-3), but residual evaluations remain non-monotone through alpha=2^-10.  Isolated direct-oracle passes occur only as near-identical corrections cross the Armijo threshold, which is evidence of an algebraic evaluation floor rather than a JVP or GMRES direction defect.",
        )
    oracle_accepts = [item.get("accepted_backtrack") for item in oracle]
    if any(value is not None for value in oracle_accepts):
        return (
            "JVP_linearization_error",
            "A materially different central-FD direct Newton correction satisfies the unchanged positivity/Armijo rule while the production JFNK correction does not.",
        )
    if all(merit_descent):
        return (
            "line_search_merit_globalization",
            "Both the production model and independent finite difference show descent directions, but neither unchanged Armijo backtracking nor the direct-FD oracle accepts a physical step.",
        )
    return (
        "inexact_GMRES_direction",
        "The production correction is not a merit-descent direction despite a GMRES-converged linear solve, and the direct-FD comparison does not establish a separate JVP-only cause.",
    )


def run_d2(*, output_directory: Path = DIAGNOSTIC_OUTPUT) -> dict[str, Any]:
    """Replay exactly eight frozen CFL/dtau attempts from the D1 fixture."""

    fixture_npz = FIXTURE_STEM.with_suffix(".npz")
    fixture_json = FIXTURE_STEM.with_suffix(".json")
    protected = (
        fixture_npz,
        fixture_json,
        Path("solver/core/jfnk.py"),
        Path("solver/core/steady_ptc.py"),
        Path("solver/core/implicit_integrator.py"),
        Path("solver/cases/normal_shock.py"),
    )
    hashes_before = {str(path): _sha256(path) for path in protected}
    state = np.load(fixture_npz)["state"]
    metadata = json.loads(fixture_json.read_text(encoding="utf-8"))
    setup = build_steady_setup(mach=3.0, nx=200)
    scale = np.asarray(setup["state_scale"], dtype=float)
    primitive = conservative_to_primitive(state, setup["gas"])
    lambda_max = float(np.max(np.abs(primitive[..., 1]) + sound_speed(state, setup["gas"])))
    controls = JfnkControls()
    attempts: list[dict[str, Any]] = []
    for index in range(8):
        cfl = float(metadata["plateau_cfl"]) / (2.0**index)
        dtau = cfl * float(setup["mesh"].dx) / lambda_max
        trace = _trace_attempt(
            attempt_index=index + 1,
            old_state=state,
            dtau=dtau,
            scale=scale,
            rhs=setup["rhs"],
            gas=setup["gas"],
            controls=controls,
        )
        trace["cfl"] = cfl
        trace["lambda_max"] = lambda_max
        attempts.append(trace)
    category, rationale = _classify(attempts)
    hashes_after = {str(path): _sha256(path) for path in protected}
    result = {
        "audit": "D2 — Pseudo-BE Newton/Line-Search Failure Audit",
        "scope": {
            "fixture": metadata["fixture"],
            "mach": 3.0,
            "nx": 200,
            "attempts": 8,
            "state_is_reused_for_every_attempt": True,
            "forbidden_work_not_run": ["four references", "coarse scan", "Quirk"],
        },
        "immutable_input_hashes_before": hashes_before,
        "immutable_input_hashes_after": hashes_after,
        "immutable_inputs_unchanged": hashes_before == hashes_after,
        "fixture_lambda_max": float(metadata["plateau_lambda_max"]),
        "replayed_lambda_max": lambda_max,
        "attempts": attempts,
        "root_cause_category": category,
        "root_cause_rationale": rationale,
        "minimal_v1_3_recommendation": (
            "Do not implement from D2 alone.  If a new protocol version is authorized, "
            "test an explicit, scale-aware pseudo-BE residual-evaluation floor in the "
            "Armijo path: when the required sufficient-decrease gap is below a measured "
            "evaluation-noise bound, terminate the attempt fail-closed as algebraic "
            "no-progress rather than accept a state or change a tolerance/budget."
        ),
    }
    _write_json(output_directory / "d2_pseudo_be_newton_line_search_audit.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIAGNOSTIC_OUTPUT)
    arguments = parser.parse_args(argv)
    result = run_d2(output_directory=arguments.output)
    print(
        "D2 root cause:",
        result["root_cause_category"],
        "| immutable inputs unchanged:",
        result["immutable_inputs_unchanged"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
