"""Pseudo-transient continuation state machine for audited steady solves."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np

from solver.core.jfnk import JfnkFailure


@dataclass(frozen=True)
class PtcControls:
    """Frozen globalization, convergence, and work limits."""

    cfl_min: float = 1.0e-4
    cfl_max: float = 1.0e6
    residual_growth_limit: float = 1.2
    ser_min_factor: float = 0.5
    ser_max_factor: float = 2.0
    residual_tiny: float = 1.0e-300
    reject_limit: int = 8
    steady_step_limit: int = 5000
    attempt_limit: int = 10000
    steady_absolute_tolerance: float = 1.0e-8
    steady_relative_tolerance: float = 1.0e-10
    solver_protocol: str = "v1_0"


@dataclass(frozen=True)
class StateAudit:
    """Finite/physical decision and conservative-state physical minima."""

    finite: bool
    physical: bool
    density_min: float
    pressure_min: float


@dataclass(frozen=True)
class PtcAttemptContext:
    """Quantities frozen for one pseudo-Backward-Euler nonlinear attempt."""

    attempt_index: int
    accepted_step_index: int
    cfl: float
    lambda_max: float
    dtau: float
    pseudo_be_initial_rms: float | None = None
    pseudo_be_floor_rms: float | None = None
    pseudo_be_target_rms: float | None = None


@dataclass(frozen=True)
class PtcAttemptRecord:
    """One accepted or rejected PTC attempt."""

    attempt_index: int
    accepted_step_index: int
    cfl: float
    cfl_next: float
    lambda_max: float
    dtau: float
    accepted: bool
    reason: str
    r_abs_in: float
    r_rel_in: float
    r_run_in: float
    r_abs_out: float | None
    r_rel_out: float | None
    r_run_out: float | None
    algebraic_residual: float | None
    density_min: float | None
    pressure_min: float | None
    algebraic_audit: Any
    wall_time: float
    spatial_gate_checked_pre_attempt: bool = False
    spatial_gate_passed_pre_attempt: bool = False
    spatial_gate_checked_post_attempt: bool = False
    spatial_gate_passed_post_attempt: bool = False
    pseudo_be_initial_rms: float | None = None
    pseudo_be_floor_rms: float | None = None
    pseudo_be_target_rms: float | None = None
    scaled_state_update_rms: float | None = None
    floating_point_update_threshold: float | None = None


@dataclass(frozen=True)
class PtcHistory:
    """Complete PTC trajectory and terminal status."""

    converged: bool
    terminal_code: str | None
    initial_residual: float
    reference_residual: float
    final_r_abs: float
    final_r_rel: float
    final_r_run: float
    initial_cfl: float
    final_cfl: float
    accepted_steps: int
    attempts: tuple[PtcAttemptRecord, ...]
    density_min: float
    pressure_min: float


class PtcFailure(ValueError):
    """Structured terminal PTC failure retaining accepted state and history."""

    VALID_CODES = frozenset(
        {
            "gmres_exhausted",
            "line_search_exhausted",
            "newton_exhausted",
            "preconditioner_failure",
            "jvp_perturbation_failure",
            "nonfinite_state",
            "nonphysical_state",
            "pseudo_cfl_floor",
            "reject_limit",
            "steady_step_limit",
            "attempt_limit",
            "ptc_no_progress",
            "steady_branch_mismatch",
            "unexpected_error",
        }
    )

    def __init__(
        self,
        code: str,
        *,
        state: np.ndarray,
        history: PtcHistory,
        context: dict[str, Any],
        original_reason: Exception | None = None,
    ) -> None:
        if code not in self.VALID_CODES:
            raise ValueError(f"invalid PTC failure code {code!r}")
        self.code = code
        self.state = np.asarray(state, dtype=float).copy()
        self.history = history
        self.context = dict(context)
        self.original_reason = original_reason
        detail = "" if original_reason is None else f": {type(original_reason).__name__}: {original_reason}"
        super().__init__(f"{code}{detail}")


Rhs = Callable[[np.ndarray], np.ndarray]
SpectralRadius = Callable[[np.ndarray], float]
StateValidator = Callable[[np.ndarray], StateAudit]
AlgebraicSolver = Callable[
    [np.ndarray, Rhs, np.ndarray, PtcAttemptContext], tuple[np.ndarray, Any]
]


def steady_residual_rms(
    state: np.ndarray,
    rhs: Rhs,
    state_scale: np.ndarray,
    dimensionless_factor: float,
) -> float:
    """Return ``||(L_ref/a_ref) R(U)/S_U||_2 / sqrt(N)``."""

    candidate = np.asarray(state, dtype=float)
    scale = np.asarray(state_scale, dtype=float)
    if candidate.shape != scale.shape:
        raise ValueError("state and state_scale must have identical shapes")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("state_scale must be finite and strictly positive")
    factor = float(dimensionless_factor)
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError("dimensionless_factor must be finite and positive")
    value = np.asarray(rhs(candidate), dtype=float)
    if value.shape != candidate.shape:
        raise ValueError(f"rhs must return shape {candidate.shape}, got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise FloatingPointError("rhs returned non-finite values")
    scaled = factor * value / scale
    return float(np.linalg.norm(scaled.ravel()) / np.sqrt(scaled.size))


def scaled_state_update_rms(
    old_state: np.ndarray, candidate: np.ndarray, state_scale: np.ndarray
) -> float:
    """Return the fixed-scale RMS of one PTC candidate update."""

    old = np.asarray(old_state, dtype=float)
    trial = np.asarray(candidate, dtype=float)
    scale = np.asarray(state_scale, dtype=float)
    if old.shape != trial.shape or old.shape != scale.shape:
        raise ValueError("old_state, candidate, and state_scale must share a shape")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("state_scale must be finite and strictly positive")
    return float(np.linalg.norm(((trial - old) / scale).ravel()) / np.sqrt(old.size))


def _scaled_rms(value: np.ndarray, state_scale: np.ndarray) -> float:
    """Return one fixed-scale RMS without assigning update semantics."""

    array = np.asarray(value, dtype=float)
    scale = np.asarray(state_scale, dtype=float)
    if array.shape != scale.shape:
        raise ValueError("value and state_scale must have identical shapes")
    if not np.all(np.isfinite(array)):
        raise FloatingPointError("value must be finite")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("state_scale must be finite and strictly positive")
    return float(np.linalg.norm((array / scale).ravel()) / np.sqrt(array.size))


def floating_point_update_threshold(state: np.ndarray, state_scale: np.ndarray) -> float:
    """Return the v1.1 fixed-scale roundoff threshold for a PTC state."""

    value = np.asarray(state, dtype=float)
    scale = np.asarray(state_scale, dtype=float)
    if value.shape != scale.shape:
        raise ValueError("state and state_scale must have identical shapes")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("state_scale must be finite and strictly positive")
    scaled_rms = float(np.linalg.norm((value / scale).ravel()) / np.sqrt(value.size))
    return float(64.0 * np.finfo(float).eps * max(1.0, scaled_rms))


def _ratio(numerator: float, denominator: float) -> float:
    if denominator > 0.0:
        return float(numerator / denominator)
    return 0.0 if numerator == 0.0 else float("inf")


def solve_steady_ptc(
    initial_state: np.ndarray,
    *,
    rhs: Rhs,
    state_scale: np.ndarray,
    dimensionless_factor: float,
    reference_residual: float,
    initial_cfl: float,
    dx: float,
    spectral_radius: SpectralRadius,
    state_validator: StateValidator,
    algebraic_solver: AlgebraicSolver,
    controls: PtcControls = PtcControls(),
) -> tuple[np.ndarray, PtcHistory]:
    """Drive accepted pseudo-states until both frozen steady gates pass."""

    state = np.asarray(initial_state, dtype=float).copy()
    scale = np.asarray(state_scale, dtype=float)
    reference = float(reference_residual)
    cfl = float(initial_cfl)
    cell_width = float(dx)
    if state.shape != scale.shape:
        raise ValueError("initial_state and state_scale must have identical shapes")
    if not np.isfinite(reference) or reference <= 0.0:
        raise ValueError("reference_residual must be finite and positive")
    if not np.isfinite(cfl) or cfl <= 0.0:
        raise ValueError("initial_cfl must be finite and positive")
    if not np.isfinite(cell_width) or cell_width <= 0.0:
        raise ValueError("dx must be finite and positive")
    if controls.solver_protocol not in {"v1_0", "v1_1"}:
        raise ValueError("solver_protocol must be 'v1_0' or 'v1_1'")
    v11 = controls.solver_protocol == "v1_1"

    attempts: list[PtcAttemptRecord] = []
    accepted_steps = 0
    consecutive_rejections = 0
    state_audit = state_validator(state)
    density_min = float(state_audit.density_min)
    pressure_min = float(state_audit.pressure_min)
    trajectory_density_min = density_min
    trajectory_pressure_min = pressure_min
    initial_residual = float("nan")
    current_residual = float("nan")

    def make_history(converged: bool, terminal_code: str | None) -> PtcHistory:
        return PtcHistory(
            converged=converged,
            terminal_code=terminal_code,
            initial_residual=initial_residual,
            reference_residual=reference,
            final_r_abs=current_residual,
            final_r_rel=_ratio(current_residual, reference),
            final_r_run=_ratio(current_residual, initial_residual),
            initial_cfl=float(initial_cfl),
            final_cfl=cfl,
            accepted_steps=accepted_steps,
            attempts=tuple(attempts),
            density_min=trajectory_density_min,
            pressure_min=trajectory_pressure_min,
        )

    def failure(
        code: str, original_reason: Exception | None = None, **extra: Any
    ) -> PtcFailure:
        history = make_history(False, code)
        context: dict[str, Any] = {
            "attempt_count": len(attempts),
            "accepted_steps": accepted_steps,
            "consecutive_rejections": consecutive_rejections,
            "cfl": cfl,
            "r_abs": current_residual,
            "r_rel": _ratio(current_residual, reference),
            "r_run": _ratio(current_residual, initial_residual),
            "density_min": density_min,
            "pressure_min": pressure_min,
        }
        context.update(extra)
        return PtcFailure(
            code,
            state=state,
            history=history,
            context=context,
            original_reason=original_reason,
        )

    if not state_audit.finite or not np.all(np.isfinite(state)):
        raise failure("nonfinite_state")
    if not state_audit.physical:
        raise failure("nonphysical_state")

    try:
        current_residual = steady_residual_rms(
            state, rhs, scale, dimensionless_factor
        )
    except FloatingPointError as error:
        raise failure("nonfinite_state", error) from error
    except Exception as error:
        raise failure("unexpected_error", error) from error
    initial_residual = current_residual

    if (
        current_residual <= controls.steady_absolute_tolerance
        and _ratio(current_residual, reference)
        <= controls.steady_relative_tolerance
    ):
        return state, make_history(True, None)

    while True:
        spatial_gate_pre = bool(
            current_residual <= controls.steady_absolute_tolerance
            and _ratio(current_residual, reference)
            <= controls.steady_relative_tolerance
        )
        if spatial_gate_pre:
            return state, make_history(True, None)
        if len(attempts) >= controls.attempt_limit:
            raise failure("attempt_limit")
        try:
            lambda_max = float(spectral_radius(state.copy()))
        except Exception as error:
            raise failure("unexpected_error", error) from error
        if not np.isfinite(lambda_max) or lambda_max <= 0.0:
            raise failure(
                "unexpected_error",
                ValueError("spectral radius must be finite and positive"),
                lambda_max=lambda_max,
            )
        dtau = cfl * cell_width / lambda_max
        old_state = state.copy()

        def algebraic_residual(candidate: np.ndarray) -> np.ndarray:
            trial = np.asarray(candidate, dtype=float)
            rhs_value = np.asarray(rhs(trial), dtype=float)
            if rhs_value.shape != old_state.shape:
                raise ValueError(
                    f"rhs must return shape {old_state.shape}, got {rhs_value.shape}"
                )
            return trial - old_state - dtau * rhs_value

        pseudo_be_initial_rms: float | None = None
        pseudo_be_floor_rms: float | None = None
        pseudo_be_target_rms: float | None = None
        if v11:
            try:
                pseudo_be_initial_rms = _scaled_rms(algebraic_residual(old_state), scale)
            except FloatingPointError as error:
                raise failure("nonfinite_state", error) from error
            except Exception as error:
                raise failure("unexpected_error", error) from error
            pseudo_be_floor_rms = floating_point_update_threshold(old_state, scale)
            if pseudo_be_initial_rms <= pseudo_be_floor_rms:
                context = PtcAttemptContext(
                    attempt_index=len(attempts) + 1,
                    accepted_step_index=accepted_steps,
                    cfl=cfl,
                    lambda_max=lambda_max,
                    dtau=dtau,
                    pseudo_be_initial_rms=pseudo_be_initial_rms,
                    pseudo_be_floor_rms=pseudo_be_floor_rms,
                )
                attempts.append(
                    PtcAttemptRecord(
                        attempt_index=context.attempt_index,
                        accepted_step_index=context.accepted_step_index,
                        cfl=cfl,
                        cfl_next=cfl,
                        lambda_max=lambda_max,
                        dtau=dtau,
                        accepted=False,
                        reason="algebraic_resolution_floor",
                        r_abs_in=current_residual,
                        r_rel_in=_ratio(current_residual, reference),
                        r_run_in=_ratio(current_residual, initial_residual),
                        r_abs_out=None,
                        r_rel_out=None,
                        r_run_out=None,
                        algebraic_residual=pseudo_be_initial_rms,
                        density_min=None,
                        pressure_min=None,
                        algebraic_audit=None,
                        wall_time=0.0,
                        spatial_gate_checked_pre_attempt=True,
                        spatial_gate_passed_pre_attempt=False,
                        pseudo_be_initial_rms=pseudo_be_initial_rms,
                        pseudo_be_floor_rms=pseudo_be_floor_rms,
                    )
                )
                raise failure(
                    "ptc_no_progress",
                    reason="algebraic_resolution_floor",
                    pseudo_be_initial_rms=pseudo_be_initial_rms,
                    pseudo_be_floor_rms=pseudo_be_floor_rms,
                )
            pseudo_be_target_rms = max(
                pseudo_be_floor_rms,
                min(1.0e-9, 1.0e-2 * pseudo_be_initial_rms),
            )

        context = PtcAttemptContext(
            attempt_index=len(attempts) + 1,
            accepted_step_index=accepted_steps,
            cfl=cfl,
            lambda_max=lambda_max,
            dtau=dtau,
            pseudo_be_initial_rms=pseudo_be_initial_rms,
            pseudo_be_floor_rms=pseudo_be_floor_rms,
            pseudo_be_target_rms=pseudo_be_target_rms,
        )

        started = perf_counter()
        candidate: np.ndarray | None = None
        algebraic_audit: Any = None
        algebraic_residual_norm: float | None = None
        rejection_reason: str | None = None
        try:
            candidate_value, algebraic_audit = algebraic_solver(
                old_state.copy(), algebraic_residual, scale, context
            )
            candidate = np.asarray(candidate_value, dtype=float)
            algebraic_residual_norm = float(
                getattr(algebraic_audit, "final_residual", float("nan"))
            )
            if not bool(getattr(algebraic_audit, "converged", False)) or not (
                np.isfinite(algebraic_residual_norm)
                and algebraic_residual_norm
                <= (
                    pseudo_be_target_rms
                    if pseudo_be_target_rms is not None
                    else 1.0e-9
                )
            ):
                rejection_reason = str(
                    getattr(
                        algebraic_audit,
                        "failure_code",
                        getattr(algebraic_audit, "code", "newton_exhausted"),
                    )
                )
        except JfnkFailure as error:
            rejection_reason = error.code
            algebraic_audit = error.audit
            algebraic_residual_norm = error.audit.final_residual
        except Exception as error:
            raise failure("unexpected_error", error) from error

        candidate_audit: StateAudit | None = None
        r_next: float | None = None
        r_rel_next: float | None = None
        r_run_next: float | None = None
        state_update_rms: float | None = None
        update_floor: float | None = None
        spatial_gate_post = False
        no_progress_reason: str | None = None
        if rejection_reason is None:
            if candidate is None or candidate.shape != state.shape:
                raise failure(
                    "unexpected_error",
                    ValueError("algebraic solver returned a state with the wrong shape"),
                )
            candidate_audit = state_validator(candidate)
            if not candidate_audit.finite or not np.all(np.isfinite(candidate)):
                rejection_reason = "nonfinite_state"
            elif not candidate_audit.physical:
                rejection_reason = "nonphysical_state"
            else:
                try:
                    r_next = steady_residual_rms(
                        candidate, rhs, scale, dimensionless_factor
                    )
                except FloatingPointError:
                    rejection_reason = "nonfinite_state"
                except Exception as error:
                    raise failure("unexpected_error", error) from error
                if r_next is not None:
                    r_rel_next = _ratio(r_next, reference)
                    r_run_next = _ratio(r_next, initial_residual)
                    if r_next > controls.residual_growth_limit * current_residual:
                        rejection_reason = "residual_growth_rejection"
                    spatial_gate_post = bool(
                        r_next <= controls.steady_absolute_tolerance
                        and r_rel_next <= controls.steady_relative_tolerance
                    )
                    if v11 and not spatial_gate_post:
                        state_update_rms = scaled_state_update_rms(
                            old_state, candidate, scale
                        )
                        update_floor = floating_point_update_threshold(old_state, scale)
                        if state_update_rms <= update_floor:
                            rejection_reason = "ptc_no_progress"
                            no_progress_reason = "state_update_roundoff"

        accepted = rejection_reason is None
        if accepted:
            assert candidate is not None
            assert candidate_audit is not None
            assert r_next is not None
            if r_next <= controls.residual_tiny:
                next_cfl = min(controls.cfl_max, 2.0 * cfl)
            else:
                ser_factor = float(
                    np.clip(
                        current_residual / r_next,
                        controls.ser_min_factor,
                        controls.ser_max_factor,
                    )
                )
                next_cfl = min(controls.cfl_max, cfl * ser_factor)
            reason = "accepted"
        elif no_progress_reason is not None:
            next_cfl = cfl
            reason = no_progress_reason
        else:
            next_cfl = cfl / 2.0
            reason = str(rejection_reason)

        attempts.append(
            PtcAttemptRecord(
                attempt_index=context.attempt_index,
                accepted_step_index=context.accepted_step_index,
                cfl=cfl,
                cfl_next=next_cfl,
                lambda_max=lambda_max,
                dtau=dtau,
                accepted=accepted,
                reason=reason,
                r_abs_in=current_residual,
                r_rel_in=_ratio(current_residual, reference),
                r_run_in=_ratio(current_residual, initial_residual),
                r_abs_out=r_next,
                r_rel_out=r_rel_next,
                r_run_out=r_run_next,
                algebraic_residual=algebraic_residual_norm,
                density_min=(
                    None
                    if candidate_audit is None
                    else float(candidate_audit.density_min)
                ),
                pressure_min=(
                    None
                    if candidate_audit is None
                    else float(candidate_audit.pressure_min)
                ),
                algebraic_audit=algebraic_audit,
                wall_time=perf_counter() - started,
                spatial_gate_checked_pre_attempt=v11,
                spatial_gate_passed_pre_attempt=False,
                spatial_gate_checked_post_attempt=v11 and r_next is not None,
                spatial_gate_passed_post_attempt=spatial_gate_post,
                pseudo_be_initial_rms=pseudo_be_initial_rms,
                pseudo_be_floor_rms=pseudo_be_floor_rms,
                pseudo_be_target_rms=pseudo_be_target_rms,
                scaled_state_update_rms=state_update_rms,
                floating_point_update_threshold=update_floor,
            )
        )

        if no_progress_reason is not None:
            raise failure(
                "ptc_no_progress",
                reason=no_progress_reason,
                pseudo_be_initial_rms=pseudo_be_initial_rms,
                pseudo_be_floor_rms=pseudo_be_floor_rms,
                pseudo_be_target_rms=pseudo_be_target_rms,
                scaled_state_update_rms=state_update_rms,
                floating_point_update_threshold=update_floor,
            )

        if accepted:
            state = candidate.copy()
            current_residual = float(r_next)
            density_min = float(candidate_audit.density_min)
            pressure_min = float(candidate_audit.pressure_min)
            trajectory_density_min = min(trajectory_density_min, density_min)
            trajectory_pressure_min = min(trajectory_pressure_min, pressure_min)
            accepted_steps += 1
            consecutive_rejections = 0
            cfl = next_cfl
            if spatial_gate_post:
                return state, make_history(True, None)
            if accepted_steps >= controls.steady_step_limit:
                raise failure("steady_step_limit")
        else:
            consecutive_rejections += 1
            cfl = next_cfl
            if cfl < controls.cfl_min:
                raise failure("pseudo_cfl_floor")
            if consecutive_rejections >= controls.reject_limit:
                raise failure("reject_limit")
