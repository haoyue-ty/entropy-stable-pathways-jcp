"""Uniformly scaled Jacobian-free Newton--Krylov building blocks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from solver.core.euler import IdealGas


ArrayFunction = Callable[[np.ndarray], np.ndarray]
PhysicalPredicate = Callable[[np.ndarray], bool]


@dataclass(frozen=True)
class JvpAudit:
    """Perturbation selected for one centred directional derivative."""

    epsilon_nominal: float
    epsilon_used: float
    contractions: int


class JvpPerturbationFailure(ValueError):
    """Raised when no physical two-sided JVP perturbation can be found."""

    def __init__(self, *, epsilon_nominal: float, max_contractions: int) -> None:
        self.epsilon_nominal = float(epsilon_nominal)
        self.max_contractions = int(max_contractions)
        super().__init__(
            "no physical two-sided JVP perturbation after "
            f"{self.max_contractions + 1} trials; "
            f"epsilon_nominal={self.epsilon_nominal:.16g}"
        )


def scaled_rms(value: np.ndarray, scale: np.ndarray) -> float:
    """Return the RMS norm after division by a supplied fixed scale."""

    array = np.asarray(value, dtype=float)
    fixed_scale = np.asarray(scale, dtype=float)
    if array.shape != fixed_scale.shape:
        raise ValueError("value and scale must have identical shapes")
    if array.size == 0:
        raise ValueError("scaled RMS requires at least one value")
    if not np.all(np.isfinite(fixed_scale)) or np.any(fixed_scale <= 0.0):
        raise ValueError("scale must be finite and strictly positive")
    scaled = array / fixed_scale
    return float(np.linalg.norm(scaled.ravel()) / np.sqrt(scaled.size))


def centered_scaled_jvp(
    scaled_state: np.ndarray,
    direction: np.ndarray,
    scaled_residual: ArrayFunction,
    to_physical: ArrayFunction,
    is_physical: PhysicalPredicate,
    *,
    max_contractions: int = 10,
) -> tuple[np.ndarray, JvpAudit]:
    """Evaluate a centred JVP in scaled coordinates with positivity contraction."""

    state = np.asarray(scaled_state, dtype=float)
    vector = np.asarray(direction, dtype=float)
    if state.shape != vector.shape:
        raise ValueError("scaled_state and direction must have identical shapes")
    if isinstance(max_contractions, bool) or max_contractions < 0:
        raise ValueError("max_contractions must be a non-negative integer")

    vector_norm = float(np.linalg.norm(vector.ravel()))
    if vector_norm == 0.0:
        return np.zeros_like(vector), JvpAudit(0.0, 0.0, 0)

    epsilon_nominal = float(
        np.cbrt(np.finfo(float).eps)
        * (1.0 + np.linalg.norm(state.ravel()))
        / vector_norm
    )
    for contractions in range(max_contractions + 1):
        epsilon = float(np.ldexp(epsilon_nominal, -contractions))
        upper_scaled = state + epsilon * vector
        lower_scaled = state - epsilon * vector
        upper_physical = np.asarray(to_physical(upper_scaled), dtype=float)
        lower_physical = np.asarray(to_physical(lower_scaled), dtype=float)
        upper_is_physical = bool(is_physical(upper_physical))
        lower_is_physical = bool(is_physical(lower_physical))
        if not (upper_is_physical and lower_is_physical):
            continue
        upper_residual = np.asarray(scaled_residual(upper_scaled), dtype=float)
        lower_residual = np.asarray(scaled_residual(lower_scaled), dtype=float)
        derivative = (upper_residual - lower_residual) / (2.0 * epsilon)
        return derivative, JvpAudit(epsilon_nominal, epsilon, contractions)

    raise JvpPerturbationFailure(
        epsilon_nominal=epsilon_nominal, max_contractions=max_contractions
    )


@dataclass(frozen=True)
class JfnkControls:
    """Frozen nonlinear and linear controls for one PTC algebraic solve."""

    newton_tolerance: float = 1.0e-9
    newton_max_iterations: int = 30
    armijo_c1: float = 1.0e-4
    max_backtracks: int = 10
    gmres_rtol: float = 1.0e-4
    gmres_atol: float = 0.0
    gmres_restart: int = 40
    gmres_max_cycles: int = 40
    stagnation_ratio: float = 0.9
    stagnation_count: int = 2


@dataclass(frozen=True)
class GmresAudit:
    """Accounting and convergence evidence for one GMRES invocation."""

    info: int
    callback_residuals: tuple[float, ...]
    inner_iterations: int
    restart_cycles: int
    jvp_calls: int
    matvecs: int
    true_residual_norm: float
    true_residual_limit: float
    true_residual_converged: bool
    retry_after_refresh: bool


@dataclass(frozen=True)
class LineSearchTrial:
    """One positivity-first Armijo trial."""

    alpha: float
    physical: bool
    density_min: float
    pressure_min: float
    scaled_residual_rms: float | None


@dataclass(frozen=True)
class NewtonAudit:
    """One attempted Newton update."""

    iteration: int
    scaled_residual_before: float
    scaled_residual_after: float | None
    reduction_ratio: float | None
    accepted_alpha: float | None
    accepted_density_min: float | None
    accepted_pressure_min: float | None
    gmres_attempts: tuple[GmresAudit, ...]
    line_search_trials: tuple[LineSearchTrial, ...]


@dataclass(frozen=True)
class IluAudit:
    """Location and reason for an ILU construction or refresh."""

    newton_iteration: int
    reason: str


@dataclass(frozen=True)
class JfnkAudit:
    """Complete immutable audit for one JFNK solve."""

    converged: bool
    initial_residual: float
    final_residual: float
    newton_iterations: int
    newton_records: tuple[NewtonAudit, ...]
    ilu_events: tuple[IluAudit, ...]
    gmres_inner_iterations: int
    gmres_restart_cycles: int
    jvp_calls: int
    matvecs: int
    density_min: float
    pressure_min: float


class JfnkFailure(ValueError):
    """Structured terminal failure for one JFNK solve."""

    VALID_CODES = frozenset(
        {
            "gmres_exhausted",
            "line_search_exhausted",
            "newton_exhausted",
            "preconditioner_failure",
            "jvp_perturbation_failure",
            "nonfinite_state",
            "nonphysical_state",
            "unexpected_error",
        }
    )

    def __init__(
        self,
        code: str,
        *,
        audit: JfnkAudit,
        context: dict[str, Any],
        original_reason: Exception | None = None,
    ) -> None:
        if code not in self.VALID_CODES:
            raise ValueError(f"invalid JFNK failure code {code!r}")
        self.code = code
        self.audit = audit
        self.context = dict(context)
        self.original_reason = original_reason
        detail = "" if original_reason is None else f": {type(original_reason).__name__}: {original_reason}"
        super().__init__(f"{code}{detail}")


PreconditionerBuilder = Callable[
    [ArrayFunction, np.ndarray, np.ndarray], LinearOperator
]


def _state_minima(state: np.ndarray, gas: IdealGas) -> tuple[float, float]:
    array = np.asarray(state, dtype=float)
    if array.shape[-1:] != (4,) or array.size == 0:
        return float("nan"), float("nan")
    rho = array[..., 0]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        kinetic = 0.5 * (array[..., 1] ** 2 + array[..., 2] ** 2) / rho
        pressures = (gas.gamma - 1.0) * (array[..., 3] - kinetic)
    density_min = float(np.min(rho)) if rho.size else float("nan")
    pressure_min = float(np.min(pressures)) if pressures.size else float("nan")
    return density_min, pressure_min


def _is_physical_state(state: np.ndarray, gas: IdealGas) -> bool:
    array = np.asarray(state, dtype=float)
    if array.shape[-1:] != (4,) or not np.all(np.isfinite(array)):
        return False
    density_min, pressure_min = _state_minima(array, gas)
    return bool(
        np.isfinite(density_min)
        and np.isfinite(pressure_min)
        and density_min > 0.0
        and pressure_min > 0.0
    )


def solve_scaled_jfnk(
    initial_state: np.ndarray,
    residual: ArrayFunction,
    state_scale: np.ndarray,
    gas: IdealGas,
    controls: JfnkControls,
    preconditioner_builder: PreconditionerBuilder,
    *,
    convergence_target: float | None = None,
) -> tuple[np.ndarray, JfnkAudit]:
    """Solve ``residual(state)=0`` in uniformly scaled conservative variables."""

    state = np.asarray(initial_state, dtype=float).copy()
    scale = np.asarray(state_scale, dtype=float)
    if state.shape != scale.shape:
        raise ValueError("initial_state and state_scale must have identical shapes")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("state_scale must be finite and strictly positive")
    if convergence_target is None:
        nonlinear_target = float(controls.newton_tolerance)
    else:
        nonlinear_target = float(convergence_target)
        if not np.isfinite(nonlinear_target) or nonlinear_target <= 0.0:
            raise ValueError("convergence_target must be finite and positive")

    newton_records: list[NewtonAudit] = []
    ilu_events: list[IluAudit] = []
    total_inner = 0
    total_cycles = 0
    total_jvp = 0
    total_matvecs = 0
    density_min, pressure_min = _state_minima(state, gas)
    trajectory_density_min = density_min
    trajectory_pressure_min = pressure_min
    initial_norm = float("nan")
    current_norm = float("nan")

    def make_audit(converged: bool) -> JfnkAudit:
        return JfnkAudit(
            converged=converged,
            initial_residual=initial_norm,
            final_residual=current_norm,
            newton_iterations=len(
                [record for record in newton_records if record.accepted_alpha is not None]
            ),
            newton_records=tuple(newton_records),
            ilu_events=tuple(ilu_events),
            gmres_inner_iterations=total_inner,
            gmres_restart_cycles=total_cycles,
            jvp_calls=total_jvp,
            matvecs=total_matvecs,
            density_min=trajectory_density_min,
            pressure_min=trajectory_pressure_min,
        )

    def fail(
        code: str,
        *,
        original_reason: Exception | None = None,
        **extra: Any,
    ) -> JfnkFailure:
        context: dict[str, Any] = {
            "newton_iteration": len(newton_records),
            "scaled_residual_rms": current_norm,
            "density_min": density_min,
            "pressure_min": pressure_min,
        }
        context.update(extra)
        return JfnkFailure(
            code,
            audit=make_audit(False),
            context=context,
            original_reason=original_reason,
        )

    if not np.all(np.isfinite(state)):
        raise fail("nonfinite_state")
    if not _is_physical_state(state, gas):
        raise fail("nonphysical_state")

    def scaled_residual_physical(candidate: np.ndarray) -> np.ndarray:
        value = np.asarray(residual(candidate), dtype=float)
        if value.shape != state.shape:
            raise ValueError(
                f"residual must return shape {state.shape}, got {value.shape}"
            )
        if not np.all(np.isfinite(value)):
            raise FloatingPointError("residual returned non-finite values")
        return value / scale

    try:
        current_residual = scaled_residual_physical(state)
    except FloatingPointError as error:
        raise fail("nonfinite_state", original_reason=error) from error
    except Exception as error:
        raise fail("unexpected_error", original_reason=error) from error
    current_norm = float(np.linalg.norm(current_residual.ravel()) / np.sqrt(state.size))
    initial_norm = current_norm

    try:
        preconditioner = preconditioner_builder(
            scaled_residual_physical, state.copy(), scale
        )
        ilu_events.append(IluAudit(newton_iteration=0, reason="attempt_start"))
    except Exception as error:
        raise fail("preconditioner_failure", original_reason=error) from error

    if current_norm <= nonlinear_target:
        return state, make_audit(True)

    slow_updates = 0
    for newton_iteration in range(1, controls.newton_max_iterations + 1):
        scaled_state = state / scale
        right_hand_side = -current_residual.ravel()
        gmres_attempts: list[GmresAudit] = []
        correction_scaled: np.ndarray | None = None

        for linear_attempt in range(2):
            callback_residuals: list[float] = []
            local_jvp = 0
            local_matvecs = 0

            def matvec(vector: np.ndarray) -> np.ndarray:
                nonlocal local_jvp, local_matvecs
                local_matvecs += 1
                local_jvp += 1
                derivative, _ = centered_scaled_jvp(
                    scaled_state,
                    np.asarray(vector, dtype=float).reshape(state.shape),
                    lambda z: scaled_residual_physical(z * scale),
                    lambda z: z * scale,
                    lambda candidate: _is_physical_state(candidate, gas),
                    max_contractions=10,
                )
                return derivative.ravel()

            operator = LinearOperator(
                (state.size, state.size), matvec=matvec, dtype=float
            )

            def callback(value: float) -> None:
                callback_residuals.append(float(value))

            try:
                candidate_correction, info = gmres(
                    operator,
                    right_hand_side,
                    rtol=controls.gmres_rtol,
                    atol=controls.gmres_atol,
                    restart=controls.gmres_restart,
                    maxiter=controls.gmres_max_cycles,
                    M=preconditioner,
                    callback=callback,
                    callback_type="pr_norm",
                )
                true_residual = right_hand_side - operator.matvec(candidate_correction)
            except JvpPerturbationFailure as error:
                total_jvp += local_jvp
                total_matvecs += local_matvecs
                raise fail(
                    "jvp_perturbation_failure",
                    original_reason=error,
                    epsilon_nominal=error.epsilon_nominal,
                    max_contractions=error.max_contractions,
                ) from error
            except Exception as error:
                total_jvp += local_jvp
                total_matvecs += local_matvecs
                raise fail("unexpected_error", original_reason=error) from error

            inner_iterations = len(callback_residuals)
            restart_cycles = (
                ceil(inner_iterations / controls.gmres_restart)
                if inner_iterations
                else 0
            )
            true_norm = float(np.linalg.norm(true_residual))
            true_limit = float(
                max(
                    controls.gmres_atol,
                    controls.gmres_rtol * np.linalg.norm(right_hand_side),
                )
            )
            true_converged = bool(info == 0 and true_norm <= true_limit)
            gmres_attempts.append(
                GmresAudit(
                    info=int(info),
                    callback_residuals=tuple(callback_residuals),
                    inner_iterations=inner_iterations,
                    restart_cycles=restart_cycles,
                    jvp_calls=local_jvp,
                    matvecs=local_matvecs,
                    true_residual_norm=true_norm,
                    true_residual_limit=true_limit,
                    true_residual_converged=true_converged,
                    retry_after_refresh=linear_attempt == 1,
                )
            )
            total_inner += inner_iterations
            total_cycles += restart_cycles
            total_jvp += local_jvp
            total_matvecs += local_matvecs

            if true_converged:
                correction_scaled = np.asarray(candidate_correction, dtype=float).reshape(
                    state.shape
                )
                break
            if linear_attempt == 0:
                try:
                    preconditioner = preconditioner_builder(
                        scaled_residual_physical, state.copy(), scale
                    )
                    ilu_events.append(
                        IluAudit(
                            newton_iteration=newton_iteration,
                            reason="gmres_failure",
                        )
                    )
                except Exception as error:
                    newton_records.append(
                        NewtonAudit(
                            iteration=newton_iteration,
                            scaled_residual_before=current_norm,
                            scaled_residual_after=None,
                            reduction_ratio=None,
                            accepted_alpha=None,
                            accepted_density_min=None,
                            accepted_pressure_min=None,
                            gmres_attempts=tuple(gmres_attempts),
                            line_search_trials=(),
                        )
                    )
                    raise fail("preconditioner_failure", original_reason=error) from error

        if correction_scaled is None:
            newton_records.append(
                NewtonAudit(
                    iteration=newton_iteration,
                    scaled_residual_before=current_norm,
                    scaled_residual_after=None,
                    reduction_ratio=None,
                    accepted_alpha=None,
                    accepted_density_min=None,
                    accepted_pressure_min=None,
                    gmres_attempts=tuple(gmres_attempts),
                    line_search_trials=(),
                )
            )
            raise fail("gmres_exhausted")

        correction = scale * correction_scaled
        trials: list[LineSearchTrial] = []
        accepted_state: np.ndarray | None = None
        accepted_residual: np.ndarray | None = None
        accepted_norm: float | None = None
        accepted_alpha: float | None = None
        accepted_density: float | None = None
        accepted_pressure: float | None = None
        for backtrack in range(controls.max_backtracks + 1):
            alpha = float(np.ldexp(1.0, -backtrack))
            candidate = state + alpha * correction
            candidate_density, candidate_pressure = _state_minima(candidate, gas)
            finite = bool(np.all(np.isfinite(candidate)))
            physical = finite and _is_physical_state(candidate, gas)
            if not physical:
                trials.append(
                    LineSearchTrial(
                        alpha=alpha,
                        physical=False,
                        density_min=candidate_density,
                        pressure_min=candidate_pressure,
                        scaled_residual_rms=None,
                    )
                )
                continue
            try:
                candidate_residual = scaled_residual_physical(candidate)
            except FloatingPointError:
                trials.append(
                    LineSearchTrial(
                        alpha=alpha,
                        physical=True,
                        density_min=candidate_density,
                        pressure_min=candidate_pressure,
                        scaled_residual_rms=float("nan"),
                    )
                )
                continue
            candidate_norm = float(
                np.linalg.norm(candidate_residual.ravel()) / np.sqrt(state.size)
            )
            trials.append(
                LineSearchTrial(
                    alpha=alpha,
                    physical=True,
                    density_min=candidate_density,
                    pressure_min=candidate_pressure,
                    scaled_residual_rms=candidate_norm,
                )
            )
            if candidate_norm <= (1.0 - controls.armijo_c1 * alpha) * current_norm:
                accepted_state = candidate
                accepted_residual = candidate_residual
                accepted_norm = candidate_norm
                accepted_alpha = alpha
                accepted_density = candidate_density
                accepted_pressure = candidate_pressure
                break

        if accepted_state is None or accepted_residual is None or accepted_norm is None:
            newton_records.append(
                NewtonAudit(
                    iteration=newton_iteration,
                    scaled_residual_before=current_norm,
                    scaled_residual_after=None,
                    reduction_ratio=None,
                    accepted_alpha=None,
                    accepted_density_min=None,
                    accepted_pressure_min=None,
                    gmres_attempts=tuple(gmres_attempts),
                    line_search_trials=tuple(trials),
                )
            )
            raise fail("line_search_exhausted")

        previous_norm = current_norm
        reduction_ratio = accepted_norm / previous_norm
        state = accepted_state
        current_residual = accepted_residual
        current_norm = accepted_norm
        density_min = float(accepted_density)
        pressure_min = float(accepted_pressure)
        trajectory_density_min = min(trajectory_density_min, density_min)
        trajectory_pressure_min = min(trajectory_pressure_min, pressure_min)
        newton_records.append(
            NewtonAudit(
                iteration=newton_iteration,
                scaled_residual_before=previous_norm,
                scaled_residual_after=current_norm,
                reduction_ratio=reduction_ratio,
                accepted_alpha=accepted_alpha,
                accepted_density_min=density_min,
                accepted_pressure_min=pressure_min,
                gmres_attempts=tuple(gmres_attempts),
                line_search_trials=tuple(trials),
            )
        )

        if reduction_ratio > controls.stagnation_ratio:
            slow_updates += 1
        else:
            slow_updates = 0

        if current_norm <= nonlinear_target:
            return state, make_audit(True)

        if slow_updates >= controls.stagnation_count:
            try:
                preconditioner = preconditioner_builder(
                    scaled_residual_physical, state.copy(), scale
                )
                ilu_events.append(
                    IluAudit(
                        newton_iteration=newton_iteration,
                        reason="stagnation",
                    )
                )
                slow_updates = 0
            except Exception as error:
                raise fail("preconditioner_failure", original_reason=error) from error

    raise fail("newton_exhausted")
