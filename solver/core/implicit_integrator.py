"""Fixed-step backward-Euler integration with matrix-free Newton--GMRES."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.sparse.linalg import spilu

from solver.core.euler import IdealGas, assert_physical


Rhs = Callable[[np.ndarray], np.ndarray]

DEFAULT_NEWTON_TOLERANCE = 1.0e-9
DEFAULT_NEWTON_RTOL = DEFAULT_NEWTON_TOLERANCE
DEFAULT_NEWTON_MAXITER = 12
DEFAULT_GMRES_MAXITER = 80


@dataclass
class ImplicitHistory:
    """Accepted fixed steps and nonlinear/linear iteration counts."""

    times: list[float] = field(default_factory=list)
    newton_iterations: list[int] = field(default_factory=list)
    gmres_iterations: list[int] = field(default_factory=list)
    residual_norms: list[float] = field(default_factory=list)


class ImplicitStepFailure(ValueError):
    """Structured failure context for one entered Backward-Euler time step."""

    def __init__(
        self,
        *,
        history: ImplicitHistory,
        failed_step: int,
        newton_iteration: int,
        gmres_inner_iterations_current: int,
        gmres_inner_iterations_total: int,
        scaled_residual_rms: float,
        failure_phase: str,
        step_accepted: bool,
        original_reason: Exception,
    ) -> None:
        self.history = history
        self.failed_step = failed_step
        self.newton_iteration = newton_iteration
        self.gmres_inner_iterations_current = gmres_inner_iterations_current
        self.gmres_inner_iterations_total = gmres_inner_iterations_total
        self.scaled_residual_rms = scaled_residual_rms
        self.failure_phase = failure_phase
        self.step_accepted = step_accepted
        self.original_reason = original_reason
        super().__init__(
            f"Backward Euler failed during {failure_phase} at step {failed_step}, "
            f"step_accepted={step_accepted}, Newton iteration "
            f"{newton_iteration}, GMRES inner iterations "
            f"{gmres_inner_iterations_current} current/{gmres_inner_iterations_total} total, "
            f"scaled residual RMS={scaled_residual_rms:.3e}: "
            f"{type(original_reason).__name__}: {original_reason}"
        )


def _residual(state: np.ndarray, old_state: np.ndarray, dt: float, rhs: Rhs) -> np.ndarray:
    value = np.asarray(rhs(state), dtype=float)
    if value.shape != state.shape:
        raise ValueError(f"rhs must return shape {state.shape}, got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError("rhs returned non-finite values")
    return state - old_state - dt * value


def build_checkerboard_block_jacobi(
    scaled_residual: Callable[[np.ndarray], np.ndarray], state: np.ndarray, component_scale: np.ndarray
) -> LinearOperator:
    """Build a four-variable cell-block Jacobi inverse by colored differences."""

    if state.ndim != 3 or state.shape[-1] != 4:
        raise ValueError("block-Jacobi state must have shape (ny, nx, 4)")
    if component_scale.shape != state.shape:
        raise ValueError("component_scale must match state shape")
    ny, nx, variables = state.shape
    yy, xx = np.indices((ny, nx))
    blocks = np.empty((ny, nx, variables, variables))
    epsilon = np.cbrt(np.finfo(float).eps) * (1.0 + np.linalg.norm((state / component_scale).ravel()))
    for parity in (0, 1):
        mask = (yy + xx) % 2 == parity
        for variable in range(variables):
            perturbation = np.zeros_like(state)
            perturbation[..., variable] = epsilon * component_scale[..., variable] * mask
            upper = scaled_residual(state + perturbation)
            lower = scaled_residual(state - perturbation)
            blocks[mask, :, variable] = ((upper - lower) / (2.0 * epsilon))[mask]
    if np.any(np.abs(np.linalg.det(blocks)) < 1.0e-14):
        raise ValueError("block-Jacobi preconditioner is singular")
    inverse = np.linalg.inv(blocks)

    def matvec(vector: np.ndarray) -> np.ndarray:
        reshaped = np.asarray(vector, dtype=float).reshape(state.shape)
        return np.einsum("...ij,...j->...i", inverse, reshaped).ravel()

    return LinearOperator((state.size, state.size), matvec=matvec, dtype=float)


def assemble_colored_sparse_jacobian(
    scaled_residual: Callable[[np.ndarray], np.ndarray],
    state: np.ndarray,
    component_scale: np.ndarray,
    *,
    central: bool = False,
) -> csr_matrix:
    """Assemble a periodic five-point Jacobian using a 4-by-4 coloring.

    ``central=True`` uses paired residual evaluations.  It costs twice as many
    flux evaluations but reduces the finite-difference truncation error needed
    by a tightly converged global Newton solve.
    """

    if state.ndim != 3 or state.shape[-1] != 4:
        raise ValueError("colored Jacobian state must have shape (ny, nx, 4)")
    if component_scale.shape != state.shape:
        raise ValueError("component_scale must match state shape")
    ny, nx, variables = state.shape
    base = scaled_residual(state)
    difference_scale = np.cbrt(np.finfo(float).eps) if central else np.sqrt(np.finfo(float).eps)
    epsilon = difference_scale * (1.0 + np.linalg.norm((state / component_scale).ravel()))
    row_parts: list[np.ndarray] = []
    column_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    component_rows = np.arange(variables)
    offsets = [(0, 0)]
    if ny > 1:
        offsets.append((-1, 0))
    if ny > 2:
        offsets.append((1, 0))
    if nx > 1:
        offsets.append((0, -1))
    if nx > 2:
        offsets.append((0, 1))

    for color_i in range(4):
        for color_j in range(4):
            source_i, source_j = np.where((np.indices((ny, nx))[0] % 4 == color_i) & (np.indices((ny, nx))[1] % 4 == color_j))
            if source_i.size == 0:
                continue
            source_flat = source_i * nx + source_j
            for variable in range(variables):
                perturbation = np.zeros_like(state)
                perturbation[source_i, source_j, variable] = epsilon * component_scale[source_i, source_j, variable]
                if central:
                    derivative = (scaled_residual(state + perturbation) - scaled_residual(state - perturbation)) / (2.0 * epsilon)
                else:
                    derivative = (scaled_residual(state + perturbation) - base) / epsilon
                columns = np.repeat(source_flat * variables + variable, variables)
                for offset_i, offset_j in offsets:
                    target_i = (source_i + offset_i) % ny
                    target_j = (source_j + offset_j) % nx
                    target_flat = target_i * nx + target_j
                    rows = (target_flat[:, None] * variables + component_rows).ravel()
                    row_parts.append(rows)
                    column_parts.append(columns)
                    value_parts.append(derivative[target_i, target_j].ravel())
    return coo_matrix(
        (np.concatenate(value_parts), (np.concatenate(row_parts), np.concatenate(column_parts))),
        shape=(state.size, state.size),
    ).tocsr()


def build_sparse_ilu_preconditioner(
    scaled_residual: Callable[[np.ndarray], np.ndarray], state: np.ndarray, component_scale: np.ndarray
) -> LinearOperator:
    """Return an ILU inverse of the colored sparse Jacobian approximation."""

    matrix = assemble_colored_sparse_jacobian(scaled_residual, state, component_scale)
    try:
        factorization = spilu(matrix.tocsc(), drop_tol=0.0, fill_factor=20.0, permc_spec="COLAMD")
    except RuntimeError as error:
        raise ValueError("sparse ILU preconditioner failed") from error
    return LinearOperator(matrix.shape, matvec=factorization.solve, dtype=float)


def advance_backward_euler_jfnk(
    initial_state: np.ndarray,
    final_time: float,
    steps: int,
    rhs: Rhs,
    gas: IdealGas,
    *,
    newton_tolerance: float | None = None,
    newton_maxiter: int = DEFAULT_NEWTON_MAXITER,
    gmres_maxiter: int = DEFAULT_GMRES_MAXITER,
    on_accepted_step: Callable[[np.ndarray, ImplicitHistory], None] | None = None,
    newton_rtol: float | None = None,
) -> tuple[np.ndarray, ImplicitHistory]:
    """Advance a physical Euler state with fixed-step BE and JFNK.

    The nonlinear residual is ``U-U_old-dt*rhs(U)``. ``newton_tolerance`` is
    the absolute RMS tolerance of that residual after component scaling;
    ``newton_rtol`` is its deprecated compatibility alias. ``gmres_maxiter``
    is SciPy's restart-cycle limit for each linear solve, while each accepted
    history entry in ``gmres_iterations`` is the summed inner callback count
    across the Newton step's linear solves. A candidate state is accepted only
    if it is physical and strictly lowers the residual norm. No physical
    time-step retry or state repair is performed.
    """

    if final_time < 0.0:
        raise ValueError("final_time must be non-negative")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    try:
        preferred_tolerance = (
            None if newton_tolerance is None else float(newton_tolerance)
        )
        legacy_tolerance = None if newton_rtol is None else float(newton_rtol)
    except (TypeError, ValueError) as error:
        raise ValueError("newton_tolerance must lie in (0, 1)") from error
    if (
        preferred_tolerance is not None
        and legacy_tolerance is not None
        and preferred_tolerance != legacy_tolerance
    ):
        raise ValueError("newton_tolerance and newton_rtol conflict")
    effective_newton_tolerance = (
        preferred_tolerance
        if preferred_tolerance is not None
        else legacy_tolerance
        if legacy_tolerance is not None
        else DEFAULT_NEWTON_TOLERANCE
    )
    if not 0.0 < effective_newton_tolerance < 1.0:
        raise ValueError("newton_tolerance must lie in (0, 1)")
    if newton_maxiter < 1 or gmres_maxiter < 1:
        raise ValueError("iteration limits must be positive")

    state = np.asarray(initial_state, dtype=float).copy()
    assert_physical(state, gas)
    dt = final_time / steps
    history = ImplicitHistory(times=[0.0])
    central_difference_scale = np.cbrt(np.finfo(float).eps)

    for step in range(steps):
        newton_iteration = 0
        gmres_total = 0
        gmres_current = [0]
        gmres_in_progress = False
        residual_norm = np.nan
        failure_phase = "initial_residual"
        step_accepted = False
        try:
            old_state = state.copy()
            iterate = old_state.copy()
            component_scale = np.maximum(np.abs(old_state), 1.0)

            def scaled_residual(candidate: np.ndarray) -> np.ndarray:
                return _residual(candidate, old_state, dt, rhs) / component_scale

            residual = scaled_residual(iterate)
            residual_norm = float(np.linalg.norm(residual.ravel()) / np.sqrt(residual.size))
            accepted = False
            failure_phase = "preconditioner"
            preconditioner = build_sparse_ilu_preconditioner(
                scaled_residual, old_state, component_scale
            )

            for newton_iteration in range(newton_maxiter + 1):
                failure_phase = "newton"
                if residual_norm <= effective_newton_tolerance:
                    state = iterate
                    history.newton_iterations.append(newton_iteration)
                    history.gmres_iterations.append(gmres_total)
                    history.residual_norms.append(residual_norm)
                    history.times.append((step + 1) * dt)
                    step_accepted = True
                    if on_accepted_step is not None:
                        failure_phase = "accepted_step_callback"
                        on_accepted_step(state.copy(), history)
                    accepted = True
                    break
                if newton_iteration == newton_maxiter:
                    break

                base_residual = residual.copy()
                scaled_state_norm = float(np.linalg.norm((iterate / component_scale).ravel()))
                size = iterate.size

                def matvec(vector: np.ndarray) -> np.ndarray:
                    direction = np.asarray(vector, dtype=float).reshape(iterate.shape)
                    direction_norm = float(np.linalg.norm(vector))
                    if direction_norm == 0.0:
                        return np.zeros(size)
                    epsilon = central_difference_scale * (1.0 + scaled_state_norm) / direction_norm
                    perturbation = epsilon * component_scale * direction
                    upper = scaled_residual(iterate + perturbation)
                    lower = scaled_residual(iterate - perturbation)
                    return ((upper - lower) / (2.0 * epsilon)).ravel()

                operator = LinearOperator((size, size), matvec=matvec, dtype=float)
                gmres_current[0] = 0

                def count_iteration(_: float) -> None:
                    gmres_current[0] += 1

                linear_rtol = max(1.0e-3, min(1.0e-2, 0.1 * residual_norm))
                failure_phase = "gmres"
                gmres_in_progress = True
                correction, info = gmres(
                    operator,
                    -base_residual.ravel(),
                    rtol=linear_rtol,
                    atol=0.0,
                    maxiter=gmres_maxiter,
                    M=preconditioner,
                    callback=count_iteration,
                    callback_type="pr_norm",
                )
                gmres_in_progress = False
                gmres_total += gmres_current[0]
                if info != 0:
                    raise ValueError(
                        f"GMRES failed at time step {(step + 1) * dt:.16g}: info={info}"
                    )

                correction = component_scale * correction.reshape(iterate.shape)
                failure_phase = "line_search"
                step_scale = 1.0
                for _ in range(5):
                    candidate = iterate + step_scale * correction
                    try:
                        assert_physical(candidate, gas)
                    except ValueError:
                        step_scale *= 0.5
                        continue
                    candidate_residual = scaled_residual(candidate)
                    candidate_norm = float(
                        np.linalg.norm(candidate_residual.ravel()) / np.sqrt(candidate_residual.size)
                    )
                    if candidate_norm < residual_norm:
                        iterate = candidate
                        residual = candidate_residual
                        residual_norm = candidate_norm
                        break
                    step_scale *= 0.5
                else:
                    raise ValueError(
                        f"Newton line search failed at time step {(step + 1) * dt:.16g}"
                    )

            if not accepted:
                failure_phase = "newton"
                raise ValueError(f"Newton failed at time step {(step + 1) * dt:.16g}")
        except ImplicitStepFailure:
            raise
        except Exception as error:
            total_iterations = gmres_total + (gmres_current[0] if gmres_in_progress else 0)
            raise ImplicitStepFailure(
                history=history,
                failed_step=step + 1,
                newton_iteration=newton_iteration,
                gmres_inner_iterations_current=gmres_current[0],
                gmres_inner_iterations_total=total_iterations,
                scaled_residual_rms=residual_norm,
                failure_phase=failure_phase,
                step_accepted=step_accepted,
                original_reason=error,
            ) from error

    return state, history
