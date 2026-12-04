"""Uncommitted positivity-aware SSP-RK3 trial and timestep backtracking."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from solver.core.euler import IdealGas, pressure


@dataclass(frozen=True)
class Ssprk3Trial:
    """Result of evaluating one complete SSP-RK3 trial."""

    accepted: bool
    state: np.ndarray | None
    failure_stage: int | None


@dataclass(frozen=True)
class BacktrackResult:
    """Result of common positivity backtracking for one accepted step attempt."""

    accepted: bool
    state: np.ndarray | None
    status: str
    accepted_dt: float | None
    rejected_trials: int
    provisional_next_dt: float | None
    effective_dt: float | None


def _is_physical(candidate: np.ndarray, gas: IdealGas) -> bool:
    try:
        values = np.asarray(candidate)
        if not np.all(np.isfinite(values)):
            return False
        if np.any(values[..., 0] <= 0.0):
            return False
        return bool(np.all(np.isfinite(pressure(values, gas))) and np.all(pressure(values, gas) > 0.0))
    except (TypeError, ValueError, IndexError):
        return False


def evaluate_ssprk3_trial(
    state: np.ndarray,
    rhs: Callable[[np.ndarray], np.ndarray],
    gas: IdealGas,
    dt: float,
) -> Ssprk3Trial:
    """Evaluate all SSP-RK3 candidates without modifying ``state``.

    Exceptions raised by the caller-provided ``rhs`` are deliberately not
    intercepted, so programming errors remain visible to the caller.
    """

    u0 = np.array(state, copy=True)
    if not _is_physical(u0, gas):
        return Ssprk3Trial(False, None, 0)

    u1 = u0 + dt * rhs(u0)
    if not _is_physical(u1, gas):
        return Ssprk3Trial(False, None, 1)

    u2 = 0.75 * u0 + 0.25 * (u1 + dt * rhs(u1))
    if not _is_physical(u2, gas):
        return Ssprk3Trial(False, None, 2)

    u3 = u0 / 3.0 + 2.0 * (u2 + dt * rhs(u2)) / 3.0
    if not _is_physical(u3, gas):
        return Ssprk3Trial(False, None, 3)
    return Ssprk3Trial(True, u3, None)


def backtrack_ssprk3_step(
    state: np.ndarray,
    rhs: Callable[[np.ndarray], np.ndarray],
    gas: IdealGas,
    dt_cap: float,
    initial_dt_try: float | None = None,
) -> BacktrackResult:
    """Try SSP-RK3 at a capped timestep, halving after each rejection."""

    if not np.isfinite(dt_cap) or dt_cap <= 0.0:
        raise ValueError("dt_cap must be finite and positive")
    dt_try = dt_cap if initial_dt_try is None else initial_dt_try
    if not np.isfinite(dt_try) or dt_try <= 0.0 or dt_try > dt_cap:
        raise ValueError("initial_dt_try must be finite, positive, and no greater than dt_cap")

    for rejected_trials in range(20):
        trial = evaluate_ssprk3_trial(state, rhs, gas, dt_try)
        if trial.accepted:
            return BacktrackResult(
                accepted=True,
                state=trial.state,
                status="ACCEPTED",
                accepted_dt=dt_try,
                rejected_trials=rejected_trials,
                provisional_next_dt=1.25 * dt_try,
                effective_dt=dt_try,
            )
        if rejected_trials < 19:
            dt_try *= 0.5

    return BacktrackResult(
        accepted=False,
        state=None,
        status="FAILED_POSITIVITY_BACKTRACK",
        accepted_dt=None,
        rejected_trials=20,
        provisional_next_dt=None,
        effective_dt=None,
    )
