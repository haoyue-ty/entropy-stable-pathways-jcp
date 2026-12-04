"""Stage-guarded explicit SSP-RK3 pseudo-time stepping."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from solver.core.euler import IdealGas, assert_physical


class Ssprk3StepFailure(ValueError):
    """Raised when an SSP-RK3 input or intermediate state is invalid."""


def _validate_stage(state: np.ndarray, gas: IdealGas, stage: int, pseudo_time: float) -> None:
    try:
        if np.any(~np.isfinite(state)):
            raise ValueError("state contains nonfinite entries")
        assert_physical(state, gas)
    except Exception as exc:
        raise Ssprk3StepFailure(
            f"invalid SSP-RK3 state at stage={stage}, pseudo-time={pseudo_time}: {exc}"
        ) from exc


def advance_ssprk3_step(
    state: np.ndarray,
    rhs: Callable[[np.ndarray], np.ndarray],
    gas: IdealGas,
    dt: float,
    pseudo_time: float,
) -> np.ndarray:
    """Advance one explicit SSP-RK3 step with physical-state stage guards."""

    if not np.isfinite(dt) or dt <= 0.0:
        raise Ssprk3StepFailure(f"invalid SSP-RK3 state at stage=0, pseudo-time={pseudo_time}: dt must be finite and positive")
    if not np.isfinite(pseudo_time):
        raise Ssprk3StepFailure(f"invalid SSP-RK3 state at stage=0, pseudo-time={pseudo_time}: pseudo-time must be finite")

    try:
        state = np.asarray(state, dtype=float)
    except Exception as exc:
        raise Ssprk3StepFailure(
            f"invalid SSP-RK3 state at stage=0, pseudo-time={pseudo_time}: {exc}"
        ) from exc
    _validate_stage(state, gas, 0, pseudo_time)

    rhs_1 = rhs(state)
    try:
        u1 = state + dt * rhs_1
    except Exception as exc:
        raise Ssprk3StepFailure(
            f"invalid SSP-RK3 state at stage=1, pseudo-time={pseudo_time}: {exc}"
        ) from exc
    _validate_stage(u1, gas, 1, pseudo_time)

    rhs_2 = rhs(u1)
    try:
        u2 = 0.75 * state + 0.25 * (u1 + dt * rhs_2)
    except Exception as exc:
        raise Ssprk3StepFailure(
            f"invalid SSP-RK3 state at stage=2, pseudo-time={pseudo_time}: {exc}"
        ) from exc
    _validate_stage(u2, gas, 2, pseudo_time)

    rhs_3 = rhs(u2)
    try:
        u3 = state / 3.0 + 2.0 * (u2 + dt * rhs_3) / 3.0
    except Exception as exc:
        raise Ssprk3StepFailure(
            f"invalid SSP-RK3 state at stage=3, pseudo-time={pseudo_time}: {exc}"
        ) from exc
    _validate_stage(u3, gas, 3, pseudo_time)
    return u3
