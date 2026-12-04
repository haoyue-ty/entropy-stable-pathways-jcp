"""Adapters for the unbounded-Mach cross-mode flux."""

from functools import partial

import numpy as np

from solver.cases.normal_shock import NormalShockMethod
from solver.fluxes.unbounded_cross_mode import (
    unbounded_cross_mode_dissipation,
    unbounded_cross_mode_flux_with_diagnostics,
)


def _nonnegative_parameter(value: object, name: str) -> float:
    try:
        parameter = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite non-negative scalar") from error
    if not np.isfinite(parameter) or parameter < 0.0:
        raise ValueError(f"{name} must be a finite non-negative scalar")
    return parameter


def make_unbounded_method(name: str, q_aa: float, q_at: float) -> NormalShockMethod:
    """Bind one unbounded-Mach parameter choice to the normal-shock interface."""

    q_aa = _nonnegative_parameter(q_aa, "q_aa")
    q_at = _nonnegative_parameter(q_at, "q_at")
    return NormalShockMethod(
        name=name,
        q_aa=q_aa,
        q_at=q_at,
        flux_with_diagnostics=partial(
            unbounded_cross_mode_flux_with_diagnostics,
            q_aa=q_aa,
            q_at=q_at,
        ),
        dissipation=partial(
            unbounded_cross_mode_dissipation,
            q_aa=q_aa,
            q_at=q_at,
        ),
    )
