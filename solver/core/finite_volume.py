"""First-order Cartesian finite-volume spatial operator."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from solver.core.boundary import BoundarySet, with_ghost_cells
from solver.core.euler import IdealGas
from solver.core.mesh import CartesianMesh

NumericalFlux = Callable[[np.ndarray, np.ndarray, np.ndarray, IdealGas], np.ndarray]


def finite_volume_rhs(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    flux: NumericalFlux,
    gas: IdealGas,
) -> np.ndarray:
    """Return the first-order finite-volume Euler RHS for cell-centered state data."""

    state = np.asarray(state, dtype=float)
    if state.shape != mesh.shape + (4,):
        raise ValueError(f"state must have shape {mesh.shape + (4,)}, got {state.shape}")
    ghosted = with_ghost_cells(state, boundaries, gas)
    x_flux = flux(ghosted[1:-1, :-1], ghosted[1:-1, 1:], np.array([1.0, 0.0]), gas)
    rhs = -(x_flux[:, 1:] - x_flux[:, :-1]) / mesh.dx
    if mesh.ny > 1:
        y_flux = flux(ghosted[:-1, 1:-1], ghosted[1:, 1:-1], np.array([0.0, 1.0]), gas)
        rhs -= (y_flux[1:, :] - y_flux[:-1, :]) / mesh.dy
    return rhs
