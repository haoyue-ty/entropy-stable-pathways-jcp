"""One-layer Cartesian ghost-cell boundary conditions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from solver.core.euler import IdealGas, primitive_to_conservative


_VALID_KINDS = frozenset({"periodic", "inflow", "outflow", "slip_wall"})


@dataclass(frozen=True)
class Boundary:
    """A boundary type, with primitive state required only for inflow."""

    kind: str
    primitive: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"unsupported boundary kind {self.kind!r}")
        if self.kind == "inflow" and self.primitive is None:
            raise ValueError("inflow boundary requires a primitive state")
        if self.kind != "inflow" and self.primitive is not None:
            raise ValueError("only an inflow boundary may provide a primitive state")


@dataclass(frozen=True)
class BoundarySet:
    """Boundary conditions at the lower and upper x/y Cartesian edges."""

    x_lower: Boundary
    x_upper: Boundary
    y_lower: Boundary
    y_upper: Boundary

    @classmethod
    def periodic(cls) -> "BoundarySet":
        periodic = Boundary("periodic")
        return cls(periodic, periodic, periodic, periodic)


def _inflow_values(boundary: Boundary, count: int, gas: IdealGas) -> np.ndarray:
    assert boundary.primitive is not None
    conservative = primitive_to_conservative(np.asarray(boundary.primitive, dtype=float), gas)
    return np.broadcast_to(conservative, (count, 4)).copy()


def _apply_x_edge(
    ghosted: np.ndarray, state: np.ndarray, boundary: Boundary, lower: bool, gas: IdealGas
) -> None:
    target = 0 if lower else -1
    interior = 0 if lower else -1
    opposite = -1 if lower else 0
    if boundary.kind == "periodic":
        values = state[:, opposite]
    elif boundary.kind == "outflow":
        values = state[:, interior]
    elif boundary.kind == "inflow":
        values = _inflow_values(boundary, state.shape[0], gas)
    else:
        values = state[:, interior].copy()
        values[..., 1] *= -1.0
    ghosted[1:-1, target] = values


def _apply_y_edge(
    ghosted: np.ndarray, state: np.ndarray, boundary: Boundary, lower: bool, gas: IdealGas
) -> None:
    target = 0 if lower else -1
    interior = 0 if lower else -1
    opposite = -1 if lower else 0
    if boundary.kind == "periodic":
        values = state[opposite, :]
    elif boundary.kind == "outflow":
        values = state[interior, :]
    elif boundary.kind == "inflow":
        values = _inflow_values(boundary, state.shape[1], gas)
    else:
        values = state[interior, :].copy()
        values[..., 2] *= -1.0
    ghosted[target, 1:-1] = values


def with_ghost_cells(state: np.ndarray, boundaries: BoundarySet, gas: IdealGas) -> np.ndarray:
    """Return a copy of a ``(ny, nx, 4)`` state padded by one ghost layer."""

    state = np.asarray(state, dtype=float)
    if state.ndim != 3 or state.shape[-1] != 4:
        raise ValueError("state must have shape (ny, nx, 4)")
    ny, nx, _ = state.shape
    ghosted = np.empty((ny + 2, nx + 2, 4), dtype=float)
    ghosted[1:-1, 1:-1] = state
    _apply_x_edge(ghosted, state, boundaries.x_lower, lower=True, gas=gas)
    _apply_x_edge(ghosted, state, boundaries.x_upper, lower=False, gas=gas)
    _apply_y_edge(ghosted, state, boundaries.y_lower, lower=True, gas=gas)
    _apply_y_edge(ghosted, state, boundaries.y_upper, lower=False, gas=gas)
    return ghosted
