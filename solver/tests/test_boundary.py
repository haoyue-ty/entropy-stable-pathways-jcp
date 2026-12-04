import numpy as np
import pytest

from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.euler import IdealGas, primitive_to_conservative
from solver.core.mesh import CartesianMesh


def _physical_grid(ny: int, nx: int, gas: IdealGas) -> np.ndarray:
    primitive = np.empty((ny, nx, 4))
    primitive[..., 0] = 1.0 + np.arange(nx)[None, :] * 0.1
    primitive[..., 1] = 0.5
    primitive[..., 2] = -0.25
    primitive[..., 3] = 1.0
    return primitive_to_conservative(primitive, gas)


def test_mesh_reports_uniform_cell_spacing():
    mesh = CartesianMesh(nx=4, ny=3, xlim=(0.0, 2.0), ylim=(-1.0, 2.0))

    assert mesh.dx == pytest.approx(0.5)
    assert mesh.dy == pytest.approx(1.0)
    assert mesh.shape == (3, 4)


def test_periodic_boundaries_copy_opposite_interior_cells():
    gas = IdealGas()
    state = _physical_grid(ny=3, nx=4, gas=gas)

    ghosted = with_ghost_cells(state, BoundarySet.periodic(), gas)

    np.testing.assert_allclose(ghosted[1:-1, 0], state[:, -1])
    np.testing.assert_allclose(ghosted[1:-1, -1], state[:, 0])
    np.testing.assert_allclose(ghosted[0, 1:-1], state[-1, :])
    np.testing.assert_allclose(ghosted[-1, 1:-1], state[0, :])


def test_inflow_and_outflow_fill_expected_ghost_values():
    gas = IdealGas()
    state = _physical_grid(ny=2, nx=3, gas=gas)
    inflow = np.array([2.0, 0.25, 0.0, 1.5])
    boundaries = BoundarySet(
        x_lower=Boundary("inflow", inflow),
        x_upper=Boundary("outflow"),
        y_lower=Boundary("periodic"),
        y_upper=Boundary("periodic"),
    )

    ghosted = with_ghost_cells(state, boundaries, gas)

    expected_inflow = primitive_to_conservative(inflow, gas)
    np.testing.assert_allclose(ghosted[1:-1, 0], np.broadcast_to(expected_inflow, (2, 4)))
    np.testing.assert_allclose(ghosted[1:-1, -1], state[:, -1])


def test_slip_wall_reflects_only_normal_momentum():
    gas = IdealGas()
    state = _physical_grid(ny=2, nx=3, gas=gas)
    x_wall = BoundarySet(
        x_lower=Boundary("slip_wall"),
        x_upper=Boundary("outflow"),
        y_lower=Boundary("periodic"),
        y_upper=Boundary("periodic"),
    )
    y_wall = BoundarySet(
        x_lower=Boundary("periodic"),
        x_upper=Boundary("periodic"),
        y_lower=Boundary("slip_wall"),
        y_upper=Boundary("outflow"),
    )

    x_ghosted = with_ghost_cells(state, x_wall, gas)
    y_ghosted = with_ghost_cells(state, y_wall, gas)

    np.testing.assert_allclose(x_ghosted[1:-1, 0, [0, 2, 3]], state[:, 0, [0, 2, 3]])
    np.testing.assert_allclose(x_ghosted[1:-1, 0, 1], -state[:, 0, 1])
    np.testing.assert_allclose(y_ghosted[0, 1:-1, [0, 1, 3]], state[0, :, [0, 1, 3]])
    np.testing.assert_allclose(y_ghosted[0, 1:-1, 2], -state[0, :, 2])
