import numpy as np
import pytest

from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, assert_physical, primitive_to_conservative
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import advance_ssp_rk3
from solver.fluxes.rusanov import rusanov_flux


def _uniform_state(mesh: CartesianMesh, gas: IdealGas) -> np.ndarray:
    cell = primitive_to_conservative(np.array([1.2, 0.7, -0.3, 1.1]), gas)
    return np.broadcast_to(cell, mesh.shape + (4,)).copy()


def test_ssp_rk3_preserves_a_2d_periodic_constant_state():
    gas = IdealGas()
    mesh = CartesianMesh(nx=7, ny=5)
    initial = _uniform_state(mesh, gas)

    final, history = advance_ssp_rk3(initial, 0.15, mesh, BoundarySet.periodic(), rusanov_flux, gas, cfl=0.4)

    np.testing.assert_allclose(final, initial, atol=1.0e-13)
    assert history.times[-1] == pytest.approx(0.15)


def test_periodic_contact_advection_conserves_global_quantities():
    gas = IdealGas()
    mesh = CartesianMesh(nx=80, ny=1)
    x = (np.arange(mesh.nx) + 0.5) * mesh.dx
    primitive = np.zeros((1, mesh.nx, 4))
    primitive[..., 0] = 1.0 + 0.2 * np.exp(-((x - 0.25) / 0.05) ** 2)
    primitive[..., 1] = 0.5
    primitive[..., 2] = 0.0
    primitive[..., 3] = 1.0
    initial = primitive_to_conservative(primitive, gas)

    final, history = advance_ssp_rk3(initial, 0.1, mesh, BoundarySet.periodic(), rusanov_flux, gas, cfl=0.4)

    assert_physical(final, gas)
    np.testing.assert_allclose(history.conserved[0], history.conserved[-1], rtol=0.0, atol=1.0e-12)
    assert np.argmax(final[0, :, 0]) >= np.argmax(initial[0, :, 0]) + 2


def test_integrator_rejects_nonphysical_runge_kutta_stage():
    gas = IdealGas()
    mesh = CartesianMesh(nx=2, ny=1)
    primitive = np.array([[[1.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 1.0]]])
    initial = primitive_to_conservative(primitive, gas)

    def destructive_flux(left, right, normal, gas):
        return 100.0 * left

    with pytest.raises(ValueError, match="density|pressure"):
        advance_ssp_rk3(initial, 0.01, mesh, BoundarySet.periodic(), destructive_flux, gas, cfl=0.4)
