import numpy as np

from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.fluxes.rusanov import rusanov_flux


def _constant_state(mesh: CartesianMesh, gas: IdealGas) -> np.ndarray:
    cell = primitive_to_conservative(np.array([1.2, 0.7, -0.3, 1.1]), gas)
    return np.broadcast_to(cell, mesh.shape + (4,)).copy()


def test_rusanov_flux_equals_physical_flux_for_equal_states():
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.2, 0.7, -0.3, 1.1]), gas)
    normal = np.array([1.0, 0.0])

    np.testing.assert_allclose(rusanov_flux(state, state, normal, gas), normal_flux(state, normal, gas))


def test_constant_periodic_field_has_zero_rhs_in_1d_and_2d():
    gas = IdealGas()
    boundaries = BoundarySet.periodic()
    one_dimensional = CartesianMesh(nx=7, ny=1)
    two_dimensional = CartesianMesh(nx=7, ny=5)

    one_d_rhs = finite_volume_rhs(_constant_state(one_dimensional, gas), one_dimensional, boundaries, rusanov_flux, gas)
    two_d_rhs = finite_volume_rhs(_constant_state(two_dimensional, gas), two_dimensional, boundaries, rusanov_flux, gas)

    np.testing.assert_allclose(one_d_rhs, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(two_d_rhs, 0.0, atol=1.0e-14)
