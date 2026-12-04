import numpy as np

from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.fluxes.hlle import hlle_flux


def _states(gas: IdealGas):
    left = primitive_to_conservative(np.array([1.0, 0.75, -0.2, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.4, -0.25, 0.3, 0.35]), gas)
    return left, right


def test_hlle_equals_physical_flux_for_equal_states():
    gas = IdealGas()
    left, _ = _states(gas)
    normal = np.array([0.6, 0.8])

    np.testing.assert_allclose(hlle_flux(left, left, normal, gas), normal_flux(left, normal, gas))


def test_hlle_is_antisymmetric_under_normal_reversal_and_state_swap():
    gas = IdealGas()
    left, right = _states(gas)
    normal = np.array([0.6, 0.8])

    np.testing.assert_allclose(hlle_flux(left, right, normal, gas), -hlle_flux(right, left, -normal, gas))
