import numpy as np

from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.fluxes.hllc import hllc_flux
from solver.fluxes.hlle import hlle_flux


def test_hllc_equals_physical_flux_for_equal_states():
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.0, 0.7, -0.2, 1.0]), gas)
    normal = np.array([0.6, 0.8])

    np.testing.assert_allclose(hllc_flux(state, state, normal, gas), normal_flux(state, normal, gas))


def test_hllc_is_antisymmetric_under_normal_reversal_and_state_swap():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.75, -0.2, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.4, -0.25, 0.3, 0.35]), gas)
    normal = np.array([0.6, 0.8])

    np.testing.assert_allclose(hllc_flux(left, right, normal, gas), -hllc_flux(right, left, -normal, gas))


def test_hllc_preserves_stationary_contact_mass_flux_better_than_hlle():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.0, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.125, 0.0, 0.0, 1.0]), gas)
    normal = np.array([1.0, 0.0])

    assert hllc_flux(left, right, normal, gas)[0] == 0.0
    assert abs(hlle_flux(left, right, normal, gas)[0]) > 1.0e-3
