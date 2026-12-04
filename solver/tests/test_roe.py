import numpy as np

from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.fluxes.roe import roe_flux


def test_roe_equals_physical_flux_for_equal_states():
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.0, 0.7, -0.2, 1.0]), gas)
    normal = np.array([0.6, 0.8])

    np.testing.assert_allclose(roe_flux(state, state, normal, gas), normal_flux(state, normal, gas))


def test_roe_is_antisymmetric_under_normal_reversal_and_state_swap():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.75, -0.2, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.4, -0.25, 0.3, 0.35]), gas)
    normal = np.array([0.6, 0.8])

    np.testing.assert_allclose(roe_flux(left, right, normal, gas), -roe_flux(right, left, -normal, gas))


def test_roe_transonic_rarefaction_flux_is_finite_with_entropy_fix():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, -1.0, 0.0, 0.4]), gas)
    right = primitive_to_conservative(np.array([1.0, 1.0, 0.0, 0.4]), gas)

    assert np.all(np.isfinite(roe_flux(left, right, np.array([1.0, 0.0]), gas)))
