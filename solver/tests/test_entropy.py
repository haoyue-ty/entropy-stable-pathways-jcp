import numpy as np
import pytest

from solver.core.entropy import chandrashekar_flux, entropy_variables, log_mean
from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative


def test_log_mean_matches_equal_and_logarithmic_cases():
    assert log_mean(2.0, 2.0) == pytest.approx(2.0)
    assert log_mean(1.0, np.e) == pytest.approx(np.e - 1.0)


def test_entropy_variables_are_finite_for_physical_state():
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.0, 0.5, -0.25, 1.0]), gas)
    assert np.all(np.isfinite(entropy_variables(state, gas)))


def test_chandrashekar_flux_equals_physical_flux_for_equal_states():
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.2, 0.5, -0.25, 1.0]), gas)
    normal = np.array([0.6, 0.8])
    np.testing.assert_allclose(chandrashekar_flux(state, state, normal, gas), normal_flux(state, normal, gas))


def test_chandrashekar_flux_reverses_under_swap_and_normal_reversal():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.5, 0.1, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.8, -0.2, -0.1, 0.8]), gas)
    normal = np.array([1.0, 0.0])
    np.testing.assert_allclose(chandrashekar_flux(left, right, normal, gas), -chandrashekar_flux(right, left, -normal, gas))
