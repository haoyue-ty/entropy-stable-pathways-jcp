import numpy as np
import pytest

from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, primitive_to_conservative
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation, proposed_cross_mode_flux
from solver.fluxes.sos_v4 import Q_S, sos_v4_flux


def test_cross_mode_with_original_acoustic_parameters_reproduces_sos_v4():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.2, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.8, -0.1, 0.0, 0.7]), gas)
    normal = np.array([1.0, 0.0])

    actual = proposed_cross_mode_flux(left, right, normal, gas, q_aa=Q_S, q_at=0.0)

    np.testing.assert_allclose(actual, sos_v4_flux(left, right, normal, gas), atol=1.0e-13)


def test_acoustic_to_tangential_channel_adds_entropy_dissipation_for_a_transverse_jump():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.2, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.8, -0.1, 0.3, 0.7]), gas)
    normal = np.array([1.0, 0.0])
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)

    without_channel, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=Q_S, q_at=0.0)
    with_channel, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=Q_S, q_at=1.0)

    assert entropy_jump @ (with_channel - without_channel) @ entropy_jump > 1.0e-6


def test_acoustic_to_tangential_channel_does_not_change_a_one_dimensional_normal_shock_flux():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.2, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.8, -0.1, 0.0, 0.7]), gas)
    normal = np.array([1.0, 0.0])

    without_channel = proposed_cross_mode_flux(left, right, normal, gas, q_aa=Q_S, q_at=0.0)
    with_channel = proposed_cross_mode_flux(left, right, normal, gas, q_aa=Q_S, q_at=2.0)

    np.testing.assert_allclose(with_channel, without_channel, atol=1.0e-13)


@pytest.mark.parametrize("parameter", ["q_aa", "q_at"])
def test_cross_mode_rejects_negative_dissipation_coefficients(parameter):
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.0, 0.0, 0.0, 1.0]), gas)

    with pytest.raises(ValueError, match=parameter):
        proposed_cross_mode_flux(state, state, np.array([1.0, 0.0]), gas, **{parameter: -1.0})
