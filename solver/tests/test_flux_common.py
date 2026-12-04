import numpy as np
import pytest

from solver.fluxes.common import from_local_flux, normalised_normal, to_local_state


def test_local_state_uses_normal_and_tangential_momentum_components():
    state = np.array([2.0, 6.0, 8.0, 30.0])

    local = to_local_state(state, np.array([3.0, 4.0]))

    np.testing.assert_allclose(local, np.array([2.0, 10.0, 0.0, 30.0]), atol=1.0e-14)


def test_local_flux_rotates_back_to_global_momentum():
    local_flux = np.array([1.0, 10.0, 2.0, 50.0])

    global_flux = from_local_flux(local_flux, np.array([3.0, 4.0]))

    np.testing.assert_allclose(global_flux, np.array([1.0, 4.4, 9.2, 50.0]))


def test_zero_normal_is_rejected():
    with pytest.raises(ValueError, match="normal"):
        normalised_normal(np.array([0.0, 0.0]))
