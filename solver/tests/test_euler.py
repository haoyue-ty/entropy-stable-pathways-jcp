import numpy as np
import pytest

from solver.core.euler import (
    IdealGas,
    assert_physical,
    conservative_to_primitive,
    mach_number,
    normal_flux,
    physical_flux,
    primitive_to_conservative,
    sound_speed,
)


def test_primitive_conservative_round_trip_preserves_state():
    gas = IdealGas()
    primitive = np.array([1.2, -0.4, 0.8, 2.5])

    recovered = conservative_to_primitive(primitive_to_conservative(primitive, gas), gas)

    np.testing.assert_allclose(recovered, primitive, rtol=0.0, atol=1.0e-13)


def test_sound_speed_and_mach_match_analytic_value():
    gas = IdealGas()
    primitive = np.array([1.0, 3.0, 4.0, 1.0])
    state = primitive_to_conservative(primitive, gas)

    assert sound_speed(state, gas) == pytest.approx(np.sqrt(1.4))
    assert mach_number(state, gas) == pytest.approx(5.0 / np.sqrt(1.4))


def test_nonphysical_state_is_rejected():
    gas = IdealGas()
    invalid_state = np.array([1.0, 0.0, 0.0, -1.0])

    with pytest.raises(ValueError, match="pressure"):
        assert_physical(invalid_state, gas)


def test_normal_flux_rotates_cartesian_flux():
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.0, 1.5, -0.5, 2.0]), gas)
    flux = physical_flux(state, gas)

    np.testing.assert_allclose(normal_flux(state, np.array([1.0, 0.0]), gas), flux[0])
    np.testing.assert_allclose(normal_flux(state, np.array([0.0, 1.0]), gas), flux[1])
