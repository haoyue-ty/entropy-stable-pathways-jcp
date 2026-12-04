"""Focused Liou (2006) source-lock tests for the AUSM+-up baseline."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh


def _state(rho: float, u: float, v: float, pressure: float, gas: IdealGas) -> np.ndarray:
    return primitive_to_conservative(np.array([rho, u, v, pressure]), gas)


def _rotate_state(state: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    rotated = np.array(state, copy=True)
    rotated[..., 1] = cosine * state[..., 1] - sine * state[..., 2]
    rotated[..., 2] = sine * state[..., 1] + cosine * state[..., 2]
    return rotated


def _liou_eq18_to_29_reference_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    reference_mach: float,
    mode: str,
) -> np.ndarray:
    """Independent scalar transcription of Liou (2006) Eq. 18--30.

    This deliberately does not call any AUSM+-up implementation helper.  It
    makes the pressure-diffusion, velocity-diffusion, all-speed factor and
    split-polynomial values independently observable in one nontrivial face.
    """

    nx, ny = np.asarray(normal, dtype=float) / np.linalg.norm(normal)

    def primitive_local(state: np.ndarray) -> tuple[float, float, float, float, float]:
        rho, mx, my, energy = state
        un = (nx * mx + ny * my) / rho
        ut = (-ny * mx + nx * my) / rho
        pressure = (gas.gamma - 1.0) * (energy - 0.5 * rho * (un * un + ut * ut))
        return float(rho), float(un), float(ut), float(pressure), float((energy + pressure) / rho)

    rho_l, un_l, ut_l, p_l, h_l = primitive_local(left)
    rho_r, un_r, ut_r, p_r, h_r = primitive_local(right)
    star_factor = 2.0 * (gas.gamma - 1.0) / (gas.gamma + 1.0)
    a_star_l = np.sqrt(star_factor * h_l)
    a_star_r = np.sqrt(star_factor * h_r)
    ahat_l = a_star_l * a_star_l / max(a_star_l, un_l)
    ahat_r = a_star_r * a_star_r / max(a_star_r, -un_r)
    a12 = min(ahat_l, ahat_r)
    m_l, m_r = un_l / a12, un_r / a12
    mbar_squared = (un_l * un_l + un_r * un_r) / (2.0 * a12 * a12)
    if mode == "all_speed_reference_mach":
        m_zero = np.sqrt(min(1.0, max(mbar_squared, reference_mach * reference_mach)))
        fa = m_zero * (2.0 - m_zero)
    elif mode == "shock_tube_basic":
        fa = 1.0
    else:  # pragma: no cover - reference-test precondition
        raise AssertionError(mode)

    def mach_fourth(mach: float, sign: int) -> float:
        one = 0.5 * (mach + sign * abs(mach))
        two = sign * 0.25 * (mach + sign) ** 2
        other_two = -sign * 0.25 * (mach - sign) ** 2
        return one if abs(mach) >= 1.0 else two * (1.0 - sign * 16.0 * 0.125 * other_two)

    def pressure_fifth(mach: float, sign: int) -> float:
        if abs(mach) >= 1.0:
            return 1.0 if sign * mach > 0.0 else 0.0
        two = sign * 0.25 * (mach + sign) ** 2
        other_two = -sign * 0.25 * (mach - sign) ** 2
        alpha = 3.0 / 16.0 * (-4.0 + 5.0 * fa * fa)
        return two * (sign * 2.0 - mach - sign * 16.0 * alpha * mach * other_two)

    m12 = (
        mach_fourth(m_l, 1)
        + mach_fourth(m_r, -1)
        - 0.25 / fa * max(1.0 - mbar_squared, 0.0) * (p_r - p_l) / (0.5 * (rho_l + rho_r) * a12 * a12)
    )
    mdot = a12 * m12 * (rho_l if m12 > 0.0 else rho_r)
    p12 = (
        pressure_fifth(m_l, 1) * p_l
        + pressure_fifth(m_r, -1) * p_r
        - 0.75
        * pressure_fifth(m_l, 1)
        * pressure_fifth(m_r, -1)
        * (rho_l + rho_r)
        * (fa * a12)
        * (un_r - un_l)
    )
    if m12 > 0.0:
        upwind_un, upwind_ut, upwind_h = un_l, ut_l, h_l
    else:
        upwind_un, upwind_ut, upwind_h = un_r, ut_r, h_r
    local = np.array((mdot, mdot * upwind_un + p12, mdot * upwind_ut, mdot * upwind_h))
    return np.array((local[0], nx * local[1] - ny * local[2], ny * local[1] + nx * local[2], local[3]))


def test_config_is_frozen_and_rejects_invalid_reference_mach_or_mode():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")

    config = module.AUSMPlusUpConfig(reference_mach=0.2)

    assert config.mode == "all_speed_reference_mach"
    with pytest.raises((AttributeError, TypeError)):
        config.reference_mach = 1.0  # type: ignore[misc]
    with pytest.raises(ValueError, match="reference_mach"):
        module.AUSMPlusUpConfig(reference_mach=0.0)
    with pytest.raises(ValueError, match="mode"):
        module.AUSMPlusUpConfig(reference_mach=0.2, mode="local")


def test_factory_returns_a_four_argument_numerical_flux_without_global_reference_mach():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")
    gas = IdealGas()
    state = _state(1.2, 0.7, -0.25, 0.9, gas)
    normal = np.array([0.6, 0.8])

    flux = module.make_ausm_plus_up_flux(module.AUSMPlusUpConfig(reference_mach=0.3))

    assert callable(flux)
    np.testing.assert_allclose(flux(state, state, normal, gas), normal_flux(state, normal, gas), rtol=2e-13, atol=2e-13)


def test_equal_state_and_general_pair_are_finite_and_normal_rotation_consistent():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")
    gas = IdealGas()
    flux = module.make_ausm_plus_up_flux(module.AUSMPlusUpConfig(reference_mach=0.25))
    left = _state(1.0, 0.75, -0.2, 1.0, gas)
    right = _state(0.4, -0.25, 0.3, 0.35, gas)
    normal = np.array([0.6, 0.8])
    angle = 0.71
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    actual = flux(left, right, normal, gas)
    rotated = flux(_rotate_state(left, angle), _rotate_state(right, angle), rotation @ normal, gas)

    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(rotated[[0, 3]], actual[[0, 3]], rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(rotated[1:3], rotation @ actual[1:3], rtol=2e-13, atol=2e-13)


def test_normal_reversal_and_state_swap_is_antisymmetric():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")
    gas = IdealGas()
    flux = module.make_ausm_plus_up_flux(module.AUSMPlusUpConfig(reference_mach=0.4))
    left = _state(1.0, 0.75, -0.2, 1.0, gas)
    right = _state(0.4, -0.25, 0.3, 0.35, gas)
    normal = np.array([0.6, 0.8])

    np.testing.assert_allclose(flux(left, right, normal, gas), -flux(right, left, -normal, gas), rtol=2e-13, atol=2e-13)


def test_supersonic_limits_select_the_upwind_physical_flux():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")
    gas = IdealGas()
    flux = module.make_ausm_plus_up_flux(module.AUSMPlusUpConfig(reference_mach=3.0))
    normal = np.array([1.0, 0.0])
    right_going_left = _state(1.0, 6.0, 0.4, 1.0, gas)
    right_going_right = _state(0.7, 4.5, -0.2, 0.8, gas)
    left_going_left = _state(0.7, -4.5, 0.2, 0.8, gas)
    left_going_right = _state(1.0, -6.0, -0.4, 1.0, gas)

    np.testing.assert_allclose(flux(right_going_left, right_going_right, normal, gas), normal_flux(right_going_left, normal, gas), rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(flux(left_going_left, left_going_right, normal, gas), normal_flux(left_going_right, normal, gas), rtol=2e-13, atol=2e-13)


def test_strong_rankine_hugoniot_shock_is_finite():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")
    gas = IdealGas()
    gamma, mach = gas.gamma, 3.0
    sound = np.sqrt(gamma)
    density_ratio = (gamma + 1.0) * mach * mach / ((gamma - 1.0) * mach * mach + 2.0)
    pressure_ratio = 1.0 + 2.0 * gamma * (mach * mach - 1.0) / (gamma + 1.0)
    left = _state(1.0, mach * sound, 0.0, 1.0, gas)
    right = _state(density_ratio, mach * sound / density_ratio, 0.0, pressure_ratio, gas)
    flux = module.make_ausm_plus_up_flux(module.AUSMPlusUpConfig(reference_mach=mach))

    assert np.all(np.isfinite(flux(left, right, np.array([1.0, 0.0]), gas)))


def test_critical_speed_uses_liou_one_sided_denominators_without_absolute_value_rewrite():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")
    gas = IdealGas()
    left = _state(1.0, -3.0, 0.0, 1.0, gas)
    right = _state(0.8, 2.0, 0.0, 0.8, gas)
    normal = np.array([1.0, 0.0])

    details = module.ausm_plus_up_face_data(left, right, normal, gas, module.AUSMPlusUpConfig(reference_mach=0.3))

    left_star = np.sqrt(2.0 * (gas.gamma - 1.0) / (gas.gamma + 1.0) * details["enthalpy_left"])
    right_star = np.sqrt(2.0 * (gas.gamma - 1.0) / (gas.gamma + 1.0) * details["enthalpy_right"])
    expected_left = left_star * left_star / max(left_star, details["normal_velocity_left"])
    expected_right = right_star * right_star / max(right_star, -details["normal_velocity_right"])

    np.testing.assert_allclose(details["ahat_left"], expected_left)
    np.testing.assert_allclose(details["ahat_right"], expected_right)
    np.testing.assert_allclose(details["a12"], min(expected_left, expected_right))

    opposite = module.ausm_plus_up_face_data(
        _state(1.0, 3.0, 0.0, 1.0, gas),
        _state(0.8, -2.0, 0.0, 0.8, gas),
        normal,
        gas,
        module.AUSMPlusUpConfig(reference_mach=0.3),
    )
    opposite_left_star = np.sqrt(2.0 * (gas.gamma - 1.0) / (gas.gamma + 1.0) * opposite["enthalpy_left"])
    opposite_right_star = np.sqrt(2.0 * (gas.gamma - 1.0) / (gas.gamma + 1.0) * opposite["enthalpy_right"])
    np.testing.assert_allclose(
        opposite["ahat_left"],
        opposite_left_star * opposite_left_star / max(opposite_left_star, opposite["normal_velocity_left"]),
    )
    np.testing.assert_allclose(
        opposite["ahat_right"],
        opposite_right_star * opposite_right_star / max(opposite_right_star, -opposite["normal_velocity_right"]),
    )


def test_split_functions_have_exact_supersonic_and_subsonic_limits():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")

    plus, minus = module.ausm_plus_up_mach_split(np.array([2.0, -2.0]), fa=1.0)
    pressure_plus, pressure_minus = module.ausm_plus_up_pressure_split(np.array([2.0, -2.0]), fa=1.0)
    sub_plus, sub_minus = module.ausm_plus_up_mach_split(np.array([0.0]), fa=1.0)
    sub_pressure_plus, sub_pressure_minus = module.ausm_plus_up_pressure_split(np.array([0.0]), fa=1.0)

    np.testing.assert_allclose(plus, np.array([2.0, 0.0]))
    np.testing.assert_allclose(minus, np.array([0.0, -2.0]))
    np.testing.assert_allclose(pressure_plus, np.array([1.0, 0.0]))
    np.testing.assert_allclose(pressure_minus, np.array([0.0, 1.0]))
    np.testing.assert_allclose(sub_plus, np.array([0.375]))
    np.testing.assert_allclose(sub_minus, np.array([-0.375]))
    np.testing.assert_allclose(sub_pressure_plus, np.array([0.5]))
    np.testing.assert_allclose(sub_pressure_minus, np.array([0.5]))


def test_both_frozen_modes_are_exercised_and_high_reference_mach_has_fa_one():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")
    gas = IdealGas()
    left = _state(1.0, 0.2, 0.0, 1.0, gas)
    right = _state(0.9, -0.1, 0.0, 0.9, gas)
    normal = np.array([1.0, 0.0])
    high = module.ausm_plus_up_face_data(left, right, normal, gas, module.AUSMPlusUpConfig(reference_mach=3.0))
    basic = module.ausm_plus_up_face_data(left, right, normal, gas, module.AUSMPlusUpConfig(reference_mach=0.01, mode="shock_tube_basic"))
    all_speed = module.ausm_plus_up_face_data(left, right, normal, gas, module.AUSMPlusUpConfig(reference_mach=0.01))

    assert high["fa"] == pytest.approx(1.0)
    assert basic["fa"] == pytest.approx(1.0)
    assert 0.0 < all_speed["fa"] < 1.0


def test_nontrivial_subsonic_face_matches_independent_liou_reference_in_both_modes():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")
    gas = IdealGas()
    left = _state(1.0, 0.25, 0.30, 1.0, gas)
    right = _state(0.75, -0.12, -0.15, 0.65, gas)
    normal = np.array([0.6, 0.8])
    all_speed_config = module.AUSMPlusUpConfig(reference_mach=0.01, mode="all_speed_reference_mach")
    basic_config = module.AUSMPlusUpConfig(reference_mach=0.01, mode="shock_tube_basic")
    all_speed_actual = module.make_ausm_plus_up_flux(all_speed_config)(left, right, normal, gas)
    basic_actual = module.make_ausm_plus_up_flux(basic_config)(left, right, normal, gas)
    all_speed_reference = _liou_eq18_to_29_reference_flux(
        left, right, normal, gas, reference_mach=0.01, mode="all_speed_reference_mach"
    )
    basic_reference = _liou_eq18_to_29_reference_flux(
        left, right, normal, gas, reference_mach=0.01, mode="shock_tube_basic"
    )

    np.testing.assert_allclose(all_speed_actual, all_speed_reference, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(basic_actual, basic_reference, rtol=2e-13, atol=2e-13)
    assert not np.allclose(all_speed_actual, basic_actual, rtol=1e-8, atol=1e-10)


def test_factory_flux_is_compatible_with_first_order_finite_volume_rhs():
    module = importlib.import_module("solver.fluxes.ausm_plus_up")
    gas = IdealGas()
    state = np.tile(_state(1.0, 0.2, 0.0, 1.0, gas), (5, 4, 1))
    rhs = finite_volume_rhs(
        state,
        CartesianMesh(nx=4, ny=5),
        BoundarySet.periodic(),
        module.make_ausm_plus_up_flux(module.AUSMPlusUpConfig(reference_mach=0.2)),
        gas,
    )

    np.testing.assert_allclose(rhs, 0.0, atol=2e-13)
