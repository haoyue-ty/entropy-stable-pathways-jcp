"""Focused source-lock tests for the Kemm (2018) HLLEMCC baseline."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.fluxes.common import from_local_flux, local_physical_flux, local_primitives, to_local_state


def _stationary_normal_shock(gas: IdealGas, mach: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    gamma = gas.gamma
    rho_left, pressure_left = 1.0, 1.0
    sound_left = np.sqrt(gamma * pressure_left / rho_left)
    velocity_left = mach * sound_left
    density_ratio = ((gamma + 1.0) * mach * mach) / ((gamma - 1.0) * mach * mach + 2.0)
    pressure_ratio = 1.0 + 2.0 * gamma * (mach * mach - 1.0) / (gamma + 1.0)
    rho_right = rho_left * density_ratio
    pressure_right = pressure_left * pressure_ratio
    velocity_right = rho_left * velocity_left / rho_right
    return (
        primitive_to_conservative(np.array([rho_left, velocity_left, 0.0, pressure_left]), gas),
        primitive_to_conservative(np.array([rho_right, velocity_right, 0.0, pressure_right]), gas),
    )


def _reference_hlle_hllem(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independently transcribe Kemm (2018) Eq. 14--16 for the locked 2-D convention."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    left_flux = local_physical_flux(left, gas)
    right_flux = local_physical_flux(right, gas)
    rho_l, un_l, ut_l, pressure_l, sound_l, enthalpy_l = local_primitives(left, gas)
    rho_r, un_r, ut_r, pressure_r, sound_r, enthalpy_r = local_primitives(right, gas)
    sqrt_l = np.sqrt(rho_l)
    sqrt_r = np.sqrt(rho_r)
    weight = sqrt_l + sqrt_r
    un = (sqrt_l * un_l + sqrt_r * un_r) / weight
    ut = (sqrt_l * ut_l + sqrt_r * ut_r) / weight
    enthalpy = (sqrt_l * enthalpy_l + sqrt_r * enthalpy_r) / weight
    sound_squared = (gas.gamma - 1.0) * (enthalpy - 0.5 * (un * un + ut * ut))
    sound = np.sqrt(sound_squared)
    lower = np.minimum.reduce((un - sound, un_l - sound_l, un_r - sound_r, np.zeros_like(un)))
    upper = np.maximum.reduce((un + sound, un_l + sound_l, un_r + sound_r, np.zeros_like(un)))
    hlle_local = (
        upper[..., None] * left_flux
        - lower[..., None] * right_flux
        + (lower * upper)[..., None] * (right - left)
    ) / (upper - lower)[..., None]

    roe_density = sqrt_l * sqrt_r
    delta_pressure = pressure_r - pressure_l
    alpha_contact = right[..., 0] - left[..., 0] - delta_pressure / sound_squared
    alpha_shear = roe_density * (ut_r - ut_l)
    kinetic = 0.5 * (un * un + ut * ut)
    contact_vector = np.stack((np.ones_like(un), un, ut, kinetic), axis=-1)
    shear_vector = np.stack((np.zeros_like(un), np.zeros_like(un), np.ones_like(un), ut), axis=-1)
    linearly_degenerate_jump = (
        alpha_contact[..., None] * contact_vector + alpha_shear[..., None] * shear_vector
    )
    delta = 2.0 * (1.0 - np.abs(un) / (sound + np.abs(un)))
    anti_diffusion_local = (
        -0.5
        * (lower * upper / (upper - lower) * delta)[..., None]
        * linearly_degenerate_jump
    )
    return (
        from_local_flux(hlle_local, normal),
        from_local_flux(hlle_local + anti_diffusion_local, normal),
        from_local_flux(anti_diffusion_local, normal),
    )


def _rotate_state(state: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    rotated = np.array(state, copy=True)
    rotated[..., 1] = cosine * state[..., 1] - sine * state[..., 2]
    rotated[..., 2] = sine * state[..., 1] + cosine * state[..., 2]
    return rotated


def test_hllemcc_module_exposes_common_interface_flux():
    module = importlib.import_module("solver.fluxes.hllemcc")

    assert callable(module.hllemcc_flux)


def test_hllemcc_published_parameters_are_exactly_frozen():
    module = importlib.import_module("solver.fluxes.hllemcc")

    assert module.HLLEMCC_ALPHA == 0.33
    assert module.HLLEMCC_BETA == 0.33
    assert module.HLLEMCC_EPSILON == 0.01


def test_eq14_einfeldt_bounds_include_roe_and_both_endpoint_acoustic_speeds():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.0, -10.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([1.0, 0.0, 10.0, 2.0]), gas)
    normal = np.array([1.0, 0.0])
    local_left = to_local_state(left, normal)
    local_right = to_local_state(right, normal)
    _, _, _, _, sound_l, enthalpy_l = local_primitives(local_left, gas)
    _, _, _, _, sound_r, enthalpy_r = local_primitives(local_right, gas)
    roe_sound = np.sqrt((gas.gamma - 1.0) * (0.5 * (enthalpy_l + enthalpy_r)))
    reference_hlle, _, anti_diffusion = _reference_hlle_hllem(left, right, normal, gas)
    _, _, phi = module.hllemcc_sensor(left, right, normal, gas)

    assert roe_sound > max(sound_l, sound_r)
    np.testing.assert_allclose(
        module.hllemcc_flux(left, right, normal, gas),
        reference_hlle + (1.0 - phi) * anti_diffusion,
        rtol=2.0e-13,
        atol=2.0e-13,
    )


def test_hllemcc_equals_physical_flux_for_equal_state_and_is_finite():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.2, 0.7, -0.25, 0.9]), gas)
    normal = np.array([0.6, 0.8])

    flux = module.hllemcc_flux(state, state, normal, gas)

    assert np.all(np.isfinite(flux))
    np.testing.assert_allclose(flux, normal_flux(state, normal, gas), rtol=1.0e-13, atol=1.0e-13)


def test_contact_sensor_is_dormant_and_flux_reduces_to_original_einfeldt_hllem():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.0, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.125, 0.0, 0.0, 1.0]), gas)
    normal = np.array([1.0, 0.0])
    _, reference_hllem, _ = _reference_hlle_hllem(left, right, normal, gas)

    theta, directional_mach, phi = module.hllemcc_sensor(left, right, normal, gas)
    flux = module.hllemcc_flux(left, right, normal, gas)

    assert theta == 0.0
    assert directional_mach == 0.0
    assert phi == 0.0
    np.testing.assert_allclose(flux, reference_hllem, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(flux, normal_flux(left, normal, gas), rtol=1.0e-13, atol=1.0e-13)


def test_smooth_weak_state_has_weak_sensor_response():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.2, 0.1, 1.0]), gas)
    right = primitive_to_conservative(np.array([1.0 + 1.0e-12, 0.2, 0.1, 1.0 + 1.0e-12]), gas)

    theta, directional_mach, phi = module.hllemcc_sensor(left, right, np.array([1.0, 0.0]), gas)

    assert 0.0 <= theta < 1.0e-10
    assert 0.0 <= phi < 1.0e-3
    np.testing.assert_allclose(
        phi,
        min(1.0, (0.01 * theta) ** 0.33 * max(0.0, 1.0 - directional_mach**0.33)),
        rtol=0.0,
        atol=0.0,
    )


def test_strong_shock_transverse_face_activates_sensor_and_suppresses_antidiffusion():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left, right = _stationary_normal_shock(gas, mach=10.0)
    transverse_normal = np.array([0.0, 1.0])
    reference_hlle, reference_hllem, anti_diffusion = _reference_hlle_hllem(
        left, right, transverse_normal, gas
    )

    theta, directional_mach, phi = module.hllemcc_sensor(left, right, transverse_normal, gas)
    flux = module.hllemcc_flux(left, right, transverse_normal, gas)

    assert theta > 0.0
    assert directional_mach == 0.0
    assert 0.0 < phi <= 1.0
    np.testing.assert_allclose(phi, min(1.0, (0.01 * theta) ** 0.33), rtol=0.0, atol=0.0)
    assert np.linalg.norm(anti_diffusion) > 0.0
    np.testing.assert_allclose(
        flux,
        reference_hlle + (1.0 - phi) * anti_diffusion,
        rtol=2.0e-13,
        atol=2.0e-13,
    )
    assert np.linalg.norm(flux - reference_hllem) > 0.0
    assert np.linalg.norm(flux - reference_hlle) < np.linalg.norm(reference_hllem - reference_hlle)


def test_phi_one_limit_is_exactly_hlle():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.0, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([1.0, 0.0, 0.0, 1.0e12]), gas)
    normal = np.array([1.0, 0.0])
    reference_hlle, _, _ = _reference_hlle_hllem(left, right, normal, gas)

    _, directional_mach, phi = module.hllemcc_sensor(left, right, normal, gas)

    assert directional_mach == 0.0
    assert phi == 1.0
    np.testing.assert_allclose(
        module.hllemcc_flux(left, right, normal, gas),
        reference_hlle,
        rtol=2.0e-13,
        atol=2.0e-7,
    )


def test_rankine_hugoniot_strong_shock_pair_is_valid_and_flux_has_no_nan():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left, right = _stationary_normal_shock(gas, mach=3.0)
    normal = np.array([1.0, 0.0])

    np.testing.assert_allclose(normal_flux(left, normal, gas), normal_flux(right, normal, gas))
    assert np.all(np.isfinite(module.hllemcc_flux(left, right, normal, gas)))


def test_hllemcc_is_rotation_consistent_for_arbitrary_normal():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.75, -0.2, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.4, -0.25, 0.3, 0.35]), gas)
    normal = np.array([0.6, 0.8])
    angle = 0.731
    rotated_normal = np.array(
        [
            np.cos(angle) * normal[0] - np.sin(angle) * normal[1],
            np.sin(angle) * normal[0] + np.cos(angle) * normal[1],
        ]
    )

    flux = module.hllemcc_flux(left, right, normal, gas)
    rotated_flux = module.hllemcc_flux(
        _rotate_state(left, angle), _rotate_state(right, angle), rotated_normal, gas
    )

    np.testing.assert_allclose(rotated_flux, _rotate_state(flux, angle), rtol=2.0e-13, atol=2.0e-13)


def test_hllemcc_is_antisymmetric_under_normal_reversal_and_state_swap():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.75, -0.2, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.4, -0.25, 0.3, 0.35]), gas)
    normal = np.array([0.6, 0.8])

    np.testing.assert_allclose(
        module.hllemcc_flux(left, right, normal, gas),
        -module.hllemcc_flux(right, left, -normal, gas),
        rtol=2.0e-13,
        atol=2.0e-13,
    )


@pytest.mark.parametrize(
    ("left_velocity", "right_velocity", "upwind_side"),
    ((4.0, 3.5, "left"), (-3.5, -4.0, "right")),
)
def test_same_direction_supersonic_states_use_strict_physical_upwind_flux(
    left_velocity: float,
    right_velocity: float,
    upwind_side: str,
):
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, left_velocity, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.7, right_velocity, 0.0, 0.8]), gas)
    normal = np.array([1.0, 0.0])
    upwind_state = left if upwind_side == "left" else right

    np.testing.assert_allclose(
        module.hllemcc_flux(left, right, normal, gas),
        normal_flux(upwind_state, normal, gas),
        rtol=2.0e-13,
        atol=2.0e-13,
    )


def test_directional_mach_at_least_one_forces_sensor_phi_to_zero():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 4.0, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.7, 3.5, 0.0, 0.8]), gas)

    theta, directional_mach, phi = module.hllemcc_sensor(
        left, right, np.array([1.0, 0.0]), gas
    )

    assert theta > 0.0
    assert directional_mach >= 1.0
    assert phi == 0.0


def test_two_dimensional_transverse_shear_jump_remains_finite_and_hllem_resolved():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.0, -2.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([1.0, 0.0, 3.0, 1.0]), gas)
    normal = np.array([1.0, 0.0])
    _, reference_hllem, _ = _reference_hlle_hllem(left, right, normal, gas)

    theta, _, phi = module.hllemcc_sensor(left, right, normal, gas)
    flux = module.hllemcc_flux(left, right, normal, gas)

    assert theta == 0.0
    assert phi == 0.0
    assert np.all(np.isfinite(flux))
    np.testing.assert_allclose(flux, reference_hllem, rtol=2.0e-13, atol=2.0e-13)
    np.testing.assert_allclose(flux, np.array([0.0, 1.0, 0.0, 0.0]), rtol=2.0e-13, atol=2.0e-13)


def test_hllemcc_vectorized_strong_states_contain_no_nan():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    shock_left, shock_right = _stationary_normal_shock(gas, mach=20.0)
    left = np.stack(
        (
            shock_left,
            primitive_to_conservative(np.array([1.0e-3, 15.0, -8.0, 1.0e-4]), gas),
        )
    )
    right = np.stack(
        (
            shock_right,
            primitive_to_conservative(np.array([25.0, -4.0, 6.0, 1.0e4]), gas),
        )
    )
    normals = np.array([[1.0, 0.0], [0.6, 0.8]])

    flux = module.hllemcc_flux(left, right, normals, gas)

    assert flux.shape == (2, 4)
    assert np.all(np.isfinite(flux))
    assert not np.any(np.isnan(flux))


def test_hllemcc_is_compatible_with_first_order_finite_volume_operator():
    module = importlib.import_module("solver.fluxes.hllemcc")
    gas = IdealGas()
    mesh = CartesianMesh(nx=8, ny=5)
    cell = primitive_to_conservative(np.array([1.0, 0.6, -0.4, 1.0]), gas)
    state = np.broadcast_to(cell, mesh.shape + (4,)).copy()

    rhs = finite_volume_rhs(state, mesh, BoundarySet.periodic(), module.hllemcc_flux, gas)

    np.testing.assert_allclose(rhs, 0.0, rtol=0.0, atol=1.0e-13)
