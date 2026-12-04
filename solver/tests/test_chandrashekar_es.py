"""Focused source-lock tests for the standalone Chandrashekar KEP-ES(Rus) flux.

These tests intentionally exercise the new baseline independently from
``solver.core.entropy.chandrashekar_flux``: the latter remains the Proposed
path's pre-existing implementation and is not modified by this task.
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pytest

from solver.core.boundary import BoundarySet
from solver.core.entropy import chandrashekar_flux as existing_core_flux
from solver.core.entropy import entropy_variables as existing_core_entropy_variables
from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.fluxes.common import to_local_state


def _state(rho: float, u: float, v: float, pressure: float, gas: IdealGas) -> np.ndarray:
    return primitive_to_conservative(np.array([rho, u, v, pressure]), gas)


def _rotate_state(state: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    result = np.array(state, copy=True)
    result[..., 1] = cosine * state[..., 1] - sine * state[..., 2]
    result[..., 2] = sine * state[..., 1] + cosine * state[..., 2]
    return result


def _entropy_residual(
    flux: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
) -> float:
    """Compute Tadmor's normal entropy residual in global coordinates."""

    entropy_jump = existing_core_entropy_variables(right, gas) - existing_core_entropy_variables(left, gas)
    nx, ny = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    primitive_left = np.array([left[0], left[1] / left[0], left[2] / left[0]])
    primitive_right = np.array([right[0], right[1] / right[0], right[2] / right[0]])
    potential_jump = primitive_right[0] * (nx * primitive_right[1] + ny * primitive_right[2]) - primitive_left[0] * (nx * primitive_left[1] + ny * primitive_left[2])
    return float(np.dot(entropy_jump, flux) - potential_jump)


def test_module_exports_the_common_four_argument_numerical_flux():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")
    gas = IdealGas()
    state = _state(1.2, 0.7, -0.25, 0.9, gas)

    flux = module.chandrashekar_ec_ev_llf_flux(state, state, np.array([0.6, 0.8]), gas)

    np.testing.assert_allclose(flux, normal_flux(state, np.array([0.6, 0.8]), gas), rtol=2e-13, atol=2e-13)


def test_logmean_is_positive_symmetric_and_stable_for_nearly_equal_inputs():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")
    left = np.array([1.0, 3.25, 2.0e-10])
    right = left * (1.0 + np.array([1.0e-12, -2.0e-11, 7.0e-13]))

    mean = module.log_mean(left, right)

    assert np.all(mean > 0.0)
    np.testing.assert_allclose(mean, module.log_mean(right, left), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(mean, 0.5 * (left + right), rtol=2.0e-12, atol=1.0e-22)
    with pytest.raises(ValueError, match="positive"):
        module.log_mean(np.array([1.0, 0.0]), np.array([2.0, 1.0]))


def test_logmean_equal_state_has_no_runtime_warning_or_nan():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = module.log_mean(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

    assert not captured
    np.testing.assert_allclose(result, np.array([1.0, 2.0]))


def test_source_exact_ec_flux_satisfies_tadmor_identity_for_nontrivial_normal():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")
    gas = IdealGas()
    left = _state(1.0, 0.75, -0.2, 1.0, gas)
    right = _state(0.4, -0.25, 0.3, 0.35, gas)
    normal = np.array([0.6, 0.8])

    residual = module.ec_entropy_residual(left, right, normal, gas)

    assert abs(residual) < 2.0e-12


def test_source_exact_kinetic_average_is_distinct_from_existing_core_variant_without_modifying_it():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")
    gas = IdealGas()
    left = _state(1.0, 1.8, -0.7, 1.0, gas)
    right = _state(0.45, -0.55, 0.95, 0.32, gas)
    normal = np.array([0.6, 0.8])

    source_exact_ec = module.chandrashekar_ec_flux(left, right, normal, gas)
    existing_ec = existing_core_flux(left, right, normal, gas)

    # The source formula uses bar(u_n^2 + u_t^2), not |bar(u)|^2.
    assert np.linalg.norm(source_exact_ec - existing_ec) > 1.0e-6
    assert abs(_entropy_residual(source_exact_ec, left, right, normal, gas)) < 2.0e-12
    # This is an observation of the separate legacy implementation, not a
    # quality assertion about the Proposed path that uses it.
    assert abs(_entropy_residual(existing_ec, left, right, normal, gas)) > 1.0e-6


def test_entropy_variable_matrix_is_symmetric_positive_semidefinite_and_uses_averaged_lambda():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")
    gas = IdealGas()
    left = _state(0.8, 0.15, 0.6, 0.7, gas)
    right = _state(1.7, -0.45, -0.2, 2.4, gas)
    normal = np.array([0.6, 0.8])

    data = module.chandrashekar_face_data(left, right, normal, gas)
    eigenvalues = np.linalg.eigvalsh(data["dissipation_matrix"])

    np.testing.assert_allclose(data["dissipation_matrix"], data["dissipation_matrix"].T, rtol=0.0, atol=3e-13)
    assert np.min(eigenvalues) >= -3.0e-12
    expected_lambda = abs(data["normal_velocity"]) + data["sound_speed"]
    assert data["lambda"] == pytest.approx(expected_lambda)
    assert data["lambda"] < max(
        abs(data["normal_velocity_left"]) + data["sound_speed_left"],
        abs(data["normal_velocity_right"]) + data["sound_speed_right"],
    )


def test_es_flux_obeys_the_discrete_entropy_inequality():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")
    gas = IdealGas()
    left = _state(0.8, 0.15, 0.6, 0.7, gas)
    right = _state(1.7, -0.45, -0.2, 2.4, gas)
    normal = np.array([0.6, 0.8])

    residual = module.es_entropy_residual(left, right, normal, gas)

    assert residual <= 5.0e-12
    assert residual < -1.0e-7


def test_normal_rotation_and_reversal_swap_are_consistent():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")
    gas = IdealGas()
    left = _state(1.0, 0.75, -0.2, 1.0, gas)
    right = _state(0.4, -0.25, 0.3, 0.35, gas)
    normal = np.array([0.6, 0.8])
    angle = 0.731
    rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    flux = module.chandrashekar_ec_ev_llf_flux(left, right, normal, gas)
    rotated = module.chandrashekar_ec_ev_llf_flux(
        _rotate_state(left, angle), _rotate_state(right, angle), rotate @ normal, gas
    )

    np.testing.assert_allclose(rotated, _rotate_state(flux, angle), rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(
        flux,
        -module.chandrashekar_ec_ev_llf_flux(right, left, -normal, gas),
        rtol=2e-13,
        atol=2e-13,
    )


def test_strong_shock_is_finite_and_flux_is_first_order_fv_compatible():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")
    gas = IdealGas()
    gamma, mach = gas.gamma, 3.0
    density_ratio = (gamma + 1.0) * mach * mach / ((gamma - 1.0) * mach * mach + 2.0)
    pressure_ratio = 1.0 + 2.0 * gamma * (mach * mach - 1.0) / (gamma + 1.0)
    upstream_speed = mach * np.sqrt(gamma)
    left = _state(1.0, upstream_speed, 0.0, 1.0, gas)
    right = _state(density_ratio, upstream_speed / density_ratio, 0.0, pressure_ratio, gas)

    assert np.all(np.isfinite(module.chandrashekar_ec_ev_llf_flux(left, right, np.array([1.0, 0.0]), gas)))
    uniform = np.tile(_state(1.0, 0.2, -0.1, 1.0, gas), (5, 4, 1))
    rhs = finite_volume_rhs(
        uniform,
        CartesianMesh(nx=4, ny=5),
        BoundarySet.periodic(),
        module.chandrashekar_ec_ev_llf_flux,
        gas,
    )
    np.testing.assert_allclose(rhs, 0.0, rtol=0.0, atol=2e-13)


def test_local_entropy_variables_match_global_entropy_variables_after_rotation():
    module = importlib.import_module("solver.fluxes.chandrashekar_es")
    gas = IdealGas()
    state = _state(1.3, -0.45, 0.7, 0.8, gas)
    normal = np.array([0.6, 0.8])
    local_state = to_local_state(state, normal)

    local_variables = module.local_entropy_variables(local_state, gas)
    global_variables = existing_core_entropy_variables(state, gas)
    nx, ny = normal
    expected = np.array(
        (
            global_variables[0],
            nx * global_variables[1] + ny * global_variables[2],
            -ny * global_variables[1] + nx * global_variables[2],
            global_variables[3],
        )
    )

    np.testing.assert_allclose(local_variables, expected, rtol=2e-13, atol=2e-13)
