import numpy as np
import pytest

from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.fluxes.unbounded_cross_mode import (
    BETA_A,
    C_TC,
    DEFAULT_Q_AA,
    DEFAULT_Q_AT,
    _unbounded_d0_square_root,
    unbounded_acoustic_kernel,
    unbounded_cross_mode_dissipation,
    unbounded_cross_mode_flux,
)


def test_unbounded_flux_is_consistent_and_accepts_mach_10():
    gas = IdealGas()
    state = primitive_to_conservative(
        np.array([1.0, 10.0 * np.sqrt(gas.gamma), 0.0, 1.0]), gas
    )
    normal = np.array([1.0, 0.0])

    np.testing.assert_allclose(
        unbounded_cross_mode_flux(state, state, normal, gas),
        normal_flux(state, normal, gas),
    )


def test_unbounded_dissipation_is_psd_and_adds_only_nonnegative_entropy_production():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 3.0, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([2.0, 1.0, 0.4, 4.0]), gas)

    dissipation, diagnostics = unbounded_cross_mode_dissipation(
        left,
        right,
        np.array([1.0, 0.0]),
        gas,
        q_aa=DEFAULT_Q_AA,
        q_at=1.32,
    )
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)

    np.testing.assert_allclose(dissipation, dissipation.T, atol=2.0e-12)
    assert np.min(np.linalg.eigvalsh(dissipation)) >= -2.0e-11
    assert entropy_jump @ dissipation @ entropy_jump >= -2.0e-11
    assert diagnostics["m"] > 0.0


def test_qat_does_not_change_strictly_one_dimensional_flux():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 3.0, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([3.0, 1.0, 0.0, 8.0]), gas)

    no_qat = unbounded_cross_mode_flux(
        left,
        right,
        np.array([1.0, 0.0]),
        gas,
        q_aa=7.92,
        q_at=0.0,
    )
    with_qat = unbounded_cross_mode_flux(
        left,
        right,
        np.array([1.0, 0.0]),
        gas,
        q_aa=7.92,
        q_at=2.0,
    )

    np.testing.assert_allclose(with_qat, no_qat, rtol=0.0, atol=2.0e-13)


def test_unbounded_flux_respects_tangential_reflection():
    gas = IdealGas()
    normal = np.array([1.0, 0.0])
    left = primitive_to_conservative(np.array([1.2, 2.7, 0.6, 1.1]), gas)
    right = primitive_to_conservative(np.array([0.7, -0.4, -0.3, 0.8]), gas)
    reflected_left = primitive_to_conservative(
        np.array([1.2, 2.7, -0.6, 1.1]), gas
    )
    reflected_right = primitive_to_conservative(
        np.array([0.7, -0.4, 0.3, 0.8]), gas
    )

    flux = unbounded_cross_mode_flux(left, right, normal, gas, q_at=1.32)
    reflected_flux = unbounded_cross_mode_flux(
        reflected_left, reflected_right, normal, gas, q_at=1.32
    )

    np.testing.assert_allclose(reflected_flux[[0, 1, 3]], flux[[0, 1, 3]], atol=2.0e-12)
    np.testing.assert_allclose(reflected_flux[2], -flux[2], atol=2.0e-12)


def test_unbounded_flux_is_antisymmetric_under_state_and_normal_reversal():
    gas = IdealGas()
    normal = np.array([1.0, 0.0])
    left = primitive_to_conservative(np.array([1.2, 2.7, 0.6, 1.1]), gas)
    right = primitive_to_conservative(np.array([0.7, -0.4, -0.3, 0.8]), gas)

    np.testing.assert_allclose(
        unbounded_cross_mode_flux(left, right, normal, gas),
        -unbounded_cross_mode_flux(right, left, -normal, gas),
        atol=2.0e-12,
    )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [("q_aa", -1.0), ("q_at", -1.0), ("q_aa", np.inf), ("q_at", np.nan)],
)
def test_unbounded_flux_rejects_invalid_dissipation_coefficients(parameter, value):
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.0, 0.0, 0.0, 1.0]), gas)

    with pytest.raises(ValueError, match=parameter):
        unbounded_cross_mode_flux(
            state,
            state,
            np.array([1.0, 0.0]),
            gas,
            **{parameter: value},
        )


def test_unbounded_cross_mode_constants_match_certified_values():
    assert BETA_A == 11.0 / 20.0
    assert C_TC == 1.0 / 5.0
    assert DEFAULT_Q_AA == 66.0 / 5.0
    assert DEFAULT_Q_AT == 0.0


def test_unbounded_acoustic_coordinates_accept_exact_constraint_boundary():
    m = np.array([0.0, 1.0, 3.0])
    mu = np.array([0.0, -1.0, 3.0])

    kernel = unbounded_acoustic_kernel(m, mu)

    assert np.all(np.isfinite(kernel))


@pytest.mark.parametrize(
    ("m", "mu"),
    [
        (np.array([-np.finfo(float).eps]), np.array([0.0])),
        (np.array([1.0]), np.array([1.0 + 128.0 * np.finfo(float).eps])),
        (np.array([2.0]), np.array([-2.0 - 256.0 * np.finfo(float).eps])),
    ],
)
def test_unbounded_acoustic_coordinates_reject_values_outside_constraints(m, mu):
    with pytest.raises(ValueError, match=r"m >= 0 and abs\(mu\) <= m"):
        unbounded_acoustic_kernel(m, mu)


def test_unbounded_acoustic_kernel_matches_certified_formula_and_is_psd():
    m = np.array([0.0, 1.0e-6, 1.0, 3.0, 10.0, 1.0e3])
    mu = np.array([0.0, -0.5e-6, 1.0, -2.5, 7.5, -999.0])
    kernel = unbounded_acoustic_kernel(m, mu)
    r = (1.0 - m) / (1.0 + m)
    theta = m * np.sqrt(1.0 + r * r)
    d = 0.5 * m * r
    expected = np.stack(
        (
            np.stack((theta + d, mu), axis=-1),
            np.stack((mu, theta - d), axis=-1),
        ),
        axis=-2,
    )
    np.testing.assert_allclose(kernel, expected, atol=2.0e-13)
    assert np.min(np.linalg.eigvalsh(kernel)) >= -2.0e-12


def test_unbounded_square_root_reconstructs_full_four_mode_kernel():
    m = np.array([0.0, 0.7, 3.0, 10.0])
    mu = np.array([0.0, 0.2, -2.0, 9.5])
    root, diagnostics = _unbounded_d0_square_root(m, mu)
    reconstructed = root @ np.swapaxes(root, -1, -2)
    np.testing.assert_allclose(
        reconstructed[..., :2, :2],
        unbounded_acoustic_kernel(m, mu),
        atol=2.0e-12,
    )
    np.testing.assert_allclose(reconstructed[..., 2, 2], m, atol=2.0e-12)
    np.testing.assert_allclose(reconstructed[..., 3, 3], m, atol=2.0e-12)
    assert np.min(diagnostics["acoustic_min_eigenvalue"]) >= -2.0e-12


def test_unbounded_square_root_reconstructs_finite_kernel_without_overflow():
    m = np.array([1.4e154])
    mu = m.copy()
    acoustic = unbounded_acoustic_kernel(m, mu)

    root, diagnostics = _unbounded_d0_square_root(m, mu)
    reconstructed = root @ np.swapaxes(root, -1, -2)

    assert np.all(np.isfinite(acoustic))
    assert np.all(np.isfinite(root))
    np.testing.assert_allclose(
        reconstructed[..., :2, :2], acoustic, rtol=5.0e-15
    )
    assert np.all(np.isfinite(diagnostics["acoustic_min_eigenvalue"]))
    assert np.all(np.isfinite(diagnostics["acoustic_norm"]))


def test_acoustic_norm_diagnostic_is_exact_spectral_norm_at_mach_one():
    _, diagnostics = _unbounded_d0_square_root(np.array([1.0]), np.array([0.0]))

    assert diagnostics["acoustic_norm"][0] == 1.0


def test_acoustic_norm_diagnostic_matches_numpy_spectral_norm_on_random_finite_states():
    rng = np.random.default_rng(1701)
    m = rng.uniform(0.0, 1.0e4, size=128)
    mu = rng.uniform(-1.0, 1.0, size=128) * m
    kernel = unbounded_acoustic_kernel(m, mu)

    _, diagnostics = _unbounded_d0_square_root(m, mu)

    expected = np.linalg.norm(kernel, ord=2, axis=(-2, -1))
    np.testing.assert_allclose(diagnostics["acoustic_norm"], expected, rtol=4.0e-15)


def test_unbounded_kernel_and_nonacoustic_background_have_required_asymptotic_scaling():
    large = np.array([1.0e3, 1.0e4])
    kernel_norm = np.linalg.norm(
        unbounded_acoustic_kernel(large, 0.5 * large), axis=(-2, -1)
    )
    assert kernel_norm[1] / kernel_norm[0] == pytest.approx(10.0, rel=2.0e-3)
    t_small = np.array([1.0e-5, 1.0e-4]) / (
        1.0 + np.array([1.0e-5, 1.0e-4])
    )
    tc_small = C_TC * np.array([1.0e-5, 1.0e-4]) * t_small
    assert tc_small[1] / tc_small[0] == pytest.approx(100.0, rel=3.0e-4)
    t_large = large / (1.0 + large)
    tc_large = C_TC * large * t_large
    assert tc_large[1] / tc_large[0] == pytest.approx(10.0, rel=2.0e-3)
