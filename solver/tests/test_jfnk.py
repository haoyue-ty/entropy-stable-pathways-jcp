import numpy as np
import pytest

from solver.core.jfnk import (
    JfnkControls,
    JfnkFailure,
    JvpPerturbationFailure,
    centered_scaled_jvp,
    scaled_rms,
    solve_scaled_jfnk,
)
from solver.core.euler import IdealGas


def test_scaled_rms_uses_the_supplied_fixed_component_scale():
    value = np.array([[[2.0, 30.0, 4.0, 50.0]]])
    scale = np.array([[[2.0, 10.0, 4.0, 25.0]]])

    assert scaled_rms(value, scale) == pytest.approx(np.sqrt(15.0 / 4.0))


def test_centered_scaled_jvp_matches_explicit_directional_derivative():
    state = np.array([1.2, 0.3, 2.0])
    direction = np.array([0.4, -0.2, 0.5])

    def residual(z):
        return np.array(
            [z[0] ** 2 + z[1], np.sin(z[1]) + z[2], z[0] * z[2]]
        )

    expected = np.array(
        [
            2 * state[0] * direction[0] + direction[1],
            np.cos(state[1]) * direction[1] + direction[2],
            direction[0] * state[2] + state[0] * direction[2],
        ]
    )

    actual, audit = centered_scaled_jvp(
        state, direction, residual, lambda z: z, lambda _: True
    )

    np.testing.assert_allclose(actual, expected, rtol=2.0e-7, atol=2.0e-9)
    assert audit.contractions == 0
    assert audit.epsilon_used == pytest.approx(audit.epsilon_nominal)


def test_centered_scaled_jvp_contracts_by_powers_of_two_before_residual_calls():
    state = np.array([1.0, 2.0])
    direction = np.array([0.5, -0.25])
    epsilon_nominal = (
        np.finfo(float).eps ** (1.0 / 3.0)
        * (1.0 + np.linalg.norm(state))
        / np.linalg.norm(direction)
    )
    physical_checks = []
    residual_calls = []

    def is_physical(candidate):
        physical_checks.append(candidate.copy())
        return np.linalg.norm(candidate - state) <= 0.75 * epsilon_nominal * np.linalg.norm(
            direction
        )

    def residual(candidate):
        residual_calls.append(candidate.copy())
        return candidate**2

    actual, audit = centered_scaled_jvp(
        state, direction, residual, lambda z: z, is_physical
    )

    assert audit.contractions == 1
    assert audit.epsilon_used == pytest.approx(epsilon_nominal / 2.0)
    assert len(physical_checks) == 4
    assert len(residual_calls) == 2
    np.testing.assert_allclose(actual, 2.0 * state * direction, rtol=2.0e-7)


def test_centered_scaled_jvp_exhaustion_is_structured_and_never_evaluates_residual():
    residual_calls = []

    with pytest.raises(JvpPerturbationFailure) as caught:
        centered_scaled_jvp(
            np.array([1.0]),
            np.array([1.0]),
            lambda z: residual_calls.append(z) or z,
            lambda z: z,
            lambda _: False,
            max_contractions=10,
        )

    assert residual_calls == []
    assert caught.value.max_contractions == 10
    assert caught.value.epsilon_nominal > 0.0


def test_centered_scaled_jvp_zero_direction_returns_exact_zero_without_callbacks():
    callbacks = []

    value, audit = centered_scaled_jvp(
        np.array([1.0, 2.0]),
        np.zeros(2),
        lambda z: callbacks.append("residual") or z,
        lambda z: callbacks.append("physical-map") or z,
        lambda z: callbacks.append("physical-check") or True,
    )

    np.testing.assert_array_equal(value, np.zeros(2))
    assert callbacks == []
    assert audit.epsilon_nominal == 0.0
    assert audit.epsilon_used == 0.0
    assert audit.contractions == 0


def test_centered_scaled_jvp_is_invariant_to_equivalent_physical_component_scaling():
    scaled_state = np.array([1.2, 0.3, 2.0])
    direction = np.array([0.4, -0.2, 0.5])

    def scaled_residual(z):
        return np.array([z[0] ** 2 + z[1], z[1] * z[2], np.exp(0.1 * z[2])])

    first, _ = centered_scaled_jvp(
        scaled_state,
        direction,
        scaled_residual,
        lambda z: np.array([2.0, 3.0, 5.0]) * z,
        lambda physical: np.all(physical > 0.0),
    )
    second, _ = centered_scaled_jvp(
        scaled_state,
        direction,
        scaled_residual,
        lambda z: np.array([200.0, 0.03, 50_000.0]) * z,
        lambda physical: np.all(physical > 0.0),
    )

    np.testing.assert_allclose(first, second, rtol=0.0, atol=0.0)


def _state(density: float) -> np.ndarray:
    return np.array([[[density, 0.0, 0.0, 2.5]]])


def _identity_preconditioner(_residual, state, _scale):
    from scipy.sparse.linalg import LinearOperator

    return LinearOperator((state.size, state.size), matvec=lambda value: value)


def test_jfnk_controls_are_exactly_the_frozen_protocol_values():
    controls = JfnkControls()

    assert controls.newton_tolerance == 1.0e-9
    assert controls.newton_max_iterations == 30
    assert controls.armijo_c1 == 1.0e-4
    assert controls.max_backtracks == 10
    assert controls.gmres_rtol == 1.0e-4
    assert controls.gmres_atol == 0.0
    assert controls.gmres_restart == 40
    assert controls.gmres_max_cycles == 40
    assert controls.stagnation_ratio == 0.9
    assert controls.stagnation_count == 2


def test_attempt_specific_target_prevents_sub_absolute_tolerance_zero_newton_return():
    initial = _state(1.0)
    target = initial.copy()
    target[..., 0] += 1.0e-9

    def residual(candidate):
        return candidate - target

    legacy_state, legacy_audit = solve_scaled_jfnk(
        initial,
        residual,
        np.ones_like(initial),
        IdealGas(),
        JfnkControls(),
        _identity_preconditioner,
    )
    forced_state, forced_audit = solve_scaled_jfnk(
        initial,
        residual,
        np.ones_like(initial),
        IdealGas(),
        JfnkControls(),
        _identity_preconditioner,
        convergence_target=5.0e-12,
    )

    assert legacy_audit.initial_residual == pytest.approx(5.0e-10)
    assert legacy_audit.newton_iterations == 0
    np.testing.assert_array_equal(legacy_state, initial)
    assert forced_audit.newton_iterations >= 1
    assert forced_audit.gmres_inner_iterations >= 1
    assert forced_audit.final_residual <= 5.0e-12
    np.testing.assert_allclose(forced_state, target, rtol=0.0, atol=1.0e-13)


@pytest.mark.parametrize("target", (0.0, -1.0, float("nan"), float("inf")))
def test_attempt_specific_target_must_be_finite_and_positive(target):
    with pytest.raises(ValueError, match="convergence_target"):
        solve_scaled_jfnk(
            _state(1.0),
            lambda candidate: candidate - _state(1.0),
            np.ones((1, 1, 4)),
            IdealGas(),
            JfnkControls(),
            _identity_preconditioner,
            convergence_target=target,
        )


def test_jfnk_deep_armijo_search_accepts_alpha_one_over_64():
    target = _state(1.0)

    def residual(candidate):
        value = candidate - target
        value[..., 0] = candidate[..., 0] ** 2 - 1.0
        return value

    solution, audit = solve_scaled_jfnk(
        _state(0.01),
        residual,
        np.ones((1, 1, 4)),
        IdealGas(),
        JfnkControls(),
        _identity_preconditioner,
    )

    assert audit.converged
    assert audit.newton_records[0].accepted_alpha == pytest.approx(1.0 / 64.0)
    assert solution[..., 0] == pytest.approx(1.0)


def test_jfnk_can_converge_after_more_than_twelve_newton_iterations():
    target_density_squared = 1.0e-20

    def residual(candidate):
        value = candidate - _state(1.0e-10)
        value[..., 0] = candidate[..., 0] ** 2 - target_density_squared
        return value

    _, audit = solve_scaled_jfnk(
        _state(1.0),
        residual,
        np.ones((1, 1, 4)),
        IdealGas(),
        JfnkControls(),
        _identity_preconditioner,
    )

    assert audit.converged
    assert 12 < audit.newton_iterations <= 30


def test_jfnk_checks_trial_positivity_before_evaluating_its_residual():
    evaluated_densities = []

    def residual(candidate):
        density = float(candidate[..., 0].min())
        if density <= 0.0:
            raise AssertionError("residual evaluated before positivity")
        evaluated_densities.append(density)
        value = candidate - _state(0.0)
        value[..., 0] = candidate[..., 0] ** 2 + 1.0
        return value

    with pytest.raises(JfnkFailure) as caught:
        solve_scaled_jfnk(
            _state(0.1),
            residual,
            np.ones((1, 1, 4)),
            IdealGas(),
            JfnkControls(),
            _identity_preconditioner,
        )

    first_update = caught.value.audit.newton_records[0]
    assert min(evaluated_densities) > 0.0
    assert any(not trial.physical for trial in first_update.line_search_trials)
    assert all(
        trial.scaled_residual_rms is None
        for trial in first_update.line_search_trials
        if not trial.physical
    )


def test_jfnk_calls_gmres_with_frozen_keywords_and_checks_true_residual(monkeypatch):
    import solver.core.jfnk as module
    from scipy.sparse.linalg import gmres as scipy_gmres

    calls = []

    def recording_gmres(*args, **kwargs):
        calls.append(kwargs.copy())
        return scipy_gmres(*args, **kwargs)

    monkeypatch.setattr(module, "gmres", recording_gmres)
    target = _state(1.0)
    _, audit = solve_scaled_jfnk(
        _state(1.1),
        lambda candidate: candidate - target,
        np.ones((1, 1, 4)),
        IdealGas(),
        JfnkControls(),
        _identity_preconditioner,
    )

    assert calls
    assert calls[0]["rtol"] == 1.0e-4
    assert calls[0]["atol"] == 0.0
    assert calls[0]["restart"] == 40
    assert calls[0]["maxiter"] == 40
    assert calls[0]["callback_type"] == "pr_norm"
    gmres_record = audit.newton_records[0].gmres_attempts[0]
    assert gmres_record.true_residual_converged
    assert gmres_record.inner_iterations <= 1600
    assert gmres_record.matvecs >= gmres_record.jvp_calls >= 1


def test_first_gmres_failure_refreshes_once_and_second_failure_is_structured(monkeypatch):
    import solver.core.jfnk as module

    builds = []

    def builder(residual, state, scale):
        builds.append(state.copy())
        return _identity_preconditioner(residual, state, scale)

    def failed_gmres(operator, right_hand_side, **kwargs):
        kwargs["callback"](1.0)
        return np.zeros_like(right_hand_side), 1

    monkeypatch.setattr(module, "gmres", failed_gmres)

    with pytest.raises(JfnkFailure) as caught:
        solve_scaled_jfnk(
            _state(1.1),
            lambda candidate: candidate - _state(1.0),
            np.ones((1, 1, 4)),
            IdealGas(),
            JfnkControls(),
            builder,
        )

    assert caught.value.code == "gmres_exhausted"
    assert len(builds) == 2
    assert [event.reason for event in caught.value.audit.ilu_events] == [
        "attempt_start",
        "gmres_failure",
    ]
    assert len(caught.value.audit.newton_records[0].gmres_attempts) == 2


def test_two_consecutive_slow_newton_updates_refresh_at_current_iterate():
    builds = []

    def builder(residual, state, scale):
        builds.append(float(state[..., 0].item()))
        return _identity_preconditioner(residual, state, scale)

    def residual(candidate):
        value = candidate - _state(1.0)
        value[..., 0] = 1.0 + 0.01 * candidate[..., 0]
        return value

    with pytest.raises(JfnkFailure) as caught:
        solve_scaled_jfnk(
            _state(1.0),
            residual,
            np.ones((1, 1, 4)),
            IdealGas(),
            JfnkControls(),
            builder,
        )

    stagnation_events = [
        event for event in caught.value.audit.ilu_events if event.reason == "stagnation"
    ]
    assert len(stagnation_events) == 1
    assert len(builds) >= 2
    assert builds[1] == pytest.approx(
        caught.value.audit.newton_records[1].accepted_density_min
    )


@pytest.mark.parametrize(
    "bad_state",
    (
        _state(-1.0),
        np.array([[[1.0, 0.0, 0.0, -1.0]]]),
        np.array([[[np.nan, 0.0, 0.0, 2.5]]]),
    ),
)
def test_jfnk_nonphysical_or_nonfinite_base_state_has_complete_context(bad_state):
    expected = "nonfinite_state" if not np.all(np.isfinite(bad_state)) else "nonphysical_state"

    with pytest.raises(JfnkFailure) as caught:
        solve_scaled_jfnk(
            bad_state,
            lambda candidate: candidate,
            np.ones_like(bad_state),
            IdealGas(),
            JfnkControls(),
            _identity_preconditioner,
        )

    assert caught.value.code == expected
    assert "density_min" in caught.value.context
    assert "pressure_min" in caught.value.context
