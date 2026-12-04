from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from solver.core.steady_ptc import (
    PtcControls,
    PtcFailure,
    StateAudit,
    solve_steady_ptc,
    steady_residual_rms,
)


def _valid(state):
    value = float(np.min(state))
    return StateAudit(
        finite=bool(np.all(np.isfinite(state))),
        physical=bool(np.all(np.isfinite(state)) and value > 0.0),
        density_min=value,
        pressure_min=value,
    )


def _successful_audit():
    return SimpleNamespace(converged=True, final_residual=0.0)


def _failed_audit(code="gmres_exhausted"):
    return SimpleNamespace(converged=False, final_residual=1.0, failure_code=code)


def _solve(initial, algebraic_solver, **overrides):
    options = {
        "rhs": lambda state: state,
        "state_scale": np.ones_like(initial),
        "dimensionless_factor": 1.0,
        "reference_residual": 10.0,
        "initial_cfl": 0.1,
        "dx": 1.0,
        "spectral_radius": lambda state: 2.0,
        "state_validator": _valid,
        "algebraic_solver": algebraic_solver,
        "controls": replace(
            PtcControls(),
            steady_absolute_tolerance=1.0,
            steady_relative_tolerance=1.0,
        ),
    }
    options.update(overrides)
    return solve_steady_ptc(initial, **options)


def test_ptc_controls_are_exactly_the_frozen_protocol_values():
    controls = PtcControls()

    assert controls.cfl_min == 1.0e-4
    assert controls.cfl_max == 1.0e6
    assert controls.residual_growth_limit == 1.2
    assert controls.ser_min_factor == 0.5
    assert controls.ser_max_factor == 2.0
    assert controls.residual_tiny == 1.0e-300
    assert controls.reject_limit == 8
    assert controls.steady_step_limit == 5000
    assert controls.attempt_limit == 10000
    assert controls.steady_absolute_tolerance == 1.0e-8
    assert controls.steady_relative_tolerance == 1.0e-10
    assert controls.solver_protocol == "v1_0"


def _v11_controls(**changes):
    return replace(PtcControls(solver_protocol="v1_1"), **changes)


def test_v11_pre_attempt_spatial_gate_avoids_algebraic_solver():
    calls = []

    def forbidden_solver(*_args):
        calls.append(True)
        raise AssertionError("algebraic solver must not be called")

    state, history = _solve(
        np.array([1.0e-9]),
        forbidden_solver,
        reference_residual=10.0,
        controls=_v11_controls(),
    )

    np.testing.assert_array_equal(state, np.array([1.0e-9]))
    assert history.converged
    assert calls == []


def test_v11_nonsteady_zero_update_fails_closed_without_an_accepted_step():
    def zero_solver(state, _residual, _scale, _context):
        return state.copy(), _successful_audit()

    with pytest.raises(PtcFailure) as caught:
        _solve(
            np.array([1.0]),
            zero_solver,
            reference_residual=1.0,
            controls=_v11_controls(
                steady_absolute_tolerance=1.0e-12,
                steady_relative_tolerance=1.0e-12,
            ),
        )

    failure = caught.value
    assert failure.code == "ptc_no_progress"
    assert failure.context["reason"] == "state_update_roundoff"
    assert failure.history.accepted_steps == 0
    assert failure.history.attempts[-1].accepted is False
    assert failure.history.attempts[-1].cfl_next == failure.history.attempts[-1].cfl
    assert failure.history.attempts[-1].scaled_state_update_rms <= failure.history.attempts[-1].floating_point_update_threshold


def test_v11_algebraic_resolution_floor_fails_before_calling_algebraic_solver():
    calls = []

    def forbidden_solver(*_args):
        calls.append(True)
        raise AssertionError("algebraic solver must not be called at the resolution floor")

    with pytest.raises(PtcFailure) as caught:
        _solve(
            np.array([1.0]),
            forbidden_solver,
            rhs=lambda state: np.full_like(state, 1.0e-14),
            reference_residual=1.0,
            controls=_v11_controls(
                steady_absolute_tolerance=1.0e-20,
                steady_relative_tolerance=1.0e-20,
            ),
        )

    assert caught.value.code == "ptc_no_progress"
    assert caught.value.context["reason"] == "algebraic_resolution_floor"
    assert caught.value.history.accepted_steps == 0
    assert calls == []


def test_v11_resolved_nonzero_candidate_retains_legacy_decision_cfl_and_state():
    candidate = np.array([0.5])

    def solver(_initial, _residual, _scale, _context):
        return candidate.copy(), _successful_audit()

    common = dict(
        reference_residual=1.0,
        controls=replace(
            PtcControls(),
            steady_absolute_tolerance=1.0e-12,
            steady_relative_tolerance=1.0e-12,
            steady_step_limit=1,
        ),
    )
    with pytest.raises(PtcFailure) as legacy:
        _solve(np.array([1.0]), solver, **common)
    with pytest.raises(PtcFailure) as v11:
        _solve(
            np.array([1.0]),
            solver,
            reference_residual=1.0,
            controls=_v11_controls(
                steady_absolute_tolerance=1.0e-12,
                steady_relative_tolerance=1.0e-12,
                steady_step_limit=1,
            ),
        )

    old = legacy.value.history.attempts[0]
    new = v11.value.history.attempts[0]
    assert new.accepted == old.accepted
    assert new.cfl_next == old.cfl_next
    np.testing.assert_array_equal(v11.value.state, legacy.value.state)


def test_steady_residual_rms_uses_fixed_scale_and_dimensionless_factor():
    state = np.array([2.0, 3.0])
    scale = np.array([2.0, 1.0])

    actual = steady_residual_rms(
        state,
        lambda candidate: np.array([candidate[0], 2.0 * candidate[1]]),
        scale,
        0.5,
    )

    assert actual == pytest.approx(np.sqrt((0.5**2 + 3.0**2) / 2.0))


def test_cross_parameter_r_rel_is_fixed_while_r_run_is_candidate_local():
    def candidate_one(_initial, _residual, _scale, _context):
        return np.array([1.0]), _successful_audit()

    _, first = _solve(np.array([4.0]), candidate_one)
    _, second = _solve(np.array([2.0]), candidate_one)

    assert first.attempts[0].r_abs_out == pytest.approx(1.0)
    assert first.attempts[0].r_rel_out == pytest.approx(0.1)
    assert second.attempts[0].r_rel_out == pytest.approx(0.1)
    assert first.attempts[0].r_run_out == pytest.approx(0.25)
    assert second.attempts[0].r_run_out == pytest.approx(0.5)


def test_lambda_and_dtau_are_frozen_across_all_newton_trial_evaluations():
    observations = []

    def inspecting_solver(initial, algebraic_residual, _scale, context):
        old = initial.copy()
        for trial in (np.array([3.0]), np.array([2.0]), np.array([1.0])):
            value = algebraic_residual(trial)
            inferred_dtau = float(((trial - old - value) / trial).item())
            observations.append(
                (context.lambda_max, context.dtau, inferred_dtau, context.cfl)
            )
        return np.array([1.0]), _successful_audit()

    _, history = _solve(np.array([4.0]), inspecting_solver)

    assert len(observations) == 3
    assert {item[0] for item in observations} == {2.0}
    assert {item[1] for item in observations} == {0.05}
    np.testing.assert_allclose([item[2] for item in observations], 0.05)
    assert history.attempts[0].lambda_max == 2.0
    assert history.attempts[0].dtau == pytest.approx(0.05)


def test_bounded_nonmonotone_acceptance_and_ser_updates_are_exact():
    candidates = iter((np.array([0.5]), np.array([0.55]), np.array([0.6655])))

    def scripted_solver(_initial, _residual, _scale, _context):
        return next(candidates), _successful_audit()

    controls = replace(
        PtcControls(),
        attempt_limit=3,
        steady_absolute_tolerance=1.0e-12,
        steady_relative_tolerance=1.0e-12,
    )
    with pytest.raises(PtcFailure) as caught:
        _solve(
            np.array([1.0]),
            scripted_solver,
            reference_residual=1.0,
            controls=controls,
        )

    attempts = caught.value.history.attempts
    assert [record.accepted for record in attempts] == [True, True, False]
    assert attempts[0].cfl_next == pytest.approx(0.2)
    assert attempts[1].cfl_next == pytest.approx(0.2 * 0.5 / 0.55)
    assert attempts[2].reason == "residual_growth_rejection"
    assert attempts[2].cfl_next == pytest.approx(attempts[2].cfl / 2.0)


def test_ser_zero_guard_doubles_without_division_and_clips_to_maximum():
    def zero_solver(_initial, _residual, _scale, _context):
        return np.array([1.0e-301]), _successful_audit()

    _, history = _solve(
        np.array([1.0]),
        zero_solver,
        initial_cfl=7.5e5,
        reference_residual=1.0,
        controls=PtcControls(),
    )

    assert history.attempts[0].accepted
    assert history.attempts[0].cfl_next == 1.0e6
    assert history.attempts[0].r_abs_out <= 1.0e-300


def test_rejected_attempt_preserves_the_last_accepted_state():
    initial_guesses = []

    def failed_solver(initial, _residual, _scale, _context):
        initial_guesses.append(initial.copy())
        return initial + 10.0, _failed_audit()

    controls = replace(
        PtcControls(),
        reject_limit=2,
        cfl_min=1.0e-8,
        steady_absolute_tolerance=1.0e-12,
        steady_relative_tolerance=1.0e-12,
    )
    with pytest.raises(PtcFailure) as caught:
        _solve(np.array([1.0]), failed_solver, controls=controls)

    assert caught.value.code == "reject_limit"
    assert len(initial_guesses) == 2
    np.testing.assert_array_equal(initial_guesses[0], initial_guesses[1])
    np.testing.assert_array_equal(caught.value.state, np.array([1.0]))


@pytest.mark.parametrize(
    ("scenario", "expected_code"),
    (
        ("cfl", "pseudo_cfl_floor"),
        ("reject", "reject_limit"),
        ("step", "steady_step_limit"),
        ("attempt", "attempt_limit"),
        ("nonfinite", "nonfinite_state"),
        ("nonphysical", "nonphysical_state"),
        ("unexpected", "unexpected_error"),
    ),
)
def test_every_ptc_terminal_code_preserves_history_and_context(scenario, expected_code):
    initial = np.array([1.0])

    def failed_solver(state, _residual, _scale, _context):
        return state, _failed_audit()

    def accepted_nonsteady(_state, _residual, _scale, _context):
        return np.array([0.9]), _successful_audit()

    controls = replace(
        PtcControls(),
        cfl_min=1.0e-8,
        reject_limit=10,
        attempt_limit=10,
        steady_step_limit=10,
        steady_absolute_tolerance=1.0e-12,
        steady_relative_tolerance=1.0e-12,
    )
    solver = failed_solver
    overrides = {}
    if scenario == "cfl":
        controls = replace(controls, cfl_min=1.0e-4)
        overrides["initial_cfl"] = 1.0e-4
    elif scenario == "reject":
        controls = replace(controls, reject_limit=1)
    elif scenario == "step":
        controls = replace(controls, steady_step_limit=1)
        solver = accepted_nonsteady
    elif scenario == "attempt":
        controls = replace(controls, attempt_limit=1)
    elif scenario == "nonfinite":
        initial = np.array([np.nan])
    elif scenario == "nonphysical":
        initial = np.array([-1.0])
    elif scenario == "unexpected":
        overrides["spectral_radius"] = lambda _state: (_ for _ in ()).throw(
            RuntimeError("synthetic")
        )

    with pytest.raises(PtcFailure) as caught:
        _solve(initial, solver, controls=controls, **overrides)

    assert caught.value.code == expected_code
    assert caught.value.history.terminal_code == expected_code
    assert caught.value.context["attempt_count"] == len(caught.value.history.attempts)
    assert caught.value.state is not None
