import json

import numpy as np
import pytest

from solver.cases.normal_shock import run_steady_normal_shock_with_method
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
    sound_speed,
)
from solver.core.jfnk import JfnkControls, solve_scaled_jfnk
from solver.core.steady_ptc import (
    PtcControls,
    PtcFailure,
    StateAudit,
    solve_steady_ptc,
    steady_residual_rms,
)
from solver.diagnostics.steady_normal_shock import (
    compare_steady_profiles,
    dimensionless_shock_metrics,
    entropy_psd_margins,
    normal_shock_reference_scales,
    overshoot_gate_limit,
    tv_excess_gate_limit,
)
from solver.experiments.unbounded_variants import make_unbounded_method
from solver.fluxes.unbounded_cross_mode import unbounded_cross_mode_dissipation
from solver.core.implicit_integrator import build_sparse_ilu_preconditioner
from solver.experiments.steady_ptc_failure_d1 import (
    build_steady_setup,
    piecewise_rankine_hugoniot_state,
)


UPSTREAM = np.array([1.0, 3.0, 0.0, 1.0])
DOWNSTREAM = np.array([2.0, 1.5, 0.0, 4.0])


def test_normal_shock_reference_scales_are_fixed_rankine_hugoniot_scales():
    gas = IdealGas()
    scales = normal_shock_reference_scales(
        UPSTREAM,
        DOWNSTREAM,
        nx=5,
        x_min=-0.5,
        x_max=0.5,
        gas=gas,
    )
    conservative_upstream = primitive_to_conservative(UPSTREAM, gas)
    conservative_downstream = primitive_to_conservative(DOWNSTREAM, gas)
    expected_components = np.maximum(
        1.0, np.maximum(np.abs(conservative_upstream), np.abs(conservative_downstream))
    )

    assert scales.state_scale.shape == (1, 5, 4)
    np.testing.assert_allclose(scales.state_scale[0, 0], expected_components)
    np.testing.assert_allclose(scales.state_scale[0, -1], expected_components)
    assert scales.length_reference == 1.0
    assert scales.sound_speed_reference == pytest.approx(np.sqrt(1.4))
    assert scales.dimensionless_factor == pytest.approx(1.0 / np.sqrt(1.4))


def test_dimensionless_metrics_cover_monotone_and_controlled_extrema():
    x = np.linspace(0.0, 1.0, 7)
    density = np.array([1.0, 1.1, 1.4, 1.7, 2.0, 2.1, 1.95])
    pressure = np.array([0.94, 1.0, 1.5, 2.5, 4.0, 4.3, 4.0])

    metrics = dimensionless_shock_metrics(
        x, density, pressure, upstream=UPSTREAM, downstream=DOWNSTREAM, dx=0.1
    )

    assert metrics["density_overshoot"] == pytest.approx(0.1)
    assert metrics["density_undershoot"] == 0.0
    assert metrics["pressure_overshoot"] == pytest.approx(0.1)
    assert metrics["pressure_undershoot"] == pytest.approx(0.02)
    assert metrics["density_tv"] == pytest.approx(1.25)
    assert metrics["density_tv_excess"] == pytest.approx(0.25)
    assert metrics["pressure_tv"] == pytest.approx((3.36 + 0.3) / 3.0)
    assert metrics["pressure_tv_excess"] == pytest.approx(0.22)
    assert metrics["pressure_min_over_upstream"] == pytest.approx(0.94)


def test_zero_reference_gate_limits_use_absolute_floors_without_division():
    assert overshoot_gate_limit(0.0) == 0.005
    assert overshoot_gate_limit(0.01) == pytest.approx(0.0105)
    assert tv_excess_gate_limit(0.0) == 0.005
    assert tv_excess_gate_limit(0.2) == pytest.approx(0.21)


def _smooth_profiles(x, shift, thickness_cells, dx):
    normalized = 0.5 * (1.0 + np.tanh((x - shift) / (thickness_cells * dx)))
    density = UPSTREAM[0] + (DOWNSTREAM[0] - UPSTREAM[0]) * normalized
    pressure = UPSTREAM[3] + (DOWNSTREAM[3] - UPSTREAM[3]) * normalized
    return density, pressure


def test_aligned_profiles_ignore_harmless_subcell_translation():
    dx = 0.002
    x = np.arange(-1.0, 1.0 + dx / 2.0, dx)
    density_a, pressure_a = _smooth_profiles(x, 0.0, 20.0, dx)
    density_b, pressure_b = _smooth_profiles(x, 0.03 * dx, 20.0, dx)

    comparison = compare_steady_profiles(
        x,
        density_a,
        pressure_a,
        x,
        density_b,
        pressure_b,
        upstream=UPSTREAM,
        downstream=DOWNSTREAM,
        dx=dx,
    )

    assert comparison.passed
    assert comparison.failure_code is None
    assert comparison.shock_position_difference == pytest.approx(0.03 * dx, rel=2.0e-3)
    assert comparison.density_rms <= 1.0e-5
    assert comparison.pressure_linf <= 1.0e-4


def test_aligned_profiles_reject_shape_change_as_steady_branch_mismatch():
    dx = 0.002
    x = np.arange(-1.0, 1.0 + dx / 2.0, dx)
    density_a, pressure_a = _smooth_profiles(x, 0.0, 20.0, dx)
    density_b, pressure_b = _smooth_profiles(x, 0.03 * dx, 10.0, dx)

    comparison = compare_steady_profiles(
        x,
        density_a,
        pressure_a,
        x,
        density_b,
        pressure_b,
        upstream=UPSTREAM,
        downstream=DOWNSTREAM,
        dx=dx,
    )

    assert not comparison.passed
    assert comparison.failure_code == "steady_branch_mismatch"
    assert comparison.density_rms > 1.0e-5


@pytest.mark.parametrize(
    ("entropy_value", "psd_value", "expected"),
    ((-0.5e-12, -0.5e-11, True), (-2.0e-12, -2.0e-11, False)),
)
def test_entropy_and_psd_scaled_tolerances_persist_worst_indices(
    entropy_value, psd_value, expected
):
    audit = entropy_psd_margins(
        entropy_production=np.array([1.0, entropy_value, 0.5]),
        entropy_scale=np.ones(3),
        psd_eigenvalue=np.array([0.1, 0.0, psd_value]),
        psd_norm=np.ones(3),
        interface_indices=np.array([7, 8, 9]),
    )

    assert audit.passed is expected
    assert audit.entropy_interface_index == 8
    assert audit.psd_interface_index == 9
    assert audit.minimum_scaled_entropy_margin == pytest.approx(entropy_value)
    assert audit.minimum_scaled_psd_margin == pytest.approx(psd_value)


def _profile_from_run(run):
    x = run.mesh.xlim[0] + (np.arange(run.mesh.nx) + 0.5) * run.mesh.dx
    primitive = conservative_to_primitive(run.state, IdealGas())[0]
    return x, primitive[:, 0], primitive[:, 3]


def test_small_grid_mach3_steady_runner_passes_both_startups_and_alignment():
    method = make_unbounded_method("saturated", q_aa=13.2, q_at=0.0)
    first = run_steady_normal_shock_with_method(
        method, 3.0, nx=16, initial_cfl=0.05
    )
    second = run_steady_normal_shock_with_method(
        method, 3.0, nx=16, initial_cfl=0.1
    )

    assert first.history.converged and second.history.converged
    assert first.metrics["r_abs"] <= 1.0e-8
    assert first.metrics["r_rel"] <= 1.0e-10
    comparison = compare_steady_profiles(
        *_profile_from_run(first),
        *_profile_from_run(second),
        upstream=first.upstream,
        downstream=first.downstream,
        dx=first.mesh.dx,
    )
    assert comparison.passed


def test_qat_interface_quadratic_entropy_contribution_is_machine_zero_in_1d():
    gas = IdealGas()
    rng = np.random.default_rng(20260824)
    left_primitive = np.column_stack(
        (
            rng.uniform(0.5, 3.0, 20),
            rng.uniform(-4.0, 4.0, 20),
            np.zeros(20),
            rng.uniform(0.4, 8.0, 20),
        )
    )
    right_primitive = np.column_stack(
        (
            rng.uniform(0.5, 3.0, 20),
            rng.uniform(-4.0, 4.0, 20),
            np.zeros(20),
            rng.uniform(0.4, 8.0, 20),
        )
    )
    left = primitive_to_conservative(left_primitive, gas)
    right = primitive_to_conservative(right_primitive, gas)
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)

    for q_aa in (13.2, 7.92):
        without, _ = unbounded_cross_mode_dissipation(
            left, right, np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=0.0
        )
        with_channel, _ = unbounded_cross_mode_dissipation(
            left, right, np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=1.32
        )
        difference = with_channel - without
        contribution = 0.5 * np.einsum(
            "...i,...ij,...j->...", entropy_jump, difference, entropy_jump
        )
        scale = np.maximum(
            1.0,
            0.5
            * np.sum(entropy_jump**2, axis=-1)
            * np.linalg.norm(difference, ord=2, axis=(-2, -1)),
        )
        assert np.all(np.abs(contribution) <= 256.0 * np.finfo(float).eps * scale)


def test_end_to_end_steady_state_is_invariant_to_qat_at_reference_qaa():
    without = run_steady_normal_shock_with_method(
        make_unbounded_method("without", 13.2, 0.0),
        3.0,
        nx=16,
        initial_cfl=0.05,
    )
    with_channel = run_steady_normal_shock_with_method(
        make_unbounded_method("with", 13.2, 1.32),
        3.0,
        nx=16,
        initial_cfl=0.05,
    )

    np.testing.assert_allclose(with_channel.state, without.state, rtol=0.0, atol=2.0e-13)
    comparison = compare_steady_profiles(
        *_profile_from_run(without),
        *_profile_from_run(with_channel),
        upstream=without.upstream,
        downstream=without.downstream,
        dx=without.mesh.dx,
    )
    assert comparison.passed


@pytest.mark.parametrize("q_aa", (13.2, 7.92))
def test_mach10_nx40_ptc_enters_and_converges_from_both_frozen_startups(q_aa):
    method = make_unbounded_method(f"qaa_{q_aa:g}", q_aa, 0.0)

    for initial_cfl in (0.05, 0.1):
        result = run_steady_normal_shock_with_method(
            method, 10.0, nx=40, initial_cfl=initial_cfl
        )
        assert result.history.converged
        assert result.metrics["r_abs"] <= 1.0e-8
        assert result.metrics["r_rel"] <= 1.0e-10
        assert result.metrics["rho_min"] > 0.0
        assert result.metrics["p_min"] > 0.0


F5_ALLOWED_TERMINAL_CODES = frozenset(
    {
        "gmres_exhausted",
        "line_search_exhausted",
        "newton_exhausted",
        "preconditioner_failure",
        "jvp_perturbation_failure",
        "nonfinite_state",
        "nonphysical_state",
        "pseudo_cfl_floor",
        "reject_limit",
        "steady_step_limit",
        "attempt_limit",
        "ptc_no_progress",
    }
)


def test_d1_n200_mach3_plateau_ptc_recovery_is_audited_and_fail_closed():
    fixture_path = "solver/tests/fixtures/steady_ptc_d1_n200_mach3_cfl005_endpoint"
    fixture = np.load(f"{fixture_path}.npz")
    metadata = json.loads(open(f"{fixture_path}.json", encoding="utf-8").read())
    state = fixture["state"]
    setup = build_steady_setup(mach=3.0, nx=200)
    state_scale = setup["state_scale"]
    captured_initial_states = []

    def spectral_radius(candidate):
        primitive = conservative_to_primitive(candidate, setup["gas"])
        return float(
            np.max(np.abs(primitive[..., 1]) + sound_speed(candidate, setup["gas"]))
        )

    def state_validator(candidate):
        density_min = float(np.min(candidate[..., 0]))
        pressure_min = float(np.min(pressure(candidate, setup["gas"])))
        finite = bool(np.all(np.isfinite(candidate)))
        return StateAudit(
            finite=finite,
            physical=finite and density_min > 0.0 and pressure_min > 0.0,
            density_min=density_min,
            pressure_min=pressure_min,
        )

    def spy_algebraic_solver(initial, residual, scale, context):
        captured_initial_states.append(initial.copy())
        return solve_scaled_jfnk(
            initial,
            residual,
            scale,
            setup["gas"],
            JfnkControls(),
            build_sparse_ilu_preconditioner,
            convergence_target=context.pseudo_be_target_rms,
        )

    reference_residual = steady_residual_rms(
        piecewise_rankine_hugoniot_state(setup),
        setup["rhs"],
        state_scale,
        setup["dimensionless_factor"],
    )
    try:
        final_state, history = solve_steady_ptc(
            state,
            rhs=setup["rhs"],
            state_scale=state_scale,
            dimensionless_factor=setup["dimensionless_factor"],
            reference_residual=reference_residual,
            initial_cfl=metadata["plateau_cfl"],
            dx=setup["mesh"].dx,
            spectral_radius=spectral_radius,
            state_validator=state_validator,
            algebraic_solver=spy_algebraic_solver,
            controls=PtcControls(solver_protocol="v1_1"),
        )
        failure = None
    except PtcFailure as error:
        final_state, history, failure = error.state, error.history, error

    assert failure is None or failure.code in F5_ALLOWED_TERMINAL_CODES
    assert len(history.attempts) >= 2
    first, second = history.attempts[:2]
    assert first.reason == "line_search_exhausted"
    assert first.accepted is False
    assert first.accepted_step_index == 0
    assert history.attempts[0].lambda_max == pytest.approx(
        metadata["plateau_lambda_max"], rel=1.0e-14
    )
    assert first.dtau == pytest.approx(metadata["dtau"], rel=0.0, abs=1.0e-15)
    assert first.cfl_next == pytest.approx(first.cfl / 2.0)
    assert second.cfl == pytest.approx(first.cfl_next)
    assert second.dtau == pytest.approx(first.dtau / 2.0, rel=1.0e-12)
    np.testing.assert_array_equal(captured_initial_states[1], state)
    assert first.pseudo_be_initial_rms is not None
    assert first.pseudo_be_floor_rms is not None
    assert first.pseudo_be_target_rms is not None
    assert first.algebraic_audit is not None
    assert first.spatial_gate_checked_pre_attempt
    assert not first.spatial_gate_passed_pre_attempt
    assert not first.spatial_gate_checked_post_attempt

    meaningful_progress = any(
        row.accepted
        and row.scaled_state_update_rms is not None
        and row.floating_point_update_threshold is not None
        and row.scaled_state_update_rms > row.floating_point_update_threshold
        and row.r_abs_out is not None
        and row.r_abs_out < row.r_abs_in
        for row in history.attempts
    )
    structured_failure = (
        failure is not None and failure.code in F5_ALLOWED_TERMINAL_CODES
    )
    assert meaningful_progress or structured_failure
    for row in history.attempts:
        if row.accepted and not row.spatial_gate_passed_post_attempt:
            assert row.scaled_state_update_rms is not None
            assert row.floating_point_update_threshold is not None
            assert row.scaled_state_update_rms > row.floating_point_update_threshold
    assert history.accepted_steps == sum(row.accepted for row in history.attempts)
    if not any(row.accepted for row in history.attempts):
        np.testing.assert_array_equal(final_state, state)
