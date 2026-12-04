import numpy as np
import pytest
import json
from dataclasses import replace
from types import SimpleNamespace

from solver.cases.normal_shock import (
    NormalShockMethod,
    _method_flux,
    profile_diagnostics,
    run_normal_shock_with_method,
)
from solver.core.implicit_integrator import ImplicitHistory, ImplicitStepFailure
from solver.core.euler import IdealGas, primitive_to_conservative
from solver.core.mesh import CartesianMesh
from solver.experiments.scan_unbounded_qaa import (
    TIME_CONVERGENCE_REPRESENTATIVES,
    TIME_CONVERGENCE_STEPS,
    CandidateAssessment,
    QatAuditDecision,
    Q_AA_SCAN,
    evaluate_candidate,
    export_qaa_scan,
    export_time_convergence,
    main,
    run_qaa_scan,
    run_qat_zero_contribution_audit,
    run_time_convergence_study,
    select_candidate,
    select_common_steps,
    validate_time_convergence_matrix,
    validate_qat_audit,
)
from solver.experiments.unbounded_variants import make_unbounded_method


def _candidate_references(**updates):
    references = {
        "legacy_m3": {
            "shock_width_cells": 4.0,
            "pressure_tv": 1.2,
            "pressure_overshoot": 0.02,
            "density_overshoot": 0.02,
        },
        "saturated_m3": {
            "shock_width_cells": 4.0,
            "pressure_tv": 1.2,
            "pressure_overshoot": 0.02,
            "density_overshoot": 0.02,
        },
        "saturated_m10": {
            "shock_width_cells": 5.0,
            "pressure_tv": 1.3,
            "pressure_overshoot": 0.03,
            "density_overshoot": 0.03,
        },
    }
    for key, value in updates.items():
        references[key].update(value)
    return references


def _candidate_rows(**updates):
    rows = {
        3.0: {
            "status": "completed",
            "shock_width_cells": 3.1,
            "pressure_tv": 1.2,
            "pressure_overshoot": 0.02,
            "density_overshoot": 0.02,
            "pressure_undershoot": 0.01,
            "p_min": 0.99,
            "acoustic_min_eigenvalue": 0.0,
            "acoustic_norm_max": 10.0,
        },
        10.0: {
            "status": "completed",
            "shock_width_cells": 3.9,
            "pressure_tv": 1.3,
            "pressure_overshoot": 0.03,
            "density_overshoot": 0.03,
            "pressure_undershoot": 0.01,
            "p_min": 0.99,
            "acoustic_min_eigenvalue": 0.0,
            "acoustic_norm_max": 10.0,
        },
    }
    for mach, value in updates.items():
        rows[float(mach)].update(value)
    return rows


def test_candidate_gate_accepts_only_nonzero_qaa_meeting_both_mach_targets():
    assessment = evaluate_candidate(
        _candidate_rows(), _candidate_references(), q_aa=5.28
    )

    assert assessment.feasible
    assert assessment.score < 0.8
    zero = evaluate_candidate(_candidate_rows(), _candidate_references(), q_aa=0.0)
    assert not zero.feasible
    assert "q_aa_nonzero" in zero.reasons


@pytest.mark.parametrize(
    ("mach", "change", "reason"),
    (
        (3.0, {"shock_width_cells": 3.24}, "legacy_m3_width_target"),
        (3.0, {"p_min": 0.979}, "mach_3_pressure_positivity"),
        (3.0, {"pressure_tv": 1.2 * 1.051}, "mach_3_pressure_tv_limit"),
        (
            10.0,
            {"acoustic_min_eigenvalue": -1.01e-10, "acoustic_norm_max": 10.0},
            "mach_10_scaled_acoustic_psd",
        ),
    ),
)
def test_candidate_gate_rejects_frozen_boundary_violations(mach, change, reason):
    assessment = evaluate_candidate(
        _candidate_rows(**{str(mach): change}),
        _candidate_references(),
        q_aa=5.28,
    )

    assert not assessment.feasible
    assert reason in assessment.reasons


def test_candidate_gate_accumulates_every_failure_reason_without_short_circuiting():
    rows = _candidate_rows(
        **{
            "3.0": {
                "status": "failed",
                "shock_width_cells": np.nan,
                "pressure_tv": np.inf,
                "pressure_undershoot": 0.03,
                "p_min": 0.97,
                "acoustic_min_eigenvalue": -1.0,
            },
            "10.0": {
                "pressure_overshoot": 0.2,
                "density_overshoot": 0.2,
            },
        }
    )
    assessment = evaluate_candidate(rows, _candidate_references(), q_aa=0.0)

    assert not assessment.feasible
    assert len(assessment.reasons) >= 7
    assert "q_aa_nonzero" in assessment.reasons
    assert "mach_3_completed" in assessment.reasons
    assert "mach_3_pressure_undershoot_limit" in assessment.reasons
    assert "mach_10_pressure_overshoot_limit" in assessment.reasons
    assert "mach_10_density_overshoot_limit" in assessment.reasons


@pytest.mark.parametrize(
    ("reference", "candidate", "feasible"),
    (
        (0.02, 0.021, True),
        (0.02, np.nextafter(0.021, np.inf), False),
        (0.0, 0.005, True),
        (0.0, np.nextafter(0.005, np.inf), False),
    ),
)
def test_candidate_gate_uses_exact_overshoot_multiplier_and_absolute_floor(
    reference, candidate, feasible
):
    references = _candidate_references(
        legacy_m3={"pressure_overshoot": reference},
        saturated_m3={"pressure_overshoot": 0.5},
    )
    rows = _candidate_rows(**{"3.0": {"pressure_overshoot": candidate}})

    assessment = evaluate_candidate(rows, references, q_aa=5.28)

    assert assessment.feasible is feasible


@pytest.mark.parametrize(
    "change",
    (
        {"shock_width_cells": -1.0},
        {"pressure_tv": -1.0},
        {"pressure_overshoot": -1.0},
        {"density_overshoot": -1.0},
        {"pressure_undershoot": -1.0},
        {"acoustic_norm_max": -1.0},
    ),
)
def test_candidate_gate_rejects_negative_nonnegative_metrics(change):
    assessment = evaluate_candidate(
        _candidate_rows(**{"3.0": change}), _candidate_references(), q_aa=5.28
    )

    assert not assessment.feasible
    assert "mach_3_metric_domain" in assessment.reasons


def test_candidate_gate_rejects_failed_or_invalid_references():
    references = _candidate_references(
        legacy_m3={"status": "failed", "shock_width_cells": np.nan},
        saturated_m10={"pressure_tv": -1.0},
    )

    assessment = evaluate_candidate(_candidate_rows(), references, q_aa=5.28)

    assert not assessment.feasible
    assert "reference_legacy_m3_completed" in assessment.reasons
    assert "reference_legacy_m3_metric_domain" in assessment.reasons
    assert "reference_saturated_m10_metric_domain" in assessment.reasons
    assert "mach_3_reference_dependent_gates_unevaluable" not in assessment.reasons
    assert "mach_10_reference_dependent_gates_unevaluable" not in assessment.reasons
    assert "legacy_m3_width_target_unevaluable" in assessment.reasons
    assert "mach_3_pressure_tv_limit_unevaluable" in assessment.reasons
    assert "mach_3_pressure_overshoot_limit_unevaluable" in assessment.reasons
    assert "saturated_m10_width_target_unevaluable" in assessment.reasons
    assert "mach_10_pressure_tv_limit_unevaluable" in assessment.reasons
    assert "legacy_m3_width_target" not in assessment.reasons
    assert "mach_3_pressure_tv_limit" not in assessment.reasons
    assert assessment.score == np.inf


def test_candidate_score_is_infinite_when_only_saturated_m3_reference_is_invalid():
    references = _candidate_references(
        saturated_m3={"status": "failed", "shock_width_cells": np.nan}
    )

    assessment = evaluate_candidate(_candidate_rows(), references, q_aa=5.28)

    assert assessment.score == np.inf
    assert "mach_3_saturated_width_nonincrease_unevaluable" in assessment.reasons
    assert "legacy_m3_width_target" not in assessment.reasons


def test_candidate_decision_uses_exact_lowest_score_and_conservative_tie_break():
    assessments = [
        CandidateAssessment(3.96, True, 0.75, ()),
        CandidateAssessment(5.28, True, 0.75, ()),
        CandidateAssessment(7.92, True, 0.76, ()),
        CandidateAssessment(0.0, True, 0.1, ()),
    ]

    decision = select_candidate(assessments)

    assert decision.go
    assert decision.selected_qaa == 5.28
    assert decision.reason == "selected_feasible_minimum_score"
    assert decision.tie_break == "higher_q_aa_on_exact_score_tie"


def test_candidate_decision_is_machine_readable_no_go_without_feasible_nonzero_point():
    decision = select_candidate(
        [
            CandidateAssessment(0.0, True, 0.1, ()),
            CandidateAssessment(5.28, False, 0.7, ("failed",)),
        ]
    )

    assert not decision.go
    assert decision.selected_qaa is None
    assert decision.reason == "no_feasible_nonzero_candidate"


def test_generic_runner_completes_short_mach_10_unbounded_shock_with_fixed_backward_euler():
    result = run_normal_shock_with_method(
        method=make_unbounded_method("smoke", q_aa=13.2, q_at=0.0),
        mach=10.0,
        nx=40,
        final_time=2.0e-4,
        time_integrator="backward_euler",
        steps=5,
    )

    assert result.metrics["rho_min"] > 0.0
    assert result.metrics["p_min"] > 0.0
    assert result.metrics["m_max"] >= 10.0
    assert result.metrics["acoustic_min_eigenvalue"] >= -1.0e-10
    assert result.metrics["acoustic_norm_max"] >= result.metrics["m_max"]
    assert result.metrics["time_integrator"] == "backward_euler"
    assert result.metrics["steps"] == 5.0
    assert result.metrics["dt"] == pytest.approx(4.0e-5)
    assert result.metrics["newton_iterations_total"] == sum(result.history.newton_iterations)
    assert result.metrics["gmres_inner_iterations_total"] == sum(result.history.gmres_iterations)
    assert result.metrics["scaled_nonlinear_residual_rms_max"] == max(
        result.history.residual_norms
    )
    assert result.metrics["newton_tolerance"] == 1.0e-9
    assert result.metrics["newton_max_iterations"] == 12.0
    assert result.metrics["gmres_restart_cycle_limit"] == 80.0
    assert (
        result.metrics["gmres_inner_iterations_total"]
        > result.metrics["gmres_restart_cycle_limit"]
    )
    assert result.history.times == [step * 4.0e-5 for step in range(6)]
    assert len(result.history.newton_iterations) == 5
    assert len(result.history.gmres_iterations) == 5
    assert len(result.history.residual_norms) == 5


def test_normal_shock_acoustic_norm_audit_accumulates_exact_maximum():
    values = iter((np.array([1.0, 2.5]), np.array([1.25, 2.0])))

    def diagnostic_flux(left, right, normal, gas):
        return np.zeros(4), {
            "m": np.array([1.0]),
            "acoustic_min_eigenvalue": np.array([0.0]),
            "acoustic_norm": next(values),
        }

    method = NormalShockMethod("audit", 1.0, 0.0, diagnostic_flux, lambda *args: None)
    audit = {"m_max": 0.0, "acoustic_min_eigenvalue": np.inf, "acoustic_norm_max": 0.0}
    flux = _method_flux(method, audit)
    state = np.zeros(4)
    flux(state, state, np.array([1.0, 0.0]), None)
    flux(state, state, np.array([1.0, 0.0]), None)

    assert audit["acoustic_norm_max"] == 2.5


def test_generic_runner_keeps_qat_inactive_in_one_dimension():
    without = run_normal_shock_with_method(
        make_unbounded_method("without", 7.92, 0.0),
        3.0,
        nx=40,
        final_time=0.002,
        time_integrator="backward_euler",
        steps=20,
    )
    with_channel = run_normal_shock_with_method(
        make_unbounded_method("with", 7.92, 2.0),
        3.0,
        nx=40,
        final_time=0.002,
        time_integrator="backward_euler",
        steps=20,
    )

    np.testing.assert_allclose(with_channel.state, without.state, rtol=0.0, atol=2.0e-13)


def test_default_ssp_rk3_preserves_the_frozen_mach_10_stiffness_failure():
    with pytest.raises(ValueError, match="SSP-RK3 stage=1: density must be positive"):
        run_normal_shock_with_method(
            method=make_unbounded_method("explicit_limit", q_aa=13.2, q_at=0.0),
            mach=10.0,
            nx=40,
            final_time=2.0e-4,
            cfl=0.02,
        )


@pytest.mark.parametrize(
    ("options", "message"),
    (
        ({"time_integrator": "unknown"}, "time_integrator must be"),
        ({"time_integrator": "backward_euler"}, "steps is required"),
        ({"steps": 2}, "steps is only supported"),
        (
            {"time_integrator": "backward_euler", "steps": True},
            "steps must be a positive integer",
        ),
    ),
)
def test_generic_runner_rejects_invalid_time_integrator_options(options, message):
    with pytest.raises(ValueError, match=message):
        run_normal_shock_with_method(
            make_unbounded_method("invalid", 0.0, 0.0),
            3.0,
            nx=4,
            final_time=1.0e-4,
            **options,
        )


def test_unbounded_method_normalizes_once_for_metadata_and_bound_callables():
    method = make_unbounded_method("normalized", "7.92", "2.0")

    assert method.q_aa == 7.92
    assert method.q_at == 2.0
    assert method.flux_with_diagnostics.keywords == {"q_aa": 7.92, "q_at": 2.0}
    assert method.dissipation.keywords == {"q_aa": 7.92, "q_at": 2.0}


@pytest.mark.parametrize(
    ("q_aa", "q_at", "parameter"),
    (
        (-1.0, 0.0, "q_aa"),
        (np.inf, 0.0, "q_aa"),
        (np.nan, 0.0, "q_aa"),
        (1.0, -1.0, "q_at"),
        (1.0, np.inf, "q_at"),
        (1.0, np.nan, "q_at"),
    ),
)
def test_unbounded_method_rejects_nonfinite_or_negative_parameters(q_aa, q_at, parameter):
    with pytest.raises(ValueError, match=parameter):
        make_unbounded_method("invalid", q_aa, q_at)


def test_frozen_qaa_scan_grid_is_exact():
    assert Q_AA_SCAN == (13.2, 10.56, 7.92, 6.60, 5.28, 3.96, 2.64, 1.32, 0.0)


@pytest.mark.parametrize(
    "values",
    ((13.2, 13.2), (13.2, -1.0), (13.2, np.nan), (7.92,)),
)
def test_direct_scan_rejects_invalid_or_reference_free_qaa_values(values):
    with pytest.raises(ValueError, match="q_aa_values"):
        run_qaa_scan(nx=8, final_time=1.0e-4, steps=2, q_aa_values=values)


def test_scan_and_export_smoke_uses_one_fixed_backward_euler_step_count(tmp_path):
    entries = run_qaa_scan(
        nx=20,
        final_time=1.0e-4,
        time_integrator="backward_euler",
        steps=2,
        q_aa_values=(13.2,),
    )
    qat_audit = run_qat_zero_contribution_audit(entries, selected_qaa=None)
    paths = export_qaa_scan(entries, tmp_path, qat_audit=qat_audit)

    assert len(entries) == 3
    assert all(entry.steps == 2 for entry in entries)
    assert all(entry.time_integrator == "backward_euler" for entry in entries)
    expected = {
        "scan_summary.csv",
        "scan_manifest.json",
        "candidate_ranking.csv",
        "width_vs_qaa.png",
        "tv_vs_qaa.png",
        "normal_shock_M3_profiles.csv",
        "normal_shock_M3_profiles.png",
        "normal_shock_M10_profiles.csv",
        "normal_shock_M10_profiles.png",
    }
    assert expected == {path.name for path in paths}
    manifest = json.loads((tmp_path / "scan_manifest.json").read_text(encoding="utf-8"))
    assert manifest["mach_values"] == [3.0, 10.0]
    assert manifest["time_integrator"] == "backward_euler"
    assert manifest["common_steps"] == 2
    assert manifest["scope"] == "diagnostic_subset"
    assert manifest["candidate_decision"]["go"] is False
    assert manifest["candidate_decision"]["selected_qaa"] is None
    assert len(manifest["qat_zero_contribution_audit"]["rows"]) == 2
    assert all(row["status"] == "completed" for row in manifest["qat_zero_contribution_audit"]["rows"])
    assert all(row["passed"] for row in manifest["qat_zero_contribution_audit"]["rows"])
    assert manifest["qat_zero_contribution_audit"]["q_at"] == 1.32
    assert manifest["qat_zero_contribution_audit"]["tolerance"] == 2.0e-13
    assert manifest["qat_zero_contribution_audit"]["decision"]["go"] is True
    assert set(manifest["frozen_gates"]) == {
        "q_aa_nonzero",
        "completed_and_positive",
        "saturated_width_nonincrease",
        "legacy_m3_width_target",
        "saturated_m10_width_target",
        "pressure_undershoot_limit",
        "pressure_positivity",
        "pressure_tv_limit",
        "pressure_overshoot_limit",
        "density_overshoot_limit",
        "scaled_acoustic_psd",
    }


def test_scan_retains_structured_implicit_failure_without_retry(tmp_path):
    calls = []

    def failing_runner(method_family, mach, q_aa, **options):
        calls.append((method_family, mach, q_aa, options["steps"]))
        raise ImplicitStepFailure(
            history=ImplicitHistory(
                times=[0.0, 1.0e-5, 2.0e-5],
                newton_iterations=[2, 3],
                gmres_iterations=[5, 6],
                residual_norms=[1.0e-3, 1.0e-4],
            ),
            failed_step=1,
            newton_iteration=3,
            gmres_inner_iterations_current=7,
            gmres_inner_iterations_total=12,
            scaled_residual_rms=4.0e-4,
            failure_phase="gmres",
            step_accepted=False,
            original_reason=ValueError("synthetic"),
        )

    entries = run_qaa_scan(
        nx=8,
        final_time=1.0e-4,
        time_integrator="backward_euler",
        steps=4,
        q_aa_values=(13.2,),
        runner=failing_runner,
    )

    assert len(calls) == 3
    assert len(entries) == 3
    assert all(entry.status == "failed" for entry in entries)
    assert all(entry.failure_fields["failed_step"] == 1 for entry in entries)
    assert all(entry.failure_fields["failure_phase"] == "gmres" for entry in entries)
    assert all(entry.failure_fields["gmres_inner_iterations_total"] == 23 for entry in entries)
    assert all(entry.failure_fields["failed_step_gmres_inner_iterations_total"] == 12 for entry in entries)
    assert all(entry.failure_fields["newton_iterations_total"] == 8 for entry in entries)
    assert all(
        entry.failure_fields["scaled_nonlinear_residual_rms_max"] == 1.0e-3
        for entry in entries
    )
    assert all(entry.failure_fields["newton_tolerance"] == 1.0e-9 for entry in entries)
    export_qaa_scan(entries, tmp_path)
    manifest = json.loads((tmp_path / "scan_manifest.json").read_text(encoding="utf-8"))
    assert manifest["plot_audit"]["candidate_failures_by_mach"] == {
        "3": [{"method_family": "saturated_reference", "q_aa": 13.2}],
        "10": [{"method_family": "saturated_reference", "q_aa": 13.2}],
    }
    assert manifest["plot_audit"]["reference_failures"] == [
        {"method_family": "legacy_sos_v4", "mach": 3.0, "q_aa": 13.2}
    ]
    assert manifest["plot_audit"]["failure_legend"] is True
    header = (tmp_path / "scan_summary.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert len(header) == len(set(header))
    assert "Infinity" not in (tmp_path / "scan_manifest.json").read_text(encoding="utf-8")


def test_scan_export_rejects_context_mismatch_duplicate_and_formal_subset(tmp_path):
    def failing_runner(*args, **kwargs):
        raise ValueError("retained")

    entries = run_qaa_scan(
        nx=8, final_time=1.0e-4, steps=2, q_aa_values=(13.2,), runner=failing_runner
    )
    with pytest.raises(ValueError, match="formal.*matrix"):
        export_qaa_scan(entries, tmp_path / "formal", scope="formal")
    with pytest.raises(ValueError, match="duplicate"):
        export_qaa_scan([*entries, entries[-1]], tmp_path / "duplicate")
    mismatched = [*entries[:-1], replace(entries[-1], nx=9)]
    with pytest.raises(ValueError, match="nx"):
        export_qaa_scan(mismatched, tmp_path / "context")
    shared_nan = np.nan
    nonfinite = [replace(entry, final_time=shared_nan) for entry in entries]
    with pytest.raises(ValueError, match="final_time"):
        export_qaa_scan(nonfinite, tmp_path / "nonfinite")
    with pytest.raises(ValueError, match="steps_source"):
        export_qaa_scan(entries, tmp_path / "source", steps_source="unknown")
    negative_qaa = [*entries[:-1], replace(entries[-1], q_aa=-1.0)]
    with pytest.raises(ValueError, match="q_aa"):
        export_qaa_scan(negative_qaa, tmp_path / "negative")


def test_qat_zero_contribution_audit_retains_failure_and_never_claims_optimization():
    entries = run_qaa_scan(
        nx=20, final_time=1.0e-4, steps=2, q_aa_values=(13.2,)
    )

    def failing_qat_runner(method_family, mach, q_aa, q_at, **options):
        raise ValueError("synthetic q_at failure")

    rows = run_qat_zero_contribution_audit(
        entries, selected_qaa=None, runner=failing_qat_runner
    )

    assert len(rows) == 2
    assert all(row["status"] == "failed" for row in rows)
    assert all(row["passed"] is False for row in rows)
    assert all("synthetic q_at failure" in row["error"] for row in rows)
    assert all(row["claim"] == "one_dimensional_zero_contribution_only" for row in rows)
    decision = validate_qat_audit(
        rows,
        entries=entries,
        selected_qaa=None,
    )
    assert not decision.go
    assert decision.validation_errors


def test_qat_audit_validator_rejects_overlimit_missing_duplicate_and_context():
    entries = run_qaa_scan(nx=20, final_time=1.0e-4, steps=2, q_aa_values=(13.2,))
    rows = run_qat_zero_contribution_audit(entries, selected_qaa=None)
    assert validate_qat_audit(rows, entries=entries, selected_qaa=None).go

    overlimit = [dict(row) for row in rows]
    overlimit[0]["max_conservative_state_diff"] = np.nextafter(2.0e-13, np.inf)
    overlimit[0]["passed"] = False
    assert not validate_qat_audit(overlimit, entries=entries, selected_qaa=None).go
    assert not validate_qat_audit(rows[:-1], entries=entries, selected_qaa=None).go
    assert not validate_qat_audit([*rows, dict(rows[0])], entries=entries, selected_qaa=None).go
    wrong_context = [dict(row) for row in rows]
    wrong_context[0]["steps"] = 3
    assert not validate_qat_audit(wrong_context, entries=entries, selected_qaa=None).go
    wrong_claim = [dict(row) for row in rows]
    wrong_claim[0]["claim"] = "q_at_optimized"
    assert not validate_qat_audit(wrong_claim, entries=entries, selected_qaa=None).go
    wrong_error = [dict(row) for row in rows]
    wrong_error[0]["error"] = "stale error"
    assert not validate_qat_audit(wrong_error, entries=entries, selected_qaa=None).go


def _time_convergence_rows(widths=(4.2, 4.08, 4.04, 4.02), tvs=(1.08, 1.04, 1.02, 1.01)):
    return [
        {
            "representative": representative.name,
            "method_family": representative.method_family,
            "mach": representative.mach,
            "q_aa": representative.q_aa,
            "q_at": 0.0,
            "nx": 20,
            "final_time": 1.0e-4,
            "time_integrator": "backward_euler",
            "steps": steps,
            "dt": 1.0e-4 / steps,
            "status": "completed",
            "error": "",
            "shock_width_cells": widths[index],
            "pressure_tv": tvs[index],
            "newton_iterations_total": steps,
            "gmres_inner_iterations_total": 2 * steps,
                        "scaled_nonlinear_residual_rms_max": 1.0e-10,
                        "newton_tolerance": 1.0e-9,
                        "newton_max_iterations": 12,
                        "gmres_restart_cycle_limit": 80,
            "newton_max_iterations": 12,
            "gmres_restart_cycle_limit": 80,
        }
        for representative in TIME_CONVERGENCE_REPRESENTATIVES
        for index, steps in enumerate(TIME_CONVERGENCE_STEPS)
    ]


def test_time_convergence_selects_first_common_strictly_qualifying_doubling():
    decision = select_common_steps(_time_convergence_rows())

    assert decision.go
    assert decision.selected_steps == 200
    assert decision.reason == "selected_common_steps"


@pytest.mark.parametrize(
    ("widths", "tvs"),
    (
        ((100.0, 101.0, 102.01, 103.0301), (1.0, 1.0, 1.0, 1.0)),
        ((100.0, 100.0, 100.0, 100.0), (1.0, 1.02, 1.0404, 1.061208)),
    ),
)
def test_time_convergence_rejects_equality_at_frozen_thresholds(widths, tvs):
    decision = select_common_steps(_time_convergence_rows(widths=widths, tvs=tvs))

    assert not decision.go
    assert decision.selected_steps is None
    assert decision.reason == "no_common_converged_steps_through_400"


def test_time_convergence_accepts_width_change_immediately_below_one_percent():
    below = np.nextafter(1.01, -np.inf)
    rows = _time_convergence_rows(
        widths=(1.0, below, 4.0, 8.0), tvs=(1.0, 1.0, 2.0, 4.0)
    )

    decision = select_common_steps(rows)

    assert decision.go
    assert decision.selected_steps == 100


@pytest.mark.parametrize(("field", "value"), (("status", "failed"), ("pressure_tv", np.nan)))
def test_time_convergence_failed_or_nonfinite_row_prevents_selection(field, value):
    rows = _time_convergence_rows(widths=(4.0, 4.0, 4.0, 4.0), tvs=(1.0, 1.0, 1.0, 1.0))
    for row in rows:
        if row["representative"] == TIME_CONVERGENCE_REPRESENTATIVES[0].name:
            row[field] = value

    decision = select_common_steps(rows)

    assert not decision.go
    assert decision.selected_steps is None
    assert decision.reason == "time_convergence_rows_ineligible"
    assert decision.validation_errors


@pytest.mark.parametrize(
    ("mutation", "error_fragment"),
    (
        ("missing", "missing"),
        ("duplicate", "duplicate"),
        ("extra", "extra"),
        ("metadata", "metadata"),
        ("steps_metadata", "steps metadata"),
        ("context", "context"),
    ),
)
def test_time_matrix_validator_rejects_nonexact_or_mismatched_matrix(
    mutation, error_fragment
):
    rows = _time_convergence_rows()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows.insert(0, dict(rows[-1]))
    elif mutation == "extra":
        extra = dict(rows[-1])
        extra["representative"] = "unexpected"
        rows.append(extra)
    elif mutation == "metadata":
        rows[0]["mach"] = 10.0
    elif mutation == "steps_metadata":
        rows[0]["steps"] = 50.5
    else:
        rows[0]["nx"] = 21

    validation = validate_time_convergence_matrix(rows)
    decision = select_common_steps(rows)

    assert not validation.valid
    assert any(error_fragment in error for error in validation.errors)
    assert not decision.go
    assert decision.reason == "invalid_time_convergence_matrix"


def test_time_matrix_duplicate_is_rejected_independent_of_row_order():
    rows = _time_convergence_rows()
    rows = [*reversed(rows), dict(rows[0])]

    validation = validate_time_convergence_matrix(rows)

    assert not validation.valid
    assert any("duplicate" in error for error in validation.errors)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("newton_iterations_total", np.nan),
        ("gmres_inner_iterations_total", -1),
        ("scaled_nonlinear_residual_rms_max", 2.0e-9),
        ("newton_tolerance", -1.0),
    ),
)
def test_time_matrix_work_tampering_is_selection_no_go_not_structural_error(field, value):
    rows = _time_convergence_rows()
    rows[0][field] = value

    validation = validate_time_convergence_matrix(rows)
    decision = select_common_steps(rows)

    assert validation.structurally_valid
    assert validation.eligibility_errors
    assert not decision.go
    assert decision.reason == "time_convergence_rows_ineligible"


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("newton_tolerance", 1.0e9),
        ("newton_tolerance", 0.0),
        ("newton_tolerance", True),
        ("newton_max_iterations", 13),
        ("newton_max_iterations", True),
        ("gmres_restart_cycle_limit", 81),
        ("gmres_restart_cycle_limit", False),
    ),
)
def test_time_matrix_requires_exact_solver_controls(field, value):
    rows = _time_convergence_rows()
    rows[0][field] = value
    decision = select_common_steps(rows)
    assert not decision.go
    assert decision.reason == "time_convergence_rows_ineligible"


def test_time_matrix_rejects_boolean_nx_structurally():
    rows = _time_convergence_rows()
    rows[0]["nx"] = True
    validation = validate_time_convergence_matrix(rows)
    assert not validation.structurally_valid


def test_time_export_forces_invalid_matrix_to_no_go_and_rejects_supplied_go(tmp_path):
    rows = _time_convergence_rows()[:-1]
    invalid = select_common_steps(rows)
    with pytest.raises(ValueError, match="structurally invalid"):
        export_time_convergence(rows, invalid, tmp_path)


def test_time_export_rejects_forged_decision_for_valid_matrix(tmp_path):
    rows = _time_convergence_rows()
    actual = select_common_steps(rows)
    forged = replace(actual, selected_steps=400)

    with pytest.raises(ValueError, match="does not match recomputed"):
        export_time_convergence(rows, forged, tmp_path)


def test_cli_loaded_structurally_valid_but_ineligible_matrix_returns_code_two(tmp_path):
    rows = _time_convergence_rows()
    rows[0]["gmres_inner_iterations_total"] = -1
    decision = select_common_steps(rows)
    export_time_convergence(rows, decision, tmp_path)

    code = main(
        [
            "--nx", "20", "--final-time", "0.0001",
            "--time-convergence-decision", str(tmp_path / "time_convergence.json"),
            "--output", str(tmp_path / "scan"),
        ]
    )

    assert code == 2


def test_cli_loaded_failed_time_row_returns_code_two_after_strict_json_export(tmp_path):
    rows = _time_convergence_rows()
    rows[0]["status"] = "failed"
    rows[0]["error"] = "synthetic failure"
    decision = select_common_steps(rows)
    export_time_convergence(rows, decision, tmp_path)

    code = main(
        [
            "--nx", "20", "--final-time", "0.0001",
            "--time-convergence-decision", str(tmp_path / "time_convergence.json"),
            "--output", str(tmp_path / "scan"),
        ]
    )

    assert code == 2


def test_time_convergence_runner_uses_only_frozen_be_runs_and_retains_failures():
    calls = []

    def deterministic_runner(method_family, mach, q_aa, **options):
        calls.append((method_family, mach, q_aa, options["time_integrator"], options["steps"]))
        if method_family == "low_qaa" and mach == 10.0 and options["steps"] == 100:
            raise ValueError("synthetic failure")
        x = np.linspace(0.0, 1.0, 20)
        upstream = np.array([1.0, 0.0, 0.0, 1.0])
        downstream = np.array([2.0, 0.0, 0.0, 2.0])
        metrics = profile_diagnostics(
            x,
            np.linspace(1.0, 2.0, 20),
            np.linspace(1.0, 2.0, 20),
            upstream=upstream,
            downstream=downstream,
            dx=x[1] - x[0],
        )
        metrics.update(
            {
                "newton_iterations_total": options["steps"],
                "gmres_inner_iterations_total": 2 * options["steps"],
                "scaled_nonlinear_residual_rms_max": 1.0e-10,
                        "newton_tolerance": 1.0e-9,
                        "newton_max_iterations": 12,
                        "gmres_restart_cycle_limit": 80,
            }
        )
        return type(
            "SyntheticRun",
            (),
            {"metrics": metrics},
        )()

    rows = run_time_convergence_study(
        nx=20, final_time=1.0e-4, runner=deterministic_runner
    )

    assert len(calls) == 5 * 4
    assert {call[3] for call in calls} == {"backward_euler"}
    assert {call[4] for call in calls} == set(TIME_CONVERGENCE_STEPS)
    assert len(rows) == len(calls)
    assert sum(row["status"] == "failed" for row in rows) == 1


def test_time_convergence_export_records_raw_changes_and_no_go(tmp_path):
    rows = _time_convergence_rows(
        widths=(100.0, 101.0, 102.01, 103.0301), tvs=(1.0, 1.0, 1.0, 1.0)
    )
    decision = select_common_steps(rows)

    paths = export_time_convergence(rows, decision, tmp_path)

    assert {path.name for path in paths} == {"time_convergence.csv", "time_convergence.json"}
    payload = json.loads((tmp_path / "time_convergence.json").read_text(encoding="utf-8"))
    assert payload["requested_step_counts"] == [50, 100, 200, 400]
    assert len(payload["representatives"]) == 5
    assert payload["decision"]["go"] is False
    assert payload["decision"]["selected_steps"] is None
    assert all("relative_width_change" in row for row in payload["rows"])
    assert all("relative_pressure_tv_change" in row for row in payload["rows"])
    assert "Infinity" not in (tmp_path / "time_convergence.json").read_text(encoding="utf-8")


def test_cli_can_run_convergence_and_use_its_frozen_decision_for_scan(tmp_path):
    convergence_calls = []
    scan_calls = []

    def convergence_runner(method_family, mach, q_aa, **options):
        convergence_calls.append(options["steps"])
        return type(
            "SyntheticRun",
            (),
            {
                "metrics": {
                    "shock_width_cells": 4.0 + 1.0 / options["steps"],
                    "pressure_tv": 1.0 + 1.0 / options["steps"],
                    "newton_iterations_total": options["steps"],
                    "gmres_inner_iterations_total": options["steps"],
                    "scaled_nonlinear_residual_rms_max": 1.0e-10,
                    "newton_tolerance": 1.0e-9,
                    "newton_max_iterations": 12,
                    "gmres_restart_cycle_limit": 80,
                }
            },
        )()

    def failed_scan_runner(method_family, mach, q_aa, **options):
        scan_calls.append(options["steps"])
        raise ValueError("retained scan failure")

    exit_code = main(
        [
            "--nx",
            "8",
            "--final-time",
            "0.0001",
            "--run-time-convergence",
            "--output",
            str(tmp_path),
        ],
        convergence_runner=convergence_runner,
        scan_runner=failed_scan_runner,
    )

    assert exit_code == 3
    assert len(convergence_calls) == 20
    assert set(convergence_calls) == {50, 100, 200, 400}
    assert scan_calls == [100] * 19
    assert (tmp_path / "time_convergence.json").exists()
    assert (tmp_path / "scan_manifest.json").exists()


def test_cli_loads_decision_or_accepts_explicit_frozen_steps_without_retry(tmp_path):
    decision_path = tmp_path / "decision.json"
    decision_payload = {
        "nx": 8,
        "final_time": 1.0e-4,
        "time_integrator": "backward_euler",
        "requested_step_counts": list(TIME_CONVERGENCE_STEPS),
        "representatives": [
            {
                "name": representative.name,
                "method_family": representative.method_family,
                "mach": representative.mach,
                "q_aa": representative.q_aa,
                "q_at": 0.0,
            }
            for representative in TIME_CONVERGENCE_REPRESENTATIVES
        ],
        "decision": {
            "go": True,
            "selected_steps": 200,
            "reason": "selected_common_steps",
        },
        "rows": [{**row, "nx": 8} for row in _time_convergence_rows()],
    }
    decision_path.write_text(json.dumps(decision_payload), encoding="utf-8")
    supporting_rows = [{**row, "nx": 8} for row in _time_convergence_rows()]
    export_time_convergence(
        supporting_rows, select_common_steps(supporting_rows), tmp_path
    )
    decision_path = tmp_path / "time_convergence.json"
    calls = []

    def failed_runner(method_family, mach, q_aa, **options):
        calls.append(options["steps"])
        raise ValueError("no retry")

    loaded_output = tmp_path / "loaded"
    explicit_output = tmp_path / "explicit"
    assert (
        main(
            [
                "--nx",
                "8",
                "--final-time",
                "0.0001",
                "--time-convergence-decision",
                str(decision_path),
                "--output",
                str(loaded_output),
            ],
            scan_runner=failed_runner,
        )
        == 3
    )
    assert calls == [200] * 19
    loaded_manifest = json.loads(
        (loaded_output / "scan_manifest.json").read_text(encoding="utf-8")
    )
    assert loaded_manifest["steps_source"] == "loaded_time_convergence_decision"
    calls.clear()
    assert (
        main(
            [
                "--nx",
                "8",
                "--final-time",
                "0.0001",
                "--steps",
                "4",
                "--output",
                str(explicit_output),
            ],
            scan_runner=failed_runner,
        )
        == 3
    )
    assert calls == [4] * 19
    explicit_manifest = json.loads(
        (explicit_output / "scan_manifest.json").read_text(encoding="utf-8")
    )
    assert explicit_manifest["steps_source"] == "explicit_unverified"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("nx", 9, "nx"),
        ("final_time", 2.0e-4, "final_time"),
        ("time_integrator", "ssp_rk3", "time_integrator"),
        ("requested_step_counts", [50, 100], "step counts"),
    ),
)
def test_cli_rejects_loaded_decision_with_mismatched_frozen_context(
    tmp_path, field, value, message
):
    payload = {
        "nx": 8,
        "final_time": 1.0e-4,
        "time_integrator": "backward_euler",
        "requested_step_counts": list(TIME_CONVERGENCE_STEPS),
        "representatives": [
            {
                "name": representative.name,
                "method_family": representative.method_family,
                "mach": representative.mach,
                "q_aa": representative.q_aa,
                "q_at": 0.0,
            }
            for representative in TIME_CONVERGENCE_REPRESENTATIVES
        ],
        "decision": {"go": True, "selected_steps": 200},
        "rows": [{**row, "nx": 8} for row in _time_convergence_rows()],
    }
    payload[field] = value
    path = tmp_path / f"bad_{field}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        main(
            [
                "--nx",
                "8",
                "--final-time",
                "0.0001",
                "--time-convergence-decision",
                str(path),
                "--output",
                str(tmp_path / "output"),
            ]
        )


@pytest.mark.parametrize("selected_steps", (50, 123))
def test_cli_rejects_loaded_selected_steps_outside_frozen_choices(tmp_path, selected_steps):
    payload = {
        "nx": 8,
        "final_time": 1.0e-4,
        "time_integrator": "backward_euler",
        "requested_step_counts": list(TIME_CONVERGENCE_STEPS),
        "representatives": [
            {
                "name": representative.name,
                "method_family": representative.method_family,
                "mach": representative.mach,
                "q_aa": representative.q_aa,
                "q_at": 0.0,
            }
            for representative in TIME_CONVERGENCE_REPRESENTATIVES
        ],
        "decision": {"go": True, "selected_steps": selected_steps},
        "rows": [{**row, "nx": 8} for row in _time_convergence_rows()],
    }
    path = tmp_path / "bad_steps.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="selected_steps"):
        main(
            [
                "--nx",
                "8",
                "--final-time",
                "0.0001",
                "--time-convergence-decision",
                str(path),
                "--output",
                str(tmp_path / "output"),
            ]
        )


def test_cli_rejects_custom_qaa_values():
    with pytest.raises(SystemExit):
        main(["--steps", "4", "--q-aa-values", "13.2"])


def test_cli_recomputes_loaded_decision_from_rows_and_rejects_tampered_go(tmp_path):
    rows = [{**row, "nx": 8} for row in _time_convergence_rows()]
    payload = {
        "nx": 8,
        "final_time": 1.0e-4,
        "time_integrator": "backward_euler",
        "requested_step_counts": list(TIME_CONVERGENCE_STEPS),
        "representatives": [
            {
                "name": representative.name,
                "method_family": representative.method_family,
                "mach": representative.mach,
                "q_aa": representative.q_aa,
                "q_at": 0.0,
            }
            for representative in TIME_CONVERGENCE_REPRESENTATIVES
        ],
        "decision": {"go": True, "selected_steps": 100},
        "rows": rows,
    }
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match recomputed"):
        main(
            [
                "--nx", "8", "--final-time", "0.0001",
                "--time-convergence-decision", str(path),
                "--output", str(tmp_path / "output"),
            ]
        )


@pytest.mark.parametrize("tamper", ("reason", "validation_errors", "relative_changes"))
def test_cli_rejects_loaded_decision_metadata_tampering(tmp_path, tamper):
    rows = _time_convergence_rows()
    decision = select_common_steps(rows)
    export_time_convergence(rows, decision, tmp_path)
    path = tmp_path / "time_convergence.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if tamper == "reason":
        payload["decision"]["reason"] = "forged"
    elif tamper == "validation_errors":
        payload["decision"]["validation_errors"] = ["forged"]
    else:
        payload["relative_changes"][0]["qualifies"] = not payload["relative_changes"][0]["qualifies"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match recomputed"):
        main(
            [
                "--nx", "20", "--final-time", "0.0001",
                "--time-convergence-decision", str(path),
                "--output", str(tmp_path / "scan"),
            ]
        )


@pytest.mark.parametrize(("qat_mode", "expected_code"), (("pass", 0), ("over", 4), ("error", 4)))
def test_cli_candidate_go_is_gated_by_qat_audit(tmp_path, qat_mode, expected_code):
    gas = IdealGas()

    def scan_runner(method_family, mach, q_aa, **options):
        mesh = CartesianMesh(nx=options["nx"], ny=1)
        primitive = np.tile(np.array([1.0, 0.0, 0.0, 1.0]), (1, options["nx"], 1))
        state = primitive_to_conservative(primitive, gas)
        if method_family == "legacy_sos_v4":
            width, tv, over = 4.0, 1.2, 0.02
        elif q_aa == 13.2:
            width, tv, over = (4.0, 1.2, 0.02) if mach == 3.0 else (5.0, 1.3, 0.03)
        else:
            width, tv, over = (3.1, 1.2, 0.02) if mach == 3.0 else (3.9, 1.3, 0.03)
        return SimpleNamespace(
            state=state,
            mesh=mesh,
            metrics={
                "shock_width_cells": width,
                "pressure_tv": tv,
                "pressure_overshoot": over,
                "density_overshoot": over,
                "pressure_undershoot": 0.01,
                "density_undershoot": 0.0,
                "density_tv": 1.0,
                "entropy_production": 0.0,
                "rho_min": 1.0,
                "p_min": 0.99,
                "residual_l1": 0.0,
                "m_max": mach,
                "acoustic_min_eigenvalue": 0.0,
                "acoustic_norm_max": 10.0,
                "newton_iterations_total": 1,
                "gmres_inner_iterations_total": 1,
                "scaled_nonlinear_residual_rms_max": 1.0e-10,
                "newton_tolerance": 1.0e-9,
                "newton_max_iterations": 12,
                "gmres_restart_cycle_limit": 80,
            },
        )

    def qat_runner(method_family, mach, q_aa, q_at, **options):
        if qat_mode == "error":
            raise ValueError("q_at audit failed")
        result = scan_runner("saturated_reference" if q_aa == 13.2 else "unbounded_qaa", mach, q_aa, **options)
        if qat_mode == "over":
            result.state = result.state.copy()
            result.state.flat[0] += 3.0e-13
        return result

    code = main(
        ["--nx", "4", "--final-time", "0.0001", "--steps", "2", "--output", str(tmp_path)],
        scan_runner=scan_runner,
        qat_runner=qat_runner,
    )

    assert code == expected_code
