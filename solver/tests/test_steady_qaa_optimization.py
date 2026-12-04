import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from solver.experiments.optimize_steady_qaa import (
    CandidateFeasibility,
    FAILURE_CODES,
    classify_post_selection,
    classify_candidate,
    coarse_qaa_ratios,
    export_decision_artifact,
    export_reference_artifact,
    export_startup_artifacts,
    main,
    reference_solver_qualified,
    refine_qaa_ratios,
    run_post_selection_validation,
    select_shared_qaa,
    _write_strict_json,
)


def test_ptc_no_progress_is_a_strict_solver_protocol_failure_code():
    assert "ptc_no_progress" in FAILURE_CODES


def test_f5_recovery_audit_context_is_strict_json_safe(tmp_path):
    payload = {
        "history": {
            "accepted_steps": 0,
            "attempts": [
                {
                    "reason": "line_search_exhausted",
                    "accepted": False,
                    "cfl": 2.297818909984964,
                    "cfl_next": 1.148909454992482,
                    "dtau": 0.0024134917554750335,
                    "pseudo_be_initial_rms": 9.002394613847072e-10,
                    "pseudo_be_floor_rms": 1.0e-14,
                    "pseudo_be_target_rms": 9.002394613847072e-12,
                    "spatial_gate_checked_pre_attempt": True,
                    "spatial_gate_passed_pre_attempt": False,
                    "spatial_gate_checked_post_attempt": False,
                    "spatial_gate_passed_post_attempt": False,
                    "algebraic_audit": {"final_residual": float("nan")},
                }
            ],
        },
        "context": {"accepted_steps": 0, "r_abs": float("nan")},
    }

    path = _write_strict_json(tmp_path / "recovery_audit.json", payload)
    text = path.read_text(encoding="utf-8")
    saved = json.loads(text)

    first = saved["history"]["attempts"][0]
    assert first["reason"] == "line_search_exhausted"
    assert first["pseudo_be_target_rms"] is not None
    assert first["spatial_gate_checked_pre_attempt"] is True
    assert saved["context"]["accepted_steps"] == 0
    assert saved["context"]["r_abs"] is None
    assert first["algebraic_audit"]["final_residual"] is None
    assert "NaN" not in text and "Infinity" not in text


def test_coarse_qaa_ratios_are_exactly_predeclared():
    assert coarse_qaa_ratios() == (1.0, 0.8, 0.6, 0.4, 0.3, 0.2)


def test_feasible_point_two_tenths_extends_deterministically_to_zero():
    evaluated = {ratio: True for ratio in coarse_qaa_ratios()}

    assert refine_qaa_ratios(evaluated) == (0.15, 0.1, 0.05, 0.0)


def test_transition_is_filled_on_decimal_grid_with_spacing_point_zero_two_five():
    evaluated = {1.0: True, 0.8: True, 0.6: True, 0.4: False, 0.3: True, 0.2: False}

    additions = refine_qaa_ratios(evaluated)

    assert additions == (
        0.575,
        0.55,
        0.525,
        0.5,
        0.475,
        0.45,
        0.425,
        0.375,
        0.35,
        0.325,
        0.275,
        0.25,
        0.225,
    )


def test_every_transition_around_nonmonotone_feasible_islands_is_refined():
    evaluated = {1.0: False, 0.8: True, 0.6: False, 0.4: True, 0.3: False, 0.2: False}

    additions = refine_qaa_ratios(evaluated)

    assert 0.975 in additions and 0.825 in additions
    assert 0.775 in additions and 0.625 in additions
    assert 0.575 in additions and 0.425 in additions
    assert 0.375 in additions and 0.325 in additions
    assert 0.15 not in additions


def _reference_row(**overrides):
    row = {
        "pressure_overshoot": 0.01,
        "pressure_undershoot": 0.01,
        "density_overshoot": 0.01,
        "density_undershoot": 0.0,
        "pressure_tv_excess": 0.02,
        "density_tv_excess": 0.02,
        "shock_width_cells": 5.0,
    }
    row.update(overrides)
    return row


def _startup_row(**overrides):
    row = {
        "status": "completed",
        "r_abs": 1.0e-9,
        "r_rel": 1.0e-11,
        "rho_min": 1.0,
        "p_min": 0.99,
        "pressure_min_over_upstream": 0.99,
        "minimum_scaled_entropy_margin": -0.5e-12,
        "minimum_scaled_psd_margin": -0.5e-11,
        "pressure_overshoot": 0.01,
        "pressure_undershoot": 0.01,
        "density_overshoot": 0.01,
        "density_undershoot": 0.0,
        "pressure_tv_excess": 0.02,
        "density_tv_excess": 0.02,
        "shock_width_cells": 4.0,
    }
    row.update(overrides)
    return row


def test_same_family_reference_is_primary_and_legacy_is_secondary_only():
    candidate = [_startup_row(initial_cfl=0.05), _startup_row(initial_cfl=0.1)]
    saturated_reference = _reference_row()
    legacy_reference = _reference_row(
        pressure_overshoot=0.0,
        density_overshoot=0.0,
        pressure_tv_excess=0.0,
        density_tv_excess=0.0,
    )

    assessment = classify_candidate(
        mach=3.0,
        ratio=0.6,
        startup_rows=candidate,
        same_family_reference=saturated_reference,
        invariance=SimpleNamespace(passed=True, failure_code=None),
        legacy_reference=legacy_reference,
    )

    assert assessment.feasible
    assert assessment.primary_reasons == ()
    assert not assessment.legacy_comparison_passed
    assert assessment.width_reduction == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("mutation", "reason"),
    (
        ({"r_abs": 1.1e-8}, "steady_absolute_residual"),
        ({"r_rel": 1.1e-10}, "steady_relative_residual"),
        ({"pressure_undershoot": 0.021}, "pressure_undershoot_absolute"),
        ({"pressure_min_over_upstream": 0.979}, "pressure_minimum"),
        ({"minimum_scaled_entropy_margin": -1.1e-12}, "entropy_margin"),
        ({"minimum_scaled_psd_margin": -1.1e-11}, "psd_margin"),
    ),
)
def test_each_primary_gate_can_exclude_a_candidate(mutation, reason):
    assessment = classify_candidate(
        mach=10.0,
        ratio=0.4,
        startup_rows=[_startup_row(**mutation), _startup_row()],
        same_family_reference=_reference_row(),
        invariance=SimpleNamespace(passed=True, failure_code=None),
    )

    assert not assessment.feasible
    assert reason in assessment.primary_reasons


def test_reference_solver_qualification_excludes_spatial_candidate_gates():
    rows = [
        _startup_row(initial_cfl=0.05, pressure_min_over_upstream=0.93),
        _startup_row(initial_cfl=0.1, pressure_min_over_upstream=0.93),
    ]

    assert reference_solver_qualified(
        rows, SimpleNamespace(passed=True, failure_code=None)
    )
    assessment = classify_candidate(
        mach=3.0,
        ratio=1.0,
        startup_rows=rows,
        same_family_reference=_reference_row(),
        invariance=SimpleNamespace(passed=True, failure_code=None),
    )
    assert not assessment.feasible
    assert "pressure_minimum" in assessment.primary_reasons


def test_post_selection_reapplies_same_family_primary_gates():
    reference_rows = [
        _startup_row(initial_cfl=0.05),
        _startup_row(initial_cfl=0.1),
    ]
    selected_rows = [
        _startup_row(initial_cfl=0.05, pressure_min_over_upstream=0.979),
        _startup_row(initial_cfl=0.1),
    ]

    assessment = classify_post_selection(
        mach=5.0,
        ratio=0.6,
        selected_rows=selected_rows,
        reference_rows=reference_rows,
        selected_invariance=SimpleNamespace(passed=True, failure_code=None),
        reference_invariance=SimpleNamespace(passed=True, failure_code=None),
    )

    assert not assessment.feasible
    assert "pressure_minimum" in assessment.primary_reasons


def _assessment(mach, ratio, feasible):
    return CandidateFeasibility(
        mach=mach,
        ratio=ratio,
        q_aa=13.2 * ratio,
        feasible=feasible,
        primary_reasons=() if feasible else ("synthetic",),
        width_reduction=0.0,
        legacy_comparison_passed=None,
    )


def test_selection_uses_only_shared_feasible_evaluated_points_and_may_select_zero():
    evaluated = (1.0, 0.6, 0.2, 0.0)
    by_mach = {
        3.0: [_assessment(3.0, ratio, ratio in {0.6, 0.2, 0.0}) for ratio in evaluated],
        10.0: [_assessment(10.0, ratio, ratio in {1.0, 0.0}) for ratio in evaluated],
    }

    decision = select_shared_qaa(by_mach, evaluated)

    assert decision.selected_ratio == 0.0
    assert decision.selected_qaa == 0.0
    assert decision.shared_feasible_ratios == (0.0,)
    assert decision.reason == "selected_minimum_on_predeclared_grid"


def test_empty_intersection_is_formal_and_does_not_substitute_mach_optima():
    evaluated = (1.0, 0.6, 0.2)
    by_mach = {
        3.0: [_assessment(3.0, ratio, ratio == 0.2) for ratio in evaluated],
        10.0: [_assessment(10.0, ratio, ratio == 0.6) for ratio in evaluated],
    }

    decision = select_shared_qaa(by_mach, evaluated)

    assert decision.selected_ratio is None
    assert decision.selected_qaa is None
    assert decision.shared_feasible_ratios == ()
    assert decision.reason == "empty_shared_feasible_set"


def test_post_selection_validation_cannot_retune_selected_coefficient():
    evaluated = (1.0, 0.6)
    by_mach = {
        3.0: [_assessment(3.0, ratio, True) for ratio in evaluated],
        10.0: [_assessment(10.0, ratio, True) for ratio in evaluated],
    }
    decision = select_shared_qaa(by_mach, evaluated)
    calls = []

    def runner(mach, q_aa, initial_cfl):
        calls.append((mach, q_aa, initial_cfl))
        return {"status": "failed" if mach == 5.0 else "completed"}

    validation = run_post_selection_validation(decision, runner)

    assert decision.selected_qaa == pytest.approx(7.92)
    assert len(calls) == 4
    assert all(call[1] == pytest.approx(7.92) for call in calls)
    assert {(call[0], call[2]) for call in calls} == {
        (1.5, 0.05),
        (1.5, 0.1),
        (5.0, 0.05),
        (5.0, 0.1),
    }
    assert not validation.passed
    assert validation.selected_qaa == decision.selected_qaa


def _artifact_row(code, index):
    failed = code is not None
    return {
        "mach": 10.0 if index % 2 else 3.0,
        "ratio": 1.0 - 0.025 * index,
        "q_aa": 13.2 * (1.0 - 0.025 * index),
        "q_at": 0.0,
        "initial_cfl": 0.1 if index % 2 else 0.05,
        "status": "failed" if failed else "completed",
        "failure_code": code,
        "r_abs": float("nan") if failed else 1.0e-9,
        "r_rel": float("inf") if failed else 1.0e-11,
    }


def test_strict_startup_artifacts_cover_all_codes_null_nonfinite_and_key_agreement(tmp_path):
    rows = [_artifact_row(None, 99)] + [
        _artifact_row(code, index) for index, code in enumerate(reversed(FAILURE_CODES))
    ]

    json_path, csv_path = export_startup_artifacts(rows, tmp_path)

    text = json_path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    payload = json.loads(text)
    assert {row["failure_code"] for row in payload if row["failure_code"]} == set(
        FAILURE_CODES
    )
    assert all(
        row["r_abs"] is None and row["r_rel"] is None
        for row in payload
        if row["status"] == "failed"
    )
    with csv_path.open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert csv_rows
    assert set(csv_rows[0]) == set(payload[0])
    ordering = [
        (row["mach"], -row["ratio"], row["initial_cfl"], row["q_at"])
        for row in payload
    ]
    assert ordering == sorted(ordering)


def test_strict_artifacts_reject_unknown_failure_code(tmp_path):
    with pytest.raises(ValueError, match="failure code"):
        export_startup_artifacts([_artifact_row("invented_failure", 0)], tmp_path)


def test_decision_artifact_is_recomputed_and_rejects_forgery(tmp_path):
    evaluated = (1.0, 0.6)
    by_mach = {
        3.0: [_assessment(3.0, ratio, True) for ratio in evaluated],
        10.0: [_assessment(10.0, ratio, ratio == 1.0) for ratio in evaluated],
    }
    decision = select_shared_qaa(by_mach, evaluated)
    path = export_decision_artifact(by_mach, evaluated, decision, tmp_path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["reason"] == "selected_minimum_on_predeclared_grid"
    assert payload["selected_ratio"] == 1.0
    forged = replace(decision, selected_ratio=0.6, selected_qaa=7.92)
    with pytest.raises(ValueError, match="recomputed"):
        export_decision_artifact(by_mach, evaluated, forged, tmp_path)


def test_reference_artifact_is_recomputed_from_supporting_startups(tmp_path):
    rows = []
    references = {}
    for mach in (3.0, 10.0):
        mach_rows = []
        for initial_cfl in (0.05, 0.1):
            row = {
                **_startup_row(initial_cfl=initial_cfl),
                "mach": mach,
                "ratio": 1.0,
                "q_aa": 13.2,
                "q_at": 0.0,
                "failure_code": None,
            }
            rows.append(row)
            mach_rows.append(row)
        references[mach] = _reference_row(shock_width_cells=4.0)
    path = export_reference_artifact(rows, references, tmp_path)
    assert path.exists()

    forged = {**references, 3.0: {**references[3.0], "shock_width_cells": 99.0}}
    with pytest.raises(ValueError, match="recomputed"):
        export_reference_artifact(rows, forged, tmp_path)


@pytest.mark.parametrize(
    "forbidden",
    ("--newton-tolerance", "--steady-threshold", "--q-aa-values", "--delete-candidate"),
)
def test_cli_rejects_every_custom_protocol_control(forbidden, tmp_path):
    with pytest.raises(SystemExit):
        main(["--mode", "pilot", "--output", str(tmp_path), forbidden, "1"])


def test_cli_production_mode_fixes_nx_200(tmp_path):
    with pytest.raises(SystemExit):
        main(
            ["--mode", "production", "--nx", "40", "--output", str(tmp_path)]
        )


@pytest.mark.parametrize(
    ("outcome", "expected_code"),
    (
        ("completed", 0),
        ("solver_protocol_failure", 2),
        ("empty_shared_feasible_set", 3),
        ("post_selection_failure", 4),
        ("artifact_validation_failure", 5),
    ),
)
def test_cli_exit_codes_are_distinct(outcome, expected_code, tmp_path):
    calls = []

    def experiment_runner(**options):
        calls.append(options)
        return outcome

    code = main(
        ["--mode", "pilot", "--nx", "8", "--output", str(tmp_path)],
        experiment_runner=experiment_runner,
    )

    assert code == expected_code
    assert calls[0]["mode"] == "pilot"
    assert calls[0]["nx"] == 8
