import numpy as np
import pytest
import csv
import json

from solver.core.euler import IdealGas
from solver.core.positivity_ssprk import (
    backtrack_ssprk3_step,
    evaluate_ssprk3_trial,
)
from solver.experiments import positivity_aware_case1_qaa_screening as screening
from solver.experiments.positivity_aware_case1_qaa_screening import run_case


def positive_state() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 2.5])


def test_rejected_trial_does_not_mutate_input_state():
    original = positive_state().copy()
    result = evaluate_ssprk3_trial(original, lambda value: -100.0 * value, IdealGas(), 0.1)
    assert not result.accepted and result.failure_stage == 1
    np.testing.assert_array_equal(original, positive_state())


def test_backtracking_halves_until_a_physical_trial_then_grows():
    original = positive_state()
    result = backtrack_ssprk3_step(original, lambda value: -value, IdealGas(), 1.0)
    assert result.accepted and result.rejected_trials == 1
    assert result.accepted_dt == pytest.approx(0.5)
    assert result.provisional_next_dt == pytest.approx(0.625)


def test_backtracking_stops_after_twenty_rejections_without_mutating_input():
    original = positive_state().copy()
    result = backtrack_ssprk3_step(original, lambda value: np.full_like(value, np.nan), IdealGas(), 0.1)
    assert result.status == "FAILED_POSITIVITY_BACKTRACK"
    assert result.rejected_trials == 20
    np.testing.assert_array_equal(original, positive_state())


def test_backtracking_evaluates_exactly_twenty_rejected_trials():
    calls = 0

    def permanently_nonphysical_rhs(value):
        nonlocal calls
        calls += 1
        return np.full_like(value, np.nan)

    result = backtrack_ssprk3_step(positive_state(), permanently_nonphysical_rhs, IdealGas(), 0.1)

    assert result.status == "FAILED_POSITIVITY_BACKTRACK"
    assert result.rejected_trials == 20
    assert calls == 20


def test_ssprk3_trial_matches_exact_stability_polynomial():
    dt = 0.1
    lam = 2.0
    result = evaluate_ssprk3_trial(positive_state(), lambda value: lam * value, IdealGas(), dt)

    polynomial = 1.0 + lam * dt + (lam * dt) ** 2 / 2.0 + (lam * dt) ** 3 / 6.0
    np.testing.assert_allclose(result.state, positive_state() * polynomial)


def test_rhs_runtime_error_propagates():
    def broken_rhs(value):
        raise RuntimeError("rhs failure")

    with pytest.raises(RuntimeError, match="rhs failure"):
        evaluate_ssprk3_trial(positive_state(), broken_rhs, IdealGas(), 0.1)


@pytest.mark.parametrize("initial_dt_try", [0.0, -1.0, np.nan, np.inf, 1.1])
def test_initial_dt_try_must_be_finite_positive_and_within_cap(initial_dt_try):
    with pytest.raises(ValueError, match="initial_dt_try"):
        backtrack_ssprk3_step(positive_state(), lambda value: np.zeros_like(value), IdealGas(), 1.0, initial_dt_try)


def test_positivity_aware_m3_smoke_accepts_a_step_and_records_controller_data(tmp_path):
    row = run_case(3.0, 13.2, tmp_path, max_steps=1)
    assert row["accepted_steps"] == 1
    assert row["rejected_trials"] >= 1
    assert row["minimum_effective_cfl"] > 0.0


def test_positivity_backtrack_failure_preserves_no_accepted_step(tmp_path):
    row = run_case(
        3.0,
        13.2,
        tmp_path,
        max_steps=1,
        rhs_override=lambda state: np.full_like(state, np.nan),
    )
    assert row["profile_status"] == "FAILED_POSITIVITY_BACKTRACK"
    assert row["accepted_steps"] == 0
    assert row["rejected_trials"] == 20


def test_large_finite_rhs_backtracks_then_accepts(tmp_path):
    row = run_case(
        3.0,
        13.2,
        tmp_path,
        max_steps=1,
        rhs_override=lambda state: -1e6 * state,
    )

    assert row["profile_status"] == "NOT_SETTLED"
    assert row["accepted_steps"] == 1
    assert row["rejected_trials"] > 0


def test_selected_cfl_history_has_startup_and_checkpoint_rows(tmp_path):
    row = run_case(
        3.0,
        13.2,
        tmp_path,
        max_steps=100,
        rhs_override=lambda state: np.zeros_like(state),
    )
    with (tmp_path / "mach_3_qaa_13p2" / "cfl_history.csv").open(newline="", encoding="utf-8") as stream:
        selected_steps = [int(item["accepted_step"]) for item in csv.DictReader(stream)]

    assert row["accepted_steps"] == 100
    assert selected_steps == [*range(1, 21), 100]


def test_gate_runs_both_references_before_failure_and_never_screens(tmp_path, monkeypatch):
    calls: list[tuple[float, float]] = []

    def fake_run_case(mach, q_aa, output_directory, **kwargs):
        calls.append((mach, q_aa))
        return {"mach": mach, "q_aa": q_aa, "profile_status": "NOT_SETTLED", "settled": False}

    monkeypatch.setattr(screening, "RESULT_ROOT", tmp_path)
    monkeypatch.setattr(screening, "run_case", fake_run_case)

    assert screening.main([]) == 1
    assert calls == [(3.0, 13.2), (10.0, 13.2)]
    assert not (tmp_path / "screening").exists()


def test_gate_failure_removes_stale_screening_outputs_before_writing_current_gate_and_manifest(tmp_path, monkeypatch):
    stale_paths = (
        tmp_path / "screening" / "old_case" / "case_row.json",
        tmp_path / "plots" / "width_ratio_vs_raa.png",
        tmp_path / "case1_positivity_aware_screening.csv",
        tmp_path / "case1_positivity_aware_screening.md",
        tmp_path / "case1_positivity_aware_summary.md",
    )
    for path in stale_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stale", encoding="utf-8")

    def fake_run_case(mach, q_aa, output_directory, **kwargs):
        return {"mach": mach, "q_aa": q_aa, "profile_status": "NOT_SETTLED", "settled": False}

    monkeypatch.setattr(screening, "RESULT_ROOT", tmp_path)
    monkeypatch.setattr(screening, "run_case", fake_run_case)

    assert screening.main([]) == 1
    assert all(not path.exists() for path in stale_paths)
    with (tmp_path / "reference_gate.json").open(encoding="utf-8") as stream:
        assert json.load(stream)["reference_gate_passed"] is False
    with (tmp_path / "case1_positivity_aware_manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    assert manifest["reference_gate_passed"] is False
    assert manifest["screening_cases"] == []


def test_successful_gate_removes_stale_failed_gate_record_before_writing_current_manifest(tmp_path, monkeypatch):
    (tmp_path / "reference_gate.json").write_text('{"reference_gate_passed": false}', encoding="utf-8")

    def fake_run_case(mach, q_aa, output_directory, **kwargs):
        return {"mach": mach, "q_aa": q_aa, "profile_status": "SETTLED", "settled": True}

    monkeypatch.setattr(screening, "RESULT_ROOT", tmp_path)
    monkeypatch.setattr(screening, "run_case", fake_run_case)
    monkeypatch.setattr(screening, "_screening_rows", lambda root: [])
    monkeypatch.setattr(screening, "_write_tables", lambda root, rows, references: [])
    monkeypatch.setattr(screening, "_write_summary", lambda root, table_rows: None)
    monkeypatch.setattr(screening, "_write_plots", lambda root, rows, table_rows: None)

    assert screening.main([]) == 0
    assert not (tmp_path / "reference_gate.json").exists()
    with (tmp_path / "case1_positivity_aware_manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    assert manifest["reference_gate_passed"] is True
    assert len(manifest["references"]) == 2
