"""Tests for the isolated Case 1 PROFILE_SETTLED screening route."""

from __future__ import annotations

import json

import numpy as np
import pytest

from solver.experiments import profile_settled_case1_qaa_screening as driver


def _checkpoint(*, finite: bool = True, rho_min: float = 1.0, p_min: float = 1.0) -> dict[str, object]:
    return {
        "shock_width_cells": 4.0,
        "pressure_tv": 1.25,
        "density_tv": 1.1,
        "pressure_overshoot": 1.0e-4,
        "pressure_undershoot": 2.0e-4,
        "shock_position_x": 0.5,
        "finite": finite,
        "rho_min": rho_min,
        "p_min": p_min,
    }


def test_profile_gate_ignores_rms_but_requires_physical_scalar_passes():
    now = _checkpoint()
    old = _checkpoint()

    assert driver.profile_settlement_qualifies(now, old, dx=0.005, scaled_rms=1.0e-2)
    assert now["scaled_state_rms_change"] == 1.0e-2

    nonphysical_now = _checkpoint(p_min=0.0)
    assert not driver.profile_settlement_qualifies(nonphysical_now, old, dx=0.005, scaled_rms=0.0)


def test_candidate_stops_after_three_exact_lag_profile_passes_and_writes_checkpoint_snapshot(tmp_path):
    row = driver.run_candidate(
        3.0,
        7.92,
        tmp_path,
        max_steps=1_300,
        rhs_override=lambda state: np.zeros_like(state),
    )

    # The first comparison needs the initial record plus ten 100-step records;
    # three consecutive qualifying comparisons are therefore steps 1000/1100/1200.
    assert row["profile_status"] == "PROFILE_SETTLED"
    assert row["accepted_steps"] == 12 * driver.CHECKPOINT_INTERVAL
    snapshot = tmp_path / "candidates" / "mach_3_qaa_7p92" / "checkpoint_states" / "step_00001200.npz"
    assert snapshot.exists()
    payload = np.load(snapshot)
    assert set(payload.files) >= {"state", "x", "accepted_step", "pseudo_time", "shock_position_x"}
    assert int(payload["accepted_step"]) == 1_200


def test_reused_references_are_retrospectively_profile_settled_without_run_candidate(monkeypatch, tmp_path):
    source_root = tmp_path / "fast_physics_ssprk3_positivity_aware"
    _write_reference_fixture(source_root)

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("retrospective reference classification must not run a candidate")

    monkeypatch.setattr(driver, "run_candidate", fail_if_called)
    rows = driver.retrospective_reference_rows(source_root)

    assert {row["r_aa"] for row in rows} == {1.0}
    assert {row["mach"] for row in rows} == {3.0, 10.0}
    assert all(row["profile_status"] == "PROFILE_SETTLED" for row in rows)
    assert all(row["scaled_state_rms_change"] == 1.0e-2 for row in rows)


def test_candidate_grid_contains_eight_new_points_and_ten_row_artifact_design():
    assert len(driver.candidate_specs()) == 8
    assert len(driver.CANDIDATE_R_AA_VALUES) == 4
    assert driver.TABLE_ROW_COUNT == 10


def test_candidate_route_fixes_the_checkpoint_interval_at_one_hundred_steps(tmp_path):
    with pytest.raises(ValueError, match="fixed at 100"):
        driver.run_candidate(3.0, 7.92, tmp_path, max_steps=0, checkpoint_interval=50)


def _d4_criteria(*, scalar_pass: bool = True) -> list[list[object]]:
    return [
        [0.0, scalar_pass, 1.0], [0.0, True, 1.0], [0.0, True, 1.0],
        [0.0, True, 1.0], [0.0, True, 1.0], [0.0, True, 1.0],
        [1.0e-2, False, -9.0], [True, 1.0, 1.0, True, 1.0],
    ]


def _write_reference_fixture(root, *, first_pass: bool = True) -> None:
    diagnostics = root / "diagnostics_d4"
    diagnostics.mkdir(parents=True)
    cases = {}
    for label, mach, width in (("M3", 3.0, 4.0), ("M10", 10.0, 7.0)):
        case = root / "references" / f"mach_{int(mach)}_qaa_13p2"
        case.mkdir(parents=True)
        case_row = {
            "mach": mach, "q_aa": 13.2, "accepted_steps": 100_000, "steps": 100_000,
            "shock_width_cells": width, "pressure_tv": 1.4, "density_tv": 1.3,
            "pressure_overshoot": 0.01, "pressure_undershoot": 0.02,
            "rho_min": 0.9, "p_min": 0.8, "r_abs": 1.0e-4, "pseudo_time": 4.0,
            "minimum_effective_cfl": 0.025, "mean_effective_cfl": 0.05,
            "maximum_effective_cfl": 0.05, "rejected_trials": 1,
            "entropy_production": 2.0, "minimum_scaled_entropy_margin": 0.0,
            "minimum_scaled_psd_margin": 0.1, "entropy_psd_passed": True,
        }
        (case / "case_row.json").write_text(json.dumps(case_row), encoding="utf-8")
        cases[label] = {
            "comparison_count": 3,
            "comparison_rows": [
                [99_800, 98_800, _d4_criteria(scalar_pass=first_pass)],
                [99_900, 98_900, _d4_criteria()],
                [100_000, 99_000, _d4_criteria()],
            ],
        }
    evidence = {"criterion_definitions": {name: {} for name in driver._D4_CRITERIA}, "cases": cases}
    (diagnostics / "d4_settling_bottleneck_audit.json").write_text(json.dumps(evidence), encoding="utf-8")


def test_retroactive_references_require_three_consecutive_final_window_passes_and_merge_case_metrics(tmp_path):
    source_root = tmp_path / "fast_physics_ssprk3_positivity_aware"
    _write_reference_fixture(source_root, first_pass=False)

    rows = driver.retrospective_reference_rows(source_root)

    assert all(row["profile_status"] == "NOT_PROFILE_SETTLED" for row in rows)
    assert all(row["profile_comparison_streak"] == 2 for row in rows)
    assert all(row["shock_width_cells"] in {4.0, 7.0} for row in rows)
    assert all(row["r_abs"] == 1.0e-4 for row in rows)
    assert all(row["entropy_psd_passed"] is True for row in rows)


def _artifact_row(mach: float, ratio: float, root, *, retrospective: bool = False) -> dict[str, object]:
    q_aa = 13.2 * ratio
    case = root / f"mach_{int(mach)}_qaa_{str(q_aa).replace('.', 'p')}"
    case.mkdir(parents=True, exist_ok=True)
    return {
        "mach": mach, "q_aa": q_aa, "r_aa": ratio, "profile_status": "PROFILE_SETTLED",
        "settled": True, "accepted_steps": 1000, "steps": 1000, "pseudo_time": 1.0,
        "shock_width_cells": 4.0 if mach == 3.0 else 7.0,
        "pressure_tv": 1.2, "density_tv": 1.1, "pressure_overshoot": 0.01,
        "pressure_undershoot": 0.02, "density_overshoot": 0.03, "density_undershoot": 0.04,
        "rho_min": 0.9, "p_min": 0.8, "r_abs": 1.0e-4,
        "minimum_effective_cfl": 0.025, "mean_effective_cfl": 0.05,
        "maximum_effective_cfl": 0.05, "rejected_trials": 0,
        "entropy_production": 2.0, "minimum_scaled_entropy_margin": 0.0,
        "minimum_scaled_psd_margin": 0.1, "entropy_psd_passed": True,
        "scaled_state_rms_change": 1.0e-2, "case_directory": str(case),
        "retrospective": retrospective,
    }


def test_owned_output_bundle_writes_complete_ten_point_artifacts_and_finite_reference_ratios(tmp_path):
    rows = [
        _artifact_row(mach, ratio, tmp_path / "cases", retrospective=ratio == 1.0)
        for mach in (3.0, 10.0)
        for ratio in (1.0, *driver.CANDIDATE_R_AA_VALUES)
    ]

    driver.write_owned_outputs(tmp_path / "output", rows, references=rows[:1] + rows[5:6])

    output = tmp_path / "output"
    assert (output / "case1_profile_settled_screening.csv").exists()
    assert (output / "case1_profile_settled_screening.json").exists()
    markdown = (output / "case1_profile_settled_screening.md").read_text(encoding="utf-8")
    assert "alignment unavailable" in markdown
    assert (output / "case1_profile_settled_manifest.json").exists()
    assert {path.name for path in (output / "plots").iterdir()} >= {
        "width_ratio_vs_raa.png", "shock_aligned_density_mach3.png", "shock_aligned_density_mach10.png",
        "tv_trends_vs_raa.png", "overshoot_undershoot_trends_vs_raa.png",
    }
    table = json.loads((output / "case1_profile_settled_screening.json").read_text(encoding="utf-8"))
    assert len(table["rows"]) == 10
    assert all(np.isfinite(row["W/Wref"]) for row in table["rows"])


def test_between_checkpoint_positivity_failure_does_not_persist_a_fake_snapshot(tmp_path):
    calls = 0

    def rhs(state):
        nonlocal calls
        calls += 1
        return np.zeros_like(state) if calls <= 3 else np.full_like(state, -1.0e20)

    row = driver.run_candidate(3.0, 7.92, tmp_path, max_steps=10, rhs_override=rhs)

    snapshots = tmp_path / "candidates" / "mach_3_qaa_7p92" / "checkpoint_states"
    assert row["profile_status"] == "FAILED_POSITIVITY_BACKTRACK"
    assert row["accepted_steps"] == 1
    assert not (snapshots / "step_00000001.npz").exists()
    records = (snapshots.parent / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == 1


def test_main_rejects_cli_max_steps_and_legacy_named_output_root(tmp_path):
    with pytest.raises(SystemExit):
        driver.main(["--max-steps", "100"])
    with pytest.raises(ValueError, match="legacy"):
        driver.main(["--root", str(tmp_path / "fast_physics_ssprk3_positivity_aware")])


def test_main_uses_a_named_fixed_one_hundred_thousand_step_limit(monkeypatch, tmp_path):
    called = []
    references = [
        {"mach": 3.0, "q_aa": 13.2, "r_aa": 1.0, "accepted_steps": 1},
        {"mach": 10.0, "q_aa": 13.2, "r_aa": 1.0, "accepted_steps": 1},
    ]

    def fake_candidate(mach, q_aa, root, *, max_steps):
        called.append(max_steps)
        return {"mach": mach, "q_aa": q_aa}

    monkeypatch.setattr(driver, "retrospective_reference_rows", lambda _root: references)
    monkeypatch.setattr(driver, "run_candidate", fake_candidate)
    monkeypatch.setattr(driver, "write_owned_outputs", lambda *_args, **_kwargs: None)

    assert driver.MAIN_MAX_STEPS == 100_000
    assert driver.main(["--root", str(tmp_path), "--run-candidates"]) == 0
    assert called == [100_000] * 8


@pytest.mark.parametrize(
    ("now_steps", "message"),
    [
        ([99_800, 99_900, 99_900], "distinct"),
        ([99_800, 99_900, 100_100], "adjacent"),
    ],
)
def test_retrospective_rejects_malformed_final_window_checkpoint_cadence(tmp_path, now_steps, message):
    source_root = tmp_path / "fast_physics_ssprk3_positivity_aware"
    _write_reference_fixture(source_root)
    path = source_root / "diagnostics_d4" / "d4_settling_bottleneck_audit.json"
    evidence = json.loads(path.read_text(encoding="utf-8"))
    for case in evidence["cases"].values():
        case["comparison_rows"] = [
            [step, step - 1_000, _d4_criteria()]
            for step in now_steps
        ]
    path.write_text(json.dumps(evidence), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        driver.retrospective_reference_rows(source_root)


def test_owned_root_rejects_a_nonexistent_descendant_of_legacy_root():
    nested = driver.LEGACY_REFERENCE_ROOT / "future" / "candidate_output"

    with pytest.raises(ValueError, match="legacy"):
        driver._assert_owned_root(nested)


def test_default_main_never_invokes_candidate_runner(monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "retrospective_reference_rows", lambda _root: [])
    monkeypatch.setattr(driver, "run_candidate", lambda *_args, **_kwargs: pytest.fail("default main must not run candidates"))

    assert driver.main(["--root", str(tmp_path)]) == 0
    plan = json.loads((tmp_path / "profile_settled_run_plan.json").read_text(encoding="utf-8"))
    assert plan["candidate_execution"] == "not invoked without --run-candidates"
