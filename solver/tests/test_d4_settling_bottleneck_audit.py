"""Tests for the read-only D4 checkpoint settling audit."""

from __future__ import annotations

import json

import numpy as np
import pytest

from solver.experiments.d4_settling_bottleneck_audit import _classify, main, run_audit


def _checkpoint(step: int, *, position: float, width: float, rms: float) -> dict[str, object]:
    return {
        "steps": step,
        "pseudo_time": step / 1000.0,
        "finite": True,
        "rho_min": 1.0,
        "p_min": 1.0,
        "shock_width_cells": width,
        "pressure_tv": 1.0 + step * 1.0e-8,
        "density_tv": 1.0 + step * 2.0e-8,
        "pressure_overshoot": step * 1.0e-8,
        "pressure_undershoot": step * 2.0e-8,
        "shock_position_x": position,
        "scaled_state_rms_change": rms,
    }


@pytest.fixture
def artifact_root(tmp_path):
    """Create the scalar-only, positivity-aware reference artifact layout."""

    for mach, offset in ((3, 0.0), (10, 0.01)):
        case = tmp_path / "references" / f"mach_{mach}_qaa_13p2"
        case.mkdir(parents=True)
        records = [
            _checkpoint(step, position=0.5 + offset + step * 1.0e-7, width=4.0 + step * 1.0e-7, rms=2.0e-5)
            for step in range(0, 20_001, 1000)
        ]
        # The required comparator is exactly 1,000 accepted steps before final.
        records[-2] = _checkpoint(19_000, position=0.5019 + offset, width=4.0019, rms=2.0e-5)
        records[-1] = _checkpoint(20_000, position=0.5020 + offset, width=4.0020, rms=2.0e-5)
        (case / "checkpoints.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        x = np.linspace(0.0025, 0.9975, 200)
        np.savez(case / "initial_state.npz", state=np.ones((1, 200, 4)), x=x)
        np.savez(case / "final_state.npz", state=np.ones((1, 200, 4)), x=x)
    return tmp_path


def test_d4_uses_final_checkpoint_and_exact_existing_thresholds(artifact_root):
    audit = run_audit(artifact_root)
    final = audit["cases"]["M3"]["final_comparison"]
    criteria = final["criteria"]

    assert final["now_step"] == 20_000
    assert final["old_step"] == 19_000
    assert set(criteria) == {
        "relative_w10_90_change", "relative_pressure_tv_change", "relative_density_tv_change",
        "pressure_overshoot_change", "pressure_undershoot_change", "shock_position_change_cells",
        "scaled_state_rms_change", "physicality",
    }
    thresholds = {
        "relative_w10_90_change": 1.0e-3, "relative_pressure_tv_change": 1.0e-3,
        "relative_density_tv_change": 1.0e-3, "pressure_overshoot_change": 1.0e-3,
        "pressure_undershoot_change": 1.0e-3, "shock_position_change_cells": 0.05,
        "scaled_state_rms_change": 1.0e-6,
    }
    for name, threshold in thresholds.items():
        criterion = criteria[name]
        assert criterion["threshold"] == threshold
        assert criterion["pass"] is (name != "scaled_state_rms_change")
        assert criterion["normalized_margin_to_threshold"] == pytest.approx(
            (threshold - criterion["current_value"]) / threshold
        )
    physicality = criteria["physicality"]
    assert physicality["pass"] is True
    assert physicality["finite"]["current_value"] is True
    assert physicality["rho_min"]["threshold"] == 0.0
    assert physicality["rho_min"]["normalized_margin_to_threshold"] == 1.0
    assert physicality["p_min"]["threshold"] == 0.0
    assert physicality["p_min"]["normalized_margin_to_threshold"] == 1.0


def test_d4_audits_every_qualifying_final_window_comparison_and_trends(artifact_root):
    audit = run_audit(artifact_root)
    case = audit["cases"]["M3"]

    final_window = case["final_10000_step_window"]
    assert final_window["comparison_count"] == 11
    assert [entry["now_step"] for entry in final_window["comparisons"]] == list(range(10_000, 20_001, 1000))
    assert all(entry["old_step"] == entry["now_step"] - 1000 for entry in final_window["comparisons"])
    assert final_window["criterion_trends"]["relative_w10_90_change"]["assessment"] == "stationary"
    assert final_window["criterion_trends"]["relative_pressure_tv_change"]["assessment"] == "stationary"
    assert final_window["criterion_trends"]["pressure_overshoot_change"]["assessment"] == "stationary"

    drift = case["traveling_profile"]["late_position_drift"]
    assert drift["window_start_step"] == 0
    assert drift["window_end_step"] == 20_000
    assert drift["slope_x_per_pseudo_time"] == pytest.approx(1.0e-4)
    assert case["traveling_profile"]["scalar_morphology_stationary"] is True
    assert case["classification"] == "STATE_RMS_ONLY_BLOCKING"
    assert "TRAVELING_PROFILE_SETTLED cannot be confirmed" in case["classification_caveat"]


def test_d4_classifies_other_mandatory_branches(artifact_root):
    path = artifact_root / "references" / "mach_3_qaa_13p2" / "checkpoints.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records[-1]["scaled_state_rms_change"] = 2.0e-7
    records[-1]["pressure_tv"] = 1.1
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    audit = run_audit(artifact_root)
    assert audit["cases"]["M3"]["classification"] == "PHYSICAL_PROFILE_STILL_EVOLVING"


def test_d4_classification_has_all_and_only_mandatory_branches():
    common = dict(data_complete=True, physicality_passes=True, scalar_morphology_settled=True)
    assert _classify(**common, state_rms_passes=False, aligned_rms_available=False, aligned_rms_passes=False) == "STATE_RMS_ONLY_BLOCKING"
    assert _classify(**common, state_rms_passes=True, aligned_rms_available=True, aligned_rms_passes=True) == "TRAVELING_PROFILE_SETTLED"
    assert _classify(**{**common, "scalar_morphology_settled": False}, state_rms_passes=True, aligned_rms_available=False, aligned_rms_passes=False) == "PHYSICAL_PROFILE_STILL_EVOLVING"
    assert _classify(**{**common, "physicality_passes": False}, state_rms_passes=True, aligned_rms_available=True, aligned_rms_passes=True) == "MULTIPLE_CRITERIA_BLOCKING"


def test_d4_rejects_a_missing_exact_1000_step_predecessor(artifact_root):
    path = artifact_root / "references" / "mach_3_qaa_13p2" / "checkpoints.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(json.dumps(record) + "\n" for record in records if record["steps"] != 9_000), encoding="utf-8")

    with pytest.raises(ValueError, match="exact 1,000-step predecessor"):
        run_audit(artifact_root)


def test_d4_does_not_fabricate_aligned_rms_without_checkpoint_states(artifact_root):
    audit = run_audit(artifact_root)
    traveling = audit["cases"]["M3"]["traveling_profile"]
    aligned = traveling["shock_aligned_state_rms"]

    assert aligned["available"] is False
    assert "not persisted" in aligned["reason"]


def test_d4_writes_json_and_markdown_only_under_diagnostics_d4(artifact_root):
    assert main(["--root", str(artifact_root)]) == 0
    output = artifact_root / "diagnostics_d4"
    assert (output / "d4_settling_bottleneck_audit.json").exists()
    markdown = output / "d4_settling_bottleneck_audit.md"
    assert markdown.exists()
    assert "not persisted" in markdown.read_text(encoding="utf-8")
    payload = json.loads((output / "d4_settling_bottleneck_audit.json").read_text(encoding="utf-8"))
    assert set(payload) >= {"criterion_definitions", "cases"}
    assert set(payload["cases"]).issubset({"M3", "M10"})
    assert {case["classification"] for case in payload["cases"].values()}.issubset({
        "PHYSICAL_PROFILE_STILL_EVOLVING", "TRAVELING_PROFILE_SETTLED",
        "STATE_RMS_ONLY_BLOCKING", "MULTIPLE_CRITERIA_BLOCKING",
    })
    assert "comparison_rows" in payload["cases"]["M3"]
    assert "comparisons" not in payload["cases"]["M3"]
    assert not any(artifact_root.glob("*.json"))
