from __future__ import annotations

import json
from pathlib import Path

from solver.experiments import postprocess_selected_grid_refinement_b31 as post


def test_case8_row_uses_final_metrics_and_preserves_grid_level(tmp_path: Path) -> None:
    record = tmp_path / "POST_RUN_COMPLETION_RECORD.json"
    record.write_text(json.dumps({
        "case": "case8", "grid_level": "C", "grid": {"nx": 64, "ny": 16},
        "configuration": {"id": "A_original", "q_aa": 13.2, "q_at": 0.0},
        "completion": "COMPLETED", "production_result": True,
        "accepted_steps": 956, "final_time": 0.08, "finite": True, "rho_min": 0.9, "p_min": 0.8,
        "result": {"final": {"mean_shock_width": 0.02, "tangential_seeded_mode": 0.01, "front_high_k_energy": 1e-6}},
    }), encoding="utf-8")
    row = post.case8_row_from_completion(record)
    assert row["grid_level"] == "C"
    assert row["configuration"] == "A_original"
    assert row["shock_width_physical"] == 0.02
    assert row["seed_mode_final"] == 0.01
    assert row["front_high_k"] == 1e-6


def test_collect_completion_rows_requires_only_complete_production_records(tmp_path: Path) -> None:
    completed = tmp_path / "case8" / "C" / "A_original" / "POST_RUN_COMPLETION_RECORD.json"
    completed.parent.mkdir(parents=True)
    completed.write_text(json.dumps({
        "case": "case8", "grid_level": "C", "grid": {"nx": 64, "ny": 16},
        "configuration": {"id": "A_original", "q_aa": 13.2, "q_at": 0.0},
        "completion": "COMPLETED", "production_result": True,
        "accepted_steps": 10, "final_time": 0.08, "finite": True, "rho_min": 0.9, "p_min": 0.8,
        "result": {"final": {"mean_shock_width": 0.02}},
    }), encoding="utf-8")
    incomplete = tmp_path / "case8" / "F" / "A_original" / "POST_RUN_COMPLETION_RECORD.json"
    incomplete.parent.mkdir(parents=True)
    incomplete.write_text(json.dumps({
        "case": "case8", "grid_level": "F", "grid": {"nx": 256, "ny": 64},
        "configuration": {"id": "A_original", "q_aa": 13.2, "q_at": 0.0},
        "completion": "PARTIAL", "production_result": False,
        "accepted_steps": 2, "final_time": 0.01, "finite": True, "rho_min": 0.9, "p_min": 0.8,
        "result": {"final": {}},
    }), encoding="utf-8")

    rows = post.collect_completed_rows(tmp_path, "case8")

    assert len(rows) == 1
    assert rows[0]["grid_level"] == "C"
    assert rows[0]["completion_record"] == "case8/C/A_original/POST_RUN_COMPLETION_RECORD.json"


def test_completion_coverage_reports_missing_grid_configuration_pairs(tmp_path: Path) -> None:
    manifest = tmp_path / "case8" / "grid_manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({
        "contract": {"variants": [{"id": "A_original"}, {"id": "B_reduced_qaa"}]},
    }), encoding="utf-8")
    record = tmp_path / "case8" / "C" / "A_original" / "POST_RUN_COMPLETION_RECORD.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({
        "case": "case8", "grid_level": "C", "configuration": {"id": "A_original"},
        "completion": "COMPLETED", "production_result": True,
    }), encoding="utf-8")

    coverage = post.completion_coverage(tmp_path, "case8")

    assert coverage["planned_count"] == 4
    assert coverage["completed_count"] == 1
    assert coverage["missing"] == ["C/B_reduced_qaa", "F/A_original", "F/B_reduced_qaa"]


def test_relative_h_uses_the_refined_direction_of_each_case() -> None:
    assert post.relative_h("case8", {"nx": 64, "ny": 16}) == 1 / 64
    assert post.relative_h("case7", {"nx": 256, "ny": 256}) == 1 / 256
    assert post.relative_h("cylinder", {"nr": 32, "ntheta": 128, "stretch": 3.0}) == 1 / 128
