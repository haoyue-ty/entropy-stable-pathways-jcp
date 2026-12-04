"""Contract tests for Phase B2.5 Case-7 package postprocessing."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from solver.experiments import baseline_case7_production as driver
from solver.experiments import postprocess_baseline_case7_production as post


CANONICAL_IDS = list(driver.METHOD_IDS)
REQUIRED = {
    "case7_external_baseline_summary.csv", "case7_external_baseline_summary.json", "case7_internal_causal_comparison.csv",
    "historical_consistency_audit.md", "claim_audit.md", "production_manifest.json", "production_manifest.md",
    "RESULT_CLASSIFICATION.json", "VALIDATION_SUMMARY.json", "FILE_HASHES.json", "SCIENTIFIC_REPORT.md", "SOURCE_HASH_AUDIT.json", "RUN_STATUS.json", "RUN_STATUS.csv", "PROVENANCE_RECONCILIATION.md",
}


def _write_raw_case(root: Path, method_id: str) -> None:
    output = root / "RAW" / method_id
    row = driver.dispatch_case7_method(method_id, output, max_steps=0)
    row["status"] = "COMPLETED"
    row["run_kind"] = "production"
    row["production_result"] = True
    row["accepted_steps"] = 6901
    row["final_time"] = 10.0
    row.update({"rho_L2": {"original": 0.03, "reduced_qaa": 0.029, "proposed": 0.0290002}.get(method_id, 0.02), "kinetic_energy_retention": {"original": 0.535, "reduced_qaa": 0.5354, "proposed": 0.53539}.get(method_id, 0.6), "enstrophy_retention": {"original": 0.371, "reduced_qaa": 0.3714, "proposed": 0.37138}.get(method_id, 0.45)})
    if method_id == "proposed":
        row.update({"activation_max": 4.7e-6, "activation_integral": 1.8e-4, "D_at": 4.2e-5, "isolated_qat_rhs": 2.9e-5})
    (output / "case_row.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")


def test_build_package_writes_causal_summary_audits_and_figure_source_data(tmp_path) -> None:
    for method_id in CANONICAL_IDS:
        _write_raw_case(tmp_path, method_id)
    post.write_production_manifest(tmp_path)
    result = post.build_case7_postprocess_package(tmp_path)

    assert result["canonical_rows"] == 9
    assert REQUIRED <= {path.name for path in tmp_path.iterdir()}
    with (tmp_path / "case7_external_baseline_summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["configuration"] for row in rows] == CANONICAL_IDS
    assert len(rows) == 9
    assert {"rho_L1", "rho_L2", "rho_Linf", "kinetic_energy_retention", "enstrophy_retention", "vortex_center_drift", "low_k_energy", "mid_k_energy", "high_k_energy", "activation_max", "PSD_status"} <= rows[0].keys()
    assert rows[3]["activation_max"] == ""
    causal = list(csv.DictReader((tmp_path / "case7_internal_causal_comparison.csv").open(newline="", encoding="utf-8")))
    assert causal and {"Metric", "A Original", "B reduced-qaa", "D Proposed", "B-A", "D-B"} <= causal[0].keys()
    figures = tmp_path / "FIGURES"
    assert (figures / "SOURCE_DATA").is_dir()
    assert any((figures / "SOURCE_DATA").glob("*.csv"))
    assert (figures / "01_density_error_comparison.png").is_file()
    assert (figures / "10_qat_activation_history.png").is_file()


def test_package_uses_allowed_classification_and_avoids_ranking_language(tmp_path) -> None:
    for method_id in CANONICAL_IDS:
        _write_raw_case(tmp_path, method_id)
    post.write_production_manifest(tmp_path)
    post.build_case7_postprocess_package(tmp_path)

    classification = json.loads((tmp_path / "RESULT_CLASSIFICATION.json").read_text(encoding="utf-8"))
    assert classification["production_gate"] == "CASE7_EXTERNAL_SMOOTH_FLOW_PRODUCTION_COMPLETE"
    assert classification["scientific_classification"] in post.ALLOWED_CLASSIFICATIONS
    text = (tmp_path / "claim_audit.md").read_text(encoding="utf-8").lower()
    for forbidden in ("best vortex-preserving", "high-fidelity vortex preservation", "optimal", "universally improves"):
        assert forbidden not in text


def test_summary_json_uses_null_for_nonapplicable_values_and_hash_excludes_itself(tmp_path) -> None:
    for method_id in CANONICAL_IDS:
        _write_raw_case(tmp_path, method_id)
    post.write_production_manifest(tmp_path)
    post.build_case7_postprocess_package(tmp_path)

    rows = json.loads((tmp_path / "case7_external_baseline_summary.json").read_text(encoding="utf-8"))
    assert next(row for row in rows if row["configuration"] == "hlle")["activation_max"] is None
    hashes = json.loads((tmp_path / "FILE_HASHES.json").read_text(encoding="utf-8"))
    assert "FILE_HASHES.json" not in hashes["files"]
    validation = json.loads((tmp_path / "VALIDATION_SUMMARY.json").read_text(encoding="utf-8"))
    assert validation["raw_or_manifest_modified"] is False


def test_summary_aggregates_activation_over_all_frozen_output_times(tmp_path) -> None:
    for method_id in CANONICAL_IDS:
        _write_raw_case(tmp_path, method_id)
    proposed_checkpoint_root = tmp_path / "RAW" / "proposed" / "source_data"
    for step, activation, dissipation, rhs in ((0, 1.0e-7, 2.0e-6, 3.0e-6), (1725, 4.0e-6, 5.0e-5, 6.0e-5)):
        (proposed_checkpoint_root / f"checkpoint_{step:06d}.json").write_text(json.dumps({"step": step, "time": float(step), "A_at_max": activation, "A_at_int": activation * 10.0, "D_at": dissipation, "isolated_qat_rhs_max": rhs}), encoding="utf-8")
    post.write_production_manifest(tmp_path)
    post.build_case7_postprocess_package(tmp_path)

    rows = json.loads((tmp_path / "case7_external_baseline_summary.json").read_text(encoding="utf-8"))
    proposed = next(row for row in rows if row["configuration"] == "proposed")
    assert proposed["activation_max"] == 4.0e-6
    assert abs(proposed["activation_integral"] - 4.0e-5) < 1.0e-18
    assert proposed["D_at"] == 5.0e-5
    assert proposed["isolated_qat_rhs"] == 6.0e-5


def test_source_hash_audit_distinguishes_actual_pre_run_closure_from_manifest(tmp_path) -> None:
    for method_id in CANONICAL_IDS:
        _write_raw_case(tmp_path, method_id)
    post.write_production_manifest(tmp_path)
    post.build_case7_postprocess_package(tmp_path)

    audit = json.loads((tmp_path / "SOURCE_HASH_AUDIT.json").read_text(encoding="utf-8"))
    assert audit["all_pre_run_sidecars_verified"] is True
    assert audit["all_methods_share_actual_source_hashes"] is True
    assert audit["manifest_to_actual_source_hash_match"] is True


def test_run_status_retains_canonical_records_without_inventing_retry_data(tmp_path) -> None:
    for method_id in CANONICAL_IDS:
        _write_raw_case(tmp_path, method_id)
    post.write_production_manifest(tmp_path)
    post.build_case7_postprocess_package(tmp_path)

    status = json.loads((tmp_path / "RUN_STATUS.json").read_text(encoding="utf-8"))
    canonical = [row for row in status if row["attempt_role"] == "canonical"]
    assert [row["configuration"] for row in canonical] == CANONICAL_IDS
    assert all(row["status"] == "COMPLETED" for row in canonical)
    assert all(row["failure_type"] is None for row in canonical)
    assert not [row for row in status if row["attempt_role"] == "retained_infrastructure_attempt"]


def test_scientific_report_answers_all_eight_questions_without_ranking(tmp_path) -> None:
    for method_id in CANONICAL_IDS:
        _write_raw_case(tmp_path, method_id)
    post.write_production_manifest(tmp_path)
    post.build_case7_postprocess_package(tmp_path)

    text = (tmp_path / "SCIENTIFIC_REPORT.md").read_text(encoding="utf-8").lower()
    for question in range(1, 9):
        assert f"## q{question}" in text
    assert "common first-order fv protocol" in text
    assert "overall score" not in text
