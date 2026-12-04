"""Contract tests for the external Case-8 production dispatcher."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest

from solver.experiments import baseline_case8_production as driver
from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig


EXPECTED_IDS = (
    "original",
    "proposed",
    "roe_hh",
    "hlle",
    "hllc",
    "hllemcc",
    "ausm_plus_up",
    "chandrashekar_ec_ev_llf",
)
EXTERNAL_IDS = EXPECTED_IDS[2:]
PRE_RUN_FILES = (
    "PRE_RUN_RESOLVED_RECORD.json",
    "PRE_RUN_RESOLVED_RECORD.sha256",
)


def test_exact_eight_method_order_and_frozen_protocol_constants() -> None:
    assert driver.METHOD_IDS == EXPECTED_IDS
    assert tuple(driver.METHOD_SPECS) == EXPECTED_IDS
    assert asdict(driver.CASE8_PROTOCOL) == {
        "gamma": 1.4,
        "mach": 6.0,
        "nx": 128,
        "ny": 32,
        "xlim": (0.0, 1.0),
        "ylim": (0.0, 1.0),
        "dt": 4.184100418410042e-05,
        "steps": 1912,
        "final_time": 0.08,
        "checkpoint_steps": (0, 382, 765, 1147, 1530, 1912),
        "spatial_order": 1,
        "time_integrator": "SSP-RK3 with stage guards",
    }
    assert (driver.METHOD_SPECS["original"].q_aa, driver.METHOD_SPECS["original"].q_at) == (13.2, 0.0)
    assert (driver.METHOD_SPECS["proposed"].q_aa, driver.METHOD_SPECS["proposed"].q_at) == (3.96, 0.396)


def test_external_methods_dispatch_only_via_registry_and_no_rusanov(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, object]] = []

    def fake_get_flux(method_id: str, *, config: object = None):
        calls.append((method_id, config))
        return lambda left, _right, _normal, _gas: np.zeros_like(left)

    monkeypatch.setattr(driver.flux_registry, "get_flux", fake_get_flux)
    for method_id in EXTERNAL_IDS:
        resolved = driver.resolve_method(method_id)
        assert resolved.spec.registry_id == method_id
    assert [method_id for method_id, _config in calls] == list(EXTERNAL_IDS)
    assert calls[-2] == (
        "ausm_plus_up",
        AUSMPlusUpConfig(reference_mach=6.0, mode="all_speed_reference_mach"),
    )
    assert "rusanov" not in driver.METHOD_IDS
    assert all(spec.registry_id != "rusanov" for spec in driver.METHOD_SPECS.values())


def test_resolved_record_has_ausm_metadata_hash_closure_and_identical_initial_state(tmp_path) -> None:
    original = driver.resolve_case_record("original", tmp_path / "original")
    ausm = driver.resolve_case_record("ausm_plus_up", tmp_path / "ausm")

    assert original["initial_condition"]["state_sha256"] == ausm["initial_condition"]["state_sha256"]
    assert original["protocol"] == ausm["protocol"]
    assert ausm["ausm_plus_up"] == {
        "applicable": True,
        "reference_mach": 6.0,
        "mode": "all_speed_reference_mach",
        "f_a": 1.0,
    }
    assert "solver/cases/flagship_cross_modal_case8.py" in ausm["source_hashes"]
    assert "solver/diagnostics/flagship_cross_modal_case8.py" in ausm["source_hashes"]
    assert all(len(value) == 64 for value in ausm["source_hashes"].values())


def test_pre_run_record_exists_before_tiny_integration(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    output = tmp_path / "hlle"

    def stop_after_sidecar(*_args, **_kwargs):
        record = output / PRE_RUN_FILES[0]
        sidecar = output / PRE_RUN_FILES[1]
        assert record.is_file() and sidecar.is_file()
        assert sidecar.read_text(encoding="utf-8").strip() == hashlib.sha256(record.read_bytes()).hexdigest()
        raise RuntimeError("intentional test interruption")

    monkeypatch.setattr(driver, "advance_ssprk3_step", stop_after_sidecar)
    row = driver.dispatch_case8_method("hlle", output, max_steps=1)

    assert row["status"] == "FAILED_NUMERICAL"
    assert row["accepted_steps"] == 0
    assert (output / "case_row.json").is_file()


def test_case_row_distinguishes_semantic_record_hash_from_serialized_file_hash(tmp_path) -> None:
    output = tmp_path / "hash_audit"
    row = driver.dispatch_case8_method("hlle", output, max_steps=0)
    record_path = output / PRE_RUN_FILES[0]
    sidecar_path = output / PRE_RUN_FILES[1]
    persisted_record = json.loads(record_path.read_text(encoding="utf-8"))
    file_sha256 = hashlib.sha256(record_path.read_bytes()).hexdigest()

    assert "semantic_resolved_record_sha256" in persisted_record
    assert "resolved_record_sha256" not in persisted_record
    assert row["semantic_resolved_record_sha256"] == persisted_record["semantic_resolved_record_sha256"]
    assert row["pre_run_resolved_record_file_sha256"] == file_sha256
    assert row["pre_run_resolved_record_sidecar_sha256"] == file_sha256
    assert sidecar_path.read_text(encoding="utf-8").strip() == file_sha256


def test_successful_smoke_does_not_create_failure_fallback_directory(tmp_path) -> None:
    output = tmp_path / "clean_smoke"
    row = driver.dispatch_case8_method("hlle", output, max_steps=0)

    assert row["case_row_persistence"] == "PERSISTED"
    assert not (tmp_path / "clean_smoke.case8_failure").exists()


@pytest.mark.parametrize("method_id", EXPECTED_IDS)
def test_zero_step_dispatch_writes_common_raw_schema_and_is_smoke(tmp_path, method_id: str) -> None:
    output = tmp_path / method_id
    row = driver.dispatch_case8_method(method_id, output, max_steps=0)

    assert row["method_id"] == method_id
    assert row["run_kind"] == "smoke"
    assert row["production_result"] is False
    assert row["accepted_steps"] == 0
    assert row["status"] == "SMOKE_COMPLETED"
    assert row["protocol_status"] == "PASS"
    assert {"front_width_mean", "front_position_mean", "front_rms", "front_seeded_amplitude", "front_high_k_energy", "front_high_k_fraction", "transverse_kinetic_energy", "pressure_tv_excess", "rho_min", "p_min", "finite", "entropy_status", "accepted_steps", "rejected_steps", "flux_calls", "rhs_flux_seconds", "numerical_loop_seconds"} <= row.keys()
    assert {item.name for item in output.iterdir()} == {"checkpoints", "source_data", "initial_state.npz", "final_state.npz", "case_row.json", *PRE_RUN_FILES}
    assert (output / "checkpoints" / "step_000000.npz").is_file()
    assert (output / "source_data" / "spectra_step_000000.npz").is_file()
    with np.load(output / "final_state.npz", allow_pickle=False) as payload:
        assert payload["state"].shape == (32, 128, 4)
    assert json.loads((output / "case_row.json").read_text(encoding="utf-8"))["method_id"] == method_id


def test_reduced_step_ceiling_is_always_smoke() -> None:
    assert driver.classify_run_kind(0) == "smoke"
    assert driver.classify_run_kind(1911) == "smoke"
    assert driver.classify_run_kind(1912) == "production"


def test_pre_run_resolution_failure_retains_protocol_row_and_minimal_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "resolution_failure"

    def fail_resolution(*_args, **_kwargs):
        raise RuntimeError("source closure unavailable")

    monkeypatch.setattr(driver, "resolve_case_record", fail_resolution)
    row = driver.dispatch_case8_method("hlle", output, max_steps=0)

    assert row["status"] == "FAILED_PROTOCOL"
    assert row["failure_category"] == "protocol"
    assert row["exception"] == "RuntimeError: source closure unavailable"
    assert (output / "case_row.json").is_file()
    assert (output / "initial_state.npz").is_file()
    assert (output / "source_data" / "initial_state.json").is_file()
    persisted = json.loads((output / "case_row.json").read_text(encoding="utf-8"))
    assert persisted["failure_category"] == "protocol"


def test_pre_run_sidecar_failure_retains_infrastructure_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "sidecar_failure"

    def fail_sidecar(*_args, **_kwargs):
        raise OSError("sidecar device unavailable")

    monkeypatch.setattr(driver, "_persist_pre_run_record", fail_sidecar)
    row = driver.dispatch_case8_method("hlle", output, max_steps=0)

    assert row["status"] == "FAILED_INFRASTRUCTURE"
    assert row["failure_category"] == "infrastructure"
    assert "sidecar device unavailable" in row["exception"]
    assert (output / "case_row.json").is_file()


def test_initial_checkpoint_failure_retains_artifact_detail_and_case_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "checkpoint_failure"

    def fail_initial_checkpoint(*_args, **_kwargs):
        raise OSError("checkpoint device unavailable")

    monkeypatch.setattr(driver, "_write_checkpoint", fail_initial_checkpoint)
    row = driver.dispatch_case8_method("hlle", output, max_steps=0)

    assert row["status"] == "FAILED_INFRASTRUCTURE"
    assert row["failure_category"] == "infrastructure"
    assert row["artifact_failures"] == ["OSError: checkpoint device unavailable"]
    assert (output / "case_row.json").is_file()
    assert (output / "final_state.npz").is_file()


def test_non_oserror_checkpoint_write_failure_is_not_silently_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "checkpoint_runtime_failure"

    def fail_initial_checkpoint(*_args, **_kwargs):
        raise RuntimeError("checkpoint serializer unavailable")

    monkeypatch.setattr(driver, "_write_checkpoint", fail_initial_checkpoint)
    row = driver.dispatch_case8_method("hlle", output, max_steps=0)

    assert row["status"] == "FAILED_INFRASTRUCTURE"
    assert row["artifact_failures"] == ["RuntimeError: checkpoint serializer unavailable"]
    assert (output / "case_row.json").is_file()


def test_method_resolution_failure_keeps_raw_initial_evidence_without_fake_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "method_resolution_failure"

    def fail_method(*_args, **_kwargs):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(driver, "resolve_method", fail_method)
    row = driver.dispatch_case8_method("hlle", output, max_steps=0)

    assert row["status"] == "FAILED_IMPLEMENTATION"
    assert row["failure_category"] == "implementation"
    assert row["diagnostics_status"] == "UNAVAILABLE_METHOD_RESOLUTION"
    assert row["front_width_mean"] is None
    assert (output / "initial_state.npz").is_file()
    assert (output / "checkpoints" / "step_000000.npz").is_file()
    assert (output / "source_data" / "initial_state.json").is_file()


def test_case_row_write_failure_uses_fallback_and_records_primary_artifact_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "row_write_failure"
    original_write_json = driver._write_json

    def fail_only_primary_row(path, value):
        if path == output / "case_row.json":
            raise OSError("primary case-row device unavailable")
        return original_write_json(path, value)

    monkeypatch.setattr(driver, "_write_json", fail_only_primary_row)
    row = driver.dispatch_case8_method("hlle", output, max_steps=0)

    fallback = tmp_path / "row_write_failure.case8_failure" / "case_row.json"
    assert row["case_row_persistence"] == "PERSISTED"
    assert row["case_row_path"] == str(fallback)
    assert row["artifact_failures"] == ["OSError: primary case-row device unavailable"]
    assert fallback.is_file()
