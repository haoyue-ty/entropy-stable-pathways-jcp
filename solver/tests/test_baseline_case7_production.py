"""Contract tests for the Case-7 B2.5 external production dispatcher."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest

from solver.experiments import baseline_case7_production as driver
from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig


EXPECTED_IDS = (
    "original",
    "reduced_qaa",
    "proposed",
    "roe_hh",
    "hlle",
    "hllc",
    "hllemcc",
    "ausm_plus_up",
    "chandrashekar_ec_ev_llf",
)
PRE_RUN_FILES = ("PRE_RUN_RESOLVED_RECORD.json", "PRE_RUN_RESOLVED_RECORD.sha256")


def test_exact_nine_method_order_and_authoritative_case7_protocol() -> None:
    assert driver.METHOD_IDS == EXPECTED_IDS
    assert tuple(driver.METHOD_SPECS) == EXPECTED_IDS
    assert asdict(driver.CASE7_PROTOCOL) == {
        "gamma": 1.4,
        "nx": 128,
        "ny": 128,
        "xlim": (0.0, 10.0),
        "ylim": (0.0, 10.0),
        "cfl": 0.1,
        "dt": 0.0014490653528474134,
        "steps": 6901,
        "final_time": 10.0,
        "checkpoint_steps": (0, 1725, 3450, 5176, 6901),
        "spatial_order": 1,
        "time_integrator": "SSP-RK3",
        "reference_mach": 1.973191282300403,
    }
    assert (driver.METHOD_SPECS["original"].q_aa, driver.METHOD_SPECS["original"].q_at) == (13.2, 0.0)
    assert (driver.METHOD_SPECS["reduced_qaa"].q_aa, driver.METHOD_SPECS["reduced_qaa"].q_at) == (3.96, 0.0)
    assert (driver.METHOD_SPECS["proposed"].q_aa, driver.METHOD_SPECS["proposed"].q_at) == (3.96, 0.396)


def test_external_methods_use_registry_and_ausm_uses_case7_reference_mach(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, object]] = []

    def fake_get_flux(method_id: str, *, config: object = None):
        calls.append((method_id, config))
        return lambda left, _right, _normal, _gas: np.zeros_like(left)

    monkeypatch.setattr(driver.flux_registry, "get_flux", fake_get_flux)
    for method_id in EXPECTED_IDS[3:]:
        resolved = driver.resolve_method(method_id)
        assert resolved.spec.registry_id == method_id
    assert calls[-2] == (
        "ausm_plus_up",
        AUSMPlusUpConfig(reference_mach=1.973191282300403, mode="all_speed_reference_mach"),
    )
    assert "rusanov" not in driver.METHOD_IDS


def test_resolved_record_closes_source_hashes_and_keeps_identical_initial_state(tmp_path) -> None:
    original = driver.resolve_case_record("original", tmp_path / "original")
    ausm = driver.resolve_case_record("ausm_plus_up", tmp_path / "ausm")

    assert original["initial_condition"]["state_sha256"] == ausm["initial_condition"]["state_sha256"]
    assert original["protocol"] == ausm["protocol"]
    assert ausm["ausm_plus_up"] == {
        "applicable": True,
        "reference_mach": 1.973191282300403,
        "mode": "all_speed_reference_mach",
        "f_a": 1.0,
    }
    assert "solver/cases/isentropic_vortex.py" in ausm["source_hashes"]
    assert "solver/diagnostics/isentropic_vortex.py" in ausm["source_hashes"]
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
    row = driver.dispatch_case7_method("hlle", output, max_steps=1)

    assert row["status"] == "FAILED_NUMERICAL"
    assert row["accepted_steps"] == 0
    assert (output / "case_row.json").is_file()


@pytest.mark.parametrize("method_id", EXPECTED_IDS)
def test_zero_step_dispatch_writes_common_raw_schema(tmp_path, method_id: str) -> None:
    output = tmp_path / method_id
    row = driver.dispatch_case7_method(method_id, output, max_steps=0)

    assert row["method_id"] == method_id
    assert row["run_kind"] == "smoke"
    assert row["production_result"] is False
    assert row["accepted_steps"] == 0
    assert row["status"] == "SMOKE_COMPLETED"
    assert row["protocol_status"] == "PASS"
    assert {"rho_L1", "rho_L2", "rho_Linf", "kinetic_energy_retention", "enstrophy_retention", "vortex_center_drift", "rho_min", "p_min", "finite", "entropy_status", "PSD_status", "accepted_steps"} <= row.keys()
    assert {entry.name for entry in output.iterdir()} == {"checkpoints", "source_data", "activation", "initial_state.npz", "final_state.npz", "case_row.json", *PRE_RUN_FILES}
    assert (output / "checkpoints" / "step_000000.npz").is_file()
    with np.load(output / "final_state.npz", allow_pickle=False) as payload:
        assert payload["state"].shape == (128, 128, 4)
    assert json.loads((output / "case_row.json").read_text(encoding="utf-8"))["method_id"] == method_id


def test_reduced_step_ceiling_is_always_smoke() -> None:
    assert driver.classify_run_kind(0) == "smoke"
    assert driver.classify_run_kind(6900) == "smoke"
    assert driver.classify_run_kind(6901) == "production"


def test_batch_dispatch_accepts_a_previously_frozen_manifest_root(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "production_manifest.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "production_manifest.md").write_text("# frozen\n", encoding="utf-8")
    (tmp_path / "LOGS").mkdir()
    (tmp_path / "RAW_INFRASTRUCTURE_ATTEMPT").mkdir()
    (tmp_path / "RAW").mkdir()

    def smoke_only(method_id: str, output: object):
        return {"method_id": method_id, "status": "SMOKE_COMPLETED", "output": str(output)}

    monkeypatch.setattr(driver, "dispatch_case7_method", smoke_only)
    rows = driver.dispatch_all_case7_methods(tmp_path)

    assert list(rows) == list(EXPECTED_IDS)
    assert (tmp_path / "RAW").is_dir()
