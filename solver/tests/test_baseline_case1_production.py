"""Contract tests for the sealed Case-1 baseline production dispatcher."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from solver.experiments import baseline_case1_production as driver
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
PROFILE_FIELDS = (
    "x",
    "density",
    "pressure",
    "normalized_density",
    "normalized_pressure",
)
PRE_RUN_FILES = (
    "PRE_RUN_RESOLVED_RECORD.json",
    "PRE_RUN_RESOLVED_RECORD.sha256",
)
DIAGNOSTIC_FIELDS = {
    "finite",
    "rho_min",
    "p_min",
    "scaled_state_rms_change",
    "shock_position_x",
    "shock_width_x",
    "shock_width_cells",
    "pressure_overshoot",
    "pressure_undershoot",
    "density_overshoot",
    "density_undershoot",
    "pressure_tv",
    "density_tv",
}


def test_sealed_protocol_constants_are_exact():
    assert asdict(driver.CASE1_PROTOCOL) == {
        "gamma": 1.4,
        "xlim": (0.0, 1.0),
        "nx": 200,
        "ny": 1,
        "shock_location": 0.5,
        "x_lower_boundary": "inflow",
        "x_upper_boundary": "inflow",
        "y_lower_boundary": "periodic",
        "y_upper_boundary": "periodic",
        "spatial_operator": "first_order_finite_volume_rhs",
        "time_integrator": "SSP-RK3 with generic positivity backtracking",
        "nominal_cfl": 0.05,
        "checkpoint_interval": 100,
        "comparison_lag_checkpoints": 10,
        "profile_streak_required": 3,
        "max_steps": 100_000,
    }


def test_all_eight_method_specs_are_uniform_and_introspectable():
    assert driver.METHOD_IDS == EXPECTED_IDS
    assert tuple(driver.METHOD_SPECS) == EXPECTED_IDS

    original = driver.METHOD_SPECS["original"]
    proposed = driver.METHOD_SPECS["proposed"]
    assert (original.q_aa, original.q_at) == (13.2, 0.0)
    assert (proposed.q_aa, proposed.q_at) == (3.96, 0.396)
    assert original.dispatch_source == proposed.dispatch_source == (
        "solver.experiments.unbounded_variants.make_unbounded_method"
    )
    assert original.implementation_source == proposed.implementation_source == (
        "solver/fluxes/unbounded_cross_mode.py"
    )

    for method_id in EXTERNAL_IDS:
        spec = driver.METHOD_SPECS[method_id]
        assert spec.registry_id == method_id
        assert spec.q_aa is None and spec.q_at is None
        assert spec.dispatch_source == "solver.fluxes.registry.get_flux"


def test_resolved_case_record_is_complete_deeply_immutable_and_hash_closed(tmp_path):
    output = tmp_path / "future_case"
    record = driver.resolve_case_record("ausm_plus_up", 3.0, output)

    assert record["schema_version"] == "b2.2_case1_resolved_v1"
    assert record["case_id"] == "case1_stationary_normal_shock"
    assert record["method_id"] == "ausm_plus_up"
    assert record["all_method_ids"] == EXPECTED_IDS
    assert record["mach"] == 3.0
    assert record["gas"]["gamma"] == 1.4
    assert record["domain"] == {"x": (0.0, 1.0), "y": (0.0, 1.0)}
    assert record["grid"] == {"kind": "uniform_cartesian", "nx": 200, "ny": 1}
    assert record["initial_condition"]["shock_location"] == 0.5
    assert len(record["initial_condition"]["state_sha256"]) == 64
    assert record["boundary_conditions"]["kinds"] == (
        "inflow",
        "inflow",
        "periodic",
        "periodic",
    )
    assert record["stopping_condition"]["max_steps"] == 100_000
    assert record["time_integration"]["method"] == "SSP-RK3"
    assert record["spatial_operator"]["order"] == 1
    assert record["common_cfl"] == {"kind": "acoustic_spectral_radius", "value": 0.05}
    assert record["ausm_plus_up"] == {
        "applicable": True,
        "mode": "all_speed_reference_mach",
        "reference_mach": 3.0,
        "high_mach_f_a": 1.0,
    }
    assert record["output"]["root"] == str(output)
    assert record["output"]["artifacts"] == (
        *PRE_RUN_FILES,
        "final_state.npz",
        "final_profile.csv",
        "checkpoints.jsonl",
        "case_row.json",
    )
    assert set(record["method_source_hashes"]) == set(EXPECTED_IDS)
    assert all(len(value) == 64 for value in record["method_source_hashes"].values())
    assert all(len(value) == 64 for value in record["source_hashes"].values())
    assert {
        "solver/fluxes/common.py",
        "solver/fluxes/sos_v4.py",
        "solver/fluxes/rusanov.py",
        "solver/fluxes/proposed_cross_mode.py",
        "solver/core/euler.py",
        "solver/core/entropy.py",
        "solver/core/finite_volume.py",
    } <= set(record["source_hashes"])
    assert len(record["diagnostics"]["profile_metrics_sha256"]) == 64
    assert len(record["diagnostics"]["settlement_predicate_sha256"]) == 64
    assert len(record["diagnostics"]["shock_detector_sha256"]) == 64
    assert record["cost"]["fields"] == (
        "rhs_flux_seconds",
        "accepted_steps",
        "numerical_loop_seconds",
        "flux_calls",
    )
    assert len(record["resolved_record_sha256"]) == 64
    assert json.loads(json.dumps(driver.resolved_record_to_dict(record)))["mach"] == 3.0

    with pytest.raises(TypeError):
        record["mach"] = 10.0
    with pytest.raises(TypeError):
        record["grid"]["nx"] = 100


@pytest.mark.parametrize("method_id", EXTERNAL_IDS)
def test_every_external_method_resolves_through_registry_get_flux(monkeypatch, method_id):
    calls = []

    def fake_get_flux(requested, *, config=None):
        calls.append((requested, config))
        return lambda left, _right, _normal, _gas: np.zeros_like(left)

    monkeypatch.setattr(driver.flux_registry, "get_flux", fake_get_flux)
    resolved = driver.resolve_method(method_id, mach=10.0)

    assert calls[0][0] == method_id
    if method_id == "ausm_plus_up":
        assert calls == [
            (
                "ausm_plus_up",
                AUSMPlusUpConfig(
                    reference_mach=10.0,
                    mode="all_speed_reference_mach",
                ),
            )
        ]
        assert resolved.config == calls[0][1]
        assert resolved.high_mach_f_a == 1.0
    else:
        assert calls == [(method_id, None)]
        assert resolved.config is None


def test_mach_three_ausm_configuration_is_exact(monkeypatch):
    calls = []
    monkeypatch.setattr(
        driver.flux_registry,
        "get_flux",
        lambda method_id, *, config=None: calls.append((method_id, config))
        or (lambda left, _right, _normal, _gas: np.zeros_like(left)),
    )

    resolved = driver.resolve_method("ausm_plus_up", mach=3.0)

    assert calls == [
        (
            "ausm_plus_up",
            AUSMPlusUpConfig(
                reference_mach=3.0,
                mode="all_speed_reference_mach",
            ),
        )
    ]
    assert resolved.config == calls[0][1]
    assert resolved.high_mach_f_a == 1.0


@pytest.mark.parametrize("mach", (3.0, 10.0))
def test_initial_case_is_exact_stationary_rh_setup(mach):
    setup = driver.build_initial_case(mach)

    assert setup.gas.gamma == 1.4
    assert setup.mesh.shape == (1, 200)
    assert setup.mesh.xlim == (0.0, 1.0)
    assert setup.boundaries.x_lower.kind == "inflow"
    assert setup.boundaries.x_upper.kind == "inflow"
    assert setup.boundaries.y_lower.kind == "periodic"
    assert setup.boundaries.y_upper.kind == "periodic"
    assert setup.state.shape == (1, 200, 4)
    assert np.all(np.isfinite(setup.state))
    assert np.all(setup.x[:100] < 0.5)
    assert np.all(setup.x[100:] >= 0.5)
    np.testing.assert_allclose(setup.boundaries.x_lower.primitive, setup.upstream)
    np.testing.assert_allclose(setup.boundaries.x_upper.primitive, setup.downstream)


@pytest.mark.parametrize("method_id", EXPECTED_IDS)
def test_generic_dispatch_is_finite_at_t0_and_writes_raw_artifacts(tmp_path, method_id):
    output = tmp_path / method_id

    row = driver.dispatch_case1_method(method_id, 3.0, output, max_steps=0)

    assert row["method_id"] == method_id
    assert row["profile_status"] == "NOT_PROFILE_SETTLED"
    assert row["accepted_steps"] == 0
    assert row["rejected_trials"] == 0
    assert row["flux_call_count"] == 0
    assert row["exception"] is None
    assert row["finite"] is True
    assert row["run_kind"] == "smoke"
    assert row["requested_max_steps"] == 0
    assert row["status"] == "SMOKE_COMPLETED"
    assert row["production_result"] is False
    assert row["admissibility_status"] == "REALIZED_STATE_ADMISSIBLE"
    assert row["entropy_status"] in {
        "REALIZED_STATE_TADMOR_PASS",
        "REALIZED_STATE_TADMOR_VIOLATION",
    }
    assert row["entropy_diagnostic_scope"] == (
        "uniform realized-state Tadmor residual and physical-admissibility diagnostic; "
        "not a formal entropy-stability proof"
    )
    if method_id == "chandrashekar_ec_ev_llf":
        assert row["formal_entropy_stability_claim"] == "B2.1 Chandrashekar KEP-ES(Rus)"
    else:
        assert row["formal_entropy_stability_claim"] == "NONE_FROM_THIS_DIAGNOSTIC"
    assert "Tadmor" in row["entropy_definition"]
    assert row["entropy_interface_count"] == 199
    assert np.isfinite(row["entropy_production"])
    assert np.isfinite(row["minimum_interface_entropy_production"])
    assert np.isfinite(row["minimum_scaled_entropy_margin"])
    assert {path.name for path in output.iterdir()} == {
        *PRE_RUN_FILES,
        "case_row.json",
        "checkpoints.jsonl",
        "final_profile.csv",
        "final_state.npz",
    }
    persisted = json.loads((output / "case_row.json").read_text(encoding="utf-8"))
    assert persisted == row
    with np.load(output / "final_state.npz", allow_pickle=False) as payload:
        assert payload["state"].shape == (1, 200, 4)
        assert np.all(np.isfinite(payload["state"]))
        np.testing.assert_allclose(payload["x"], driver.build_initial_case(3.0).x)
    with (output / "final_profile.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames or ()) == PROFILE_FIELDS
        assert len(list(reader)) == 200


def test_checkpoint_diagnostics_retain_historical_names_and_jsonl_format(tmp_path):
    output = tmp_path / "diagnostics"
    row = driver.dispatch_case1_method("hlle", 3.0, output, max_steps=0)

    records = [json.loads(line) for line in (output / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["steps"] == 0
    assert records[0]["pseudo_time"] == 0.0
    assert DIAGNOSTIC_FIELDS <= records[0].keys()
    assert DIAGNOSTIC_FIELDS <= row.keys()


def test_dispatcher_refuses_nonempty_output_root(tmp_path):
    output = tmp_path / "not_fresh"
    output.mkdir()
    (output / "keep.txt").write_text("owned", encoding="utf-8")

    with pytest.raises(FileExistsError, match="fresh"):
        driver.dispatch_case1_method("hlle", 3.0, output, max_steps=0)

    assert (output / "keep.txt").read_text(encoding="utf-8") == "owned"


def test_step_limit_classification_cannot_mislabel_smoke_as_production():
    assert driver.classify_run_kind(0) == "smoke"
    assert driver.classify_run_kind(1) == "smoke"
    assert driver.classify_run_kind(99_999) == "smoke"
    assert driver.classify_run_kind(100_000) == "production"


def test_pre_run_record_and_file_hash_exist_before_first_solver_step(monkeypatch, tmp_path):
    output = tmp_path / "pre_run_first"

    def stop_at_first_step(*_args, **_kwargs):
        record_path = output / "PRE_RUN_RESOLVED_RECORD.json"
        sidecar_path = output / "PRE_RUN_RESOLVED_RECORD.sha256"
        assert record_path.exists()
        assert sidecar_path.exists()
        assert sidecar_path.read_text(encoding="utf-8").strip() == hashlib.sha256(
            record_path.read_bytes()
        ).hexdigest()
        raise RuntimeError("intentional pre-solve interruption")

    monkeypatch.setattr(driver, "backtrack_ssprk3_step", stop_at_first_step)
    row = driver.dispatch_case1_method("hlle", 3.0, output, max_steps=1)

    assert row["status"] == "FAILED_EXCEPTION"
    assert row["accepted_steps"] == 0


def test_method_factory_failure_retains_pre_run_record_and_initial_state(monkeypatch, tmp_path):
    output = tmp_path / "method_resolution_failed"

    def fail_method(*_args, **_kwargs):
        raise RuntimeError("registry factory unavailable")

    monkeypatch.setattr(driver, "resolve_method", fail_method)
    row = driver.dispatch_case1_method("hlle", 3.0, output, max_steps=0)

    assert row["status"] == "FAILED_METHOD_RESOLUTION"
    assert row["protocol_status"] == "PASS"
    assert row["exception"] == "RuntimeError: registry factory unavailable"
    assert driver.case_exit_code(row) != 0
    assert {path.name for path in output.iterdir()} == {
        *PRE_RUN_FILES,
        "case_row.json",
        "checkpoints.jsonl",
        "final_profile.csv",
        "final_state.npz",
    }
    with np.load(output / "final_state.npz", allow_pickle=False) as payload:
        np.testing.assert_allclose(payload["state"], driver.build_initial_case(3.0).state)


def test_one_step_uses_common_backtracking_and_reports_effort(monkeypatch, tmp_path):
    original = driver.backtrack_ssprk3_step
    calls = []

    def audited_backtrack(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(driver, "backtrack_ssprk3_step", audited_backtrack)
    row = driver.dispatch_case1_method("hlle", 3.0, tmp_path / "one_step", max_steps=1)

    assert len(calls) == 1
    assert row["accepted_steps"] == 1
    assert row["rhs_call_count"] == 3
    assert row["flux_call_count"] == 3
    assert row["rejected_trials"] == 0
    assert row["minimum_effective_cfl"] == pytest.approx(0.05)
    assert row["mean_effective_cfl"] == pytest.approx(0.05)
    assert row["maximum_effective_cfl"] == pytest.approx(0.05)
    assert row["rhs_time_seconds"] >= 0.0
    assert row["loop_time_seconds"] >= row["rhs_time_seconds"]
    assert row["rhs_flux_seconds"] == row["rhs_time_seconds"]
    assert row["numerical_loop_seconds"] == row["loop_time_seconds"]
    assert row["flux_calls"] == row["flux_call_count"]


def test_numerical_loop_timer_excludes_checkpoint_diagnostics_and_state_copies(monkeypatch, tmp_path):
    clock = [0.0]
    original_diagnostics = driver.checkpoint_diagnostics

    def fake_perf_counter():
        return clock[0]

    def deliberately_slow_diagnostics(*args, **kwargs):
        clock[0] += 10.0
        return original_diagnostics(*args, **kwargs)

    def accepted_noop(state, _rhs, _gas, dt_cap, initial_dt_try=None):
        accepted_dt = dt_cap if initial_dt_try is None else initial_dt_try
        return SimpleNamespace(
            accepted=True,
            state=state,
            status="ACCEPTED",
            accepted_dt=accepted_dt,
            rejected_trials=0,
            provisional_next_dt=accepted_dt,
        )

    monkeypatch.setattr(driver, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(driver, "checkpoint_diagnostics", deliberately_slow_diagnostics)
    monkeypatch.setattr(driver, "backtrack_ssprk3_step", accepted_noop)

    row = driver.dispatch_case1_method("hlle", 3.0, tmp_path / "timing", max_steps=100)

    assert row["accepted_steps"] == 100
    assert row["rhs_flux_seconds"] == 0.0
    assert row["numerical_loop_seconds"] == 0.0


def test_explicit_solver_failure_retains_failure_row_and_raw_state(monkeypatch, tmp_path):
    output = tmp_path / "failed"

    def fail_rhs(*_args, **_kwargs):
        raise RuntimeError("audited flux failure")

    monkeypatch.setattr(driver, "finite_volume_rhs", fail_rhs)
    row = driver.dispatch_case1_method("hlle", 3.0, output, max_steps=1)

    assert row["status"] == "FAILED_EXCEPTION"
    assert row["profile_status"] == "FAILED_EXCEPTION"
    assert row["run_kind"] == "smoke"
    assert row["production_result"] is False
    assert row["exception"] == "RuntimeError: audited flux failure"
    assert row["accepted_steps"] == 0
    assert (output / "final_state.npz").exists()
    assert (output / "final_profile.csv").exists()
    persisted = json.loads((output / "case_row.json").read_text(encoding="utf-8"))
    assert persisted == row


def test_protocol_resolution_failure_is_fail_closed_and_retains_artifacts(monkeypatch, tmp_path):
    output = tmp_path / "protocol_failed"

    def fail_record(*_args, **_kwargs):
        raise RuntimeError("source hash closure failed")

    monkeypatch.setattr(driver, "resolve_case_record", fail_record)
    row = driver.dispatch_case1_method("hlle", 3.0, output, max_steps=0)

    assert row["status"] == "FAILED_PROTOCOL"
    assert row["profile_status"] == "FAILED_PROTOCOL"
    assert row["protocol_status"] == "FAIL"
    assert row["exception"] == "RuntimeError: source hash closure failed"
    assert driver.case_exit_code(row) != 0
    assert {path.name for path in output.iterdir()} == {
        *PRE_RUN_FILES,
        "case_row.json",
        "checkpoints.jsonl",
        "final_profile.csv",
        "final_state.npz",
    }


def test_cli_requires_both_execute_flag_and_output(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        driver.main([])
    with pytest.raises(SystemExit):
        driver.main(["--execute", "--method", "hlle", "--mach", "3"])

    calls = []
    success = {
        "status": "PROFILE_SETTLED",
        "finite": True,
        "exception": None,
        "protocol_status": "PASS",
    }
    monkeypatch.setattr(driver, "dispatch_case1_method", lambda *args, **kwargs: calls.append((args, kwargs)) or success)
    assert driver.main([
        "--execute",
        "--output",
        str(tmp_path / "explicit"),
        "--method",
        "hlle",
        "--mach",
        "3",
    ]) == 0
    assert calls == [(('hlle', 3.0, tmp_path / "explicit"), {})]


@pytest.mark.parametrize(
    "failed_row",
    (
        {"status": "FAILED_EXCEPTION", "finite": True, "exception": "RuntimeError: failed", "protocol_status": "PASS"},
        {"status": "PROFILE_SETTLED", "finite": False, "exception": None, "protocol_status": "PASS"},
        {"status": "PROFILE_SETTLED", "finite": True, "exception": None, "protocol_status": "FAIL"},
    ),
)
def test_cli_returns_nonzero_for_failed_nonfinite_or_protocol_error(monkeypatch, tmp_path, failed_row):
    monkeypatch.setattr(driver, "dispatch_case1_method", lambda *_args, **_kwargs: failed_row)

    exit_code = driver.main([
        "--execute",
        "--output",
        str(tmp_path / "explicit_failure"),
        "--method",
        "hlle",
        "--mach",
        "3",
    ])

    assert exit_code != 0


def test_production_step_ceiling_without_profile_settlement_is_failure_exit():
    row = {
        "status": "NOT_PROFILE_SETTLED",
        "profile_status": "NOT_PROFILE_SETTLED",
        "run_kind": "production",
        "finite": True,
        "exception": None,
        "protocol_status": "PASS",
    }

    assert driver.case_exit_code(row) != 0
