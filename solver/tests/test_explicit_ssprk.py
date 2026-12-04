import json

import numpy as np
import pytest

from solver.core.euler import IdealGas, primitive_to_conservative
from solver.core.explicit_ssprk import Ssprk3StepFailure, advance_ssprk3_step
from solver.experiments.fast_case1_qaa_screening import (
    profile_settlement_qualifies,
    run_case,
)
import solver.experiments.fast_case1_qaa_screening as fast_screening


def _positive_state(gas: IdealGas) -> np.ndarray:
    return primitive_to_conservative(np.array([1.2, 0.4, -0.15, 1.1]), gas)


def test_zero_rhs_leaves_state_unchanged():
    gas = IdealGas()
    state = _positive_state(gas)

    result = advance_ssprk3_step(state, lambda value: np.zeros_like(value), gas, 0.2, 3.5)

    np.testing.assert_array_equal(result, state)


def test_rhs_exception_propagates_unchanged():
    gas = IdealGas()
    state = _positive_state(gas)
    sentinel = RuntimeError("sentinel")

    def failing_rhs(value):
        raise sentinel

    with pytest.raises(RuntimeError) as captured:
        advance_ssprk3_step(state, failing_rhs, gas, 0.2, 3.5)

    assert captured.value is sentinel


def test_linear_rhs_matches_ssprk3_stability_polynomial():
    gas = IdealGas()
    state = _positive_state(gas)
    dt = 0.2
    factor = 1.0 - dt + dt**2 / 2.0 - dt**3 / 6.0

    result = advance_ssprk3_step(state, lambda value: -value, gas, dt, 1.25)

    np.testing.assert_allclose(result, factor * state, rtol=0.0, atol=1.0e-14)


def test_nonphysical_first_stage_raises_stage_guard_failure():
    gas = IdealGas()
    state = _positive_state(gas)

    def destructive_rhs(value):
        return np.array([-20.0, 0.0, 0.0, 0.0])

    with pytest.raises(Ssprk3StepFailure, match=r"stage=1.*pseudo-time=2.0"):
        advance_ssprk3_step(state, destructive_rhs, gas, 0.1, 2.0)


@pytest.mark.parametrize("dt", [0.0, -0.1, np.nan, np.inf, -np.inf])
def test_invalid_dt_is_rejected_at_initial_stage(dt):
    gas = IdealGas()
    state = _positive_state(gas)

    with pytest.raises(
        Ssprk3StepFailure,
        match=r"stage=0.*pseudo-time=4.25.*dt must be finite and positive",
    ):
        advance_ssprk3_step(state, lambda value: np.zeros_like(value), gas, dt, 4.25)


@pytest.mark.parametrize("pseudo_time", [np.nan, np.inf, -np.inf])
def test_nonfinite_pseudo_time_is_rejected_at_initial_stage(pseudo_time):
    gas = IdealGas()
    state = _positive_state(gas)

    with pytest.raises(
        Ssprk3StepFailure,
        match=rf"stage=0.*pseudo-time={pseudo_time}.*pseudo-time must be finite",
    ):
        advance_ssprk3_step(state, lambda value: np.zeros_like(value), gas, 0.2, pseudo_time)


@pytest.mark.parametrize("invalid_kind", ["nan_density", "nan_energy", "zero_density", "negative_pressure"])
def test_invalid_initial_state_is_rejected_at_stage_zero(invalid_kind):
    gas = IdealGas()
    state = _positive_state(gas).copy()
    if invalid_kind == "nan_density":
        state[0] = np.nan
    elif invalid_kind == "nan_energy":
        state[3] = np.nan
    elif invalid_kind == "zero_density":
        state[0] = 0.0
    else:
        state[3] = -1.0

    with pytest.raises(Ssprk3StepFailure, match=r"stage=0.*pseudo-time=7.5"):
        advance_ssprk3_step(state, lambda value: np.zeros_like(value), gas, 0.2, 7.5)


def test_fast_driver_mach3_saturated_case_records_stage_failure_without_clipping(tmp_path):
    row = run_case(3.0, 13.2, 0.1, tmp_path, max_steps=5)

    assert row["profile_status"] == "FAILED_NONPHYSICAL"
    assert row["rho_min"] > 0.0 and row["p_min"] > 0.0
    assert row["steps"] == 0


def test_fast_driver_records_nonphysical_case_without_clipping(tmp_path):
    row = run_case(
        3.0, 13.2, 0.1, tmp_path, max_steps=1,
        rhs_override=lambda state: -1.0e6 * state,
    )

    assert row["profile_status"] == "FAILED_NONPHYSICAL"
    assert row["steps"] == 0


def test_profile_settlement_uses_all_eight_required_rules():
    checkpoint_old = {
        "shock_width_cells": 3.0,
        "pressure_tv": 1.02,
        "density_tv": 1.01,
        "pressure_overshoot": 0.001,
        "pressure_undershoot": 0.002,
        "shock_position_x": 0.5,
        "rho_min": 1.0,
        "p_min": 1.0,
        "finite": True,
    }
    checkpoint_now = {**checkpoint_old, "shock_position_x": 0.5002}
    state_old = np.ones((1, 2, 4))
    state_now = state_old + 5.0e-7
    scale = np.ones(4)

    assert profile_settlement_qualifies(
        checkpoint_now, checkpoint_old, state_now, state_old, dx=0.005, state_scale=scale
    )

    moved = {**checkpoint_now, "shock_position_x": 0.5003}
    assert not profile_settlement_qualifies(
        moved, checkpoint_old, state_now, state_old, dx=0.005, state_scale=scale
    )


def test_fast_driver_records_scaled_state_rms_at_first_ten_checkpoint_comparison(tmp_path):
    row = run_case(
        3.0, 13.2, 0.1, tmp_path, max_steps=10, checkpoint_interval=1,
        rhs_override=lambda state: np.zeros_like(state),
    )

    records = [json.loads(line) for line in (tmp_path / "mach_3_qaa_13p2" / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()]

    assert row["steps"] == 10
    assert records[9]["scaled_state_rms_change"] is None
    assert records[10]["scaled_state_rms_change"] == pytest.approx(0.0)


def test_pilot_retry_serializes_all_rows_and_manifest_keeps_them_auditable(tmp_path, monkeypatch):
    def fake_run_case(mach, q_aa, cfl, output_directory, **kwargs):
        return {
            "mach": mach, "q_aa": q_aa, "cfl": cfl, "profile_status": "FAILED_NONPHYSICAL" if cfl == 0.1 else "NOT_SETTLED",
            "finite": True, "rho_min": 1.0, "p_min": 1.0,
        }

    monkeypatch.setattr(fast_screening, "run_case", fake_run_case)
    monkeypatch.setattr(fast_screening, "RESULT_ROOT", tmp_path)

    assert fast_screening.main([]) == 1

    pilot = json.loads((tmp_path / "cfl_pilot" / "pilot_rows.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "case1_fast_screening_manifest.json").read_text(encoding="utf-8"))
    assert pilot["selected_cfl"] == 0.05
    assert [row["cfl"] for row in pilot["all_rows"]] == [0.1, 0.1, 0.05, 0.05]
    assert [row["cfl"] for row in pilot["selected_rows"]] == [0.05, 0.05]
    assert [row["cfl"] for row in manifest["pilot"]["all_rows"]] == [0.1, 0.1, 0.05, 0.05]
