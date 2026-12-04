"""Tests for the historical Shock-Vortex protocol completion."""

from __future__ import annotations

import numpy as np
import pytest

from solver.cases import shock_vortex as sv
from solver.core.euler import IdealGas


def test_historical_explicit_constants_and_three_frozen_variants_are_exact():
    assert sv.PROTOCOL_ID == "HISTORICAL_SHOCK_VORTEX_WITH_PROTOCOL_COMPLETION"
    assert sv.HISTORICAL_GRID == (256, 128)
    assert sv.SHOCK_X0 == pytest.approx(1.25)
    assert sv.VORTEX_CENTER == pytest.approx((1.0, 0.5))
    assert sv.EPSILON == pytest.approx(0.1)
    assert sv.VORTEX_RADIUS == pytest.approx(0.05)
    assert sv.ALPHA == pytest.approx(0.204)
    assert sv.frozen_variants() == (
        ("A_original", 13.2, 0.0),
        ("B_reduced_qaa", 3.96, 0.0),
        ("D_reduced_qaa_low_qat", 3.96, 0.396),
    )


def test_rh_state_is_mach_1p1_consistent_after_galilean_transform():
    gas = IdealGas()
    pre, post, shock_speed = sv.rankine_hugoniot_states(gas)

    assert pre == pytest.approx((1.0, 0.0, 0.0, 1.0))
    assert shock_speed == pytest.approx(-sv.GALILEAN_SPEED)
    assert sv.normal_mass_flux(pre, shock_speed) == pytest.approx(
        sv.normal_mass_flux(post, shock_speed)
    )
    assert sv.normal_momentum_flux(pre, shock_speed, gas) == pytest.approx(
        sv.normal_momentum_flux(post, shock_speed, gas)
    )
    assert sv.normal_energy_flux(pre, shock_speed, gas) == pytest.approx(
        sv.normal_energy_flux(post, shock_speed, gas)
    )


def test_isentropic_vortex_is_finite_symmetric_and_positive_at_the_centre():
    gas = IdealGas()
    points = np.array([[1.0, 0.5], [1.0, 0.525], [1.0, 0.475]])
    primitive = sv.vortex_primitive(points[:, 0], points[:, 1], gas)

    assert np.all(np.isfinite(primitive))
    assert np.all(primitive[:, 0] > 0.0)
    assert np.all(primitive[:, 3] > 0.0)
    assert primitive[0, 1:3] == pytest.approx((0.0, 0.0))
    assert primitive[1, 1] == pytest.approx(-primitive[2, 1])
    assert primitive[1, 2] == pytest.approx(primitive[2, 2])
    assert sv.entropy_indicator(primitive[0], gas) == pytest.approx(
        sv.entropy_indicator(primitive[1], gas)
    )


def test_unapproved_cross_modal_parameter_is_rejected_before_execution(tmp_path):
    with pytest.raises(ValueError, match="frozen"):
        sv.initialize_variant("illegal", 3.96, 1.188, tmp_path, nx=16, ny=8, final_time=0.01)


def test_short_restartable_run_uses_one_dt_for_interaction_and_control(tmp_path):
    metadata = sv.initialize_variant("A_original", 13.2, 0.0, tmp_path, nx=16, ny=8, final_time=0.01)
    row = sv.advance_variant_chunk(
        "A_original", 13.2, 0.0, tmp_path, max_steps=int(metadata["steps"])
    )

    assert row["status"] == "COMPLETED"
    assert row["interaction_dt"] == pytest.approx(row["control_dt"])
    assert row["checkpoint_times"] == row["control_checkpoint_times"]
    assert (tmp_path / "A_original" / "interaction" / "checkpoint_00000.npz").exists()
    assert (tmp_path / "A_original" / "matched_control" / "checkpoint_00000.npz").exists()
