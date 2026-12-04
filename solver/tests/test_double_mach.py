"""Protocol tests for the completed historical Mach-3 DMR benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from solver.cases import double_mach as dmr
from solver.core.euler import conservative_to_primitive
from solver.diagnostics import double_mach as diagnostics
from solver.experiments import historical_mach3_dmr as experiment


def test_completed_mach3_rankine_hugoniot_state_is_consistent_in_shock_frame():
    setup = dmr.initial_setup()
    normal = np.array([np.sqrt(3.0) / 2.0, -0.5])
    upstream_normal_velocity = float(np.dot(setup.pre[1:3], normal))
    downstream_normal_velocity = float(np.dot(setup.post[1:3], normal))

    assert setup.pre == pytest.approx((1.4, 0.0, 0.0, 1.0))
    assert setup.post == pytest.approx((5.4, 10.0 * np.sqrt(3.0) / 9.0, -10.0 / 9.0, 31.0 / 3.0))
    assert setup.post[0] / setup.pre[0] == pytest.approx(27.0 / 7.0)
    assert setup.post[3] / setup.pre[3] == pytest.approx(31.0 / 3.0)
    assert downstream_normal_velocity == pytest.approx(20.0 / 9.0)
    assert setup.pre[0] * (upstream_normal_velocity - 3.0) == pytest.approx(
        setup.post[0] * (downstream_normal_velocity - 3.0)
    )


def test_mach3_moving_shock_geometry_uses_speed_three_not_canonical_mach10_speed():
    y = np.array([0.0, 1.0])

    assert dmr.shock_position(y, 0.0) == pytest.approx(1.0 / 6.0 + y / np.sqrt(3.0))
    assert dmr.shock_position(y, 0.2) == pytest.approx(1.0 / 6.0 + (y + 1.2) / np.sqrt(3.0))


def test_initial_partition_and_time_dependent_top_boundary_follow_completed_shock_line():
    setup = dmr.initial_setup()
    primitive = conservative_to_primitive(setup.state, setup.gas)
    x = setup.mesh.xlim[0] + (np.arange(setup.mesh.nx) + 0.5) * setup.mesh.dx
    y = setup.mesh.ylim[0] + (np.arange(setup.mesh.ny) + 0.5) * setup.mesh.dy

    initial_post = primitive[0, x < dmr.shock_position(y[0], 0.0)]
    initial_pre = primitive[-1, x > dmr.shock_position(y[-1], 0.0)]
    np.testing.assert_allclose(initial_post, np.broadcast_to(setup.post, initial_post.shape))
    np.testing.assert_allclose(initial_pre, np.broadcast_to(setup.pre, initial_pre.shape))

    ghosted = dmr.dmr_ghost_cells(setup.state, setup, time=0.2)
    top = conservative_to_primitive(ghosted[-1, 1:-1], setup.gas)
    top_shock = dmr.shock_position(setup.mesh.ylim[1] + 0.5 * setup.mesh.dy, 0.2)
    top_post = top[x < top_shock]
    top_pre = top[x > top_shock]
    np.testing.assert_allclose(top_post, np.broadcast_to(setup.post, top_post.shape))
    np.testing.assert_allclose(top_pre, np.broadcast_to(setup.pre, top_pre.shape))


def test_lower_boundary_is_postshock_inflow_before_wall_start_and_reflecting_afterwards():
    setup = dmr.initial_setup(nx=24, ny=6)
    state = np.array(setup.state, copy=True)
    state[0, :, 2] = 2.0
    ghosted = dmr.dmr_ghost_cells(state, setup, time=0.0)
    bottom = conservative_to_primitive(ghosted[0, 1:-1], setup.gas)
    x = setup.mesh.xlim[0] + (np.arange(setup.mesh.nx) + 0.5) * setup.mesh.dx
    interior = conservative_to_primitive(state[0], setup.gas)

    inflow = bottom[x < 1.0 / 6.0]
    np.testing.assert_allclose(inflow, np.broadcast_to(setup.post, inflow.shape))
    np.testing.assert_allclose(bottom[x >= 1.0 / 6.0, 0], interior[x >= 1.0 / 6.0, 0])
    np.testing.assert_allclose(bottom[x >= 1.0 / 6.0, 1], interior[x >= 1.0 / 6.0, 1])
    np.testing.assert_allclose(bottom[x >= 1.0 / 6.0, 2], -interior[x >= 1.0 / 6.0, 2])


def test_only_the_three_frozen_causal_variants_can_be_launched():
    assert dmr.frozen_variants() == (
        ("A_original", 13.2, 0.0),
        ("B_reduced_qaa", 3.96, 0.0),
        ("D_reduced_qaa_low_qat", 3.96, 0.396),
    )
    with pytest.raises(ValueError, match="frozen"):
        dmr.validate_variant(3.96, 1.188)


def test_local_crossing_selection_anchors_one_shock_among_multiple_fronts():
    x = np.arange(13, dtype=float)
    profile = np.array([0.0, 0.0, 0.2, 0.6, 1.0, 0.7, 0.3, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0])

    result = diagnostics.select_local_crossings(x, profile, anchor_x=10.0, increasing=True, segment_id="incident")

    assert result["selected_p10"] == pytest.approx(8.333333333333334)
    assert result["selected_p50"] == pytest.approx(9.5)
    assert result["selected_p90"] == pytest.approx(10.666666666666666)
    assert result["width"] == pytest.approx(2.333333333333332)
    assert result["segment_id"] == "incident"
    assert len(result["candidate_p50"]) == 3


def test_contact_without_pressure_jump_is_not_accepted_as_a_shock_segment():
    x = np.arange(7, dtype=float)
    density_contact = np.array([0.0, 0.0, 0.2, 0.8, 1.0, 1.0, 1.0])
    pressure_flat = np.ones_like(density_contact)

    with pytest.raises(ValueError, match="pressure jump"):
        diagnostics.select_pressure_shock(x, pressure_flat, density_contact, anchor_x=3.0, segment_id="contact")


def test_front_hf_metric_removes_common_linear_geometry_before_reporting_cell_units():
    y = np.arange(8, dtype=float)
    front = 0.25 + 0.5 * y + np.array([0.0, 0.2, -0.2, 0.2, -0.2, 0.2, -0.2, 0.0])

    result = diagnostics.front_metrics(y, front, cell_size=0.1)

    assert result["fit_order"] == 1
    assert result["hf_rms_cells"] > 1.0
    assert len(result["residual"]) == y.size


def test_fixed_roi_mask_is_independent_of_variant_state():
    setup = dmr.initial_setup(nx=36, ny=9)
    region = (0.4, 0.9, 0.0, 0.2)

    mask_a = diagnostics.roi_mask(setup.mesh, region)
    mask_d = diagnostics.roi_mask(setup.mesh, region)

    assert mask_a.shape == setup.mesh.shape
    assert np.array_equal(mask_a, mask_d)
    assert int(mask_a.sum()) > 0


def test_completed_diagonal_shock_activates_cross_modal_channel_on_cartesian_faces():
    setup = dmr.initial_setup(nx=36, ny=9)

    result = diagnostics.activation_budget(setup.state, setup, q_aa=3.96, q_at=0.396)

    assert result["A_at_max"] > 0.0
    assert result["A_at_int"] > 0.0
    assert result["D_at"] > 0.0


def test_short_fixed_step_variant_records_common_checkpoints_without_state_rescue(tmp_path):
    row = dmr.run_variant("A_original", 13.2, 0.0, tmp_path, nx=36, ny=9, final_time=1.0e-2)

    assert row["status"] == "COMPLETED"
    assert row["dt"] == pytest.approx(row["initial_cfl_dt"])
    assert row["accepted_steps"] > 0
    assert (tmp_path / "A_original" / "checkpoint_00000.npz").exists()
    assert (tmp_path / "A_original" / f"checkpoint_{row['checkpoint_steps'][-1]:05d}.npz").exists()


def test_experiment_driver_launches_only_a_b_d_and_writes_completed_protocol_identity(tmp_path):
    calls: list[tuple[str, float, float]] = []

    def runner(name: str, q_aa: float, q_at: float, output: object, **_: object) -> dict[str, object]:
        calls.append((name, q_aa, q_at))
        return {"variant": name, "q_aa": q_aa, "q_at": q_at, "status": "COMPLETED", "rho_min": 1.0, "p_min": 1.0, "checkpoint_times": [0.0, 0.2], "case_directory": str(tmp_path / name)}

    manifest = experiment.run_experiment(tmp_path, runner=runner, analyze=lambda row: {"stage0_topology_passed": True, "A_at_max": 1.0, "A_at_int": 1.0, "D_at": 1.0, "D_aa": 1.0})

    assert calls == list(dmr.frozen_variants())
    assert manifest["protocol_identity"] == dmr.PROTOCOL_ID
    assert manifest["exact_historical_reproduction"] is False
    assert manifest["launched_variants"] == ["A_original", "B_reduced_qaa", "D_reduced_qaa_low_qat"]


def test_checkpoint_analysis_persists_crossings_front_slip_vorticity_and_activation_sources(tmp_path):
    row = dmr.run_variant("A_original", 13.2, 0.0, tmp_path, nx=36, ny=9, final_time=1.0e-2)

    metrics = experiment.analyze_variant(row)

    assert "MachStem_width" in metrics
    assert "front_hf_rms_cells" in metrics
    assert "vorticity_rms" in metrics
    assert "A_at_max" in metrics
    for filename in ("shock_crossing_candidates.json", "front_residual_source.json", "slip_line_diagnostic.json", "vorticity_spectrum_source.json", "activation_budget.json"):
        assert (tmp_path / "A_original" / filename).exists()


def test_restartable_chunk_driver_preserves_the_same_fixed_step_protocol(tmp_path):
    dmr.initialize_variant("A_original", 13.2, 0.0, tmp_path, nx=36, ny=9, final_time=1.0e-2)
    row = dmr.advance_variant_chunk("A_original", 13.2, 0.0, tmp_path, max_steps=1)

    assert row["dt"] == pytest.approx(row["initial_cfl_dt"])
    assert row["accepted_steps"] == 1
    while row["status"] == "RUNNING":
        row = dmr.advance_variant_chunk("A_original", 13.2, 0.0, tmp_path, max_steps=3)
    assert row["status"] == "COMPLETED"


def test_cross_modal_activation_gate_requires_a_nonzero_isolated_qat_residual_change(tmp_path):
    row = dmr.run_variant("B_reduced_qaa", 3.96, 0.0, tmp_path, nx=36, ny=9, final_time=1.0e-2)

    gate = experiment.cross_modal_activation_gate(row)

    assert gate["passed"] is True
    assert gate["A_at_max"] > 0.0
    assert gate["isolated_qat_rhs_change_max"] > 0.0


def test_finalize_existing_requires_exactly_the_frozen_completed_variants(tmp_path):
    for name, q_aa, q_at in dmr.frozen_variants():
        dmr.run_variant(name, q_aa, q_at, tmp_path, nx=36, ny=9, final_time=1.0e-2)

    manifest = experiment.finalize_existing(tmp_path)

    assert manifest["launched_variants"] == [item[0] for item in dmr.frozen_variants()]
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "result_table.csv").exists()
