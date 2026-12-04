import json

import numpy as np

from solver.core.euler import IdealGas, primitive_to_conservative
from solver.experiments import mach3_cylinder_causal as cylinder


def _summary(*, width: float, stability: float, status: str = "COMPLETED") -> dict[str, object]:
    return {
        "status": status,
        "final_centerline_width": width,
        "final_frontal_mean_width": width,
        "final_front_hf_rms": stability,
        "final_symmetry_error": stability,
        "final_front_high_mode_energy": stability,
        "final_max_abs_tangential_velocity": stability,
        "final_transverse_kinetic_energy": stability,
    }


def test_protocol_resolves_published_stretch_and_declares_one_frozen_flux_path():
    protocol = cylinder.frozen_protocol()

    assert protocol["mesh"]["stretch"] == 3.0
    assert protocol["mesh"]["indexing"] == "(radial, circumferential)"
    assert protocol["flux"]["implementation"] == "solver.fluxes.proposed_cross_mode.proposed_cross_mode_flux_with_diagnostics"
    assert protocol["historical_reference"]["status"] == "NOT_FOUND_READ_ONLY"
    assert protocol["historical_reference"]["stretch_evidence"]["published_source"] == 3.0


def test_variant_flux_wrapper_injects_coefficients_into_single_frozen_code_path(monkeypatch):
    calls: list[tuple[float, float]] = []

    def fake_flux(left, right, normal, gas, *, q_aa, q_at):
        calls.append((q_aa, q_at))
        return np.zeros(4), {"m": 1.0, "chi_a": 2.0, "j": (0.0, 0.0, 3.0, 0.0)}

    monkeypatch.setattr(cylinder, "proposed_cross_mode_flux_with_diagnostics", fake_flux)
    flux, audit = cylinder.variant_flux(3.96, 0.0)
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.0, 0.0, 0.0, 1.0]), gas)

    flux(state, state, np.array([1.0, 0.0]), gas)

    assert calls == [(3.96, 0.0)]
    assert audit["m_max"] == 1.0
    assert audit["cross_mode_opportunity_max"] == 18.0


def test_ab_decision_enforces_sharp_only_stop_and_conditional_qat_gate():
    original = _summary(width=0.20, stability=1.0)

    sharp_only = cylinder.assess_ab(original, _summary(width=0.15, stability=1.0))
    separation = cylinder.assess_ab(original, _summary(width=0.15, stability=1.30))
    no_sharpening = cylinder.assess_ab(original, _summary(width=0.20, stability=1.30))
    failure = cylinder.assess_ab(original, _summary(width=0.15, stability=1.30, status="FAILED_NONPHYSICAL"))

    assert sharp_only["classification"] == "CYLINDER_QAA_SHARPENING_ONLY"
    assert sharp_only["q_at_scan_permitted"] is False
    assert separation["classification"] == "CYLINDER_QAA_SHARPNESS_STABILITY_SEPARATION = PASS"
    assert separation["q_at_scan_permitted"] is True
    assert no_sharpening["classification"] == "CYLINDER_QAA_SHARPENING_NOT_REPRODUCED"
    assert failure["classification"] == "CYLINDER_PROTOCOL_FAILURE"


def test_causal_driver_reuses_stage0_as_a_and_never_schedules_qat_for_sharp_only(tmp_path):
    calls: list[tuple[str, float, float]] = []

    def fake_runner(name: str, q_aa: float, q_at: float, output: object) -> dict[str, object]:
        calls.append((name, q_aa, q_at))
        row = _summary(width=0.20 if name == "A_original" else 0.15, stability=1.0)
        row.update({"variant": name, "case_directory": str(tmp_path / name), "state": np.zeros((1, 1, 4))})
        return row

    manifest = cylinder.run_causal_experiment(tmp_path, runner=fake_runner)

    assert calls == [("A_original", 13.2, 0.0), ("B_reduced_qaa", 3.96, 0.0)]
    assert manifest["causal_decision"]["classification"] == "CYLINDER_QAA_SHARPENING_ONLY"
    assert manifest["stage2"]["executed"] is False
    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / "result_table.json").is_file()
    assert (tmp_path / "scientific_summary.md").is_file()


def test_causal_driver_stops_before_qat_when_pre_run_activation_gate_is_false(tmp_path):
    calls: list[tuple[str, float, float]] = []

    def fake_runner(name: str, q_aa: float, q_at: float, output: object) -> dict[str, object]:
        calls.append((name, q_aa, q_at))
        row = _summary(width=0.20 if name == "A_original" else 0.15, stability=1.0 if name == "A_original" else 1.30)
        row.update({"variant": name, "case_directory": str(tmp_path / name), "state": np.zeros((1, 1, 4))})
        return row

    manifest = cylinder.run_causal_experiment(tmp_path, runner=fake_runner, activation_check=lambda row: {"passed": False})

    assert calls == [("A_original", 13.2, 0.0), ("B_reduced_qaa", 3.96, 0.0)]
    assert manifest["causal_decision"]["q_at_scan_permitted"] is True
    assert manifest["stage2"]["executed"] is False
    assert manifest["stage2"]["reason"] == "q_at channel activation gate failed"
    assert manifest["stage2"]["activation_gate"] == {"passed": False}


def test_postprocessor_writes_csv_summary_and_required_ab_plot_set(tmp_path):
    rows = []
    for index, name in enumerate(("A_original", "B_reduced_qaa")):
        directory = tmp_path / name
        directory.mkdir()
        pressure = np.full((2, 8), 1.0 + index)
        np.savez(
            directory / "checkpoint_step_00001.npz",
            state=np.zeros((2, 8, 4)), pressure=pressure, density=pressure,
            centerline_radius=np.array([0.6, 1.0]), centerline_pressure=np.array([2.0, 1.0]),
            surface_cp=np.zeros(8), surface_angle=np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False),
            front_ray_angles=np.linspace(np.pi - 0.1, np.pi + 0.1, 8), front_radii=np.ones(8), front_high_pass=np.zeros(8),
        )
        row = _summary(width=0.2 - 0.05 * index, stability=1.0)
        row.update({"variant": name, "case_directory": str(directory), "q_aa": 13.2 - 9.24 * index, "q_at": 0.0})
        rows.append(row)

    artifacts = cylinder.write_artifacts(tmp_path, rows, {"classification": "CYLINDER_QAA_SHARPENING_ONLY"})

    assert (tmp_path / "result_table.csv").is_file()
    assert (tmp_path / "scientific_summary.md").is_file()
    assert {"pressure_density_comparison.png", "bow_shock_width_comparison.png", "width_vs_front_rms.png"} <= set(artifacts["plots"])

    (tmp_path / "manifest.json").write_text(json.dumps({"rows": rows, "causal_decision": {"classification": "CYLINDER_QAA_SHARPENING_ONLY"}}), encoding="utf-8")
    updated = cylinder.postprocess_existing_experiment(tmp_path)

    assert updated["artifacts"]["csv"] == "result_table.csv"
