"""Standalone mathematical & data-integrity verification tests for the JCP reproducibility package."""

from __future__ import annotations

import csv
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WP9_OUT = REPO_ROOT / "experiments" / "jcp_revision_v2" / "wp9_jcp_strengthening" / "outputs"


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_wp9_kernels_machine_precision_invariants() -> None:
    """Verify 2D/3D congruence PSD, rotational invariance, TeCNO-2-SG, and external baselines."""
    from experiments.jcp_revision_v2.wp9_jcp_strengthening.wp9_kernels import verify_wp9_kernels

    metrics = verify_wp9_kernels()
    assert metrics["hllc_vs_ref"] < 1e-13
    assert metrics["ausm_plus_up_vs_ref"] < 1e-13
    assert metrics["tecno2_sg0_vs_ref"] < 1e-14
    assert metrics["tecno2_sg_min_pi"] >= 0.0
    assert metrics["slau2_slip_err"] < 1e-13
    assert metrics["hllc_tav_slip_err"] < 1e-13
    assert metrics["3d_rot_invariance_flux"] < 1e-13
    assert metrics["3d_rot_invariance_pi_at"] < 1e-13
    assert metrics["3d_min_pi"] >= 0.0
    assert metrics["3d_closed_form_at"] < 1e-13
    assert metrics["3d_to_2d_reduction"] < 1e-12


def test_wp9_csv_datasets_present_and_complete() -> None:
    """Verify all committed WP9 quantitative CSV tables exist and match manuscript headline metrics."""
    expected_files = [
        WP9_OUT / "dim1_external_baselines" / "part1a_mcs6_and_vortex.csv",
        WP9_OUT / "dim1_external_baselines" / "part1b_quirk_baselines.csv",
        WP9_OUT / "dim1_external_baselines" / "part1c_dmr_baselines.csv",
        WP9_OUT / "dim1_external_baselines" / "part1d_cylinder_baselines.csv",
        WP9_OUT / "dim1_external_baselines" / "part1e_timings.csv",
        WP9_OUT / "dim2_shear_kh" / "part2a_isolated_slip_contact.csv",
        WP9_OUT / "dim2_shear_kh" / "part2b_kelvin_helmholtz.csv",
        WP9_OUT / "dim3_unstructured_3d" / "part3a_unstructured_cylinder_m6.csv",
        WP9_OUT / "dim3_unstructured_3d" / "part3b_quirk_3d.csv",
        WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4a_tecno2sg_vortex.csv",
        WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4a_tecno2sg_mcs6.csv",
        WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4a_tecno2sg_dmr.csv",
        WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4a_tecno2sg_curvilinear.csv",
        WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4b_shock_diffraction.csv",
        WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4c_relaxation_rk3.csv",
        WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4d_nonnormal_spectra_ext.csv",
    ]
    for path in expected_files:
        assert path.exists(), f"Missing committed CSV: {path}"
        rows = _read_csv(path)
        assert len(rows) > 0, f"Empty CSV: {path}"

    # Spot-check key headline entries against manuscript Tables 5, 7, 10
    dmr_rows = _read_csv(WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4a_tecno2sg_dmr.csv")
    row_960 = [r for r in dmr_rows if r["grid"] == "960x240" and r["scheme"] == "TeCNO-2-SG(Du3x)"]
    assert len(row_960) == 1
    assert row_960[0]["status"] == "COMPLETED"
    assert float(row_960[0]["rho_min"]) == pytest.approx(1.2877, abs=1e-3)
    assert float(row_960[0]["shock_pct"]) == pytest.approx(99.77, abs=0.02)

    timing_rows = _read_csv(WP9_OUT / "dim1_external_baselines" / "part1e_timings.csv")
    schemes = {r["scheme"] for r in timing_rows}
    assert {"HLLEMCC", "HLLC", "HLLC-TAV", "SLAU2", "AUSM+-up", "ES-Ac", "ES-Ac(qaa2)", "TeCNO-2", "TeCNO-2-SG"} <= schemes
