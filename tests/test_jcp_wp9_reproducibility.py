"""Standalone mathematical invariant & CSV headline-metric verification tests for the JCP reproducibility package."""

from __future__ import annotations

import csv
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WP3A_OUT = REPO_ROOT / "experiments" / "jcp_revision_v2" / "wp3_multidim_robustness" / "wp3a_quirk" / "outputs"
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


def test_wp9_csv_datasets_present_and_headline_metrics() -> None:
    """Verify committed WP9 CSV datasets exist, are non-empty, and match headline metrics in Main Tables 1–8 and SM Tables S19–S24d."""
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
        WP9_OUT / "dim5_shuosher_sensitivity" / "part5a_shuosher.csv",
        WP9_OUT / "dim5_shuosher_sensitivity" / "part5b_alpha_sg_sensitivity.csv",
        WP9_OUT / "dim5_shuosher_sensitivity" / "part5c_tecno2sg_qaa2_timing.csv",
        WP9_OUT / "dim5_shuosher_sensitivity" / "part5d_bg_kernel_sensitivity.csv",
    ]
    for path in expected_files:
        assert path.exists(), f"Missing committed CSV: {path}"
        rows = _read_csv(path)
        assert len(rows) > 0, f"Empty CSV: {path}"

    # Verify key headline metrics against Tables 1–8 and SM Tables S19–S24d
    # Table 1 / SM Table S19a: smooth-vortex leakage ratios & zero negative-entropy faces
    p1a_rows = {r["scheme"]: r for r in _read_csv(WP9_OUT / "dim1_external_baselines" / "part1a_mcs6_and_vortex.csv")}
    assert float(p1a_rows["HLLC-TAV"]["vortex_leak_vs_ESAc"]) == pytest.approx(43.52, abs=0.02)
    assert float(p1a_rows["HLLC-TAV-S3"]["vortex_leak_vs_ESAc"]) == pytest.approx(98.47, abs=0.02)
    assert float(p1a_rows["TAV-LinP"]["vortex_leak_vs_ESAc"]) == pytest.approx(11.70, abs=0.02)  # TAV-Pr
    assert float(p1a_rows["TAV-Ac"]["vortex_leak_vs_ESAc"]) == pytest.approx(1.05, abs=0.01)
    for scheme in ("ES-Ac", "TAV-Ac"):
        assert float(p1a_rows[scheme]["mcs6_neg_faces_pct"]) == 0.0
        assert float(p1a_rows[scheme]["vortex_neg_faces_pct"]) == 0.0

    # Table 3 / SM Table S19b: Quirk 800x20 zero-growth plateau vs external breakup
    p1b_rows = _read_csv(WP9_OUT / "dim1_external_baselines" / "part1b_quirk_baselines.csv")
    q800_tav_ac = next(r for r in p1b_rows if r["grid"] == "800x20" and r["scheme"] == "TAV-Ac")
    q800_hllc_tav = next(r for r in p1b_rows if r["grid"] == "800x20" and r["scheme"] == "HLLC-TAV")
    assert float(q800_tav_ac["delta_y_rho"]) == pytest.approx(1.02e-3, rel=1e-2)
    assert float(q800_tav_ac["neg_faces_pct"]) == 0.0
    assert float(q800_hllc_tav["delta_y_rho"]) > 3.0

    wp3a_rows = _read_csv(WP3A_OUT / "wp3a_quirk1994_summary.csv")
    q800_es_ac = next(r for r in wp3a_rows if r["grid"] == "800x20" and r["label"] == "D_u")
    q800_es_roe = next(r for r in wp3a_rows if r["grid"] == "800x20" and r["label"] == "ES_Roe_M6")
    assert float(q800_es_ac["y_span_rho"]) == pytest.approx(1.02e-3, rel=1e-2)
    assert float(q800_es_roe["y_span_rho"]) > 5.0

    # Table 6 / SM Table S20: McNally 2D Kelvin–Helmholtz (256^2)
    kh_rows = _read_csv(WP9_OUT / "dim2_shear_kh" / "part2b_kelvin_helmholtz.csv")
    kh256_sg = next(r for r in kh_rows if r["grid"] == "256x256" and r["scheme"] == "TeCNO-2-SG")
    kh256_htav = next(r for r in kh_rows if r["grid"] == "256x256" and r["scheme"] == "HLLC-TAV")
    assert float(kh256_sg["enstrophy"]) == pytest.approx(12.12, abs=0.02)
    assert float(kh256_sg["KE_retention_pct"]) == pytest.approx(98.91, abs=0.02)
    assert float(kh256_sg["E_at_share_pct"]) == pytest.approx(0.0058, abs=2e-4)
    assert float(kh256_sg["neg_faces_pct"]) == 0.0
    assert float(kh256_htav["E_at_share_pct"]) == pytest.approx(1.014, abs=2e-3)

    # Table 7 / SM Table S21: 2D unstructured Delaunay cylinder (13,760 tris)
    p3a_rows = {r["scheme"]: r for r in _read_csv(WP9_OUT / "dim3_unstructured_3d" / "part3a_unstructured_cylinder_m6.csv")}
    assert float(p3a_rows["ES-Ac(3x)"]["Omega_bow_pct"]) == pytest.approx(99.30, abs=0.02)
    assert float(p3a_rows["ES-Ac(3x)"]["Omega_post_pct"]) == pytest.approx(0.70, abs=0.02)
    assert float(p3a_rows["ES-Ac(3x)"]["neg_faces_pct"]) == 0.0
    assert float(p3a_rows["HLLC-TAV"]["Omega_post_pct"]) == pytest.approx(5.57, abs=0.02)

    # Table 7: 3D exact-GCL Quirk duct (200x12x12)
    p3b_rows = _read_csv(WP9_OUT / "dim3_unstructured_3d" / "part3b_quirk_3d.csv")
    q3d_es_1e3 = next(r for r in p3b_rows if r["scheme"] == "ES-Ac" and float(r["delta"]) == pytest.approx(1e-3))
    q3d_es_1e6 = next(r for r in p3b_rows if r["scheme"] == "ES-Ac" and float(r["delta"]) == pytest.approx(1e-6))
    q3d_es_roe = next(r for r in p3b_rows if r["scheme"] == "Matrix ES-Roe" and float(r["delta"]) == pytest.approx(1e-3))
    assert float(q3d_es_1e3["delta_yz_rho"]) == pytest.approx(4.37e-4, rel=1e-2)
    assert float(q3d_es_1e6["delta_yz_rho"]) == pytest.approx(4.37e-7, rel=1e-2)
    assert float(q3d_es_1e3["gcl_err"]) == 0.0
    assert float(q3d_es_roe["delta_yz_rho"]) > 5.0

    # Table 4 / SM Table S22a: TeCNO-2-SG 960x240 DMR
    dmr_rows = _read_csv(WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4a_tecno2sg_dmr.csv")
    row_960 = [r for r in dmr_rows if r["grid"] == "960x240" and r["scheme"] == "TeCNO-2-SG(Du3x)"]
    assert len(row_960) == 1
    assert row_960[0]["status"] == "COMPLETED"
    assert float(row_960[0]["rho_min"]) == pytest.approx(1.2877, abs=1e-3)
    assert float(row_960[0]["shock_pct"]) == pytest.approx(99.77, abs=0.02)

    # Sec. 5.5 / SM Table S22b: Mach-5.09 90-degree shock diffraction corner positivity
    diff_rows = {r["scheme"]: r for r in _read_csv(WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4b_shock_diffraction.csv")}
    assert diff_rows["ES-Ac"]["status"] == "COMPLETED"
    assert float(diff_rows["ES-Ac"]["p_min"]) == pytest.approx(0.2822, abs=1e-3)
    assert float(diff_rows["ES-Ac"]["neg_faces_pct"]) == 0.0
    assert diff_rows["TeCNO-2-SG"]["status"] == "COMPLETED"
    assert float(diff_rows["TeCNO-2-SG"]["p_min"]) == pytest.approx(0.2531, abs=1e-3)
    assert float(diff_rows["TeCNO-2-SG"]["neg_faces_pct"]) == 0.0

    # Sec. 2.7 & 5.5 / SM Table S23: Relaxation RRK3 exact fully discrete entropy balance
    rrk_rows = [r for r in _read_csv(WP9_OUT / "dim4_tecno2sg_diff_rrk_spec" / "part4c_relaxation_rk3.csv") if r["integrator"] == "RRK3"]
    assert {r["case"] for r in rrk_rows} >= {"Vortex_64x64", "MCS6_128x32"}
    for row in rrk_rows:
        assert abs(float(row["R_total"])) < 1e-11
        assert abs(float(row["rel_R"])) < 1e-11

    # Table 8: Single-core production timings coverage
    timing_rows = _read_csv(WP9_OUT / "dim1_external_baselines" / "part1e_timings.csv")
    schemes = {r["scheme"] for r in timing_rows}
    assert {"HLLEMCC", "HLLC", "HLLC-TAV", "SLAU2", "AUSM+-up", "ES-Ac", "ES-Ac(qaa2)", "TeCNO-2", "TeCNO-2-SG"} <= schemes

    # SM Table S24a: 1D Shu–Osher shock–entropy wave interaction
    shu_rows = _read_csv(WP9_OUT / "dim5_shuosher_sensitivity" / "part5a_shuosher.csv")
    sg_shu = next(r for r in shu_rows if r["scheme"] == "TeCNO-2-SG(minmod)")
    assert float(sg_shu["wave_amp_retention"]) > 0.75
    assert float(sg_shu["theta_shock_max"]) > 0.80
    assert float(sg_shu["theta_wave_mean"]) < 0.01
    assert float(sg_shu["max_pi_at"]) == 0.0
    assert int(sg_shu["neg_faces"]) == 0

    # SM Table S24b: alpha_SG in [5, 100] broad plateau on MCS-6
    alpha_rows = _read_csv(WP9_OUT / "dim5_shuosher_sensitivity" / "part5b_alpha_sg_sensitivity.csv")
    plateau_rows = [
        r for r in alpha_rows
        if float(r["q_aa"]) == pytest.approx(3.96) and 5.0 <= float(r["alpha_sg"]) <= 100.0
    ]
    assert len(plateau_rows) == 5
    for row in plateau_rows:
        assert 3.0 <= float(row["Ws_cells"]) <= 3.3
        assert int(row["neg_faces"]) == 0

    # SM Table S24c: TeCNO-2-SG (q_aa = 2.0) Pareto CFL expansion
    qaa2_rows = _read_csv(WP9_OUT / "dim5_shuosher_sensitivity" / "part5c_tecno2sg_qaa2_timing.csv")
    sg_qaa2 = next(r for r in qaa2_rows if r["scheme"] == "TeCNO-2-SG(qaa2)")
    assert float(sg_qaa2["max_zero_rej_cfl"]) == pytest.approx(0.45, abs=1e-6)
    assert int(sg_qaa2["mcs6_steps"]) == 197

    # SM Table S24d: Background-kernel (beta_a, C_tc) one-factor sensitivity & (0.55, 0.20) anchor integrity
    bg_rows = _read_csv(WP9_OUT / "dim5_shuosher_sensitivity" / "part5d_bg_kernel_sensitivity.csv")
    expected_pairs = {(0.55, 0.10), (0.55, 0.20), (0.55, 0.40), (0.40, 0.20), (0.70, 0.20)}
    assert len(bg_rows) == 25
    for row in bg_rows:
        assert row["status"] == "COMPLETED"
        assert int(row["neg_faces"]) == 0

    bg_quirk = [r for r in bg_rows if r["benchmark"] == "quirk_400x20_dy1e-3"]
    assert {(float(r["beta_a"]), float(r["c_tc"])) for r in bg_quirk} == expected_pairs
    for row in bg_quirk:
        assert float(row["gcl_error"]) == 0.0
        assert float(row["delta_y_rho"]) < 2.0e-3
        assert float(row["Lambda_s_pct"]) > 99.99

    # Anchor (0.55, 0.20) matches published Quirk 400x20 and isolated slip-line tables to machine precision
    quirk_anchor = next(r for r in bg_quirk if r["is_default"] == "True")
    q400_ref = next(
        r for r in wp3a_rows
        if r["grid"] == "400x20" and float(r["delta_y"]) == pytest.approx(1e-3) and r["label"] == "D_u"
    )
    assert int(quirk_anchor["steps"]) == int(q400_ref["steps"])
    assert float(quirk_anchor["delta_y_rho"]) == pytest.approx(float(q400_ref["y_span_rho"]), rel=1e-11)
    assert float(quirk_anchor["Ws_cells"]) == pytest.approx(float(q400_ref["shock_width_10_90_cells"]), rel=1e-12)
    assert float(quirk_anchor["E_tot"]) == pytest.approx(float(q400_ref["E_total"]), rel=1e-12)

    slip_ref_rows = _read_csv(WP9_OUT / "dim2_shear_kh" / "part2a_isolated_slip_contact.csv")
    for mach in (3.0, 6.0):
        for scheme in ("ES-Ac", "TeCNO-2-SG"):
            sub = [
                r for r in bg_rows
                if r["benchmark"] == "isolated_slip_8x64"
                and float(r["mach"]) == pytest.approx(mach)
                and r["scheme"] == scheme
            ]
            assert {(float(r["beta_a"]), float(r["c_tc"])) for r in sub} == expected_pairs
            anchor = next(r for r in sub if r["is_default"] == "True")
            ref = next(r for r in slip_ref_rows if float(r["mach"]) == pytest.approx(mach) and r["scheme"] == scheme)
            assert float(anchor["W_u_cells"]) == pytest.approx(float(ref["width_u_cells"]), rel=1e-12)
            assert float(anchor["W_rho_cells"]) == pytest.approx(float(ref["width_rho_cells"]), rel=1e-12)
            assert float(anchor["L1_rho"]) == pytest.approx(float(ref["L1_rho"]), rel=1e-12)
            assert float(anchor["L1_u_norm"]) == pytest.approx(float(ref["L1_u_rel"]), rel=1e-12)
