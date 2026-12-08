# Reproducibility Guide (`REPRODUCE.md`)

All commands below assume you are in the repository root (`entropy-stable-pathways-jcp/`) with `PYTHONPATH` set to the repository root:

- **Linux / macOS (`bash`)**: `export PYTHONPATH="$(pwd)"`
- **Windows (`pwsh`)**: `$env:PYTHONPATH = (Get-Location).Path`

All scripts use single-precision-free double precision (`float64`) and Numba JIT-compiled kernels (first run incurs a one-time ~3–5 s Numba compilation warm-up).

---

## 0. Fast Verification Suite (< 15 seconds)

```bash
pytest tests/test_jcp_wp9_reproducibility.py -v
```

To run the broader core solver unit tests:

```bash
pytest solver/tests -q
```

---

## 1. WP9 JCP Strengthening Suites (Tables 1–8 & Figs. 8–11)

### Dimension 1 — Modern External Baselines (`HLLC`, `HLLC-TAV` S2/S3, `SLAU2`, `AUSM+-up`, `TAV-Ac`, `M=10` `HF8`, Single-Core Timings)

```bash
# Uncontended single-core production timings only (~25 seconds; generates part1e_timings.csv)
python experiments/jcp_revision_v2/wp9_jcp_strengthening/run_dim1_external_baselines.py --only-timings

# Full Dimension 1 suite (MCS-6, smooth vortex, Quirk 400x20 & 800x20, DMR 480x120 & 960x240,
# 23 O-grid cylinder runs with Grad-Centroid HF8, and timings)
python experiments/jcp_revision_v2/wp9_jcp_strengthening/run_dim1_external_baselines.py
```

### Dimension 2 — Isolated Slip Line (`M_s = 0.5, 3, 6`) & McNally (2012) 2D Kelvin–Helmholtz (`128^2`, `256^2`)

```bash
python experiments/jcp_revision_v2/wp9_jcp_strengthening/run_dim2_shear_and_kh.py
```

### Dimension 3 — 2D Unstructured Delaunay Triangular Mesh (`13,760` tris) & 3D Exact-GCL Hexahedral Quirk (`200x12x12`)

```bash
python experiments/jcp_revision_v2/wp9_jcp_strengthening/run_dim3_unstructured_and_3d.py
```

### Dimension 4 — Shock-Gated `TeCNO-2-SG`, Mach-5.09 `90 deg` Shock Diffraction, Relaxation `RRK3`, and Extended Non-Normal Spectra

```bash
python experiments/jcp_revision_v2/wp9_jcp_strengthening/run_dim4_tecno2sg_diffraction_rrk_spectra.py
```

### Dimension 5 — 1D Shu–Osher Shock–Entropy Wave, `alpha_SG` Sensitivity Sweep, `TeCNO-2-SG (q_aa = 2.0)` Timings, and Background-Kernel `(beta_a, C_tc)` Sensitivity

```bash
# Full Dimension 5a–5c suite (~2 minutes)
python experiments/jcp_revision_v2/wp9_jcp_strengthening/run_dim5_shuosher_and_sensitivity.py

# Single-core co-timed TeCNO-2-SG (q_aa = 2.0) timing check only (~15 seconds)
python experiments/jcp_revision_v2/wp9_jcp_strengthening/run_dim5_shuosher_and_sensitivity.py --only-5c

# Dimension 5d: Background-kernel (beta_a, C_tc) one-factor sensitivity (~2.5 minutes; generates part5d_bg_kernel_sensitivity.csv, SM Table S24d)
python experiments/jcp_revision_v2/wp9_jcp_strengthening/run_dim5_bg_kernel_sensitivity.py
```

> **Runtime note:** The `960x240` second-order `TeCNO-2-SG(Du3x)` DMR run in Dimension 4 takes ~100 minutes on a single core (`9,177` steps to `t_f = 0.2`); its quantitative results are already committed in `experiments/jcp_revision_v2/wp9_jcp_strengthening/outputs/dim4_tecno2sg_diff_rrk_spec/part4a_tecno2sg_dmr.csv`.

### Unified Single-Core Co-Timed 18-Scheme Benchmark & `TeCNO-2-SG` Vector $L_2$ Convergence

```bash
python experiments/jcp_revision_v2/wp9_jcp_strengthening/run_unified_timings_jcp.py
```

### Regenerate WP9 & Unified JCP Publication Figures

After generating `.npz` snapshots via Dimensions 1–4 above:

```bash
python experiments/jcp_revision_v2/wp9_jcp_strengthening/plot_wp9_figures.py --fig all
python experiments/jcp_revision_v2/wp8_v6_review_revision/plot_fig9_v6_cylinder.py
python experiments/jcp_revision_v2/wp9_jcp_strengthening/plot_fig10_unified.py
```

---

## 2. Core Work Packages WP2–WP5, WP7–WP8 (Main Figs. 1–7, 11 & Tables 1–5, 8)

```bash
# WP2: Matched-budget MCS-6 & smooth-vortex identifiability (Sec. 3.2, Table 1)
python experiments/jcp_revision_v2/wp2_matched_total_budget/run_wp2_matched_budget.py
python experiments/jcp_revision_v2/wp2_matched_total_budget/run_wp2_add_tav_ac.py

# WP3: Quirk duct, M=10/20 corrugated shocks & DMR, body-fitted O-grid cylinder (Sec. 5.1–5.3)
python experiments/jcp_revision_v2/wp3_multidim_robustness/wp3a_quirk/run_wp3a_quirk.py
python experiments/jcp_revision_v2/wp3_multidim_robustness/wp3b_high_mach_dmr/run_wp3b_high_mach_and_dmr.py
python experiments/jcp_revision_v2/wp3_multidim_robustness/wp3c_curved_cylinder/run_wp3c_curved_cylinder.py

# WP4: MUSCL-MC entropy defect & simultaneous congruence diagonalization TeCNO-2 (Sec. 3.3, Table 2)
python experiments/jcp_revision_v2/wp4_muscl_es_boundary/run_wp4_muscl_and_tecno2.py

# WP5: Non-normal Fourier–Jacobian linearized shock dynamics & directional ablations (Sec. 4)
python experiments/jcp_revision_v2/wp5_fourier_dynamics/run_wp5_nonnormal_and_growth.py
python experiments/jcp_revision_v2/wp5_fourier_dynamics/run_wp5_directional_ablation.py

# WP7: Five-decade O(eps^2)/O(eps^4) scaling & primary single-core cost (Sec. 4.4, 5.7)
python experiments/jcp_revision_v2/wp7_advisor_revision/run_wp7_directional_asymptotic_scaling.py
python experiments/jcp_revision_v2/wp7_advisor_revision/run_wp7_computational_cost.py

# WP8: q_aa Pareto frontier, Galilean reference-frame test, and M=20 Grad-Centroid forensics (Sec. 5.2, 5.7)
python experiments/jcp_revision_v2/wp8_v6_review_revision/run_wp8_3_efficiency_qaa_and_frame.py
python experiments/jcp_revision_v2/wp8_v6_review_revision/run_wp8_2_m20_front_extraction.py
```

---

## 3. Committed Quantitative Data Inventory

All CSV/JSON files backing the manuscript tables and Supplementary Material Tables S0–S24d are archived directly under `experiments/jcp_revision_v2/*/outputs/`, including:

- `wp9_jcp_strengthening/outputs/dim1_external_baselines/part1{a,b,c,d,e}_*.csv`
- `wp9_jcp_strengthening/outputs/dim2_shear_kh/part2{a,b}_*.csv`
- `wp9_jcp_strengthening/outputs/dim3_unstructured_3d/part3{a,b}_*.csv`
- `wp9_jcp_strengthening/outputs/dim4_tecno2sg_diff_rrk_spec/part4{a,b,c,d}_*.csv`
- `wp9_jcp_strengthening/outputs/dim5_shuosher_sensitivity/part5{a,b,c,d}_*.csv`
- `wp9_jcp_strengthening/outputs/unified_single_core_timings.{csv,json}`, `wp9_jcp_strengthening/outputs/part4a_tecno2sg_vortex_vector_l2.csv`
- `wp8_v6_review_revision/outputs/*.csv`
- `wp7_advisor_revision/outputs/*.csv`
- `wp2_matched_total_budget/outputs/*.csv`, `wp3_multidim_robustness/*/outputs/*.csv`, `wp4_muscl_es_boundary/outputs/*.csv`, `wp5_fourier_dynamics/outputs/*.csv`
