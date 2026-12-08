# Identifiable Entropy-Stable Dissipation Pathways for Multidimensional Compressible Euler Equations

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

Official reproducibility repository for the manuscript:

> **Identifiable Entropy-Stable Dissipation Pathways for Multidimensional Compressible Euler Equations: Operator Construction, Non-Normal Dynamics, and Strong-Shock Validation**

This repository contains the frozen finite-volume Euler solver (`solver/`), all numerical experiment drivers and figure-generation scripts across Work Packages WP2–WP5 and WP7–WP9 (`experiments/jcp_revision_v2/`), the complete quantitative CSV/JSON tables reported in the manuscript and Supplementary Material, and automated verification tests (`tests/` and `solver/tests/`).

---

## Key Methodological Contributions Implemented

1. **Three-Channel Entropy-Metric Congruence Operator (`D_w = T \hat{D} T^T`)**:
   - Built atop the Chandrashekar entropy-conservative (EC) central flux for 2D/3D ideal-gas compressible Euler equations (`gamma = 1.4`).
   - Decouples a Mach-unbounded positive-semidefinite (PSD) background kernel (`B_u`) from an acoustically gated normal/tangential cross-mode pathway (`J(\delta_p, \delta_n; m)`) with facewise channel-wise entropy nonnegativity (`Pi_bg >= 0, Pi_aa >= 0, Pi_at >= 0`), exact 1D inactivity, quadratic near-1D activation, and `O(M^2)` thermodynamic congruence weighting.
2. **Simultaneous Congruence Diagonalization & Shock-Gated `TeCNO-2-SG`**:
   - Embeds all three channels into strictly semi-discrete entropy-stable `TeCNO-2` and shock-gated `TeCNO-2-SG` (`alpha_SG = 25`), preserving `O(h^2)` smooth-vortex convergence (`p_L1 = 2.04–2.05`) while collapsing stationary shock width by `63%–77%` (`MCS-6`) and `480x120` Mach-10 DMR Mach-stem kinking by `43.0%` vs. `3x` `TeCNO-2` (`69.4%` vs. `1x` `TeCNO-2`).
3. **3D Isotropic Tangent-Plane Extension & Exact Fully Discrete Relaxation `RRK3`**:
   - Basis-free 3D tangent-plane projection `P_perp` with exact in-plane rotational invariance (`1.04e-15`) and exact 2D embedding (`2.58e-14`), validated on a `200x12x12` 3D exact-GCL hexahedral Quirk duct and a `13,760`-triangle 2D unstructured Delaunay cylinder.
   - Relaxation SSP-RK3 (`RRK3`) enforces fully discrete entropy balance to `10^-14–10^-12` on both periodic and shocked flows.
4. **Non-Normal Fourier–Jacobian Dynamics & Comprehensive External Baselines**:
   - Exact linearized shock-profile operator (`1:4` and `1:1` grids, Pareto `q_aa = 2.0`, hypersonic `M = 10`), directional face ablations, and `O(eps^2)/O(eps^4)` scaling.
   - Direct same-codebase comparison against `Roe-HH`, `HLLE`, `HLLC`, original Beccantini (2024) `HLLC-TAV` (Vevek Sensors 2 & 3), `SLAU2`, `AUSM+-up`, `HLLEMCC`, `KEP-ES(Rus)`, `Matrix ES-Roe`, `TAV-Pr`, and `TAV-Ac`.

---

## Repository Structure

```text
entropy-stable-pathways-jcp/
├── solver/                                 # Core frozen 2D/3D Euler solver & fluxes
│   ├── core/                               # IdealGas thermodynamics, grids, SSP-RK3 integrators
│   ├── fluxes/                             # Chandrashekar EC, congruence PSD pathways, TeCNO-2, baselines
│   ├── cases/                              # Canonical initial/boundary condition builders
│   ├── diagnostics/                        # Facewise entropy channel observers & front metrics
│   ├── experiments/                        # Solver-level reusable drivers
│   └── tests/                              # Core solver unit & invariant test suite
├── experiments/jcp_revision_v2/            # Manuscript benchmark & figure suites + CSV/JSON tables
│   ├── wp2_matched_total_budget/           # Sec. 3.2: MCS-6 & smooth-vortex matched-budget identifiability
│   ├── wp3_multidim_robustness/            # Sec. 5.1–5.3: Quirk, M=10/20 shocks, DMR, O-grid cylinder
│   ├── wp4_muscl_es_boundary/              # Sec. 3.3: MUSCL-MC negative-entropy defect & TeCNO-2
│   ├── wp5_fourier_dynamics/               # Sec. 4: Linearized non-normal spectra & directional ablation
│   ├── wp7_advisor_revision/               # Sec. 4.4 & 5.7: O(eps^2)/O(eps^4) scaling & base timings
│   ├── wp8_v6_review_revision/             # Sec. 5.2 & 5.7: q_aa Pareto frontier, Galilean frame, Grad-Centroid
│   └── wp9_jcp_strengthening/              # Sec. 2.5–2.6, 4.3, 5.1–5.7: Modern baselines, shear/KH,
│                                           #   unstructured 2D tri, 3D Quirk, TeCNO-2-SG, diffraction, RRK3
├── tests/
│   └── test_jcp_wp9_reproducibility.py     # Fast standalone mathematical & CSV integrity test suite
├── REPRODUCE.md                            # Exact commands to regenerate every table & figure
├── pyproject.toml                          # Packaging metadata
├── requirements.txt                        # Python dependencies
├── CITATION.cff                            # Citation metadata
└── LICENSE                                 # MIT License
```

> **Note on binary snapshots:** Large `.npz` flow-field dumps (~51 MB) and unpublished manuscript PDF/TeX sources are excluded from Git to keep the repository lightweight (~4.2 MB). All quantitative `.csv` and `.json` result tables are committed directly under `experiments/jcp_revision_v2/*/outputs/`, and every `.npz` field file can be regenerated deterministically by running the scripts in [REPRODUCE.md](REPRODUCE.md).

---

## Quickstart & Verification

### 1. Environment Setup

Python 3.10+ with `numpy`, `scipy`, `matplotlib`, `numba`, `pyyaml`, and `pytest`:

```bash
git clone https://github.com/haoyue-ty/entropy-stable-pathways-jcp.git
cd entropy-stable-pathways-jcp
pip install -r requirements.txt
```

### 2. Run Fast Mathematical & Reproducibility Verification (~5–15 seconds)

```bash
# Linux / macOS
PYTHONPATH=. pytest tests/test_jcp_wp9_reproducibility.py -v

# Windows (PowerShell 7 / pwsh)
$env:PYTHONPATH = (Get-Location).Path
pytest tests/test_jcp_wp9_reproducibility.py -v
```

This verifies:
- Machine-precision equivalence of compiled `HLLC`, `AUSM+-up`, and `TeCNO-2-SG (alpha_SG = 0)` kernels against reference solvers;
- Strict positivity of 2D/3D congruence entropy production, 3D basis-free closed form (`<= 1e-13`), 3D in-plane rotational invariance (`<= 1e-14`), and exact 3D-to-2D reduction (`<= 1e-13`);
- Exact stationary slip-line preservation for `SLAU2` and `HLLC-TAV`;
- Presence and headline metric verification of the committed WP9 CSV datasets backing manuscript Tables 1–8 and Supplementary Material Tables S19–S24d.

---

## Manuscript Tables & Figures Mapping

| Manuscript Item | Benchmark / Analysis | Primary Script(s) | Committed Data (`outputs/`) |
|---|---|---|---|
| **Table 1, Figs. 2, 8(a)** | Matched-budget `MCS-6` & `64^2` smooth vortex (incl. `HLLC-TAV` S2/S3, `SLAU2`, `AUSM+-up`, `TAV-Ac`) | `wp2_matched_total_budget/run_wp2_matched_budget.py`, `wp9_jcp_strengthening/run_dim1_external_baselines.py` | `wp2_.../outputs/`, `wp9_.../outputs/dim1_external_baselines/part1a_mcs6_and_vortex.csv` |
| **Table 2, Figs. 3, 9(a)** | `MUSCL-MC` ES defect, `TeCNO-2`, shock-gated `TeCNO-2-SG` (`alpha_SG` sweep & 1D Shu–Osher) | `wp4_muscl_es_boundary/run_wp4_muscl_and_tecno2.py`, `wp9_jcp_strengthening/run_dim4_tecno2sg_diffraction_rrk_spectra.py`, `wp9_jcp_strengthening/run_dim5_shuosher_and_sensitivity.py` | `wp4_.../outputs/`, `wp9_.../outputs/dim4_.../part4a_*.csv`, `wp9_.../outputs/dim5_shuosher_sensitivity/part5{a,b}_*.csv` |
| **Sec. 4, Figs. 4–5, 9(d)** | Non-normal Fourier–Jacobian spectra (`1:4`, `1:1`, `q_aa=2.0`, `M=10`) & directional scaling | `wp5_fourier_dynamics/`, `wp7_advisor_revision/run_wp7_directional_asymptotic_scaling.py`, `wp9_jcp_strengthening/run_dim4_tecno2sg_diffraction_rrk_spectra.py` | `wp5_.../outputs/`, `wp7_.../outputs/`, `wp9_.../outputs/dim4_.../part4d_nonnormal_spectra_ext.csv` |
| **Table 3, Fig. 8(b)** | Quirk (1994) Mach-6 odd–even duct (`400x20`, `800x20`, exact GCL = 0) | `wp3_multidim_robustness/wp3a_quirk/run_wp3a_quirk.py`, `wp9_jcp_strengthening/run_dim1_external_baselines.py` | `wp3_.../wp3a_quirk/outputs/`, `wp9_.../outputs/dim1_.../part1b_quirk_baselines.csv` |
| **Table 4, Figs. 6, 9(b)** | High-Mach (`M=10, 20`) shocks & Woodward–Colella Mach-10 DMR (`480x120`, `960x240`, incl. `TeCNO-2-SG`) | `wp3_multidim_robustness/wp3b_high_mach_dmr/run_wp3b_high_mach_and_dmr.py`, `wp9_jcp_strengthening/run_dim4_tecno2sg_diffraction_rrk_spectra.py` | `wp3_.../wp3b_high_mach_dmr/outputs/`, `wp9_.../outputs/dim1_.../part1c_dmr_baselines.csv`, `wp9_.../outputs/dim4_.../part4a_tecno2sg_dmr.csv` |
| **Table 5, Fig. 7** | Body-fitted O-grid cylinder (`M=3,6,10`; `64x256`, `96x384`) & `M=10` `Grad-Centroid` `HF8` forensics | `wp3_multidim_robustness/wp3c_curved_cylinder/run_wp3c_curved_cylinder.py`, `wp9_jcp_strengthening/run_dim1_external_baselines.py` | `wp3_.../wp3c_curved_cylinder/outputs/`, `wp9_.../outputs/dim1_.../part1d_cylinder_baselines.csv` |
| **Table 6, Fig. 8(c–d)** | McNally (2012) 2D Kelvin–Helmholtz (`128^2`, `256^2`) & isolated slip line (`M_s=0.5,3,6`) | `wp9_jcp_strengthening/run_dim2_shear_and_kh.py` | `wp9_.../outputs/dim2_shear_kh/part2{a,b}_*.csv` |
| **Sec. 5.5, Figs. 9(c), 10(d)** | Mach-5.09 `90 deg` corner shock diffraction (`240^2`), curvilinear `TeCNO-2-SG`, and `RRK3` | `wp9_jcp_strengthening/run_dim4_tecno2sg_diffraction_rrk_spectra.py` | `wp9_.../outputs/dim4_.../part4{a,b,c}_*.csv` |
| **Table 7, Fig. 10(a–c)** | 2D unstructured Delaunay triangle cylinder (`13,760` tris) & 3D exact-GCL Quirk duct (`200x12x12`) | `wp9_jcp_strengthening/run_dim3_unstructured_and_3d.py` | `wp9_.../outputs/dim3_unstructured_3d/part3{a,b}_*.csv` |
| **Table 8, Fig. 11** | Single-core production timings (incl. `TeCNO-2-SG` at `q_aa=2.0`), `q_aa` Pareto frontier, and Galilean frame attribution | `wp7_advisor_revision/run_wp7_computational_cost.py`, `wp8_v6_review_revision/run_wp8_3_efficiency_qaa_and_frame.py`, `wp9_jcp_strengthening/run_dim1_external_baselines.py --only-timings`, `wp9_jcp_strengthening/run_dim5_shuosher_and_sensitivity.py --only-5c` | `wp7_.../outputs/`, `wp8_.../outputs/`, `wp9_.../outputs/dim1_.../part1e_timings.csv`, `wp9_.../outputs/dim5_.../part5c_tecno2sg_qaa2_timing.csv` |
| **Sec. 2.2, SM Table S24d** | Background-kernel `(beta_a, C_tc)` one-factor sensitivity on Quirk `400x20` & isolated slip lines (`M_s=3, 6`) | `wp9_jcp_strengthening/run_dim5_bg_kernel_sensitivity.py` | `wp9_.../outputs/dim5_shuosher_sensitivity/part5d_bg_kernel_sensitivity.csv` |

*(Main Fig. 1 is the analytical architecture schematic in Sec. 2.)*

See [REPRODUCE.md](REPRODUCE.md) for full execution instructions and runtime estimates.

---

## Citation & License

This codebase is released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
