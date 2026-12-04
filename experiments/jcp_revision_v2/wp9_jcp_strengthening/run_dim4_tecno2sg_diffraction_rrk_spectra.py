"""WP9 Dimension 4: Shock-Gated TeCNO-2-SG, Quirk 90-deg Shock Diffraction,
Relaxation SSP-RK3 Fully Discrete Entropy Balance, and 1:1 / q_aa=2 / M=10 Non-Normal Spectra.

Part 4A: Shock-Gated Strictly Entropy-Stable TeCNO-2-SG (theta_f = alpha_sg*J / (1 + alpha_sg*J)):
  - Smooth periodic isentropic vortex (32^2, 64^2, 128^2, tf=10): O(h^2) order & eps_SD ~ 1e-14
  - MCS-6 (128x32, tf=0.08): shock width, rho_min, E_HF, eps_SD vs standard TeCNO-2
  - Mach-10 DMR (480x120 & 960x240, tf=0.2): kink & rho_min rescue + slip-line resolution
  - Curvilinear 2nd-order benchmarks: Quirk duct (400x20, dy=1e-3) & O-grid cylinder (64x256, M=6)
  - Single-core production timing & max zero-rejection CFL

Part 4B: Quirk (1994) Mach 5.09 Shock Diffraction around a 90-degree Corner (240x240, tf=0.1561):
  - Tests strong shock + extreme corner rarefaction + positivity + expansion-shock immunity
  - Compares Roe-HH, Matrix ES-Roe, HLLEMCC, Original Beccantini HLLC-TAV, SLAU2, ES-Ac, TeCNO-2-SG

Part 4C: Fully Discrete Entropy Monotonicity via Exact Relaxation SSP-RK3 (Ranocha et al., 2020):
  - Smooth periodic vortex (64x64, tf=10, CFL in {0.20, 0.10, 0.05}) for 1st-order ES-Ac & TeCNO-2-SG
  - MCS-6 strong shock (128x32, tf=0.08, CFL=0.20) non-periodic exact balance check

Part 4D: Non-Normal Fourier-Jacobian Spectra Extension (Section 4):
  - 1:1 isotropic grid (128x32, Ly=0.25) spectra vs 1:4 grid
  - Pareto q_aa = 2.0 (M=6) & High-Mach M=10 zero-residual base states + Theorem 4.1 verification
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.linalg import eig

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_cartesian_dt,
    nb_hllemcc_flux,
    nb_is_physical,
    nb_roe_hh_flux,
    nb_unified_flux,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.wp3a_quirk.run_wp3a_quirk import (
    _extract_front_metrics as quirk_front_metrics,
    moving_shock_states,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.wp3b_high_mach_dmr.run_wp3b_high_mach_and_dmr import (
    _dmr_spatial_attribution,
    dmr_m10_states,
    dmr_pad_two_layers,
    dmr_shock_x,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.wp3c_curved_cylinder.run_wp3c_curved_cylinder import (
    _ogrid_face_geometry,
    _three_zone_face_masks,
    _track_full_bow_shock,
)
from experiments.jcp_revision_v2.wp5_fourier_dynamics.run_wp5_nonnormal_and_growth import (
    FROZEN_BASE,
    build_scaled_primitive_transform,
)
from experiments.jcp_revision_v2.wp9_jcp_strengthening.wp9_kernels import (
    nb_es_roe_2d_flux,
    nb_hllc_tav_flux,
    nb_slau2_flux,
    nb_tecno2_sg_flux,
    relaxation_ssprk3_step,
    total_mathematical_entropy,
)
from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.cases import isentropic_vortex as vortex_case
from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.curvilinear_fv import curvilinear_initial_timestep
from solver.core.curvilinear_mesh import OGridMesh
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
)
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.structured_curvilinear_fv import (
    quirk_1994_mesh,
    structured_curvilinear_timestep,
)
from solver.diagnostics.cylinder import (
    bow_shock_front_diagnostics,
    centerline_bow_shock_metrics,
    upper_lower_symmetry_error,
)
from solver.fluxes.baselines_tangential import chandrashekar_es_roe_flux
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux
from solver.fluxes.tecno2_pathway import with_two_ghost_layers

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "dim4_tecno2sg_diff_rrk_spec"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SSPRK3_W = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _mcs6_metrics(state: np.ndarray, mesh: CartesianMesh, gas: IdealGas) -> dict[str, float]:
    prim = conservative_to_primitive(state, gas)
    rho, p = prim[..., 0], prim[..., 3]
    ny, nx = rho.shape
    x = (np.arange(nx) + 0.5) * mesh.dx
    p_post = 1.0 + 2.0 * gas.gamma * (36.0 - 1.0) / (gas.gamma + 1.0)
    p_norm = (p - 1.0) / (p_post - 1.0)
    x50s, ws = [], []
    for j in range(ny):
        pj = p_norm[j]
        def _c(val: float) -> float:
            idx = np.flatnonzero((pj[:-1] - val) * (pj[1:] - val) <= 0.0)
            if idx.size == 0:
                return float("nan")
            k = int(idx[np.argmax(np.abs(pj[idx + 1] - pj[idx]))])
            d = pj[k + 1] - pj[k]
            return float(x[k] + (val - pj[k]) * mesh.dx / d) if d != 0.0 else float(x[k])
        x10, x50, x90 = _c(0.1), _c(0.5), _c(0.9)
        x50s.append(x50)
        ws.append(abs(x90 - x10))
    x50_a = np.asarray(x50s)
    fft_c = np.fft.rfft(x50_a) / ny
    return {
        "Ws": float(np.nanmean(ws)),
        "Ws_cells": float(np.nanmean(ws) / mesh.dx),
        "front_rms": float(np.std(x50_a - np.mean(x50_a))),
        "E_HF": float(np.sum(np.abs(fft_c[5:]) ** 2)),
        "rho_min": float(np.min(rho)),
    }


def _tecno2_sg_cartesian_rhs_and_closure(
    state: np.ndarray,
    mesh: CartesianMesh,
    bcs: BoundarySet,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    alpha_sg: float,
    limiter: str = "minmod",
    is_periodic: bool = True,
):
    pad = with_two_ghost_layers(state, bcs, gas)
    w = entropy_variables(pad, gas)
    fx, chx = nb_tecno2_sg_flux(
        pad[2:-2, 1:-2], pad[2:-2, 2:-1],
        w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
        np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at, alpha_sg=alpha_sg, limiter=limiter, return_channels=True,
    )
    fy, chy = nb_tecno2_sg_flux(
        pad[1:-2, 2:-2], pad[2:-1, 2:-2],
        w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2],
        np.array([0.0, 1.0]), gas, q_aa=q_aa, q_at=q_at, alpha_sg=alpha_sg, limiter=limiter, return_channels=True,
    )
    dx, dy = mesh.dx, mesh.dy
    rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
    wc = w[2:-2, 2:-2]
    g_rate = float(np.sum(dx * dy * np.sum(wc * rhs, axis=-1)))
    if is_periodic:
        d_bg = float(dy * np.sum(chx["pi_bg"][:, :-1]) + dx * np.sum(chy["pi_bg"][:-1, :]))
        d_aa = float(dy * np.sum(chx["pi_aa"][:, :-1]) + dx * np.sum(chy["pi_aa"][:-1, :]))
        d_at = float(dy * np.sum(chx["pi_at"][:, :-1]) + dx * np.sum(chy["pi_at"][:-1, :]))
        b_flux = 0.0
    else:
        # Interior faces for non-periodic x, periodic y (MCS-6)
        d_bg = float(dy * np.sum(chx["pi_bg"][:, 1:-1]) + dx * np.sum(chy["pi_bg"][:-1, :]))
        d_aa = float(dy * np.sum(chx["pi_aa"][:, 1:-1]) + dx * np.sum(chy["pi_aa"][:-1, :]))
        d_at = float(dy * np.sum(chx["pi_at"][:, 1:-1]) + dx * np.sum(chy["pi_at"][:-1, :]))
        # Exact non-periodic x-boundary entropy flux B_x (Appendix A.1.1 Eq. A.3)
        psi_x_l = state[:, 0, 1]   # rho * u at i=0
        psi_x_r = state[:, -1, 1]  # rho * u at i=nx-1
        b_flux = float(dy * np.sum(
            (np.sum(wc[:, 0] * fx[:, 0], axis=-1) - psi_x_l)
            - (np.sum(wc[:, -1] * fx[:, -1], axis=-1) - psi_x_r)
        ))
    d_tot = d_bg + d_aa + d_at
    eps_sd = abs(g_rate + d_tot - b_flux) / (abs(g_rate) + abs(d_tot) + abs(b_flux) + 1e-30)
    neg_f = int(np.count_nonzero(chx["pi_bg"] < -1e-15)) + int(np.count_nonzero(chx["pi_aa"] < -1e-15)) + int(np.count_nonzero(chx["pi_at"] < -1e-15)) \
          + int(np.count_nonzero(chy["pi_bg"] < -1e-15)) + int(np.count_nonzero(chy["pi_aa"] < -1e-15)) + int(np.count_nonzero(chy["pi_at"] < -1e-15))
    return rhs, {"G": g_rate, "D_bg": d_bg, "D_aa": d_aa, "D_at": d_at, "D_tot": d_tot, "B": b_flux, "eps_sd": eps_sd, "neg_f": neg_f}


# =============================================================================
# PART 4A: Shock-Gated Strictly Entropy-Stable TeCNO-2-SG Suite
# =============================================================================

def _load_csv_if_exists(path: Path) -> list[dict[str, object]] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_part_4a(gas: IdealGas) -> dict[str, object]:
    print("\n=== PART 4A: Shock-Gated Strictly Entropy-Stable TeCNO-2-SG ===", flush=True)
    # 1) Smooth periodic isentropic vortex convergence (32^2 -> 64^2 -> 128^2, tf=10)
    vbcs = BoundarySet(Boundary("periodic"), Boundary("periodic"), Boundary("periodic"), Boundary("periodic"))
    vortex_cache = _load_csv_if_exists(OUT_DIR / "part4a_tecno2sg_vortex.csv")
    if vortex_cache is not None and len(vortex_cache) >= 18:
        vortex_rows = vortex_cache
        print(f"  [4A-1] Reused cached part4a_tecno2sg_vortex.csv ({len(vortex_rows)} rows)", flush=True)
    else:
        vortex_rows = []
        for lim in ("minmod", "minabs"):
            for alpha_sg in (0.0, 10.0, 25.0, 50.0):
                if lim == "minabs" and alpha_sg not in (0.0, 25.0):
                    continue
                prev_l1 = prev_l2 = None
                for n in (32, 64, 128):
                    mesh, st = vortex_case.initial_state(n=n, gas=gas)
                    exact = vortex_case.exact_fields(mesh, 10.0, gas)
                    t = 0.0
                    max_eps = 0.0
                    neg_tot = 0
                    e_at = 0.0
                    while t < 10.0 - 1e-12:
                        dt = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, 0.25), 10.0 - t)
                        r1, d1 = _tecno2_sg_cartesian_rhs_and_closure(st, mesh, vbcs, gas, q_aa=3.96, q_at=0.396, alpha_sg=alpha_sg, limiter=lim)
                        u1 = st + dt * r1
                        r2, d2 = _tecno2_sg_cartesian_rhs_and_closure(u1, mesh, vbcs, gas, q_aa=3.96, q_at=0.396, alpha_sg=alpha_sg, limiter=lim)
                        u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                        r3, d3 = _tecno2_sg_cartesian_rhs_and_closure(u2, mesh, vbcs, gas, q_aa=3.96, q_at=0.396, alpha_sg=alpha_sg, limiter=lim)
                        st = (st + 2.0 * (u2 + dt * r3)) / 3.0
                        t += dt
                        for wi, di in zip(SSPRK3_W, (d1, d2, d3)):
                            max_eps = max(max_eps, di["eps_sd"])
                            neg_tot += di["neg_f"]
                            e_at += dt * wi * di["D_at"]
                    pr = conservative_to_primitive(st, gas)
                    l1 = float(np.mean(np.abs(pr[..., 0] - exact["rho"])))
                    l2 = float(np.sqrt(np.mean((pr[..., 1] - exact["u"]) ** 2)))
                    p_l1 = math.log2(prev_l1 / l1) if prev_l1 is not None else np.nan
                    p_l2 = math.log2(prev_l2 / l2) if prev_l2 is not None else np.nan
                    prev_l1, prev_l2 = l1, l2
                    row = {"limiter": lim, "alpha_sg": alpha_sg, "grid": f"{n}x{n}", "L1_rho": l1, "p_L1": p_l1, "L2_u": l2, "p_L2": p_l2, "E_at": e_at, "max_eps_sd": max_eps, "neg_faces": neg_tot}
                    vortex_rows.append(row)
                    print(f"  [Vortex TeCNO2-SG {lim:6s} a={alpha_sg:4.1f} {n:3d}^2] L1={l1:.3e} (p={p_l1:5.3f}) L2={l2:.3e} (p={p_l2:5.3f}) epsSD={max_eps:.2e} neg={neg_tot}", flush=True)
        _write_csv(OUT_DIR / "part4a_tecno2sg_vortex.csv", vortex_rows)

    # 2) MCS-6 (128x32, tf=0.08, locked CFL=0.05) + max zero-rejection CFL
    mcs_cache = _load_csv_if_exists(OUT_DIR / "part4a_tecno2sg_mcs6.csv")
    if mcs_cache is not None and len(mcs_cache) >= 10:
        mcs_rows = mcs_cache
        print(f"  [4A-2] Reused cached part4a_tecno2sg_mcs6.csv ({len(mcs_rows)} rows)", flush=True)
    else:
        setup = case8_case.initial_setup(n=128, ny=32, gas=gas)
        proto = case8_case.locked_protocol()
        dt_lock, steps_lock = float(proto["dt"]), int(proto["steps"])
        mcs_rows = []
        for lim in ("minmod", "minabs"):
            for alpha_sg in (0.0, 10.0, 25.0, 50.0):
                if lim == "minabs" and alpha_sg not in (0.0, 25.0):
                    continue
                for tag, q_at in (("Bu", 0.0), ("Du", 0.396), ("Du3x", 1.188)):
                    if alpha_sg not in (0.0, 25.0) and tag != "Du":
                        continue
                    st = setup.state.copy()
                    max_eps = 0.0
                    neg_tot = 0
                    e_tot = e_at = 0.0
                    for _ in range(steps_lock):
                        r1, d1 = _tecno2_sg_cartesian_rhs_and_closure(st, setup.mesh, setup.boundaries, gas, q_aa=3.96, q_at=q_at, alpha_sg=alpha_sg, limiter=lim, is_periodic=False)
                        u1 = st + dt_lock * r1
                        r2, d2 = _tecno2_sg_cartesian_rhs_and_closure(u1, setup.mesh, setup.boundaries, gas, q_aa=3.96, q_at=q_at, alpha_sg=alpha_sg, limiter=lim, is_periodic=False)
                        u2 = 0.75 * st + 0.25 * (u1 + dt_lock * r2)
                        r3, d3 = _tecno2_sg_cartesian_rhs_and_closure(u2, setup.mesh, setup.boundaries, gas, q_aa=3.96, q_at=q_at, alpha_sg=alpha_sg, limiter=lim, is_periodic=False)
                        st = (st + 2.0 * (u2 + dt_lock * r3)) / 3.0
                        for wi, di in zip(SSPRK3_W, (d1, d2, d3)):
                            max_eps = max(max_eps, di["eps_sd"])
                            neg_tot += di["neg_f"]
                            e_tot += dt_lock * wi * di["D_tot"]
                            e_at += dt_lock * wi * di["D_at"]
                    m = _mcs6_metrics(st, setup.mesh, gas)
                    row = {"limiter": lim, "alpha_sg": alpha_sg, "config": tag, "q_at": q_at, "E_total": e_tot, "E_at": e_at, "max_eps_sd": max_eps, "neg_faces": neg_tot, **m}
                    mcs_rows.append(row)
                    print(f"  [MCS6 TeCNO2-SG {lim:6s} a={alpha_sg:4.1f} {tag:4s}] Ws={m['Ws']:.4f} ({m['Ws_cells']:.2f}c) rho_min={m['rho_min']:.4f} E_HF={m['E_HF']:.3e} epsSD={max_eps:.2e} neg={neg_tot}", flush=True)
        _write_csv(OUT_DIR / "part4a_tecno2sg_mcs6.csv", mcs_rows)

    # 3) Mach-10 DMR (480x120 & 960x240) with TeCNO-2-SG (alpha_sg=25.0, minmod)
    dmr_cache = _load_csv_if_exists(OUT_DIR / "part4a_tecno2sg_dmr.csv")
    if dmr_cache is not None and len(dmr_cache) >= 4:
        dmr_rows = dmr_cache
        print(f"  [4A-3] Reused cached part4a_tecno2sg_dmr.csv ({len(dmr_rows)} rows)", flush=True)
    else:
        dmr_rows = []
        pre_dmr, post_dmr = dmr_m10_states(gas)
        u_pre_dmr = primitive_to_conservative(pre_dmr, gas)
        u_post_dmr = primitive_to_conservative(post_dmr, gas)
        dmr_jobs = [
            (480, 120, "TeCNO-2-SG(Bu)", 3.96, 0.0, 25.0),
            (480, 120, "TeCNO-2-SG(Du)", 3.96, 0.396, 25.0),
            (480, 120, "TeCNO-2-SG(Du3x)", 3.96, 1.188, 25.0),
            (960, 240, "TeCNO-2-SG(Du3x)", 3.96, 1.188, 25.0),
        ]
        for nx, ny, label, qaa, qat, asg in dmr_jobs:
            mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 4.0), ylim=(0.0, 1.0))
            x = (np.arange(nx) + 0.5) * mesh.dx
            y = (np.arange(ny) + 0.5) * mesh.dy
            X, Y = np.meshgrid(x, y)
            st = np.where((X < dmr_shock_x(Y, 0.0))[..., None], u_post_dmr, u_pre_dmr).copy()
            t = 0.0
            steps = 0
            rej = 0
            dt_try = None
            cfl = 0.18
            status = "COMPLETED"
            t0 = time.perf_counter()

            def _rhs_dmr_t2(st_in: np.ndarray, t_cur: float, track: bool = False):
                pad = dmr_pad_two_layers(st_in, mesh, gas, pre_dmr, post_dmr, u_post_dmr, t_cur)
                w = entropy_variables(pad, gas)
                fx, cx = nb_tecno2_sg_flux(
                    pad[2:-2, 1:-2], pad[2:-2, 2:-1],
                    w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
                    np.array([1.0, 0.0]), gas, q_aa=qaa, q_at=qat, alpha_sg=asg, limiter="minmod", return_channels=track,
                ) if track else (nb_tecno2_sg_flux(
                    pad[2:-2, 1:-2], pad[2:-2, 2:-1],
                    w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
                    np.array([1.0, 0.0]), gas, q_aa=qaa, q_at=qat, alpha_sg=asg, limiter="minmod", return_channels=False,
                ), None)
                fy, cy = nb_tecno2_sg_flux(
                    pad[1:-2, 2:-2], pad[2:-1, 2:-2],
                    w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2],
                    np.array([0.0, 1.0]), gas, q_aa=qaa, q_at=qat, alpha_sg=asg, limiter="minmod", return_channels=track,
                ) if track else (nb_tecno2_sg_flux(
                    pad[1:-2, 2:-2], pad[2:-1, 2:-2],
                    w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2],
                    np.array([0.0, 1.0]), gas, q_aa=qaa, q_at=qat, alpha_sg=asg, limiter="minmod", return_channels=False,
                ), None)
                rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
                return rhs, cx, cy

            while t < 0.20 - 1e-12 and steps < 20000:
                dt_cap = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, cfl), 0.20 - t)
                dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
                accepted = False
                for _ in range(20):
                    if dt < 1.0e-8:
                        status = "POSITIVITY_STALL"
                        break
                    try:
                        r1, _, _ = _rhs_dmr_t2(st, t)
                        u1 = st + dt * r1
                        if not nb_is_physical(u1, gas):
                            dt *= 0.5; rej += 1; continue
                        r2, _, _ = _rhs_dmr_t2(u1, t + dt)
                        u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                        if not nb_is_physical(u2, gas):
                            dt *= 0.5; rej += 1; continue
                        r3, _, _ = _rhs_dmr_t2(u2, t + 0.5 * dt)
                        u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                        if not nb_is_physical(u3, gas):
                            dt *= 0.5; rej += 1; continue
                        st = u3; t += dt; steps += 1; dt_try = min(dt_cap, 1.25 * dt); accepted = True; break
                    except Exception:
                        dt *= 0.5; rej += 1
                if not accepted:
                    if status == "COMPLETED":
                        status = "POSITIVITY_BREAKDOWN"
                    break

            wall_s = time.perf_counter() - t0
            pr = conservative_to_primitive(st, gas)
            _, cx_end, cy_end = _rhs_dmr_t2(st, t, track=True)
            def _alloc(px, py):
                c = 0.5 * mesh.dy * (px[:, :-1] + px[:, 1:]) + 0.5 * mesh.dx * (py[:-1, :] + py[1:, :])
                c[:, 0] += 0.5 * mesh.dy * px[:, 0]; c[:, -1] += 0.5 * mesh.dy * px[:, -1]
                c[0, :] += 0.5 * mesh.dx * py[0, :]; c[-1, :] += 0.5 * mesh.dx * py[-1, :]
                return c
            attr = _dmr_spatial_attribution(st, mesh, gas, _alloc(cx_end["pi_bg"], cy_end["pi_bg"]), _alloc(cx_end["pi_aa"], cy_end["pi_aa"]), _alloc(cx_end["pi_at"], cy_end["pi_at"]), t)
            np.savez_compressed(OUT_DIR / f"dmr_{nx}x{ny}_{label.replace('(', '_').replace(')', '').replace('-', '_')}.npz", rho=pr[..., 0], p=pr[..., 3])
            row = {
                "grid": f"{nx}x{ny}", "scheme": label, "status": status, "t_end": t, "steps": steps, "rejections": rej, "wall_s": wall_s,
                "rho_min": float(np.min(pr[..., 0])), "x_stem": float(attr["x_stem_foot"]), "kink_cells": float(attr["stem_kink_rms_cells"]),
                "shock_pct": 100.0 * (float(attr["at_share_oblique"]) + float(attr["at_share_stem"])),
                "slip_pct": 100.0 * float(attr["at_share_slip"]), "smooth_pct": 100.0 * float(attr["at_share_smooth"]),
            }
            dmr_rows.append(row)
            _write_csv(OUT_DIR / "part4a_tecno2sg_dmr.csv", dmr_rows)
            print(f"  [DMR {nx}x{ny} {label:18s}] {status:16s} t={t:.4f} st={steps:4d} ({wall_s:5.1f}s) rho_min={row['rho_min']:.4f} kink={row['kink_cells']:.3f} shock={row['shock_pct']:.2f}% slip={row['slip_pct']:.3f}%", flush=True)

    # 4) Curvilinear 2nd-order TeCNO-2-SG: Quirk (400x20, dy=1e-3) & O-Grid Cylinder (64x256, M=6)
    curv_rows = run_part_4a_curvilinear(gas)
    return {"vortex": vortex_rows, "mcs6": mcs_rows, "dmr": dmr_rows, "curvilinear": curv_rows}


def run_part_4a_curvilinear(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 4A-CURV: Curvilinear 2nd-Order TeCNO-2-SG (Quirk 400x20 & Cylinder 64x256) ===", flush=True)
    curv_rows = []
    # 4a) Quirk 400x20 dy=1e-3
    qmesh = quirk_1994_mesh(nx=400, ny=20, xlim=(0.0, 400.0), ylim=(0.0, 20.0), delta_y=1e-3)
    pre_q, post_q, _ = moving_shock_states(6.0, gas)
    u_pre_q = primitive_to_conservative(pre_q, gas)
    u_post_q = primitive_to_conservative(post_q, gas)
    for label, qat in (("TeCNO-2-SG(Du)", 0.396), ("TeCNO-2-SG(Du3x)", 1.188)):
        st = np.where((qmesh.cell_centers[..., 0] < 20.0)[..., None], u_post_q, u_pre_q).copy()
        t, steps, rej, dt_try = 0.0, 0, 0, None
        areas = qmesh.areas[..., None]
        t0 = time.perf_counter()
        while t < 55.0 - 1e-12 and steps < 25000:
            dt_cap = min(structured_curvilinear_timestep(st, qmesh, gas, 0.30), 55.0 - t)
            dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
            def _rhs_q_t2(st_in: np.ndarray):
                ny_q, nx_q, _ = st_in.shape
                pad = np.empty((ny_q + 4, nx_q + 4, 4), dtype=np.float64)
                pad[2:-2, 2:-2] = st_in
                pad[2:-2, 0:2] = u_post_q
                pad[2:-2, -2] = st_in[:, -1]
                pad[2:-2, -1] = st_in[:, -1]
                # Bottom & top slip walls (approximate normal reflection using boundary eta normals)
                pad[1, 2:-2] = reflect_slip_state(st_in[0], qmesh.eta_face_normals[0], gas)
                pad[0, 2:-2] = reflect_slip_state(st_in[1], qmesh.eta_face_normals[0], gas)
                pad[-2, 2:-2] = reflect_slip_state(st_in[-1], qmesh.eta_face_normals[-1], gas)
                pad[-1, 2:-2] = reflect_slip_state(st_in[-2], qmesh.eta_face_normals[-1], gas)
                pad[0:2, 0:2] = u_post_q; pad[-2:, 0:2] = u_post_q
                pad[0:2, -2:] = pad[0:2, -3:-2]; pad[-2:, -2:] = pad[-2:, -3:-2]
                w = entropy_variables(pad, gas)
                fx = nb_tecno2_sg_flux(pad[2:-2, 1:-2], pad[2:-2, 2:-1], w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:], qmesh.xi_face_normals, gas, q_aa=3.96, q_at=qat, alpha_sg=25.0, limiter="minmod")
                fy = nb_tecno2_sg_flux(pad[1:-2, 2:-2], pad[2:-1, 2:-2], w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2], qmesh.eta_face_normals, gas, q_aa=3.96, q_at=qat, alpha_sg=25.0, limiter="minmod")
                fxl = fx * qmesh.xi_face_lengths[..., None]
                fyl = fy * qmesh.eta_face_lengths[..., None]
                return -(fxl[:, 1:] - fxl[:, :-1] + fyl[1:, :] - fyl[:-1, :]) / areas
            accepted = False
            for _ in range(20):
                try:
                    r1 = _rhs_q_t2(st); u1 = st + dt * r1
                    if not nb_is_physical(u1, gas): dt *= 0.5; rej += 1; continue
                    r2 = _rhs_q_t2(u1); u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                    if not nb_is_physical(u2, gas): dt *= 0.5; rej += 1; continue
                    r3 = _rhs_q_t2(u2); u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                    if not nb_is_physical(u3, gas): dt *= 0.5; rej += 1; continue
                    st = u3; t += dt; steps += 1; dt_try = min(dt_cap, 1.25 * dt); accepted = True; break
                except Exception:
                    dt *= 0.5; rej += 1
            if not accepted:
                break
        qm = quirk_front_metrics(st, qmesh, gas, pre_q, post_q)
        row = {"case": "Quirk_400x20_1e-3", "scheme": label, "steps": steps, "rejections": rej, "wall_s": time.perf_counter() - t0, "delta_y_rho": qm["y_span_rho"], "max_abs_v": qm["max_abs_v"], "front_rms_cells": qm["front_rms_cells"], "Ws_cells": qm["shock_width_10_90_cells"], "rho_min": float(np.min(st[..., 0]))}
        curv_rows.append(row)
        print(f"  [Quirk 400x20 {label:18s}] st={steps:4d} dy_rho={row['delta_y_rho']:.3e} max|v|={row['max_abs_v']:.3e} RMS={row['front_rms_cells']:.3e} Ws={row['Ws_cells']:.2f}", flush=True)

    # 4b) O-Grid Cylinder (64x256, M=6) with TeCNO-2-SG
    cmesh = OGridMesh(nr=64, ntheta=256)
    geom = _ogrid_face_geometry(cmesh)
    u_far = primitive_to_conservative(np.array([1.0, 6.0 * np.sqrt(gas.gamma), 0.0, 1.0]), gas)
    for label, qat in (("TeCNO-2-SG(Du)", 0.396), ("TeCNO-2-SG(Du3x)", 1.188)):
        st = np.broadcast_to(u_far, (64, 256, 4)).copy()
        t, steps, rej, dt_try = 0.0, 0, 0, None
        areas = cmesh.areas[..., None]
        t0 = time.perf_counter()
        while t < 1.0 - 1e-12 and steps < 40000:
            dt_cap = min(curvilinear_initial_timestep(st, cmesh, gas, 0.22), 1.0 - t)
            dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
            def _rhs_cyl_t2(st_in: np.ndarray):
                # Radial 2-layer ghost padding: inner mirror reflection, outer farfield
                nr_, nt_, _ = st_in.shape
                rpad = np.empty((nr_ + 4, nt_, 4), dtype=np.float64)
                rpad[2:-2] = st_in
                rpad[1] = reflect_slip_state(st_in[0], geom["v_in"], gas)
                rpad[0] = reflect_slip_state(st_in[1], geom["v_in"], gas)
                rpad[-2] = u_far
                rpad[-1] = u_far
                wr = entropy_variables(rpad, gas)
                # Inner face normal in OGridMesh points from cell 0 toward wall -> swap orientation so L=wall_ghost, R=cell0 or keep L=cell0, R=wall_ghost
                # Match run_wp3c: f_in uses (st[0], inner_ghost, n_in), so stencil is (st[1], st[0], g1, g0)
                f_in = nb_tecno2_sg_flux(st_in[0], rpad[1], wr[3], wr[2], wr[1], wr[0], geom["n_in"], gas, q_aa=3.96, q_at=qat, alpha_sg=25.0) * geom["len_in"][..., None]
                f_rad = nb_tecno2_sg_flux(rpad[2:-3], rpad[3:-2], wr[1:-4], wr[2:-3], wr[3:-2], wr[4:-1], geom["n_rad"], gas, q_aa=3.96, q_at=qat, alpha_sg=25.0) * geom["len_rad"][..., None]
                f_out = nb_tecno2_sg_flux(rpad[-3], rpad[-2], wr[-4], wr[-3], wr[-2], wr[-1], geom["n_out"], gas, q_aa=3.96, q_at=qat, alpha_sg=25.0) * geom["len_out"][..., None]
                # Periodic theta direction: face k sits between cell k and cell k+1 (roll +1 matches run_wp3c: f_th(st, roll(st,1,axis=1), n_th))
                # Note np.roll(st, 1, axis=1) shifts k-1 into index k, so face k is between L=st[:, k] and R=st[:, k-1] along n_th!
                # Thus 4-cell stencil along n_th direction is (k+1, k, k-1, k-2)
                w_th = wr[2:-2]
                f_th = nb_tecno2_sg_flux(
                    st_in, np.roll(st_in, 1, axis=1),
                    np.roll(w_th, -1, axis=1), w_th, np.roll(w_th, 1, axis=1), np.roll(w_th, 2, axis=1),
                    geom["n_th"], gas, q_aa=3.96, q_at=qat, alpha_sg=25.0,
                ) * geom["len_th"][..., None]
                rhs = np.zeros_like(st_in)
                rhs[0] -= f_in / areas[0]
                rhs[:-1] -= f_rad / areas[:-1]
                rhs[1:] += f_rad / areas[1:]
                rhs[-1] -= f_out / areas[-1]
                rhs -= f_th / areas
                rhs += np.roll(f_th, -1, axis=1) / areas
                return rhs
            accepted = False
            for _ in range(20):
                try:
                    r1 = _rhs_cyl_t2(st); u1 = st + dt * r1
                    if not nb_is_physical(u1, gas): dt *= 0.5; rej += 1; continue
                    r2 = _rhs_cyl_t2(u1); u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                    if not nb_is_physical(u2, gas): dt *= 0.5; rej += 1; continue
                    r3 = _rhs_cyl_t2(u2); u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                    if not nb_is_physical(u3, gas): dt *= 0.5; rej += 1; continue
                    st = u3; t += dt; steps += 1; dt_try = min(dt_cap, 1.25 * dt); accepted = True; break
                except Exception:
                    dt *= 0.5; rej += 1
            if not accepted:
                break
        cl = centerline_bow_shock_metrics(st, cmesh, gas)
        fd = bow_shock_front_diagnostics(st, cmesh, gas, far_pressure=1.0)
        sym = upper_lower_symmetry_error(st)
        pr = conservative_to_primitive(st, gas)
        row = {"case": "Cylinder_64x256_M6", "scheme": label, "steps": steps, "rejections": rej, "wall_s": time.perf_counter() - t0, "d_stag": float(cl["standoff_distance"]), "Ws": float(cl["shock_width_10_90"]), "HF8": float(fd["rms_local_radial_cells"]), "sym_err": float(sym), "rho_min": float(np.min(pr[..., 0]))}
        curv_rows.append(row)
        print(f"  [Cyl 64x256 M6 {label:18s}] st={steps:4d} dstag={row['d_stag']:.4f} Ws={row['Ws']:.4f} HF8={row['HF8']:.5f} sym={row['sym_err']:.2e} rho_min={row['rho_min']:.4f}", flush=True)
    _write_csv(OUT_DIR / "part4a_tecno2sg_curvilinear.csv", curv_rows)
    return curv_rows


# =============================================================================
# PART 4B: Quirk (1994) Mach 5.09 Shock Diffraction Around a 90-Degree Corner
# =============================================================================

def run_part_4b(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 4B: Quirk (1994) Mach 5.09 Shock Diffraction Around 90-deg Corner (240x240) ===", flush=True)
    nx = ny = 240
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    dx, dy = mesh.dx, mesh.dy
    x_step = 0.05
    y_step = 0.625
    i_step = int(round(x_step / dx))   # 12
    j_step = int(round(y_step / dy))   # 150
    # Solid mask: i < i_step and j < j_step
    solid = np.zeros((ny, nx), dtype=bool)
    solid[:j_step, :i_step] = True
    fluid = ~solid

    pre, post, _ = moving_shock_states(5.09, gas)
    u_pre = primitive_to_conservative(pre, gas)
    u_post = primitive_to_conservative(post, gas)

    st0 = np.broadcast_to(u_pre, (ny, nx, 4)).copy()
    st0[j_step:, :i_step] = u_post  # initial shock at x = 0.05 above the step

    final_time = 0.1561
    schemes = ["Roe-HH", "Matrix ES-Roe", "HLLEMCC", "HLLC-TAV", "SLAU2", "ES-Ac", "TeCNO-2-SG"]
    rows = []

    for sc in schemes:
        t0 = time.perf_counter()
        st = st0.copy()
        cfl = 0.22 if sc in ("ES-Ac", "TeCNO-2-SG") else 0.30
        t = 0.0
        steps = 0
        rej = 0
        dt_try = None
        status = "COMPLETED"

        def _rhs_diff(st_in: np.ndarray, audit: bool = False):
            # Enforce ghost reflection on solid faces + outer domain BCs
            if sc == "TeCNO-2-SG":
                pad = np.empty((ny + 4, nx + 4, 4), dtype=np.float64)
                pad[2:-2, 2:-2] = st_in
                # Outer left (x=0): y > y_step inflow post-shock
                pad[2 + j_step : -2, 0:2] = u_post
                pad[2 : 2 + j_step, 0:2] = u_pre
                # Outer right (x=1): zero-grad outflow
                pad[2:-2, -2] = st_in[:, -1]; pad[2:-2, -1] = st_in[:, -1]
                # Bottom (y=0): outflow
                pad[0, :] = pad[2, :]; pad[1, :] = pad[2, :]
                # Top (y=1): slip wall
                pad[-2, :] = pad[-3, :]; pad[-1, :] = pad[-4, :]
                pad[-2:, :, 2] *= -1.0
                # Fill solid interior ghost cells cleanly for x- and y-sweeps separately
                # X-sweep: at vertical step wall i = i_step (j < j_step), mirror across x
                pad_x = pad.copy()
                pad_x[2 : 2 + j_step, 2 + i_step - 1] = st_in[:j_step, i_step].copy()
                pad_x[2 : 2 + j_step, 2 + i_step - 2] = st_in[:j_step, i_step + 1].copy()
                pad_x[2 : 2 + j_step, 2 + i_step - 2 : 2 + i_step, 1] *= -1.0
                # Y-sweep: at horizontal step top j = j_step (i < i_step), mirror across y
                pad_y = pad.copy()
                pad_y[2 + j_step - 1, 2 : 2 + i_step] = st_in[j_step, :i_step].copy()
                pad_y[2 + j_step - 2, 2 : 2 + i_step] = st_in[j_step + 1, :i_step].copy()
                pad_y[2 + j_step - 2 : 2 + j_step, 2 : 2 + i_step, 2] *= -1.0

                wx = entropy_variables(pad_x, gas)
                wy = entropy_variables(pad_y, gas)
                fx, chx = nb_tecno2_sg_flux(
                    pad_x[2:-2, 1:-2], pad_x[2:-2, 2:-1],
                    wx[2:-2, :-3], wx[2:-2, 1:-2], wx[2:-2, 2:-1], wx[2:-2, 3:],
                    np.array([1.0, 0.0]), gas, q_aa=3.96, q_at=0.396, alpha_sg=25.0, return_channels=audit,
                ) if audit else (nb_tecno2_sg_flux(
                    pad_x[2:-2, 1:-2], pad_x[2:-2, 2:-1],
                    wx[2:-2, :-3], wx[2:-2, 1:-2], wx[2:-2, 2:-1], wx[2:-2, 3:],
                    np.array([1.0, 0.0]), gas, q_aa=3.96, q_at=0.396, alpha_sg=25.0, return_channels=False,
                ), None)
                fy, chy = nb_tecno2_sg_flux(
                    pad_y[1:-2, 2:-2], pad_y[2:-1, 2:-2],
                    wy[:-3, 2:-2], wy[1:-2, 2:-2], wy[2:-1, 2:-2], wy[3:, 2:-2],
                    np.array([0.0, 1.0]), gas, q_aa=3.96, q_at=0.396, alpha_sg=25.0, return_channels=audit,
                ) if audit else (nb_tecno2_sg_flux(
                    pad_y[1:-2, 2:-2], pad_y[2:-1, 2:-2],
                    wy[:-3, 2:-2], wy[1:-2, 2:-2], wy[2:-1, 2:-2], wy[3:, 2:-2],
                    np.array([0.0, 1.0]), gas, q_aa=3.96, q_at=0.396, alpha_sg=25.0, return_channels=False,
                ), None)
                rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
                rhs[solid] = 0.0
                return rhs, chx, chy

            # 1st-order 1-layer ghost padding
            gh = np.empty((ny + 2, nx + 2, 4), dtype=np.float64)
            gh[1:-1, 1:-1] = st_in
            gh[1 + j_step : -1, 0] = u_post
            gh[1 : 1 + j_step, 0] = u_pre
            gh[1:-1, -1] = st_in[:, -1]
            gh[0, :] = gh[1, :]
            gh[-1, :] = gh[-2, :]; gh[-1, :, 2] *= -1.0
            gh_x = gh.copy()
            gh_x[1 : 1 + j_step, i_step] = st_in[:j_step, i_step].copy()
            gh_x[1 : 1 + j_step, i_step, 1] *= -1.0
            gh_y = gh.copy()
            gh_y[j_step, 1 : 1 + i_step] = st_in[j_step, :i_step].copy()
            gh_y[j_step, 1 : 1 + i_step, 2] *= -1.0

            xl, xr = gh_x[1:-1, :-1], gh_x[1:-1, 1:]
            yl, yr = gh_y[:-1, 1:-1], gh_y[1:, 1:-1]
            nxv, nyv = np.array([1.0, 0.0]), np.array([0.0, 1.0])
            chx = chy = None
            if sc == "Roe-HH":
                fx, fy = nb_roe_hh_flux(xl, xr, nxv, gas), nb_roe_hh_flux(yl, yr, nyv, gas)
            elif sc == "Matrix ES-Roe":
                fx, fy = nb_es_roe_2d_flux(xl, xr, nxv, gas), nb_es_roe_2d_flux(yl, yr, nyv, gas)
            elif sc == "HLLEMCC":
                fx, fy = nb_hllemcc_flux(xl, xr, nxv, gas), nb_hllemcc_flux(yl, yr, nyv, gas)
            elif sc == "HLLC-TAV":
                res_x = nb_hllc_tav_flux(xl, xr, nxv, gas, return_pi=audit)
                res_y = nb_hllc_tav_flux(yl, yr, nyv, gas, return_pi=audit)
                (fx, chx), (fy, chy) = (res_x, res_y) if audit else ((res_x, None), (res_y, None))
            elif sc == "SLAU2":
                res_x = nb_slau2_flux(xl, xr, nxv, gas, return_pi=audit)
                res_y = nb_slau2_flux(yl, yr, nyv, gas, return_pi=audit)
                (fx, chx), (fy, chy) = (res_x, res_y) if audit else ((res_x, None), (res_y, None))
            elif sc == "ES-Ac":
                res_x = nb_unified_flux(xl, xr, nxv, gas, q_aa=3.96, q_at=0.396, return_channels=audit)
                res_y = nb_unified_flux(yl, yr, nyv, gas, q_aa=3.96, q_at=0.396, return_channels=audit)
                (fx, chx), (fy, chy) = (res_x, res_y) if audit else ((res_x, None), (res_y, None))
            else:
                raise ValueError(sc)
            rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
            rhs[solid] = 0.0
            return rhs, chx, chy

        while t < final_time - 1e-12 and steps < 15000:
            dt_cap = min(nb_cartesian_dt(st, dx, dy, gas, cfl), final_time - t)
            dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
            accepted = False
            for _ in range(20):
                try:
                    r1, _, _ = _rhs_diff(st); u1 = st + dt * r1
                    if not nb_is_physical(u1, gas): dt *= 0.5; rej += 1; continue
                    r2, _, _ = _rhs_diff(u1); u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                    if not nb_is_physical(u2, gas): dt *= 0.5; rej += 1; continue
                    r3, _, _ = _rhs_diff(u2); u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                    if not nb_is_physical(u3, gas): dt *= 0.5; rej += 1; continue
                    st = u3; t += dt; steps += 1; dt_try = min(dt_cap, 1.25 * dt); accepted = True; break
                except Exception:
                    dt *= 0.5; rej += 1
            if not accepted:
                status = "POSITIVITY_BREAKDOWN"; break

        wall_s = time.perf_counter() - t0
        pr = conservative_to_primitive(st, gas)
        rho_f = pr[..., 0][fluid]
        p_f = pr[..., 3][fluid]
        neg_pct = np.nan
        cell_pi_at = np.zeros((ny, nx), dtype=np.float64)
        if status == "COMPLETED":
            _, chx, chy = _rhs_diff(st, audit=True)
            if chx is not None:
                if "pi_total" in chx:
                    neg_pct = 100.0 * (np.count_nonzero(chx["pi_total"] < -1e-13) + np.count_nonzero(chy["pi_total"] < -1e-13)) / (chx["pi_total"].size + chy["pi_total"].size)
                elif "pi_at" in chx:
                    neg_pct = 100.0 * (np.count_nonzero(chx["pi_at"] < -1e-15) + np.count_nonzero(chy["pi_at"] < -1e-15)) / (chx["pi_at"].size + chy["pi_at"].size)
                key_t = "pi_at" if "pi_at" in chx else ("pi_tav" if "pi_tav" in chx else None)
                if key_t is not None:
                    cell_pi_at = 0.5 * dy * (chx[key_t][:, :-1] + chx[key_t][:, 1:]) + 0.5 * dx * (chy[key_t][:-1, :] + chy[key_t][1:, :])
                    cell_pi_at[solid] = 0.0
            np.savez_compressed(
                OUT_DIR / f"diffraction_240_{sc.replace('-', '_').replace(' ', '_')}.npz",
                rho=pr[..., 0], p=pr[..., 3], cell_pi_at=cell_pi_at, solid=solid,
            )

        row = {
            "scheme": sc, "grid": "240x240", "status": status, "t_end": t, "steps": steps, "rejections": rej,
            "wall_s": wall_s, "rho_min": float(np.min(rho_f)), "p_min": float(np.min(p_f)),
            "rho_max": float(np.max(rho_f)), "neg_faces_pct": neg_pct,
        }
        rows.append(row)
        print(f"  [Diffraction M=5.09 {sc:14s}] {status:10s} t={t:.4f} st={steps:4d} ({wall_s:5.1f}s) rho_min={row['rho_min']:.4e} p_min={row['p_min']:.4e} neg={neg_pct}", flush=True)
    _write_csv(OUT_DIR / "part4b_shock_diffraction.csv", rows)
    return rows


# =============================================================================
# PART 4C: Relaxation SSP-RK3 (Ranocha et al., 2020) Fully Discrete Balance
# =============================================================================

def run_part_4c(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 4C: Exact Relaxation SSP-RK3 Fully Discrete Entropy Monotonicity ===", flush=True)
    vbcs = BoundarySet(Boundary("periodic"), Boundary("periodic"), Boundary("periodic"), Boundary("periodic"))
    vmesh, vstate0 = vortex_case.initial_state(n=64, gas=gas)
    vexact = vortex_case.exact_fields(vmesh, 10.0, gas)
    cell_area_v = vmesh.dx * vmesh.dy
    rows = []

    def _make_rhs_fn(scheme_name: str, mesh_in: CartesianMesh, bcs_in: BoundarySet, is_per: bool):
        if scheme_name == "1st-order ES-Ac":
            def _fn(st_in: np.ndarray):
                pad = with_ghost_cells(st_in, bcs_in, gas)
                fx, cx = nb_unified_flux(pad[1:-1, :-1], pad[1:-1, 1:], np.array([1.0, 0.0]), gas, q_aa=3.96, q_at=0.396, return_channels=True)
                fy, cy = nb_unified_flux(pad[:-1, 1:-1], pad[1:, 1:-1], np.array([0.0, 1.0]), gas, q_aa=3.96, q_at=0.396, return_channels=True)
                dx, dy = mesh_in.dx, mesh_in.dy
                rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
                wc = entropy_variables(st_in, gas)
                g_rate = float(np.sum(dx * dy * np.sum(wc * rhs, axis=-1)))
                if is_per:
                    dbg = float(dy * np.sum(cx["pi_bg"][:, :-1]) + dx * np.sum(cy["pi_bg"][:-1, :]))
                    daa = float(dy * np.sum(cx["pi_aa"][:, :-1]) + dx * np.sum(cy["pi_aa"][:-1, :]))
                    dat = float(dy * np.sum(cx["pi_at"][:, :-1]) + dx * np.sum(cy["pi_at"][:-1, :]))
                    b_f = 0.0
                else:
                    dbg = float(dy * np.sum(cx["pi_bg"][:, 1:-1]) + dx * np.sum(cy["pi_bg"][:-1, :]))
                    daa = float(dy * np.sum(cx["pi_aa"][:, 1:-1]) + dx * np.sum(cy["pi_aa"][:-1, :]))
                    dat = float(dy * np.sum(cx["pi_at"][:, 1:-1]) + dx * np.sum(cy["pi_at"][:-1, :]))
                    b_f = float(dy * np.sum((np.sum(wc[:, 0] * fx[:, 0], axis=-1) - st_in[:, 0, 1]) - (np.sum(wc[:, -1] * fx[:, -1], axis=-1) - st_in[:, -1, 1])))
                return rhs, {"G": g_rate, "D_bg": dbg, "D_aa": daa, "D_at": dat, "B": b_f}
            return _fn
        else:
            return lambda st_in: _tecno2_sg_cartesian_rhs_and_closure(st_in, mesh_in, bcs_in, gas, q_aa=3.96, q_at=0.396, alpha_sg=25.0, limiter="minmod", is_periodic=is_per)

    # 1) Periodic vortex (64^2, tf=10) comparing SSP-RK3 vs RRK3
    for sc in ("1st-order ES-Ac", "TeCNO-2-SG"):
        rhs_fn = _make_rhs_fn(sc, vmesh, vbcs, True)
        for cfl in (0.20, 0.10, 0.05):
            if sc == "TeCNO-2-SG" and cfl == 0.05:
                continue
            for integrator in ("SSP-RK3", "RRK3"):
                st = vstate0.copy()
                s0 = total_mathematical_entropy(st, cell_area_v, gas)
                t = 0.0
                steps = 0
                e_obs = 0.0
                max_gam_dev = 0.0
                max_step_rem = 0.0
                while t < 10.0 - 1e-12:
                    dt = min(nb_cartesian_dt(st, vmesh.dx, vmesh.dy, gas, cfl), 10.0 - t)
                    if integrator == "RRK3":
                        st, gam, info = relaxation_ssprk3_step(st, dt, rhs_fn, cell_area_v, gas, is_periodic=True)
                        t += info["dt_eff"]
                        e_obs += info["E_bg"] + info["E_aa"] + info["E_at"]
                        max_gam_dev = max(max_gam_dev, abs(gam - 1.0))
                        max_step_rem = max(max_step_rem, abs(info["remainder"]))
                    else:
                        r1, d1 = rhs_fn(st); u1 = st + dt * r1
                        r2, d2 = rhs_fn(u1); u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                        r3, d3 = rhs_fn(u2); u_next = (st + 2.0 * (u2 + dt * r3)) / 3.0
                        s_pre = total_mathematical_entropy(st, cell_area_v, gas)
                        s_post = total_mathematical_entropy(u_next, cell_area_v, gas)
                        e_step = dt * ((d1["D_bg"] + d1["D_aa"] + d1["D_at"] + d2["D_bg"] + d2["D_aa"] + d2["D_at"]) / 6.0 + (2.0 / 3.0) * (d3["D_bg"] + d3["D_aa"] + d3["D_at"]))
                        max_step_rem = max(max_step_rem, abs((s_post - s_pre) + e_step))
                        e_obs += e_step
                        st = u_next
                        t += dt
                    steps += 1
                s_end = total_mathematical_entropy(st, cell_area_v, gas)
                rem_total = (s_end - s0) + e_obs
                pr = conservative_to_primitive(st, gas)
                l1 = float(np.mean(np.abs(pr[..., 0] - vexact["rho"])))
                row = {
                    "case": "Vortex_64x64", "scheme": sc, "integrator": integrator, "cfl": cfl,
                    "steps": steps, "dS": s_end - s0, "E_obs": e_obs, "R_total": rem_total,
                    "rel_R": abs(rem_total) / max(abs(e_obs), 1e-30), "max_step_rem": max_step_rem,
                    "max_gamma_dev": max_gam_dev, "L1_rho": l1,
                }
                rows.append(row)
                print(f"  [RRK3 Vortex {sc:15s} {integrator:7s} CFL={cfl:.2f}] R_tot={rem_total:+.3e} (rel={row['rel_R']:.2e}) max|gam-1|={max_gam_dev:.2e} L1={l1:.3e}", flush=True)

    # 2) Non-periodic strong-shock MCS-6 (128x32, tf=0.08, CFL=0.20)
    setup = case8_case.initial_setup(n=128, ny=32, gas=gas)
    ca_m = setup.mesh.dx * setup.mesh.dy
    for sc in ("1st-order ES-Ac", "TeCNO-2-SG"):
        rhs_fn = _make_rhs_fn(sc, setup.mesh, setup.boundaries, False)
        for integrator in ("SSP-RK3", "RRK3"):
            st = setup.state.copy()
            s0 = total_mathematical_entropy(st, ca_m, gas)
            t, steps, e_obs, b_tot, max_gam_dev = 0.0, 0, 0.0, 0.0, 0.0
            while t < 0.08 - 1e-12:
                dt = min(nb_cartesian_dt(st, setup.mesh.dx, setup.mesh.dy, gas, 0.20), 0.08 - t)
                if integrator == "RRK3":
                    st, gam, info = relaxation_ssprk3_step(st, dt, rhs_fn, ca_m, gas, is_periodic=False)
                    t += info["dt_eff"]
                    e_obs += info["E_bg"] + info["E_aa"] + info["E_at"]
                    b_tot += info["B_int"]
                    max_gam_dev = max(max_gam_dev, abs(gam - 1.0))
                else:
                    r1, d1 = rhs_fn(st); u1 = st + dt * r1
                    r2, d2 = rhs_fn(u1); u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                    r3, d3 = rhs_fn(u2); st = (st + 2.0 * (u2 + dt * r3)) / 3.0
                    e_obs += dt * ((d1["D_bg"] + d1["D_aa"] + d1["D_at"] + d2["D_bg"] + d2["D_aa"] + d2["D_at"]) / 6.0 + (2.0 / 3.0) * (d3["D_bg"] + d3["D_aa"] + d3["D_at"]))
                    b_tot += dt * ((d1["B"] + d2["B"]) / 6.0 + (2.0 / 3.0) * d3["B"])
                    t += dt
                steps += 1
            s_end = total_mathematical_entropy(st, ca_m, gas)
            rem_total = (s_end - s0) + e_obs - b_tot
            m = _mcs6_metrics(st, setup.mesh, gas)
            row = {
                "case": "MCS6_128x32", "scheme": sc, "integrator": integrator, "cfl": 0.20,
                "steps": steps, "dS": s_end - s0, "E_obs": e_obs, "R_total": rem_total,
                "rel_R": abs(rem_total) / max(abs(e_obs), 1e-30), "max_step_rem": np.nan,
                "max_gamma_dev": max_gam_dev, "L1_rho": m["E_HF"],
            }
            rows.append(row)
            print(f"  [RRK3 MCS-6  {sc:15s} {integrator:7s} CFL=0.20] R_tot={rem_total:+.3e} (rel={row['rel_R']:.2e}) max|gam-1|={max_gam_dev:.2e} E_HF={m['E_HF']:.3e}", flush=True)

    _write_csv(OUT_DIR / "part4c_relaxation_rk3.csv", rows)
    return rows


# =============================================================================
# PART 4D: Non-Normal Linear Spectra on 1:1 Isotropic Grid, q_aa=2.0, and M=10
# =============================================================================

def _find_1d_zero_residual_shock(mach: float, q_aa: float, nx: int, gas: IdealGas) -> tuple[np.ndarray, float]:
    """Find exact zero-residual 1D stationary discrete shock via damped pseudo-time + Newton."""
    mesh = CartesianMesh(nx=nx, ny=1, xlim=(0.0, 1.0), ylim=(0.0, 1.0 / nx))
    pre, post = normal_shock_states(mach, gas)
    bcs = BoundarySet(Boundary("inflow", pre), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    x = (np.arange(nx) + 0.5) * mesh.dx
    wt = 0.5 * (1.0 + np.tanh((x - 0.5) / mesh.dx))
    prim0 = (1.0 - wt[:, None]) * pre + wt[:, None] * post
    u1d = primitive_to_conservative(prim0, gas)[None, ...]

    # 1) Settle via SSP-RK3 pseudo-time marching
    cfl = 0.20 if q_aa <= 2.5 else (0.12 if mach <= 7.0 else 0.05)
    for _ in range(1500):
        dt = nb_cartesian_dt(u1d, mesh.dx, mesh.dy, gas, cfl)
        def _r1d(s):
            p = with_ghost_cells(s, bcs, gas)
            fx = nb_unified_flux(p[1:-1, :-1], p[1:-1, 1:], np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=0.0)
            return -(fx[:, 1:] - fx[:, :-1]) / mesh.dx
        r1 = _r1d(u1d); s1 = u1d + dt * r1
        r2 = _r1d(s1); s2 = 0.75 * u1d + 0.25 * (s1 + dt * r2)
        r3 = _r1d(s2); u1d = (u1d + 2.0 * (s2 + dt * r3)) / 3.0

    # 2) Exact 1D Newton-Raphson with 3-color Jacobian (only 3 components: rho, mx, E since my=0)
    vec = u1d[0][:, [0, 1, 3]].copy()  # (nx, 3)
    def _res3(v3: np.ndarray) -> np.ndarray:
        s4 = np.zeros((1, nx, 4), dtype=np.float64)
        s4[0, :, 0] = v3[:, 0]; s4[0, :, 1] = v3[:, 1]; s4[0, :, 3] = v3[:, 2]
        p = with_ghost_cells(s4, bcs, gas)
        fx = nb_unified_flux(p[1:-1, :-1], p[1:-1, 1:], np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=0.0)
        r4 = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx
        return r4[0][:, [0, 1, 3]]

    res_norm = float(np.max(np.abs(_res3(vec))))
    h_fd = 1.0e-7
    for _it in range(25):
        r0 = _res3(vec)
        res_norm = float(np.max(np.abs(r0)))
        if res_norm < 1.0e-12:
            break
        n3 = 3 * nx
        J = np.zeros((n3, n3), dtype=np.float64)
        scales = np.maximum(np.max(np.abs(vec), axis=0), 1.0)
        for comp in range(3):
            for col in range(3):
                idx = np.arange(col, nx, 3)
                dv = np.zeros_like(vec)
                dv[idx, comp] = h_fd * scales[comp]
                df = (_res3(vec + dv) - _res3(vec - dv)) / (2.0 * h_fd * scales[comp])
                for src in idx:
                    lo, hi = max(0, src - 1), min(nx, src + 2)
                    J[3 * lo : 3 * hi, 3 * src + comp] = df[lo:hi].reshape(-1)
        delta = np.linalg.solve(J, -r0.reshape(-1)).reshape(nx, 3)
        # Backtracking line search
        step = 1.0
        for _ls in range(10):
            cand = vec + step * delta
            s4_c = np.zeros((1, nx, 4), dtype=np.float64)
            s4_c[0, :, 0] = cand[:, 0]; s4_c[0, :, 1] = cand[:, 1]; s4_c[0, :, 3] = cand[:, 2]
            if nb_is_physical(s4_c, gas) and float(np.max(np.abs(_res3(cand)))) < res_norm:
                vec = cand
                break
            step *= 0.5
        else:
            break

    ubar = np.zeros((nx, 4), dtype=np.float64)
    ubar[:, 0] = vec[:, 0]; ubar[:, 1] = vec[:, 1]; ubar[:, 3] = vec[:, 2]
    res_norm = float(np.max(np.abs(_res3(vec))))
    return ubar, res_norm


def _assemble_fourier_jac_general(
    ubar: np.ndarray,
    ny: int,
    mode_l: int,
    q_aa: float,
    q_at: float,
    gas: IdealGas,
    pre_prim: np.ndarray,
    *,
    ylim: tuple[float, float] = (0.0, 1.0),
    h_step: float = 1.0e-8,
) -> np.ndarray:
    nx = ubar.shape[0]
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=ylim)
    bc = BoundarySet(Boundary("inflow", pre_prim), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    base_2d = np.broadcast_to(ubar[None, :, :], (ny, nx, 4)).copy()
    scales = np.maximum(np.max(np.abs(ubar), axis=0), 1.0)
    angle = 2.0 * np.pi * mode_l * np.arange(ny) / ny
    phase_conj = np.exp(-1j * angle)

    def _rhs(st_in: np.ndarray) -> np.ndarray:
        pad = with_ghost_cells(st_in, bc, gas)
        fx = nb_unified_flux(pad[1:-1, :-1], pad[1:-1, 1:], np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at)
        fy = nb_unified_flux(pad[:-1, 1:-1], pad[1:, 1:-1], np.array([0.0, 1.0]), gas, q_aa=q_aa, q_at=q_at)
        return -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

    mat = np.zeros((4 * nx, 4 * nx), dtype=np.complex128)
    factor = 1.0 if mode_l in (0, ny // 2) else 2.0
    carriers = ("cos",) if mode_l in (0, ny // 2) else ("cos", "sin")
    for comp in range(4):
        for color in range(3):
            prof = np.zeros((nx, 4))
            idx = np.arange(color, nx, 3)
            prof[idx, comp] = scales[comp]
            accum = None
            for carrier in carriers:
                wave = np.cos(angle) if carrier == "cos" else np.sin(angle)
                delta = h_step * wave[:, None, None] * prof[None, :, :]
                diff = (_rhs(base_2d + delta) - _rhs(base_2d - delta)) / (2.0 * h_step)
                proj = np.mean(diff * phase_conj[:, None, None], axis=0) / scales[comp]
                col = (factor if carrier == "cos" else 2.0j) * proj
                accum = col if accum is None else 0.5 * (accum + col)
            for src in idx:
                lo, hi = max(0, src - 1), min(nx, src + 2)
                mat[4 * lo : 4 * hi, 4 * src + comp] = accum[lo:hi].reshape(-1)
    return mat


def run_part_4d(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 4D: Non-Normal Linear Spectra on 1:1 Grid, q_aa=2.0, and M=10 ===", flush=True)
    rows = []

    # 1) Frozen M=6 q_aa=3.96 base state on 1:1 isotropic grid (Ly=0.25) vs 1:4 grid (Ly=1.0)
    data = np.load(FROZEN_BASE)
    ubar_m6 = data["Ubar"]
    setup_m6 = case8_case.initial_setup(n=128, ny=32, gas=gas)
    p_m6, p_m6_inv = build_scaled_primitive_transform(ubar_m6, gas, setup_m6)

    # 2) Pareto q_aa=2.0 (M=6) & M=10 (q_aa=3.96) zero-residual base states
    ubar_q2, res_q2 = _find_1d_zero_residual_shock(6.0, 2.0, 128, gas)
    ubar_m10, res_m10 = _find_1d_zero_residual_shock(10.0, 3.96, 128, gas)
    print(f"  [Base states] M=6 q_aa=2.0 res={res_q2:.2e} | M=10 q_aa=3.96 res={res_m10:.2e}", flush=True)

    pre_m6, post_m6 = normal_shock_states(6.0, gas)
    pre_m10, post_m10 = normal_shock_states(10.0, gas)

    def _p_transform(ubar: np.ndarray, pre: np.ndarray, post: np.ndarray):
        nx_ = ubar.shape[0]
        c_pre = float(np.sqrt(gas.gamma * pre[3] / pre[0]))
        sc_ = np.array([float(pre[0]), c_pre, c_pre, float(post[3])], dtype=float)
        pm = np.zeros((4 * nx_, 4 * nx_), dtype=float)
        pinv = np.zeros_like(pm)
        gm1 = gas.gamma - 1.0
        for i in range(nx_):
            rho, mx, my, _ = ubar[i]
            u, v = mx / rho, my / rho
            q2 = u * u + v * v
            jac = np.array([
                [1.0, 0.0, 0.0, 0.0],
                [-u / rho, 1.0 / rho, 0.0, 0.0],
                [-v / rho, 0.0, 1.0 / rho, 0.0],
                [0.5 * gm1 * q2, -gm1 * u, -gm1 * v, gm1],
            ], dtype=float) / sc_[:, None]
            sl = slice(4 * i, 4 * (i + 1))
            pm[sl, sl] = jac
            pinv[sl, sl] = np.linalg.inv(jac)
        return pm, pinv

    p_q2, pinv_q2 = _p_transform(ubar_q2, pre_m6, post_m6)
    p_m10, pinv_m10 = _p_transform(ubar_m10, pre_m10, post_m10)

    configs = [
        ("M6_iso_1to1", 6.0, 3.96, 0.25, ubar_m6, pre_m6, p_m6, p_m6_inv, list(range(0, 17))),
        ("M6_qaa2_1to4", 6.0, 2.0, 1.00, ubar_q2, pre_m6, p_q2, pinv_q2, [0, 2, 4, 6, 7, 8, 9, 10, 12, 16]),
        ("M10_qaa396_1to4", 10.0, 3.96, 1.00, ubar_m10, pre_m10, p_m10, pinv_m10, [0, 2, 4, 6, 7, 8, 9, 10, 12, 16]),
    ]

    for tag, mach, qaa, ly, ubar, pre_p, pm, pinv, modes in configs:
        # Compute M from mode 4 & verify wavenumber independence on mode 8
        j4_0 = _assemble_fourier_jac_general(ubar, 32, 4, qaa, 0.0, gas, pre_p, ylim=(0.0, ly))
        j4_1 = _assemble_fourier_jac_general(ubar, 32, 4, qaa, 0.396, gas, pre_p, ylim=(0.0, ly))
        M_mat = (j4_1 - j4_0) / 0.396
        j8_0 = _assemble_fourier_jac_general(ubar, 32, 8, qaa, 0.0, gas, pre_p, ylim=(0.0, ly))
        j8_1 = _assemble_fourier_jac_general(ubar, 32, 8, qaa, 0.396, gas, pre_p, ylim=(0.0, ly))
        M8 = (j8_1 - j8_0) / 0.396
        m_indep_err = float(np.linalg.norm(M8 - M_mat) / max(np.linalg.norm(M_mat), 1e-30))

        # Verify W_KE M_22 negative semidefiniteness
        m22 = M_mat[2::4, 2::4].real
        w_ke = np.diag(1.0 / ubar[:, 0])
        wm22 = w_ke @ m22
        skew_err = float(np.max(np.abs(wm22 - wm22.T)))
        eigs_wm = np.linalg.eigvalsh(0.5 * (wm22 + wm22.T))
        max_eig_wm = float(np.max(eigs_wm))
        min_eig_wm = float(np.min(eigs_wm))
        print(f"  [Spec {tag:16s}] M_indep={m_indep_err:.2e} skew(W_KE M22)={skew_err:.2e} eig=[{min_eig_wm:.2f}, {max_eig_wm:.2e}]", flush=True)

        for ell in modes:
            j0 = _assemble_fourier_jac_general(ubar, 32, ell, qaa, 0.0, gas, pre_p, ylim=(0.0, ly))
            j1 = j0 + 0.396 * M_mat
            w0, vl0, vr0 = eig(j0, left=True, right=True)
            w1 = np.linalg.eigvals(j1)
            i0 = int(np.argmax(w0.real))
            alpha0 = float(w0[i0].real)
            alpha1 = float(np.max(w1.real))
            d_alpha = alpha1 - alpha0
            r0 = vr0[:, i0]
            l0 = vl0[:, i0]
            # Exact first-order sensitivity (Theorem 4.1 Eq. 4.5)
            sens = float(np.real(np.vdot(l0, M_mat @ r0) / np.vdot(l0, r0)))
            # Primitive condition number kappa_prim(lambda_0)
            rt = pm @ r0
            lt = pinv.T @ l0
            kappa_prim = float((np.linalg.norm(lt) * np.linalg.norm(rt)) / max(abs(np.vdot(lt, rt)), 1e-30))
            # Kinetic-energy Rayleigh quotient
            r0_2 = r0[2::4]
            denom_ke = float(np.real(np.vdot(r0_2, w_ke @ r0_2)))
            ray_ke = float(np.real(np.vdot(r0_2, wm22 @ r0_2)) / denom_ke) if denom_ke > 1e-30 else 0.0
            row = {
                "case": tag, "mach": mach, "q_aa": qaa, "Ly": ly, "ell": ell,
                "ky_dy": 2.0 * math.pi * ell / 32.0,
                "alpha_0": alpha0, "alpha_Du": alpha1, "delta_alpha": d_alpha,
                "dRe_dqat": sens, "kappa_prim": kappa_prim, "rayleigh_ke": ray_ke,
                "m_indep_err": m_indep_err, "max_eig_WkeM22": max_eig_wm,
            }
            rows.append(row)
            if ell in (0, 4, 6, 7, 8, 12, 16):
                print(f"    ell={ell:2d} (ky*dy={row['ky_dy']:.2f}): alpha0={alpha0:+8.3f} dAlpha={d_alpha:+8.4f} sens={sens:+8.4f} kappa={kappa_prim:8.1f} R_KE={ray_ke:+7.3f}", flush=True)

    _write_csv(OUT_DIR / "part4d_nonnormal_spectra_ext.csv", rows)
    return rows


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", type=str, default="4a,4b,4c,4d", help="Comma-separated subset of 4a,4b,4c,4d")
    args = parser.parse_args()
    parts = {p.strip().lower() for p in args.parts.split(",") if p.strip()}
    t0 = time.perf_counter()
    gas = IdealGas(1.4)
    summary_path = OUT_DIR / "dim4_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if "4a" in parts:
        summary["part4a"] = run_part_4a(gas)
    if "4a_curv" in parts:
        summary["part4a_curv"] = run_part_4a_curvilinear(gas)
    if "4b" in parts:
        summary["part4b"] = run_part_4b(gas)
    if "4c" in parts:
        summary["part4c"] = run_part_4c(gas)
    if "4d" in parts:
        summary["part4d"] = run_part_4d(gas)
    summary["wall_total_s"] = time.perf_counter() - t0
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DIM4] DONE parts={sorted(parts)} in {summary['wall_total_s']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
