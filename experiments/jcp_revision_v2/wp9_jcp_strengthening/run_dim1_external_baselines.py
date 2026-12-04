"""WP9 Dimension 1: Modern External Baselines, Original Beccantini (2024) HLLC-TAV,
TAV-Ac Completion, M=10 Cylinder HF8 Forensics, and Single-Core Timings.

Covers:
  1A. MCS-6 (128x32) + Smooth Vortex (64x64, tf=10) for HLLC, Original HLLC-TAV
      (Beccantini 2024, D_TAV1/D_TAV2 & Sensor 2/3), SLAU2 (Kitamura & Shima 2013),
      AUSM+-up (Liou 2006), plus facewise negative-entropy face audit.
  1B. Quirk Perturbed Duct (400x20 & 800x20, delta_y=1e-6, 1e-3, GCL=0) for
      TAV-Ac, HLLC, Original HLLC-TAV, SLAU2, AUSM+-up.
  1C. Mach-10 DMR (480x120 & 960x240, tf=0.2) for HLLC, Original HLLC-TAV, SLAU2.
  1D. Body-Fitted O-Grid Cylinder (64x256 & 96x384, M=3, 6, 10) for TAV-Ac,
      Original HLLC-TAV, SLAU2, and Pareto ES-Ac (q_aa=2.0), plus M=10 HF8 forensics.
  1E. Single-core compiled production timings & max zero-rejection CFL (Table 7 protocol).
"""
from __future__ import annotations

import csv
import json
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

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_cartesian_dt,
    nb_hllemcc_flux,
    nb_is_physical,
    nb_m4b_flux,
    nb_m4j_flux,
    nb_unified_flux,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.wp3a_quirk.run_wp3a_quirk import (
    _extract_front_metrics as quirk_front_metrics,
    moving_shock_states,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.wp3b_high_mach_dmr.run_wp3b_high_mach_and_dmr import (
    DMR_MACH,
    DMR_X0,
    _dmr_spatial_attribution,
    dmr_m10_states,
    dmr_pad_one_layer,
    dmr_shock_x,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.wp3c_curved_cylinder.run_wp3c_curved_cylinder import (
    _ogrid_face_geometry,
    _three_zone_face_masks,
    _track_full_bow_shock,
)
from experiments.jcp_revision_v2.wp9_jcp_strengthening.wp9_kernels import (
    nb_ausm_plus_up_flux,
    nb_hllc_flux,
    nb_hllc_tav_flux,
    nb_slau2_flux,
    nb_tecno2_sg_flux,
    verify_wp9_kernels,
)
from solver.core.entropy import entropy_variables
from solver.fluxes.tecno2_pathway import with_two_ghost_layers
from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.cases import isentropic_vortex as vortex_case
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.curvilinear_fv import curvilinear_initial_timestep
from solver.core.curvilinear_mesh import OGridMesh
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
)
from solver.core.mesh import CartesianMesh
from solver.core.structured_curvilinear_fv import (
    _assemble_face_pairs,
    quirk_1994_mesh,
    structured_curvilinear_timestep,
)
from solver.diagnostics.cylinder import (
    bow_shock_front_diagnostics,
    centerline_bow_shock_metrics,
    upper_lower_symmetry_error,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "dim1_external_baselines"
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


def _eval_flux_2d(kind: str, ul: np.ndarray, ur: np.ndarray, normal: np.ndarray, gas: IdealGas, *, return_diag: bool = False):
    if kind == "ES-Ac":
        return nb_unified_flux(ul, ur, normal, gas, q_aa=3.96, q_at=0.396, return_channels=return_diag)
    if kind == "ES-Ac(3x)":
        return nb_unified_flux(ul, ur, normal, gas, q_aa=3.96, q_at=1.188, return_channels=return_diag)
    if kind == "ES-Ac(qaa2)":
        return nb_unified_flux(ul, ur, normal, gas, q_aa=2.0, q_at=0.396, return_channels=return_diag)
    if kind == "ES-Ac(qaa2,3x)":
        return nb_unified_flux(ul, ur, normal, gas, q_aa=2.0, q_at=1.188, return_channels=return_diag)
    if kind == "TAV-Ac":
        return nb_m4j_flux(ul, ur, normal, gas, q_aa=3.96, c_tav=0.2085, return_channels=return_diag)
    if kind == "TAV-Ac(3x)":
        return nb_m4j_flux(ul, ur, normal, gas, q_aa=3.96, c_tav=0.6243, return_channels=return_diag)
    if kind == "TAV-LinP":
        return nb_m4b_flux(ul, ur, normal, gas, q_aa=3.96, c_tav=0.1575, return_channels=return_diag)
    if kind == "HLLC":
        return nb_hllc_flux(ul, ur, normal, gas, return_pi=return_diag)
    if kind == "HLLC-TAV":
        return nb_hllc_tav_flux(ul, ur, normal, gas, tav_variant=1, sensor_mode=2, return_pi=return_diag)
    if kind == "HLLC-TAV2":
        return nb_hllc_tav_flux(ul, ur, normal, gas, tav_variant=2, sensor_mode=2, return_pi=return_diag)
    if kind == "HLLC-TAV-S3":
        return nb_hllc_tav_flux(ul, ur, normal, gas, tav_variant=1, sensor_mode=3, return_pi=return_diag)
    if kind == "SLAU2":
        return nb_slau2_flux(ul, ur, normal, gas, return_pi=return_diag)
    if kind == "AUSM+-up":
        return nb_ausm_plus_up_flux(ul, ur, normal, gas, ref_mach=0.5, return_pi=return_diag)
    if kind == "HLLEMCC":
        f = nb_hllemcc_flux(ul, ur, normal, gas)
        return (f, None) if return_diag else f
    raise ValueError(f"Unknown scheme: {kind}")


def _cartesian_rhs_and_pi(state: np.ndarray, mesh: CartesianMesh, bcs: BoundarySet, gas: IdealGas, kind: str, *, audit_pi: bool = False):
    if kind in ("TeCNO-2", "TeCNO-2-SG"):
        pad2 = with_two_ghost_layers(state, bcs, gas)
        w2 = entropy_variables(pad2, gas)
        asg = 0.0 if kind == "TeCNO-2" else 25.0
        fx = nb_tecno2_sg_flux(
            pad2[2:-2, 1:-2], pad2[2:-2, 2:-1],
            w2[2:-2, :-3], w2[2:-2, 1:-2], w2[2:-2, 2:-1], w2[2:-2, 3:],
            np.array([1.0, 0.0]), gas, q_aa=3.96, q_at=0.396, alpha_sg=asg, limiter="minmod", return_channels=False,
        )
        fy = nb_tecno2_sg_flux(
            pad2[1:-2, 2:-2], pad2[2:-1, 2:-2],
            w2[:-3, 2:-2], w2[1:-2, 2:-2], w2[2:-1, 2:-2], w2[3:, 2:-2],
            np.array([0.0, 1.0]), gas, q_aa=3.96, q_at=0.396, alpha_sg=asg, limiter="minmod", return_channels=False,
        )
        rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
        return rhs, None, None
    pad = with_ghost_cells(state, bcs, gas)
    nx_vec = np.array([1.0, 0.0])
    ny_vec = np.array([0.0, 1.0])
    if audit_pi and kind != "HLLEMCC":
        fx, dx_info = _eval_flux_2d(kind, pad[1:-1, :-1], pad[1:-1, 1:], nx_vec, gas, return_diag=True)
        fy, dy_info = _eval_flux_2d(kind, pad[:-1, 1:-1], pad[1:, 1:-1], ny_vec, gas, return_diag=True)
    else:
        fx = _eval_flux_2d(kind, pad[1:-1, :-1], pad[1:-1, 1:], nx_vec, gas, return_diag=False)
        fy = _eval_flux_2d(kind, pad[:-1, 1:-1], pad[1:, 1:-1], ny_vec, gas, return_diag=False)
        dx_info = dy_info = None
    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
    return rhs, dx_info, dy_info


def _mcs6_metrics(state: np.ndarray, mesh: CartesianMesh, gas: IdealGas) -> dict[str, float]:
    prim = conservative_to_primitive(state, gas)
    rho = prim[..., 0]
    p = prim[..., 3]
    ny, nx = rho.shape
    x = (np.arange(nx) + 0.5) * mesh.dx
    p_pre = 1.0
    p_post = 1.0 + 2.0 * gas.gamma * (36.0 - 1.0) / (gas.gamma + 1.0)
    p_norm = (p - p_pre) / (p_post - p_pre)
    x50s, ws = [], []
    for j in range(ny):
        pj = p_norm[j]
        def _cross(val: float) -> float:
            idx = np.flatnonzero((pj[:-1] - val) * (pj[1:] - val) <= 0.0)
            if idx.size == 0:
                return float("nan")
            k = int(idx[np.argmax(np.abs(pj[idx + 1] - pj[idx]))])
            d = pj[k + 1] - pj[k]
            return float(x[k] + (val - pj[k]) * mesh.dx / d) if d != 0.0 else float(x[k])
        x10, x50, x90 = _cross(0.1), _cross(0.5), _cross(0.9)
        x50s.append(x50)
        ws.append(abs(x90 - x10))
    x50_arr = np.asarray(x50s)
    front_rms = float(np.std(x50_arr - np.mean(x50_arr)))
    fft_c = np.fft.rfft(x50_arr) / ny
    e_hf = float(np.sum(np.abs(fft_c[5:]) ** 2))
    return {
        "Ws": float(np.nanmean(ws)),
        "Ws_cells": float(np.nanmean(ws) / mesh.dx),
        "front_rms": front_rms,
        "E_HF": e_hf,
        "rho_min": float(np.min(rho)),
        "p_min": float(np.min(p)),
    }


# =============================================================================
# PART 1A: MCS-6 + Smooth Vortex (Original Beccantini HLLC-TAV, SLAU2, AUSM+-up)
# =============================================================================

def run_part_1a(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 1A: MCS-6 (128x32) & Smooth Vortex (64x64, tf=10) ===", flush=True)
    setup = case8_case.initial_setup(n=128, ny=32, gas=gas)
    proto = case8_case.locked_protocol()
    dt_lock = float(proto["dt"])
    steps_lock = int(proto["steps"])
    dx, dy = setup.mesh.dx, setup.mesh.dy

    vmesh, vstate0 = vortex_case.initial_state(n=64, gas=gas)
    vbcs = BoundarySet(Boundary("periodic"), Boundary("periodic"), Boundary("periodic"), Boundary("periodic"))
    vexact = vortex_case.exact_fields(vmesh, 10.0, gas)

    schemes = ["ES-Ac", "TAV-Ac", "TAV-LinP", "HLLC", "HLLC-TAV", "HLLC-TAV2", "HLLC-TAV-S3", "SLAU2", "AUSM+-up", "HLLEMCC"]
    rows = []
    for name in schemes:
        # 1) MCS-6 locked protocol
        st = setup.state.copy()
        neg_faces_total = 0
        faces_total = 0
        min_pi_face = 0.0
        e_tot = 0.0
        e_tan = 0.0
        e_tan_shock = 0.0
        ok = True
        x_f = np.arange(setup.mesh.nx + 1) * dx
        y_c = (np.arange(setup.mesh.ny) + 0.5) * dy
        xs_ref = 0.5 + 0.0125 * np.sin(8.0 * np.pi * y_c)
        x_mask = np.abs(x_f[None, :] - xs_ref[:, None]) <= 0.08
        x_c = (np.arange(setup.mesh.nx) + 0.5) * dx
        y_f = np.arange(setup.mesh.ny + 1) * dy
        xs_yf = 0.5 + 0.0125 * np.sin(8.0 * np.pi * y_f)
        y_mask = np.abs(x_c[None, :] - xs_yf[:, None]) <= 0.08

        for step in range(steps_lock):
            r1, dx1, dy1 = _cartesian_rhs_and_pi(st, setup.mesh, setup.boundaries, gas, name, audit_pi=True)
            u1 = st + dt_lock * r1
            if not nb_is_physical(u1, gas):
                ok = False
                break
            r2, dx2, dy2 = _cartesian_rhs_and_pi(u1, setup.mesh, setup.boundaries, gas, name, audit_pi=True)
            u2 = 0.75 * st + 0.25 * (u1 + dt_lock * r2)
            if not nb_is_physical(u2, gas):
                ok = False
                break
            r3, dx3, dy3 = _cartesian_rhs_and_pi(u2, setup.mesh, setup.boundaries, gas, name, audit_pi=True)
            st = (st + 2.0 * (u2 + dt_lock * r3)) / 3.0
            if not nb_is_physical(st, gas):
                ok = False
                break

            if dx1 is not None:
                for wi, (dxi, dyi) in zip(SSPRK3_W, ((dx1, dy1), (dx2, dy2), (dx3, dy3))):
                    if "pi_total" in dxi:
                        px, py = dxi["pi_total"], dyi["pi_total"]
                    else:
                        px = dxi["pi_bg"] + dxi["pi_aa"] + dxi["pi_at"]
                        py = dyi["pi_bg"] + dyi["pi_aa"] + dyi["pi_at"]
                    e_tot += dt_lock * wi * (dy * float(np.sum(px[:, 1:-1])) + dx * float(np.sum(py[1:-1, :])))
                    if step % 10 == 0:
                        neg_faces_total += int(np.count_nonzero(px[:, 1:-1] < -1e-13)) + int(np.count_nonzero(py[1:-1, :] < -1e-13))
                        faces_total += int(px[:, 1:-1].size + py[1:-1, :].size)
                        min_pi_face = min(min_pi_face, float(np.min(px[:, 1:-1])), float(np.min(py[1:-1, :])))
                    if "pi_at" in dxi:
                        ptx, pty = dxi["pi_at"], dyi["pi_at"]
                        e_tan += dt_lock * wi * (dy * float(np.sum(ptx[:, 1:-1])) + dx * float(np.sum(pty[1:-1, :])))
                        e_tan_shock += dt_lock * wi * (dy * float(np.sum(ptx[:, 1:-1][x_mask[:, 1:-1]])) + dx * float(np.sum(pty[1:-1, :][y_mask[1:-1, :]])))
                    elif "pi_tav" in dxi:
                        ptx, pty = dxi["pi_tav"], dyi["pi_tav"]
                        e_tan += dt_lock * wi * (dy * float(np.sum(ptx[:, 1:-1])) + dx * float(np.sum(pty[1:-1, :])))
                        e_tan_shock += dt_lock * wi * (dy * float(np.sum(ptx[:, 1:-1][x_mask[:, 1:-1]])) + dx * float(np.sum(pty[1:-1, :][y_mask[1:-1, :]])))

        m_mcs = _mcs6_metrics(st, setup.mesh, gas) if ok else {"Ws": np.nan, "Ws_cells": np.nan, "front_rms": np.nan, "E_HF": np.nan, "rho_min": np.nan, "p_min": np.nan}
        neg_pct = 100.0 * neg_faces_total / max(1, faces_total)
        lam_s = 100.0 * e_tan_shock / e_tan if e_tan > 1e-30 else np.nan

        # 2) Smooth Vortex (64^2, tf=10, CFL=0.25)
        vst = vstate0.copy()
        vt = 0.0
        ve_tot = 0.0
        ve_tan = 0.0
        vneg = 0
        vtot_f = 0
        vdx, vdy = vmesh.dx, vmesh.dy
        vstep = 0
        while vt < 10.0 - 1e-12:
            dt_v = min(nb_cartesian_dt(vst, vdx, vdy, gas, 0.25), 10.0 - vt)
            vr1, vdx1, vdy1 = _cartesian_rhs_and_pi(vst, vmesh, vbcs, gas, name, audit_pi=True)
            vu1 = vst + dt_v * vr1
            vr2, vdx2, vdy2 = _cartesian_rhs_and_pi(vu1, vmesh, vbcs, gas, name, audit_pi=True)
            vu2 = 0.75 * vst + 0.25 * (vu1 + dt_v * vr2)
            vr3, vdx3, vdy3 = _cartesian_rhs_and_pi(vu2, vmesh, vbcs, gas, name, audit_pi=True)
            vst = (vst + 2.0 * (vu2 + dt_v * vr3)) / 3.0
            vt += dt_v
            vstep += 1
            if vdx1 is not None:
                for wi, (dxi, dyi) in zip(SSPRK3_W, ((vdx1, vdy1), (vdx2, vdy2), (vdx3, vdy3))):
                    if "pi_total" in dxi:
                        px, py = dxi["pi_total"], dyi["pi_total"]
                    else:
                        px = dxi["pi_bg"] + dxi["pi_aa"] + dxi["pi_at"]
                        py = dyi["pi_bg"] + dyi["pi_aa"] + dyi["pi_at"]
                    # Periodic domain: unique faces are [:, :-1] in x and [:-1, :] in y
                    ve_tot += dt_v * wi * (vdy * float(np.sum(px[:, :-1])) + vdx * float(np.sum(py[:-1, :])))
                    if vstep % 10 == 0:
                        vneg += int(np.count_nonzero(px[:, :-1] < -1e-13)) + int(np.count_nonzero(py[:-1, :] < -1e-13))
                        vtot_f += int(px[:, :-1].size + py[:-1, :].size)
                    if "pi_at" in dxi:
                        ve_tan += dt_v * wi * (vdy * float(np.sum(dxi["pi_at"][:, :-1])) + vdx * float(np.sum(dyi["pi_at"][:-1, :])))
                    elif "pi_tav" in dxi:
                        ve_tan += dt_v * wi * (vdy * float(np.sum(dxi["pi_tav"][:, :-1])) + vdx * float(np.sum(dyi["pi_tav"][:-1, :])))

        vprim = conservative_to_primitive(vst, gas)
        vl1_rho = float(np.mean(np.abs(vprim[..., 0] - vexact["rho"])))
        vl2_u = float(np.sqrt(np.mean((vprim[..., 1] - vexact["u"]) ** 2)))
        vneg_pct = 100.0 * vneg / max(1, vtot_f)

        row = {
            "scheme": name,
            "mcs6_ok": ok,
            "mcs6_Ws": m_mcs["Ws"],
            "mcs6_Ws_cells": m_mcs["Ws_cells"],
            "mcs6_front_rms": m_mcs["front_rms"],
            "mcs6_E_HF": m_mcs["E_HF"],
            "mcs6_rho_min": m_mcs["rho_min"],
            "mcs6_E_total": e_tot,
            "mcs6_E_tan": e_tan,
            "mcs6_Lambda_s_pct": lam_s,
            "mcs6_neg_faces_pct": neg_pct,
            "mcs6_min_pi": min_pi_face,
            "vortex_L1_rho": vl1_rho,
            "vortex_L2_u": vl2_u,
            "vortex_E_total": ve_tot,
            "vortex_E_tan": ve_tan,
            "vortex_neg_faces_pct": vneg_pct,
        }
        rows.append(row)
        print(
            f"  [{name:12s}] MCS6: Ws={row['mcs6_Ws']:.5f}, E_HF={row['mcs6_E_HF']:.3e}, "
            f"neg={neg_pct:5.2f}%, Etan={e_tan:.3e} (Ls={lam_s:6.2f}%) | "
            f"Vortex: L1={vl1_rho:.3e}, Etan={ve_tan:.3e}, neg={vneg_pct:5.2f}%",
            flush=True,
        )

    # Add relative vortex leakage vs ES-Ac
    ref_vtan = next(r["vortex_E_tan"] for r in rows if r["scheme"] == "ES-Ac")
    for r in rows:
        r["vortex_leak_vs_ESAc"] = r["vortex_E_tan"] / ref_vtan if r["vortex_E_tan"] > 0 else 0.0
    _write_csv(OUT_DIR / "part1a_mcs6_and_vortex.csv", rows)
    return rows


# =============================================================================
# PART 1B: Quirk Perturbed Duct (400x20 & 800x20, delta_y=1e-6 & 1e-3)
# =============================================================================

def _run_quirk_one(nx: int, delta_y: float, kind: str, gas: IdealGas) -> dict[str, object]:
    ny = 20
    final_time = 55.0 if nx == 400 else 115.0
    mesh = quirk_1994_mesh(nx=nx, ny=ny, xlim=(0.0, float(nx)), ylim=(0.0, float(ny)), delta_y=delta_y)
    pre, post, shock_speed = moving_shock_states(6.0, gas)
    u_pre = primitive_to_conservative(pre, gas)
    u_post = primitive_to_conservative(post, gas)
    bcs = BoundarySet(Boundary("inflow", post), Boundary("outflow"), Boundary("slip_wall"), Boundary("slip_wall"))

    x0 = 20.0
    state = np.where((mesh.cell_centers[..., 0] < x0)[..., None], u_post, u_pre).copy()
    cfl = 0.35 if kind in ("ES-Ac", "TAV-Ac") else 0.40

    t = 0.0
    steps = 0
    rejections = 0
    dt_try = None
    e_tan = 0.0
    e_tan_shock = 0.0
    neg_faces = 0
    tot_faces = 0
    status = "COMPLETED"
    areas = mesh.areas[..., None]

    while t < final_time - 1e-12 and steps < 25000:
        dt_cap = min(structured_curvilinear_timestep(state, mesh, gas, cfl), final_time - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        accepted = False
        x_s_ref = x0 + shock_speed * t
        xi_mask = np.abs(mesh.xi_face_centers[..., 0] - x_s_ref) <= 12.0
        eta_mask = np.abs(mesh.eta_face_centers[..., 0] - x_s_ref) <= 12.0

        def _rhs_curv(st_in: np.ndarray, track: bool):
            xi_l, xi_r, eta_l, eta_r = _assemble_face_pairs(st_in, mesh, bcs, gas)
            if track and kind != "HLLEMCC":
                xi_f, xi_d = _eval_flux_2d(kind, xi_l, xi_r, mesh.xi_face_normals, gas, return_diag=True)
                eta_f, eta_d = _eval_flux_2d(kind, eta_l, eta_r, mesh.eta_face_normals, gas, return_diag=True)
            else:
                xi_f = _eval_flux_2d(kind, xi_l, xi_r, mesh.xi_face_normals, gas, return_diag=False)
                eta_f = _eval_flux_2d(kind, eta_l, eta_r, mesh.eta_face_normals, gas, return_diag=False)
                xi_d = eta_d = None
            xi_fl = xi_f * mesh.xi_face_lengths[..., None]
            eta_fl = eta_f * mesh.eta_face_lengths[..., None]
            rhs = -(xi_fl[:, 1:] - xi_fl[:, :-1] + eta_fl[1:, :] - eta_fl[:-1, :]) / areas
            return rhs, xi_d, eta_d

        for _ in range(20):
            try:
                track = (kind in ("ES-Ac", "TAV-Ac", "HLLC-TAV")) or (steps % 25 == 0)
                r1, xd1, ed1 = _rhs_curv(state, track)
                u1 = state + dt * r1
                if not nb_is_physical(u1, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                r2, xd2, ed2 = _rhs_curv(u1, track)
                u2 = 0.75 * state + 0.25 * (u1 + dt * r2)
                if not nb_is_physical(u2, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                r3, xd3, ed3 = _rhs_curv(u2, track)
                u3 = (state + 2.0 * (u2 + dt * r3)) / 3.0
                if not nb_is_physical(u3, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                state = u3
                t += dt
                steps += 1
                dt_try = min(dt_cap, 1.25 * dt)
                accepted = True
                if track and xd1 is not None:
                    for wi, (xd, ed) in zip(SSPRK3_W, ((xd1, ed1), (xd2, ed2), (xd3, ed3))):
                        if "pi_at" in xd:
                            e_tan += dt * wi * (float(np.sum(mesh.xi_face_lengths * xd["pi_at"])) + float(np.sum(mesh.eta_face_lengths * ed["pi_at"])))
                            e_tan_shock += dt * wi * (float(np.sum(mesh.xi_face_lengths[xi_mask] * xd["pi_at"][xi_mask])) + float(np.sum(mesh.eta_face_lengths[eta_mask] * ed["pi_at"][eta_mask])))
                        elif "pi_tav" in xd:
                            e_tan += dt * wi * (float(np.sum(mesh.xi_face_lengths * xd["pi_tav"])) + float(np.sum(mesh.eta_face_lengths * ed["pi_tav"])))
                            e_tan_shock += dt * wi * (float(np.sum(mesh.xi_face_lengths[xi_mask] * xd["pi_tav"][xi_mask])) + float(np.sum(mesh.eta_face_lengths[eta_mask] * ed["pi_tav"][eta_mask])))
                        if steps % 25 == 0 and "pi_total" in xd:
                            neg_faces += int(np.count_nonzero(xd["pi_total"] < -1e-13)) + int(np.count_nonzero(ed["pi_total"] < -1e-13))
                            tot_faces += int(xd["pi_total"].size + ed["pi_total"].size)
                break
            except Exception:
                dt *= 0.5
                rejections += 1
        if not accepted:
            status = "POSITIVITY_BREAKDOWN"
            break

    m = quirk_front_metrics(state, mesh, gas, pre, post)
    prim = conservative_to_primitive(state, gas)
    lam_s = 100.0 * e_tan_shock / e_tan if e_tan > 1e-30 else np.nan
    neg_pct = 100.0 * neg_faces / max(1, tot_faces) if tot_faces > 0 else 0.0
    row = {
        "grid": f"{nx}x{ny}",
        "delta_y": delta_y,
        "scheme": kind,
        "status": status,
        "steps": steps,
        "rejections": rejections,
        "delta_y_rho": m["y_span_rho"],
        "max_abs_v": m["max_abs_v"],
        "front_rms_cells": m["front_rms_cells"],
        "Ws_cells": m["shock_width_10_90_cells"],
        "rho_min": float(np.min(prim[..., 0])),
        "E_tan": e_tan,
        "Lambda_s_pct": lam_s,
        "neg_faces_pct": neg_pct,
    }
    print(
        f"  [Quirk {nx}x20 dy={delta_y:.0e} {kind:10s}] {status:10s} dy_rho={row['delta_y_rho']:.3e} "
        f"max|v|={row['max_abs_v']:.3e} RMS={row['front_rms_cells']:.3e} Ws={row['Ws_cells']:.2f} "
        f"Etan={e_tan:.3e} (Ls={lam_s:7.3f}%) neg={neg_pct:.2f}%",
        flush=True,
    )
    return row


def run_part_1b(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 1B: Quirk Perturbed Duct (400x20 & 800x20) ===", flush=True)
    jobs = [
        (400, 1e-6, "TAV-Ac"),
        (400, 1e-6, "HLLC"),
        (400, 1e-6, "HLLC-TAV"),
        (400, 1e-6, "SLAU2"),
        (400, 1e-3, "TAV-Ac"),
        (400, 1e-3, "HLLC"),
        (400, 1e-3, "HLLC-TAV"),
        (400, 1e-3, "SLAU2"),
        (400, 1e-3, "AUSM+-up"),
        (800, 1e-3, "TAV-Ac"),
        (800, 1e-3, "HLLC-TAV"),
        (800, 1e-3, "SLAU2"),
    ]
    rows = [_run_quirk_one(nx, dy, sc, gas) for nx, dy, sc in jobs]
    _write_csv(OUT_DIR / "part1b_quirk_baselines.csv", rows)
    return rows


# =============================================================================
# PART 1C: Mach-10 DMR (480x120 & 960x240)
# =============================================================================

def _run_dmr_one(nx: int, ny: int, kind: str, gas: IdealGas) -> dict[str, object]:
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 4.0), ylim=(0.0, 1.0))
    pre, post = dmr_m10_states(gas)
    u_pre = primitive_to_conservative(pre, gas)
    u_post = primitive_to_conservative(post, gas)
    x = (np.arange(nx) + 0.5) * mesh.dx
    y = (np.arange(ny) + 0.5) * mesh.dy
    X, Y = np.meshgrid(x, y)
    state = np.where((X < dmr_shock_x(Y, 0.0))[..., None], u_post, u_pre).copy()

    final_time = 0.20
    cfl = 0.35
    t = 0.0
    steps = 0
    rejections = 0
    dt_try = None
    status = "COMPLETED"
    t0 = time.perf_counter()

    def _rhs_dmr(st_in: np.ndarray, t_cur: float):
        gh = dmr_pad_one_layer(st_in, mesh, gas, pre, post, u_post, t_cur)
        fx = _eval_flux_2d(kind, gh[1:-1, :-1], gh[1:-1, 1:], np.array([1.0, 0.0]), gas, return_diag=False)
        fy = _eval_flux_2d(kind, gh[:-1, 1:-1], gh[1:, 1:-1], np.array([0.0, 1.0]), gas, return_diag=False)
        return -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

    while t < final_time - 1e-12 and steps < 20000:
        dt_cap = min(nb_cartesian_dt(state, mesh.dx, mesh.dy, gas, cfl), final_time - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        accepted = False
        for _ in range(20):
            try:
                r1 = _rhs_dmr(state, t)
                u1 = state + dt * r1
                if not nb_is_physical(u1, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                r2 = _rhs_dmr(u1, t + dt)
                u2 = 0.75 * state + 0.25 * (u1 + dt * r2)
                if not nb_is_physical(u2, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                r3 = _rhs_dmr(u2, t + 0.5 * dt)
                u3 = (state + 2.0 * (u2 + dt * r3)) / 3.0
                if not nb_is_physical(u3, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                state = u3
                t += dt
                steps += 1
                dt_try = min(dt_cap, 1.25 * dt)
                accepted = True
                break
            except Exception:
                dt *= 0.5
                rejections += 1
        if not accepted:
            status = "POSITIVITY_BREAKDOWN"
            break

    wall_s = time.perf_counter() - t0
    prim = conservative_to_primitive(state, gas)
    # Audit final-state facewise entropy production & 4-region attribution
    gh = dmr_pad_one_layer(state, mesh, gas, pre, post, u_post, t)
    _, dx_d = _eval_flux_2d(kind, gh[1:-1, :-1], gh[1:-1, 1:], np.array([1.0, 0.0]), gas, return_diag=True)
    _, dy_d = _eval_flux_2d(kind, gh[:-1, 1:-1], gh[1:, 1:-1], np.array([0.0, 1.0]), gas, return_diag=True)
    neg_pct = 0.0
    if dx_d is not None and "pi_total" in dx_d:
        neg_pct = 100.0 * (
            int(np.count_nonzero(dx_d["pi_total"][:, 1:-1] < -1e-13))
            + int(np.count_nonzero(dy_d["pi_total"][1:-1, :] < -1e-13))
        ) / (dx_d["pi_total"][:, 1:-1].size + dy_d["pi_total"][1:-1, :].size)
    zeros = np.zeros((ny, nx))
    cell_at = zeros.copy()
    if dx_d is not None and "pi_tav" in dx_d:
        px, py = dx_d["pi_tav"], dy_d["pi_tav"]
        cell_at = 0.5 * mesh.dy * (px[:, :-1] + px[:, 1:]) + 0.5 * mesh.dx * (py[:-1, :] + py[1:, :])
    attr = _dmr_spatial_attribution(state, mesh, gas, zeros, zeros, cell_at, t)

    # Save 480x120 fields for plotting if needed
    if nx == 480:
        np.savez_compressed(OUT_DIR / f"dmr_{nx}x{ny}_{kind.replace('+', 'p')}.npz", rho=prim[..., 0], p=prim[..., 3])

    row = {
        "grid": f"{nx}x{ny}",
        "scheme": kind,
        "status": status,
        "t_end": t,
        "steps": steps,
        "rejections": rejections,
        "wall_s": wall_s,
        "rho_min": float(np.min(prim[..., 0])),
        "x_stem": float(attr["x_stem_foot"]),
        "kink_cells": float(attr["stem_kink_rms_cells"]),
        "neg_faces_pct": neg_pct,
        "tav_oblique_pct": 100.0 * float(attr.get("at_share_oblique", np.nan)),
        "tav_stem_pct": 100.0 * float(attr.get("at_share_stem", np.nan)),
        "tav_slip_pct": 100.0 * float(attr.get("at_share_slip", np.nan)),
        "tav_smooth_pct": 100.0 * float(attr.get("at_share_smooth", np.nan)),
    }
    print(
        f"  [DMR {nx}x{ny} {kind:10s}] {status:10s} steps={steps:4d} wall={wall_s:6.1f}s "
        f"rho_min={row['rho_min']:.4f} x_stem={row['x_stem']:.3f} kink={row['kink_cells']:.3f} "
        f"neg={neg_pct:.2f}%",
        flush=True,
    )
    return row


def run_part_1c(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 1C: Mach-10 DMR (480x120 & 960x240) ===", flush=True)
    jobs = [
        (480, 120, "HLLC"),
        (480, 120, "HLLC-TAV"),
        (480, 120, "SLAU2"),
        (960, 240, "HLLC-TAV"),
        (960, 240, "SLAU2"),
    ]
    rows = [_run_dmr_one(nx, ny, sc, gas) for nx, ny, sc in jobs]
    _write_csv(OUT_DIR / "part1c_dmr_baselines.csv", rows)
    return rows


# =============================================================================
# PART 1D: O-Grid Cylinder (64x256 & 96x384, M=3, 6, 10) + M=10 HF8 Forensics
# =============================================================================

def _run_cylinder_one(nr: int, ntheta: int, mach: float, kind: str, gas: IdealGas) -> dict[str, object]:
    mesh = OGridMesh(nr=nr, ntheta=ntheta)
    geom = _ogrid_face_geometry(mesh)
    farfield = np.array([1.0, mach * np.sqrt(gas.gamma), 0.0, 1.0], dtype=np.float64)
    u_far = primitive_to_conservative(farfield, gas)
    u_outer_row = np.broadcast_to(u_far, (ntheta, 4)).copy()
    state = np.broadcast_to(u_far, (nr, ntheta, 4)).copy()

    final_time = 2.0 * (3.0 / mach)
    cfl = 0.25
    areas = mesh.areas[..., None]
    t = 0.0
    steps = 0
    rejections = 0
    dt_try = None
    status = "COMPLETED"
    t0 = time.perf_counter()

    def _rhs_cyl(st_in: np.ndarray):
        inner_ghost = reflect_slip_state(st_in[0], geom["v_in"], gas)
        f_in = _eval_flux_2d(kind, st_in[0], inner_ghost, geom["n_in"], gas) * geom["len_in"][..., None]
        f_rad = _eval_flux_2d(kind, st_in[:-1], st_in[1:], geom["n_rad"], gas) * geom["len_rad"][..., None]
        f_out = _eval_flux_2d(kind, st_in[-1], u_outer_row, geom["n_out"], gas) * geom["len_out"][..., None]
        f_th = _eval_flux_2d(kind, st_in, np.roll(st_in, 1, axis=1), geom["n_th"], gas) * geom["len_th"][..., None]
        rhs = np.zeros_like(st_in)
        rhs[0] -= f_in / areas[0]
        rhs[:-1] -= f_rad / areas[:-1]
        rhs[1:] += f_rad / areas[1:]
        rhs[-1] -= f_out / areas[-1]
        rhs -= f_th / areas
        rhs += np.roll(f_th, -1, axis=1) / areas
        return rhs

    while t < final_time - 1e-12 and steps < 40000:
        dt_cap = min(curvilinear_initial_timestep(state, mesh, gas, cfl), final_time - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        accepted = False
        for _ in range(20):
            try:
                r1 = _rhs_cyl(state)
                u1 = state + dt * r1
                if not nb_is_physical(u1, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                r2 = _rhs_cyl(u1)
                u2 = 0.75 * state + 0.25 * (u1 + dt * r2)
                if not nb_is_physical(u2, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                r3 = _rhs_cyl(u2)
                u3 = (state + 2.0 * (u2 + dt * r3)) / 3.0
                if not nb_is_physical(u3, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                state = u3
                t += dt
                steps += 1
                dt_try = min(dt_cap, 1.25 * dt)
                accepted = True
                break
            except Exception:
                dt *= 0.5
                rejections += 1
        if not accepted:
            status = "POSITIVITY_BREAKDOWN"
            break

    wall_s = time.perf_counter() - t0
    prim = conservative_to_primitive(state, gas)
    rho_min = float(np.min(prim[..., 0]))
    p_min = float(np.min(prim[..., 3]))

    if status == "COMPLETED":
        cl = centerline_bow_shock_metrics(state, mesh, gas)
        fd = bow_shock_front_diagnostics(state, mesh, gas, far_pressure=1.0)
        sym = upper_lower_symmetry_error(state)
        bow = _track_full_bow_shock(state, mesh, gas, far_p=1.0)
        masks = _three_zone_face_masks(geom, bow)

        # Evaluate final-state facewise 3-zone attribution & negative-entropy faces
        inner_ghost = reflect_slip_state(state[0], geom["v_in"], gas)
        _, c_in = _eval_flux_2d(kind, state[0], inner_ghost, geom["n_in"], gas, return_diag=True)
        _, c_rad = _eval_flux_2d(kind, state[:-1], state[1:], geom["n_rad"], gas, return_diag=True)
        _, c_out = _eval_flux_2d(kind, state[-1], u_outer_row, geom["n_out"], gas, return_diag=True)
        _, c_th = _eval_flux_2d(kind, state, np.roll(state, 1, axis=1), geom["n_th"], gas, return_diag=True)

        stag_pct = ob_pct = post_pct = np.nan
        neg_pct = 0.0
        if c_in is not None:
            if "pi_total" in c_in:
                n_neg = sum(int(np.count_nonzero(c["pi_total"] < -1e-13)) for c in (c_in, c_rad, c_out, c_th))
                n_all = sum(int(c["pi_total"].size) for c in (c_in, c_rad, c_out, c_th))
                neg_pct = 100.0 * n_neg / n_all
            key_t = "pi_at" if "pi_at" in c_in else ("pi_tav" if "pi_tav" in c_in else None)
            if key_t is not None:
                z_tot = {"stag": 0.0, "oblique": 0.0, "post": 0.0}
                for fn_key, ch, ln in (("in", c_in, geom["len_in"]), ("rad", c_rad, geom["len_rad"]), ("out", c_out, geom["len_out"]), ("th", c_th, geom["len_th"])):
                    w_at = ln * ch[key_t]
                    for z in ("stag", "oblique", "post"):
                        z_tot[z] += float(np.sum(w_at[masks[fn_key][z]]))
                s_all = z_tot["stag"] + z_tot["oblique"] + z_tot["post"]
                if s_all > 1e-30:
                    stag_pct = 100.0 * z_tot["stag"] / s_all
                    ob_pct = 100.0 * z_tot["oblique"] / s_all
                    post_pct = 100.0 * z_tot["post"] / s_all

        # Compute threshold-free radial pressure-gradient centroid roughness (HF8_grad) on the exact same 8 rays!
        polar_angles = np.arctan2(mesh.cell_centers[0, :, 1], mesh.cell_centers[0, :, 0])
        target_angles = np.pi + np.linspace(-np.deg2rad(12.0), np.deg2rad(12.0), 8)
        ray_idx = np.array([int(np.argmin(np.abs(np.angle(np.exp(1j * (polar_angles - tg)))))) for tg in target_angles])
        r_1d = np.linalg.norm(mesh.cell_centers[:, 0], axis=-1)
        p_field = prim[..., 3]
        r_cent = np.empty(8)
        sp_cent = np.empty(8)
        for k_i, ridx in enumerate(ray_idx):
            pk = p_field[:, ridx]
            dp_pos = np.maximum(pk[:-1] - pk[1:], 0.0)
            r_mid = 0.5 * (r_1d[:-1] + r_1d[1:])
            # Restrict to outer compressive band (p > 1.05)
            band = pk[:-1] > 1.05
            w_p = dp_pos * band
            r_cent[k_i] = float(np.sum(w_p * r_mid) / np.sum(w_p))
            up = int(np.searchsorted(r_1d, r_cent[k_i], side="right"))
            lo = min(max(up - 1, 0), r_1d.size - 2)
            sp_cent[k_i] = float(r_1d[lo + 1] - r_1d[lo])
        ang_u = np.unwrap(polar_angles[ray_idx])
        res_c = r_cent - np.polyval(np.polyfit(ang_u, r_cent, 2), ang_u)
        hp_c = res_c[1:-1] - 0.5 * (res_c[:-2] + res_c[2:])
        hf8_grad = float(np.sqrt(np.mean((hp_c / sp_cent[1:-1]) ** 2)))

        d_stag = float(cl["standoff_distance"])
        ws = float(cl["shock_width_10_90"])
        hf8 = float(fd["rms_local_radial_cells"])
        sym_err = float(sym)
    else:
        d_stag = ws = hf8 = hf8_grad = sym_err = stag_pct = ob_pct = post_pct = neg_pct = np.nan

    row = {
        "grid": f"{nr}x{ntheta}",
        "mach": mach,
        "scheme": kind,
        "status": status,
        "steps": steps,
        "rejections": rejections,
        "wall_s": wall_s,
        "d_stag": d_stag,
        "Ws": ws,
        "HF8": hf8,
        "HF8_grad_centroid": hf8_grad,
        "sym_err": sym_err,
        "rho_min": rho_min,
        "p_min": p_min,
        "Omega_bow_pct": stag_pct + ob_pct if np.isfinite(stag_pct) else np.nan,
        "Omega_stag_pct": stag_pct,
        "Omega_post_pct": post_pct,
        "neg_faces_pct": neg_pct,
    }
    print(
        f"  [Cyl {nr}x{ntheta} M={mach:4.1f} {kind:14s}] {status:9s} dstag={d_stag:.4f} Ws={ws:.4f} "
        f"HF8={hf8:.5f} (grad={hf8_grad:.5f}) rho_min={rho_min:.4f} post={post_pct:5.2f}% neg={neg_pct:.2f}%",
        flush=True,
    )
    return row


def _cyl_worker(args: tuple[int, int, float, str]) -> dict[str, object]:
    nr, nt, m, sc = args
    return _run_cylinder_one(nr, nt, m, sc, IdealGas(1.4))


def run_part_1d(gas: IdealGas) -> list[dict[str, object]]:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    print("\n=== PART 1D: O-Grid Cylinder (64x256 & 96x384, M=3, 6, 10) + M=10 HF8 Forensics (6-worker parallel) ===", flush=True)
    jobs = [
        # 64x256 M=3
        (64, 256, 3.0, "TAV-Ac"),
        (64, 256, 3.0, "HLLC-TAV"),
        (64, 256, 3.0, "SLAU2"),
        # 64x256 M=6
        (64, 256, 6.0, "TAV-Ac"),
        (64, 256, 6.0, "HLLC-TAV"),
        (64, 256, 6.0, "SLAU2"),
        (64, 256, 6.0, "ES-Ac(qaa2)"),
        # 64x256 M=10 + HF8 forensics (incl. HLLEMCC & ES-Ac for grad-centroid cross-check)
        (64, 256, 10.0, "TAV-Ac"),
        (64, 256, 10.0, "HLLC-TAV"),
        (64, 256, 10.0, "SLAU2"),
        (64, 256, 10.0, "HLLEMCC"),
        (64, 256, 10.0, "ES-Ac"),
        (64, 256, 10.0, "ES-Ac(qaa2)"),
        (64, 256, 10.0, "ES-Ac(qaa2,3x)"),
        # 96x384 M=6 & M=10
        (96, 384, 6.0, "TAV-Ac"),
        (96, 384, 6.0, "HLLC-TAV"),
        (96, 384, 6.0, "SLAU2"),
        (96, 384, 10.0, "TAV-Ac"),
        (96, 384, 10.0, "HLLC-TAV"),
        (96, 384, 10.0, "SLAU2"),
        (96, 384, 10.0, "HLLEMCC"),
        (96, 384, 10.0, "ES-Ac"),
        (96, 384, 10.0, "ES-Ac(qaa2)"),
    ]
    # Submit heavy 96x384 jobs first so parallel load balances cleanly
    ordered = sorted(jobs, key=lambda j: (-j[0], -j[2]))
    rows_map: dict[tuple[int, int, float, str], dict[str, object]] = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        fut_map = {ex.submit(_cyl_worker, job): job for job in ordered}
        for fut in as_completed(fut_map):
            job = fut_map[fut]
            rows_map[job] = fut.result()
            cur = [rows_map[j] for j in jobs if j in rows_map]
            _write_csv(OUT_DIR / "part1d_cylinder_baselines.csv", cur)
    rows = [rows_map[j] for j in jobs]
    _write_csv(OUT_DIR / "part1d_cylinder_baselines.csv", rows)
    return rows


# =============================================================================
# PART 1E: Single-Core Production Timings & Max Zero-Rejection CFL (Table 7)
# =============================================================================

def run_part_1e(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 1E: Single-Core Production Timings (Table 7 Protocol) ===", flush=True)
    setup128 = case8_case.initial_setup(n=128, ny=32, gas=gas)
    setup256 = case8_case.initial_setup(n=256, ny=64, gas=gas)
    t_final = float(case8_case.locked_protocol()["final_time"])

    schemes = ["HLLEMCC", "HLLC", "HLLC-TAV", "SLAU2", "AUSM+-up", "ES-Ac", "ES-Ac(qaa2)", "TeCNO-2", "TeCNO-2-SG"]
    rows = []
    # Warmup
    for sc in schemes:
        _ = _cartesian_rhs_and_pi(setup128.state, setup128.mesh, setup128.boundaries, gas, sc, audit_pi=False)

    n_faces_128 = (128 + 1) * 32 + 128 * (32 + 1)
    cfl_grid = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20]

    for sc in schemes:
        # 9 warmed trials of 3-stage SSP-RK3 step on 128x32 and 256x64
        rhs_times, step128_times, step256_times = [], [], []
        for _ in range(9):
            t0 = time.perf_counter()
            for _k in range(10):
                _ = _cartesian_rhs_and_pi(setup128.state, setup128.mesh, setup128.boundaries, gas, sc)
            rhs_times.append((time.perf_counter() - t0) / 10.0)

            st = setup128.state.copy()
            dt = 1.0e-5
            t0 = time.perf_counter()
            for _k in range(5):
                r1, _, _ = _cartesian_rhs_and_pi(st, setup128.mesh, setup128.boundaries, gas, sc)
                u1 = st + dt * r1
                r2, _, _ = _cartesian_rhs_and_pi(u1, setup128.mesh, setup128.boundaries, gas, sc)
                u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                r3, _, _ = _cartesian_rhs_and_pi(u2, setup128.mesh, setup128.boundaries, gas, sc)
                st = (st + 2.0 * (u2 + dt * r3)) / 3.0
            step128_times.append((time.perf_counter() - t0) / 5.0)

            st2 = setup256.state.copy()
            t0 = time.perf_counter()
            for _k in range(3):
                r1, _, _ = _cartesian_rhs_and_pi(st2, setup256.mesh, setup256.boundaries, gas, sc)
                u1 = st2 + dt * r1
                r2, _, _ = _cartesian_rhs_and_pi(u1, setup256.mesh, setup256.boundaries, gas, sc)
                u2 = 0.75 * st2 + 0.25 * (u1 + dt * r2)
                r3, _, _ = _cartesian_rhs_and_pi(u2, setup256.mesh, setup256.boundaries, gas, sc)
                st2 = (st2 + 2.0 * (u2 + dt * r3)) / 3.0
            step256_times.append((time.perf_counter() - t0) / 3.0)

        # Max zero-rejection CFL on MCS-6
        best_cfl = 0.0
        best_steps = 0
        best_wall = np.nan
        for cfl in cfl_grid:
            st = setup128.state.copy()
            t = 0.0
            steps = 0
            ok = True
            t0 = time.perf_counter()
            while t < t_final - 1e-12 and steps < 5000:
                dt = min(nb_cartesian_dt(st, setup128.mesh.dx, setup128.mesh.dy, gas, cfl), t_final - t)
                r1, _, _ = _cartesian_rhs_and_pi(st, setup128.mesh, setup128.boundaries, gas, sc)
                u1 = st + dt * r1
                if not nb_is_physical(u1, gas):
                    ok = False
                    break
                r2, _, _ = _cartesian_rhs_and_pi(u1, setup128.mesh, setup128.boundaries, gas, sc)
                u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                if not nb_is_physical(u2, gas):
                    ok = False
                    break
                r3, _, _ = _cartesian_rhs_and_pi(u2, setup128.mesh, setup128.boundaries, gas, sc)
                u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                if not nb_is_physical(u3, gas):
                    ok = False
                    break
                st = u3
                t += dt
                steps += 1
            wall = time.perf_counter() - t0
            if ok:
                best_cfl = cfl
                best_steps = steps
                best_wall = wall
                break

        med_rhs_ms = 1e3 * float(np.median(rhs_times))
        med_step128_ms = 1e3 * float(np.median(step128_times))
        med_step256_ms = 1e3 * float(np.median(step256_times))
        face_ns = 1e6 * med_rhs_ms / n_faces_128
        row = {
            "scheme": sc,
            "face_ns": face_ns,
            "rhs_128_ms": med_rhs_ms,
            "step_128_ms": med_step128_ms,
            "step_256_ms": med_step256_ms,
            "max_zero_rej_cfl": best_cfl,
            "mcs6_steps": best_steps,
            "mcs6_wall_s": best_wall,
        }
        rows.append(row)
        print(
            f"  [Time {sc:12s}] face={face_ns:5.1f}ns step128={med_step128_ms:5.3f}ms "
            f"step256={med_step256_ms:6.3f}ms maxCFL={best_cfl:.2f} ({best_steps:3d} st, {best_wall:.3f}s)",
            flush=True,
        )

    ref_step = next(r["step_128_ms"] for r in rows if r["scheme"] == "HLLEMCC")
    ref_wall = next(r["mcs6_wall_s"] for r in rows if r["scheme"] == "HLLEMCC")
    for r in rows:
        r["step_ratio_vs_hllemcc"] = r["step_128_ms"] / ref_step
        r["wall_ratio_vs_hllemcc"] = r["mcs6_wall_s"] / ref_wall
    _write_csv(OUT_DIR / "part1e_timings.csv", rows)
    return rows


def main() -> None:
    t_start = time.perf_counter()
    only_timings = "--only-timings" in sys.argv
    only_1d = "--only-1d" in sys.argv
    skip_timings = "--skip-timings" in sys.argv
    errs = verify_wp9_kernels()
    print("[DIM1] Kernels verified:", {k: f"{v:.2e}" for k, v in errs.items()}, flush=True)
    gas = IdealGas(1.4)
    if only_timings:
        r1e = run_part_1e(gas)
        (OUT_DIR / "part1e_timings.json").write_text(json.dumps(r1e, indent=2), encoding="utf-8")
        print(f"\n[DIM1-TIMINGS] DONE in {time.perf_counter() - t_start:.1f}s", flush=True)
        return
    if only_1d:
        r1d = run_part_1d(gas)
        (OUT_DIR / "part1d_cylinder.json").write_text(json.dumps(r1d, indent=2), encoding="utf-8")
        print(f"\n[DIM1-1D] DONE in {time.perf_counter() - t_start:.1f}s", flush=True)
        return
    p1a_csv = OUT_DIR / "part1a_mcs6_and_vortex.csv"
    if p1a_csv.exists():
        with p1a_csv.open("r", encoding="utf-8") as f:
            r1a = list(csv.DictReader(f))
        print(f"[DIM1] Reused cached {p1a_csv.name} ({len(r1a)} rows)", flush=True)
    else:
        r1a = run_part_1a(gas)
    r1b = run_part_1b(gas)
    r1c = run_part_1c(gas)
    r1d = run_part_1d(gas)
    r1e = [] if skip_timings else run_part_1e(gas)
    summary = {
        "wall_total_s": time.perf_counter() - t_start,
        "part1a": r1a,
        "part1b": r1b,
        "part1c": r1c,
        "part1d": r1d,
        "part1e": r1e,
    }
    (OUT_DIR / "dim1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DIM1] ALL DONE in {summary['wall_total_s']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
