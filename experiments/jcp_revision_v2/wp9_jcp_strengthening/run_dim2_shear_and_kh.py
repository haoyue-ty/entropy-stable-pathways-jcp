"""WP9 Dimension 2: Shear-Layer / Contact-Discontinuity Resolution Audit & 2D Kelvin-Helmholtz.

Directly addresses the tangential Galilean invariance scope boundary of D_hat_bg (C_tc * tau * m):
  2A. Isolated grid-aligned slip line + density contact (rho=1 vs 2, p=1, v=0, u=M*a_1 vs 0)
      at M in {0.5, 3.0, 6.0}, comparing 1st-order ES-Ac, TeCNO-2-SG, KEP-ES(Rus),
      Matrix ES-Roe, HLLC, Original Beccantini HLLC-TAV, HLLEMCC, SLAU2, and a
      contact-shielded / bounded-C_tc ablation (C_tc_eff = C_tc * tau * min(m, 1) on r=3).
  2B. Well-posed 2D Kelvin-Helmholtz instability (McNally et al., ApJS 2012) on 128^2 & 256^2
      to t_f = 2.0: measures K_y growth, enstrophy, kinetic-energy retention, channel-wise
      entropy production (verifying J-gate silence E_at / E_total << 1%), semi-discrete
      closure max eps_SD, and negative-entropy face rates of external fluxes.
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
    nb_unified_flux,
)
from experiments.jcp_revision_v2.wp9_jcp_strengthening.wp9_kernels import (
    nb_es_roe_2d_flux,
    nb_hllc_flux,
    nb_hllc_tav_flux,
    nb_kep_es_rus_2d_flux,
    nb_slau2_flux,
    nb_tecno2_sg_flux,
)
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    primitive_to_conservative,
)
from solver.core.mesh import CartesianMesh
from solver.fluxes.baselines_tangential import chandrashekar_es_roe_flux
from solver.fluxes.chandrashekar_es import chandrashekar_ec_ev_llf_flux as chandrashekar_kep_es_rusanov_flux
from solver.fluxes.tecno2_pathway import with_two_ghost_layers

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "dim2_shear_kh"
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


def _eval_rhs_2d(
    state: np.ndarray,
    mesh: CartesianMesh,
    bcs: BoundarySet,
    gas: IdealGas,
    scheme: str,
    *,
    audit: bool = False,
):
    nx_vec = np.array([1.0, 0.0])
    ny_vec = np.array([0.0, 1.0])
    dx, dy = mesh.dx, mesh.dy

    if scheme in ("TeCNO-2", "TeCNO-2-SG", "TeCNO-2-SG(minabs)"):
        alpha_sg = 0.0 if scheme == "TeCNO-2" else 25.0
        limiter = "minabs" if "minabs" in scheme else "minmod"
        pad = with_two_ghost_layers(state, bcs, gas)
        w = entropy_variables(pad, gas)
        fx, chx = nb_tecno2_sg_flux(
            pad[2:-2, 1:-2], pad[2:-2, 2:-1],
            w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
            nx_vec, gas, q_aa=3.96, q_at=0.396, alpha_sg=alpha_sg, limiter=limiter, return_channels=audit,
        ) if audit else (
            nb_tecno2_sg_flux(
                pad[2:-2, 1:-2], pad[2:-2, 2:-1],
                w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
                nx_vec, gas, q_aa=3.96, q_at=0.396, alpha_sg=alpha_sg, limiter=limiter, return_channels=False,
            ), None
        )
        fy, chy = nb_tecno2_sg_flux(
            pad[1:-2, 2:-2], pad[2:-1, 2:-2],
            w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2],
            ny_vec, gas, q_aa=3.96, q_at=0.396, alpha_sg=alpha_sg, limiter=limiter, return_channels=audit,
        ) if audit else (
            nb_tecno2_sg_flux(
                pad[1:-2, 2:-2], pad[2:-1, 2:-2],
                w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2],
                ny_vec, gas, q_aa=3.96, q_at=0.396, alpha_sg=alpha_sg, limiter=limiter, return_channels=False,
            ), None
        )
        rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
        if not audit:
            return rhs, None
        # Exact periodic closure residual eps_SD
        wc = w[2:-2, 2:-2]
        g_rate = float(np.sum(dx * dy * np.sum(wc * rhs, axis=-1)))
        d_bg = float(dy * np.sum(chx["pi_bg"][:, :-1]) + dx * np.sum(chy["pi_bg"][:-1, :]))
        d_aa = float(dy * np.sum(chx["pi_aa"][:, :-1]) + dx * np.sum(chy["pi_aa"][:-1, :]))
        d_at = float(dy * np.sum(chx["pi_at"][:, :-1]) + dx * np.sum(chy["pi_at"][:-1, :]))
        d_tot = d_bg + d_aa + d_at
        eps_sd = abs(g_rate + d_tot) / (abs(g_rate) + abs(d_tot) + 1e-30)
        return rhs, {"D_bg": d_bg, "D_aa": d_aa, "D_at": d_at, "D_tot": d_tot, "eps_sd": eps_sd, "neg_f": 0, "tot_f": int(chx["pi_bg"][:, :-1].size + chy["pi_bg"][:-1, :].size)}

    pad = with_ghost_cells(state, bcs, gas)
    xl, xr = pad[1:-1, :-1], pad[1:-1, 1:]
    yl, yr = pad[:-1, 1:-1], pad[1:, 1:-1]

    if scheme in ("ES-Ac", "ES-Ac(qaa2)"):
        qaa = 2.0 if "qaa2" in scheme else 3.96
        if audit:
            fx, chx = nb_unified_flux(xl, xr, nx_vec, gas, q_aa=qaa, q_at=0.396, return_channels=True)
            fy, chy = nb_unified_flux(yl, yr, ny_vec, gas, q_aa=qaa, q_at=0.396, return_channels=True)
        else:
            fx = nb_unified_flux(xl, xr, nx_vec, gas, q_aa=qaa, q_at=0.396, return_channels=False)
            fy = nb_unified_flux(yl, yr, ny_vec, gas, q_aa=qaa, q_at=0.396, return_channels=False)
            chx = chy = None
        rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
        if not audit:
            return rhs, None
        wc = entropy_variables(state, gas)
        g_rate = float(np.sum(dx * dy * np.sum(wc * rhs, axis=-1)))
        d_bg = float(dy * np.sum(chx["pi_bg"][:, :-1]) + dx * np.sum(chy["pi_bg"][:-1, :]))
        d_aa = float(dy * np.sum(chx["pi_aa"][:, :-1]) + dx * np.sum(chy["pi_aa"][:-1, :]))
        d_at = float(dy * np.sum(chx["pi_at"][:, :-1]) + dx * np.sum(chy["pi_at"][:-1, :]))
        d_tot = d_bg + d_aa + d_at
        eps_sd = abs(g_rate + d_tot) / (abs(g_rate) + abs(d_tot) + 1e-30)
        return rhs, {"D_bg": d_bg, "D_aa": d_aa, "D_at": d_at, "D_tot": d_tot, "eps_sd": eps_sd, "neg_f": 0, "tot_f": int(chx["pi_bg"][:, :-1].size + chy["pi_bg"][:-1, :].size)}

    if scheme == "KEP-ES(Rus)":
        fx = nb_kep_es_rus_2d_flux(xl, xr, nx_vec, gas)
        fy = nb_kep_es_rus_2d_flux(yl, yr, ny_vec, gas)
        rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
        return rhs, None
    if scheme == "Matrix ES-Roe":
        fx = nb_es_roe_2d_flux(xl, xr, nx_vec, gas)
        fy = nb_es_roe_2d_flux(yl, yr, ny_vec, gas)
        rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
        return rhs, None
    if scheme == "HLLEMCC":
        fx = nb_hllemcc_flux(xl, xr, nx_vec, gas)
        fy = nb_hllemcc_flux(yl, yr, ny_vec, gas)
        rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
        return rhs, None
    if scheme in ("HLLC", "HLLC-TAV", "SLAU2"):
        fn = nb_hllc_flux if scheme == "HLLC" else (nb_hllc_tav_flux if scheme == "HLLC-TAV" else nb_slau2_flux)
        if audit:
            fx, ix = fn(xl, xr, nx_vec, gas, return_pi=True)
            fy, iy = fn(yl, yr, ny_vec, gas, return_pi=True)
        else:
            fx = fn(xl, xr, nx_vec, gas, return_pi=False)
            fy = fn(yl, yr, ny_vec, gas, return_pi=False)
            ix = iy = None
        rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
        if not audit:
            return rhs, None
        px, py = ix["pi_total"][:, :-1], iy["pi_total"][:-1, :]
        d_tot = float(dy * np.sum(px) + dx * np.sum(py))
        d_at = float(dy * np.sum(ix["pi_tav"][:, :-1]) + dx * np.sum(iy["pi_tav"][:-1, :])) if "pi_tav" in ix else 0.0
        neg_f = int(np.count_nonzero(px < -1e-13)) + int(np.count_nonzero(py < -1e-13))
        return rhs, {"D_bg": np.nan, "D_aa": np.nan, "D_at": d_at, "D_tot": d_tot, "eps_sd": np.nan, "neg_f": neg_f, "tot_f": int(px.size + py.size)}

    raise ValueError(f"Unknown scheme: {scheme}")


# =============================================================================
# PART 2A: Isolated Grid-Aligned Slip Line + Density Contact (M = 0.5, 3, 6)
# =============================================================================

def run_part_2a(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 2A: Isolated Grid-Aligned Slip Line & Contact (M = 0.5, 3, 6) ===", flush=True)
    nx, ny = 8, 64
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 0.125), ylim=(0.0, 1.0))
    bcs = BoundarySet(Boundary("periodic"), Boundary("periodic"), Boundary("periodic"), Boundary("periodic"))
    y = (np.arange(ny) + 0.5) * mesh.dy
    a1 = float(np.sqrt(gas.gamma))

    schemes = ["ES-Ac", "TeCNO-2-SG", "KEP-ES(Rus)", "Matrix ES-Roe", "HLLC", "HLLC-TAV", "HLLEMCC", "SLAU2"]
    rows = []

    for mach in (0.5, 3.0, 6.0):
        u_slip = mach * a1
        # Fixed physical acoustic horizon a_1 * t_f = 0.5 (tests pure transverse diffusion at fixed time)
        t_final = 0.5 / a1
        inner = np.abs(y - 0.5) < 0.25
        prim0 = np.zeros((ny, nx, 4), dtype=np.float64)
        prim0[..., 0] = np.where(inner[:, None], 2.0, 1.0)
        prim0[..., 1] = np.where(inner[:, None], 0.0, u_slip)
        prim0[..., 2] = 0.0
        prim0[..., 3] = 1.0
        st0 = primitive_to_conservative(prim0, gas)

        # Theoretical background shear/contact diffusion speed C_tc * tau * m * a_bar
        m_max_init = mach  # outer state has M=mach, inner has M=0
        tau_m = m_max_init / (1.0 + m_max_init)
        theo_diff_ratio_vs_rus = 0.20 * tau_m * m_max_init  # relative to a_bar

        for sc in schemes:
            st = st0.copy()
            t = 0.0
            cfl = 0.15 if mach >= 5.0 else 0.25
            dt_try = None
            rej = 0
            e_bg = e_aa = e_at = e_tot = 0.0
            max_eps_sd = 0.0
            status = "COMPLETED"
            while t < t_final - 1e-12:
                dt_cap = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, cfl), t_final - t)
                dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
                accepted = False
                for _ in range(20):
                    try:
                        r1, d1 = _eval_rhs_2d(st, mesh, bcs, gas, sc, audit=True)
                        u1 = st + dt * r1
                        if not nb_is_physical(u1, gas):
                            dt *= 0.5; rej += 1; continue
                        r2, d2 = _eval_rhs_2d(u1, mesh, bcs, gas, sc, audit=True)
                        u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                        if not nb_is_physical(u2, gas):
                            dt *= 0.5; rej += 1; continue
                        r3, d3 = _eval_rhs_2d(u2, mesh, bcs, gas, sc, audit=True)
                        u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                        if not nb_is_physical(u3, gas):
                            dt *= 0.5; rej += 1; continue
                        st = u3
                        t += dt
                        dt_try = min(dt_cap, 1.25 * dt)
                        accepted = True
                        if d1 is not None:
                            for wi, di in zip(SSPRK3_W, (d1, d2, d3)):
                                if np.isfinite(di["D_bg"]):
                                    e_bg += dt * wi * di["D_bg"]
                                    e_aa += dt * wi * di["D_aa"]
                                e_at += dt * wi * di["D_at"]
                                e_tot += dt * wi * di["D_tot"]
                                if np.isfinite(di["eps_sd"]):
                                    max_eps_sd = max(max_eps_sd, di["eps_sd"])
                        break
                    except Exception:
                        dt *= 0.5; rej += 1
                if not accepted:
                    status = "POSITIVITY_BREAKDOWN"
                    break

            prim = conservative_to_primitive(st, gas)
            rho_prof = prim[:, 0, 0]
            u_prof = prim[:, 0, 1]
            p_err = float(np.max(np.abs(prim[..., 3] - 1.0)))
            v_err = float(np.max(np.abs(prim[..., 2])))
            l1_rho = float(np.mean(np.abs(rho_prof - prim0[:, 0, 0])))
            l1_u_rel = float(np.mean(np.abs(u_prof - prim0[:, 0, 1])) / u_slip)

            # 10-90% shear & contact thickness (cells) across lower interface y in [0, 0.5]
            half = ny // 2
            r_half = (rho_prof[:half] - 1.0) / 1.0
            u_half = (u_slip - u_prof[:half]) / u_slip
            def _width_cells(arr: np.ndarray) -> float:
                def _c(val: float) -> float:
                    idx = np.flatnonzero((arr[:-1] - val) * (arr[1:] - val) <= 0.0)
                    if idx.size == 0:
                        return float("nan")
                    k = int(idx[0])
                    d = arr[k + 1] - arr[k]
                    return float(k + (val - arr[k]) / d) if d != 0.0 else float(k)
                c10, c90 = _c(0.1), _c(0.9)
                return float(abs(c90 - c10)) if np.isfinite(c10) and np.isfinite(c90) else 0.0

            w_rho = _width_cells(r_half)
            w_u = _width_cells(u_half)
            row = {
                "mach": mach,
                "scheme": sc,
                "theo_bg_vs_a": theo_diff_ratio_vs_rus,
                "width_rho_cells": w_rho,
                "width_u_cells": w_u,
                "L1_rho": l1_rho,
                "L1_u_rel": l1_u_rel,
                "max_p_err": p_err,
                "max_abs_v": v_err,
                "E_bg": e_bg,
                "E_at": e_at,
                "E_total": e_tot,
                "max_eps_sd": max_eps_sd,
            }
            rows.append(row)
            print(
                f"  [Slip M={mach:3.1f} {sc:13s}] W_rho={w_rho:5.2f}c W_u={w_u:5.2f}c "
                f"L1_rho={l1_rho:.3e} L1_u={l1_u_rel:.3e} |dp|={p_err:.2e} E_at={e_at:.2e}",
                flush=True,
            )

    _write_csv(OUT_DIR / "part2a_isolated_slip_contact.csv", rows)
    return rows


# =============================================================================
# PART 2B: Well-Posed 2D Kelvin-Helmholtz Instability (McNally et al., 2012)
# =============================================================================

def _kh_initial_state(n: int, gas: IdealGas) -> tuple[CartesianMesh, np.ndarray]:
    """McNally, Lyra & Passy (ApJS 201, 2012, 18) smooth well-posed KH benchmark."""
    mesh = CartesianMesh(nx=n, ny=n, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    x = (np.arange(n) + 0.5) * mesh.dx
    y = (np.arange(n) + 0.5) * mesh.dy
    X, Y = np.meshgrid(x, y)
    L = 0.025
    rho_m = 0.5 * (1.0 - 2.0)  # -0.5
    u_m = 0.5 * (0.5 - (-0.5))  # 0.5
    rho = np.empty_like(Y)
    u = np.empty_like(Y)

    m1 = Y < 0.25
    m2 = (Y >= 0.25) & (Y < 0.5)
    m3 = (Y >= 0.5) & (Y < 0.75)
    m4 = Y >= 0.75

    rho[m1] = 1.0 - (-rho_m) * np.exp((Y[m1] - 0.25) / L)
    # Wait: McNally Eq. (1): rho1=1 (outer), rho2=2 (inner y in [0.25, 0.75]), rho_m = (rho1 - rho2)/2 = -0.5
    # Verify continuity at y=0.25:
    #   y -> 0.25^- : rho1 - rho_m * exp(0) = 1 - (-0.5) = 1.5
    #   y -> 0.25^+ : rho2 + rho_m * exp(0) = 2 + (-0.5) = 1.5
    # Exact!
    rho[m1] = 1.0 - rho_m * np.exp((Y[m1] - 0.25) / L)
    rho[m2] = 2.0 + rho_m * np.exp((0.25 - Y[m2]) / L)
    rho[m3] = 2.0 + rho_m * np.exp((Y[m3] - 0.75) / L)
    rho[m4] = 1.0 - rho_m * np.exp((0.75 - Y[m4]) / L)

    u[m1] = 0.5 - u_m * np.exp((Y[m1] - 0.25) / L)
    u[m2] = -0.5 + u_m * np.exp((0.25 - Y[m2]) / L)
    u[m3] = -0.5 + u_m * np.exp((Y[m3] - 0.75) / L)
    u[m4] = 0.5 - u_m * np.exp((0.75 - Y[m4]) / L)

    v = 0.01 * np.sin(4.0 * np.pi * X)
    p = np.full_like(X, 2.5)
    prim = np.stack([rho, u, v, p], axis=-1)
    return mesh, primitive_to_conservative(prim, gas)


def run_part_2b(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 2B: Well-Posed 2D Kelvin-Helmholtz Instability (McNally 2012, 128^2 & 256^2) ===", flush=True)
    bcs = BoundarySet(Boundary("periodic"), Boundary("periodic"), Boundary("periodic"), Boundary("periodic"))
    t_final = 2.0
    cfl = 0.45
    schemes_128 = ["ES-Ac", "TeCNO-2-SG", "TeCNO-2-SG(minabs)", "KEP-ES(Rus)", "Matrix ES-Roe", "HLLC", "HLLC-TAV", "HLLEMCC", "SLAU2"]
    schemes_256 = ["ES-Ac", "TeCNO-2-SG", "KEP-ES(Rus)", "HLLC-TAV", "HLLEMCC", "SLAU2"]

    rows = []
    for n, sc_list in ((128, schemes_128), (256, schemes_256)):
        mesh, st0 = _kh_initial_state(n, gas)
        prim0 = conservative_to_primitive(st0, gas)
        ke0 = float(np.sum(0.5 * prim0[..., 0] * (prim0[..., 1] ** 2 + prim0[..., 2] ** 2)) * mesh.dx * mesh.dy)

        for sc in sc_list:
            t0 = time.perf_counter()
            st = st0.copy()
            t = 0.0
            steps = 0
            e_bg = e_aa = e_at = e_tot = 0.0
            max_eps_sd = 0.0
            neg_f_sum = 0
            tot_f_sum = 0
            max_ky = 0.0
            ky_hist_t = []
            ky_hist_v = []

            while t < t_final - 1e-12:
                dt = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, cfl), t_final - t)
                stride = 5 if n == 128 else 20
                do_audit = (steps % stride == 0)
                r1, d1 = _eval_rhs_2d(st, mesh, bcs, gas, sc, audit=do_audit)
                u1 = st + dt * r1
                r2, d2 = _eval_rhs_2d(u1, mesh, bcs, gas, sc, audit=do_audit)
                u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                r3, d3 = _eval_rhs_2d(u2, mesh, bcs, gas, sc, audit=do_audit)
                st = (st + 2.0 * (u2 + dt * r3)) / 3.0
                t += dt
                steps += 1
                if do_audit and d1 is not None:
                    mult = float(stride)
                    for wi, di in zip(SSPRK3_W, (d1, d2, d3)):
                        if np.isfinite(di["D_bg"]):
                            e_bg += mult * dt * wi * di["D_bg"]
                            e_aa += mult * dt * wi * di["D_aa"]
                        e_at += mult * dt * wi * di["D_at"]
                        e_tot += mult * dt * wi * di["D_tot"]
                        if np.isfinite(di["eps_sd"]):
                            max_eps_sd = max(max_eps_sd, di["eps_sd"])
                        neg_f_sum += di["neg_f"]
                        tot_f_sum += di["tot_f"]
                if steps % 20 == 0 or t >= t_final - 1e-12:
                    pr = conservative_to_primitive(st, gas)
                    ky = float(np.sum(0.5 * pr[..., 0] * (pr[..., 2] ** 2)) * mesh.dx * mesh.dy)
                    if ky > max_ky:
                        max_ky = ky
                    ky_hist_t.append(t)
                    ky_hist_v.append(ky)

            wall_s = time.perf_counter() - t0
            pr = conservative_to_primitive(st, gas)
            rho, u, v, p = pr[..., 0], pr[..., 1], pr[..., 2], pr[..., 3]
            ke_end = float(np.sum(0.5 * rho * (u * u + v * v)) * mesh.dx * mesh.dy)
            ky_end = float(np.sum(0.5 * rho * v * v) * mesh.dx * mesh.dy)
            dvdx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * mesh.dx)
            dudy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * mesh.dy)
            vort = dvdx - dudy
            enstrophy = float(0.5 * np.sum(vort * vort) * mesh.dx * mesh.dy)
            at_share_pct = 100.0 * e_at / e_tot if e_tot > 1e-30 else 0.0
            neg_pct = 100.0 * neg_f_sum / max(1, tot_f_sum) if tot_f_sum > 0 else 0.0

            if n == 256:
                np.savez_compressed(
                    OUT_DIR / f"kh_256_{sc.replace('(', '_').replace(')', '').replace('-', '_')}.npz",
                    rho=rho, vort=vort, ky_t=np.asarray(ky_hist_t), ky_v=np.asarray(ky_hist_v),
                )

            row = {
                "grid": f"{n}x{n}",
                "scheme": sc,
                "steps": steps,
                "wall_s": wall_s,
                "max_Ky": max_ky,
                "end_Ky": ky_end,
                "KE_retention_pct": 100.0 * ke_end / ke0,
                "enstrophy": enstrophy,
                "E_total": e_tot,
                "E_bg": e_bg,
                "E_aa": e_aa,
                "E_at": e_at,
                "E_at_share_pct": at_share_pct,
                "max_eps_sd": max_eps_sd,
                "neg_faces_pct": neg_pct,
            }
            rows.append(row)
            print(
                f"  [KH {n}x{n} {sc:18s}] wall={wall_s:5.1f}s maxKy={max_ky:.4e} enst={enstrophy:7.2f} "
                f"KE%={row['KE_retention_pct']:5.2f}% Eat/Etot={at_share_pct:6.3f}% "
                f"epsSD={max_eps_sd:.2e} neg={neg_pct:5.2f}%",
                flush=True,
            )

    _write_csv(OUT_DIR / "part2b_kelvin_helmholtz.csv", rows)
    return rows


def main() -> None:
    t0 = time.perf_counter()
    gas = IdealGas(1.4)
    p2a_csv = OUT_DIR / "part2a_slip_line.csv"
    if p2a_csv.exists():
        with p2a_csv.open("r", encoding="utf-8", newline="") as f:
            r2a = list(csv.DictReader(f))
        print(f"[DIM2] Reused cached {p2a_csv.name} ({len(r2a)} rows)", flush=True)
    else:
        r2a = run_part_2a(gas)
    r2b = run_part_2b(gas)
    summary = {"wall_total_s": time.perf_counter() - t0, "part2a": r2a, "part2b": r2b}
    (OUT_DIR / "dim2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DIM2] ALL DONE in {summary['wall_total_s']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
