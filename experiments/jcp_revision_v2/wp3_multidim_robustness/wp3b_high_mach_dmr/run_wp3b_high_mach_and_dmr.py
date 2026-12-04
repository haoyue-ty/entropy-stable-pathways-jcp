"""WP3B: High-Mach Shock Suite (M=10, 20) and Woodward-Colella Mach 10 DMR.

Part 1 (High-Mach M=10, 20):
  1A. 1D stationary normal shocks (M=10, 20; Nx=400):
      - SOS-v4 fail-closed audit (m > M_star=5)
      - A_u, B_u, D_u, TeCNO-2 (minmod): m_max > 10, 20; lambda_min(D_w) >= 0;
        rho_min, p_min > 0; strict 1D silence (E_at == 0, max|v| == 0, U_D == U_B).
  1B. Near-1D O(epsilon^2) scaling audit at M=10 and M=20 (1st-order ES & TeCNO-2).
  1C. 2D corrugated high-Mach shocks at M=10 and M=20 (128x32):
      - A_u, B_u, D_u, D_u_3x, and zero-recalibration M4b_Beccantini (c_tav=0.1575).

Part 2 (Woodward-Colella Mach 10 Double Mach Reflection, [0,4]x[0,1], T=0.2):
  - Main grid 480x120: Roe_HH, HLLEMCC, B_u, D_u, D_u_3x, M4b_Beccantini,
    TeCNO2_Bu, TeCNO2_Du, MUSCL_MC_Du.
  - High-resolution verification 960x240: B_u, D_u, TeCNO2_Bu, TeCNO2_Du.
  - Full SSP-RK3 trajectory channel budgets + exact 4-region spatial attribution
    at T=0.2 (oblique shocks / Mach stem / slip line / smooth background).
"""
from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_cartesian_dt,
    nb_cartesian_unified_rhs,
    nb_hlle_flux,
    nb_hllemcc_flux,
    nb_is_physical,
    nb_m4b_flux,
    nb_m4j_flux,
    nb_roe_hh_flux,
    nb_tecno2_minmod_flux,
    nb_unified_flux,
    verify_numba_kernels,
)
from solver.cases.normal_shock import normal_shock_states, profile_diagnostics
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
    sound_speed,
)
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import stable_timestep
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_dissipation
from solver.fluxes.sos_v4 import sos_v4_flux
from solver.fluxes.tecno2_pathway import _mc_slope, tecno2_pathway_rhs_and_diagnostics

OUT_DIR = Path(__file__).resolve().parent / "outputs"
SSPRK3_W = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)
DMR_X0 = 1.0 / 6.0
DMR_MACH = 10.0


def _is_physical(state: np.ndarray, gas: IdealGas) -> bool:
    if not np.all(np.isfinite(state)) or np.any(state[..., 0] <= 0.0):
        return False
    p = pressure(state, gas)
    return bool(np.all(np.isfinite(p)) and np.all(p > 0.0))


# =============================================================================
# PART 1A: 1D Stationary Normal Shocks at M = 10 and M = 20
# =============================================================================

def _run_1d_high_mach_shock(mach: float, label: str, kind: str, q_aa: float, q_at: float) -> tuple[dict, np.ndarray | None]:
    gas = IdealGas(1.4)
    nx = 400
    mesh = CartesianMesh(nx=nx, ny=1, xlim=(0.0, 1.0), ylim=(0.0, 1.0 / nx))
    upstream, downstream = normal_shock_states(mach, gas)
    x = (np.arange(nx) + 0.5) * mesh.dx
    prim0 = np.where((x < 0.5)[:, None], upstream, downstream)[None, ...]
    state = primitive_to_conservative(prim0, gas)
    final_time = 0.05 if mach <= 12.0 else 0.025

    if kind == "sos_v4":
        try:
            u_l = state[:, :-1]
            u_r = state[:, 1:]
            _ = sos_v4_flux(u_l, u_r, np.array([1.0, 0.0]), gas)
            status, err = "UNEXPECTED_PASS", ""
        except Exception as exc:
            status, err = "FAILED_CLOSED_M_STAR", f"{type(exc).__name__}: {exc}"
        return {
            "mach": mach, "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at,
            "status": status, "error": err, "steps": 0, "m_max": float("nan"),
            "lambda_min_Dw": float("nan"), "rho_min": float("nan"), "p_min": float("nan"),
            "max_abs_v": float("nan"), "E_bg": float("nan"), "E_aa": float("nan"),
            "E_at": float("nan"), "E_total": float("nan"), "shock_width_cells": float("nan"),
            "pressure_overshoot": float("nan"), "tv_excess": float("nan"),
        }, None

    u_in_l = primitive_to_conservative(upstream, gas)
    u_in_r = primitive_to_conservative(downstream, gas)

    def _rhs_1d(st: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        if kind == "unified":
            pad = np.empty((1, nx + 2, 4), dtype=np.float64)
            pad[0, 1:-1] = st[0]
            pad[0, 0] = u_in_l
            pad[0, -1] = u_in_r
            fx, ch = nb_unified_flux(
                pad[:, :-1], pad[:, 1:], np.array([1.0, 0.0]), gas,
                q_aa=q_aa, q_at=q_at, return_channels=True,
            )
            rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx
            return rhs, {
                "bg": float(np.sum(ch["pi_bg"])),
                "aa": float(np.sum(ch["pi_aa"])),
                "at": float(np.sum(ch["pi_at"])),
                "m_max": float(ch["m_max"]),
            }
        elif kind == "tecno2":
            pad = np.empty((1, nx + 4, 4), dtype=np.float64)
            pad[0, 2:-2] = st[0]
            pad[0, 0:2] = u_in_l
            pad[0, -2:] = u_in_r
            w = entropy_variables(pad, gas)
            fx, ch = nb_tecno2_minmod_flux(
                pad[:, 1:-2], pad[:, 2:-1],
                w[:, :-3], w[:, 1:-2], w[:, 2:-1], w[:, 3:],
                (1.0, 0.0), gas, q_aa=q_aa, q_at=q_at, return_channels=True,
            )
            rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx
            return rhs, {
                "bg": float(np.sum(ch["pi_bg"])),
                "aa": float(np.sum(ch["pi_aa"])),
                "at": float(np.sum(ch["pi_at"])),
                "m_max": float(ch["m_max"]),
            }
        raise ValueError(kind)

    cfl = 0.05 if q_aa > 5.0 else 0.15
    t = 0.0
    steps = 0
    dt_try = None
    e_bg = e_aa = e_at = m_max = 0.0
    while t < final_time - 1.0e-12:
        pr = conservative_to_primitive(state, gas)
        a = sound_speed(state, gas)
        rate = float(np.max(np.abs(pr[..., 1]) + a))
        dt_cap = min(cfl * mesh.dx / rate, final_time - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        accepted = False
        for _ in range(20):
            try:
                r0, d0 = _rhs_1d(state)
                u1 = state + dt * r0
                if not _is_physical(u1, gas):
                    dt *= 0.5
                    continue
                r1, d1 = _rhs_1d(u1)
                u2 = 0.75 * state + 0.25 * (u1 + dt * r1)
                if not _is_physical(u2, gas):
                    dt *= 0.5
                    continue
                r2, d2 = _rhs_1d(u2)
                u3 = (state + 2.0 * (u2 + dt * r2)) / 3.0
                if not _is_physical(u3, gas):
                    dt *= 0.5
                    continue
                state = u3
                w0, w1, w2 = SSPRK3_W
                e_bg += dt * (w0 * d0["bg"] + w1 * d1["bg"] + w2 * d2["bg"])
                e_aa += dt * (w0 * d0["aa"] + w1 * d1["aa"] + w2 * d2["aa"])
                e_at += dt * (w0 * d0["at"] + w1 * d1["at"] + w2 * d2["at"])
                m_max = max(m_max, d0["m_max"], d1["m_max"], d2["m_max"])
                dt_try = 1.25 * dt
                accepted = True
                break
            except Exception:
                dt *= 0.5
        if not accepted:
            raise RuntimeError(f"1D Mach {mach} {label} failed positivity at t={t}")
        t += dt
        steps += 1

    # Exact PSD eigenvalue audit using FROZEN cross_mode_ec_unified_dissipation
    dw_mat, _ = cross_mode_ec_unified_dissipation(
        state[:, :-1], state[:, 1:], np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at
    )
    lam_min = float(np.min(np.linalg.eigvalsh(dw_mat)))
    pr_fin = conservative_to_primitive(state, gas)[0]
    pdiag = profile_diagnostics(
        x, pr_fin[:, 0], pr_fin[:, 3], upstream=upstream, downstream=downstream, dx=mesh.dx
    )
    row = {
        "mach": mach, "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at,
        "status": "COMPLETED", "error": "", "steps": steps, "m_max": m_max,
        "lambda_min_Dw": lam_min,
        "rho_min": float(np.min(pr_fin[:, 0])),
        "p_min": float(np.min(pr_fin[:, 3])),
        "max_abs_v": float(np.max(np.abs(pr_fin[:, 2]))),
        "E_bg": e_bg, "E_aa": e_aa, "E_at": e_at, "E_total": e_bg + e_aa + e_at,
        "shock_width_cells": float(pdiag["shock_width_cells"]),
        "pressure_overshoot": float(pdiag["pressure_overshoot"]),
        "tv_excess": float(pdiag["tv_excess"]),
    }
    return row, state


# =============================================================================
# PART 1B: Exact O(epsilon^2) Near-1D Scaling at M = 10 and M = 20
# =============================================================================

def run_part1b_scaling() -> list[dict[str, object]]:
    gas = IdealGas(1.4)
    nx, ny = 64, 16
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    x = (np.arange(nx) + 0.5) * mesh.dx
    y = (np.arange(ny) + 0.5) * mesh.dy
    rows = []
    for mach in (10.0, 20.0):
        pre, post = normal_shock_states(mach, gas)
        a_pre = float(np.sqrt(gas.gamma * pre[3] / pre[0]))
        bcs = BoundarySet(
            Boundary("inflow", pre), Boundary("inflow", post),
            Boundary("periodic"), Boundary("periodic"),
        )
        w_s = 0.5 * (1.0 + np.tanh((x[None, :] - 0.5) / (2.0 * mesh.dx)))
        base_prim = (1.0 - w_s[..., None]) * pre + w_s[..., None] * post
        base_prim = np.broadcast_to(base_prim, (ny, nx, 4)).copy()
        pert_shape = np.sin(2.0 * np.pi * y[:, None]) * np.sin(np.pi * x[None, :])

        prev_1st = None
        prev_tec = None
        prev_eps = None
        for eps in (0.0, 1.0e-4, 1.0e-3, 1.0e-2):
            prim = base_prim.copy()
            prim[..., 2] = eps * a_pre * pert_shape
            st = primitive_to_conservative(prim, gas)

            # 1st-order ES
            gh = with_ghost_cells(st, bcs, gas)
            gh[0, 0] = gh[0, 1]; gh[0, -1] = gh[0, -2]; gh[-1, 0] = gh[-1, 1]; gh[-1, -1] = gh[-1, -2]
            _, cx = nb_unified_flux(gh[1:-1, :-1], gh[1:-1, 1:], np.array([1.0, 0.0]), gas, q_aa=3.96, q_at=0.396, return_channels=True)
            _, cy = nb_unified_flux(gh[:-1, 1:-1][:-1, :], gh[1:, 1:-1][:-1, :], np.array([0.0, 1.0]), gas, q_aa=3.96, q_at=0.396, return_channels=True)
            dot_at_1st = float(mesh.dy * np.sum(cx["pi_at"]) + mesh.dx * np.sum(cy["pi_at"]))
            m_max_1st = max(float(cx["m_max"]), float(cy["m_max"]))

            # TeCNO-2 minmod
            _, tinfo = tecno2_pathway_rhs_and_diagnostics(st, mesh, bcs, gas, q_aa=3.96, q_at=0.396, limiter="minmod")
            dot_at_tec = float(tinfo["dotE_at"])

            slope_1st = float("nan")
            slope_tec = float("nan")
            if prev_eps is not None and prev_eps > 0.0 and eps > 0.0:
                slope_1st = float(np.log(dot_at_1st / prev_1st) / np.log(eps / prev_eps))
                slope_tec = float(np.log(dot_at_tec / prev_tec) / np.log(eps / prev_eps))
            rows.append({
                "mach": mach, "epsilon": eps, "m_max": m_max_1st,
                "dotE_at_1st": dot_at_1st, "slope_1st": slope_1st,
                "dotE_at_tecno2": dot_at_tec, "slope_tecno2": slope_tec,
            })
            if eps > 0.0:
                prev_1st, prev_tec, prev_eps = dot_at_1st, dot_at_tec, eps
    return rows


# =============================================================================
# PART 1C: 2D Corrugated High-Mach Shock (M=10, 20; 128x32)
# =============================================================================

def _run_2d_high_mach_shock(job: dict[str, object]) -> dict[str, object]:
    mach = float(job["mach"])
    label = str(job["label"])
    kind = str(job["kind"])
    q_aa = float(job["q_aa"])
    q_at = float(job["q_at"])
    gas = IdealGas(1.4)
    nx, ny = 128, 32
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    pre, post = normal_shock_states(mach, gas)
    x = (np.arange(nx) + 0.5) * mesh.dx
    y = (np.arange(ny) + 0.5) * mesh.dy
    front = 0.5 + 0.0125 * np.sin(2.0 * np.pi * 4.0 * y)
    sd = x[None, :] - front[:, None]
    wt = 0.5 * (1.0 + np.tanh(sd / mesh.dx))
    prim0 = (1.0 - wt[..., None]) * pre + wt[..., None] * post
    a_pre = float(np.sqrt(gas.gamma * pre[3] / pre[0]))
    seed = 0.01 * a_pre * np.exp(-(sd / 0.04) ** 2) * np.sin(2.0 * np.pi * 4.0 * y[:, None])
    prim0[..., 2] = wt * seed
    state = primitive_to_conservative(prim0, gas)
    bcs = BoundarySet(
        Boundary("inflow", pre), Boundary("outflow"),
        Boundary("periodic"), Boundary("periodic"),
    )

    final_time = 0.04 if mach <= 12.0 else 0.02
    cfl = 0.04 if q_aa > 5.0 else 0.08
    # Precompute shock band masks (x in [0.40, 0.60])
    xf_x = np.linspace(0.0, 1.0, nx + 1)
    x_mask = (xf_x >= 0.40) & (xf_x <= 0.60)
    y_mask = (x >= 0.40) & (x <= 0.60)

    def _rhs_2d(st: np.ndarray):
        gh = with_ghost_cells(st, bcs, gas)
        gh[0, 0] = gh[0, 1]; gh[0, -1] = gh[0, -2]; gh[-1, 0] = gh[-1, 1]; gh[-1, -1] = gh[-1, -2]
        if kind == "unified":
            fx, cx = nb_unified_flux(gh[1:-1, :-1], gh[1:-1, 1:], np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at, return_channels=True)
            fy, cy = nb_unified_flux(gh[:-1, 1:-1], gh[1:, 1:-1], np.array([0.0, 1.0]), gas, q_aa=q_aa, q_at=q_at, return_channels=True)
        elif kind == "m4b":
            fx, cx = nb_m4b_flux(gh[1:-1, :-1], gh[1:-1, 1:], np.array([1.0, 0.0]), gas, q_aa=q_aa, c_tav=q_at, return_channels=True)
            fy, cy = nb_m4b_flux(gh[:-1, 1:-1], gh[1:, 1:-1], np.array([0.0, 1.0]), gas, q_aa=q_aa, c_tav=q_at, return_channels=True)
        elif kind == "m4j":
            fx, cx = nb_m4j_flux(gh[1:-1, :-1], gh[1:-1, 1:], np.array([1.0, 0.0]), gas, q_aa=q_aa, c_tav=q_at, return_channels=True)
            fy, cy = nb_m4j_flux(gh[:-1, 1:-1], gh[1:, 1:-1], np.array([0.0, 1.0]), gas, q_aa=q_aa, c_tav=q_at, return_channels=True)
        elif kind in ("hlle", "hllemcc"):
            fn = nb_hlle_flux if kind == "hlle" else nb_hllemcc_flux
            fx = fn(gh[1:-1, :-1], gh[1:-1, 1:], np.array([1.0, 0.0]), gas)
            fy = fn(gh[:-1, 1:-1], gh[1:, 1:-1], np.array([0.0, 1.0]), gas)
            rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
            return rhs, {"bg": 0.0, "aa": 0.0, "at": 0.0, "at_sh": 0.0, "m_max": 0.0}
        else:
            raise ValueError(kind)
        rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
        # Periodic y seam counted once ([:-1, :])
        bg = float(mesh.dy * np.sum(cx["pi_bg"]) + mesh.dx * np.sum(cy["pi_bg"][:-1, :]))
        aa = float(mesh.dy * np.sum(cx["pi_aa"]) + mesh.dx * np.sum(cy["pi_aa"][:-1, :]))
        at = float(mesh.dy * np.sum(cx["pi_at"]) + mesh.dx * np.sum(cy["pi_at"][:-1, :]))
        at_sh = float(mesh.dy * np.sum(cx["pi_at"][:, x_mask]) + mesh.dx * np.sum(cy["pi_at"][:-1, :][:, y_mask]))
        mm = max(float(cx["m_max"]), float(cy["m_max"]))
        return rhs, {"bg": bg, "aa": aa, "at": at, "at_sh": at_sh, "m_max": mm}

    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    dt_try = None
    e_bg = e_aa = e_at = e_at_sh = m_max = 0.0
    while t < final_time - 1.0e-12:
        dt_cap = min(stable_timestep(state, mesh, gas, cfl), final_time - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        accepted = False
        for _ in range(20):
            try:
                r0, d0 = _rhs_2d(state)
                u1 = state + dt * r0
                if not _is_physical(u1, gas):
                    dt *= 0.5
                    continue
                r1, d1 = _rhs_2d(u1)
                u2 = 0.75 * state + 0.25 * (u1 + dt * r1)
                if not _is_physical(u2, gas):
                    dt *= 0.5
                    continue
                r2, d2 = _rhs_2d(u2)
                u3 = (state + 2.0 * (u2 + dt * r2)) / 3.0
                if not _is_physical(u3, gas):
                    dt *= 0.5
                    continue
                state = u3
                w0, w1, w2 = SSPRK3_W
                e_bg += dt * (w0 * d0["bg"] + w1 * d1["bg"] + w2 * d2["bg"])
                e_aa += dt * (w0 * d0["aa"] + w1 * d1["aa"] + w2 * d2["aa"])
                e_at += dt * (w0 * d0["at"] + w1 * d1["at"] + w2 * d2["at"])
                e_at_sh += dt * (w0 * d0["at_sh"] + w1 * d1["at_sh"] + w2 * d2["at_sh"])
                m_max = max(m_max, d0["m_max"], d1["m_max"], d2["m_max"])
                dt_try = 1.25 * dt
                accepted = True
                break
            except Exception:
                dt *= 0.5
        if not accepted:
            raise RuntimeError(f"2D Mach {mach} {label} failed at t={t}")
        t += dt
        steps += 1

    # Front diagnostics matching Case 8 (p50 crossings per y-row, high-k energy k>=5)
    prim = conservative_to_primitive(state, gas)
    p = prim[..., 3]
    p_norm = (p - pre[3]) / (post[3] - pre[3])
    x50 = np.empty(ny, dtype=float)
    widths = np.empty(ny, dtype=float)
    for j in range(ny):
        pj = p_norm[j]
        i50 = int(np.flatnonzero(pj >= 0.5)[0])
        x50[j] = x[i50 - 1] + (0.5 - pj[i50 - 1]) * mesh.dx / max(pj[i50] - pj[i50 - 1], 1e-15)
        i10 = int(np.flatnonzero(pj >= 0.1)[0])
        i90 = int(np.flatnonzero(pj >= 0.9)[0])
        x10 = x[i10 - 1] + (0.1 - pj[i10 - 1]) * mesh.dx / max(pj[i10] - pj[i10 - 1], 1e-15)
        x90 = x[i90 - 1] + (0.9 - pj[i90 - 1]) * mesh.dx / max(pj[i90] - pj[i90 - 1], 1e-15)
        widths[j] = x90 - x10

    resid = x50 - np.mean(x50)
    spec = np.abs(np.fft.rfft(resid)) ** 2 / (ny * ny)
    high_k = float(np.sum(spec[5:]))  # k >= 5 harmonics (k=8 dominant!)
    e_tot = e_bg + e_aa + e_at
    row = {
        "mach": mach, "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at,
        "steps": steps, "wall_s": time.perf_counter() - t0, "m_max": m_max,
        "rho_min": float(np.min(prim[..., 0])), "p_min": float(np.min(p)),
        "shock_width": float(np.mean(widths)),
        "front_rms": float(np.sqrt(np.mean(resid * resid))),
        "front_high_k": high_k,
        "E_bg": e_bg, "E_aa": e_aa, "E_at": e_at, "E_total": e_tot,
        "Lambda_s": e_at_sh / e_at if e_at > 0.0 else float("nan"),
    }
    print(
        f"[WP3B-2D] M={mach:2.0f} {label:16s} steps={steps:4d} ({row['wall_s']:4.1f}s) | "
        f"m_max={m_max:5.2f} W_s={row['shock_width']:.5f} RMS={row['front_rms']:.5f} "
        f"E_HF={high_k:.3e} E_at={e_at:.3e} Lambda_s={row['Lambda_s']:.4f}",
        flush=True,
    )
    return row


# =============================================================================
# PART 2: Classic Woodward-Colella Mach 10 Double Mach Reflection (DMR)
# =============================================================================

def dmr_m10_states(gas: IdealGas) -> tuple[np.ndarray, np.ndarray]:
    pre = np.array([1.4, 0.0, 0.0, 1.0], dtype=np.float64)
    post = np.array([8.0, 8.25 * np.sqrt(3.0) / 2.0, -4.125, 116.5], dtype=np.float64)
    return pre, post


def dmr_shock_x(y: np.ndarray | float, t: float) -> np.ndarray:
    return DMR_X0 + (np.asarray(y, dtype=np.float64) + 2.0 * DMR_MACH * float(t)) / np.sqrt(3.0)


DMR_SHOCK_SMOOTH_CELLS = 2.0


def dmr_smooth_shock_state(
    xc: np.ndarray,
    yc: np.ndarray | float,
    t: float,
    dx: float,
    pre: np.ndarray,
    post: np.ndarray,
    gas: IdealGas,
) -> np.ndarray:
    """Continuous cell-scale moving Mach 10 shock profile (avoids 0-cell top-BC cliff)."""
    xs = dmr_shock_x(yc, t)
    wt = 0.5 * (1.0 + np.tanh((xs - xc) / (DMR_SHOCK_SMOOTH_CELLS * dx)))
    prim = (1.0 - wt[..., None]) * pre + wt[..., None] * post
    return primitive_to_conservative(prim, gas)


def dmr_pad_one_layer(
    state: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    pre: np.ndarray,
    post: np.ndarray,
    u_post: np.ndarray,
    t: float,
) -> np.ndarray:
    ny, nx, _ = state.shape
    x = (np.arange(nx) + 0.5) * mesh.dx
    gh = np.empty((ny + 2, nx + 2, 4), dtype=np.float64)
    gh[1:-1, 1:-1] = state
    gh[1:-1, 0] = u_post
    gh[1:-1, -1] = state[:, -1]

    # Lower wall: x < 1/6 fixed post-shock, x >= 1/6 slip wall
    low = state[0].copy()
    mask_in = x < DMR_X0
    low[mask_in] = u_post
    low[~mask_in, 2] *= -1.0
    gh[0, 1:-1] = low

    # Top boundary: continuous moving Mach 10 shock (w = 2*dx)
    y_top = 1.0 + 0.5 * mesh.dy
    gh[-1, 1:-1] = dmr_smooth_shock_state(x, y_top, t, mesh.dx, pre, post, gas)

    # Fill corners safely
    gh[0, 0] = u_post
    gh[-1, 0] = u_post
    gh[0, -1] = gh[0, -2]
    gh[-1, -1] = gh[-1, -2]
    return gh


def dmr_pad_two_layers(
    state: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    pre: np.ndarray,
    post: np.ndarray,
    u_post: np.ndarray,
    t: float,
) -> np.ndarray:
    ny, nx, _ = state.shape
    x = (np.arange(nx) + 0.5) * mesh.dx
    pad = np.empty((ny + 4, nx + 4, 4), dtype=np.float64)
    pad[2:-2, 2:-2] = state
    pad[2:-2, 0] = u_post
    pad[2:-2, 1] = u_post
    pad[2:-2, -2] = state[:, -1]
    pad[2:-2, -1] = state[:, -1]

    mask_in = x < DMR_X0
    row1 = state[0].copy()
    row0 = state[1].copy()
    row1[mask_in] = u_post
    row0[mask_in] = u_post
    row1[~mask_in, 2] *= -1.0
    row0[~mask_in, 2] *= -1.0
    pad[1, 2:-2] = row1
    pad[0, 2:-2] = row0

    for k, r_idx in enumerate((-2, -1)):
        y_g = 1.0 + (k + 0.5) * mesh.dy
        pad[r_idx, 2:-2] = dmr_smooth_shock_state(x, y_g, t, mesh.dx, pre, post, gas)

    pad[0:2, 0:2] = u_post
    pad[-2:, 0:2] = u_post
    pad[0:2, -2:] = pad[0:2, -3:-2]
    pad[-2:, -2:] = pad[-2:, -3:-2]
    return pad


def _dmr_muscl_mc_rhs(
    state: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    pre: np.ndarray,
    post: np.ndarray,
    u_post: np.ndarray,
    t: float,
    q_aa: float,
    q_at: float,
):
    pad = dmr_pad_two_layers(state, mesh, gas, pre, post, u_post, t)
    prim = conservative_to_primitive(pad, gas)
    sx = np.zeros_like(prim)
    sy = np.zeros_like(prim)
    sx[:, 1:-1] = _mc_slope(prim[:, 1:-1] - prim[:, :-2], prim[:, 2:] - prim[:, 1:-1])
    sy[1:-1, :] = _mc_slope(prim[1:-1, :] - prim[:-2, :], prim[2:, :] - prim[1:-1, :])

    xl_p = prim[2:-2, 1:-2] + 0.5 * sx[2:-2, 1:-2]
    xr_p = prim[2:-2, 2:-1] - 0.5 * sx[2:-2, 2:-1]
    yl_p = prim[1:-2, 2:-2] + 0.5 * sy[1:-2, 2:-2]
    yr_p = prim[2:-1, 2:-2] - 0.5 * sy[2:-1, 2:-2]

    xl = primitive_to_conservative(xl_p, gas)
    xr = primitive_to_conservative(xr_p, gas)
    yl = primitive_to_conservative(yl_p, gas)
    yr = primitive_to_conservative(yr_p, gas)

    fx, cx = nb_unified_flux(xl, xr, np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at, return_channels=True)
    fy, cy = nb_unified_flux(yl, yr, np.array([0.0, 1.0]), gas, q_aa=q_aa, q_at=q_at, return_channels=True)
    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
    return rhs, cx, cy


def _allocate_face_to_cell(x_pi: np.ndarray, y_pi: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Allocate non-periodic Cartesian face densities to cells preserving exact domain integral."""
    cell = 0.5 * dy * (x_pi[:, :-1] + x_pi[:, 1:])
    cell[:, 0] += 0.5 * dy * x_pi[:, 0]
    cell[:, -1] += 0.5 * dy * x_pi[:, -1]
    cell += 0.5 * dx * (y_pi[:-1, :] + y_pi[1:, :])
    cell[0, :] += 0.5 * dx * y_pi[0, :]
    cell[-1, :] += 0.5 * dx * y_pi[-1, :]
    return cell


def _dmr_spatial_attribution(
    state: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    cell_bg: np.ndarray,
    cell_aa: np.ndarray,
    cell_at: np.ndarray,
    final_time: float,
) -> dict[str, object]:
    """Partition the DMR domain at T=0.2 into 4 disjoint physical zones:
       1. Mach stem (Omega_stem)
       2. Incident & reflected oblique shocks (Omega_oblique)
       3. Slip line & wall-jet shear layer (Omega_slip)
       4. Smooth background (Omega_smooth)
    """
    prim = conservative_to_primitive(state, gas)
    rho, u, v, p = prim[..., 0], prim[..., 1], prim[..., 2], prim[..., 3]
    ny, nx = rho.shape
    x = (np.arange(nx) + 0.5) * mesh.dx
    y = (np.arange(ny) + 0.5) * mesh.dy

    # Dimensionless shock / contact / vorticity cell indicators
    dp_x = np.zeros_like(p)
    dp_y = np.zeros_like(p)
    dp_x[:, 1:-1] = np.maximum(
        np.abs(p[:, 1:-1] - p[:, :-2]) / (p[:, 1:-1] + p[:, :-2]),
        np.abs(p[:, 2:] - p[:, 1:-1]) / (p[:, 2:] + p[:, 1:-1]),
    )
    dp_x[:, 0] = np.abs(p[:, 1] - p[:, 0]) / (p[:, 1] + p[:, 0])
    dp_x[:, -1] = np.abs(p[:, -1] - p[:, -2]) / (p[:, -1] + p[:, -2])
    dp_y[1:-1, :] = np.maximum(
        np.abs(p[1:-1, :] - p[:-2, :]) / (p[1:-1, :] + p[:-2, :]),
        np.abs(p[2:, :] - p[1:-1, :]) / (p[2:, :] + p[1:-1, :]),
    )
    dp_y[0, :] = np.abs(p[1, :] - p[0, :]) / (p[1, :] + p[0, :])
    dp_y[-1, :] = np.abs(p[-1, :] - p[-2, :]) / (p[-1, :] + p[-2, :])
    dp_ind = np.maximum(dp_x, dp_y)

    dr_x = np.zeros_like(rho)
    dr_y = np.zeros_like(rho)
    dr_x[:, 1:-1] = np.maximum(
        np.abs(rho[:, 1:-1] - rho[:, :-2]) / (rho[:, 1:-1] + rho[:, :-2]),
        np.abs(rho[:, 2:] - rho[:, 1:-1]) / (rho[:, 2:] + rho[:, 1:-1]),
    )
    dr_y[1:-1, :] = np.maximum(
        np.abs(rho[1:-1, :] - rho[:-2, :]) / (rho[1:-1, :] + rho[:-2, :]),
        np.abs(rho[2:, :] - rho[1:-1, :]) / (rho[2:, :] + rho[1:-1, :]),
    )
    dr_ind = np.maximum(dr_x, dr_y)

    a = np.sqrt(gas.gamma * p / rho)
    dv_dx = np.zeros_like(u)
    du_dy = np.zeros_like(u)
    dv_dx[:, 1:-1] = (v[:, 2:] - v[:, :-2]) / (2.0 * mesh.dx)
    du_dy[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2.0 * mesh.dy)
    vort_ind = np.abs(dv_dx - du_dy) * mesh.dx / np.maximum(a, 1.0e-12)

    # Track rightmost shock front x_front(y) where p crosses 15.0 (midway above pre=1, below post=116.5)
    x_front = np.full(ny, np.nan)
    for j in range(ny):
        idx = np.flatnonzero(p[j] >= 15.0)
        if idx.size > 0:
            i_r = int(idx[-1])
            if i_r + 1 < nx and p[j, i_r] > p[j, i_r + 1]:
                frac = (15.0 - p[j, i_r]) / (p[j, i_r + 1] - p[j, i_r])
                x_front[j] = x[i_r] + frac * mesh.dx
            else:
                x_front[j] = x[i_r]

    # Exact incident shock line x_inc(y)
    x_inc = dmr_shock_x(y, final_time)
    # Triple point: highest y where tracked front stays noticeably ahead of incident shock (> 2*dx)
    ahead = np.isfinite(x_front) & ((x_front - x_inc) > 2.5 * mesh.dx)
    tp_rows = np.flatnonzero(ahead)
    if tp_rows.size > 0:
        j_tp = int(tp_rows[-1])
        y_tp = float(y[j_tp])
        x_tp = float(x_front[j_tp])
    else:
        y_tp = 0.56
        x_tp = float(dmr_shock_x(y_tp, final_time))

    x_stem_foot = float(x_front[0]) if np.isfinite(x_front[0]) else float("nan")
    # Mach stem kink metric: RMS deviation of x_front(y) from smooth quadratic fit on y in [0.05, 0.85*y_tp]
    stem_rows = (y >= 0.05) & (y <= 0.85 * y_tp) & np.isfinite(x_front)
    if np.count_nonzero(stem_rows) >= 6:
        ys = y[stem_rows]
        xs = x_front[stem_rows]
        coeff = np.polyfit(ys, xs, 2)
        res_stem = xs - np.polyval(coeff, ys)
        stem_kink_cells = float(np.sqrt(np.mean(res_stem * res_stem)) / mesh.dx)
        stem_max_dev_cells = float(np.max(np.abs(res_stem)) / mesh.dx)
    else:
        stem_kink_cells = float("nan")
        stem_max_dev_cells = float("nan")

    # Disjoint 4-region masks
    shock_mask = dp_ind >= 0.04
    stem_band = (y[:, None] <= y_tp + 1.5 * mesh.dy) & np.isfinite(x_front[:, None]) & (
        np.abs(x[None, :] - np.nan_to_num(x_front[:, None], nan=-10.0)) <= 4.5 * mesh.dx
    )
    mask_stem = shock_mask & stem_band
    mask_oblique = shock_mask & (~mask_stem)
    mask_slip = (
        (~shock_mask)
        & ((dr_ind >= 0.025) | (vort_ind >= 0.04))
        & (x[None, :] >= 1.4) & (x[None, :] <= 3.0) & (y[:, None] <= 0.72)
    )
    mask_smooth = (~mask_stem) & (~mask_oblique) & (~mask_slip)

    # Verify strict disjoint partition
    assert int(np.sum(mask_stem) + np.sum(mask_oblique) + np.sum(mask_slip) + np.sum(mask_smooth)) == nx * ny

    def _shares(arr: np.ndarray) -> dict[str, float]:
        tot = float(np.sum(arr))
        if tot <= 0.0:
            return {"stem": 0.0, "oblique": 0.0, "slip": 0.0, "smooth": 0.0, "total": tot}
        return {
            "stem": float(np.sum(arr[mask_stem]) / tot),
            "oblique": float(np.sum(arr[mask_oblique]) / tot),
            "slip": float(np.sum(arr[mask_slip]) / tot),
            "smooth": float(np.sum(arr[mask_smooth]) / tot),
            "total": tot,
        }

    sh_bg = _shares(cell_bg)
    sh_aa = _shares(cell_aa)
    sh_at = _shares(cell_at)

    # Region-label map (0=smooth, 1=oblique, 2=stem, 3=slip) for plotting
    zone_map = np.zeros((ny, nx), dtype=np.int8)
    zone_map[mask_oblique] = 1
    zone_map[mask_stem] = 2
    zone_map[mask_slip] = 3

    return {
        "x_stem_foot": x_stem_foot,
        "x_triple_point": x_tp,
        "y_triple_point": y_tp,
        "stem_kink_rms_cells": stem_kink_cells,
        "stem_kink_max_cells": stem_max_dev_cells,
        "rho_max": float(np.max(rho)),
        "p_max": float(np.max(p)),
        "at_share_oblique": sh_at["oblique"],
        "at_share_stem": sh_at["stem"],
        "at_share_slip": sh_at["slip"],
        "at_share_smooth": sh_at["smooth"],
        "aa_share_oblique": sh_aa["oblique"],
        "aa_share_stem": sh_aa["stem"],
        "aa_share_slip": sh_aa["slip"],
        "aa_share_smooth": sh_aa["smooth"],
        "bg_share_oblique": sh_bg["oblique"],
        "bg_share_stem": sh_bg["stem"],
        "bg_share_slip": sh_bg["slip"],
        "bg_share_smooth": sh_bg["smooth"],
        "zone_map": zone_map,
    }


def _run_dmr_case(job: dict[str, object]) -> dict[str, object]:
    label = str(job["label"])
    kind = str(job["kind"])
    nx = int(job["nx"])
    ny = int(job["ny"])
    q_aa = float(job["q_aa"])
    q_at = float(job["q_at"])
    cfl = float(job["cfl"])
    final_time = 0.2

    gas = IdealGas(1.4)
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 4.0), ylim=(0.0, 1.0))
    pre, post = dmr_m10_states(gas)
    u_post = primitive_to_conservative(post, gas)

    x = (np.arange(nx) + 0.5) * mesh.dx
    y = (np.arange(ny) + 0.5) * mesh.dy
    state = dmr_smooth_shock_state(x[None, :], y[:, None], 0.0, mesh.dx, pre, post, gas)

    has_channels = kind in ("unified", "m4b", "m4j", "tecno2", "muscl_mc")

    def _eval_rhs(st: np.ndarray, t_stage: float, need_maps: bool = False):
        if kind in ("roe", "hllemcc"):
            gh = dmr_pad_one_layer(st, mesh, gas, pre, post, u_post, t_stage)
            fn = nb_roe_hh_flux if kind == "roe" else nb_hllemcc_flux
            fx = fn(gh[1:-1, :-1], gh[1:-1, 1:], np.array([1.0, 0.0]), gas)
            fy = fn(gh[:-1, 1:-1], gh[1:, 1:-1], np.array([0.0, 1.0]), gas)
            rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
            return rhs, None
        elif kind in ("unified", "m4b", "m4j"):
            gh = dmr_pad_one_layer(st, mesh, gas, pre, post, u_post, t_stage)
            return nb_cartesian_unified_rhs(
                gh, mesh.dx, mesh.dy, gas, q_aa=q_aa, q_at=q_at, mode=kind, need_maps=need_maps
            )
        elif kind == "tecno2":
            pad = dmr_pad_two_layers(st, mesh, gas, pre, post, u_post, t_stage)
            w = entropy_variables(pad, gas)
            fx, cx = nb_tecno2_minmod_flux(
                pad[2:-2, 1:-2], pad[2:-2, 2:-1],
                w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
                (1.0, 0.0), gas, q_aa=q_aa, q_at=q_at, return_channels=True,
            )
            fy, cy = nb_tecno2_minmod_flux(
                pad[1:-2, 2:-2], pad[2:-1, 2:-2],
                w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2],
                (0.0, 1.0), gas, q_aa=q_aa, q_at=q_at, return_channels=True,
            )
            rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
        elif kind == "muscl_mc":
            rhs, cx, cy = _dmr_muscl_mc_rhs(st, mesh, gas, pre, post, u_post, t_stage, q_aa, q_at)
        else:
            raise ValueError(kind)

        info = {
            "bg": float(mesh.dy * np.sum(cx["pi_bg"]) + mesh.dx * np.sum(cy["pi_bg"])),
            "aa": float(mesh.dy * np.sum(cx["pi_aa"]) + mesh.dx * np.sum(cy["pi_aa"])),
            "at": float(mesh.dy * np.sum(cx["pi_at"]) + mesh.dx * np.sum(cy["pi_at"])),
            "m_max": max(float(cx["m_max"]), float(cy["m_max"])),
        }
        if need_maps:
            info["cell_bg"] = _allocate_face_to_cell(cx["pi_bg"], cy["pi_bg"], mesh.dx, mesh.dy)
            info["cell_aa"] = _allocate_face_to_cell(cx["pi_aa"], cy["pi_aa"], mesh.dx, mesh.dy)
            info["cell_at"] = _allocate_face_to_cell(cx["pi_at"], cy["pi_at"], mesh.dx, mesh.dy)
        return rhs, info

    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    rejected = 0
    dt_try = None
    e_bg = e_aa = e_at = m_max = 0.0
    status = "COMPLETED"
    err_msg = ""

    while t < final_time - 1.0e-12 and steps < 20000:
        dt_cap = min(nb_cartesian_dt(state, mesh.dx, mesh.dy, gas, cfl), final_time - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        if dt < 1.0e-8 and (final_time - t) > 1.0e-6:
            status = "STALLED_POSITIVITY"
            err_msg = f"Positivity collapse stalled dt={dt:.3e} at t={t:.5f}"
            break
        accepted = False
        for tr in range(20):
            try:
                r0, d0 = _eval_rhs(state, t, False)
                u1 = state + dt * r0
                if not nb_is_physical(u1, gas):
                    dt *= 0.5
                    continue
                r1, d1 = _eval_rhs(u1, t + dt, False)
                u2 = 0.75 * state + 0.25 * (u1 + dt * r1)
                if not nb_is_physical(u2, gas):
                    dt *= 0.5
                    continue
                r2, d2 = _eval_rhs(u2, t + 0.5 * dt, False)
                u3 = (state + 2.0 * (u2 + dt * r2)) / 3.0
                if not nb_is_physical(u3, gas):
                    dt *= 0.5
                    continue
                state = u3
                if has_channels and d0 is not None and d1 is not None and d2 is not None:
                    w0, w1, w2 = SSPRK3_W
                    e_bg += dt * (w0 * d0["bg"] + w1 * d1["bg"] + w2 * d2["bg"])
                    e_aa += dt * (w0 * d0["aa"] + w1 * d1["aa"] + w2 * d2["aa"])
                    e_at += dt * (w0 * d0["at"] + w1 * d1["at"] + w2 * d2["at"])
                    m_max = max(m_max, d0["m_max"], d1["m_max"], d2["m_max"])
                rejected += tr
                dt_try = 1.25 * dt
                accepted = True
                break
            except Exception as exc:
                dt *= 0.5
                err_msg = f"{type(exc).__name__}: {exc}"
        if not accepted:
            status = "FAILED_POSITIVITY"
            break
        t += dt
        steps += 1
        if steps % 500 == 0:
            pr_dbg = conservative_to_primitive(state, gas)
            print(
                f"  [prog] {nx}x{ny} {label:14s} step={steps:5d} t={t:.5f} dt={dt:.2e} "
                f"rho_min={float(np.min(pr_dbg[..., 0])):.4e} p_min={float(np.min(pr_dbg[..., 3])):.4e} "
                f"rej={rejected} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    prim = conservative_to_primitive(state, gas)
    rho_min = float(np.min(prim[..., 0]))
    p_min = float(np.min(prim[..., 3]))

    # Final-time instantaneous channel maps and 4-region attribution
    if has_channels and status == "COMPLETED":
        _, fin_info = _eval_rhs(state, t, need_maps=True)
        cell_bg = fin_info["cell_bg"]
        cell_aa = fin_info["cell_aa"]
        cell_at = fin_info["cell_at"]
    else:
        cell_bg = np.zeros((ny, nx), dtype=np.float64)
        cell_aa = np.zeros((ny, nx), dtype=np.float64)
        cell_at = np.zeros((ny, nx), dtype=np.float64)

    attr = _dmr_spatial_attribution(state, mesh, gas, cell_bg, cell_aa, cell_at, t)
    zone_map = attr.pop("zone_map")
    e_tot = e_bg + e_aa + e_at

    row = {
        "grid": f"{nx}x{ny}", "nx": nx, "ny": ny, "label": label, "kind": kind,
        "q_aa": q_aa, "q_at": q_at, "status": status, "error": err_msg,
        "final_time": t, "steps": steps, "rejected_trials": rejected, "wall_s": wall_s,
        "m_max": m_max if has_channels else float("nan"),
        "rho_min": rho_min, "p_min": p_min,
        "E_bg": e_bg if has_channels else float("nan"),
        "E_aa": e_aa if has_channels else float("nan"),
        "E_at": e_at if has_channels else float("nan"),
        "E_total": e_tot if has_channels else float("nan"),
        **attr,
    }
    print(
        f"[WP3B-DMR] {row['grid']:7s} {label:16s} {status:9s} steps={steps:4d} ({wall_s:5.1f}s) | "
        f"m_max={row['m_max']:5.2f} rho_min={rho_min:.3f} x_stem={row['x_stem_foot']:.3f} "
        f"kink={row['stem_kink_rms_cells']:.3f} | at[obl/stem/slip]={100*row['at_share_oblique']:.1f}/"
        f"{100*row['at_share_stem']:.1f}/{100*row['at_share_slip']:.2f}%",
        flush=True,
    )
    payload: dict[str, object] = {"row": row, "key": f"{nx}x{ny}_{label}"}
    payload["rho"] = prim[..., 0].astype(np.float32)
    payload["p"] = prim[..., 3].astype(np.float32)
    if has_channels:
        payload["cell_bg"] = cell_bg.astype(np.float32)
        payload["cell_aa"] = cell_aa.astype(np.float32)
        payload["cell_at"] = cell_at.astype(np.float32)
        payload["zone_map"] = zone_map
    return payload


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    verify_errs = verify_numba_kernels()
    print("[WP3B] All 5 Numba kernels verified against frozen baselines:", verify_errs, flush=True)

    # Skip Part 1A-1C if already saved from verified run
    if not (OUT_DIR / "wp3b_part1c_2d_high_mach.csv").exists():
        # --- Part 1A: 1D Stationary High-Mach Shocks (M=10, 20) ---
        print("[WP3B] Running Part 1A (1D M=10, 20 shocks + SOS-v4 fail-closed audit)...", flush=True)
        rows_1a = []
        profiles_1a = {}
        for mach in (10.0, 20.0):
            states_mach = {}
            for label, kind, q_aa, q_at in [
                ("SOS_v4", "sos_v4", 13.2, 0.0),
                ("A_u", "unified", 13.2, 0.0),
                ("B_u", "unified", 3.96, 0.0),
                ("D_u", "unified", 3.96, 0.396),
                ("TeCNO2_Du", "tecno2", 3.96, 0.396),
            ]:
                row, st = _run_1d_high_mach_shock(mach, label, kind, q_aa, q_at)
                rows_1a.append(row)
                if st is not None:
                    states_mach[label] = st
                    pr = conservative_to_primitive(st, IdealGas(1.4))[0]
                    profiles_1a[f"M{int(mach)}_{label}_rho"] = pr[:, 0]
                    profiles_1a[f"M{int(mach)}_{label}_p"] = pr[:, 3]
            diff_bd = float(np.max(np.abs(states_mach["D_u"] - states_mach["B_u"])))
            print(f"[WP3B-1D] M={mach:.0f} exact 1D silence max|U(D_u)-U(B_u)| = {diff_bd:.3e}", flush=True)
            for r in rows_1a:
                if r["mach"] == mach and r["label"] == "D_u":
                    r["max_diff_vs_Bu"] = diff_bd
                elif "max_diff_vs_Bu" not in r:
                    r["max_diff_vs_Bu"] = float("nan")

        with (OUT_DIR / "wp3b_part1a_1d_high_mach.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_1a[0].keys()))
            w.writeheader()
            w.writerows(rows_1a)
        np.savez_compressed(OUT_DIR / "wp3b_part1a_1d_profiles.npz", **profiles_1a)

        print("[WP3B] Running Part 1B (M=10, 20 near-1D O(eps^2) scaling)...", flush=True)
        rows_1b = run_part1b_scaling()
        with (OUT_DIR / "wp3b_part1b_scaling_m10_m20.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_1b[0].keys()))
            w.writeheader()
            w.writerows(rows_1b)

        jobs_1c = []
        for mach in (10.0, 20.0):
            for label, kind, q_aa, q_at in [
                ("A_u", "unified", 13.2, 0.0),
                ("B_u", "unified", 3.96, 0.0),
                ("D_u", "unified", 3.96, 0.396),
                ("D_u_3x", "unified", 3.96, 1.188),
                ("M4b_Beccantini", "m4b", 3.96, 0.1575),
            ]:
                jobs_1c.append({"mach": mach, "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at})
        rows_1c = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for fut in as_completed([ex.submit(_run_2d_high_mach_shock, j) for j in jobs_1c]):
                rows_1c.append(fut.result())
        rows_1c.sort(key=lambda r: (r["mach"], r["label"]))
        with (OUT_DIR / "wp3b_part1c_2d_high_mach.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_1c[0].keys()))
            w.writeheader()
            w.writerows(rows_1c)
    else:
        print("[WP3B] Part 1A/1B/1C already saved; proceeding directly to Part 2 (Mach 10 DMR)...", flush=True)

    # --- Part 2: Woodward-Colella Mach 10 DMR (480x120 full + 960x240 key verification) ---
    # Schedule longest jobs (960x240 + TeCNO2) first for minimum makespan!
    jobs_dmr = [
        # 960x240 high-resolution verification (start immediately!)
        {"nx": 960, "ny": 240, "label": "B_u", "kind": "unified", "q_aa": 3.96, "q_at": 0.0, "cfl": 0.22},
        {"nx": 960, "ny": 240, "label": "D_u", "kind": "unified", "q_aa": 3.96, "q_at": 0.396, "cfl": 0.22},
        {"nx": 960, "ny": 240, "label": "D_u_3x", "kind": "unified", "q_aa": 3.96, "q_at": 1.188, "cfl": 0.20},
        # 480x120 main suite
        {"nx": 480, "ny": 120, "label": "TeCNO2_Bu", "kind": "tecno2", "q_aa": 3.96, "q_at": 0.0, "cfl": 0.15},
        {"nx": 480, "ny": 120, "label": "TeCNO2_Du", "kind": "tecno2", "q_aa": 3.96, "q_at": 0.396, "cfl": 0.15},
        {"nx": 480, "ny": 120, "label": "MUSCL_MC_Du", "kind": "muscl_mc", "q_aa": 3.96, "q_at": 0.396, "cfl": 0.15},
        {"nx": 480, "ny": 120, "label": "B_u", "kind": "unified", "q_aa": 3.96, "q_at": 0.0, "cfl": 0.22},
        {"nx": 480, "ny": 120, "label": "D_u", "kind": "unified", "q_aa": 3.96, "q_at": 0.396, "cfl": 0.22},
        {"nx": 480, "ny": 120, "label": "D_u_3x", "kind": "unified", "q_aa": 3.96, "q_at": 1.188, "cfl": 0.20},
        {"nx": 480, "ny": 120, "label": "M4b_Beccantini", "kind": "m4b", "q_aa": 3.96, "q_at": 0.1575, "cfl": 0.22},
        {"nx": 480, "ny": 120, "label": "Roe_HH", "kind": "roe", "q_aa": 0.0, "q_at": 0.0, "cfl": 0.35},
        {"nx": 480, "ny": 120, "label": "HLLEMCC", "kind": "hllemcc", "q_aa": 0.0, "q_at": 0.0, "cfl": 0.35},
    ]
    cache_dir = OUT_DIR / "dmr_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dmr_results = []
    pending_jobs = []
    for j in jobs_dmr:
        ck = f"{j['nx']}x{j['ny']}_{j['label']}"
        jp = cache_dir / f"{ck}.json"
        npzp = cache_dir / f"{ck}.npz"
        if jp.exists() and npzp.exists():
            row = json.loads(jp.read_text(encoding="utf-8"))
            z = np.load(npzp)
            item: dict[str, object] = {"row": row, "key": ck}
            for fn in z.files:
                item[fn] = z[fn]
            dmr_results.append(item)
            print(f"[WP3B-DMR] Loaded cached {ck} ({row['status']}, steps={row['steps']})", flush=True)
        else:
            pending_jobs.append(j)

    if pending_jobs:
        print(f"[WP3B] Launching {len(pending_jobs)} remaining Mach-10 DMR runs across {min(8, len(pending_jobs))} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=min(8, len(pending_jobs))) as ex:
            for fut in as_completed([ex.submit(_run_dmr_case, j) for j in pending_jobs]):
                item = fut.result()
                dmr_results.append(item)
                ck = str(item["key"])
                (cache_dir / f"{ck}.json").write_text(json.dumps(item["row"], indent=2), encoding="utf-8")
                arrs = {fn: item[fn] for fn in ("rho", "p", "cell_bg", "cell_aa", "cell_at", "zone_map") if fn in item}
                np.savez_compressed(cache_dir / f"{ck}.npz", **arrs)

    dmr_results.sort(key=lambda item: (item["row"]["nx"], item["row"]["label"]))
    rows_dmr = [item["row"] for item in dmr_results]
    with (OUT_DIR / "wp3b_part2_dmr_m10_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_dmr[0].keys()))
        w.writeheader()
        w.writerows(rows_dmr)

    dmr_fields = {}
    for item in dmr_results:
        k = str(item["key"])
        for field_name in ("rho", "p", "cell_bg", "cell_aa", "cell_at", "zone_map"):
            if field_name in item:
                dmr_fields[f"{k}__{field_name}"] = item[field_name]
    np.savez_compressed(OUT_DIR / "wp3b_part2_dmr_fields.npz", **dmr_fields)

    manifest = {
        "benchmark": "WP3B High-Mach Shocks (M=10, 20) + Woodward-Colella Mach 10 DMR",
        "numba_kernel_verification": verify_errs,
        "total_wall_s": time.perf_counter() - t_all,
    }
    (OUT_DIR / "wp3b_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[WP3B] ALL COMPLETE in {manifest['total_wall_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
