"""WP3A: Authentic Quirk (1994) Odd-Even Decoupling Benchmark Suite.

Evaluates a moving Mach-6 shock propagating down a centerline-perturbed duct
(Y[j_mid, i] += (-1)^i * delta_y) with exact GCL curvilinear finite volumes:
  - Main grid: 400 x 20 on [0, 400] x [0, 20], T = 55.0 (330-cell travel)
  - Long-duct verification: 800 x 20 on [0, 800] x [0, 20], T = 115.0 (690-cell travel)
  - Perturbations: delta_y in {1e-6, 1e-3}
  - Schemes: Roe (HH), Matrix ES-Roe (Gouasmi M6), HLLE, HLLEMCC (Kemm 2018),
    A_u (13.2, 0), B_u (3.96, 0), D_u (3.96, 0.396), M4b (Beccantini NS-TAV),
    and sharp-shock low-q_aa sweep q_aa in {0.5, 1.0, 2.0, 3.96} x q_at.
"""
from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.jcp_revision_v2.wp3_multidim_robustness.fast_pathway_kernel import (
    fast_m4b_ns_tav_flux_and_channels,
    fast_unified_flux_and_channels,
    verify_against_frozen_baseline,
)
from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
)
from solver.core.positivity_ssprk import backtrack_ssprk3_step
from solver.core.structured_curvilinear_fv import (
    StructuredQuadMesh,
    _assemble_face_pairs,
    quirk_1994_mesh,
    structured_curvilinear_rhs,
    structured_curvilinear_timestep,
)
from solver.fluxes.baselines_tangential import chandrashekar_es_roe_flux
from solver.fluxes.hlle import hlle_flux
from solver.fluxes.hllemcc import hllemcc_flux
from solver.fluxes.roe import roe_flux


OUT_DIR = Path(__file__).resolve().parent / "outputs"
SSPRK3_WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)


def moving_shock_states(mach: float, gas: IdealGas) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (pre_shock, post_shock, shock_speed) for a right-moving shock into quiescent gas."""
    rho_r, p_r = 1.4, 1.0
    a_r = float(np.sqrt(gas.gamma * p_r / rho_r))
    shock_speed = float(mach) * a_r
    rho_ratio = (gas.gamma + 1.0) * mach * mach / ((gas.gamma - 1.0) * mach * mach + 2.0)
    p_ratio = 1.0 + 2.0 * gas.gamma * (mach * mach - 1.0) / (gas.gamma + 1.0)
    pre = np.array([rho_r, 0.0, 0.0, p_r], dtype=float)
    post = np.array(
        [rho_r * rho_ratio, shock_speed * (1.0 - 1.0 / rho_ratio), 0.0, p_r * p_ratio],
        dtype=float,
    )
    return pre, post, shock_speed


def _stage_rhs_and_channels(
    state: np.ndarray,
    mesh: StructuredQuadMesh,
    bcs: BoundarySet,
    gas: IdealGas,
    kind: str,
    q_aa: float,
    q_at: float,
    x_shock_ref: float,
    band_half_width: float = 12.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute curvilinear RHS and exact facewise channel entropy rates in one fused pass."""
    xi_l, xi_r, eta_l, eta_r = _assemble_face_pairs(state, mesh, bcs, gas)
    if kind == "acoustic_es":
        xi_f, xi_ch = fast_unified_flux_and_channels(
            xi_l, xi_r, mesh.xi_face_normals, gas, q_aa=q_aa, q_at=q_at, return_channels=True
        )
        eta_f, eta_ch = fast_unified_flux_and_channels(
            eta_l, eta_r, mesh.eta_face_normals, gas, q_aa=q_aa, q_at=q_at, return_channels=True
        )
    elif kind == "m4b":
        xi_f, xi_ch = fast_m4b_ns_tav_flux_and_channels(
            xi_l, xi_r, mesh.xi_face_normals, gas, q_aa=q_aa, c_tav=q_at, return_channels=True
        )
        eta_f, eta_ch = fast_m4b_ns_tav_flux_and_channels(
            eta_l, eta_r, mesh.eta_face_normals, gas, q_aa=q_aa, c_tav=q_at, return_channels=True
        )
    else:
        raise ValueError(f"Channel observer not defined for kind={kind!r}")

    xi_fl = xi_f * mesh.xi_face_lengths[..., None]
    eta_fl = eta_f * mesh.eta_face_lengths[..., None]
    rhs = -(xi_fl[:, 1:] - xi_fl[:, :-1] + eta_fl[1:, :] - eta_fl[:-1, :]) / mesh.areas[..., None]

    # Interior + boundary facewise channel entropy rates
    xi_len = mesh.xi_face_lengths
    eta_len = mesh.eta_face_lengths
    xi_mask = np.abs(mesh.xi_face_centers[..., 0] - x_shock_ref) <= band_half_width
    eta_mask = np.abs(mesh.eta_face_centers[..., 0] - x_shock_ref) <= band_half_width

    dot_bg = float(np.sum(xi_len * xi_ch["pi_bg"]) + np.sum(eta_len * eta_ch["pi_bg"]))
    dot_aa = float(np.sum(xi_len * xi_ch["pi_aa"]) + np.sum(eta_len * eta_ch["pi_aa"]))
    dot_at = float(np.sum(xi_len * xi_ch["pi_at"]) + np.sum(eta_len * eta_ch["pi_at"]))
    dot_at_shock = float(
        np.sum(xi_len[xi_mask] * xi_ch["pi_at"][xi_mask])
        + np.sum(eta_len[eta_mask] * eta_ch["pi_at"][eta_mask])
    )
    m_max = max(float(np.max(xi_ch["m"])), float(np.max(eta_ch["m"])))
    return rhs, {
        "dotE_bg": dot_bg,
        "dotE_aa": dot_aa,
        "dotE_at": dot_at,
        "dotE_at_shock": dot_at_shock,
        "dotE_total": dot_bg + dot_aa + dot_at,
        "m_max": m_max,
    }


def _extract_front_metrics(
    state: np.ndarray,
    mesh: StructuredQuadMesh,
    gas: IdealGas,
    pre: np.ndarray,
    post: np.ndarray,
) -> dict[str, float]:
    """Compute row-by-row 10-50-90 shock crossings, front RMS, and odd-even amplitudes."""
    prim = conservative_to_primitive(state, gas)
    rho = prim[..., 0]
    v = prim[..., 2]
    p = prim[..., 3]
    ny, nx = rho.shape
    xc = mesh.cell_centers[..., 0]

    # Shock transitions from post (left, high p) to pre (right, low p)
    p_jump = float(post[3] - pre[3])
    p_norm = (p - pre[3]) / p_jump

    x50_rows = []
    width_rows = []
    for j in range(ny):
        xj = xc[j]
        pj = p_norm[j]
        # Find main 0.5 crossing (steepest descent)
        cross50 = np.flatnonzero((pj[:-1] - 0.5) * (pj[1:] - 0.5) <= 0.0)
        if cross50.size == 0:
            continue
        idx50 = int(cross50[np.argmax(np.abs(pj[cross50 + 1] - pj[cross50]))])
        denom = pj[idx50 + 1] - pj[idx50]
        x50 = xj[idx50] + (0.5 - pj[idx50]) * (xj[idx50 + 1] - xj[idx50]) / denom if denom != 0 else xj[idx50]
        x50_rows.append(float(x50))

        # Local 0.9 (left of x50) and 0.1 (right of x50)
        cross90 = np.flatnonzero((pj[:-1] - 0.9) * (pj[1:] - 0.9) <= 0.0)
        cross10 = np.flatnonzero((pj[:-1] - 0.1) * (pj[1:] - 0.1) <= 0.0)
        c90_left = []
        for idx in cross90:
            d = pj[idx + 1] - pj[idx]
            xv = xj[idx] + (0.9 - pj[idx]) * (xj[idx + 1] - xj[idx]) / d if d != 0 else xj[idx]
            if xv <= x50 + 1.0e-12:
                c90_left.append(float(xv))
        c10_right = []
        for idx in cross10:
            d = pj[idx + 1] - pj[idx]
            xv = xj[idx] + (0.1 - pj[idx]) * (xj[idx + 1] - xj[idx]) / d if d != 0 else xj[idx]
            if xv >= x50 - 1.0e-12:
                c10_right.append(float(xv))
        if c90_left and c10_right:
            width_rows.append(min(c10_right) - max(c90_left))

    x50_arr = np.asarray(x50_rows, dtype=float)
    front_rms = float(np.std(x50_arr)) if x50_arr.size > 1 else float("nan")
    front_ptp = float(np.ptp(x50_arr)) if x50_arr.size > 1 else float("nan")
    mean_width = float(np.mean(width_rows)) if width_rows else float("nan")

    # Odd-even metrics
    y_span_rho = float(np.max(np.ptp(rho, axis=0)))
    y_span_p = float(np.max(np.ptp(p, axis=0)))
    mid = ny // 2
    centerline_rho_diff = float(np.max(np.abs(rho[mid, :] - rho[mid - 1, :])))
    centerline_p_diff = float(np.max(np.abs(p[mid, :] - p[mid - 1, :])))

    # Axial odd-even second-difference amplitude behind shock (x in [x_shock - 80, x_shock - 5])
    x_mean = float(np.mean(x50_arr)) if x50_arr.size else 350.0
    wake_mask = (xc[mid] >= max(30.0, x_mean - 80.0)) & (xc[mid] <= x_mean - 5.0)
    rho_wake = rho[mid, wake_mask]
    if rho_wake.size >= 4:
        alt_wake_rho = float(np.max(np.abs(rho_wake[2:] - 2.0 * rho_wake[1:-1] + rho_wake[:-2])) / 4.0)
    else:
        alt_wake_rho = float("nan")

    return {
        "y_span_rho": y_span_rho,
        "y_span_p": y_span_p,
        "centerline_rho_diff": centerline_rho_diff,
        "centerline_p_diff": centerline_p_diff,
        "alt_wake_rho": alt_wake_rho,
        "max_abs_v": float(np.max(np.abs(v))),
        "front_x50_mean": x_mean,
        "front_rms_cells": front_rms,
        "front_ptp_cells": front_ptp,
        "shock_width_10_90_cells": mean_width,
        "rho_min": float(np.min(rho)),
        "p_min": float(np.min(p)),
    }


def _run_single_case(job: dict[str, object]) -> dict[str, object]:
    """Worker for one Quirk (1994) run with optional stage-weighted entropy integration."""
    label = str(job["label"])
    kind = str(job["kind"])
    q_aa = float(job["q_aa"])
    q_at = float(job["q_at"])
    nx = int(job["nx"])
    ny = int(job["ny"])
    delta_y = float(job["delta_y"])
    final_time = float(job["final_time"])
    cfl = float(job["cfl"])
    save_field = bool(job.get("save_field", False))

    gas = IdealGas(1.4)
    mach = 6.0
    x0 = 20.0
    pre, post, shock_speed = moving_shock_states(mach, gas)
    mesh = quirk_1994_mesh(
        nx=nx, ny=ny, xlim=(0.0, float(nx)), ylim=(0.0, float(ny)), delta_y=delta_y
    )
    xc = mesh.cell_centers[..., 0]
    prim0 = np.broadcast_to(pre, (ny, nx, 4)).copy()
    prim0[xc <= x0] = post
    state = primitive_to_conservative(prim0, gas)
    bcs = BoundarySet(
        Boundary("inflow", post), Boundary("outflow"), Boundary("slip_wall"), Boundary("slip_wall")
    )

    has_channels = kind in ("acoustic_es", "m4b")
    if kind == "roe":
        flux_fn = roe_flux
    elif kind == "es_roe":
        flux_fn = chandrashekar_es_roe_flux
    elif kind == "hlle":
        flux_fn = hlle_flux
    elif kind == "hllemcc":
        flux_fn = hllemcc_flux
    elif kind == "acoustic_es":
        flux_fn = lambda l, r, n, g: fast_unified_flux_and_channels(l, r, n, g, q_aa=q_aa, q_at=q_at)
    elif kind == "m4b":
        flux_fn = lambda l, r, n, g: fast_m4b_ns_tav_flux_and_channels(l, r, n, g, q_aa=q_aa, c_tav=q_at)
    else:
        raise ValueError(f"Unknown kind: {kind!r}")

    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    rejected_total = 0
    dt_try: float | None = None
    status = "COMPLETED"
    error_msg = ""

    e_bg = 0.0
    e_aa = 0.0
    e_at = 0.0
    e_at_shock = 0.0
    m_max_seen = 0.0

    # Time-history trace (about 40-60 evenly spaced samples)
    sample_times = np.linspace(0.0, final_time, 56)
    next_sample_idx = 0
    hist_t: list[float] = []
    hist_yspan_rho: list[float] = []
    hist_max_v: list[float] = []

    def _record_sample(curr_state: np.ndarray, curr_t: float) -> None:
        pr = conservative_to_primitive(curr_state, gas)
        hist_t.append(float(curr_t))
        hist_yspan_rho.append(float(np.max(np.ptp(pr[..., 0], axis=0))))
        hist_max_v.append(float(np.max(np.abs(pr[..., 2]))))

    _record_sample(state, 0.0)
    next_sample_idx = 1

    max_steps = 25000
    while t < final_time - 1.0e-12 and steps < max_steps:
        dt_cap = min(structured_curvilinear_timestep(state, mesh, gas, cfl), final_time - t)
        dt_try = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)

        if not has_channels:
            rhs_fn = lambda st: structured_curvilinear_rhs(st, mesh, bcs, flux_fn, gas)
            try:
                res = backtrack_ssprk3_step(state, rhs_fn, gas, dt_cap, dt_try)
            except Exception as exc:
                status = "FAILED_EXCEPTION"
                error_msg = f"{type(exc).__name__}: {exc}"
                break
            if not res.accepted or res.state is None or res.accepted_dt is None:
                status = res.status
                error_msg = f"Failed positivity at t={t:.4f}"
                break
            state = res.state
            dt = res.accepted_dt
            rejected_total += res.rejected_trials
            dt_try = res.provisional_next_dt
        else:
            # Explicit positivity-aware SSP-RK3 with stage-weighted channel integration
            accepted = False
            dt = dt_try
            for trial_idx in range(20):
                try:
                    x_s0 = x0 + shock_speed * t
                    rhs0, d0 = _stage_rhs_and_channels(state, mesh, bcs, gas, kind, q_aa, q_at, x_s0)
                    u1 = state + dt * rhs0
                    if not (np.all(np.isfinite(u1)) and np.all(u1[..., 0] > 0.0) and np.all(pressure(u1, gas) > 0.0)):
                        dt *= 0.5
                        continue
                    x_s1 = x0 + shock_speed * (t + dt)
                    rhs1, d1 = _stage_rhs_and_channels(u1, mesh, bcs, gas, kind, q_aa, q_at, x_s1)
                    u2 = 0.75 * state + 0.25 * (u1 + dt * rhs1)
                    if not (np.all(np.isfinite(u2)) and np.all(u2[..., 0] > 0.0) and np.all(pressure(u2, gas) > 0.0)):
                        dt *= 0.5
                        continue
                    x_s2 = x0 + shock_speed * (t + 0.5 * dt)
                    rhs2, d2 = _stage_rhs_and_channels(u2, mesh, bcs, gas, kind, q_aa, q_at, x_s2)
                    u3 = (state + 2.0 * (u2 + dt * rhs2)) / 3.0
                    if not (np.all(np.isfinite(u3)) and np.all(u3[..., 0] > 0.0) and np.all(pressure(u3, gas) > 0.0)):
                        dt *= 0.5
                        continue
                    state = u3
                    w0, w1, w2 = SSPRK3_WEIGHTS
                    e_bg += dt * (w0 * d0["dotE_bg"] + w1 * d1["dotE_bg"] + w2 * d2["dotE_bg"])
                    e_aa += dt * (w0 * d0["dotE_aa"] + w1 * d1["dotE_aa"] + w2 * d2["dotE_aa"])
                    e_at += dt * (w0 * d0["dotE_at"] + w1 * d1["dotE_at"] + w2 * d2["dotE_at"])
                    e_at_shock += dt * (
                        w0 * d0["dotE_at_shock"] + w1 * d1["dotE_at_shock"] + w2 * d2["dotE_at_shock"]
                    )
                    m_max_seen = max(m_max_seen, d0["m_max"], d1["m_max"], d2["m_max"])
                    rejected_total += trial_idx
                    dt_try = 1.25 * dt
                    accepted = True
                    break
                except Exception as exc:
                    dt *= 0.5
                    error_msg = f"{type(exc).__name__}: {exc}"
            if not accepted:
                status = "FAILED_POSITIVITY_BACKTRACK"
                break

        t += dt
        steps += 1
        while next_sample_idx < sample_times.size and t >= sample_times[next_sample_idx] - 1.0e-12:
            _record_sample(state, t)
            next_sample_idx += 1

    wall_s = time.perf_counter() - t0
    metrics = _extract_front_metrics(state, mesh, gas, pre, post)
    e_total = e_bg + e_aa + e_at
    loc_frac = e_at_shock / e_at if e_at > 0.0 else float("nan")

    row = {
        "grid": f"{nx}x{ny}",
        "nx": nx,
        "ny": ny,
        "delta_y": delta_y,
        "label": label,
        "kind": kind,
        "q_aa": q_aa,
        "q_at": q_at,
        "status": status,
        "error": error_msg,
        "final_time": t,
        "steps": steps,
        "rejected_trials": rejected_total,
        "wall_s": wall_s,
        "gcl_error": mesh.max_gcl_error(),
        "E_bg": e_bg if has_channels else float("nan"),
        "E_aa": e_aa if has_channels else float("nan"),
        "E_at": e_at if has_channels else float("nan"),
        "E_total": e_total if has_channels else float("nan"),
        "front_localization_Lambda_s": loc_frac if has_channels else float("nan"),
        "m_max": m_max_seen if has_channels else float("nan"),
        **metrics,
    }
    print(
        f"[WP3A] {row['grid']:7s} dy={delta_y:.0e} {label:18s} {status:9s} "
        f"steps={steps:4d} ({wall_s:5.1f}s) | y_span_rho={row['y_span_rho']:.3e} "
        f"max|v|={row['max_abs_v']:.3e} W_s={row['shock_width_10_90_cells']:.2f} "
        f"E_at={row['E_at']:.3e} Lambda_s={row['front_localization_Lambda_s']:.4f}",
        flush=True,
    )

    out_payload: dict[str, object] = {
        "row": row,
        "trace_key": f"{nx}x{ny}_dy{delta_y:.0e}_{label}",
        "hist_t": np.asarray(hist_t, dtype=float),
        "hist_yspan_rho": np.asarray(hist_yspan_rho, dtype=float),
        "hist_max_v": np.asarray(hist_max_v, dtype=float),
    }
    if save_field:
        prim = conservative_to_primitive(state, gas)
        out_payload["rho"] = prim[..., 0].astype(np.float32)
        out_payload["p"] = prim[..., 3].astype(np.float32)
        out_payload["v"] = prim[..., 2].astype(np.float32)
    return out_payload


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_errs = verify_against_frozen_baseline()
    print("[WP3A] Fast kernel verified against frozen baseline:", verify_errs, flush=True)

    jobs: list[dict[str, object]] = []

    # 1. Main 400x20 grid (T=55.0, 330-cell travel) for both delta_y = 1e-6 and 1e-3
    core_schemes = [
        ("Roe_HH", "roe", 0.0, 0.0, 0.4, True),
        ("ES_Roe_M6", "es_roe", 0.0, 0.0, 0.4, True),
        ("HLLE", "hlle", 0.0, 0.0, 0.4, True),
        ("HLLEMCC", "hllemcc", 0.0, 0.0, 0.4, True),
        ("A_u", "acoustic_es", 13.2, 0.0, 0.15, False),
        ("B_u", "acoustic_es", 3.96, 0.0, 0.35, True),
        ("D_u", "acoustic_es", 3.96, 0.396, 0.35, True),
        ("D_u_3x", "acoustic_es", 3.96, 1.188, 0.35, False),
        ("M4b_Beccantini", "m4b", 3.96, 0.1575, 0.35, True),
    ]
    for dy in (1.0e-6, 1.0e-3):
        for label, kind, q_aa, q_at, cfl, save_f in core_schemes:
            jobs.append({
                "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at,
                "nx": 400, "ny": 20, "delta_y": dy, "final_time": 55.0, "cfl": cfl,
                "save_field": save_f and (dy == 1.0e-3 or label in ("Roe_HH", "ES_Roe_M6", "HLLEMCC", "D_u")),
            })

    # 2. Low-q_aa sharp-shock parameter scan on 400x20, delta_y = 1e-3
    for q_aa in (0.5, 1.0, 2.0):
        for q_at in (0.0, 0.396, 1.188):
            jobs.append({
                "label": f"qaa{q_aa:g}_qat{q_at:g}",
                "kind": "acoustic_es", "q_aa": q_aa, "q_at": q_at,
                "nx": 400, "ny": 20, "delta_y": 1.0e-3, "final_time": 55.0, "cfl": 0.35,
                "save_field": False,
            })

    # 3. Long-duct 800x20 verification (T=115.0, 690-cell travel) at delta_y = 1e-3
    long_schemes = [
        ("Roe_HH", "roe", 0.0, 0.0, 0.4),
        ("ES_Roe_M6", "es_roe", 0.0, 0.0, 0.4),
        ("HLLE", "hlle", 0.0, 0.0, 0.4),
        ("HLLEMCC", "hllemcc", 0.0, 0.0, 0.4),
        ("B_u", "acoustic_es", 3.96, 0.0, 0.35),
        ("D_u", "acoustic_es", 3.96, 0.396, 0.35),
        ("M4b_Beccantini", "m4b", 3.96, 0.1575, 0.35),
    ]
    for label, kind, q_aa, q_at, cfl in long_schemes:
        jobs.append({
            "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at,
            "nx": 800, "ny": 20, "delta_y": 1.0e-3, "final_time": 115.0, "cfl": cfl,
            "save_field": False,
        })

    print(f"[WP3A] Launching {len(jobs)} Quirk-1994 runs across 12 workers...", flush=True)
    t_start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_run_single_case, job) for job in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())

    # Sort rows deterministically
    results.sort(key=lambda item: (item["row"]["nx"], item["row"]["delta_y"], item["row"]["label"]))
    rows = [item["row"] for item in results]

    csv_path = OUT_DIR / "wp3a_quirk1994_summary.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    traces: dict[str, np.ndarray] = {}
    fields: dict[str, np.ndarray] = {}
    for item in results:
        key = str(item["trace_key"])
        traces[f"{key}__t"] = item["hist_t"]
        traces[f"{key}__yspan_rho"] = item["hist_yspan_rho"]
        traces[f"{key}__max_v"] = item["hist_max_v"]
        if "rho" in item:
            fields[f"{key}__rho"] = item["rho"]
            fields[f"{key}__p"] = item["p"]
            fields[f"{key}__v"] = item["v"]

    np.savez_compressed(OUT_DIR / "wp3a_traces.npz", **traces)
    np.savez_compressed(OUT_DIR / "wp3a_fields.npz", **fields)
    manifest = {
        "benchmark": "Quirk (1994) authentic odd-even centerline-perturbed Mach-6 shock duct",
        "fast_kernel_verification": verify_errs,
        "total_runs": len(rows),
        "total_wall_s": time.perf_counter() - t_start,
    }
    (OUT_DIR / "wp3a_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[WP3A] ALL {len(rows)} runs complete in {manifest['total_wall_s']:.1f}s -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
