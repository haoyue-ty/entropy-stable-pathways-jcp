"""WP8-2: Unified multi-indicator shock-front extraction for High-Mach M=10, 20.

Reproduces the EXACT terminal 2D flowfields of Table A2 (128x32, CFL=0.08,
M=10 t_f=0.04 and M=20 t_f=0.02) across ALL 9 compared schemes:
  B_u, D_u (ES-Ac 1x), D_u_3x (ES-Ac 3x), TAV_Ac_1x, TAV_Ac_3x,
  M4b_Beccantini (TAV-Pr 1x), M4b_3x (TAV-Pr 3x), HLLE, HLLEMCC.

Verifies exact match against wp3b_part1c_2d_high_mach.csv, caches all fields to
outputs/wp8_2_high_mach_fields.npz, and uniformly applies four reproducible
front-extraction operators:
  1. first_p50    : First upward crossing of p_norm = 0.50 (baseline Table A2)
  2. last_p50     : Last monotone upward crossing of p_norm = 0.50 (main shock)
  3. max_grad     : Sub-cell parabolic peak of positive pressure gradient dp/dx
  4. grad_centroid: Threshold-free positive pressure-gradient-weighted centroid

Also computes:
  - Threshold sensitivity sweep tau in [0.20, 0.80] for first & last crossings
  - Full-field cross-validation metrics: transverse pressure non-uniformity
    std_y(p_norm) (both global and shock-band) and max|v| / RMS(v).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_hlle_flux,
    nb_hllemcc_flux,
    nb_m4b_flux,
    nb_m4j_flux,
    nb_unified_flux,
    verify_numba_kernels,
)
from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
)
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import stable_timestep

OUT_DIR = Path(__file__).resolve().parent / "outputs"
WP2_SUPP_JSON = ROOT / "experiments/jcp_revision_v2/wp2_matched_total_budget/outputs/wp2_tav_ac_supplement.json"
REF_CSV = ROOT / "experiments/jcp_revision_v2/wp3_multidim_robustness/wp3b_high_mach_dmr/outputs/wp3b_part1c_2d_high_mach.csv"
M4B_3X_COEFF = 0.5017894055556844
SSPRK3_W = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)


def _is_physical(state: np.ndarray, gas: IdealGas) -> bool:
    if not np.all(np.isfinite(state)) or np.any(state[..., 0] <= 0.0):
        return False
    p = pressure(state, gas)
    return bool(np.all(np.isfinite(p)) and np.all(p > 0.0))


def run_2d_high_mach_with_field(job: dict[str, object]) -> tuple[dict[str, object], np.ndarray]:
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
    cfl = 0.08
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
        bg = float(mesh.dy * np.sum(cx["pi_bg"]) + mesh.dx * np.sum(cy["pi_bg"][:-1, :]))
        aa = float(mesh.dy * np.sum(cx["pi_aa"]) + mesh.dx * np.sum(cy["pi_aa"][:-1, :]))
        at = float(mesh.dy * np.sum(cx["pi_at"]) + mesh.dx * np.sum(cy["pi_at"][:-1, :]))
        at_sh = float(mesh.dy * np.sum(cx["pi_at"][:, x_mask]) + mesh.dx * np.sum(cy["pi_at"][:-1, :][:, y_mask]))
        mm = max(float(cx["m_max"]), float(cy["m_max"]))
        return rhs, {"bg": bg, "aa": aa, "at": at, "at_sh": at_sh, "m_max": mm}

    t = 0.0
    steps = 0
    dt_try = None
    e_bg = e_aa = e_at = e_at_sh = m_max = 0.0
    while t < final_time - 1.0e-12:
        dt_cap = min(stable_timestep(state, mesh, gas, cfl), final_time - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        accepted = False
        for _ in range(20):
            r0, d0 = _rhs_2d(state)
            u1 = state + dt * r0
            if not _is_physical(u1, gas):
                dt *= 0.5; continue
            r1, d1 = _rhs_2d(u1)
            u2 = 0.75 * state + 0.25 * (u1 + dt * r1)
            if not _is_physical(u2, gas):
                dt *= 0.5; continue
            r2, d2 = _rhs_2d(u2)
            u3 = (state + 2.0 * (u2 + dt * r2)) / 3.0
            if not _is_physical(u3, gas):
                dt *= 0.5; continue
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
        if not accepted:
            raise RuntimeError(f"2D M={mach} {label} failed at t={t}")
        t += dt
        steps += 1

    prim = conservative_to_primitive(state, gas)
    meta = {
        "mach": mach, "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at,
        "steps": steps, "m_max": m_max,
        "rho_min": float(np.min(prim[..., 0])),
        "p_min": float(np.min(prim[..., 3])),
        "E_tan": e_at,
        "Lambda_s": float(e_at_sh / e_at) if e_at > 0 else float("nan"),
    }
    return meta, prim


def extract_front_curves(p_norm: np.ndarray, x: np.ndarray, dx: float, tau: float = 0.5) -> dict[str, np.ndarray]:
    """Apply all four unified front extraction rules to a (ny, nx) normalized pressure field."""
    ny, nx = p_norm.shape
    x_first = np.empty(ny, dtype=float)
    x_last = np.empty(ny, dtype=float)
    x_maxg = np.empty(ny, dtype=float)
    x_maxg_disc = np.empty(ny, dtype=float)
    x_cent = np.empty(ny, dtype=float)
    x_cent_abs = np.empty(ny, dtype=float)
    widths = np.empty(ny, dtype=float)
    shoulder_jump_rows = 0

    xf_mid = 0.5 * (x[:-1] + x[1:])  # length nx - 1

    for j in range(ny):
        pj = p_norm[j]
        # 1. First upward crossing of tau
        i_first = int(np.flatnonzero(pj >= tau)[0])
        x_first[j] = x[i_first - 1] + (tau - pj[i_first - 1]) * dx / max(pj[i_first] - pj[i_first - 1], 1e-15)

        # 2. Last monotone upward crossing of tau (last index i where pj[i-1] < tau <= pj[i])
        up_idx = np.flatnonzero((pj[:-1] < tau) & (pj[1:] >= tau)) + 1
        i_last = int(up_idx[-1])
        x_last[j] = x[i_last - 1] + (tau - pj[i_last - 1]) * dx / max(pj[i_last] - pj[i_last - 1], 1e-15)
        if i_last != i_first:
            shoulder_jump_rows += 1

        # Shock width (10-90% first crossings, matching existing convention)
        i10 = int(np.flatnonzero(pj >= 0.1)[0])
        i90 = int(np.flatnonzero(pj >= 0.9)[0])
        x10 = x[i10 - 1] + (0.1 - pj[i10 - 1]) * dx / max(pj[i10] - pj[i10 - 1], 1e-15)
        x90 = x[i90 - 1] + (0.9 - pj[i90 - 1]) * dx / max(pj[i90] - pj[i90 - 1], 1e-15)
        widths[j] = x90 - x10

        # 3. Maximum positive pressure gradient (with 3-point sub-cell parabolic refinement)
        dp = pj[1:] - pj[:-1]
        kmax = int(np.argmax(dp))
        x_maxg_disc[j] = xf_mid[kmax]
        if 0 < kmax < len(dp) - 1:
            g_m, g_0, g_p = dp[kmax - 1], dp[kmax], dp[kmax + 1]
            denom = g_m - 2.0 * g_0 + g_p
            if abs(denom) > 1e-15:
                shift = np.clip(0.5 * (g_m - g_p) / denom, -0.5, 0.5)
            else:
                shift = 0.0
            x_maxg[j] = xf_mid[kmax] + shift * dx
        else:
            x_maxg[j] = xf_mid[kmax]

        # 4. Positive pressure-gradient-weighted centroid (threshold-free)
        w_pos = np.maximum(dp, 0.0)
        x_cent[j] = float(np.sum(xf_mid * w_pos) / max(np.sum(w_pos), 1e-15))
        w_abs = np.abs(dp)
        x_cent_abs[j] = float(np.sum(xf_mid * w_abs) / max(np.sum(w_abs), 1e-15))

    return {
        "first": x_first,
        "last": x_last,
        "max_grad": x_maxg,
        "max_grad_disc": x_maxg_disc,
        "grad_centroid": x_cent,
        "grad_centroid_abs": x_cent_abs,
        "widths": widths,
        "shoulder_jump_rows": np.array([shoulder_jump_rows]),
    }


def front_metrics(x_curve: np.ndarray) -> tuple[float, float]:
    ny = len(x_curve)
    resid = x_curve - np.mean(x_curve)
    rms = float(np.sqrt(np.mean(resid ** 2)))
    spec = np.abs(np.fft.rfft(resid)) ** 2 / (ny * ny)
    ehf = float(np.sum(spec[5:]))
    return rms, ehf


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_numba_kernels()
    supp = json.loads(WP2_SUPP_JSON.read_text(encoding="utf-8"))
    c_i = float(supp["c_tav_J_regime1"])
    c_ii = float(supp["c_tav_J_regime2"])

    with REF_CSV.open("r", encoding="utf-8", newline="") as f:
        ref_map = {(float(r["mach"]), r["label"]): r for r in csv.DictReader(f)}

    scheme_list = [
        ("B_u", "unified", 3.96, 0.0),
        ("D_u", "unified", 3.96, 0.396),
        ("D_u_3x", "unified", 3.96, 1.188),
        ("TAV_Ac_1x", "m4j", 3.96, c_i),
        ("TAV_Ac_3x", "m4j", 3.96, c_ii),
        ("M4b_Beccantini", "m4b", 3.96, 0.1575),
        ("M4b_3x", "m4b", 3.96, M4B_3X_COEFF),
        ("HLLE", "hlle", 0.0, 0.0),
        ("HLLEMCC", "hllemcc", 0.0, 0.0),
    ]

    gas = IdealGas(1.4)
    nx, ny = 128, 32
    dx = 1.0 / nx
    x = (np.arange(nx) + 0.5) * dx
    taus = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

    fields_npz = OUT_DIR / "wp8_2_high_mach_fields.npz"
    cached = dict(np.load(fields_npz)) if fields_npz.exists() else {}

    summary_rows = []
    sens_rows = []
    t0_all = time.perf_counter()

    for mach in (10.0, 20.0):
        pre, post = normal_shock_states(mach, gas)
        for label, kind, q_aa, q_at in scheme_list:
            fkey = f"M{int(mach)}_{label}_prim"
            if fkey in cached:
                prim = cached[fkey]
                ref = ref_map[(mach, label)]
                meta = {
                    "mach": mach, "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at,
                    "steps": int(ref["steps"]), "m_max": float(ref["m_max"]),
                    "rho_min": float(np.min(prim[..., 0])),
                    "p_min": float(np.min(prim[..., 3])),
                    "E_tan": float(ref["E_at"]),
                    "Lambda_s": float(ref["Lambda_s"]) if ref["Lambda_s"] != "nan" else float("nan"),
                }
            else:
                t_run = time.perf_counter()
                meta, prim = run_2d_high_mach_with_field({
                    "mach": mach, "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at
                })
                cached[fkey] = prim
                print(f"  Ran M={int(mach)} {label:15s} ({meta['steps']} steps, {time.perf_counter()-t_run:.1f}s)", flush=True)

            p_norm = (prim[..., 3] - pre[3]) / (post[3] - pre[3])
            curves = extract_front_curves(p_norm, x, dx, tau=0.50)

            rms_first, ehf_first = front_metrics(curves["first"])
            rms_last, ehf_last = front_metrics(curves["last"])
            rms_maxg, ehf_maxg = front_metrics(curves["max_grad"])
            rms_cent, ehf_cent = front_metrics(curves["grad_centroid"])
            ws = float(np.mean(curves["widths"]))

            # Verify exact agreement with canonical wp3b_part1c_2d_high_mach.csv
            ref = ref_map[(mach, label)]
            err_rho = abs(meta["rho_min"] - float(ref["rho_min"]))
            err_rms = abs(rms_first - float(ref["front_rms"]))
            err_ehf = abs(ehf_first - float(ref["front_high_k"]))
            if err_rho > 1e-10 or err_rms > 1e-10 or err_ehf > 1e-10:
                print(f"  [WARN] Diff vs ref for M={int(mach)} {label}: drho={err_rho:.2e}, drms={err_rms:.2e}, dehf={err_ehf:.2e}", flush=True)

            # Full-field transverse non-uniformity & transverse velocity cross-validation
            std_y_rms_all = float(np.sqrt(np.mean(np.var(p_norm, axis=0))))
            std_y_mean_all = float(np.mean(np.std(p_norm, axis=0)))
            shock_band = (x >= 0.35) & (x <= 0.65)
            std_y_rms_band = float(np.sqrt(np.mean(np.var(p_norm[:, shock_band], axis=0))))
            max_abs_v = float(np.max(np.abs(prim[..., 2])))
            rms_v = float(np.sqrt(np.mean(prim[..., 2] ** 2)))

            row = {
                "mach": mach,
                "label": label,
                "rho_min": meta["rho_min"],
                "shock_width": ws,
                "shock_width_cells": ws / dx,
                "shoulder_jump_rows": int(curves["shoulder_jump_rows"][0]),
                "rms_first_p50": rms_first,
                "ehf_first_p50": ehf_first,
                "rms_last_p50": rms_last,
                "ehf_last_p50": ehf_last,
                "rms_max_grad": rms_maxg,
                "ehf_max_grad": ehf_maxg,
                "rms_grad_centroid": rms_cent,
                "ehf_grad_centroid": ehf_cent,
                "std_y_pnorm_rms_all": std_y_rms_all,
                "std_y_pnorm_mean_all": std_y_mean_all,
                "std_y_pnorm_rms_band": std_y_rms_band,
                "max_abs_v": max_abs_v,
                "rms_v": rms_v,
                "E_tan": meta["E_tan"],
                "Lambda_s": meta["Lambda_s"],
            }
            summary_rows.append(row)

            # Threshold sensitivity sweep (M=20 and M=10)
            for tau in taus:
                c_t = extract_front_curves(p_norm, x, dx, tau=tau)
                rf, ef = front_metrics(c_t["first"])
                rl, el = front_metrics(c_t["last"])
                sens_rows.append({
                    "mach": mach,
                    "label": label,
                    "tau": tau,
                    "jump_rows": int(c_t["shoulder_jump_rows"][0]),
                    "rms_first": rf,
                    "ehf_first": ef,
                    "rms_last": rl,
                    "ehf_last": el,
                })

    np.savez_compressed(fields_npz, **cached)

    sum_csv = OUT_DIR / "wp8_2_high_mach_multi_front.csv"
    with sum_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    sens_csv = OUT_DIR / "wp8_2_threshold_sensitivity.csv"
    with sens_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_rows)

    print(f"\n[WP8-2] Done in {time.perf_counter()-t0_all:.1f}s. M=20 summary:", flush=True)
    print(f"{'Label':15s} {'rho_min':>7s} {'jmp':>3s} {'RMS_1st':>8s} {'RMS_lst':>8s} {'RMS_mg':>8s} {'RMS_cnt':>8s} | {'EHF_1st':>9s} {'EHF_lst':>9s} {'EHF_cnt':>9s} | {'stdY_all':>8s} {'max|v|':>6s}")
    for r in summary_rows:
        if r["mach"] == 20.0:
            print(f"{r['label']:15s} {r['rho_min']:7.4f} {r['shoulder_jump_rows']:3d} "
                  f"{r['rms_first_p50']:8.5f} {r['rms_last_p50']:8.5f} {r['rms_max_grad']:8.5f} {r['rms_grad_centroid']:8.5f} | "
                  f"{r['ehf_first_p50']:9.2e} {r['ehf_last_p50']:9.2e} {r['ehf_grad_centroid']:9.2e} | "
                  f"{r['std_y_pnorm_rms_all']:8.4f} {r['max_abs_v']:6.2f}")


if __name__ == "__main__":
    main()
