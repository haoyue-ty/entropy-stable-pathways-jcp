"""Extend B2 stationary long-time suite with noise_Bu, noise_Du3x, and isotropic (1:1) controls."""
from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.wp5_fourier_dynamics.run_wp5_stationary_longtime import (
    CFL,
    EPS,
    FINAL_TIME,
    FROZEN_BASE,
    OUT_DIR,
    Q_AA,
    SSPRK3_W,
    _directional_rates,
    _front_diagnostics,
    _plot_sm_s7_figure,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_cartesian_dt,
    nb_cartesian_unified_rhs,
    nb_is_physical,
    verify_numba_kernels,
)
from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.euler import IdealGas, conservative_to_primitive, primitive_to_conservative
from solver.core.mesh import CartesianMesh


def _run_extra(job: dict[str, object]) -> dict[str, object]:
    name = str(job["name"])
    q_at = float(job["q_at"])
    ly = float(job["ly"])
    t0 = time.perf_counter()

    gas = IdealGas(1.4)
    ubar = np.load(FROZEN_BASE)["Ubar"]
    nx = int(ubar.shape[0])
    ny = 32
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=(0.0, ly))
    pre, post = normal_shock_states(6.0, gas)
    bcs = BoundarySet(
        Boundary("inflow", pre), Boundary("outflow"), Boundary("periodic"), Boundary("periodic")
    )
    x = (np.arange(nx) + 0.5) * mesh.dx
    a_pre = float(np.sqrt(gas.gamma * pre[3] / pre[0]))
    shock_env = np.exp(-((x - 0.5) / 0.08) ** 2)

    base_2d = np.broadcast_to(ubar[None, :, :], (ny, nx, 4)).copy()
    prim0 = conservative_to_primitive(base_2d, gas)
    rng = np.random.default_rng(20261129)
    prim0[..., 0] *= 1.0 + EPS * rng.standard_normal((ny, nx)) * shock_env[None, :]
    prim0[..., 1] += EPS * a_pre * rng.standard_normal((ny, nx)) * shock_env[None, :]
    prim0[..., 2] += EPS * a_pre * rng.standard_normal((ny, nx)) * shock_env[None, :]
    prim0[..., 3] *= 1.0 + EPS * rng.standard_normal((ny, nx)) * shock_env[None, :]
    state = primitive_to_conservative(prim0, gas)

    d0_init = _front_diagnostics(state, x, mesh.dx, float(pre[3]), float(post[3]), gas)
    x50_init = d0_init["mean_x50"]

    def _rhs(st: np.ndarray):
        gh = with_ghost_cells(st, bcs, gas)
        gh[0, 0] = gh[0, 1]; gh[0, -1] = gh[0, -2]; gh[-1, 0] = gh[-1, 1]; gh[-1, -1] = gh[-1, -2]
        return nb_cartesian_unified_rhs(
            gh, mesh.dx, mesh.dy, gas, q_aa=Q_AA, q_at=q_at, mode="unified", need_maps=False
        )

    sample_dt = 0.01
    next_sample = sample_dt
    times, dy_ts, mv_ts, dr_ts, rms_ts, rmin_ts, dax_ts, day_ts, eax_ts, eay_ts = ([] for _ in range(10))
    eax_c = eay_c = prev_t = prev_rx = prev_ry = 0.0

    def _record(tc: float, st: np.ndarray, first: bool = False) -> None:
        nonlocal eax_c, eay_c, prev_t, prev_rx, prev_ry
        dg = _front_diagnostics(st, x, mesh.dx, float(pre[3]), float(post[3]), gas)
        rx, ry, _, _ = _directional_rates(st, mesh, bcs, gas, Q_AA, q_at)
        if not first:
            seg = tc - prev_t
            eax_c += 0.5 * seg * (prev_rx + rx)
            eay_c += 0.5 * seg * (prev_ry + ry)
        prev_t, prev_rx, prev_ry = tc, rx, ry
        times.append(tc); dy_ts.append(dg["delta_y_rho"]); mv_ts.append(dg["max_abs_v"])
        dr_ts.append(dg["mean_x50"] - x50_init); rms_ts.append(dg["front_rms"]); rmin_ts.append(dg["rho_min"])
        dax_ts.append(rx); day_ts.append(ry); eax_ts.append(eax_c); eay_ts.append(eay_c)

    _record(0.0, state, first=True)
    t = 0.0; steps = 0; rejected = 0; status = "COMPLETED"; e_at_tot = 0.0
    while t < FINAL_TIME - 1.0e-12 and steps < 50000:
        dt = min(nb_cartesian_dt(state, mesh.dx, mesh.dy, gas, CFL), FINAL_TIME - t)
        accepted = False
        for tr in range(12):
            try:
                r0, i0 = _rhs(state)
                u1 = state + dt * r0
                if not nb_is_physical(u1, gas): dt *= 0.5; continue
                r1, i1 = _rhs(u1)
                u2 = 0.75 * state + 0.25 * (u1 + dt * r1)
                if not nb_is_physical(u2, gas): dt *= 0.5; continue
                r2, i2 = _rhs(u2)
                u3 = (state + 2.0 * (u2 + dt * r2)) / 3.0
                if not nb_is_physical(u3, gas): dt *= 0.5; continue
                state = u3
                w0, w1, w2 = SSPRK3_W
                e_at_tot += dt * (w0 * i0["at"] + w1 * i1["at"] + w2 * i2["at"])
                rejected += tr; accepted = True; break
            except Exception:
                dt *= 0.5
        if not accepted:
            status = "FAILED_POSITIVITY"; break
        t += dt; steps += 1
        if t >= next_sample - 1.0e-12 or t >= FINAL_TIME - 1.0e-12:
            _record(t, state, first=False)
            while next_sample <= t + 1.0e-12:
                next_sample += sample_dt

    t_arr = np.asarray(times); dy_arr = np.asarray(dy_ts); mv_arr = np.asarray(mv_ts)
    dr_arr = np.asarray(dr_ts); rms_arr = np.asarray(rms_ts); rmin_arr = np.asarray(rmin_ts)
    idx_t1 = int(np.argmin(np.abs(t_arr - 1.0)))
    esum = eax_c + eay_c
    row = {
        "name": name, "seed_kind": f"random_noise_ly{ly}", "q_aa": Q_AA, "q_at": q_at, "cfl": CFL,
        "status": status, "final_time": t, "steps": steps, "rejected": rejected,
        "wall_s": time.perf_counter() - t0, "x50_init": x50_init,
        "delta_y_rho_t1": float(dy_arr[idx_t1]), "delta_y_rho_final": float(dy_arr[-1]),
        "delta_y_rho_max": float(np.max(dy_arr)),
        "max_abs_v_t1": float(mv_arr[idx_t1]), "max_abs_v_final": float(mv_arr[-1]),
        "max_abs_v_max": float(np.max(mv_arr)),
        "front_drift_t1": float(dr_arr[idx_t1]), "front_drift_final": float(dr_arr[-1]),
        "front_drift_max_abs": float(np.max(np.abs(dr_arr))),
        "front_rms_t1": float(rms_arr[idx_t1]), "front_rms_final": float(rms_arr[-1]),
        "front_rms_max": float(np.max(rms_arr)),
        "rho_min_global": float(np.min(rmin_arr)), "rho_min_final": float(rmin_arr[-1]),
        "E_at_total_fused": e_at_tot, "E_at_x_cum": eax_c, "E_at_y_cum": eay_c,
        "E_at_y_share_pct": (100.0 * eay_c / esum) if esum > 0.0 else 0.0,
        "dot_E_at_x_final": float(dax_ts[-1]), "dot_E_at_y_final": float(day_ts[-1]),
    }
    print(
        f"[B2-ext] {name:20s} {status:17s} t={t:.4f} steps={steps:5d} | "
        f"dy_rho(t=1/fin/max)={row['delta_y_rho_t1']:.3e}/{row['delta_y_rho_final']:.3e}/{row['delta_y_rho_max']:.3e} | "
        f"max|v|_fin={row['max_abs_v_final']:.3e} RMS={row['front_rms_final']:.3e} rho_min={row['rho_min_global']:.4f}",
        flush=True,
    )
    return {
        "row": row,
        "ts": {
            "t": t_arr, "delta_y_rho": dy_arr, "max_abs_v": mv_arr, "front_drift": dr_arr,
            "front_rms": rms_arr, "rho_min": rmin_arr, "dot_at_x": np.asarray(dax_ts),
            "dot_at_y": np.asarray(day_ts), "e_at_x": np.asarray(eax_ts), "e_at_y": np.asarray(eay_ts),
            "rho_final": conservative_to_primitive(state, gas)[..., 0].astype(np.float32),
        },
    }


def main() -> None:
    verify_numba_kernels()
    jobs = [
        {"name": "noise_Bu", "q_at": 0.0, "ly": 1.0},
        {"name": "noise_Du3x", "q_at": 1.188, "ly": 1.0},
        {"name": "noise_Du_iso1to1", "q_at": 0.396, "ly": 0.25},
    ]
    extra = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for fut in as_completed([pool.submit(_run_extra, j) for j in jobs]):
            extra.append(fut.result())

    # Merge into stationary_longtime_summary.{csv,json} and timeseries.npz
    summ_path = OUT_DIR / "stationary_longtime_summary.json"
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    by_name = {r["name"]: r for r in summ["rows"]}
    for item in extra:
        by_name[item["row"]["name"]] = item["row"]
    order = ["l0_Bu", "l0_Du", "l16_Bu", "l16_Du", "l16_Du3x", "noise_Bu", "noise_Du", "noise_Du3x", "noise_Du_iso1to1"]
    rows = [by_name[k] for k in order if k in by_name]
    summ["rows"] = rows
    summ_path.write_text(json.dumps(summ, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    with (OUT_DIR / "stationary_longtime_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    z_old = dict(np.load(OUT_DIR / "stationary_longtime_timeseries.npz"))
    for item in extra:
        nm = item["row"]["name"]
        for k, v in item["ts"].items():
            z_old[f"{nm}__{k}"] = v
    np.savez_compressed(OUT_DIR / "stationary_longtime_timeseries.npz", **z_old)
    print("[B2-ext] Merged 3 noise/aspect-ratio controls cleanly.", flush=True)


if __name__ == "__main__":
    main()
