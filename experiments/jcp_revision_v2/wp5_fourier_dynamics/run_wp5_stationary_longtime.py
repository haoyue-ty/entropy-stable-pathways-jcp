"""B2: Long-time nonlinear evolution of the 128x32 Mach-6 stationary normal shock base.

Directly answers Reviewer 2 (R6): on the stretched 128x32 grid (dx/dy = 1/4) where
Section 5.1 finds positive linear growth rates alpha_0 = +7.450 and alpha_16 = +17.740
with zero linear q_at spectral shift at l = 16, does a small perturbation (eps = 1e-6)
saturate at benign finite amplitude or blow up into a carbuncle over long times (t_f = 2.0)?

Runs 6 controlled cases at fixed CFL = 0.15 up to t_f = 2.0 (~16,000 SSP-RK3 steps):
  1. Odd-even Nyquist seed (l = 16, eps = 1e-6): B_u, D_u, D_u(3x)
  2. 1-D fundamental seed  (l = 0,  eps = 1e-6): B_u, D_u
  3. Mixed random white noise (eps = 1e-6):      D_u

Tracks time series of Delta_y(rho), max|v|, front drift x50_mean - 0.5, front RMS,
rho_min, and directional cross-mode budgets E_at^(x)(t), E_at^(y)(t).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_cartesian_dt,
    nb_cartesian_unified_rhs,
    nb_is_physical,
    nb_unified_flux,
    verify_numba_kernels,
)
from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.euler import IdealGas, conservative_to_primitive, primitive_to_conservative
from solver.core.mesh import CartesianMesh


OUT_DIR = Path(__file__).resolve().parent / "outputs" / "stationary_longtime"
FROZEN_BASE = ROOT / "experiments/linear_perturbation_analysis/base_state/base_state.npz"
Q_AA = 3.96
CFL = 0.15
FINAL_TIME = 2.0
EPS = 1.0e-6
SSPRK3_W = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)


def _front_diagnostics(state: np.ndarray, x: np.ndarray, dx: float, pre_p: float, post_p: float, gas: IdealGas) -> dict[str, float]:
    prim = conservative_to_primitive(state, gas)
    rho = prim[..., 0]
    v = prim[..., 2]
    p = prim[..., 3]
    ny, nx = rho.shape
    delta_y_rho = float(np.max(np.max(rho, axis=0) - np.min(rho, axis=0)))
    max_abs_v = float(np.max(np.abs(v)))
    rho_min = float(np.min(rho))
    p_min = float(np.min(p))

    p_norm = (p - pre_p) / (post_p - pre_p)
    x50 = np.empty(ny, dtype=np.float64)
    for j in range(ny):
        pj = p_norm[j]
        idx = np.flatnonzero(pj >= 0.5)
        if idx.size > 0 and idx[0] > 0:
            i50 = int(idx[0])
            x50[j] = x[i50 - 1] + (0.5 - pj[i50 - 1]) * dx / max(pj[i50] - pj[i50 - 1], 1.0e-15)
        elif idx.size > 0:
            x50[j] = x[0]
        else:
            x50[j] = x[-1]
    mean_x50 = float(np.mean(x50))
    front_rms = float(np.sqrt(np.mean((x50 - mean_x50) ** 2)))
    return {
        "delta_y_rho": delta_y_rho,
        "max_abs_v": max_abs_v,
        "mean_x50": mean_x50,
        "front_drift": mean_x50 - 0.5,
        "front_rms": front_rms,
        "rho_min": rho_min,
        "p_min": p_min,
    }


def _directional_rates(
    state: np.ndarray, mesh: CartesianMesh, bcs: BoundarySet, gas: IdealGas, q_aa: float, q_at: float
) -> tuple[float, float, float, float]:
    gh = with_ghost_cells(state, bcs, gas)
    gh[0, 0] = gh[0, 1]; gh[0, -1] = gh[0, -2]; gh[-1, 0] = gh[-1, 1]; gh[-1, -1] = gh[-1, -2]
    _, cx = nb_unified_flux(gh[1:-1, :-1], gh[1:-1, 1:], np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at, return_channels=True)
    _, cy = nb_unified_flux(gh[:-1, 1:-1], gh[1:, 1:-1], np.array([0.0, 1.0]), gas, q_aa=q_aa, q_at=q_at, return_channels=True)
    # Count periodic y-seam once ([:-1, :])
    dot_at_x = float(mesh.dy * np.sum(cx["pi_at"]))
    dot_at_y = float(mesh.dx * np.sum(cy["pi_at"][:-1, :]))
    dot_bg = float(mesh.dy * np.sum(cx["pi_bg"]) + mesh.dx * np.sum(cy["pi_bg"][:-1, :]))
    dot_aa = float(mesh.dy * np.sum(cx["pi_aa"]) + mesh.dx * np.sum(cy["pi_aa"][:-1, :]))
    return dot_at_x, dot_at_y, dot_bg, dot_aa


def _run_one_case(job: dict[str, object]) -> dict[str, object]:
    name = str(job["name"])
    seed_kind = str(job["seed_kind"])
    q_at = float(job["q_at"])
    t0 = time.perf_counter()

    gas = IdealGas(1.4)
    ubar = np.load(FROZEN_BASE)["Ubar"]  # (128, 4)
    nx = int(ubar.shape[0])
    ny = 32
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    pre, post = normal_shock_states(6.0, gas)
    bcs = BoundarySet(
        Boundary("inflow", pre),
        Boundary("outflow"),
        Boundary("periodic"),
        Boundary("periodic"),
    )
    x = (np.arange(nx) + 0.5) * mesh.dx
    a_pre = float(np.sqrt(gas.gamma * pre[3] / pre[0]))
    shock_env = np.exp(-((x - 0.5) / 0.08) ** 2)

    base_2d = np.broadcast_to(ubar[None, :, :], (ny, nx, 4)).copy()
    prim0 = conservative_to_primitive(base_2d, gas)

    if seed_kind == "nyquist_l16":
        mode_y = np.where((np.arange(ny) % 2) == 0, 1.0, -1.0)  # cos(pi * j)
        prim0[..., 0] *= 1.0 + EPS * mode_y[:, None] * shock_env[None, :]
        prim0[..., 2] += EPS * a_pre * mode_y[:, None] * shock_env[None, :]
    elif seed_kind == "mode_l0":
        prim0[..., 0] *= 1.0 + EPS * shock_env[None, :]
    elif seed_kind == "random_noise":
        rng = np.random.default_rng(20261129)
        prim0[..., 0] *= 1.0 + EPS * rng.standard_normal((ny, nx)) * shock_env[None, :]
        prim0[..., 1] += EPS * a_pre * rng.standard_normal((ny, nx)) * shock_env[None, :]
        prim0[..., 2] += EPS * a_pre * rng.standard_normal((ny, nx)) * shock_env[None, :]
        prim0[..., 3] *= 1.0 + EPS * rng.standard_normal((ny, nx)) * shock_env[None, :]
    else:
        raise ValueError(seed_kind)

    state = primitive_to_conservative(prim0, gas)

    # Exact baseline front position at t=0
    d0_init = _front_diagnostics(state, x, mesh.dx, float(pre[3]), float(post[3]), gas)
    x50_init = d0_init["mean_x50"]

    def _rhs(st: np.ndarray):
        gh = with_ghost_cells(st, bcs, gas)
        gh[0, 0] = gh[0, 1]; gh[0, -1] = gh[0, -2]; gh[-1, 0] = gh[-1, 1]; gh[-1, -1] = gh[-1, -2]
        rhs, info = nb_cartesian_unified_rhs(
            gh, mesh.dx, mesh.dy, gas, q_aa=Q_AA, q_at=q_at, mode="unified", need_maps=False
        )
        return rhs, info

    # Track directional E_at^(x), E_at^(y) via trapezoidal integration at sample times (dense enough)
    # plus exact cumulative E_at from fused kernel; sample every 0.01 time units (201 points)
    sample_dt = 0.01
    next_sample = 0.0

    times: list[float] = []
    dy_rho_ts: list[float] = []
    max_v_ts: list[float] = []
    drift_ts: list[float] = []
    rms_ts: list[float] = []
    rho_min_ts: list[float] = []
    dot_at_x_ts: list[float] = []
    dot_at_y_ts: list[float] = []
    e_at_x_ts: list[float] = []
    e_at_y_ts: list[float] = []

    e_at_x_cum = 0.0
    e_at_y_cum = 0.0
    prev_t = 0.0
    prev_dx_rate = 0.0
    prev_dy_rate = 0.0

    def _record(t_cur: float, st: np.ndarray, first: bool = False) -> None:
        nonlocal e_at_x_cum, e_at_y_cum, prev_t, prev_dx_rate, prev_dy_rate
        diag = _front_diagnostics(st, x, mesh.dx, float(pre[3]), float(post[3]), gas)
        rx, ry, _, _ = _directional_rates(st, mesh, bcs, gas, Q_AA, q_at)
        if not first:
            dt_seg = t_cur - prev_t
            e_at_x_cum += 0.5 * dt_seg * (prev_dx_rate + rx)
            e_at_y_cum += 0.5 * dt_seg * (prev_dy_rate + ry)
        prev_t = t_cur
        prev_dx_rate = rx
        prev_dy_rate = ry
        times.append(t_cur)
        dy_rho_ts.append(diag["delta_y_rho"])
        max_v_ts.append(diag["max_abs_v"])
        drift_ts.append(diag["mean_x50"] - x50_init)
        rms_ts.append(diag["front_rms"])
        rho_min_ts.append(diag["rho_min"])
        dot_at_x_ts.append(rx)
        dot_at_y_ts.append(ry)
        e_at_x_ts.append(e_at_x_cum)
        e_at_y_ts.append(e_at_y_cum)

    _record(0.0, state, first=True)
    next_sample = sample_dt

    t = 0.0
    steps = 0
    rejected = 0
    status = "COMPLETED"
    e_at_total = 0.0
    while t < FINAL_TIME - 1.0e-12 and steps < 50000:
        dt = min(nb_cartesian_dt(state, mesh.dx, mesh.dy, gas, CFL), FINAL_TIME - t)
        accepted = False
        for tr in range(12):
            try:
                r0, i0 = _rhs(state)
                u1 = state + dt * r0
                if not nb_is_physical(u1, gas):
                    dt *= 0.5
                    continue
                r1, i1 = _rhs(u1)
                u2 = 0.75 * state + 0.25 * (u1 + dt * r1)
                if not nb_is_physical(u2, gas):
                    dt *= 0.5
                    continue
                r2, i2 = _rhs(u2)
                u3 = (state + 2.0 * (u2 + dt * r2)) / 3.0
                if not nb_is_physical(u3, gas):
                    dt *= 0.5
                    continue
                state = u3
                w0, w1, w2 = SSPRK3_W
                e_at_total += dt * (w0 * i0["at"] + w1 * i1["at"] + w2 * i2["at"])
                rejected += tr
                accepted = True
                break
            except Exception:
                dt *= 0.5
        if not accepted:
            status = "FAILED_POSITIVITY"
            break
        t += dt
        steps += 1
        if t >= next_sample - 1.0e-12 or t >= FINAL_TIME - 1.0e-12:
            _record(t, state, first=False)
            while next_sample <= t + 1.0e-12:
                next_sample += sample_dt

    wall_s = time.perf_counter() - t0
    t_arr = np.asarray(times)
    dy_arr = np.asarray(dy_rho_ts)
    mv_arr = np.asarray(max_v_ts)
    dr_arr = np.asarray(drift_ts)
    rms_arr = np.asarray(rms_ts)
    rmin_arr = np.asarray(rho_min_ts)

    # Helper to grab values near t=1.0 and t=2.0
    idx_t1 = int(np.argmin(np.abs(t_arr - 1.0)))
    e_at_sum = e_at_x_cum + e_at_y_cum
    row = {
        "name": name,
        "seed_kind": seed_kind,
        "q_aa": Q_AA,
        "q_at": q_at,
        "cfl": CFL,
        "status": status,
        "final_time": t,
        "steps": steps,
        "rejected": rejected,
        "wall_s": wall_s,
        "x50_init": x50_init,
        "delta_y_rho_t1": float(dy_arr[idx_t1]),
        "delta_y_rho_final": float(dy_arr[-1]),
        "delta_y_rho_max": float(np.max(dy_arr)),
        "max_abs_v_t1": float(mv_arr[idx_t1]),
        "max_abs_v_final": float(mv_arr[-1]),
        "max_abs_v_max": float(np.max(mv_arr)),
        "front_drift_t1": float(dr_arr[idx_t1]),
        "front_drift_final": float(dr_arr[-1]),
        "front_drift_max_abs": float(np.max(np.abs(dr_arr))),
        "front_rms_t1": float(rms_arr[idx_t1]),
        "front_rms_final": float(rms_arr[-1]),
        "front_rms_max": float(np.max(rms_arr)),
        "rho_min_global": float(np.min(rmin_arr)),
        "rho_min_final": float(rmin_arr[-1]),
        "E_at_total_fused": e_at_total,
        "E_at_x_cum": e_at_x_cum,
        "E_at_y_cum": e_at_y_cum,
        "E_at_y_share_pct": (100.0 * e_at_y_cum / e_at_sum) if e_at_sum > 0.0 else 0.0,
        "dot_E_at_x_final": float(dot_at_x_ts[-1]),
        "dot_E_at_y_final": float(dot_at_y_ts[-1]),
    }
    print(
        f"[B2] {name:20s} {status} steps={steps:5d} ({wall_s:4.1f}s) | "
        f"dy_rho(t=1/2/max)={row['delta_y_rho_t1']:.3e}/{row['delta_y_rho_final']:.3e}/{row['delta_y_rho_max']:.3e} | "
        f"max|v|_fin={row['max_abs_v_final']:.3e} drift={row['front_drift_final']:+.3e} "
        f"RMS={row['front_rms_final']:.3e} rho_min={row['rho_min_global']:.4f} y_share={row['E_at_y_share_pct']:.1f}%",
        flush=True,
    )
    prim_fin = conservative_to_primitive(state, gas)
    return {
        "row": row,
        "ts": {
            "t": t_arr,
            "delta_y_rho": dy_arr,
            "max_abs_v": mv_arr,
            "front_drift": dr_arr,
            "front_rms": rms_arr,
            "rho_min": rmin_arr,
            "dot_at_x": np.asarray(dot_at_x_ts),
            "dot_at_y": np.asarray(dot_at_y_ts),
            "e_at_x": np.asarray(e_at_x_ts),
            "e_at_y": np.asarray(e_at_y_ts),
            "rho_final": prim_fin[..., 0].astype(np.float32),
        },
    }


def _plot_sm_s7_figure(results: list[dict[str, object]], out_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.6,
        "savefig.dpi": 600,
    })
    by_name = {str(item["row"]["name"]): item for item in results}

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), constrained_layout=True)

    styles = {
        "l16_Bu": ("$B_u$ ($\\ell=16$)", "#D55E00", "--"),
        "l16_Du": ("$D_u$ ($\\ell=16$)", "#0072B2", "-"),
        "l16_Du3x": ("$D_u(3\\times)$ ($\\ell=16$)", "#009E73", "-."),
        "l0_Bu": ("$B_u$ ($\\ell=0$)", "#7F7F7F", ":"),
        "l0_Du": ("$D_u$ ($\\ell=0$)", "#CC79A7", (0, (3, 1, 1, 1))),
        "noise_Du": ("$D_u$ (white noise)", "#E69F00", "-"),
    }

    # (a) Transverse density spread Delta_y rho(t)
    ax = axes[0]
    for key in ("l16_Bu", "l16_Du", "l16_Du3x", "noise_Du"):
        ts = by_name[key]["ts"]
        lbl, col, ls = styles[key]
        ax.semilogy(ts["t"], np.maximum(ts["delta_y_rho"], 1.0e-16), label=lbl, color=col, linestyle=ls)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Transverse spread $\Delta_y \rho(t)$")
    ax.set_title("(a) Transverse density spread", loc="left", fontweight="bold")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, loc="lower right")

    # (b) Front position drift and max|v|
    ax = axes[1]
    for key in ("l16_Bu", "l16_Du", "l16_Du3x", "l0_Bu", "l0_Du", "noise_Du"):
        ts = by_name[key]["ts"]
        lbl, col, ls = styles[key]
        ax.plot(ts["t"], ts["front_drift"] * 128.0, label=lbl, color=col, linestyle=ls)
    ax.axhline(0.0, color="#444444", linewidth=0.7, linestyle=":")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Mean front drift $(\bar{x}_{50}(t)-\bar{x}_{50}(0))/\Delta x$")
    ax.set_title("(b) Subcell shock-front drift", loc="left", fontweight="bold")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, loc="best", ncol=2, fontsize=7.5)

    # (c) Directional cross-mode dissipation rate dot_E_at^(x) vs dot_E_at^(y)
    ax = axes[2]
    for key, col_x, col_y, tag in [
        ("l16_Du", "#0072B2", "#56B4E9", "$D_u$ ($\\ell=16$)"),
        ("l16_Du3x", "#009E73", "#CC79A7", "$D_u(3\\times)$ ($\\ell=16$)"),
        ("noise_Du", "#E69F00", "#D55E00", "$D_u$ (noise)"),
    ]:
        ts = by_name[key]["ts"]
        ax.semilogy(ts["t"], np.maximum(ts["dot_at_x"], 1.0e-20), color=col_x, linestyle="-", label=f"{tag} $x$-face")
        ax.semilogy(ts["t"], np.maximum(ts["dot_at_y"], 1.0e-20), color=col_y, linestyle="--", label=f"{tag} $y$-face")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Cross-mode rate $\dot{E}_{at}^{(x)}, \dot{E}_{at}^{(y)}$")
    ax.set_title("(c) Directional dissipation activation", loc="left", fontweight="bold")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, loc="lower right", fontsize=7.2, ncol=1)

    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_sm_s7_stationary_longtime.{ext}", dpi=600)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    verify_numba_kernels()

    jobs = [
        {"name": "l16_Bu", "seed_kind": "nyquist_l16", "q_at": 0.0},
        {"name": "l16_Du", "seed_kind": "nyquist_l16", "q_at": 0.396},
        {"name": "l16_Du3x", "seed_kind": "nyquist_l16", "q_at": 1.188},
        {"name": "l0_Bu", "seed_kind": "mode_l0", "q_at": 0.0},
        {"name": "l0_Du", "seed_kind": "mode_l0", "q_at": 0.396},
        {"name": "noise_Du", "seed_kind": "random_noise", "q_at": 0.396},
    ]

    results = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_run_one_case, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())

    order = [j["name"] for j in jobs]
    results.sort(key=lambda item: order.index(str(item["row"]["name"])))
    rows = [item["row"] for item in results]

    # Check strict 1-D bit-for-bit identity on l=0 (B_u vs D_u)
    ts_l0_b = next(item["ts"] for item in results if item["row"]["name"] == "l0_Bu")
    ts_l0_d = next(item["ts"] for item in results if item["row"]["name"] == "l0_Du")
    l0_diff = float(np.max(np.abs(ts_l0_d["rho_final"] - ts_l0_b["rho_final"])))

    with (OUT_DIR / "stationary_longtime_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ts_pack = {}
    for item in results:
        nm = str(item["row"]["name"])
        for k, arr in item["ts"].items():
            ts_pack[f"{nm}__{k}"] = arr
    np.savez_compressed(OUT_DIR / "stationary_longtime_timeseries.npz", **ts_pack)

    summary = {
        "benchmark": "B2: 128x32 Mach-6 stationary normal shock long-time nonlinear evolution (t_f=2.0, CFL=0.15)",
        "l0_Bu_vs_Du_max_rho_diff": l0_diff,
        "total_wall_s": time.perf_counter() - t_all,
        "rows": rows,
    }
    (OUT_DIR / "stationary_longtime_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _plot_sm_s7_figure(results, OUT_DIR)
    print(f"[B2] COMPLETE in {summary['total_wall_s']:.1f}s | l0 Bu-vs-Du diff={l0_diff:.3e} -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
