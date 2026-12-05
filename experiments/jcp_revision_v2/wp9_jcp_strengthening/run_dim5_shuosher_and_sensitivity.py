"""WP9 Addendum (Dim 5):
1. 1D Shu-Osher (1989) Mach-3 shock-entropy wave interaction (N=400 vs N=3200 ref).
2. MCS-6 alpha_SG wide-plateau sensitivity sweep (alpha_SG in {0, 5, 10, 25, 50, 100}) & q_aa=2.0 check.
3. Uncontended single-core co-timed CFL & wall-time check for TeCNO-2-SG (q_aa=2.0) vs HLLEMCC.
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
    nb_cartesian_dt,
    nb_hllemcc_flux,
    nb_is_physical,
    nb_unified_flux,
)
from experiments.jcp_revision_v2.wp9_jcp_strengthening.wp9_kernels import (
    nb_hllc_flux,
    nb_slau2_flux,
    nb_tecno2_sg_flux,
)
from experiments.jcp_revision_v2.wp9_jcp_strengthening.run_dim4_tecno2sg_diffraction_rrk_spectra import (
    _mcs6_metrics,
    _tecno2_sg_cartesian_rhs_and_closure,
)
from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive, primitive_to_conservative
from solver.core.mesh import CartesianMesh
from solver.fluxes.tecno2_pathway import with_two_ghost_layers

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "dim5_shuosher_sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


# =============================================================================
# PART 5A: 1D Shu-Osher (1989) Shock-Entropy Wave Interaction
# =============================================================================

def _shuosher_initial(nx: int, gas: IdealGas) -> tuple[CartesianMesh, np.ndarray, BoundarySet]:
    mesh = CartesianMesh(nx=nx, ny=2, xlim=(-5.0, 5.0), ylim=(0.0, 1.0))
    x = -5.0 + (np.arange(nx) + 0.5) * mesh.dx
    prim = np.zeros((2, nx, 4), dtype=np.float64)
    left_mask = x < -4.0
    prim[:, left_mask, 0] = 3.857143
    prim[:, left_mask, 1] = 2.629369
    prim[:, left_mask, 2] = 0.0
    prim[:, left_mask, 3] = 10.333333
    prim[:, ~left_mask, 0] = 1.0 + 0.2 * np.sin(5.0 * x[~left_mask])
    prim[:, ~left_mask, 1] = 0.0
    prim[:, ~left_mask, 2] = 0.0
    prim[:, ~left_mask, 3] = 1.0
    state = primitive_to_conservative(prim, gas)
    prim_left = np.array([3.857143, 2.629369, 0.0, 10.333333], dtype=np.float64)
    bcs = BoundarySet(
        x_lower=Boundary("inflow", primitive=prim_left),
        x_upper=Boundary("outflow"),
        y_lower=Boundary("periodic"),
        y_upper=Boundary("periodic"),
    )
    return mesh, state, bcs


def _shuosher_rhs(state: np.ndarray, mesh: CartesianMesh, bcs: BoundarySet, gas: IdealGas, kind: str):
    nx_vec = np.array([1.0, 0.0])
    if kind.startswith("TeCNO-2"):
        pad = with_two_ghost_layers(state, bcs, gas)
        w = entropy_variables(pad, gas)
        q_aa = 2.0 if "qaa2" in kind else 3.96
        alpha_sg = 0.0 if "SG0" in kind else 25.0
        lim = "minabs" if "minabs" in kind else "minmod"
        fx, ch = nb_tecno2_sg_flux(
            pad[2:-2, 1:-2], pad[2:-2, 2:-1],
            w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
            nx_vec, gas, q_aa=q_aa, q_at=0.396, alpha_sg=alpha_sg, limiter=lim, return_channels=True,
        )
        rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx
        return rhs, ch
    pad = with_ghost_cells(state, bcs, gas)
    ul, ur = pad[1:-1, :-1], pad[1:-1, 1:]
    if kind == "ES-Ac(3.96)":
        fx, ch = nb_unified_flux(ul, ur, nx_vec, gas, q_aa=3.96, q_at=0.396, return_channels=True)
    elif kind == "ES-Ac(2.0)":
        fx, ch = nb_unified_flux(ul, ur, nx_vec, gas, q_aa=2.0, q_at=0.396, return_channels=True)
    elif kind == "HLLC":
        fx, ch = nb_hllc_flux(ul, ur, nx_vec, gas, return_pi=True)
    elif kind == "HLLEMCC":
        fx = nb_hllemcc_flux(ul, ur, nx_vec, gas)
        ch = None
    elif kind == "SLAU2":
        fx, ch = nb_slau2_flux(ul, ur, nx_vec, gas, return_pi=True)
    else:
        raise ValueError(kind)
    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx
    return rhs, ch


def _run_shuosher_one(nx: int, kind: str, gas: IdealGas, cfl: float = 0.25, t_end: float = 1.8):
    mesh, state, bcs = _shuosher_initial(nx, gas)
    t = 0.0
    steps = 0
    max_pi_at = 0.0
    neg_faces = 0
    while t < t_end - 1e-12:
        prim = conservative_to_primitive(state, gas)
        a = np.sqrt(gas.gamma * prim[..., 3] / prim[..., 0])
        smax = float(np.max(np.abs(prim[..., 1]) + a))
        dt = min(cfl * mesh.dx / smax, t_end - t)
        r1, c1 = _shuosher_rhs(state, mesh, bcs, gas, kind)
        u1 = state + dt * r1
        r2, c2 = _shuosher_rhs(u1, mesh, bcs, gas, kind)
        u2 = 0.75 * state + 0.25 * (u1 + dt * r2)
        r3, c3 = _shuosher_rhs(u2, mesh, bcs, gas, kind)
        state = (state + 2.0 * (u2 + dt * r3)) / 3.0
        t += dt
        steps += 1
        for ci in (c1, c2, c3):
            if ci is None:
                continue
            if "pi_at" in ci:
                max_pi_at = max(max_pi_at, float(np.max(np.abs(ci["pi_at"]))))
                neg_faces += int(np.count_nonzero(ci["pi_bg"] < -1e-14)) + int(np.count_nonzero(ci["pi_aa"] < -1e-14)) + int(np.count_nonzero(ci["pi_at"] < -1e-14))
            elif "pi_total" in ci:
                neg_faces += int(np.count_nonzero(ci["pi_total"][:, 1:-1] < -1e-13))

    # Compute final-state acoustic gate theta_f profile for TeCNO-2-SG diagnostics
    prim = conservative_to_primitive(state, gas)
    rho = prim[0, :, 0]
    u = prim[0, :, 1]
    p = prim[0, :, 3]
    a = np.sqrt(gas.gamma * p / rho)
    # Facewise J and theta_f = 25 J / (1 + 25 J)
    dp = (p[1:] - p[:-1]) / (p[1:] + p[:-1])
    abar = 0.5 * (a[1:] + a[:-1])
    dn = (u[1:] - u[:-1]) / abar
    m = np.maximum(np.maximum(np.abs(u[:-1]) / a[:-1], np.abs(u[1:]) / a[1:]), np.abs(0.5 * (u[:-1] + u[1:]) / abar))
    J = (1.0 + m) * dp * dp + (dn * dn) / (1.0 + m)
    theta = (25.0 * J) / (1.0 + 25.0 * J)
    xf = -5.0 + np.arange(1, nx) * mesh.dx
    wave_f = (xf >= 0.6) & (xf <= 2.1)
    shock_f = (xf >= 2.2) & (xf <= 2.65)
    return {
        "x": -5.0 + (np.arange(nx) + 0.5) * mesh.dx,
        "rho": rho,
        "p": p,
        "steps": steps,
        "max_pi_at": max_pi_at,
        "neg_faces": neg_faces,
        "theta_shock_max": float(np.max(theta[shock_f])) if np.any(shock_f) else 0.0,
        "theta_wave_mean": float(np.mean(theta[wave_f])) if np.any(wave_f) else 0.0,
        "theta_wave_med": float(np.median(theta[wave_f])) if np.any(wave_f) else 0.0,
    }


def run_part_5a(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 5A: 1D Shu-Osher (1989) Shock-Entropy Wave Interaction (N=400 vs N=1600 ref) ===", flush=True)
    ref = _run_shuosher_one(1600, "TeCNO-2-SG(minmod,qaa2)", gas, cfl=0.30, t_end=1.8)
    print(f"  [Shu-Osher ref N=1600] completed in {ref['steps']} steps", flush=True)
    # Cell-average N=1600 reference onto N=400 grid (exact 4:1 conservative average)
    rho_ref_400 = ref["rho"].reshape(400, 4).mean(axis=1)
    x_400 = ref["x"].reshape(400, 4).mean(axis=1)
    wave_mask = (x_400 >= 0.6) & (x_400 <= 2.2)
    ref_wave_std = float(np.std(rho_ref_400[wave_mask]))
    ref_max_rho = float(np.max(rho_ref_400))

    schemes = [
        "ES-Ac(3.96)",
        "ES-Ac(2.0)",
        "HLLC",
        "HLLEMCC",
        "SLAU2",
        "TeCNO-2(SG0,minmod)",
        "TeCNO-2-SG(minmod)",
        "TeCNO-2-SG(minabs)",
        "TeCNO-2-SG(minmod,qaa2)",
    ]
    rows = []
    for sc in schemes:
        res = _run_shuosher_one(400, sc, gas, cfl=0.15, t_end=1.8)
        l1_full = float(np.mean(np.abs(res["rho"] - rho_ref_400)))
        l1_wave = float(np.mean(np.abs(res["rho"][wave_mask] - rho_ref_400[wave_mask])))
        amp_ret = float(np.std(res["rho"][wave_mask]) / ref_wave_std)
        row = {
            "scheme": sc,
            "steps": res["steps"],
            "L1_rho_full": l1_full,
            "L1_rho_wave": l1_wave,
            "wave_amp_retention": amp_ret,
            "rho_max": float(np.max(res["rho"])),
            "rho_max_ref": ref_max_rho,
            "theta_shock_max": res["theta_shock_max"] if "SG(" in sc else 0.0,
            "theta_wave_mean": res["theta_wave_mean"] if "SG(" in sc else 0.0,
            "theta_wave_med": res["theta_wave_med"] if "SG(" in sc else 0.0,
            "max_pi_at": res["max_pi_at"],
            "neg_faces": res["neg_faces"],
        }
        rows.append(row)
        print(
            f"  [Shu-Osher {sc:23s}] L1_full={l1_full:.4f} L1_wave={l1_wave:.4f} "
            f"amp_ret={100*amp_ret:5.1f}% rho_max={row['rho_max']:.3f} "
            f"th_shk={row['theta_shock_max']:.3f} th_wav={row['theta_wave_mean']:.4f} "
            f"pi_at={row['max_pi_at']:.1e} neg={row['neg_faces']}",
            flush=True,
        )
    _write_csv(OUT_DIR / "part5a_shuosher.csv", rows)
    return rows


# =============================================================================
# PART 5B: MCS-6 alpha_SG Wide-Plateau Sensitivity Sweep
# =============================================================================

def run_part_5b(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 5B: MCS-6 alpha_SG Sensitivity Sweep (minmod, Du, locked CFL=0.05) ===", flush=True)
    p4_csv = Path(__file__).resolve().parent / "outputs" / "dim4_tecno2sg_diff_rrk_spec" / "part4a_tecno2sg_mcs6.csv"
    cached_map: dict[tuple[float, float, float], dict[str, object]] = {}
    if p4_csv.exists():
        with p4_csv.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["limiter"] == "minmod" and r["config"] == "Du":
                    cached_map[(float(r["alpha_sg"]), 3.96, 0.396)] = {
                        "limiter": "minmod",
                        "alpha_sg": float(r["alpha_sg"]),
                        "q_aa": 3.96,
                        "q_at": 0.396,
                        "Ws_cells": float(r["Ws_cells"]),
                        "front_rms": float(r["front_rms"]),
                        "E_HF": float(r["E_HF"]),
                        "rho_min": float(r["rho_min"]),
                        "max_eps_sd": float(r["max_eps_sd"]),
                        "neg_faces": int(r["neg_faces"]),
                    }
    setup = case8_case.initial_setup(n=128, ny=32, gas=gas)
    proto = case8_case.locked_protocol()
    dt_lock, steps_lock = float(proto["dt"]), int(proto["steps"])
    configs = [
        ("minmod", 0.0, 3.96, 0.396),
        ("minmod", 5.0, 3.96, 0.396),
        ("minmod", 10.0, 3.96, 0.396),
        ("minmod", 25.0, 3.96, 0.396),
        ("minmod", 50.0, 3.96, 0.396),
        ("minmod", 100.0, 3.96, 0.396),
        ("minmod", 25.0, 2.0, 0.396),
        ("minmod", 25.0, 2.0, 1.188),
    ]
    rows = []
    for lim, alpha_sg, q_aa, q_at in configs:
        if (alpha_sg, q_aa, q_at) in cached_map:
            row = cached_map[(alpha_sg, q_aa, q_at)]
            rows.append(row)
            print(
                f"  [MCS-6 a={alpha_sg:5.1f} q_aa={q_aa:4.2f} q_at={q_at:5.3f}] (cached) "
                f"Ws={row['Ws_cells']:5.2f}c E_HF={row['E_HF']:.3e} rho_min={row['rho_min']:.4f}",
                flush=True,
            )
            continue
        st = setup.state.copy()
        max_eps = 0.0
        neg_tot = 0
        for _ in range(steps_lock):
            r1, d1 = _tecno2_sg_cartesian_rhs_and_closure(st, setup.mesh, setup.boundaries, gas, q_aa=q_aa, q_at=q_at, alpha_sg=alpha_sg, limiter=lim, is_periodic=False)
            u1 = st + dt_lock * r1
            r2, d2 = _tecno2_sg_cartesian_rhs_and_closure(u1, setup.mesh, setup.boundaries, gas, q_aa=q_aa, q_at=q_at, alpha_sg=alpha_sg, limiter=lim, is_periodic=False)
            u2 = 0.75 * st + 0.25 * (u1 + dt_lock * r2)
            r3, d3 = _tecno2_sg_cartesian_rhs_and_closure(u2, setup.mesh, setup.boundaries, gas, q_aa=q_aa, q_at=q_at, alpha_sg=alpha_sg, limiter=lim, is_periodic=False)
            st = (st + 2.0 * (u2 + dt_lock * r3)) / 3.0
            for di in (d1, d2, d3):
                max_eps = max(max_eps, di["eps_sd"])
                neg_tot += di["neg_f"]
        m = _mcs6_metrics(st, setup.mesh, gas)
        row = {
            "limiter": lim,
            "alpha_sg": alpha_sg,
            "q_aa": q_aa,
            "q_at": q_at,
            "Ws_cells": m["Ws_cells"],
            "front_rms": m["front_rms"],
            "E_HF": m["E_HF"],
            "rho_min": m["rho_min"],
            "max_eps_sd": max_eps,
            "neg_faces": neg_tot,
        }
        rows.append(row)
        print(
            f"  [MCS-6 a={alpha_sg:5.1f} q_aa={q_aa:4.2f} q_at={q_at:5.3f}] "
            f"Ws={m['Ws_cells']:5.2f}c E_HF={m['E_HF']:.3e} rho_min={m['rho_min']:.4f} "
            f"epsSD={max_eps:.2e} neg={neg_tot}",
            flush=True,
        )
    _write_csv(OUT_DIR / "part5b_alpha_sg_sensitivity.csv", rows)
    return rows


# =============================================================================
# PART 5C: Co-timed Single-Core TeCNO-2-SG (q_aa=2.0) CFL & Wall Time
# =============================================================================

def _fast_rhs(state: np.ndarray, mesh: CartesianMesh, bcs: BoundarySet, gas: IdealGas, kind: str) -> np.ndarray:
    nx_vec = np.array([1.0, 0.0])
    ny_vec = np.array([0.0, 1.0])
    if kind == "HLLEMCC":
        pad = with_ghost_cells(state, bcs, gas)
        fx = nb_hllemcc_flux(pad[1:-1, :-1], pad[1:-1, 1:], nx_vec, gas)
        fy = nb_hllemcc_flux(pad[:-1, 1:-1], pad[1:, 1:-1], ny_vec, gas)
        return -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
    pad = with_two_ghost_layers(state, bcs, gas)
    w = entropy_variables(pad, gas)
    q_aa = 2.0 if "qaa2" in kind else 3.96
    alpha_sg = 0.0 if kind == "TeCNO-2" else 25.0
    fx = nb_tecno2_sg_flux(pad[2:-2, 1:-2], pad[2:-2, 2:-1], w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:], nx_vec, gas, q_aa=q_aa, q_at=0.396, alpha_sg=alpha_sg, limiter="minmod", return_channels=False)
    fy = nb_tecno2_sg_flux(pad[1:-2, 2:-2], pad[2:-1, 2:-2], w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2], ny_vec, gas, q_aa=q_aa, q_at=0.396, alpha_sg=alpha_sg, limiter="minmod", return_channels=False)
    return -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy


def run_part_5c(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== PART 5C: Co-timed Single-Core TeCNO-2-SG (q_aa=2.0) vs HLLEMCC ===", flush=True)
    setup128 = case8_case.initial_setup(n=128, ny=32, gas=gas)
    setup256 = case8_case.initial_setup(n=256, ny=64, gas=gas)
    t_final = float(case8_case.locked_protocol()["final_time"])
    schemes = ["HLLEMCC", "TeCNO-2", "TeCNO-2-SG(3.96)", "TeCNO-2-SG(qaa2)"]
    for sc in schemes:
        _ = _fast_rhs(setup128.state, setup128.mesh, setup128.boundaries, gas, sc)
    n_faces_128 = (128 + 1) * 32 + 128 * (32 + 1)
    cfl_grid = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20]
    rows = []
    for sc in schemes:
        rhs_t, st128_t, st256_t = [], [], []
        for _ in range(9):
            t0 = time.perf_counter()
            for _k in range(10):
                _ = _fast_rhs(setup128.state, setup128.mesh, setup128.boundaries, gas, sc)
            rhs_t.append((time.perf_counter() - t0) / 10.0)

            st = setup128.state.copy()
            dt = 1.0e-5
            t0 = time.perf_counter()
            for _k in range(5):
                r1 = _fast_rhs(st, setup128.mesh, setup128.boundaries, gas, sc)
                u1 = st + dt * r1
                r2 = _fast_rhs(u1, setup128.mesh, setup128.boundaries, gas, sc)
                u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                r3 = _fast_rhs(u2, setup128.mesh, setup128.boundaries, gas, sc)
                st = (st + 2.0 * (u2 + dt * r3)) / 3.0
            st128_t.append((time.perf_counter() - t0) / 5.0)

            st2 = setup256.state.copy()
            t0 = time.perf_counter()
            for _k in range(3):
                r1 = _fast_rhs(st2, setup256.mesh, setup256.boundaries, gas, sc)
                u1 = st2 + dt * r1
                r2 = _fast_rhs(u1, setup256.mesh, setup256.boundaries, gas, sc)
                u2 = 0.75 * st2 + 0.25 * (u1 + dt * r2)
                r3 = _fast_rhs(u2, setup256.mesh, setup256.boundaries, gas, sc)
                st2 = (st2 + 2.0 * (u2 + dt * r3)) / 3.0
            st256_t.append((time.perf_counter() - t0) / 3.0)

        best_cfl, best_steps, best_wall = 0.0, 0, np.nan
        best_metrics = {}
        for cfl in cfl_grid:
            st = setup128.state.copy()
            t = 0.0
            steps = 0
            ok = True
            t0 = time.perf_counter()
            while t < t_final - 1e-12 and steps < 5000:
                dt = min(nb_cartesian_dt(st, setup128.mesh.dx, setup128.mesh.dy, gas, cfl), t_final - t)
                r1 = _fast_rhs(st, setup128.mesh, setup128.boundaries, gas, sc)
                u1 = st + dt * r1
                if not nb_is_physical(u1, gas):
                    ok = False; break
                r2 = _fast_rhs(u1, setup128.mesh, setup128.boundaries, gas, sc)
                u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                if not nb_is_physical(u2, gas):
                    ok = False; break
                r3 = _fast_rhs(u2, setup128.mesh, setup128.boundaries, gas, sc)
                u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                if not nb_is_physical(u3, gas):
                    ok = False; break
                st = u3
                t += dt
                steps += 1
            wall = time.perf_counter() - t0
            if ok:
                best_cfl, best_steps, best_wall = cfl, steps, wall
                best_metrics = _mcs6_metrics(st, setup128.mesh, gas)
                break
        med_rhs_ms = 1e3 * float(np.median(rhs_t))
        med_step128_ms = 1e3 * float(np.median(st128_t))
        med_step256_ms = 1e3 * float(np.median(st256_t))
        row = {
            "scheme": sc,
            "face_ns": 1e6 * med_rhs_ms / n_faces_128,
            "rhs_128_ms": med_rhs_ms,
            "step_128_ms": med_step128_ms,
            "step_256_ms": med_step256_ms,
            "max_zero_rej_cfl": best_cfl,
            "mcs6_steps": best_steps,
            "mcs6_wall_s": best_wall,
            "Ws_cells_at_maxCFL": best_metrics.get("Ws_cells", np.nan),
            "E_HF_at_maxCFL": best_metrics.get("E_HF", np.nan),
            "rho_min_at_maxCFL": best_metrics.get("rho_min", np.nan),
        }
        rows.append(row)
        print(
            f"  [Time {sc:18s}] face={row['face_ns']:5.1f}ns step128={med_step128_ms:5.3f}ms "
            f"maxCFL={best_cfl:.2f} ({best_steps:3d} st, {best_wall:.3f}s) "
            f"Ws={row['Ws_cells_at_maxCFL']:.2f}c E_HF={row['E_HF_at_maxCFL']:.2e} rho_min={row['rho_min_at_maxCFL']:.4f}",
            flush=True,
        )
    ref_step = next(r["step_128_ms"] for r in rows if r["scheme"] == "HLLEMCC")
    ref_wall = next(r["mcs6_wall_s"] for r in rows if r["scheme"] == "HLLEMCC")
    for r in rows:
        r["step_ratio_vs_hllemcc"] = r["step_128_ms"] / ref_step
        r["wall_ratio_vs_hllemcc"] = r["mcs6_wall_s"] / ref_wall
    _write_csv(OUT_DIR / "part5c_tecno2sg_qaa2_timing.csv", rows)
    return rows


def main() -> None:
    t0 = time.perf_counter()
    gas = IdealGas(1.4)
    only_5c = "--only-5c" in sys.argv
    if only_5c and (OUT_DIR / "part5a_shuosher.csv").exists() and (OUT_DIR / "part5b_alpha_sg_sensitivity.csv").exists():
        with (OUT_DIR / "part5a_shuosher.csv").open("r", encoding="utf-8", newline="") as f:
            r5a = list(csv.DictReader(f))
        with (OUT_DIR / "part5b_alpha_sg_sensitivity.csv").open("r", encoding="utf-8", newline="") as f:
            r5b = list(csv.DictReader(f))
    else:
        r5a = run_part_5a(gas)
        r5b = run_part_5b(gas)
    r5c = run_part_5c(gas)
    (OUT_DIR / "dim5_summary.json").write_text(
        json.dumps({"wall_s": time.perf_counter() - t0, "part5a": r5a, "part5b": r5b, "part5c": r5c}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[DIM5] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
