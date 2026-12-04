"""WP8-3: Extended q_aa trade-off sweep + same-physics Galilean frame efficiency check.

Part A: Single-core MCS-6 (128x32, t_f=0.08) q_aa sweep across {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.96}
  at fixed q_at = 0.396 (and proportional q_at = 0.1*q_aa for {1.0, 2.0, 3.96}):
  measures max_zero_rej_cfl, steps, wall_s, shock_width_cells, rho_min, p_min, front_rms, front_high_k.

Part B: High-Mach M=10, 20 positivity check for reduced q_aa in {1.0, 2.0, 3.96} (q_at=0.396 & 1.188)
  so Sec 5.4 can honestly report whether lowering q_aa compromises extreme-Mach positivity.

Part C: Direct SAME-PHYSICS Galilean frame control experiment on a 2D Mach-6 shock (M_s = 6.0):
  - Stationary frame: u_pre = +6*a_pre (m_max ~ 6.0), shock stationary at x=0.5
  - Moving-shock lab frame: u_pre = 0 (quiescent upstream, shock moves left-to-right at 6*a_pre,
    m_max ~ 2.27), same physical shock strength, same dx, same physical integration time!
  Compares max_zero_rej_cfl, steps, and wall-clock runtime for ES-Ac (q_aa=3.96, 2.0, 1.0) vs HLLEMCC
  to cleanly separate reference-frame effects from operator-structure effects.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_cartesian_dt,
    nb_hllemcc_flux,
    nb_is_physical,
    nb_unified_flux,
    verify_numba_kernels,
)
from experiments.jcp_revision_v2.wp7_advisor_revision.run_wp7_computational_cost import (
    nb_unified_rhs,
)
from experiments.jcp_revision_v2.wp7_advisor_revision.run_wp7_computational_cost_v5 import (
    _run_case8_to_T,
)
from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
)
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import stable_timestep

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def part_A_mcs6_qaa_sweep(gas: IdealGas) -> list[dict[str, object]]:
    setup = case8_case.initial_setup(n=128, ny=32, gas=gas)
    proto = case8_case.locked_protocol()
    t_final = float(proto["final_time"])
    dt_locked = float(proto["dt"])
    steps_locked = int(proto["steps"])

    # Warmup
    _ = nb_unified_rhs(setup.state, setup.mesh, setup.boundaries, gas, q_aa=3.96, q_at=0.396, observe=False)

    configs = [
        ("fixed_qat", 0.5, 0.396),
        ("fixed_qat", 1.0, 0.396),
        ("fixed_qat", 1.5, 0.396),
        ("fixed_qat", 2.0, 0.396),
        ("fixed_qat", 2.5, 0.396),
        ("fixed_qat", 3.0, 0.396),
        ("fixed_qat", 3.96, 0.396),
        ("prop_10pct", 1.0, 0.10),
        ("prop_10pct", 2.0, 0.20),
        ("fixed_qat3x", 2.0, 1.188),
        ("fixed_qat3x", 3.96, 1.188),
    ]
    cfl_grid = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15]
    rows = []
    for mode, q_aa, q_at in configs:
        rhs_fn = lambda u, _qa=q_aa, _qt=q_at: nb_unified_rhs(
            u, setup.mesh, setup.boundaries, gas, q_aa=_qa, q_at=_qt, observe=False
        )[0]
        # Find max zero-rejection CFL
        best = None
        best_cfl = 0.0
        for cfl in cfl_grid:
            res = _run_case8_to_T(setup, gas, rhs_fn, cfl=cfl, t_final=t_final)
            if res["ok"] and res["rejected"] == 0:
                best = res
                best_cfl = cfl
                break
        assert best is not None
        # Re-time 3 times at best_cfl to get clean median single-core wall time
        walls = []
        for _ in range(3):
            r_t = _run_case8_to_T(setup, gas, rhs_fn, cfl=best_cfl, t_final=t_final)
            walls.append(float(r_t["wall_s"]))
        med_wall = float(np.median(walls))
        # Also evaluate locked dt metrics (for exact fair comparison with Table 2)
        res_lock = _run_case8_to_T(setup, gas, rhs_fn, cfl=None, fixed_steps=steps_locked, dt_locked=dt_locked, t_final=t_final)
        row = {
            "mode": mode,
            "q_aa": q_aa,
            "q_at": q_at,
            "max_zero_rej_cfl": best_cfl,
            "cfl_steps": int(best["steps"]),
            "cfl_wall_s": med_wall,
            "cfl_rho_min": float(best["rho_min"]),
            "cfl_p_min": float(best["p_min"]),
            "cfl_shock_width_cells": float(best["shock_width_cells"]),
            "cfl_front_rms": float(best["front_rms"]),
            "cfl_front_high_k": float(best["front_high_k"]),
            "locked_shock_width_cells": float(res_lock["shock_width_cells"]),
            "locked_rho_min": float(res_lock["rho_min"]),
            "locked_front_rms": float(res_lock["front_rms"]),
            "locked_front_high_k": float(res_lock["front_high_k"]),
        }
        rows.append(row)
        print(f"  [MCS-6 q_aa={q_aa:4.2f}, q_at={q_at:5.3f}] maxCFL={best_cfl:.2f} ({row['cfl_steps']:3d} steps, {med_wall:.3f}s) | "
              f"Ws={row['cfl_shock_width_cells']:.2f}, rho_min={row['cfl_rho_min']:.4f}, "
              f"RMS={row['cfl_front_rms']:.5f}, E_HF={row['cfl_front_high_k']:.2e}", flush=True)
    return rows


def part_B_high_mach_qaa_check(gas: IdealGas) -> list[dict[str, object]]:
    """Check 2D M=10, 20 positivity & shock width when reducing q_aa in {1.0, 2.0, 3.96}."""
    nx, ny = 128, 32
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    x = (np.arange(nx) + 0.5) * mesh.dx
    y = (np.arange(ny) + 0.5) * mesh.dy
    rows = []
    for mach in (10.0, 20.0):
        pre, post = normal_shock_states(mach, gas)
        front = 0.5 + 0.0125 * np.sin(2.0 * np.pi * 4.0 * y)
        sd = x[None, :] - front[:, None]
        wt = 0.5 * (1.0 + np.tanh(sd / mesh.dx))
        prim0 = (1.0 - wt[..., None]) * pre + wt[..., None] * post
        a_pre = float(np.sqrt(gas.gamma * pre[3] / pre[0]))
        seed = 0.01 * a_pre * np.exp(-(sd / 0.04) ** 2) * np.sin(2.0 * np.pi * 4.0 * y[:, None])
        prim0[..., 2] = wt * seed
        st0 = primitive_to_conservative(prim0, gas)
        bcs = BoundarySet(Boundary("inflow", pre), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
        t_final = 0.04 if mach <= 12.0 else 0.02

        for q_aa in (1.0, 2.0, 3.96):
            for q_at in (0.396, 1.188):
                st = st0.copy()
                t = 0.0
                steps = 0
                rejected = 0
                dt_try = None
                ok = True
                while t < t_final - 1e-12:
                    dt_cap = min(stable_timestep(st, mesh, gas, 0.08), t_final - t)
                    dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
                    acc = False
                    for _ in range(20):
                        k0 = nb_unified_rhs(st, mesh, bcs, gas, q_aa=q_aa, q_at=q_at, observe=False)[0]
                        u1 = st + dt * k0
                        if not nb_is_physical(u1, gas):
                            rejected += 1; dt *= 0.5; continue
                        k1 = nb_unified_rhs(u1, mesh, bcs, gas, q_aa=q_aa, q_at=q_at, observe=False)[0]
                        u2 = 0.75 * st + 0.25 * (u1 + dt * k1)
                        if not nb_is_physical(u2, gas):
                            rejected += 1; dt *= 0.5; continue
                        k2 = nb_unified_rhs(u2, mesh, bcs, gas, q_aa=q_aa, q_at=q_at, observe=False)[0]
                        u3 = (st + 2.0 * (u2 + dt * k2)) / 3.0
                        if not nb_is_physical(u3, gas):
                            rejected += 1; dt *= 0.5; continue
                        st = u3
                        dt_try = 1.25 * dt
                        acc = True
                        break
                    if not acc:
                        ok = False
                        break
                    t += dt
                    steps += 1
                pr = conservative_to_primitive(st, gas) if ok else None
                rho_min = float(np.min(pr[..., 0])) if ok else float("nan")
                p_norm = (pr[..., 3] - pre[3]) / (post[3] - pre[3]) if ok else None
                std_y = float(np.sqrt(np.mean(np.var(p_norm, axis=0)))) if ok else float("nan")
                rows.append({
                    "mach": mach, "q_aa": q_aa, "q_at": q_at, "ok": ok,
                    "steps": steps, "rejected": rejected, "rho_min": rho_min, "std_y_pnorm": std_y,
                })
                print(f"  [M={int(mach):2d} q_aa={q_aa:4.2f} q_at={q_at:5.3f}] ok={ok} steps={steps} rej={rejected} rho_min={rho_min:.4f} std_y={std_y:.4f}", flush=True)
    return rows


def part_C_same_physics_frame_control(gas: IdealGas) -> list[dict[str, object]]:
    """Controlled Galilean reference-frame test on IDENTICAL physical Mach-6 shock (M_s = 6.0).

    - Stationary frame: u_pre = +6*a_pre (left) -> u_post = +1.138*a_pre (right), shock stationary at x=0.5
    - Moving frame    : Galilean shift u -> u - 6*a_pre, so u_post_lab = -4.862*a_pre (or reversed:
                        shock propagates left-to-right at +6*a_pre into quiescent gas u_pre = 0,
                        u_post = +4.862*a_pre, m_max = u_post / a_post ~ 1.78..2.27!)
    Wait: use domain [0, 2] x [0, 0.25] (256 x 32 -> dx=dy=1/128 isotropic OR 256 x 32 with dx=1/128,
    same dx = 1/128 as MCS-6!) for t_f = 0.08 so the moving shock (speed 6*a_pre = 7.099 -> travels 0.568)
    starts at x=0.35 and ends at x=0.918 well inside [0, 2]!
    """
    nx, ny = 256, 32
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 2.0), ylim=(0.0, 1.0))  # exact same dx=1/128, dy=1/32 as MCS-6!
    x = (np.arange(nx) + 0.5) * mesh.dx
    y = (np.arange(ny) + 0.5) * mesh.dy
    pre_stat, post_stat = normal_shock_states(6.0, gas)
    a_pre = float(np.sqrt(gas.gamma * pre_stat[3] / pre_stat[0]))
    u_shock = float(pre_stat[1])  # 6 * a_pre

    # Moving-into-quiescent-gas shock moving left->right at speed +u_shock:
    # Left (x < x0): post-shock moving right at u_shock - post_stat[1] = 4.862*a_pre
    # Right (x > x0): pre-shock quiescent (u = 0)
    left_mov = np.array([post_stat[0], u_shock - post_stat[1], 0.0, post_stat[3]], dtype=float)
    right_mov = np.array([pre_stat[0], 0.0, 0.0, pre_stat[3]], dtype=float)

    t_final = 0.08
    cfl_grid = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15]

    def _make_state_and_bcs(frame: str):
        if frame == "stationary":
            x0 = 1.0
            front = x0 + 0.0125 * np.sin(2.0 * np.pi * 4.0 * y)
            sd = x[None, :] - front[:, None]
            wt = 0.5 * (1.0 + np.tanh(sd / mesh.dx))
            prim0 = (1.0 - wt[..., None]) * pre_stat + wt[..., None] * post_stat
            seed = 0.01 * a_pre * np.exp(-(sd / 0.04) ** 2) * np.sin(2.0 * np.pi * 4.0 * y[:, None])
            prim0[..., 2] = wt * seed
            bcs = BoundarySet(Boundary("inflow", pre_stat), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
        else:
            x0 = 0.5
            front = x0 + 0.0125 * np.sin(2.0 * np.pi * 4.0 * y)
            sd = x[None, :] - front[:, None]
            wt = 0.5 * (1.0 + np.tanh(sd / mesh.dx))
            # Left is post (wt=0), Right is pre (wt=1)
            prim0 = (1.0 - wt[..., None]) * left_mov + wt[..., None] * right_mov
            seed = 0.01 * a_pre * np.exp(-(sd / 0.04) ** 2) * np.sin(2.0 * np.pi * 4.0 * y[:, None])
            prim0[..., 2] = (1.0 - wt) * seed
            bcs = BoundarySet(Boundary("inflow", left_mov), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
        return primitive_to_conservative(prim0, gas), bcs

    def _run_cfl(st0, bcs, rhs_fn, cfl):
        st = st0.copy()
        t = 0.0
        steps = 0
        rejected = 0
        t0 = time.perf_counter()
        while t < t_final - 1e-14 and steps < 20000:
            dt = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, cfl), t_final - t)
            acc = False
            for _ in range(12):
                k0 = rhs_fn(st)
                s1 = st + dt * k0
                if not nb_is_physical(s1, gas):
                    rejected += 1; dt *= 0.5; continue
                k1 = rhs_fn(s1)
                s2 = 0.75 * st + 0.25 * (s1 + dt * k1)
                if not nb_is_physical(s2, gas):
                    rejected += 1; dt *= 0.5; continue
                k2 = rhs_fn(s2)
                s_new = st / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)
                if not nb_is_physical(s_new, gas):
                    rejected += 1; dt *= 0.5; continue
                st = s_new
                acc = True
                break
            if not acc:
                return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
            t += dt
            steps += 1
        pr = conservative_to_primitive(st, gas)
        al = np.sqrt(gas.gamma * pr[..., 3] / pr[..., 0])
        m_max = float(np.max(np.hypot(pr[..., 1], pr[..., 2]) / al))
        return {
            "ok": True, "steps": steps, "rejected": rejected,
            "wall_s": time.perf_counter() - t0, "m_max": m_max,
            "rho_min": float(np.min(pr[..., 0])),
        }

    # Warmup HLLEMCC
    st_w, bc_w = _make_state_and_bcs("stationary")
    _ = finite_volume_rhs(st_w, mesh, bc_w, nb_hllemcc_flux, gas)

    schemes = [
        ("HLLEMCC", "hllemcc", 0.0, 0.0),
        ("ES-Ac (q_aa=3.96)", "unified", 3.96, 0.396),
        ("ES-Ac (q_aa=2.0)", "unified", 2.0, 0.396),
        ("ES-Ac (q_aa=1.0)", "unified", 1.0, 0.396),
    ]
    rows = []
    for frame in ("stationary", "moving_quiescent"):
        st0, bcs = _make_state_and_bcs(frame)
        for name, kind, q_aa, q_at in schemes:
            if kind == "hllemcc":
                rhs_fn = lambda u, _b=bcs: finite_volume_rhs(u, mesh, _b, nb_hllemcc_flux, gas)
            else:
                rhs_fn = lambda u, _b=bcs, _qa=q_aa, _qt=q_at: nb_unified_rhs(u, mesh, _b, gas, q_aa=_qa, q_at=_qt, observe=False)[0]
            best = None
            best_cfl = 0.0
            for cfl in cfl_grid:
                r = _run_cfl(st0, bcs, rhs_fn, cfl)
                if r["ok"] and r["rejected"] == 0:
                    best = r
                    best_cfl = cfl
                    break
            assert best is not None
            # 3-run median timing
            walls = [float(_run_cfl(st0, bcs, rhs_fn, best_cfl)["wall_s"]) for _ in range(3)]
            med_w = float(np.median(walls))
            row = {
                "frame": frame, "scheme": name, "q_aa": q_aa, "q_at": q_at,
                "m_max": float(best["m_max"]), "max_zero_rej_cfl": best_cfl,
                "steps": int(best["steps"]), "wall_s": med_w, "rho_min": float(best["rho_min"]),
            }
            rows.append(row)
            print(f"  [Frame={frame:16s} | {name:18s}] m_max={row['m_max']:.2f}, maxCFL={best_cfl:.2f}, steps={row['steps']:3d}, wall={med_w:.3f}s", flush=True)
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_numba_kernels()
    gas = IdealGas(1.4)

    print("[WP8-3] Part A: Extended MCS-6 q_aa trade-off sweep...", flush=True)
    rows_a = part_A_mcs6_qaa_sweep(gas)
    with (OUT_DIR / "wp8_3_mcs6_qaa_sweep.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_a[0].keys()))
        w.writeheader()
        w.writerows(rows_a)

    print("\n[WP8-3] Part B: High-Mach M=10, 20 positivity check for reduced q_aa...", flush=True)
    rows_b = part_B_high_mach_qaa_check(gas)
    with (OUT_DIR / "wp8_3_high_mach_qaa_check.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_b[0].keys()))
        w.writeheader()
        w.writerows(rows_b)

    print("\n[WP8-3] Part C: Controlled same-physics Galilean frame experiment (M_s=6.0)...", flush=True)
    rows_c = part_C_same_physics_frame_control(gas)
    with (OUT_DIR / "wp8_3_same_physics_frame_control.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_c[0].keys()))
        w.writeheader()
        w.writerows(rows_c)

    # Print ratios vs HLLEMCC in Part C
    print("\n--- Part C Summary: Runtime ratio vs HLLEMCC on IDENTICAL M_s=6 shock ---")
    for frame in ("stationary", "moving_quiescent"):
        hl = [r for r in rows_c if r["frame"] == frame and r["scheme"] == "HLLEMCC"][0]
        for r in rows_c:
            if r["frame"] == frame:
                print(f"  {frame:16s} | {r['scheme']:18s}: CFL={r['max_zero_rej_cfl']:.2f}, "
                      f"steps={r['steps']:3d} ({r['steps']/hl['steps']:.2f}x), "
                      f"wall={r['wall_s']:.3f}s ({r['wall_s']/hl['wall_s']:.2f}x vs HLLEMCC)")


if __name__ == "__main__":
    main()
