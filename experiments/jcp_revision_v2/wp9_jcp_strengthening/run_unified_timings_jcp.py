"""Unified uncontended single-core production timings (all 18 schemes) + TeCNO-2-SG vector L2 vortex norms.

Outputs:
  - experiments/jcp_revision_v2/wp9_jcp_strengthening/outputs/unified_single_core_timings.csv
  - experiments/jcp_revision_v2/wp9_jcp_strengthening/outputs/unified_single_core_timings.json
  - experiments/jcp_revision_v2/wp9_jcp_strengthening/outputs/part4a_tecno2sg_vortex_vector_l2.csv
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import sys
import time
import tracemalloc
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_cartesian_dt,
    nb_hlle_flux,
    nb_hllemcc_flux,
    nb_is_physical,
    nb_m4b_flux,
    nb_m4j_flux,
    nb_unified_flux,
)
from experiments.jcp_revision_v2.wp9_jcp_strengthening.wp9_kernels import (
    nb_ausm_plus_up_flux,
    nb_es_roe_2d_flux,
    nb_hllc_flux,
    nb_hllc_tav_flux,
    nb_kep_es_rus_2d_flux,
    nb_slau2_flux,
    nb_tecno2_sg_flux,
)
from experiments.jcp_revision_v2.wp9_jcp_strengthening.run_dim4_tecno2sg_diffraction_rrk_spectra import (
    _mcs6_metrics,
)
from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.cases import isentropic_vortex as vortex_case
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.mesh import CartesianMesh
from solver.fluxes.tecno2_pathway import with_two_ghost_layers

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NX_VEC = np.array([1.0, 0.0], dtype=np.float64)
NY_VEC = np.array([0.0, 1.0], dtype=np.float64)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _rhs(state: np.ndarray, mesh: CartesianMesh, bcs: BoundarySet, gas: IdealGas, sc: str) -> np.ndarray:
    if sc.startswith("TeCNO-2"):
        pad = with_two_ghost_layers(state, bcs, gas)
        w = entropy_variables(pad, gas)
        if sc == "TeCNO-2 (minmod)":
            q_aa, q_at, alpha_sg, lim = 3.96, 0.396, 0.0, "minmod"
        elif sc == "TeCNO-2 (minabs)":
            q_aa, q_at, alpha_sg, lim = 3.96, 0.396, 0.0, "minabs"
        elif sc == "TeCNO-2-SG (minmod, q_aa=3.96)":
            q_aa, q_at, alpha_sg, lim = 3.96, 0.396, 25.0, "minmod"
        elif sc == "TeCNO-2-SG (minmod, q_aa=2.0)":
            q_aa, q_at, alpha_sg, lim = 2.0, 0.396, 25.0, "minmod"
        else:
            raise ValueError(f"Unknown TeCNO scheme: {sc}")
        fx = nb_tecno2_sg_flux(
            pad[2:-2, 1:-2], pad[2:-2, 2:-1],
            w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
            NX_VEC, gas, q_aa=q_aa, q_at=q_at, alpha_sg=alpha_sg, limiter=lim, return_channels=False,
        )
        fy = nb_tecno2_sg_flux(
            pad[1:-2, 2:-2], pad[2:-1, 2:-2],
            w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2],
            NY_VEC, gas, q_aa=q_aa, q_at=q_at, alpha_sg=alpha_sg, limiter=lim, return_channels=False,
        )
        return -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

    pad = with_ghost_cells(state, bcs, gas)
    xl, xr = pad[1:-1, :-1], pad[1:-1, 1:]
    yl, yr = pad[:-1, 1:-1], pad[1:, 1:-1]
    if sc == "HLLE":
        fx = nb_hlle_flux(xl, xr, NX_VEC, gas)
        fy = nb_hlle_flux(yl, yr, NY_VEC, gas)
    elif sc == "HLLC":
        fx = nb_hllc_flux(xl, xr, NX_VEC, gas)
        fy = nb_hllc_flux(yl, yr, NY_VEC, gas)
    elif sc == "HLLC-TAV":
        fx = nb_hllc_tav_flux(xl, xr, NX_VEC, gas, tav_variant=1, sensor_mode=2)
        fy = nb_hllc_tav_flux(yl, yr, NY_VEC, gas, tav_variant=1, sensor_mode=2)
    elif sc == "SLAU2":
        fx = nb_slau2_flux(xl, xr, NX_VEC, gas)
        fy = nb_slau2_flux(yl, yr, NY_VEC, gas)
    elif sc == "AUSM+-up":
        fx = nb_ausm_plus_up_flux(xl, xr, NX_VEC, gas, ref_mach=0.5)
        fy = nb_ausm_plus_up_flux(yl, yr, NY_VEC, gas, ref_mach=0.5)
    elif sc == "KEP-ES(Rus)":
        fx = nb_kep_es_rus_2d_flux(xl, xr, NX_VEC, gas)
        fy = nb_kep_es_rus_2d_flux(yl, yr, NY_VEC, gas)
    elif sc == "Matrix ES-Roe":
        fx = nb_es_roe_2d_flux(xl, xr, NX_VEC, gas)
        fy = nb_es_roe_2d_flux(yl, yr, NY_VEC, gas)
    elif sc == "HLLEMCC":
        fx = nb_hllemcc_flux(xl, xr, NX_VEC, gas)
        fy = nb_hllemcc_flux(yl, yr, NY_VEC, gas)
    elif sc == "TAV-Pr":
        fx = nb_m4b_flux(xl, xr, NX_VEC, gas, q_aa=3.96, c_tav=0.1575)
        fy = nb_m4b_flux(yl, yr, NY_VEC, gas, q_aa=3.96, c_tav=0.1575)
    elif sc == "TAV-Ac":
        fx = nb_m4j_flux(xl, xr, NX_VEC, gas, q_aa=3.96, c_tav=0.2085)
        fy = nb_m4j_flux(yl, yr, NY_VEC, gas, q_aa=3.96, c_tav=0.2085)
    elif sc == "ES-Ac (D_u, q_aa=3.96)":
        fx = nb_unified_flux(xl, xr, NX_VEC, gas, q_aa=3.96, q_at=0.396)
        fy = nb_unified_flux(yl, yr, NY_VEC, gas, q_aa=3.96, q_at=0.396)
    elif sc == "ES-Ac (D_u(3x), q_aa=3.96)":
        fx = nb_unified_flux(xl, xr, NX_VEC, gas, q_aa=3.96, q_at=1.188)
        fy = nb_unified_flux(yl, yr, NY_VEC, gas, q_aa=3.96, q_at=1.188)
    elif sc == "ES-Ac (q_aa=2.0)":
        fx = nb_unified_flux(xl, xr, NX_VEC, gas, q_aa=2.0, q_at=0.396)
        fy = nb_unified_flux(yl, yr, NY_VEC, gas, q_aa=2.0, q_at=0.396)
    elif sc == "ES-Ac (q_aa=1.0)":
        fx = nb_unified_flux(xl, xr, NX_VEC, gas, q_aa=1.0, q_at=0.396)
        fy = nb_unified_flux(yl, yr, NY_VEC, gas, q_aa=1.0, q_at=0.396)
    else:
        raise ValueError(f"Unknown scheme: {sc}")
    return -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy


def _ssprk3_step(st: np.ndarray, dt: float, mesh: CartesianMesh, bcs: BoundarySet, gas: IdealGas, sc: str) -> np.ndarray:
    r1 = _rhs(st, mesh, bcs, gas, sc)
    u1 = st + dt * r1
    r2 = _rhs(u1, mesh, bcs, gas, sc)
    u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
    r3 = _rhs(u2, mesh, bcs, gas, sc)
    return (st + 2.0 * (u2 + dt * r3)) / 3.0


def run_unified_timings(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== UNIFIED SINGLE-CORE PRODUCTION TIMINGS (ALL 18 SCHEMES) ===", flush=True)
    setup128 = case8_case.initial_setup(n=128, ny=32, gas=gas)
    setup256 = case8_case.initial_setup(n=256, ny=64, gas=gas)
    t_final = float(case8_case.locked_protocol()["final_time"])
    n_faces_128 = (128 + 1) * 32 + 128 * (32 + 1)  # 8352

    schemes = [
        "HLLE",
        "HLLC",
        "HLLC-TAV",
        "SLAU2",
        "AUSM+-up",
        "KEP-ES(Rus)",
        "Matrix ES-Roe",
        "HLLEMCC",
        "TAV-Pr",
        "TAV-Ac",
        "ES-Ac (D_u, q_aa=3.96)",
        "ES-Ac (D_u(3x), q_aa=3.96)",
        "ES-Ac (q_aa=2.0)",
        "ES-Ac (q_aa=1.0)",
        "TeCNO-2 (minmod)",
        "TeCNO-2 (minabs)",
        "TeCNO-2-SG (minmod, q_aa=3.96)",
        "TeCNO-2-SG (minmod, q_aa=2.0)",
    ]

    # Compile & warm all kernels thoroughly
    for sc in schemes:
        _ = _ssprk3_step(setup128.state, 1.0e-5, setup128.mesh, setup128.boundaries, gas, sc)
        _ = _ssprk3_step(setup256.state, 1.0e-5, setup256.mesh, setup256.boundaries, gas, sc)

    # Interleaved 9-round timing so thermal/frequency state distributes equally across all 18 schemes
    rhs_acc = {sc: [] for sc in schemes}
    s128_acc = {sc: [] for sc in schemes}
    s256_acc = {sc: [] for sc in schemes}

    for rnd in range(9):
        order = schemes if (rnd % 2 == 0) else list(reversed(schemes))
        for sc in order:
            t0 = time.perf_counter()
            for _ in range(10):
                _ = _rhs(setup128.state, setup128.mesh, setup128.boundaries, gas, sc)
            rhs_acc[sc].append((time.perf_counter() - t0) / 10.0)

            st = setup128.state.copy()
            t0 = time.perf_counter()
            for _ in range(5):
                st = _ssprk3_step(st, 1.0e-5, setup128.mesh, setup128.boundaries, gas, sc)
            s128_acc[sc].append((time.perf_counter() - t0) / 5.0)

            st2 = setup256.state.copy()
            t0 = time.perf_counter()
            for _ in range(3):
                st2 = _ssprk3_step(st2, 1.0e-5, setup256.mesh, setup256.boundaries, gas, sc)
            s256_acc[sc].append((time.perf_counter() - t0) / 3.0)

    cfl_grid = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10]
    rows: list[dict[str, object]] = []
    for sc in schemes:
        gc.collect()
        tracemalloc.start()
        _ = _ssprk3_step(setup256.state, 1.0e-5, setup256.mesh, setup256.boundaries, gas, sc)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        heap_mb = float(peak_bytes / (1024.0 * 1024.0))

        best_cfl = 0.0
        best_steps = 0
        best_wall = float("nan")
        best_metrics: dict[str, float] = {}
        for cfl in cfl_grid:
            st = setup128.state.copy()
            t = 0.0
            steps = 0
            ok = True
            t0 = time.perf_counter()
            while t < t_final - 1e-12 and steps < 5000:
                dt = min(nb_cartesian_dt(st, setup128.mesh.dx, setup128.mesh.dy, gas, cfl), t_final - t)
                r1 = _rhs(st, setup128.mesh, setup128.boundaries, gas, sc)
                u1 = st + dt * r1
                if not nb_is_physical(u1, gas):
                    ok = False
                    break
                r2 = _rhs(u1, setup128.mesh, setup128.boundaries, gas, sc)
                u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                if not nb_is_physical(u2, gas):
                    ok = False
                    break
                r3 = _rhs(u2, setup128.mesh, setup128.boundaries, gas, sc)
                u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                if not nb_is_physical(u3, gas):
                    ok = False
                    break
                st = u3
                t += dt
                steps += 1
            wall = time.perf_counter() - t0
            if ok:
                best_cfl, best_steps, best_wall = cfl, steps, wall
                best_metrics = _mcs6_metrics(st, setup128.mesh, gas)
                break

        # Median full-run wall time at best_cfl over 3 warmed repeats for low jitter
        if best_steps > 0:
            run_walls = []
            for _ in range(3):
                st = setup128.state.copy()
                t = 0.0
                t0 = time.perf_counter()
                while t < t_final - 1e-12:
                    dt = min(nb_cartesian_dt(st, setup128.mesh.dx, setup128.mesh.dy, gas, best_cfl), t_final - t)
                    st = _ssprk3_step(st, dt, setup128.mesh, setup128.boundaries, gas, sc)
                    t += dt
                run_walls.append(time.perf_counter() - t0)
            best_wall = float(np.median(run_walls))

        med_rhs_ms = 1e3 * float(np.median(rhs_acc[sc]))
        med_step128_ms = 1e3 * float(np.median(s128_acc[sc]))
        med_step256_ms = 1e3 * float(np.median(s256_acc[sc]))
        face_ns = 1e6 * med_rhs_ms / n_faces_128
        row = {
            "scheme": sc,
            "face_ns": face_ns,
            "rhs_128_ms": med_rhs_ms,
            "step_128_ms": med_step128_ms,
            "step_256_ms": med_step256_ms,
            "heap_256_mb": heap_mb,
            "max_zero_rej_cfl": best_cfl,
            "mcs6_steps": best_steps,
            "mcs6_wall_s": best_wall,
            "Ws_cells_at_maxCFL": best_metrics.get("Ws_cells", float("nan")),
            "E_HF_at_maxCFL": best_metrics.get("E_HF", float("nan")),
            "rho_min_at_maxCFL": best_metrics.get("rho_min", float("nan")),
        }
        rows.append(row)
        print(
            f"  [{sc:30s}] face={face_ns:5.1f}ns rhs={med_rhs_ms:.3f}ms s128={med_step128_ms:5.3f}ms "
            f"s256={med_step256_ms:6.3f}ms heap={heap_mb:.2f}MB CFL={best_cfl:.2f}({best_steps:3d}) "
            f"wall={best_wall:.3f}s Ws={row['Ws_cells_at_maxCFL']:.2f}c E_HF={row['E_HF_at_maxCFL']:.2e} "
            f"rmin={row['rho_min_at_maxCFL']:.4f}",
            flush=True,
        )

    ref_step = next(r["step_128_ms"] for r in rows if r["scheme"] == "HLLEMCC")
    ref_wall = next(r["mcs6_wall_s"] for r in rows if r["scheme"] == "HLLEMCC")
    for r in rows:
        r["step_ratio_vs_hllemcc"] = float(r["step_128_ms"]) / float(ref_step)
        r["wall_ratio_vs_hllemcc"] = float(r["mcs6_wall_s"]) / float(ref_wall)

    _write_csv(OUT_DIR / "unified_single_core_timings.csv", rows)
    (OUT_DIR / "unified_single_core_timings.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def run_vortex_vector_l2(gas: IdealGas) -> list[dict[str, object]]:
    print("\n=== VORTEX VECTOR L2(u) CONVERGENCE FOR TeCNO-2 / TeCNO-2-SG ===", flush=True)
    vbcs = BoundarySet(Boundary("periodic"), Boundary("periodic"), Boundary("periodic"), Boundary("periodic"))
    configs = [
        ("minmod", 0.0),
        ("minmod", 25.0),
        ("minabs", 25.0),
    ]
    rows: list[dict[str, object]] = []
    for lim, alpha_sg in configs:
        prev_l1 = prev_l2_vec = prev_l2_u = None
        for n in (32, 64, 128):
            mesh, st = vortex_case.initial_state(n=n, gas=gas)
            exact = vortex_case.exact_fields(mesh, 10.0, gas)
            t = 0.0
            steps = 0

            def _vrhs(u: np.ndarray) -> np.ndarray:
                pad = with_two_ghost_layers(u, vbcs, gas)
                w = entropy_variables(pad, gas)
                fx = nb_tecno2_sg_flux(
                    pad[2:-2, 1:-2], pad[2:-2, 2:-1],
                    w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
                    NX_VEC, gas, q_aa=3.96, q_at=0.396, alpha_sg=alpha_sg, limiter=lim, return_channels=False,
                )
                fy = nb_tecno2_sg_flux(
                    pad[1:-2, 2:-2], pad[2:-1, 2:-2],
                    w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2],
                    NY_VEC, gas, q_aa=3.96, q_at=0.396, alpha_sg=alpha_sg, limiter=lim, return_channels=False,
                )
                return -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

            while t < 10.0 - 1e-12:
                dt = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, 0.25), 10.0 - t)
                r1 = _vrhs(st)
                u1 = st + dt * r1
                r2 = _vrhs(u1)
                u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                r3 = _vrhs(u2)
                st = (st + 2.0 * (u2 + dt * r3)) / 3.0
                t += dt
                steps += 1

            pr = conservative_to_primitive(st, gas)
            l1_rho = float(np.mean(np.abs(pr[..., 0] - exact["rho"])))
            l2_u_scalar = float(np.sqrt(np.mean((pr[..., 1] - exact["u"]) ** 2)))
            l2_vec = float(np.sqrt(np.mean(np.sum((pr[..., 1:3] - exact["primitive"][..., 1:3]) ** 2, axis=-1))))
            p_l1 = math.log2(prev_l1 / l1_rho) if prev_l1 is not None else float("nan")
            p_l2_vec = math.log2(prev_l2_vec / l2_vec) if prev_l2_vec is not None else float("nan")
            p_l2_u = math.log2(prev_l2_u / l2_u_scalar) if prev_l2_u is not None else float("nan")
            prev_l1, prev_l2_vec, prev_l2_u = l1_rho, l2_vec, l2_u_scalar
            row = {
                "limiter": lim,
                "alpha_sg": alpha_sg,
                "grid": f"{n}x{n}",
                "steps": steps,
                "L1_rho": l1_rho,
                "p_L1": p_l1,
                "L2_u_vec": l2_vec,
                "p_L2_vec": p_l2_vec,
                "L2_u_scalar": l2_u_scalar,
                "p_L2_scalar": p_l2_u,
            }
            rows.append(row)
            print(
                f"  [Vortex {lim:6s} a={alpha_sg:4.1f} {n:3d}^2] L1={l1_rho:.3e} (p={p_l1:.3f}) "
                f"L2_vec={l2_vec:.3e} (p={p_l2_vec:.3f}) L2_scalar={l2_u_scalar:.3e}",
                flush=True,
            )
    _write_csv(OUT_DIR / "part4a_tecno2sg_vortex_vector_l2.csv", rows)
    return rows


def main() -> None:
    t0 = time.perf_counter()
    gas = IdealGas(1.4)
    if "--only-vortex" not in sys.argv:
        run_unified_timings(gas)
    if "--only-timings" not in sys.argv:
        run_vortex_vector_l2(gas)
    print(f"\n[UNIFIED] DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
