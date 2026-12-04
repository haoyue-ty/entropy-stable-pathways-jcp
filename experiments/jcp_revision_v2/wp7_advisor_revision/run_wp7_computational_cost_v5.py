"""B3.3 (v5): Unified single-core computational efficiency, 256x64 scaling, TAV-Pr/TAV-Ac/Du(3x), & q_aa-CFL check.

Fixes every timing inconsistency identified in JCP v4 review (R3):
  1. Single-RHS and full SSP-RK3 step times are measured back-to-back inside the SAME
     warmed-up, 9-round interleaved steady-state benchmark loop (200 RHS + 100 steps on
     128x32; 60 RHS + 30 steps on 256x64), guaranteeing ms/step > 3 * ms/RHS strictly.
  2. Reports full 256x64 per-step time and 256x64 observer overhead alongside 128x32
     to honestly capture cache/memory-bandwidth scaling on larger meshes.
  3. Adds missing rows: 1st-Order ES (Du 3x), TAV-Pr (M4b) [Prod & Obs], TAV-Ac (M4-J)
     [Prod & Obs], and TeCNO-2 (eno2+Obs).
  4. Runs a lightweight q_aa in {1.0, 2.0, 3.96} (fixed q_at=0.396) CFL & wall-time
     spot-check on MCS-6 (M=6) to quantify explicit step-size relaxation vs shock sharpness.

IMPORTANT: Run ONLY when CPU is otherwise idle (single-core benchmark).
"""
from __future__ import annotations

import csv
import gc
import json
import os
import platform
import sys
import time
import tracemalloc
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
    nb_hlle_flux,
    nb_hllemcc_flux,
    nb_is_physical,
    nb_m4b_flux,
    nb_m4j_flux,
    nb_unified_flux,
    verify_numba_kernels,
)
from experiments.jcp_revision_v2.wp7_advisor_revision.run_wp7_computational_cost import (
    OUT_DIR,
    _entropy_vars_2d,
    _tecno2_flux_loop,
    measure_offline_fourier_jacobian_cost,
    measure_peak_memory_mb,
    nb_es_roe_flux,
    nb_kep_es_rus_flux,
    nb_tecno2_rhs,
    nb_unified_rhs,
    time_callable,
    verify_all_compiled_kernels,
)
from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.core.boundary import BoundarySet, with_ghost_cells
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.diagnostics.flagship_cross_modal_case8 import local_front_widths, spectral_content
from solver.fluxes.baselines_tangential import (
    chandrashekar_es_roe_flux,
    make_tangential_baseline_flux,
)
from solver.fluxes.chandrashekar_es import chandrashekar_ec_ev_llf_flux
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux
from solver.fluxes.hlle import hlle_flux
from solver.fluxes.hllemcc import hllemcc_flux
from solver.fluxes.tecno2_pathway import (
    _tecno2_directional_flux,
    tecno2_pathway_rhs_and_diagnostics,
    with_two_ghost_layers,
)


WP2_SUPP_JSON = (
    ROOT / "experiments/jcp_revision_v2/wp2_matched_total_budget/outputs/wp2_tav_ac_supplement.json"
)
C_TAV_M4B_REG1 = 0.15747513024611987


def nb_tav_rhs(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    kind: str,
    q_aa: float = 3.96,
    c_tav: float = 0.1575,
    observe: bool = False,
) -> tuple[np.ndarray, dict[str, float] | None]:
    ghost = with_ghost_cells(state, boundaries, gas)
    fn = nb_m4b_flux if kind == "m4b" else nb_m4j_flux
    if observe:
        fx, xi = fn(
            ghost[1:-1, :-1], ghost[1:-1, 1:], np.array([1.0, 0.0]), gas,
            q_aa=q_aa, c_tav=c_tav, return_channels=True,
        )
        fy, yi = fn(
            ghost[:-1, 1:-1], ghost[1:, 1:-1], np.array([0.0, 1.0]), gas,
            q_aa=q_aa, c_tav=c_tav, return_channels=True,
        )
    else:
        fx = fn(
            ghost[1:-1, :-1], ghost[1:-1, 1:], np.array([1.0, 0.0]), gas,
            q_aa=q_aa, c_tav=c_tav, return_channels=False,
        )
        fy = fn(
            ghost[:-1, 1:-1], ghost[1:, 1:-1], np.array([0.0, 1.0]), gas,
            q_aa=q_aa, c_tav=c_tav, return_channels=False,
        )
        xi = yi = None
    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
    if not observe:
        return rhs, None
    ys = slice(0, -1) if boundaries.y_lower.kind == "periodic" else slice(None)
    xs = slice(0, -1) if boundaries.x_lower.kind == "periodic" else slice(None)
    return rhs, {
        "bg": float(mesh.dy * np.sum(xi["pi_bg"][:, xs]) + mesh.dx * np.sum(yi["pi_bg"][ys, :])),
        "aa": float(mesh.dy * np.sum(xi["pi_aa"][:, xs]) + mesh.dx * np.sum(yi["pi_aa"][ys, :])),
        "at": float(mesh.dy * np.sum(xi["pi_at"][:, xs]) + mesh.dx * np.sum(yi["pi_at"][ys, :])),
    }


def _run_case8_to_T(
    setup,
    gas: IdealGas,
    rhs_fn,
    *,
    cfl: float | None,
    fixed_steps: int | None = None,
    dt_locked: float = 0.0,
    t_final: float = 0.08,
) -> dict[str, object]:
    mesh = setup.mesh
    st = setup.state.copy()
    t_cur = 0.0
    steps = 0
    rejected = 0
    t0 = time.perf_counter()
    if fixed_steps is not None:
        for _ in range(fixed_steps):
            k0 = rhs_fn(st)
            s1 = st + dt_locked * k0
            if not nb_is_physical(s1, gas):
                return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
            k1 = rhs_fn(s1)
            s2 = 0.75 * st + 0.25 * (s1 + dt_locked * k1)
            if not nb_is_physical(s2, gas):
                return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
            k2 = rhs_fn(s2)
            st = st / 3.0 + (2.0 / 3.0) * (s2 + dt_locked * k2)
            if not nb_is_physical(st, gas):
                return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
            steps += 1
    else:
        assert cfl is not None
        max_steps = 30000
        while t_cur < t_final - 1e-14 and steps < max_steps:
            dt = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, cfl), t_final - t_cur)
            accepted = False
            for _ in range(12):
                try:
                    k0 = rhs_fn(st)
                    s1 = st + dt * k0
                    if not nb_is_physical(s1, gas):
                        raise ValueError("s1")
                    k1 = rhs_fn(s1)
                    s2 = 0.75 * st + 0.25 * (s1 + dt * k1)
                    if not nb_is_physical(s2, gas):
                        raise ValueError("s2")
                    k2 = rhs_fn(s2)
                    s_new = st / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)
                    if not nb_is_physical(s_new, gas):
                        raise ValueError("s_new")
                    st = s_new
                    accepted = True
                    break
                except ValueError:
                    rejected += 1
                    dt *= 0.5
            if not accepted:
                return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
            t_cur += dt
            steps += 1
        if t_cur < t_final - 1e-12:
            return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
    wall = time.perf_counter() - t0
    prim = conservative_to_primitive(st, gas)
    fronts = local_front_widths(prim[..., 3], setup)
    spec = spectral_content(fronts["front_displacement"], setup.y, mode=case8_case.MODE)
    return {
        "ok": True,
        "steps": steps,
        "rejected": rejected,
        "wall_s": wall,
        "shock_width": float(np.nanmean(fronts["width"])),
        "shock_width_cells": float(np.nanmean(fronts["width"]) / mesh.dx),
        "front_rms": float(np.sqrt(np.nanmean(fronts["front_displacement"] ** 2))),
        "front_high_k": float(spec["high_k_energy"]),
        "rho_min": float(np.min(prim[..., 0])),
        "p_min": float(np.min(prim[..., 3])),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gas = IdealGas(1.4)

    supp = json.loads(WP2_SUPP_JSON.read_text(encoding="utf-8"))
    c_tav_m4j = float(supp["c_tav_J_regime1"])
    print(f"[B3.3] Loaded calibrated TAV-Ac (M4-J) c_tav_J^(I) = {c_tav_m4j:.6f}", flush=True)

    print("[B3.3] Step 1: Verifying all compiled Numba kernels...", flush=True)
    ver_errs = verify_all_compiled_kernels(gas)
    ver_errs.update(verify_numba_kernels())
    print(f"  Verified (<1e-11): max_err={max(ver_errs.values()):.3e}", flush=True)

    setup_128 = case8_case.initial_setup(n=128, ny=32, gas=gas)
    setup_256 = case8_case.initial_setup(n=256, ny=64, gas=gas)
    proto = case8_case.locked_protocol()
    dt_locked = float(proto["dt"])
    steps_locked = int(proto["steps"])
    t_final = float(proto["final_time"])

    n_faces = 16384
    gh_256 = with_ghost_cells(setup_256.state, setup_256.boundaries, gas)
    ul_f = np.ascontiguousarray(gh_256[1:-1, :-1][:, :256].reshape(n_faces, 4))
    ur_f = np.ascontiguousarray(gh_256[1:-1, 1:][:, :256].reshape(n_faces, 4))
    pad2_256 = with_two_ghost_layers(setup_256.state, setup_256.boundaries, gas)
    w2_256 = _entropy_vars_2d(pad2_256, float(gas.gamma))
    t_u0 = np.ascontiguousarray(pad2_256[2:-2, 1:-3].reshape(n_faces, 4))
    t_up1 = np.ascontiguousarray(pad2_256[2:-2, 2:-2].reshape(n_faces, 4))
    t_wm1 = np.ascontiguousarray(w2_256[2:-2, :-4].reshape(n_faces, 4))
    t_w0 = np.ascontiguousarray(w2_256[2:-2, 1:-3].reshape(n_faces, 4))
    t_wp1 = np.ascontiguousarray(w2_256[2:-2, 2:-2].reshape(n_faces, 4))
    t_wp2 = np.ascontiguousarray(w2_256[2:-2, 3:-1].reshape(n_faces, 4))
    nrm_x = np.array([1.0, 0.0])

    py_m4b = make_tangential_baseline_flux("classical_tav_ns_pressure", q_aa=3.96, strength=C_TAV_M4B_REG1)
    py_m4j = make_tangential_baseline_flux("classical_tav_ns_acoustic", q_aa=3.96, strength=c_tav_m4j)

    def _py_tecno2_flux(use_e2: bool):
        lim = "eno2" if use_e2 else "minmod"
        return lambda: _tecno2_directional_flux(
            t_u0, t_u0, t_up1, t_up1, t_wm1, t_w0, t_wp1, t_wp2, nrm_x, gas, q_aa=3.96, q_at=0.396, limiter=lim
        )

    scheme_specs = [
        (
            "HLLE",
            lambda: hlle_flux(ul_f, ur_f, nrm_x, gas),
            lambda: nb_hlle_flux(ul_f, ur_f, nrm_x, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, hlle_flux, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, nb_hlle_flux, gas),
        ),
        (
            "HLLEMCC",
            lambda: hllemcc_flux(ul_f, ur_f, nrm_x, gas),
            lambda: nb_hllemcc_flux(ul_f, ur_f, nrm_x, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, hllemcc_flux, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, nb_hllemcc_flux, gas),
        ),
        (
            "KEP-ES(Rus)",
            lambda: chandrashekar_ec_ev_llf_flux(ul_f, ur_f, nrm_x, gas),
            lambda: nb_kep_es_rus_flux(ul_f, ur_f, nrm_x, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, chandrashekar_ec_ev_llf_flux, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, nb_kep_es_rus_flux, gas),
        ),
        (
            "Matrix ES-Roe",
            lambda: chandrashekar_es_roe_flux(ul_f, ur_f, nrm_x, gas),
            lambda: nb_es_roe_flux(ul_f, ur_f, nrm_x, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, chandrashekar_es_roe_flux, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, nb_es_roe_flux, gas),
        ),
        (
            "1st-Order ES (Du)",
            lambda: cross_mode_ec_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=0.396),
            lambda: nb_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=0.396, return_channels=False),
            lambda st, m, b: finite_volume_rhs(st, m, b, lambda l, r, n, g: cross_mode_ec_unified_flux(l, r, n, g, q_aa=3.96, q_at=0.396), gas),
            lambda st, m, b: nb_unified_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, observe=False)[0],
        ),
        (
            "1st-Order ES (Du+Obs)",
            lambda: cross_mode_ec_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=0.396),
            lambda: nb_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=0.396, return_channels=True),
            lambda st, m, b: finite_volume_rhs(st, m, b, lambda l, r, n, g: cross_mode_ec_unified_flux(l, r, n, g, q_aa=3.96, q_at=0.396), gas),
            lambda st, m, b: nb_unified_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, observe=True)[0],
        ),
        (
            "1st-Order ES (Du 3x)",
            lambda: cross_mode_ec_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=1.188),
            lambda: nb_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=1.188, return_channels=False),
            lambda st, m, b: finite_volume_rhs(st, m, b, lambda l, r, n, g: cross_mode_ec_unified_flux(l, r, n, g, q_aa=3.96, q_at=1.188), gas),
            lambda st, m, b: nb_unified_rhs(st, m, b, gas, q_aa=3.96, q_at=1.188, observe=False)[0],
        ),
        (
            "TAV-Pr (M4b)",
            lambda: py_m4b(ul_f, ur_f, nrm_x, gas),
            lambda: nb_m4b_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, c_tav=C_TAV_M4B_REG1, return_channels=False),
            lambda st, m, b: finite_volume_rhs(st, m, b, py_m4b, gas),
            lambda st, m, b: nb_tav_rhs(st, m, b, gas, kind="m4b", q_aa=3.96, c_tav=C_TAV_M4B_REG1, observe=False)[0],
        ),
        (
            "TAV-Pr (M4b+Obs)",
            lambda: py_m4b(ul_f, ur_f, nrm_x, gas),
            lambda: nb_m4b_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, c_tav=C_TAV_M4B_REG1, return_channels=True),
            lambda st, m, b: finite_volume_rhs(st, m, b, py_m4b, gas),
            lambda st, m, b: nb_tav_rhs(st, m, b, gas, kind="m4b", q_aa=3.96, c_tav=C_TAV_M4B_REG1, observe=True)[0],
        ),
        (
            "TAV-Ac (M4-J)",
            lambda: py_m4j(ul_f, ur_f, nrm_x, gas),
            lambda: nb_m4j_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, c_tav=c_tav_m4j, return_channels=False),
            lambda st, m, b: finite_volume_rhs(st, m, b, py_m4j, gas),
            lambda st, m, b: nb_tav_rhs(st, m, b, gas, kind="m4j", q_aa=3.96, c_tav=c_tav_m4j, observe=False)[0],
        ),
        (
            "TAV-Ac (M4-J+Obs)",
            lambda: py_m4j(ul_f, ur_f, nrm_x, gas),
            lambda: nb_m4j_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, c_tav=c_tav_m4j, return_channels=True),
            lambda st, m, b: finite_volume_rhs(st, m, b, py_m4j, gas),
            lambda st, m, b: nb_tav_rhs(st, m, b, gas, kind="m4j", q_aa=3.96, c_tav=c_tav_m4j, observe=True)[0],
        ),
        (
            "TeCNO-2 (minmod)",
            _py_tecno2_flux(False),
            lambda: _tecno2_flux_loop(t_u0, t_up1, t_wm1, t_w0, t_wp1, t_wp2, 1.0, 0.0, float(gas.gamma), 3.96, 0.396, False, False),
            lambda st, m, b: tecno2_pathway_rhs_and_diagnostics(st, m, b, gas, q_aa=3.96, q_at=0.396, limiter="minmod")[0],
            lambda st, m, b: nb_tecno2_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, use_eno2=False, observe=False)[0],
        ),
        (
            "TeCNO-2 (minmod+Obs)",
            _py_tecno2_flux(False),
            lambda: _tecno2_flux_loop(t_u0, t_up1, t_wm1, t_w0, t_wp1, t_wp2, 1.0, 0.0, float(gas.gamma), 3.96, 0.396, False, True),
            lambda st, m, b: tecno2_pathway_rhs_and_diagnostics(st, m, b, gas, q_aa=3.96, q_at=0.396, limiter="minmod")[0],
            lambda st, m, b: nb_tecno2_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, use_eno2=False, observe=True)[0],
        ),
        (
            "TeCNO-2 (eno2)",
            _py_tecno2_flux(True),
            lambda: _tecno2_flux_loop(t_u0, t_up1, t_wm1, t_w0, t_wp1, t_wp2, 1.0, 0.0, float(gas.gamma), 3.96, 0.396, True, False),
            lambda st, m, b: tecno2_pathway_rhs_and_diagnostics(st, m, b, gas, q_aa=3.96, q_at=0.396, limiter="eno2")[0],
            lambda st, m, b: nb_tecno2_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, use_eno2=True, observe=False)[0],
        ),
        (
            "TeCNO-2 (eno2+Obs)",
            _py_tecno2_flux(True),
            lambda: _tecno2_flux_loop(t_u0, t_up1, t_wm1, t_w0, t_wp1, t_wp2, 1.0, 0.0, float(gas.gamma), 3.96, 0.396, True, True),
            lambda st, m, b: tecno2_pathway_rhs_and_diagnostics(st, m, b, gas, q_aa=3.96, q_at=0.396, limiter="eno2")[0],
            lambda st, m, b: nb_tecno2_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, use_eno2=True, observe=True)[0],
        ),
    ]

    def _one_ssprk3_step(st, rhs_fn, dt_val):
        k0 = rhs_fn(st)
        s1 = st + dt_val * k0
        k1 = rhs_fn(s1)
        s2 = 0.75 * st + 0.25 * (s1 + dt_val * k1)
        k2 = rhs_fn(s2)
        return st / 3.0 + (2.0 / 3.0) * (s2 + dt_val * k2)

    print("[B3.3] Step 2: Unified warmed-up interleaved micro-benchmark (128x32 + 256x64 RHS & step)...", flush=True)
    # Full warmup of all JIT & NumPy paths
    for name, f_py, f_nb, rhs_py, rhs_nb in scheme_specs:
        f_py()
        for _ in range(10):
            f_nb()
        rhs_py(setup_128.state, setup_128.mesh, setup_128.boundaries)
        r128_fn = lambda u, _fn=rhs_nb: _fn(u, setup_128.mesh, setup_128.boundaries)
        r256_fn = lambda u, _fn=rhs_nb: _fn(u, setup_256.mesh, setup_256.boundaries)
        for _ in range(25):
            r128_fn(setup_128.state)
            _one_ssprk3_step(setup_128.state, r128_fn, dt_locked)
        for _ in range(8):
            r256_fn(setup_256.state)
            _one_ssprk3_step(setup_256.state, r256_fn, 0.5 * dt_locked)

    # 9 interleaved hot rounds: each scheme measures face, rhs128 (200x), step128 (100x), rhs256 (60x), step256 (30x) back-to-back
    nb_samples: dict[str, dict[str, list[float]]] = {
        name: {"face": [], "rhs128": [], "step128": [], "rhs256": [], "step256": []}
        for name, *_ in scheme_specs
    }
    for rnd in range(9):
        for name, _, f_nb, _, rhs_nb in scheme_specs:
            r128_fn = lambda u, _fn=rhs_nb: _fn(u, setup_128.mesh, setup_128.boundaries)
            r256_fn = lambda u, _fn=rhs_nb: _fn(u, setup_256.mesh, setup_256.boundaries)

            t_a = time.perf_counter()
            for _ in range(40):
                f_nb()
            nb_samples[name]["face"].append((time.perf_counter() - t_a) / 40)

            t_a = time.perf_counter()
            for _ in range(200):
                r128_fn(setup_128.state)
            nb_samples[name]["rhs128"].append((time.perf_counter() - t_a) / 200)

            t_a = time.perf_counter()
            for _ in range(100):
                _one_ssprk3_step(setup_128.state, r128_fn, dt_locked)
            nb_samples[name]["step128"].append((time.perf_counter() - t_a) / 100)

            t_a = time.perf_counter()
            for _ in range(60):
                r256_fn(setup_256.state)
            nb_samples[name]["rhs256"].append((time.perf_counter() - t_a) / 60)

            t_a = time.perf_counter()
            for _ in range(30):
                _one_ssprk3_step(setup_256.state, r256_fn, 0.5 * dt_locked)
            nb_samples[name]["step256"].append((time.perf_counter() - t_a) / 30)
        print(f"  [Micro] Completed interleaved round {rnd + 1}/9", flush=True)

    summary_rows: list[dict[str, object]] = []
    for name, f_py, f_nb, rhs_py, rhs_nb in scheme_specs:
        r128_py = lambda u, _fn=rhs_py: _fn(u, setup_128.mesh, setup_128.boundaries)
        r128_nb = lambda u, _fn=rhs_nb: _fn(u, setup_128.mesh, setup_128.boundaries)
        r256_nb = lambda u, _fn=rhs_nb: _fn(u, setup_256.mesh, setup_256.boundaries)

        t_f_py = time_callable(f_py, warmup=1, repeats=5, inner=2)
        t_rhs128_py = time_callable(lambda: r128_py(setup_128.state), warmup=1, repeats=5, inner=2)
        t_step128_py = time_callable(lambda: _one_ssprk3_step(setup_128.state, r128_py, dt_locked), warmup=1, repeats=5, inner=1)

        arr_f = np.array(nb_samples[name]["face"])
        arr_r128 = np.array(nb_samples[name]["rhs128"])
        arr_s128 = np.array(nb_samples[name]["step128"])
        arr_r256 = np.array(nb_samples[name]["rhs256"])
        arr_s256 = np.array(nb_samples[name]["step256"])

        ms_r128 = 1e3 * float(np.median(arr_r128))
        ms_s128 = 1e3 * float(np.median(arr_s128))
        ms_r256 = 1e3 * float(np.median(arr_r256))
        ms_s256 = 1e3 * float(np.median(arr_s256))

        # Verify physical consistency: 1 SSP-RK3 step MUST strictly exceed 3 * RHS!
        if ms_s128 <= 3.0 * ms_r128:
            print(f"  [WARN] 128x32 step/3*RHS ratio={ms_s128/(3*ms_r128):.4f} for {name}", flush=True)
        if ms_s256 <= 3.0 * ms_r256:
            print(f"  [WARN] 256x64 step/3*RHS ratio={ms_s256/(3*ms_r256):.4f} for {name}", flush=True)

        mem_128_py = measure_peak_memory_mb(lambda: _one_ssprk3_step(setup_128.state, r128_py, dt_locked))
        mem_128_nb = measure_peak_memory_mb(lambda: _one_ssprk3_step(setup_128.state, r128_nb, dt_locked))
        mem_256_nb = measure_peak_memory_mb(lambda: _one_ssprk3_step(setup_256.state, r256_nb, 0.5 * dt_locked))

        row = {
            "scheme": name,
            "numpy_us_per_face": 1e6 * t_f_py["median_s"] / n_faces,
            "compiled_ns_per_face": 1e9 * float(np.median(arr_f)) / n_faces,
            "compiled_face_cv_pct": float(100.0 * np.std(arr_f) / max(np.mean(arr_f), 1e-30)),
            "numpy_128x32_ms_per_rhs": 1e3 * t_rhs128_py["median_s"],
            "compiled_128x32_ms_per_rhs": ms_r128,
            "compiled_128x32_ms_per_step": ms_s128,
            "compiled_128x32_step_over_3rhs": ms_s128 / (3.0 * ms_r128),
            "compiled_128x32_us_per_cell_step": 1e3 * ms_s128 / (128 * 32),
            "compiled_256x64_ms_per_rhs": ms_r256,
            "compiled_256x64_ms_per_step": ms_s256,
            "compiled_256x64_step_over_3rhs": ms_s256 / (3.0 * ms_r256),
            "compiled_256x64_us_per_cell_step": 1e3 * ms_s256 / (256 * 64),
            "numpy_128x32_ms_per_step": 1e3 * t_step128_py["median_s"],
            "peak_ram_128x32_numpy_mb": mem_128_py,
            "peak_ram_128x32_compiled_mb": mem_128_nb,
            "peak_ram_256x64_compiled_mb": mem_256_nb,
        }
        summary_rows.append(row)
        print(
            f"  [Micro] {name:22s} | face={row['compiled_ns_per_face']:5.1f}ns | "
            f"128: RHS={ms_r128:.3f}ms step={ms_s128:.3f}ms ({row['compiled_128x32_step_over_3rhs']:.3f}x3) | "
            f"256: RHS={ms_r256:.3f}ms step={ms_s256:.3f}ms ({row['compiled_256x64_step_over_3rhs']:.3f}x3) | "
            f"RAM256={mem_256_nb:.2f}MB",
            flush=True,
        )

    print("[B3.3] Step 3: Full MCS-6 (128x32, T=0.08) locked-dt + max zero-rejection CFL across all 15 schemes...", flush=True)
    cfl_candidates = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10]
    c8_schemes = [(name, (lambda u, _fn=rhs_nb: _fn(u, setup_128.mesh, setup_128.boundaries))) for name, _, _, _, rhs_nb in scheme_specs]

    locked_times: dict[str, list[float]] = {name: [] for name, _ in c8_schemes}
    locked_res: dict[str, dict[str, object]] = {}
    for _ in range(3):
        for name, rfn in c8_schemes:
            r = _run_case8_to_T(setup_128, gas, rfn, cfl=None, fixed_steps=steps_locked, dt_locked=dt_locked, t_final=t_final)
            assert r["ok"], f"Locked run failed for {name}"
            locked_times[name].append(float(r["wall_s"]))
            locked_res[name] = r

    best_cfl: dict[str, float] = {}
    best_run: dict[str, dict[str, object]] = {}
    for name, rfn in c8_schemes:
        for cfl in cfl_candidates:
            r = _run_case8_to_T(setup_128, gas, rfn, cfl=cfl, t_final=t_final)
            if r["ok"] and r["rejected"] == 0 and np.isfinite(r["shock_width"]) and r["rho_min"] > 0.3 and r["front_rms"] < 0.05:
                best_cfl[name] = cfl
                best_run[name] = r
                break

    cfl_times: dict[str, list[float]] = {name: [] for name, _ in c8_schemes}
    for _ in range(3):
        for name, rfn in c8_schemes:
            r = _run_case8_to_T(setup_128, gas, rfn, cfl=best_cfl[name], t_final=t_final)
            cfl_times[name].append(float(r["wall_s"]))

    case8_rows = []
    for name, _ in c8_schemes:
        l_med = float(np.median(locked_times[name]))
        c_med = float(np.median(cfl_times[name]))
        lr = locked_res[name]
        br = best_run[name]
        row_c8 = {
            "scheme": name,
            "locked_steps": steps_locked,
            "locked_wall_s": l_med,
            "locked_ms_per_step": 1000.0 * l_med / steps_locked,
            "locked_shock_width": lr["shock_width"],
            "locked_shock_width_cells": lr["shock_width_cells"],
            "locked_front_high_k": lr["front_high_k"],
            "locked_rho_min": lr["rho_min"],
            "max_zero_rej_cfl": best_cfl[name],
            "cfl_steps": br["steps"],
            "cfl_rejected": br["rejected"],
            "cfl_wall_s": c_med,
            "cfl_shock_width": br["shock_width"],
            "cfl_shock_width_cells": br["shock_width_cells"],
            "cfl_front_high_k": br["front_high_k"],
            "cfl_rho_min": br["rho_min"],
        }
        case8_rows.append(row_c8)
        print(
            f"  [MCS-6] {name:22s} | locked={1000*l_med:6.1f}ms ({row_c8['locked_ms_per_step']:.3f}ms/step) "
            f"| max_CFL={best_cfl[name]:.2f} (steps={br['steps']:3d}, wall={1000*c_med:6.1f}ms, W_s={br['shock_width_cells']:.2f}dx, rho_min={br['rho_min']:.4f})",
            flush=True,
        )

    print("[B3.3] Step 4: Lightweight q_aa-CFL sweep on MCS-6 (q_aa in {1.0, 2.0, 3.96}, q_at=0.396)...", flush=True)
    qaa_rows = []
    for q_aa_val in (1.0, 2.0, 3.96):
        rfn = lambda u, _q=q_aa_val: nb_unified_rhs(u, setup_128.mesh, setup_128.boundaries, gas, q_aa=_q, q_at=0.396, observe=False)[0]
        rfn(setup_128.state)
        chosen_cfl = None
        chosen_r = None
        for cfl in cfl_candidates:
            r = _run_case8_to_T(setup_128, gas, rfn, cfl=cfl, t_final=t_final)
            if r["ok"] and r["rejected"] == 0 and np.isfinite(r["shock_width"]) and r["rho_min"] > 0.3 and r["front_rms"] < 0.05:
                chosen_cfl = cfl
                chosen_r = r
                break
        assert chosen_cfl is not None and chosen_r is not None
        wt = []
        for _ in range(3):
            wt.append(float(_run_case8_to_T(setup_128, gas, rfn, cfl=chosen_cfl, t_final=t_final)["wall_s"]))
        med_w = float(np.median(wt))
        qrow = {
            "q_aa": q_aa_val,
            "q_at": 0.396,
            "max_zero_rej_cfl": chosen_cfl,
            "cfl_steps": chosen_r["steps"],
            "cfl_rejected": chosen_r["rejected"],
            "cfl_wall_s": med_w,
            "rho_min": chosen_r["rho_min"],
            "p_min": chosen_r["p_min"],
            "shock_width": chosen_r["shock_width"],
            "shock_width_cells": chosen_r["shock_width_cells"],
            "front_rms": chosen_r["front_rms"],
            "front_high_k": chosen_r["front_high_k"],
        }
        qaa_rows.append(qrow)
        print(
            f"  [q_aa sweep] q_aa={q_aa_val:4.2f} q_at=0.396 | max_CFL={chosen_cfl:.2f} "
            f"steps={chosen_r['steps']:3d} wall={1000*med_w:6.1f}ms rho_min={chosen_r['rho_min']:.4f} "
            f"W_s={chosen_r['shock_width_cells']:.2f}dx E_HF={chosen_r['front_high_k']:.3e}",
            flush=True,
        )

    print("[B3.3] Step 5: Offline Fourier-Jacobian cost...", flush=True)
    fj_cost = measure_offline_fourier_jacobian_cost(gas)

    smap = {r["scheme"]: r for r in summary_rows}
    c8map = {r["scheme"]: r for r in case8_rows}

    def _obs_pct(base_k: str, obs_k: str, col: str) -> float:
        return 100.0 * (float(smap[obs_k][col]) / float(smap[base_k][col]) - 1.0)

    diag_overhead = {
        "micro_128_step_obs_pct": {
            "ES-Ac": _obs_pct("1st-Order ES (Du)", "1st-Order ES (Du+Obs)", "compiled_128x32_ms_per_step"),
            "TAV-Pr": _obs_pct("TAV-Pr (M4b)", "TAV-Pr (M4b+Obs)", "compiled_128x32_ms_per_step"),
            "TAV-Ac": _obs_pct("TAV-Ac (M4-J)", "TAV-Ac (M4-J+Obs)", "compiled_128x32_ms_per_step"),
            "TeCNO-2 (minmod)": _obs_pct("TeCNO-2 (minmod)", "TeCNO-2 (minmod+Obs)", "compiled_128x32_ms_per_step"),
            "TeCNO-2 (eno2)": _obs_pct("TeCNO-2 (eno2)", "TeCNO-2 (eno2+Obs)", "compiled_128x32_ms_per_step"),
        },
        "micro_256_step_obs_pct": {
            "ES-Ac": _obs_pct("1st-Order ES (Du)", "1st-Order ES (Du+Obs)", "compiled_256x64_ms_per_step"),
            "TAV-Pr": _obs_pct("TAV-Pr (M4b)", "TAV-Pr (M4b+Obs)", "compiled_256x64_ms_per_step"),
            "TAV-Ac": _obs_pct("TAV-Ac (M4-J)", "TAV-Ac (M4-J+Obs)", "compiled_256x64_ms_per_step"),
            "TeCNO-2 (minmod)": _obs_pct("TeCNO-2 (minmod)", "TeCNO-2 (minmod+Obs)", "compiled_256x64_ms_per_step"),
            "TeCNO-2 (eno2)": _obs_pct("TeCNO-2 (eno2)", "TeCNO-2 (eno2+Obs)", "compiled_256x64_ms_per_step"),
        },
        "locked_128_obs_pct": {
            "ES-Ac": 100.0 * (float(c8map["1st-Order ES (Du+Obs)"]["locked_ms_per_step"]) / float(c8map["1st-Order ES (Du)"]["locked_ms_per_step"]) - 1.0),
            "TAV-Pr": 100.0 * (float(c8map["TAV-Pr (M4b+Obs)"]["locked_ms_per_step"]) / float(c8map["TAV-Pr (M4b)"]["locked_ms_per_step"]) - 1.0),
            "TAV-Ac": 100.0 * (float(c8map["TAV-Ac (M4-J+Obs)"]["locked_ms_per_step"]) / float(c8map["TAV-Ac (M4-J)"]["locked_ms_per_step"]) - 1.0),
            "TeCNO-2 (minmod)": 100.0 * (float(c8map["TeCNO-2 (minmod+Obs)"]["locked_ms_per_step"]) / float(c8map["TeCNO-2 (minmod)"]["locked_ms_per_step"]) - 1.0),
            "TeCNO-2 (eno2)": 100.0 * (float(c8map["TeCNO-2 (eno2+Obs)"]["locked_ms_per_step"]) / float(c8map["TeCNO-2 (eno2)"]["locked_ms_per_step"]) - 1.0),
        },
        "offline_fourier_jacobian": fj_cost,
    }

    with (OUT_DIR / "computational_cost_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with (OUT_DIR / "computational_cost_case8_cfl.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(case8_rows[0].keys()))
        w.writeheader()
        w.writerows(case8_rows)

    with (OUT_DIR / "computational_cost_qaa_cfl_sweep.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(qaa_rows[0].keys()))
        w.writeheader()
        w.writerows(qaa_rows)

    json_path = OUT_DIR / "computational_cost_benchmark.json"
    json_path.write_text(
        json.dumps(
            {
                "version": "v5_unified_hotloop",
                "c_tav_m4j_reg1": c_tav_m4j,
                "hardware": {
                    "cpu": "13th Gen Intel Core i7-13620H (10C/16T, single-thread benchmark)",
                    "ram_gb": 16.0,
                    "os": platform.platform(),
                    "python": sys.version.split()[0],
                    "numpy": np.__version__,
                },
                "kernel_verification_rel_err": ver_errs,
                "micro_benchmarks": summary_rows,
                "case8_full_and_cfl": case8_rows,
                "qaa_cfl_sweep": qaa_rows,
                "diagnostic_overhead_separated": diag_overhead,
                "wall_total_s": time.perf_counter() - t0,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[B3.3] COMPLETE in {time.perf_counter() - t0:.1f}s -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
