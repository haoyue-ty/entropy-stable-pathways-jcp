"""Fixed CFL=0.50 positivity-backtracking stress test across all 6 schemes (Case 8, 128x32, T=0.08).

Reuses the exact verified Numba @njit kernels from run_wp7_computational_cost.py.
Outputs:
  - experiments/jcp_revision_v2/wp7_advisor_revision/outputs/computational_cost_cfl050_stress.json
  - Updates computational_cost_benchmark.json with 'case8_fixed_cfl050_stress'
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.finite_volume import finite_volume_rhs
from solver.diagnostics.flagship_cross_modal_case8 import local_front_widths, spectral_content
from experiments.jcp_revision_v2.wp7_advisor_revision.run_wp7_computational_cost import (
    nb_cartesian_dt,
    nb_es_roe_flux,
    nb_hlle_flux,
    nb_hllemcc_flux,
    nb_is_physical,
    nb_kep_es_rus_flux,
    nb_tecno2_rhs,
    nb_unified_rhs,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def run_backtracking_at_cfl(setup, rhs_fn, gas: IdealGas, cfl: float, t_final: float) -> dict[str, object]:
    mesh, bc = setup.mesh, setup.boundaries
    st = setup.state.copy()
    t_cur = 0.0
    steps = 0
    rejected = 0
    max_step_halvings = 0
    t0 = time.perf_counter()
    max_steps = 40000
    while t_cur < t_final - 1e-14 and steps < max_steps:
        dt = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, cfl), t_final - t_cur)
        accepted = False
        halvings = 0
        for _ in range(16):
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
                halvings += 1
                dt *= 0.5
        if halvings > max_step_halvings:
            max_step_halvings = halvings
        if not accepted:
            return {
                "ok": False,
                "t_reached": float(t_cur),
                "steps": steps,
                "rejected": rejected,
                "max_step_halvings": max_step_halvings,
                "wall_s": float(time.perf_counter() - t0),
            }
        t_cur += dt
        steps += 1
    wall = time.perf_counter() - t0
    prim = conservative_to_primitive(st, gas)
    rho_min = float(np.min(prim[..., 0]))
    p_min = float(np.min(prim[..., 3]))
    fronts = local_front_widths(prim[..., 3], setup)
    spec = spectral_content(fronts["front_displacement"], setup.y, mode=case8_case.MODE)
    rms = float(np.sqrt(np.nanmean(fronts["front_displacement"] ** 2)))
    ws = float(np.nanmean(fronts["width"]))
    physically_clean = bool(np.isfinite(ws) and rho_min > 0.3 and rms < 0.05)
    return {
        "ok": True,
        "physically_clean": physically_clean,
        "t_reached": float(t_cur),
        "steps": steps,
        "rejected": rejected,
        "total_attempted_steps": steps + rejected,
        "max_step_halvings": max_step_halvings,
        "wall_s": float(wall),
        "rho_min": rho_min,
        "p_min": p_min,
        "shock_width": ws,
        "front_rms": rms,
        "front_high_k": float(spec["high_k_energy"]),
    }


def main() -> None:
    gas = IdealGas(1.4)
    setup = case8_case.initial_setup(gas=gas)
    mesh, bc = setup.mesh, setup.boundaries
    t_final = float(case8_case.locked_protocol()["final_time"])

    schemes = [
        ("HLLE", lambda st: finite_volume_rhs(st, mesh, bc, nb_hlle_flux, gas)),
        ("HLLEMCC", lambda st: finite_volume_rhs(st, mesh, bc, nb_hllemcc_flux, gas)),
        ("KEP-ES(Rus)", lambda st: finite_volume_rhs(st, mesh, bc, nb_kep_es_rus_flux, gas)),
        ("Matrix ES-Roe", lambda st: finite_volume_rhs(st, mesh, bc, nb_es_roe_flux, gas)),
        ("1st-Order ES (Du)", lambda st: nb_unified_rhs(st, mesh, bc, gas, q_aa=3.96, q_at=0.396, observe=False)[0]),
        ("TeCNO-2 (minmod)", lambda st: nb_tecno2_rhs(st, mesh, bc, gas, q_aa=3.96, q_at=0.396, use_eno2=False, observe=False)[0]),
        ("TeCNO-2 (eno2)", lambda st: nb_tecno2_rhs(st, mesh, bc, gas, q_aa=3.96, q_at=0.396, use_eno2=True, observe=False)[0]),
    ]

    # Warmup JIT
    for _, fn in schemes:
        fn(setup.state)

    # Interleaved 3 rounds at fixed CFL = 0.50 with positivity backtracking
    cfl_target = 0.50
    times_map: dict[str, list[float]] = {name: [] for name, _ in schemes}
    res_map: dict[str, dict[str, object]] = {}
    for _ in range(3):
        for name, fn in schemes:
            r = run_backtracking_at_cfl(setup, fn, gas, cfl_target, t_final)
            times_map[name].append(float(r["wall_s"]))
            res_map[name] = r

    rows = []
    for name, _ in schemes:
        r = dict(res_map[name])
        r["scheme"] = name
        r["cfl_target"] = cfl_target
        r["wall_s_median"] = float(np.median(times_map[name]))
        rows.append(r)
        print(
            f"[CFL={cfl_target:.2f}] {name:20s} | ok={r['ok']} clean={r.get('physically_clean')} "
            f"| steps={r['steps']:4d} rej={r['rejected']:4d} (max_halv={r['max_step_halvings']}) "
            f"| wall={1000*r['wall_s_median']:7.1f} ms | rho_min={r.get('rho_min', float('nan')):.4f} "
            f"| W_s={r.get('shock_width', float('nan')):.5f}",
            flush=True,
        )

    out_path = OUT_DIR / "computational_cost_cfl050_stress.json"
    out_path.write_text(json.dumps({"cfl_target": cfl_target, "results": rows}, indent=2) + "\n", encoding="utf-8")

    # Merge into master benchmark JSON as well
    bench_path = OUT_DIR / "computational_cost_benchmark.json"
    if bench_path.exists():
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        data["case8_fixed_cfl050_stress"] = rows
        bench_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"[WP7-5+] Saved {out_path} and updated {bench_path}")


if __name__ == "__main__":
    main()
