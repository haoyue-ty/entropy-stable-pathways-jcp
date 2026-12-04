"""WP5 Extension: Direct directional ablation on frozen Case 8 (x-faces vs. y-faces).

Bridges Section 6 (linearized non-normal dynamics about a flat 1D shock where all
y-face cross-mode terms vanish at O(eps^3)) and Section 7 (nonlinear finite-amplitude
Case-8 corrugation suppression of -42.0% / -77.9% in high-k energy).

Runs 7 configurations on frozen Case 8 (128x32, Mach 6, T=0.08, 1912 SSP-RK3 steps):
  - Bu         : (q_at_x=0.0,   q_at_y=0.0)
  - Du_xonly   : (q_at_x=0.396, q_at_y=0.0)
  - Du_yonly   : (q_at_x=0.0,   q_at_y=0.396)
  - Du_both    : (q_at_x=0.396, q_at_y=0.396)
  - Du3x_xonly : (q_at_x=1.188, q_at_y=0.0)
  - Du3x_yonly : (q_at_x=0.0,   q_at_y=1.188)
  - Du3x_both  : (q_at_x=1.188, q_at_y=1.188)

Tracks time evolution of k=4, k=8, k=12 front modal amplitudes/energies, total high-k
energy E_HF, transverse-velocity high-k energy, directional entropy production rates
(dot_E_at_x, dot_E_at_y) and cumulative budgets (E_at_x, E_at_y, E_total, Lambda_s).
All frozen solver modules remain strictly untouched.
"""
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

from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.core.boundary import with_ghost_cells
from solver.core.euler import assert_physical, conservative_to_primitive
from solver.diagnostics.flagship_cross_modal_case8 import (
    local_front_widths,
    spectral_content,
)
from experiments.jcp_revision_v2.wp2_matched_total_budget.run_wp2_matched_budget import (
    Q_AA_REF,
    Q_AT_HIGH,
    Q_AT_REF,
    WEIGHTS,
    _case8_front_masks,
    fused_interface_flux_and_entropy,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "directional_ablation"
SAMPLE_STRIDE = 16


CONFIGS: list[tuple[str, float, float]] = [
    ("Bu", 0.0, 0.0),
    ("Du_xonly", Q_AT_REF, 0.0),
    ("Du_yonly", 0.0, Q_AT_REF),
    ("Du_both", Q_AT_REF, Q_AT_REF),
    ("Du3x_xonly", Q_AT_HIGH, 0.0),
    ("Du3x_yonly", 0.0, Q_AT_HIGH),
    ("Du3x_both", Q_AT_HIGH, Q_AT_HIGH),
]


def _extract_snapshot(
    state: np.ndarray,
    setup: case8_case.InitialSetup,
    step: int,
    t_val: float,
    acc: dict[str, float],
    inst_rates: dict[str, float],
) -> dict[str, float]:
    mesh = setup.mesh
    gas = setup.gas
    prim = conservative_to_primitive(state, gas)
    fronts = local_front_widths(prim[..., 3], setup)
    disp = fronts["front_displacement"]
    spec = spectral_content(disp, setup.y, mode=case8_case.MODE)

    x_c = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    win = np.abs(x_c[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    v_prof = np.array([
        float(np.mean(prim[j, win[j], 2])) if np.any(win[j]) else 0.0
        for j in range(mesh.ny)
    ])
    v_spec = spectral_content(v_prof, setup.y, mode=case8_case.MODE)

    return {
        "step": float(step),
        "time": float(t_val),
        "shock_width": float(np.nanmean(fronts["width"])),
        "front_rms": float(np.sqrt(np.nanmean(disp**2))),
        "a4_amp": float(spec["amplitude"][4]),
        "a8_amp": float(spec["amplitude"][8]),
        "a12_amp": float(spec["amplitude"][12]),
        "E_k4": float(spec["energy"][4]),
        "E_k8": float(spec["energy"][8]),
        "E_k12": float(spec["energy"][12]),
        "E_HF": float(spec["high_k_energy"]),
        "v_k4": float(v_spec["energy"][4]),
        "v_k8": float(v_spec["energy"][8]),
        "v_HF": float(v_spec["high_k_energy"]),
        "dot_E_at_x": float(inst_rates["at_x"]),
        "dot_E_at_y": float(inst_rates["at_y"]),
        "dot_E_at": float(inst_rates["at_x"] + inst_rates["at_y"]),
        "E_at_x": float(acc["at_x"]),
        "E_at_y": float(acc["at_y"]),
        "E_at": float(acc["at_x"] + acc["at_y"]),
        "E_total": float(acc["total"]),
    }


def run_one_directional_case(name: str, q_at_x: float, q_at_y: float) -> dict[str, object]:
    t0 = time.perf_counter()
    setup = case8_case.initial_setup()
    proto = case8_case.locked_protocol()
    mesh = setup.mesh
    gas = setup.gas
    boundaries = setup.boundaries
    dt = float(proto["dt"])
    steps = int(proto["steps"])
    x_mask, y_mask = _case8_front_masks(setup)
    nx_arr = np.array([1.0, 0.0])
    ny_arr = np.array([0.0, 1.0])

    state = np.array(setup.state, copy=True)
    acc = {
        "bg": 0.0,
        "aa": 0.0,
        "at_x": 0.0,
        "at_y": 0.0,
        "front_at_x": 0.0,
        "front_at_y": 0.0,
        "total": 0.0,
    }

    def _stage(u_st: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        ghost = with_ghost_cells(u_st, boundaries, gas)
        fx, xi = fused_interface_flux_and_entropy(
            ghost[1:-1, :-1],
            ghost[1:-1, 1:],
            nx_arr,
            gas,
            method="acoustic_es",
            q_aa=Q_AA_REF,
            strength=q_at_x,
        )
        fy, yi = fused_interface_flux_and_entropy(
            ghost[:-1, 1:-1],
            ghost[1:, 1:-1],
            ny_arr,
            gas,
            method="acoustic_es",
            q_aa=Q_AA_REF,
            strength=q_at_y,
        )
        rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

        y_bg = yi["pi_bg"][:-1, :]
        y_aa = yi["pi_aa"][:-1, :]
        y_tan = yi["pi_tan"][:-1, :]
        y_tot = yi["pi_total"][:-1, :]
        x_tan = xi["pi_tan"]

        return rhs, {
            "bg": float(mesh.dy * np.sum(xi["pi_bg"]) + mesh.dx * np.sum(y_bg)),
            "aa": float(mesh.dy * np.sum(xi["pi_aa"]) + mesh.dx * np.sum(y_aa)),
            "at_x": float(mesh.dy * np.sum(x_tan)),
            "at_y": float(mesh.dx * np.sum(y_tan)),
            "front_at_x": float(mesh.dy * np.sum(x_tan[x_mask])),
            "front_at_y": float(mesh.dx * np.sum(y_tan[y_mask])),
            "total": float(mesh.dy * np.sum(xi["pi_total"]) + mesh.dx * np.sum(y_tot)),
        }

    # Initial rates at step 0
    _, r_init = _stage(state)
    series: list[dict[str, float]] = [
        _extract_snapshot(state, setup, 0, 0.0, acc, r_init)
    ]

    for step in range(1, steps + 1):
        k0, r0 = _stage(state)
        s1 = state + dt * k0
        assert_physical(s1, gas)
        k1, r1 = _stage(s1)
        s2 = 0.75 * state + 0.25 * (s1 + dt * k1)
        assert_physical(s2, gas)
        k2, r2 = _stage(s2)
        state = state / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)
        assert_physical(state, gas)

        for key in acc:
            acc[key] += dt * (
                WEIGHTS[0] * r0[key] + WEIGHTS[1] * r1[key] + WEIGHTS[2] * r2[key]
            )

        if step % SAMPLE_STRIDE == 0 or step == steps:
            inst = {
                "at_x": WEIGHTS[0] * r0["at_x"] + WEIGHTS[1] * r1["at_x"] + WEIGHTS[2] * r2["at_x"],
                "at_y": WEIGHTS[0] * r0["at_y"] + WEIGHTS[1] * r1["at_y"] + WEIGHTS[2] * r2["at_y"],
            }
            series.append(_extract_snapshot(state, setup, step, step * dt, acc, inst))

    final = series[-1]
    e_at = acc["at_x"] + acc["at_y"]
    e_front_at = acc["front_at_x"] + acc["front_at_y"]
    prim = conservative_to_primitive(state, gas)

    summary = {
        "case": name,
        "q_at_x": q_at_x,
        "q_at_y": q_at_y,
        "E_total": acc["total"],
        "E_bg": acc["bg"],
        "E_aa": acc["aa"],
        "E_at": e_at,
        "E_at_x": acc["at_x"],
        "E_at_y": acc["at_y"],
        "frac_x_of_at": acc["at_x"] / e_at if e_at > 1.0e-18 else 0.0,
        "frac_y_of_at": acc["at_y"] / e_at if e_at > 1.0e-18 else 0.0,
        "Lambda_s": e_front_at / e_at if e_at > 1.0e-18 else 0.0,
        "Lambda_s_x": acc["front_at_x"] / acc["at_x"] if acc["at_x"] > 1.0e-18 else 0.0,
        "Lambda_s_y": acc["front_at_y"] / acc["at_y"] if acc["at_y"] > 1.0e-18 else 0.0,
        "shock_width": final["shock_width"],
        "front_rms": final["front_rms"],
        "a4_amp": final["a4_amp"],
        "a8_amp": final["a8_amp"],
        "a12_amp": final["a12_amp"],
        "E_k4": final["E_k4"],
        "E_k8": final["E_k8"],
        "E_k12": final["E_k12"],
        "E_HF": final["E_HF"],
        "v_k4": final["v_k4"],
        "v_k8": final["v_k8"],
        "v_HF": final["v_HF"],
        "rho_min": float(np.min(prim[..., 0])),
        "p_min": float(np.min(prim[..., 3])),
        "wall_s": time.perf_counter() - t0,
    }
    return {"summary": summary, "series": series}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    results: dict[str, dict[str, object]] = {}

    with ProcessPoolExecutor(max_workers=min(7, len(CONFIGS))) as ex:
        fut_map = {
            ex.submit(run_one_directional_case, name, qx, qy): name
            for name, qx, qy in CONFIGS
        }
        for fut in as_completed(fut_map):
            name = fut_map[fut]
            res = fut.result()
            results[name] = res
            s = res["summary"]
            print(
                f"[DONE] {name:11s} | E_at={s['E_at']:.5e} (x:{100*s['frac_x_of_at']:5.1f}%, y:{100*s['frac_y_of_at']:5.1f}%) "
                f"| E_k4={s['E_k4']:.4e} E_k8={s['E_k8']:.4e} E_HF={s['E_HF']:.4e} "
                f"| RMS={s['front_rms']:.5f} Ws={s['shock_width']:.5f} ({s['wall_s']:.1f}s)",
                flush=True,
            )

    ordered = [results[name] for name, _, _ in CONFIGS]
    bu = results["Bu"]["summary"]

    # Add relative changes vs Bu
    summary_rows: list[dict[str, object]] = []
    for item in ordered:
        s = dict(item["summary"])
        s["dE_k4_pct"] = 100.0 * (s["E_k4"] - bu["E_k4"]) / bu["E_k4"]
        s["dE_k8_pct"] = 100.0 * (s["E_k8"] - bu["E_k8"]) / bu["E_k8"]
        s["dE_HF_pct"] = 100.0 * (s["E_HF"] - bu["E_HF"]) / bu["E_HF"]
        s["dRMS_pct"] = 100.0 * (s["front_rms"] - bu["front_rms"]) / bu["front_rms"]
        s["dWs_pct"] = 100.0 * (s["shock_width"] - bu["shock_width"]) / bu["shock_width"]
        s["dv_HF_pct"] = 100.0 * (s["v_HF"] - bu["v_HF"]) / bu["v_HF"]
        summary_rows.append(s)

    # Save summary CSV
    sum_csv = OUT_DIR / "directional_ablation_summary.csv"
    with sum_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Save time-series CSV
    ts_csv = OUT_DIR / "directional_ablation_timeseries.csv"
    ts_fields = ["case"] + list(ordered[0]["series"][0].keys())
    with ts_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ts_fields)
        writer.writeheader()
        for item in ordered:
            cname = item["summary"]["case"]
            for row in item["series"]:
                out = {"case": cname}
                out.update(row)
                writer.writerow(out)

    # Save JSON summary
    json_path = OUT_DIR / "directional_ablation_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "configs": CONFIGS,
                "sample_stride": SAMPLE_STRIDE,
                "wall_total_s": time.perf_counter() - t_all,
                "summary": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Directional Ablation Summary (vs. Bu) ===")
    for s in summary_rows:
        print(
            f"{s['case']:11s} | E_at={s['E_at']:.4e} (x:{100*s['frac_x_of_at']:5.1f}%, y:{100*s['frac_y_of_at']:5.1f}%) "
            f"| dE_k4={s['dE_k4_pct']:+6.2f}% | dE_k8={s['dE_k8_pct']:+6.2f}% | dE_HF={s['dE_HF_pct']:+6.2f}% "
            f"| dRMS={s['dRMS_pct']:+6.2f}% | dWs={s['dWs_pct']:+6.2f}% | dv_HF={s['dv_HF_pct']:+6.2f}%"
        )
    print(f"[SAVED] {sum_csv} and {ts_csv} (total {time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
