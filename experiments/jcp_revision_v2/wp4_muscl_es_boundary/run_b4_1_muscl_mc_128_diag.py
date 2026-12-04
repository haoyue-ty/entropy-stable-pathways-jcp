"""B4.1: Diagnose the anomalous 158x jump in ||rho_D - rho_B||_inf for MUSCL-MC on 128^2 vortex.

In ``partC_vortex_BD_field_diff.csv``, MUSCL-MC's max|rho_D - rho_B| drops from 8.18e-5 (32^2)
to 9.94e-6 (64^2), then jumps to 1.57e-3 at 128^2 even though E_at = 3.22e-9.
This script reruns 128^2 MUSCL-MC (B_u vs D_u, identical to WP4 Part C: CFL=0.25, T=10.0),
tracks time series of ||rho_D - rho_B||_inf, ||rho_D - rho_B||_1, exact location (x*, y*)
relative to the advected vortex core (x_c(t), y_c(t)), MC-limiter branch switches between B_u
and D_u, and negative-entropy-face statistics from ``audit_muscl_mc_entropy_balance``.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.wp4_muscl_es_boundary.run_wp4_muscl_and_tecno2 import (
    OUT_DIR,
    Q_AA,
    WEIGHTS,
    _muscl_mc_rhs_and_obs,
)
from solver.cases import isentropic_vortex as vortex_case
from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, assert_physical, conservative_to_primitive
from solver.fluxes.tecno2_pathway import audit_muscl_mc_entropy_balance, with_two_ghost_layers


def _mc_branch_id(q: np.ndarray, axis: int) -> np.ndarray:
    """Return integer branch code of MC limiter minmod(0.5*(dq_l+dq_r), 2*dq_l, 2*dq_r):
       0: zeroed (local extremum, dq_l * dq_r <= 0)
       1: central 0.5*(dq_l + dq_r)
       2: 2*dq_l active
       3: 2*dq_r active
    """
    if axis == 1:
        dq_l = q[:, 1:-1] - q[:, :-2]
        dq_r = q[:, 2:] - q[:, 1:-1]
    else:
        dq_l = q[1:-1, :] - q[:-2, :]
        dq_r = q[2:, :] - q[1:-1, :]
    same = (dq_l * dq_r) > 0.0
    a_c = np.abs(0.5 * (dq_l + dq_r))
    a_l = np.abs(2.0 * dq_l)
    a_r = np.abs(2.0 * dq_r)
    branch = np.zeros(dq_l.shape, dtype=np.int8)
    c_min = same & (a_c <= a_l) & (a_c <= a_r)
    l_min = same & (~c_min) & (a_l <= a_r)
    r_min = same & (~c_min) & (~l_min)
    branch[c_min] = 1
    branch[l_min] = 2
    branch[r_min] = 3
    return branch


def _periodic_dist(x: float, y: float, xc: float, yc: float, lx: float = 10.0, ly: float = 10.0) -> float:
    dx = (x - xc + 0.5 * lx) % lx - 0.5 * lx
    dy = (y - yc + 0.5 * ly) % ly - 0.5 * ly
    return float(math.hypot(dx, dy))


def main() -> None:
    t0 = time.perf_counter()
    gas = IdealGas(gamma=1.4)
    n = 128
    cfl_scale = 2.5
    final_time = 10.0

    mesh, initial = vortex_case.initial_state(n=n, gas=gas)
    proto = vortex_case.locked_protocol(n=n, gas=gas)
    boundaries = BoundarySet.periodic()

    steps_t10 = int(math.ceil(proto["steps"] / cfl_scale))
    steps = max(1, int(math.ceil(steps_t10 * (final_time / float(vortex_case.FINAL_TIME)))))
    dt = float(final_time) / steps

    x_c = mesh.xlim[0] + (np.arange(n) + 0.5) * mesh.dx
    y_c = mesh.ylim[0] + (np.arange(n) + 0.5) * mesh.dy
    lx = mesh.xlim[1] - mesh.xlim[0]
    ly = mesh.ylim[1] - mesh.ylim[0]

    state_b = initial.copy()
    state_d = initial.copy()
    e_at_d = 0.0

    # Sample ~80 checkpoints including dense early & late coverage
    sample_stride = max(1, steps // 80)
    checkpoints: list[dict[str, object]] = []

    def _inspect(step_idx: int, t_val: float) -> dict[str, object]:
        pb = conservative_to_primitive(state_b, gas)
        pd = conservative_to_primitive(state_d, gas)
        diff_rho = np.abs(pd[..., 0] - pb[..., 0])
        diff_p = np.abs(pd[..., 3] - pb[..., 3])
        diff_v = np.sqrt(np.sum((pd[..., 1:3] - pb[..., 1:3]) ** 2, axis=-1))

        idx_max = np.unravel_index(int(np.argmax(diff_rho)), diff_rho.shape)
        j_m, i_m = int(idx_max[0]), int(idx_max[1])
        xm, ym = float(x_c[i_m]), float(y_c[j_m])

        # Exact advected vortex center (advects with (u_inf, v_inf) = (1, 1) from (5, 5) on [0,10]^2)
        xc_exact = (5.0 + 1.0 * t_val) % lx
        yc_exact = (5.0 + 1.0 * t_val) % ly
        r_max = _periodic_dist(xm, ym, xc_exact, yc_exact, lx, ly)

        # Compare MC limiter active branch in x & y on primitive density/pressure
        pad_b = conservative_to_primitive(with_two_ghost_layers(state_b, boundaries, gas), gas)
        pad_d = conservative_to_primitive(with_two_ghost_layers(state_d, boundaries, gas), gas)
        bx_b = _mc_branch_id(pad_b[2:-2, 1:-1, 0], axis=1)
        bx_d = _mc_branch_id(pad_d[2:-2, 1:-1, 0], axis=1)
        by_b = _mc_branch_id(pad_b[1:-1, 2:-2, 0], axis=0)
        by_d = _mc_branch_id(pad_d[1:-1, 2:-2, 0], axis=0)
        sw_x = (bx_b != bx_d)
        sw_y = (by_b != by_d)
        sw_any = sw_x | sw_y

        # Audit entropy defect & negative faces on B_u and D_u at this checkpoint
        aud_b = audit_muscl_mc_entropy_balance(state_b, mesh, boundaries, gas, q_aa=Q_AA, q_at=0.0)
        aud_d = audit_muscl_mc_entropy_balance(state_d, mesh, boundaries, gas, q_aa=Q_AA, q_at=0.396)

        # Count cells where |rho_D - rho_B| > 1e-4
        n_gt_1e4 = int(np.count_nonzero(diff_rho > 1.0e-4))
        n_gt_1e5 = int(np.count_nonzero(diff_rho > 1.0e-5))

        return {
            "step": step_idx,
            "time": t_val,
            "max_abs_diff_rho": float(diff_rho[j_m, i_m]),
            "mean_abs_diff_rho": float(np.mean(diff_rho)),
            "max_abs_diff_p": float(np.max(diff_p)),
            "max_diff_vel": float(np.max(diff_v)),
            "i_max": i_m,
            "j_max": j_m,
            "x_max": xm,
            "y_max": ym,
            "vortex_xc": xc_exact,
            "vortex_yc": yc_exact,
            "dist_from_vortex_center": r_max,
            "rho_B_at_max": float(pb[j_m, i_m, 0]),
            "rho_D_at_max": float(pd[j_m, i_m, 0]),
            "mc_branch_x_B_at_max": int(bx_b[j_m, i_m]),
            "mc_branch_x_D_at_max": int(bx_d[j_m, i_m]),
            "mc_branch_y_B_at_max": int(by_b[j_m, i_m]),
            "mc_branch_y_D_at_max": int(by_d[j_m, i_m]),
            "mc_switch_cells_x": int(np.count_nonzero(sw_x)),
            "mc_switch_cells_y": int(np.count_nonzero(sw_y)),
            "mc_switch_cells_any": int(np.count_nonzero(sw_any)),
            "cells_diff_gt_1e4": n_gt_1e4,
            "cells_diff_gt_1e5": n_gt_1e5,
            "E_at_cum": e_at_d,
            "B_neg_actual_faces": int(aud_b["negative_actual_face_count"]),
            "D_neg_actual_faces": int(aud_d["negative_actual_face_count"]),
            "B_rel_defect": float(aud_b["relative_defect_vs_D_rec"]),
            "D_rel_defect": float(aud_d["relative_defect_vs_D_rec"]),
            "B_rho_min": float(np.min(pb[..., 0])),
            "D_rho_min": float(np.min(pd[..., 0])),
        }

    print(f"[B4.1] Running 128^2 MUSCL-MC B_u vs D_u diagnostic ({steps} steps, dt={dt:.5e})...", flush=True)
    checkpoints.append(_inspect(0, 0.0))

    for step in range(steps):
        # Advance B_u
        k0b, _ = _muscl_mc_rhs_and_obs(state_b, mesh, boundaries, gas, q_aa=Q_AA, q_at=0.0)
        s1b = state_b + dt * k0b
        assert_physical(s1b, gas)
        k1b, _ = _muscl_mc_rhs_and_obs(s1b, mesh, boundaries, gas, q_aa=Q_AA, q_at=0.0)
        s2b = 0.75 * state_b + 0.25 * (s1b + dt * k1b)
        assert_physical(s2b, gas)
        k2b, _ = _muscl_mc_rhs_and_obs(s2b, mesh, boundaries, gas, q_aa=Q_AA, q_at=0.0)
        state_b = state_b / 3.0 + (2.0 / 3.0) * (s2b + dt * k2b)
        assert_physical(state_b, gas)

        # Advance D_u
        k0d, i0d = _muscl_mc_rhs_and_obs(state_d, mesh, boundaries, gas, q_aa=Q_AA, q_at=0.396)
        s1d = state_d + dt * k0d
        assert_physical(s1d, gas)
        k1d, i1d = _muscl_mc_rhs_and_obs(s1d, mesh, boundaries, gas, q_aa=Q_AA, q_at=0.396)
        s2d = 0.75 * state_d + 0.25 * (s1d + dt * k1d)
        assert_physical(s2d, gas)
        k2d, i2d = _muscl_mc_rhs_and_obs(s2d, mesh, boundaries, gas, q_aa=Q_AA, q_at=0.396)
        state_d = state_d / 3.0 + (2.0 / 3.0) * (s2d + dt * k2d)
        assert_physical(state_d, gas)

        e_at_d += dt * (
            WEIGHTS[0] * float(i0d["dotE_at"])
            + WEIGHTS[1] * float(i1d["dotE_at"])
            + WEIGHTS[2] * float(i2d["dotE_at"])
        )

        if (step + 1) % sample_stride == 0 or (step + 1) == steps:
            t_now = (step + 1) * dt
            cp = _inspect(step + 1, t_now)
            checkpoints.append(cp)
            if (step + 1) % (sample_stride * 8) == 0 or (step + 1) == steps:
                print(
                    f"  [B4.1] step={step+1:4d} t={t_now:5.2f} max|d_rho|={cp['max_abs_diff_rho']:.3e} "
                    f"mean={cp['mean_abs_diff_rho']:.3e} r_from_core={cp['dist_from_vortex_center']:.3f} "
                    f"sw={cp['mc_switch_cells_any']:4d} gt1e-4={cp['cells_diff_gt_1e4']:4d} "
                    f"neg_f(B/D)={cp['B_neg_actual_faces']}/{cp['D_neg_actual_faces']}",
                    flush=True,
                )

    # Detailed spatial anatomy at final time T=10.0
    pb = conservative_to_primitive(state_b, gas)
    pd = conservative_to_primitive(state_d, gas)
    exact = vortex_case.exact_fields(mesh, final_time, gas)["primitive"]
    diff_rho = pd[..., 0] - pb[..., 0]
    abs_diff = np.abs(diff_rho)

    # Check radial distribution of |rho_D - rho_B| relative to vortex center (5.0, 5.0)
    xx, yy = np.meshgrid(x_c, y_c)
    dx_p = (xx - 5.0 + 5.0) % 10.0 - 5.0
    dy_p = (yy - 5.0 + 5.0) % 10.0 - 5.0
    rr = np.hypot(dx_p, dy_p)

    # Check high-frequency spectrum of (rho_D - rho_B) and of (rho_B - exact) and (rho_D - exact)
    spec_diff = np.abs(np.fft.rfft2(diff_rho)) ** 2
    kx = np.fft.rfftfreq(n, d=1.0 / n)
    ky = np.fft.fftfreq(n, d=1.0 / n)
    kk = np.hypot(kx[None, :], ky[:, None])
    high_k_frac_diff = float(np.sum(spec_diff[kk >= 16]) / max(float(np.sum(spec_diff)), 1e-30))
    nyq_frac_diff = float(np.sum(spec_diff[kk >= 32]) / max(float(np.sum(spec_diff)), 1e-30))

    # Top 10 cells of |rho_D - rho_B|
    flat_idx = np.argsort(abs_diff.ravel())[-10:][::-1]
    top_cells = []
    for fi in flat_idx:
        jj, ii = divmod(int(fi), n)
        top_cells.append({
            "i": ii, "j": jj, "x": float(x_c[ii]), "y": float(y_c[jj]),
            "r_core": float(rr[jj, ii]),
            "rho_exact": float(exact[jj, ii, 0]),
            "rho_B": float(pb[jj, ii, 0]),
            "rho_D": float(pd[jj, ii, 0]),
            "diff_D_minus_B": float(diff_rho[jj, ii]),
            "err_B": float(pb[jj, ii, 0] - exact[jj, ii, 0]),
            "err_D": float(pd[jj, ii, 0] - exact[jj, ii, 0]),
        })

    # Radial bands of max|diff|
    radial_bands = {}
    for lo, hi in ((0.0, 0.5), (0.5, 1.5), (1.5, 3.0), (3.0, 7.5)):
        m = (rr >= lo) & (rr < hi)
        radial_bands[f"r_[{lo},{hi})"] = {
            "max_abs_diff": float(np.max(abs_diff[m])) if np.any(m) else 0.0,
            "mean_abs_diff": float(np.mean(abs_diff[m])) if np.any(m) else 0.0,
            "max_abs_err_B": float(np.max(np.abs(pb[m, 0] - exact[m, 0]))) if np.any(m) else 0.0,
            "max_abs_err_D": float(np.max(np.abs(pd[m, 0] - exact[m, 0]))) if np.any(m) else 0.0,
        }

    # Find onset time where max_abs_diff_rho crosses 1e-5, 1e-4, 1e-3
    def _first_cross(thresh: float):
        for cp in checkpoints:
            if float(cp["max_abs_diff_rho"]) >= thresh:
                return {"step": cp["step"], "time": cp["time"], "val": cp["max_abs_diff_rho"], "r_core": cp["dist_from_vortex_center"]}
        return None

    csv_path = OUT_DIR / "b4_1_muscl_mc_128_timeseries.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(checkpoints[0].keys()))
        w.writeheader()
        w.writerows(checkpoints)

    report = {
        "benchmark": "B4.1: 128^2 MUSCL-MC isentropic vortex B_u vs D_u anomaly diagnosis",
        "n": n,
        "steps": steps,
        "dt": dt,
        "final_time": final_time,
        "E_at_D_u": e_at_d,
        "final_max_abs_diff_rho": float(np.max(abs_diff)),
        "final_mean_abs_diff_rho": float(np.mean(abs_diff)),
        "final_L1_err_B": float(np.mean(np.abs(pb[..., 0] - exact[..., 0]))),
        "final_L1_err_D": float(np.mean(np.abs(pd[..., 0] - exact[..., 0]))),
        "final_Linf_err_B": float(np.max(np.abs(pb[..., 0] - exact[..., 0]))),
        "final_Linf_err_D": float(np.max(np.abs(pd[..., 0] - exact[..., 0]))),
        "diff_high_k_ge16_energy_frac": high_k_frac_diff,
        "diff_high_k_ge32_energy_frac": nyq_frac_diff,
        "crossings": {
            "1e-5": _first_cross(1.0e-5),
            "1e-4": _first_cross(1.0e-4),
            "1e-3": _first_cross(1.0e-3),
        },
        "radial_bands": radial_bands,
        "top_10_diff_cells": top_cells,
        "wall_s": time.perf_counter() - t0,
    }
    out_json = OUT_DIR / "b4_1_muscl_mc_128_diagnosis.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        OUT_DIR / "b4_1_muscl_mc_128_fields.npz",
        rho_B=pb[..., 0],
        rho_D=pd[..., 0],
        rho_exact=exact[..., 0],
        diff_rho=diff_rho,
    )
    print(f"[B4.1] COMPLETE in {report['wall_s']:.1f}s -> {out_json}", flush=True)
    print(
        f"  Final max|rho_D-rho_B|={report['final_max_abs_diff_rho']:.4e} "
        f"(Linf err B={report['final_Linf_err_B']:.4e}, D={report['final_Linf_err_D']:.4e}) | "
        f"high-k>=16 frac={100*high_k_frac_diff:.1f}%, >=32 frac={100*nyq_frac_diff:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
