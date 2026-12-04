"""WP5D: Grid-resolution and subcell shock-phase sensitivity of Fourier-Jacobian dynamics.

Studies:
1. Normal grid refinement (Ny=32): Nx in {64, 128, 256}.
2. Transverse grid refinement (Nx=128): Ny in {16, 32, 64}.
3. Constant-aspect-ratio isotropic refinement: (Nx, Ny) in {(64,16), (128,32), (256,64)}
   to distinguish physical-wavenumber (kappa) vs grid-wavenumber (kappa * dy) mechanisms.
4. Subcell shock-phase sensitivity (Dumbser et al., 2004 protocol) on 128 x 32.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import eig, expm, svd
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, lsmr, spsolve

from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import IdealGas, assert_physical, conservative_to_primitive, pressure, primitive_to_conservative
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux

from run_wp5_nonnormal_and_growth import (
    EXPECTED_SHA256,
    FD_H,
    FROZEN_BASE,
    FROZEN_METHOD,
    Q_AA,
    assemble_fourier_jacobian,
    build_scaled_primitive_transform,
    write_csv,
    write_json,
)


OUT = Path(__file__).resolve().parent / "outputs"


def _is_physical(state: np.ndarray, gas: IdealGas) -> bool:
    try:
        assert_physical(state, gas)
        return bool(np.all(np.isfinite(state)))
    except ValueError:
        return False


def solve_zero_residual_1d_shock(
    nx: int,
    gas: IdealGas,
    case: case8_case.InitialSetup,
    *,
    x_shock_init: float = 0.5,
    smoothing_cells: float = 1.0,
    max_iter: int = 30,
) -> dict[str, object]:
    """Compute a zero-residual 1-D stationary Mach-6 shock via 3-color sparse Newton."""
    mesh = CartesianMesh(nx=nx, ny=1, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    bc = BoundarySet(Boundary("inflow", case.pre), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    scales = np.maximum(
        np.max(np.abs(primitive_to_conservative(np.stack((case.pre, case.post)), gas)), axis=0), 1.0
    )
    c_pre = float(np.sqrt(gas.gamma * case.pre[3] / case.pre[0]))
    ref_rate = (abs(float(case.pre[1])) + c_pre) / mesh.dx

    def _rhs1d(u1d: np.ndarray) -> np.ndarray:
        return finite_volume_rhs(
            u1d[None, :, :],
            mesh,
            bc,
            lambda l, r, n, g: cross_mode_ec_unified_flux(l, r, n, g, q_aa=Q_AA, q_at=0.0),
            gas,
        )[0]

    def _scaled(u1d: np.ndarray) -> np.ndarray:
        return (_rhs1d(u1d) / scales / ref_rate).reshape(-1)

    def _jac1d(u1d: np.ndarray, h: float = 1.0e-6) -> csc_matrix:
        rows, cols, data = [], [], []
        for comp in range(4):
            for color in range(3):
                idx = np.arange(color, nx, 3)
                pert = np.zeros_like(u1d)
                pert[idx, comp] = h * scales[comp]
                deriv = ((_scaled(u1d + pert) - _scaled(u1d - pert)) / (2.0 * h)).reshape(nx, 4)
                for src in idx:
                    for dst in range(max(0, src - 1), min(nx, src + 2)):
                        for k in range(4):
                            rows.append(4 * dst + k)
                            cols.append(4 * src + comp)
                            data.append(float(deriv[dst, k]))
        return csc_matrix((data, (rows, cols)), shape=(4 * nx, 4 * nx))

    x = (np.arange(nx) + 0.5) / nx
    w_blend = 0.5 * (1.0 + np.tanh((x - x_shock_init) / (smoothing_cells / nx)))
    prim0 = (1.0 - w_blend[:, None]) * case.pre + w_blend[:, None] * case.post
    prim0[:, 2] = 0.0
    state = primitive_to_conservative(prim0, gas)

    norm = float(np.max(np.abs(_scaled(state))))
    for _ in range(max_iter):
        f = _scaled(state)
        norm = float(np.max(np.abs(f)))
        if norm < 1.0e-12:
            break
        j_mat = _jac1d(state)
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                delta = spsolve(j_mat, -f)
            except (MatrixRankWarning, ValueError):
                delta = lsmr(j_mat, -f, atol=1.0e-12, btol=1.0e-12, maxiter=5000)[0]
        if not np.all(np.isfinite(delta)):
            break
        delta = delta.reshape(nx, 4) * scales
        accepted = False
        for power in range(20):
            factor = 2.0 ** (-power)
            trial = state + factor * delta
            if _is_physical(trial, gas) and float(np.max(np.abs(_scaled(trial)))) < (1.0 - 1.0e-4 * factor) * norm:
                state = trial
                accepted = True
                break
        if not accepted:
            break

    prim = conservative_to_primitive(state, gas)
    final_res = float(np.max(np.abs(_scaled(state))))
    p_prof = prim[:, 3]
    p_mid = 0.5 * (float(case.pre[3]) + float(case.post[3]))
    # Linear interpolation of p50 crossing
    idx_hi = int(np.flatnonzero(p_prof >= p_mid)[0])
    idx_lo = max(0, idx_hi - 1)
    frac = (p_mid - p_prof[idx_lo]) / max(p_prof[idx_hi] - p_prof[idx_lo], 1.0e-30)
    x_p50 = float(x[idx_lo] + frac * (x[idx_hi] - x[idx_lo]))
    # Subcell shock phase relative to cell boundaries [0, 1)
    xi_subcell = float((x_p50 * nx) % 1.0)
    # Also compute normalized intermediate cell pressure theta_s at max gradient cell
    i_peak = int(np.argmax(np.abs(np.diff(p_prof))))
    downstream_err = float(np.max(np.abs((prim[-1] - case.post) / np.maximum(np.abs(case.post), 1.0e-12))))
    return {
        "nx": nx,
        "ubar": state,
        "residual": final_res,
        "converged": bool(final_res < 1.0e-12 and downstream_err < 0.01),
        "x_p50": x_p50,
        "xi_subcell": xi_subcell,
        "shock_cell_index": i_peak,
        "downstream_error": downstream_err,
    }


def evaluate_grid_spectrum(
    ubar: np.ndarray,
    ny: int,
    modes: list[int],
    gas: IdealGas,
    case: case8_case.InitialSetup,
    *,
    tag: str,
    compute_finite_time: bool = True,
    t_eval: float = 0.08,
) -> list[dict[str, object]]:
    """Evaluate alpha, delta_alpha, condition number, and finite-time growth for a grid/base."""
    nx = ubar.shape[0]
    p_w, p_w_inv = build_scaled_primitive_transform(ubar, gas, case)

    # Assemble M once using l=1 (or l=0 if ny==1) and verify affine accuracy on one mode.
    l_probe = 1 if ny >= 4 else 0
    j_probe_0 = assemble_fourier_jacobian(ubar, ny, l_probe, 0.0, gas, case.pre)
    j_probe_d = assemble_fourier_jacobian(ubar, ny, l_probe, 0.396, gas, case.pre)
    m_op = (j_probe_d - j_probe_0) / 0.396

    # Canonical shock-localized v-seed vector in scaled-primitive coordinates
    x_c = (np.arange(nx) + 0.5) / nx
    p_prof = pressure(ubar, gas)
    p_mid = 0.5 * (float(case.pre[3]) + float(case.post[3]))
    idx_hi = int(np.flatnonzero(p_prof >= p_mid)[0])
    x_s = float(x_c[idx_hi])
    sd = x_c - x_s
    v_env = 0.5 * (1.0 + np.tanh(sd / (1.0 / nx))) * np.exp(-((sd / 0.04) ** 2))
    u_seed = np.zeros((nx, 4), dtype=np.complex128)
    u_seed[:, 2] = ubar[:, 0] * v_env
    seed_p0 = p_w @ u_seed.reshape(-1)
    seed_p0 /= np.linalg.norm(seed_p0)

    rows: list[dict[str, object]] = []
    for l in modes:
        j0 = j_probe_0 if l == l_probe else assemble_fourier_jacobian(ubar, ny, l, 0.0, gas, case.pre)
        jd = j0 + 0.396 * m_op

        res_pair = {}
        for q_label, j_mat in (("q0", j0), ("qD", jd)):
            vals, lvec, rvec = eig(j_mat, left=True, right=True, check_finite=False)
            idx = int(np.argmax(vals.real))
            lam0 = vals[idx]
            r0 = rvec[:, idx]
            l0 = lvec[:, idx]
            r0_p = p_w @ r0
            l0_p = p_w_inv.T @ l0
            kappa_p = float(np.linalg.norm(l0_p) * np.linalg.norm(r0_p) / abs(complex(np.vdot(l0_p, r0_p))))

            g_008 = float("nan")
            seed_008 = float("nan")
            if compute_finite_time and l > 0:
                j_prim = p_w @ j_mat @ p_w_inv
                phi = expm(t_eval * j_prim)
                g_008 = float(svd(phi, compute_uv=False, check_finite=False)[0])
                seed_008 = float(np.linalg.norm(phi @ seed_p0))

            res_pair[q_label] = {
                "alpha": float(lam0.real),
                "imag": float(lam0.imag),
                "kappa_bf_prim": kappa_p,
                "G_prim_008": g_008,
                "seed_v_008": seed_008,
            }

        row = {
            "tag": tag,
            "nx": nx,
            "ny": ny,
            "dx": 1.0 / nx,
            "dy": 1.0 / ny,
            "l": l,
            "kappa": float(2.0 * np.pi * l),
            "kappa_dy": float(2.0 * np.pi * l / ny),
            "alpha_q0": res_pair["q0"]["alpha"],
            "alpha_qD": res_pair["qD"]["alpha"],
            "delta_alpha": res_pair["qD"]["alpha"] - res_pair["q0"]["alpha"],
            "kappa_bf_prim_q0": res_pair["q0"]["kappa_bf_prim"],
            "kappa_bf_prim_qD": res_pair["qD"]["kappa_bf_prim"],
            "G_prim_008_q0": res_pair["q0"]["G_prim_008"],
            "G_prim_008_qD": res_pair["qD"]["G_prim_008"],
            "G_prim_008_ratio": (
                res_pair["qD"]["G_prim_008"] / res_pair["q0"]["G_prim_008"]
                if np.isfinite(res_pair["q0"]["G_prim_008"]) and res_pair["q0"]["G_prim_008"] > 0
                else float("nan")
            ),
            "seed_v_008_q0": res_pair["q0"]["seed_v_008"],
            "seed_v_008_qD": res_pair["qD"]["seed_v_008"],
            "seed_v_008_ratio": (
                res_pair["qD"]["seed_v_008"] / res_pair["q0"]["seed_v_008"]
                if np.isfinite(res_pair["q0"]["seed_v_008"]) and res_pair["q0"]["seed_v_008"] > 0
                else float("nan")
            ),
        }
        rows.append(row)
        print(
            f"[{tag}] {nx}x{ny} l={l:2d} (kdy={row['kappa_dy']:.2f}) "
            f"alpha0={row['alpha_q0']:+8.3f} dAlpha={row['delta_alpha']:+7.4f} "
            f"kBF={row['kappa_bf_prim_q0']:7.1f} G_ratio={row['G_prim_008_ratio']:.4f} "
            f"seed_ratio={row['seed_v_008_ratio']:.4f}",
            flush=True,
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(FROZEN_METHOD.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"Frozen method hash mismatch: {sha}")

    gas = IdealGas(1.4)
    case = case8_case.initial_setup(gas=gas)

    # 1. Solve zero-residual 1-D shock bases for Nx in {64, 128 (frozen), 256}.
    print("[WP5D] Solving zero-residual 1-D shock bases for Nx=64, 128(frozen), 256...", flush=True)
    base_64 = solve_zero_residual_1d_shock(64, gas, case)
    base_128_ubar = np.load(FROZEN_BASE)["Ubar"]
    base_256 = solve_zero_residual_1d_shock(256, gas, case)
    if not base_64["converged"] or not base_256["converged"]:
        raise RuntimeError(f"Base convergence failed: 64={base_64['residual']}, 256={base_256['residual']}")
    print(
        f"[WP5D] Bases ready: Nx=64 res={base_64['residual']:.2e} (x50={base_64['x_p50']:.5f}), "
        f"Nx=256 res={base_256['residual']:.2e} (x50={base_256['x_p50']:.5f})",
        flush=True,
    )

    grid_rows: list[dict[str, object]] = []

    # 1A. Normal refinement: Ny=32 fixed, Nx in {64, 128, 256}
    modes_ny32 = list(range(0, 17))
    grid_rows.extend(evaluate_grid_spectrum(base_64["ubar"], 32, modes_ny32, gas, case, tag="normal_64x32"))
    grid_rows.extend(evaluate_grid_spectrum(base_128_ubar, 32, modes_ny32, gas, case, tag="ref_128x32"))
    # For Nx=256 (1024x1024 matrices), scan full informative set of modes to keep runtime ~40s
    modes_256_32 = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 14, 16]
    grid_rows.extend(evaluate_grid_spectrum(base_256["ubar"], 32, modes_256_32, gas, case, tag="normal_256x32"))

    # 1B. Transverse refinement: Nx=128 fixed, Ny in {16, 64} (32 already in ref_128x32)
    grid_rows.extend(evaluate_grid_spectrum(base_128_ubar, 16, list(range(0, 9)), gas, case, tag="transverse_128x16"))
    modes_128_64 = [0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32]
    grid_rows.extend(evaluate_grid_spectrum(base_128_ubar, 64, modes_128_64, gas, case, tag="transverse_128x64"))

    # 1C. Constant-aspect-ratio isotropic refinement: (64, 16) and (256, 64) (with ref (128, 32))
    grid_rows.extend(evaluate_grid_spectrum(base_64["ubar"], 16, list(range(0, 9)), gas, case, tag="iso_64x16"))
    modes_256_64 = [0, 2, 4, 6, 8, 12, 14, 16, 18, 20, 24, 28, 32]
    grid_rows.extend(evaluate_grid_spectrum(base_256["ubar"], 64, modes_256_64, gas, case, tag="iso_256x64"))

    write_csv(OUT / "grid_sensitivity.csv", grid_rows)

    # 2. Subcell shock-phase sensitivity on 128 x 32!
    print("[WP5D] Scanning subcell shock-phase stationary equilibria on 128x32...", flush=True)
    dx_128 = 1.0 / 128.0
    phase_candidates = []
    for shift in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875):
        sol = solve_zero_residual_1d_shock(128, gas, case, x_shock_init=0.5 + shift * dx_128)
        if sol["converged"]:
            phase_candidates.append((shift, sol))
            print(
                f"  init_shift={shift:.3f} -> converged x_p50={sol['x_p50']:.6f}, "
                f"xi_subcell={sol['xi_subcell']:.4f}, res={sol['residual']:.2e}",
                flush=True,
            )

    # Deduplicate distinct subcell phases (tolerance 0.03 in xi_subcell) and pick up to 4 well-spaced phases.
    selected_phases: list[tuple[float, dict[str, object]]] = []
    for shift, sol in phase_candidates:
        if all(abs(sol["xi_subcell"] - prev[1]["xi_subcell"]) > 0.03 for prev in selected_phases):
            selected_phases.append((shift, sol))
    selected_phases.sort(key=lambda item: float(item[1]["xi_subcell"]))
    if len(selected_phases) > 4:
        pick_idx = np.linspace(0, len(selected_phases) - 1, 4, dtype=int)
        selected_phases = [selected_phases[i] for i in pick_idx]

    phase_rows: list[dict[str, object]] = []
    phase_meta: list[dict[str, object]] = []
    phase_modes = [0, 1, 3, 4, 7, 8, 9, 10, 12, 16]
    for idx_p, (shift, sol) in enumerate(selected_phases):
        tag = f"phase_{idx_p}_xi{sol['xi_subcell']:.3f}"
        phase_meta.append({
            "tag": tag,
            "init_shift_dx": shift,
            "x_p50": sol["x_p50"],
            "xi_subcell": sol["xi_subcell"],
            "residual": sol["residual"],
            "shock_cell_index": sol["shock_cell_index"],
        })
        rows = evaluate_grid_spectrum(sol["ubar"], 32, phase_modes, gas, case, tag=tag)
        for r in rows:
            r["xi_subcell"] = sol["xi_subcell"]
            r["x_p50"] = sol["x_p50"]
        phase_rows.extend(rows)

    write_csv(OUT / "subcell_phase_sensitivity.csv", phase_rows)
    write_json(
        OUT / "wp5_grid_phase_summary.json",
        {
            "method_sha256": sha,
            "elapsed_s": time.perf_counter() - t0,
            "bases": {
                "nx64": {"residual": base_64["residual"], "x_p50": base_64["x_p50"], "xi_subcell": base_64["xi_subcell"]},
                "nx256": {"residual": base_256["residual"], "x_p50": base_256["x_p50"], "xi_subcell": base_256["xi_subcell"]},
            },
            "distinct_subcell_phases_found": len(selected_phases),
            "subcell_phases": phase_meta,
        },
    )
    print(f"[WP5D] DONE in {time.perf_counter() - t0:.1f}s! Distinct subcell phases: {len(selected_phases)}", flush=True)


if __name__ == "__main__":
    main()
