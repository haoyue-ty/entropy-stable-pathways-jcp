"""WP5A/B/C: Non-normality, eigenvalue condition numbers, pseudospectra, and finite-time growth.

Operates about the exact frozen zero-residual 1-D Mach-6 discrete shock state
(128 x 32 first-order FV, cross_mode_ec_unified_v1, q_aa=3.96).
Leaves all frozen evidence directories untouched and writes outputs to:
    experiments/jcp_revision_v2/wp5_fourier_dynamics/
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eig, expm, schur, solve_triangular, svd

from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.core.boundary import Boundary, BoundarySet
from solver.core.entropy_hessian import block_diagonal_entropy_hessian
from solver.core.euler import IdealGas, conservative_to_primitive, pressure, primitive_to_conservative
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "outputs"
FROZEN_BASE = ROOT / "experiments/linear_perturbation_analysis/base_state/base_state.npz"
FROZEN_METHOD = ROOT / "solver/fluxes/cross_mode_ec_unified_v1.py"
EXPECTED_SHA256 = "98776078f19fa4b31826e88e8851222f217210c3c2ae341d68aeb60aad3a27e0"

Q_AA = 3.96
Q_ATS = (0.0, 0.132, 0.264, 0.396)
FD_H = 1.0e-8


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_scaled_primitive_transform(ubar: np.ndarray, gas: IdealGas, case: case8_case.InitialSetup) -> tuple[np.ndarray, np.ndarray]:
    """Return block-diagonal (P_W, P_W^{-1}) mapping conservative delta_U -> scaled primitive delta_q_tilde."""
    nx = ubar.shape[0]
    n = 4 * nx
    c_pre = float(np.sqrt(gas.gamma * case.pre[3] / case.pre[0]))
    scales = np.array([float(case.pre[0]), c_pre, c_pre, float(case.post[3])], dtype=float)
    p_mat = np.zeros((n, n), dtype=float)
    p_inv = np.zeros((n, n), dtype=float)
    gm1 = gas.gamma - 1.0
    for i in range(nx):
        rho, mx, my, _ = ubar[i]
        u = mx / rho
        v = my / rho
        q2 = u * u + v * v
        # dq / dU for primitive q = (rho, u, v, p)
        jac = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [-u / rho, 1.0 / rho, 0.0, 0.0],
            [-v / rho, 0.0, 1.0 / rho, 0.0],
            [0.5 * gm1 * q2, -gm1 * u, -gm1 * v, gm1],
        ], dtype=float)
        scaled = jac / scales[:, None]
        sl = slice(4 * i, 4 * (i + 1))
        p_mat[sl, sl] = scaled
        p_inv[sl, sl] = np.linalg.inv(scaled)
    return p_mat, p_inv


def shock_mask_1d(ubar: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Identical shock-mask rule to frozen experiments/linear_perturbation_analysis."""
    nx = ubar.shape[0]
    grad = np.abs(np.diff(pressure(ubar, gas)))
    active = np.flatnonzero(grad >= 0.05 * grad.max())
    mask = np.zeros(nx, dtype=bool)
    for face in active:
        mask[max(0, face - 1) : min(nx, face + 3)] = True
    return mask


def assemble_fourier_jacobian(
    ubar: np.ndarray,
    ny: int,
    mode_l: int,
    q_at: float,
    gas: IdealGas,
    pre_prim: np.ndarray,
    *,
    xlim: tuple[float, float] = (0.0, 1.0),
    ylim: tuple[float, float] = (0.0, 1.0),
    h_step: float = FD_H,
) -> np.ndarray:
    """Assemble exact Fourier block J_l(q_at) via 3-color central differences of production RHS."""
    nx = ubar.shape[0]
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=xlim, ylim=ylim)
    bc = BoundarySet(Boundary("inflow", pre_prim), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    base_2d = np.broadcast_to(ubar[None, :, :], (ny, nx, 4)).copy()
    scales = np.maximum(np.max(np.abs(ubar), axis=0), 1.0)
    angle = 2.0 * np.pi * mode_l * np.arange(ny) / ny
    phase_conj = np.exp(-1j * angle)

    def _rhs(state_in: np.ndarray) -> np.ndarray:
        return finite_volume_rhs(
            state_in,
            mesh,
            bc,
            lambda l, r, n, g: cross_mode_ec_unified_flux(l, r, n, g, q_aa=Q_AA, q_at=q_at),
            gas,
        )

    mat = np.zeros((4 * nx, 4 * nx), dtype=np.complex128)
    factor = 1.0 if mode_l in (0, ny // 2) else 2.0
    carriers = ("cos",) if mode_l in (0, ny // 2) else ("cos", "sin")
    for comp in range(4):
        for color in range(3):
            prof = np.zeros((nx, 4))
            idx = np.arange(color, nx, 3)
            prof[idx, comp] = scales[comp]
            accum = None
            for carrier in carriers:
                wave = np.cos(angle) if carrier == "cos" else np.sin(angle)
                delta = h_step * wave[:, None, None] * prof[None, :, :]
                diff = (_rhs(base_2d + delta) - _rhs(base_2d - delta)) / (2.0 * h_step)
                proj = np.mean(diff * phase_conj[:, None, None], axis=0) / scales[comp]
                col = (factor if carrier == "cos" else 2.0j) * proj
                accum = col if accum is None else 0.5 * (accum + col)
            assert accum is not None
            for src in idx:
                lo, hi = max(0, src - 1), min(nx, src + 2)
                mat[4 * lo : 4 * hi, 4 * src + comp] = accum[lo:hi].reshape(-1)
    return mat


def compute_pseudospectrum(
    j_tilde: np.ndarray,
    re_grid: np.ndarray,
    im_grid: np.ndarray,
    *,
    n_iter: int = 8,
) -> np.ndarray:
    """Compute sigma_min(z I - J_tilde) via Schur reduction + triangular inverse iteration (Trefethen, 1999)."""
    t_mat, _ = schur(j_tilde, output="complex")
    n = t_mat.shape[0]
    ident = np.eye(n, dtype=np.complex128)
    rng = np.random.default_rng(2026)
    v0 = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    v0 /= np.linalg.norm(v0)
    smin = np.empty((im_grid.size, re_grid.size), dtype=float)
    for j, yi in enumerate(im_grid):
        for i, xr in enumerate(re_grid):
            z = xr + 1j * yi
            u_tri = z * ident - t_mat
            v = v0.copy()
            sigma_inv = 0.0
            for _ in range(n_iter):
                w = solve_triangular(u_tri, v, lower=False, check_finite=False)
                v = solve_triangular(u_tri, w, lower=False, trans="C", check_finite=False)
                nrm = float(np.linalg.norm(v))
                if not np.isfinite(nrm) or nrm == 0.0:
                    sigma_inv = np.inf
                    break
                sigma_inv = float(np.sqrt(nrm))
                v /= nrm
            smin[j, i] = 0.0 if not np.isfinite(sigma_inv) or sigma_inv <= 0.0 else 1.0 / sigma_inv
    # Spot-check against full SVD on the center grid point to certify inverse-iteration accuracy.
    ci, cj = re_grid.size // 2, im_grid.size // 2
    z_chk = re_grid[ci] + 1j * im_grid[cj]
    exact_chk = float(svd(z_chk * ident - t_mat, compute_uv=False, check_finite=False)[-1])
    rel_chk = abs(smin[cj, ci] - exact_chk) / max(exact_chk, 1.0e-12)
    if rel_chk > 1.0e-3:
        raise RuntimeError(f"Pseudospectrum inverse-iteration check failed: rel_err={rel_chk}")
    return smin


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(FROZEN_METHOD.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"Frozen method hash mismatch: {sha}")

    gas = IdealGas(1.4)
    case = case8_case.initial_setup(gas=gas)
    ubar = np.load(FROZEN_BASE)["Ubar"]  # (128, 4)
    nx, ny = ubar.shape[0], 32
    modes = list(range(ny // 2 + 1))  # 0..16
    mask = shock_mask_1d(ubar, gas)

    h_mat, h_half, h_inv_half = block_diagonal_entropy_hessian(ubar, gas)
    p_w, p_w_inv = build_scaled_primitive_transform(ubar, gas, case)

    # 1. Assemble J_l(0) for all l=0..16 and M once; verify exact affine identity J_l(0.396) == J_l(0) + 0.396 M.
    print("[WP5] Assembling J_l(0) for l=0..16 and certifying Theorem 6.1 affine operator M...", flush=True)
    j0_blocks: dict[int, np.ndarray] = {}
    for l in modes:
        j0_blocks[l] = assemble_fourier_jacobian(ubar, ny, l, 0.0, gas, case.pre)
    j_ref_0396 = assemble_fourier_jacobian(ubar, ny, 4, 0.396, gas, case.pre)
    m_op = (j_ref_0396 - j0_blocks[4]) / 0.396

    # Direct check of affine + l-independence across representative modes l in {1, 8, 12, 16}.
    affine_errors = {}
    for l in (1, 8, 12, 16):
        j_dir = assemble_fourier_jacobian(ubar, ny, l, 0.396, gas, case.pre)
        j_aff = j0_blocks[l] + 0.396 * m_op
        affine_errors[str(l)] = float(np.linalg.norm(j_dir - j_aff, "fro") / np.linalg.norm(j_dir, "fro"))
    print(f"[WP5] Affine / l-independence errors: {affine_errors}", flush=True)
    if max(affine_errors.values()) > 1.0e-10:
        raise RuntimeError(f"Theorem 6.1 affine audit failed: {affine_errors}")

    # Certify Theorem 6.1 kinetic-energy negative-semidefiniteness of M_22.
    rho = ubar[:, 0]
    m_vv = m_op[2::4, 2::4].real
    w_ke_m = (1.0 / rho)[:, None] * m_vv
    w_ke_skew = float(np.linalg.norm(w_ke_m - w_ke_m.T) / np.linalg.norm(w_ke_m))
    w_ke_eigs = np.linalg.eigvalsh(0.5 * (w_ke_m + w_ke_m.T))
    hm_int = (h_mat @ m_op)[4 : 4 * (nx - 1), 4 : 4 * (nx - 1)]
    hm_skew = float(np.linalg.norm(hm_int - hm_int.conj().T) / np.linalg.norm(hm_int))

    # 2. Full eigenvalue condition numbers, Henrici non-normality, numerical abscissae, & sensitivity audit.
    cond_path = OUT / "condition_and_nonnormality.csv"
    sens_path = OUT / "sensitivity_audit.csv"
    if cond_path.is_file() and sens_path.is_file():
        print("[WP5] Reusing completed condition_and_nonnormality.csv and sensitivity_audit.csv.", flush=True)
        with cond_path.open("r", encoding="utf-8", newline="") as f:
            cond_rows = list(csv.DictReader(f))
        with sens_path.open("r", encoding="utf-8", newline="") as f:
            sens_rows = list(csv.DictReader(f))
        for r in cond_rows:
            for k in r:
                r[k] = int(r[k]) if k == "l" else float(r[k])
        for r in sens_rows:
            for k in r:
                if k == "l":
                    r[k] = int(r[k])
                elif k == "sign_reversed_vs_ke":
                    r[k] = r[k] == "True"
                else:
                    r[k] = float(r[k])
        lookup_alpha = {(int(r["l"]), float(r["q_at"])): float(r["alpha"]) for r in cond_rows}
    else:
        print("[WP5] Computing eigenvalue condition numbers, non-normality, and sensitivity decomposition...", flush=True)
        cond_rows = []
        sens_rows = []

        for l in modes:
            alpha_q0 = None
            for q_at in Q_ATS:
                j_l = j0_blocks[l] + q_at * m_op
                j_prim = p_w @ j_l @ p_w_inv
                j_h = h_half @ j_l @ h_inv_half

                vals, lvec, rvec = eig(j_l, left=True, right=True, check_finite=False)
                order = np.argsort(vals.real)[::-1]
                vals, lvec, rvec = vals[order], lvec[:, order], rvec[:, order]
                lam0 = vals[0]
                alpha = float(lam0.real)
                if q_at == 0.0:
                    alpha_q0 = alpha
                assert alpha_q0 is not None

                l0, r0 = lvec[:, 0], rvec[:, 0]
                denom_lr = abs(complex(np.vdot(l0, r0)))
                kappa_cons = float(np.linalg.norm(l0) * np.linalg.norm(r0) / denom_lr)

                r0_prim = p_w @ r0
                l0_prim = p_w_inv.T @ l0
                kappa_prim = float(np.linalg.norm(l0_prim) * np.linalg.norm(r0_prim) / abs(complex(np.vdot(l0_prim, r0_prim))))

                r0_h = h_half @ r0
                l0_h = h_inv_half @ l0
                kappa_h = float(np.linalg.norm(l0_h) * np.linalg.norm(r0_h) / abs(complex(np.vdot(l0_h, r0_h))))

                r_prim_all = p_w @ rvec
                r_prim_all /= np.linalg.norm(r_prim_all, axis=0, keepdims=True)
                s_r = svd(r_prim_all, compute_uv=False, check_finite=False)
                kappa_r_prim = float(s_r[0] / max(s_r[-1], 1.0e-300))

                eig_norm2 = float(np.sum(np.abs(vals) ** 2))
                fro_prim = float(np.linalg.norm(j_prim, "fro"))
                henrici_prim = float(np.sqrt(max(fro_prim * fro_prim - eig_norm2, 0.0)))
                fro_h = float(np.linalg.norm(j_h, "fro"))
                henrici_h = float(np.sqrt(max(fro_h * fro_h - eig_norm2, 0.0)))

                omega_prim = float(np.linalg.eigvalsh(0.5 * (j_prim + j_prim.conj().T))[-1])
                omega_h = float(np.linalg.eigvalsh(0.5 * (j_h + j_h.conj().T))[-1])

                r0_p_grid = r0_prim.reshape(nx, 4)
                e_tot = float(np.sum(np.abs(r0_p_grid) ** 2))
                shock_loc = float(np.sum(np.abs(r0_p_grid[mask]) ** 2) / e_tot)
                v_frac = float(np.sum(np.abs(r0_p_grid[:, 2]) ** 2) / e_tot)

                cond_rows.append({
                    "l": l,
                    "kappa": float(2.0 * np.pi * l),
                    "kappa_dy": float(2.0 * np.pi * l / ny),
                    "q_at": q_at,
                    "alpha": alpha,
                    "delta_alpha": alpha - alpha_q0,
                    "leading_imag": float(lam0.imag),
                    "kappa_bf_cons": kappa_cons,
                    "kappa_bf_prim": kappa_prim,
                    "kappa_bf_H": kappa_h,
                    "kappa_R_prim": kappa_r_prim,
                    "henrici_prim": henrici_prim,
                    "henrici_rel_prim": henrici_prim / fro_prim,
                    "henrici_H": henrici_h,
                    "henrici_rel_H": henrici_h / fro_h,
                    "omega_prim": omega_prim,
                    "omega_H": omega_h,
                    "shock_loc": shock_loc,
                    "v_frac": v_frac,
                })

                if q_at == 0.0:
                    lr = complex(np.vdot(l0, r0))
                    l_m_r = complex(np.vdot(l0, m_op @ r0))
                    dalpha_dq_exact = float((l_m_r / lr).real)

                    r0_v = r0[2::4]
                    ke_num = float(np.real(np.vdot(r0_v, w_ke_m @ r0_v)))
                    ke_den = float(np.real(np.vdot(r0_v, (1.0 / rho) * r0_v)))
                    prim_den = float(np.vdot(r0_prim, r0_prim).real)
                    rayleigh_ke_v = ke_num / max(ke_den, 1.0e-300) if ke_den > 1.0e-30 else 0.0
                    m_prim = p_w @ m_op @ p_w_inv
                    rayleigh_m_prim = float(np.real(np.vdot(r0_prim, m_prim @ r0_prim)) / prim_den)

                    sens_rows.append({
                        "l": l,
                        "alpha_q0": alpha,
                        "dalpha_dq_exact": dalpha_dq_exact,
                        "rayleigh_ke_v": rayleigh_ke_v,
                        "rayleigh_m_prim": rayleigh_m_prim,
                        "kappa_bf_prim": kappa_prim,
                        "kappa_bf_H": kappa_h,
                        "v_frac_r0": v_frac,
                        "v_frac_l0": float(np.sum(np.abs(l0_prim.reshape(nx, 4)[:, 2]) ** 2) / np.sum(np.abs(l0_prim) ** 2)),
                        "shock_loc_r0": shock_loc,
                        "shock_loc_l0": float(np.sum(np.abs(l0_prim.reshape(nx, 4)[mask]) ** 2) / np.sum(np.abs(l0_prim) ** 2)),
                        "sign_reversed_vs_ke": bool(dalpha_dq_exact > 1.0e-8 and rayleigh_ke_v < -1.0e-8),
                    })

        lookup_alpha = {(int(r["l"]), float(r["q_at"])): float(r["alpha"]) for r in cond_rows}
        for row in sens_rows:
            l = int(row["l"])
            row["fd_slope_0132"] = (lookup_alpha[(l, 0.132)] - lookup_alpha[(l, 0.0)]) / 0.132
            row["fd_slope_0396"] = (lookup_alpha[(l, 0.396)] - lookup_alpha[(l, 0.0)]) / 0.396
            row["delta_alpha_0396"] = lookup_alpha[(l, 0.396)] - lookup_alpha[(l, 0.0)]

        write_csv(cond_path, cond_rows)
        write_csv(sens_path, sens_rows)

    # 3. Finite-time perturbation growth G_l(t; q_at) and Case-8 shock-localized perturbation link!
    print("[WP5] Computing finite-time perturbation growth G_l(t) and Case-8 linear propagation...", flush=True)
    dt_fine = 0.008
    n_steps_t = 40  # t in [0, 0.32], with index 10 == exact Case-8 horizon T = 0.08!
    t_grid = np.arange(n_steps_t + 1) * dt_fine
    idx_case8 = 10  # t = 0.08
    assert abs(t_grid[idx_case8] - 0.08) < 1.0e-12
    full_curve_modes = {1, 4, 8, 12, 16}

    # Build canonical shock-localized transverse velocity seed (matching Case-8 envelope in x!).
    x_centers = (np.arange(nx) + 0.5) / nx
    signed_dist = x_centers - 0.5
    downstream_w = 0.5 * (1.0 + np.tanh(signed_dist / (1.0 / nx)))
    v_env = downstream_w * np.exp(-((signed_dist / 0.04) ** 2))
    # Conservative perturbation for pure tangential velocity seed: delta(rho*v) = rho_bar * v_env.
    u_seed_v = np.zeros((nx, 4), dtype=np.complex128)
    u_seed_v[:, 2] = ubar[:, 0] * v_env
    u_seed_v_vec = u_seed_v.reshape(-1)
    u_seed_prim_init = p_w @ u_seed_v_vec
    u_seed_prim_init /= np.linalg.norm(u_seed_prim_init)
    u_seed_h_init = h_half @ u_seed_v_vec
    u_seed_h_init /= np.linalg.norm(u_seed_h_init)

    # Also construct exact Case-8 initial state Fourier mode l=4 perturbation (corrugation + v-seed)!
    case8_delta_2d = case.state - np.broadcast_to(ubar[None, :, :], (ny, nx, 4))
    case8_hat_l4 = np.mean(
        case8_delta_2d * np.exp(-1j * 2.0 * np.pi * 4 * np.arange(ny) / ny)[:, None, None], axis=0
    ).reshape(-1)
    c8_l4_prim0 = p_w @ case8_hat_l4
    c8_l4_prim0 /= np.linalg.norm(c8_l4_prim0)

    # Also construct a shock-corrugation perturbation profile dUbar/dx (pure front displacement!).
    dubar_dx = np.gradient(ubar, 1.0 / nx, axis=0).reshape(-1).astype(np.complex128)
    corr_prim0 = p_w @ dubar_dx
    corr_prim0 /= np.linalg.norm(corr_prim0)

    growth_modes = list(range(1, ny // 2 + 1))  # all transverse modes l = 1..16
    g_prim = np.zeros((2, len(growth_modes), t_grid.size), dtype=float)
    g_h = np.zeros((2, len(growth_modes), t_grid.size), dtype=float)
    seed_v_prim_traj = np.zeros((2, len(growth_modes), t_grid.size), dtype=float)
    seed_v_h_traj = np.zeros((2, len(growth_modes), t_grid.size), dtype=float)
    corr_prim_traj = np.zeros((2, len(growth_modes), t_grid.size), dtype=float)
    opt_v_init_profiles = {}
    opt_u_resp_profiles = {}
    ft_summary_rows: list[dict[str, object]] = []

    q_pair = (0.0, 0.396)
    for mi, l in enumerate(growth_modes):
        for qi, q_at in enumerate(q_pair):
            j_l = j0_blocks[l] + q_at * m_op
            j_prim = p_w @ j_l @ p_w_inv
            j_h = h_half @ j_l @ h_inv_half

            step_prim = expm(dt_fine * j_prim)
            step_h = expm(dt_fine * j_h)
            phi_prim = np.eye(4 * nx, dtype=np.complex128)
            phi_h = np.eye(4 * nx, dtype=np.complex128)

            v_vec_p = u_seed_prim_init.copy()
            v_vec_h = u_seed_h_init.copy()
            c_vec_p = corr_prim0.copy()

            g_prim[qi, mi, 0] = 1.0
            g_h[qi, mi, 0] = 1.0
            seed_v_prim_traj[qi, mi, 0] = 1.0
            seed_v_h_traj[qi, mi, 0] = 1.0
            corr_prim_traj[qi, mi, 0] = 1.0

            opt_loc_in = opt_v_in = opt_loc_out = opt_v_out = 0.0
            for ti in range(1, t_grid.size):
                phi_prim = step_prim @ phi_prim
                phi_h = step_h @ phi_h
                v_vec_p = step_prim @ v_vec_p
                v_vec_h = step_h @ v_vec_h
                c_vec_p = step_prim @ c_vec_p

                seed_v_prim_traj[qi, mi, ti] = float(np.linalg.norm(v_vec_p))
                seed_v_h_traj[qi, mi, ti] = float(np.linalg.norm(v_vec_h))
                corr_prim_traj[qi, mi, ti] = float(np.linalg.norm(c_vec_p))

                if ti == idx_case8 and l in full_curve_modes:
                    u_svd, s_p, vh_svd = svd(phi_prim, full_matrices=False, check_finite=False)
                    g_prim[qi, mi, ti] = float(s_p[0])
                    s_h_vals = svd(phi_h, compute_uv=False, check_finite=False)
                    g_h[qi, mi, ti] = float(s_h_vals[0])
                    v1 = vh_svd[0].conj().reshape(nx, 4)
                    u1 = u_svd[:, 0].reshape(nx, 4)
                    opt_loc_in = float(np.sum(np.abs(v1[mask]) ** 2) / np.sum(np.abs(v1) ** 2))
                    opt_v_in = float(np.sum(np.abs(v1[:, 2]) ** 2) / np.sum(np.abs(v1) ** 2))
                    opt_loc_out = float(np.sum(np.abs(u1[mask]) ** 2) / np.sum(np.abs(u1) ** 2))
                    opt_v_out = float(np.sum(np.abs(u1[:, 2]) ** 2) / np.sum(np.abs(u1) ** 2))
                    opt_v_init_profiles[f"l{l}_q{qi}"] = np.sqrt(np.sum(np.abs(v1) ** 2, axis=1))
                    opt_u_resp_profiles[f"l{l}_q{qi}"] = np.sqrt(np.sum(np.abs(u1) ** 2, axis=1))
                elif l in full_curve_modes or ti == idx_case8 or ti == n_steps_t:
                    g_prim[qi, mi, ti] = float(svd(phi_prim, compute_uv=False, check_finite=False)[0])
                    g_h[qi, mi, ti] = float(svd(phi_h, compute_uv=False, check_finite=False)[0])
                else:
                    g_prim[qi, mi, ti] = np.nan
                    g_h[qi, mi, ti] = np.nan

            alpha = lookup_alpha[(l, q_at)]
            asymp_008 = float(np.exp(alpha * 0.08))
            ft_summary_rows.append({
                "l": l,
                "q_at": q_at,
                "alpha": alpha,
                "exp_alpha_008": asymp_008,
                "G_prim_008": float(g_prim[qi, mi, idx_case8]),
                "G_H_008": float(g_h[qi, mi, idx_case8]),
                "nonnormal_boost_prim_008": float(g_prim[qi, mi, idx_case8] / asymp_008),
                "nonnormal_boost_H_008": float(g_h[qi, mi, idx_case8] / asymp_008),
                "G_prim_max_032": float(np.nanmax(g_prim[qi, mi])),
                "G_H_max_032": float(np.nanmax(g_h[qi, mi])),
                "seed_v_prim_008": float(seed_v_prim_traj[qi, mi, idx_case8]),
                "seed_v_H_008": float(seed_v_h_traj[qi, mi, idx_case8]),
                "corr_prim_008": float(corr_prim_traj[qi, mi, idx_case8]),
                "opt_init_shock_loc": opt_loc_in,
                "opt_init_v_frac": opt_v_in,
                "opt_resp_shock_loc": opt_loc_out,
                "opt_resp_v_frac": opt_v_out,
            })

    # Compute q_at=0.396 / q_at=0 finite-time amplification ratios per mode l=1..16.
    ft_ratio_rows: list[dict[str, object]] = []
    for mi, l in enumerate(growth_modes):
        ft_ratio_rows.append({
            "l": l,
            "delta_alpha_0396": lookup_alpha[(l, 0.396)] - lookup_alpha[(l, 0.0)],
            "G_prim_008_ratio": float(g_prim[1, mi, idx_case8] / g_prim[0, mi, idx_case8]),
            "G_H_008_ratio": float(g_h[1, mi, idx_case8] / g_h[0, mi, idx_case8]),
            "seed_v_prim_008_ratio": float(seed_v_prim_traj[1, mi, idx_case8] / seed_v_prim_traj[0, mi, idx_case8]),
            "seed_v_H_008_ratio": float(seed_v_h_traj[1, mi, idx_case8] / seed_v_h_traj[0, mi, idx_case8]),
            "corr_prim_008_ratio": float(corr_prim_traj[1, mi, idx_case8] / corr_prim_traj[0, mi, idx_case8]),
            "G_prim_008_q0": float(g_prim[0, mi, idx_case8]),
            "G_prim_008_qD": float(g_prim[1, mi, idx_case8]),
            "seed_v_prim_008_q0": float(seed_v_prim_traj[0, mi, idx_case8]),
            "seed_v_prim_008_qD": float(seed_v_prim_traj[1, mi, idx_case8]),
        })

    # Exact Case-8 l=4 actual initial perturbation linear trajectory
    c8_l4_traj = np.zeros((2, t_grid.size), dtype=float)
    for qi, q_at in enumerate(q_pair):
        j_prim = p_w @ (j0_blocks[4] + q_at * m_op) @ p_w_inv
        step_p = expm(dt_fine * j_prim)
        v = c8_l4_prim0.copy()
        c8_l4_traj[qi, 0] = 1.0
        for ti in range(1, t_grid.size):
            v = step_p @ v
            c8_l4_traj[qi, ti] = float(np.linalg.norm(v))

    write_csv(OUT / "finite_time_summary.csv", ft_summary_rows)
    write_csv(OUT / "finite_time_ratios.csv", ft_ratio_rows)
    np.savez_compressed(
        OUT / "finite_time_growth.npz",
        t_grid=t_grid,
        modes=np.array(growth_modes),
        q_at=np.array(q_pair),
        G_prim=g_prim,
        G_H=g_h,
        seed_v_prim=seed_v_prim_traj,
        seed_v_H=seed_v_h_traj,
        corr_prim=corr_prim_traj,
        case8_l4_prim=c8_l4_traj,
        x_centers=x_centers,
        shock_mask=mask,
        **opt_v_init_profiles,
        **{f"resp_{k}": v for k, v in opt_u_resp_profiles.items()},
    )

    # 4. Pseudospectra for representative modes l in {4, 8, 12} (q_at=0 vs q_at=0.396).
    print("[WP5] Computing epsilon-pseudospectra (31x31 grid via Schur inverse iteration) for l=4, 8, 12...", flush=True)
    ps_payload: dict[str, np.ndarray] = {}
    ps_specs = {
        4: (np.linspace(-25.0, 5.0, 31), np.linspace(-25.0, 25.0, 31)),
        8: (np.linspace(-25.0, 5.0, 31), np.linspace(-25.0, 25.0, 31)),
        12: (np.linspace(-10.0, 22.0, 31), np.linspace(-25.0, 25.0, 31)),
    }
    for l, (re_g, im_g) in ps_specs.items():
        ps_payload[f"l{l}_re"] = re_g
        ps_payload[f"l{l}_im"] = im_g
        for qi, q_at in enumerate(q_pair):
            j_prim = p_w @ (j0_blocks[l] + q_at * m_op) @ p_w_inv
            ps_payload[f"l{l}_q{qi}_smin"] = compute_pseudospectrum(j_prim, re_g, im_g)
            vals = np.linalg.eigvals(j_prim)
            ps_payload[f"l{l}_q{qi}_eigs"] = vals
    np.savez_compressed(OUT / "pseudospectra.npz", **ps_payload)

    summary = {
        "method_sha256": sha,
        "elapsed_s": time.perf_counter() - t0,
        "theorem_6_1_audit": {
            "affine_l_independence_errors": affine_errors,
            "W_KE_M22_skew_ratio": w_ke_skew,
            "W_KE_M22_min_eig": float(w_ke_eigs[0]),
            "W_KE_M22_max_eig": float(w_ke_eigs[-1]),
            "H_M_interior_skew_ratio": hm_skew,
        },
        "key_findings": {
            "max_kappa_bf_prim_q0": max(float(r["kappa_bf_prim"]) for r in cond_rows if r["q_at"] == 0.0),
            "max_kappa_bf_H_q0": max(float(r["kappa_bf_H"]) for r in cond_rows if r["q_at"] == 0.0),
            "modes_with_sign_reversal": [int(r["l"]) for r in sens_rows if r["sign_reversed_vs_ke"]],
            "l8_summary": next(r for r in ft_ratio_rows if r["l"] == 8),
            "l4_summary": next(r for r in ft_ratio_rows if r["l"] == 4),
            "l12_summary": next(r for r in ft_ratio_rows if r["l"] == 12),
            "l16_summary": next(r for r in ft_ratio_rows if r["l"] == 16),
            "case8_l4_linear_ratio_008": float(c8_l4_traj[1, idx_case8] / c8_l4_traj[0, idx_case8]),
        },
    }
    write_json(OUT / "wp5_nonnormal_summary.json", summary)
    print(f"[WP5] DONE in {summary['elapsed_s']:.1f}s!", flush=True)
    print(json.dumps(summary["key_findings"], indent=2), flush=True)


if __name__ == "__main__":
    main()
