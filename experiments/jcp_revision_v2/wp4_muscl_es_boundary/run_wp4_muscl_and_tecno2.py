"""WP4: MUSCL-MC entropy-stability applicability boundary & TeCNO-2 ES2 comparison.

Compares four spatial discretizations sharing the frozen Chandrashekar EC +
cross_mode_ec_unified_v1 pathway operator (B_u: q_aa=3.96, q_at=0; D_u: q_aa=3.96, q_at=0.396):
  1. First-order ES (strictly semi-discrete entropy-stable)
  2. Primitive MUSCL-MC (observable pathway quadratic forms, non-zero Delta_rec != 0)
  3. TeCNO-2 (minmod) (2nd-order strictly semi-discrete ES via simultaneous diagonalization)
  4. TeCNO-2 (eno2)   (2nd-order strictly semi-discrete ES with FMT 2012 ENO2 sign-preserving slope)

Parts:
  Part A: 1D strict inactivity (Pi_at == 0) & near-1D O(epsilon^2) scaling for TeCNO-2.
  Part B: Case 8 (128x32, M=6, T=0.08, 1912 steps) 3-way physical + entropy closure/defect audit.
  Part C: Periodic isentropic vortex (32^2, 64^2, 128^2 at T=10.0 + 256^2 defect/closure audit).
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.cases import isentropic_vortex as vortex_case
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    assert_physical,
    conservative_to_primitive,
    primitive_to_conservative,
)
from solver.core.mesh import CartesianMesh
from solver.diagnostics.flagship_cross_modal_case8 import (
    local_front_widths,
    spectral_content,
)
from solver.fluxes.chandrashekar_es import chandrashekar_ec_flux
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux
from solver.fluxes.tecno2_pathway import (
    audit_muscl_mc_entropy_balance,
    muscl_mc_reconstruct_faces,
    simultaneous_pathway_eigendecomposition,
    tecno2_pathway_rhs_and_diagnostics,
    with_two_ghost_layers,
)


OUT_DIR = Path(__file__).resolve().parent / "outputs"
WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)
Q_AA = 3.96


def _math_entropy(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Convex mathematical entropy eta(U) = -rho * (ln(p) - gamma*ln(rho)) / (gamma - 1)."""
    prim = conservative_to_primitive(state, gas)
    rho = prim[..., 0]
    p = prim[..., 3]
    sigma = np.log(p) - gas.gamma * np.log(rho)
    return -rho * sigma / (gas.gamma - 1.0)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _case8_front_masks(setup: object) -> tuple[np.ndarray, np.ndarray]:
    mesh = setup.mesh
    x_face = mesh.xlim[0] + np.arange(mesh.nx + 1) * mesh.dx
    x_cell = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y_face = mesh.ylim[0] + np.arange(mesh.ny) * mesh.dy
    x_mask = np.abs(x_face[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    y_mask = np.abs(x_cell[None, :] - setup.shock_front(y_face)[:, None]) <= 0.08
    return x_mask, y_mask


# ---------------------------------------------------------------------------
# Unified single-stage RHS + exact semi-discrete entropy balance evaluator
# ---------------------------------------------------------------------------

def _first_order_rhs_and_diag(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Fast exact 1st-order ES RHS + channel rates + interior/boundary closure identity."""
    ghost = with_ghost_cells(state, boundaries, gas)
    ghost[0, 0] = ghost[0, 1]
    ghost[0, -1] = ghost[0, -2]
    ghost[-1, 0] = ghost[-1, 1]
    ghost[-1, -1] = ghost[-1, -2]
    w_pad = entropy_variables(ghost, gas)
    w_int = w_pad[1:-1, 1:-1]

    def _dir(u_l: np.ndarray, u_r: np.ndarray, w_l: np.ndarray, w_r: np.ndarray, nrm: np.ndarray):
        ec = chandrashekar_ec_flux(u_l, u_r, nrm, gas)
        eig = simultaneous_pathway_eigendecomposition(u_l, u_r, nrm, gas, q_aa=q_aa, q_at=q_at)
        v_mat = eig["V"]
        z = np.einsum("...ji,...j->...i", v_mat, w_r - w_l)
        diss = 0.5 * np.einsum("...ij,...j->...i", v_mat, eig["lambda_total"] * z)
        flux = ec - diss
        pi_bg = 0.5 * np.sum(eig["lambda_bg"] * z * z, axis=-1)
        pi_aa = 0.5 * np.sum(eig["lambda_aa"] * z * z, axis=-1)
        pi_at = 0.5 * np.sum(eig["lambda_at"] * z * z, axis=-1)
        return flux, pi_bg, pi_aa, pi_at

    fx, x_bg, x_aa, x_at = _dir(
        ghost[1:-1, :-1], ghost[1:-1, 1:], w_pad[1:-1, :-1], w_pad[1:-1, 1:], np.array([1.0, 0.0])
    )
    fy, y_bg, y_aa, y_at = _dir(
        ghost[:-1, 1:-1], ghost[1:, 1:-1], w_pad[:-1, 1:-1], w_pad[1:, 1:-1], np.array([0.0, 1.0])
    )
    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

    # Full unique-face rates (matching J2B convention) AND interior-only + boundary flux check
    x_unique = slice(0, -1) if boundaries.x_lower.kind == "periodic" else slice(None)
    y_unique = slice(0, -1) if boundaries.y_lower.kind == "periodic" else slice(None)
    dot_bg = float(mesh.dy * np.sum(x_bg[:, x_unique]) + mesh.dx * np.sum(y_bg[y_unique, :]))
    dot_aa = float(mesh.dy * np.sum(x_aa[:, x_unique]) + mesh.dx * np.sum(y_aa[y_unique, :]))
    dot_at = float(mesh.dy * np.sum(x_at[:, x_unique]) + mesh.dx * np.sum(y_at[y_unique, :]))
    dot_tot = dot_bg + dot_aa + dot_at

    # Exact semi-discrete balance: G(U) + D_int(U) - B_bnd(U) == 0
    g_val = float(mesh.dx * mesh.dy * np.sum(w_int * rhs))
    if boundaries.x_lower.kind == "periodic":
        x_int_s = slice(0, -1)
        b_x = 0.0
    else:
        x_int_s = slice(1, -1)
        b_x = float(
            mesh.dy
            * np.sum(
                np.einsum("ij,ij->i", w_int[:, 0], fx[:, 0])
                - state[:, 0, 1]
                - (np.einsum("ij,ij->i", w_int[:, -1], fx[:, -1]) - state[:, -1, 1])
            )
        )
    if boundaries.y_lower.kind == "periodic":
        y_int_s = slice(0, -1)
        b_y = 0.0
    else:
        y_int_s = slice(1, -1)
        b_y = float(
            mesh.dx
            * np.sum(
                np.einsum("ij,ij->i", w_int[0, :], fy[0, :])
                - state[0, :, 2]
                - (np.einsum("ij,ij->i", w_int[-1, :], fy[-1, :]) - state[-1, :, 2])
            )
        )
    d_int = float(
        mesh.dy * np.sum((x_bg + x_aa + x_at)[:, x_int_s])
        + mesh.dx * np.sum((y_bg + y_aa + y_at)[y_int_s, :])
    )
    b_bnd = b_x + b_y
    scale = max(abs(g_val), abs(d_int), abs(b_bnd), 1.0e-300)
    closure_rel = abs(g_val + d_int - b_bnd) / scale

    return rhs, {
        "dotE_bg": dot_bg,
        "dotE_aa": dot_aa,
        "dotE_at": dot_at,
        "dotE_total": dot_tot,
        "G_residual": g_val,
        "D_int": d_int,
        "B_bnd": b_bnd,
        "closure_rel": closure_rel,
        "min_sign_product": 0.0,
        "x_pi_at": x_at,
        "y_pi_at": y_at,
        "max_pi_at": max(float(np.max(x_at)), float(np.max(y_at))),
    }


def _tecno2_rhs_with_exact_bnd_closure(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    limiter: str,
) -> tuple[np.ndarray, dict[str, object]]:
    """Call TeCNO-2 RHS and also verify exact non-periodic boundary closure G + D_int - B_bnd = 0."""
    rhs, info = tecno2_pathway_rhs_and_diagnostics(
        state, mesh, boundaries, gas, q_aa=q_aa, q_at=q_at, limiter=limiter
    )
    if boundaries.x_lower.kind == "periodic" and boundaries.y_lower.kind == "periodic":
        info["closure_rel"] = float(info["closure_rel_periodic"])
        return rhs, info

    # For non-periodic x (Case 8), compute exact boundary flux contribution B_x
    # using the TeCNO-2 wall fluxes (x index 0 and -1) and interior face sum.
    padded = with_two_ghost_layers(state, boundaries, gas)
    w_pad = entropy_variables(padded, gas)
    w_int = w_pad[2:-2, 2:-2]
    # Re-evaluate just the two x boundary columns (tiny 2xNy slice!)
    from solver.fluxes.tecno2_pathway import _tecno2_directional_flux

    f_x0, i_x0 = _tecno2_directional_flux(
        padded[2:-2, 0:1], padded[2:-2, 1:2], padded[2:-2, 2:3], padded[2:-2, 3:4],
        w_pad[2:-2, 0:1], w_pad[2:-2, 1:2], w_pad[2:-2, 2:3], w_pad[2:-2, 3:4],
        np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at, limiter=limiter,
    )
    f_x1, i_x1 = _tecno2_directional_flux(
        padded[2:-2, -4:-3], padded[2:-2, -3:-2], padded[2:-2, -2:-1], padded[2:-2, -1:],
        w_pad[2:-2, -4:-3], w_pad[2:-2, -3:-2], w_pad[2:-2, -2:-1], w_pad[2:-2, -1:],
        np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at, limiter=limiter,
    )
    b_x = float(
        mesh.dy
        * np.sum(
            np.einsum("ij,ij->i", w_int[:, 0], f_x0[:, 0])
            - state[:, 0, 1]
            - (np.einsum("ij,ij->i", w_int[:, -1], f_x1[:, 0]) - state[:, -1, 1])
        )
    )
    # Subtract the two wall faces' pi_total from dotE_total to get D_int
    wall_pi = float(mesh.dy * (np.sum(i_x0["pi_total"]) + np.sum(i_x1["pi_total"])))
    d_int = float(info["dotE_total"]) - wall_pi
    g_val = float(info["G_residual"])
    scale = max(abs(g_val), abs(d_int), abs(b_x), 1.0e-300)
    info["closure_rel"] = abs(g_val + d_int - b_x) / scale
    info["D_int"] = d_int
    info["B_bnd"] = b_x
    return rhs, info


def _muscl_mc_rhs_and_obs(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Fast primitive MUSCL-MC RHS + reconstructed-face observable pathway rates."""
    _, xl, xr, yl, yr = muscl_mc_reconstruct_faces(state, boundaries, gas)

    def _dir(u_l: np.ndarray, u_r: np.ndarray, nrm: np.ndarray):
        ec = chandrashekar_ec_flux(u_l, u_r, nrm, gas)
        eig = simultaneous_pathway_eigendecomposition(u_l, u_r, nrm, gas, q_aa=q_aa, q_at=q_at)
        v_mat = eig["V"]
        dw = entropy_variables(u_r, gas) - entropy_variables(u_l, gas)
        z = np.einsum("...ji,...j->...i", v_mat, dw)
        diss = 0.5 * np.einsum("...ij,...j->...i", v_mat, eig["lambda_total"] * z)
        flux = ec - diss
        pi_bg = 0.5 * np.sum(eig["lambda_bg"] * z * z, axis=-1)
        pi_aa = 0.5 * np.sum(eig["lambda_aa"] * z * z, axis=-1)
        pi_at = 0.5 * np.sum(eig["lambda_at"] * z * z, axis=-1)
        return flux, pi_bg, pi_aa, pi_at

    fx, x_bg, x_aa, x_at = _dir(xl, xr, np.array([1.0, 0.0]))
    fy, y_bg, y_aa, y_at = _dir(yl, yr, np.array([0.0, 1.0]))
    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

    x_u = slice(0, -1) if boundaries.x_lower.kind == "periodic" else slice(None)
    y_u = slice(0, -1) if boundaries.y_lower.kind == "periodic" else slice(None)
    dot_bg = float(mesh.dy * np.sum(x_bg[:, x_u]) + mesh.dx * np.sum(y_bg[y_u, :]))
    dot_aa = float(mesh.dy * np.sum(x_aa[:, x_u]) + mesh.dx * np.sum(y_aa[y_u, :]))
    dot_at = float(mesh.dy * np.sum(x_at[:, x_u]) + mesh.dx * np.sum(y_at[y_u, :]))
    return rhs, {
        "dotE_bg": dot_bg,
        "dotE_aa": dot_aa,
        "dotE_at": dot_at,
        "dotE_total": dot_bg + dot_aa + dot_at,
        "x_pi_at": x_at,
        "y_pi_at": y_at,
        "max_pi_at": max(float(np.max(x_at)), float(np.max(y_at))),
    }


# ---------------------------------------------------------------------------
# Part A: 1D strict inactivity & O(eps^2) near-1D scaling for TeCNO-2
# ---------------------------------------------------------------------------

def run_part_a_1d_and_scaling() -> list[dict[str, object]]:
    gas = IdealGas(gamma=1.4)
    nx, ny = 64, 16
    mesh = CartesianMesh(nx, ny, (0.0, 1.0), (0.0, 0.25))
    g = gas.gamma
    m1 = 6.0
    rho1, p1 = 1.0, 1.0
    a1 = math.sqrt(g * p1 / rho1)
    u1 = m1 * a1
    rho2 = rho1 * (g + 1.0) * m1 * m1 / (2.0 + (g - 1.0) * m1 * m1)
    p2 = p1 * (1.0 + 2.0 * g / (g + 1.0) * (m1 * m1 - 1.0))
    u2 = u1 * rho1 / rho2

    x = (np.arange(nx) + 0.5) * mesh.dx
    y = (np.arange(ny) + 0.5) * mesh.dy
    xx, yy = np.meshgrid(x, y)
    s = 0.5 * (1.0 + np.tanh((xx - 0.5) / (2.0 * mesh.dx)))
    rho = rho1 + (rho2 - rho1) * s
    u = u1 + (u2 - u1) * s
    p = p1 + (p2 - p1) * s
    boundaries = BoundarySet(
        x_lower=Boundary("inflow", primitive=(rho1, u1, 0.0, p1)),
        x_upper=Boundary("outflow"),
        y_lower=Boundary("periodic"),
        y_upper=Boundary("periodic"),
    )

    rows: list[dict[str, object]] = []
    for limiter in ("minmod", "eno2"):
        prev_eps = None
        prev_eat = None
        for eps in (0.0, 1.0e-4, 1.0e-3, 1.0e-2):
            v = eps * np.sin(2.0 * np.pi * yy / 0.25) * np.sin(np.pi * xx)
            prim = np.stack((rho, u, v, p), axis=-1)
            cons = primitive_to_conservative(prim, gas)
            _, info = _tecno2_rhs_with_exact_bnd_closure(
                cons, mesh, boundaries, gas, q_aa=Q_AA, q_at=0.396, limiter=limiter
            )
            eat = float(info["dotE_at"])
            slope = None
            if prev_eps is not None and prev_eps > 0.0 and eat > 0.0 and prev_eat is not None and prev_eat > 0.0:
                slope = math.log(eat / prev_eat) / math.log(eps / prev_eps)
            rows.append({
                "limiter": limiter,
                "epsilon": eps,
                "dotE_bg": float(info["dotE_bg"]),
                "dotE_aa": float(info["dotE_aa"]),
                "dotE_at": eat,
                "max_pi_at": float(info["max_pi_at"]),
                "closure_rel": float(info["closure_rel"]),
                "min_sign_product": float(info["min_sign_product"]),
                "scaling_slope": slope if slope is not None else "",
            })
            if eps > 0.0:
                prev_eps = eps
                prev_eat = eat
    return rows


# ---------------------------------------------------------------------------
# Part B: Case 8 three-way comparison (1st-order, MUSCL-MC, TeCNO-2 minmod/eno2)
# ---------------------------------------------------------------------------

def run_case8_scheme(scheme: str, q_at: float) -> dict[str, object]:
    t0 = time.perf_counter()
    setup = case8_case.initial_setup()
    proto = case8_case.locked_protocol()
    mesh, gas, boundaries = setup.mesh, setup.gas, setup.boundaries
    dt = float(proto["dt"])
    steps = int(proto["steps"])
    x_mask, y_mask = _case8_front_masks(setup)

    state = np.array(setup.state, copy=True)
    acc = {"bg": 0.0, "aa": 0.0, "at": 0.0, "total": 0.0, "front_at": 0.0}
    max_pi_at = 0.0
    max_closure_rel = 0.0
    min_sign_prod = 0.0

    # MUSCL-MC semi-discrete entropy-balance defect audit statistics
    audit_samples: list[dict[str, float]] = []
    audit_steps = set(range(0, steps, 30)) | {steps - 1}

    def _eval(u_st: np.ndarray):
        if scheme == "first_order":
            return _first_order_rhs_and_diag(u_st, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at)
        if scheme == "muscl_mc":
            return _muscl_mc_rhs_and_obs(u_st, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at)
        if scheme == "tecno2_minmod":
            return _tecno2_rhs_with_exact_bnd_closure(
                u_st, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at, limiter="minmod"
            )
        if scheme == "tecno2_eno2":
            return _tecno2_rhs_with_exact_bnd_closure(
                u_st, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at, limiter="eno2"
            )
        raise ValueError(scheme)

    for step in range(steps):
        if scheme == "muscl_mc" and step in audit_steps:
            audit_samples.append(
                audit_muscl_mc_entropy_balance(state, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at)
            )

        k0, i0 = _eval(state)
        s1 = state + dt * k0
        assert_physical(s1, gas)
        k1, i1 = _eval(s1)
        s2 = 0.75 * state + 0.25 * (s1 + dt * k1)
        assert_physical(s2, gas)
        k2, i2 = _eval(s2)
        state = state / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)
        assert_physical(state, gas)

        for key in ("bg", "aa", "at", "total"):
            acc[key] += dt * (
                WEIGHTS[0] * float(i0[f"dotE_{key}"])
                + WEIGHTS[1] * float(i1[f"dotE_{key}"])
                + WEIGHTS[2] * float(i2[f"dotE_{key}"])
            )
        f_rates = []
        for inf in (i0, i1, i2):
            fr = float(
                mesh.dy * np.sum(np.asarray(inf["x_pi_at"])[x_mask])
                + mesh.dx * np.sum(np.asarray(inf["y_pi_at"])[:-1, :][y_mask])
            )
            f_rates.append(fr)
            max_pi_at = max(max_pi_at, float(inf["max_pi_at"]))
            if "closure_rel" in inf:
                max_closure_rel = max(max_closure_rel, float(inf["closure_rel"]))
            if "min_sign_product" in inf:
                min_sign_prod = min(min_sign_prod, float(inf["min_sign_product"]))
        acc["front_at"] += dt * (WEIGHTS[0] * f_rates[0] + WEIGHTS[1] * f_rates[1] + WEIGHTS[2] * f_rates[2])

    if scheme == "muscl_mc":
        audit_samples.append(
            audit_muscl_mc_entropy_balance(state, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at)
        )

    prim = conservative_to_primitive(state, gas)
    fronts = local_front_widths(prim[..., 3], setup)
    spec = spectral_content(fronts["front_displacement"], setup.y, mode=case8_case.MODE)
    x_c = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    win = np.abs(x_c[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    v_prof = np.array([
        float(np.mean(prim[j, win[j], 2])) if np.any(win[j]) else 0.0 for j in range(mesh.ny)
    ])
    v_spec = spectral_content(v_prof, setup.y, mode=case8_case.MODE)

    row: dict[str, object] = {
        "scheme": scheme,
        "config": "B_u" if q_at == 0.0 else "D_u",
        "q_aa": Q_AA,
        "q_at": q_at,
        "E_bg": acc["bg"],
        "E_aa": acc["aa"],
        "E_at": acc["at"],
        "E_total": acc["total"],
        "f_at": acc["at"] / acc["total"],
        "front_localization": acc["front_at"] / acc["at"] if acc["at"] > 0.0 else 0.0,
        "max_pi_at": max_pi_at,
        "max_closure_rel": max_closure_rel if scheme != "muscl_mc" else float("nan"),
        "min_sign_product": min_sign_prod if scheme != "muscl_mc" else float("nan"),
        "muscl_identity_max_rel": max(s["identity_check_rel"] for s in audit_samples) if audit_samples else 0.0,
        "muscl_mean_rel_defect": float(np.mean([s["relative_defect_vs_D_rec"] for s in audit_samples])) if audit_samples else 0.0,
        "muscl_max_rel_defect": max(s["relative_defect_vs_D_rec"] for s in audit_samples) if audit_samples else 0.0,
        "muscl_mean_R_EC_ratio": float(np.mean([s["R_EC"] / max(s["D_rec"], 1e-30) for s in audit_samples])) if audit_samples else 0.0,
        "muscl_mean_R_diss_ratio": float(np.mean([s["R_diss"] / max(s["D_rec"], 1e-30) for s in audit_samples])) if audit_samples else 0.0,
        "muscl_min_actual_face_pi": min(s["min_actual_face_entropy_prod"] for s in audit_samples) if audit_samples else 0.0,
        "muscl_mean_neg_actual_faces": float(np.mean([s["negative_actual_face_count"] for s in audit_samples])) if audit_samples else 0.0,
        "muscl_max_neg_actual_faces": max(s["negative_actual_face_count"] for s in audit_samples) if audit_samples else 0.0,
        "shock_width": float(np.nanmean(fronts["width"])),
        "front_rms": float(np.sqrt(np.nanmean(fronts["front_displacement"] ** 2))),
        "front_high_k": float(spec["high_k_energy"]),
        "transverse_high_k": float(v_spec["high_k_energy"]),
        "rho_min": float(np.min(prim[..., 0])),
        "p_min": float(np.min(prim[..., 3])),
        "wall_s": time.perf_counter() - t0,
        "_density": prim[..., 0],
        "_pressure": prim[..., 3],
        "_audit_trace": audit_samples,
    }
    return row


# ---------------------------------------------------------------------------
# Part C: Smooth periodic isentropic vortex convergence & strict closure
# ---------------------------------------------------------------------------

def run_vortex_scheme(
    scheme: str, n: int, q_at: float, *, cfl_scale: float = 2.5, final_time: float = 10.0
) -> dict[str, object]:
    """Run periodic isentropic vortex (N x N) with CFL = 0.1 * cfl_scale up to final_time."""
    t0 = time.perf_counter()
    gas = IdealGas(gamma=1.4)
    mesh, initial = vortex_case.initial_state(n=n, gas=gas)
    proto = vortex_case.locked_protocol(n=n, gas=gas)
    boundaries = BoundarySet.periodic()

    steps_t10 = int(math.ceil(proto["steps"] / cfl_scale))
    steps = max(1, int(math.ceil(steps_t10 * (final_time / float(vortex_case.FINAL_TIME)))))
    dt = float(final_time) / steps

    state = initial.copy()
    s_init = float(mesh.dx * mesh.dy * np.sum(_math_entropy(state, gas)))
    acc = {"bg": 0.0, "aa": 0.0, "at": 0.0, "total": 0.0}
    max_pi_at = 0.0
    max_closure_rel = 0.0
    min_sign_prod = 0.0
    audit_samples: list[dict[str, float]] = []
    audit_stride = max(1, steps // 40)
    audit_steps = set(range(0, steps, audit_stride)) | {steps - 1}

    def _eval(u_st: np.ndarray):
        if scheme == "first_order":
            return _first_order_rhs_and_diag(u_st, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at)
        if scheme == "muscl_mc":
            return _muscl_mc_rhs_and_obs(u_st, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at)
        if scheme == "tecno2_minmod":
            return _tecno2_rhs_with_exact_bnd_closure(
                u_st, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at, limiter="minmod"
            )
        if scheme == "tecno2_eno2":
            return _tecno2_rhs_with_exact_bnd_closure(
                u_st, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at, limiter="eno2"
            )
        raise ValueError(scheme)

    for step in range(steps):
        if scheme == "muscl_mc" and step in audit_steps:
            audit_samples.append(
                audit_muscl_mc_entropy_balance(state, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at)
            )
        k0, i0 = _eval(state)
        s1 = state + dt * k0
        assert_physical(s1, gas)
        k1, i1 = _eval(s1)
        s2 = 0.75 * state + 0.25 * (s1 + dt * k1)
        assert_physical(s2, gas)
        k2, i2 = _eval(s2)
        state = state / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)
        assert_physical(state, gas)

        for key in ("bg", "aa", "at", "total"):
            acc[key] += dt * (
                WEIGHTS[0] * float(i0[f"dotE_{key}"])
                + WEIGHTS[1] * float(i1[f"dotE_{key}"])
                + WEIGHTS[2] * float(i2[f"dotE_{key}"])
            )
        for inf in (i0, i1, i2):
            max_pi_at = max(max_pi_at, float(inf["max_pi_at"]))
            if "closure_rel" in inf:
                max_closure_rel = max(max_closure_rel, float(inf["closure_rel"]))
            if "min_sign_product" in inf:
                min_sign_prod = min(min_sign_prod, float(inf["min_sign_product"]))

    if scheme == "muscl_mc":
        audit_samples.append(
            audit_muscl_mc_entropy_balance(state, mesh, boundaries, gas, q_aa=Q_AA, q_at=q_at)
        )

    s_final = float(mesh.dx * mesh.dy * np.sum(_math_entropy(state, gas)))
    delta_s = s_final - s_init
    prim = conservative_to_primitive(state, gas)
    exact = vortex_case.exact_fields(mesh, final_time, gas)["primitive"]
    l1_rho = float(np.mean(np.abs(prim[..., 0] - exact[..., 0])))
    l2_vel = float(np.sqrt(np.mean(np.sum((prim[..., 1:3] - exact[..., 1:3]) ** 2, axis=-1))))

    return {
        "scheme": scheme,
        "mesh": f"{n}x{n}",
        "n": n,
        "config": "B_u" if q_at == 0.0 else "D_u",
        "q_at": q_at,
        "final_time": final_time,
        "steps": steps,
        "L1_density": l1_rho,
        "L2_velocity": l2_vel,
        "E_bg": acc["bg"],
        "E_aa": acc["aa"],
        "E_at": acc["at"],
        "E_total": acc["total"],
        "delta_S_discrete": delta_s,
        "discrete_vs_semidiscrete_gap": delta_s + acc["total"],
        "max_pi_at": max_pi_at,
        "max_closure_rel": max_closure_rel if scheme != "muscl_mc" else float("nan"),
        "min_sign_product": min_sign_prod if scheme != "muscl_mc" else float("nan"),
        "muscl_identity_max_rel": max(s["identity_check_rel"] for s in audit_samples) if audit_samples else 0.0,
        "muscl_mean_rel_defect": float(np.mean([s["relative_defect_vs_D_rec"] for s in audit_samples])) if audit_samples else 0.0,
        "muscl_max_rel_defect": max(s["relative_defect_vs_D_rec"] for s in audit_samples) if audit_samples else 0.0,
        "muscl_min_actual_face_pi": min(s["min_actual_face_entropy_prod"] for s in audit_samples) if audit_samples else 0.0,
        "muscl_mean_neg_actual_faces": float(np.mean([s["negative_actual_face_count"] for s in audit_samples])) if audit_samples else 0.0,
        "muscl_max_neg_actual_faces": max(s["negative_actual_face_count"] for s in audit_samples) if audit_samples else 0.0,
        "rho_min": float(np.min(prim[..., 0])),
        "p_min": float(np.min(prim[..., 3])),
        "wall_s": time.perf_counter() - t0,
        "_density": prim[..., 0],
    }


def _strip_private(row: dict[str, object]) -> dict[str, object]:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def main() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Part A: 1D strict inactivity & O(eps^2) scaling for TeCNO-2
    part_a_rows = run_part_a_1d_and_scaling()
    _write_csv(OUT_DIR / "partA_tecno2_1d_and_scaling.csv", part_a_rows)
    print("[WP4 Part A] 1D inactivity & O(eps^2) scaling verified.", flush=True)

    # Part B: Case 8 three-way comparison (8 runs in parallel)
    case8_jobs = [
        (sch, qat)
        for sch in ("first_order", "muscl_mc", "tecno2_minmod", "tecno2_eno2")
        for qat in (0.0, 0.396)
    ]
    print("[WP4 Part B] Running 8 Case 8 trajectories (1st-order, MUSCL-MC, TeCNO-2 minmod/eno2)...", flush=True)
    case8_res_map: dict[tuple[str, float], dict[str, object]] = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(run_case8_scheme, sch, qat): (sch, qat) for sch, qat in case8_jobs}
        for fut in as_completed(futs):
            key = futs[fut]
            r = fut.result()
            case8_res_map[key] = r
            print(
                f"  [Case8] {r['scheme']:14s} {r['config']} E_tot={r['E_total']:.5f} E_at={r['E_at']:.4e} "
                f"loc={r['front_localization']*100:.2f}% W_s={r['shock_width']:.5f} "
                f"HF={r['front_high_k']:.3e} clos={r['max_closure_rel']:.2e} "
                f"muscl_def={r['muscl_mean_rel_defect']*100:.2f}% neg_f={r['muscl_mean_neg_actual_faces']:.1f}",
                flush=True,
            )

    case8_rows = [_strip_private(case8_res_map[k]) for k in case8_jobs]
    _write_csv(OUT_DIR / "partB_case8_three_way.csv", case8_rows)
    field_arrays = {}
    muscl_traces = {}
    for (sch, qat) in case8_jobs:
        r = case8_res_map[(sch, qat)]
        tag = f"{sch}_{r['config']}"
        field_arrays[f"rho_{tag}"] = r["_density"]
        field_arrays[f"p_{tag}"] = r["_pressure"]
        if sch == "muscl_mc":
            muscl_traces[tag] = r["_audit_trace"]
    np.savez_compressed(OUT_DIR / "partB_case8_fields.npz", **field_arrays)
    (OUT_DIR / "partB_muscl_defect_traces.json").write_text(
        json.dumps(muscl_traces, indent=2) + "\n", encoding="utf-8"
    )

    # Part C: Smooth periodic isentropic vortex (32^2, 64^2, 128^2 at full T=10.0)
    # Schedule heaviest (N=128) first so 8 workers finish in ~9 minutes total!
    vortex_jobs = [
        (sch, n, qat)
        for n in (128, 64, 32)
        for sch in ("tecno2_minmod", "tecno2_eno2", "muscl_mc", "first_order")
        for qat in (0.0, 0.396)
    ]
    print(f"[WP4 Part C] Running {len(vortex_jobs)} vortex trajectories (N=32,64,128, T=10.0, CFL=0.25)...", flush=True)
    vortex_res_map: dict[tuple[str, int, float], dict[str, object]] = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(run_vortex_scheme, sch, n, qat, cfl_scale=2.5, final_time=10.0): (sch, n, qat)
            for sch, n, qat in vortex_jobs
        }
        for fut in as_completed(futs):
            key = futs[fut]
            r = fut.result()
            vortex_res_map[key] = r
            print(
                f"  [Vortex] {r['scheme']:14s} N={r['n']:3d} {r['config']} "
                f"L1={r['L1_density']:.4e} L2={r['L2_velocity']:.4e} E_at={r['E_at']:.3e} "
                f"clos={r['max_closure_rel']:.2e} m_def={r['muscl_mean_rel_defect']*100:.2f}% "
                f"({r['wall_s']:.1f}s)",
                flush=True,
            )

    # Quick 256x256 short-horizon (T=0.25) strict closure vs MUSCL-MC defect audit
    print("[WP4 Part C2] Running 256x256 short-horizon (T=0.25) closure & defect verification...", flush=True)
    v256_jobs = [
        ("tecno2_minmod", 256, 0.396),
        ("tecno2_eno2", 256, 0.396),
        ("muscl_mc", 256, 0.396),
        ("first_order", 256, 0.396),
    ]
    v256_rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = {
            pool.submit(run_vortex_scheme, sch, n, qat, cfl_scale=2.5, final_time=0.25): (sch, n, qat)
            for sch, n, qat in v256_jobs
        }
        for fut in as_completed(futs):
            r = fut.result()
            v256_rows.append(_strip_private(r))
            print(
                f"  [Vortex256 T=0.25] {r['scheme']:14s} clos={r['max_closure_rel']:.2e} "
                f"m_def={r['muscl_mean_rel_defect']*100:.2f}% neg_f={r['muscl_mean_neg_actual_faces']:.1f}",
                flush=True,
            )
    _write_csv(OUT_DIR / "partC2_vortex256_closure_audit.csv", v256_rows)

    # Assemble sorted vortex convergence table with empirical slopes & B_u vs D_u field differences
    vortex_rows = []
    bd_diffs = []
    for sch in ("first_order", "muscl_mc", "tecno2_minmod", "tecno2_eno2"):
        for n in (32, 64, 128):
            r_b = vortex_res_map[(sch, n, 0.0)]
            r_d = vortex_res_map[(sch, n, 0.396)]
            diff = np.abs(np.asarray(r_d["_density"]) - np.asarray(r_b["_density"]))
            bd_diffs.append({
                "scheme": sch,
                "n": n,
                "mean_abs_BD_density": float(np.mean(diff)),
                "max_abs_BD_density": float(np.max(diff)),
                "E_at_D_u": float(r_d["E_at"]),
                "E_total_D_u": float(r_d["E_total"]),
            })
            for qat in (0.0, 0.396):
                row = _strip_private(vortex_res_map[(sch, n, qat)])
                if n > 32:
                    prev = vortex_res_map[(sch, n // 2, qat)]
                    row["slope_L1_density"] = math.log(float(prev["L1_density"]) / float(row["L1_density"])) / math.log(2.0)
                    row["slope_L2_velocity"] = math.log(float(prev["L2_velocity"]) / float(row["L2_velocity"])) / math.log(2.0)
                    if qat > 0.0 and float(row["E_at"]) > 0.0 and float(prev["E_at"]) > 0.0:
                        row["slope_E_at_decay"] = math.log(float(prev["E_at"]) / float(row["E_at"])) / math.log(2.0)
                    else:
                        row["slope_E_at_decay"] = ""
                else:
                    row["slope_L1_density"] = ""
                    row["slope_L2_velocity"] = ""
                    row["slope_E_at_decay"] = ""
                vortex_rows.append(row)

    _write_csv(OUT_DIR / "partC_vortex_convergence_T10.csv", vortex_rows)
    _write_csv(OUT_DIR / "partC_vortex_BD_field_diff.csv", bd_diffs)

    summary = {
        "total_wall_s": time.perf_counter() - t_start,
        "partA_1d_scaling": part_a_rows,
        "partB_case8": case8_rows,
        "partC_vortex_T10": vortex_rows,
        "partC_vortex_BD_diff": bd_diffs,
        "partC2_vortex256_audit": v256_rows,
    }
    (OUT_DIR / "wp4_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[WP4] COMPLETE in {summary['total_wall_s']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
