"""Second-order strictly entropy-stable TeCNO-2 pathway scheme and MUSCL-MC defect audit.

This module formalizes and implements the mathematical boundary between:
1. Primitive-variable MUSCL-MC reconstruction (observable pathway quadratic forms
   Pi_k^rec >= 0, but non-zero semi-discrete entropy-balance defect Delta_rec != 0),
2. Sign-preserving TeCNO-2 entropy-variable reconstruction (Fjordholm, Mishra &
   Tadmor, 2012, SINUM) paired with the cell-state Chandrashekar EC flux and the
   exact simultaneous eigendecomposition D_w = V (Lambda_bg + Lambda_aa + Lambda_at) V^T.

Because P_a acts isotropically on the 2x2 acoustic subspace and P_t acts on the
orthogonal 3rd coordinate, all three dissipation pathways are simultaneously
diagonalized by V = T diag(Q, 1, 1).  Consequently, TeCNO-2 preserves:
- second-order spatial accuracy in smooth flows,
- exact machine-precision semi-discrete entropy closure G(U) + D_TeCNO2(U) = 0,
- independent channelwise non-negative entropy production Pi_bg, Pi_aa, Pi_at >= 0,
- strict 1-D inactivity Pi_at = 0 and O(epsilon^2) near-1D activation.
"""
from __future__ import annotations

import numpy as np

from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    mach_number,
    primitive_to_conservative,
)
from solver.core.mesh import CartesianMesh
from solver.fluxes.chandrashekar_es import chandrashekar_ec_flux
from solver.fluxes.common import local_primitives, normalised_normal, to_local_state
from solver.fluxes.cross_mode_ec_unified_v1 import (
    cross_mode_ec_unified_dissipation,
    cross_mode_ec_unified_flux,
)
from solver.fluxes.sos_v4 import sos_v4_entropy_metric
from solver.fluxes.unbounded_cross_mode import BETA_A, C_TC


# ---------------------------------------------------------------------------
# Simultaneous orthogonal eigendecomposition of the frozen pathway operator
# ---------------------------------------------------------------------------

def simultaneous_pathway_eigendecomposition(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
) -> dict[str, np.ndarray]:
    """Return exact simultaneous diagonalization D_w = V (L_bg + L_aa + L_at) V^T.

    Here ``V = T @ diag(Q, 1, 1)``, where ``T = sqrt(a) * C * B_n`` matches the
    frozen ``unbounded_cross_mode_dissipation`` transformation and ``Q`` is the
    analytic 2x2 orthogonal eigenbasis of the Mach-unbounded acoustic kernel
    ``A(m, mu)``.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    unit = normalised_normal(normal)
    nx = unit[..., 0]
    ny = unit[..., 1]

    gm1 = gas.gamma - 1.0
    rho_l = left[..., 0]
    u_l = left[..., 1] / rho_l
    v_l = left[..., 2] / rho_l
    p_l = gm1 * (left[..., 3] - 0.5 * rho_l * (u_l * u_l + v_l * v_l))

    rho_r = right[..., 0]
    u_r = right[..., 1] / rho_r
    v_r = right[..., 2] / rho_r
    p_r = gm1 * (right[..., 3] - 0.5 * rho_r * (u_r * u_r + v_r * v_r))

    rho = 0.5 * (rho_l + rho_r)
    u = 0.5 * (u_l + u_r)
    v = 0.5 * (v_l + v_r)
    p = 0.5 * (p_l + p_r)
    sound = np.sqrt(gas.gamma * p / rho)

    un_l = u_l * nx + v_l * ny
    un_r = u_r * nx + v_r * ny
    mach_l = np.sqrt((u_l * u_l + v_l * v_l) / (gas.gamma * p_l / rho_l))
    mach_r = np.sqrt((u_r * u_r + v_r * v_r) / (gas.gamma * p_r / rho_r))

    mu = (u * nx + v * ny) / sound
    m = np.maximum(np.maximum(mach_l, mach_r), np.abs(mu))

    r = (1.0 - m) / (1.0 + m)
    theta = m * np.sqrt(1.0 + r * r)
    d = 0.5 * m * r
    det = np.maximum(m * m - mu * mu + 0.75 * m * m * r * r, 0.0)
    delta = np.hypot(d, mu)

    lam1 = theta + delta
    # Cancellation-free smaller eigenvalue det(A) / lam1.
    lam2 = np.divide(det, lam1, out=np.zeros_like(lam1), where=lam1 > 0.0)

    # Analytic 2x2 orthogonal eigenvectors of [[theta + d, mu], [mu, theta - d]].
    pos_d = d >= 0.0
    v1_x = np.where(pos_d, d + delta, mu)
    v1_y = np.where(pos_d, mu, delta - d)
    norm = np.hypot(v1_x, v1_y)
    nonzero = norm > 0.0
    q00 = np.divide(v1_x, norm, out=np.ones_like(norm), where=nonzero)
    q10 = np.divide(v1_y, norm, out=np.zeros_like(norm), where=nonzero)
    q01 = -q10
    q11 = q00

    # Acoustic gate J = (1 + m) * (delta_p^2 + (delta_n / (1 + m))^2).
    delta_p = (p_r - p_l) / (p_r + p_l)
    delta_n_hat = ((un_r - un_l) / sound) / (1.0 + m)
    jump_scale = (1.0 + m) * (delta_p * delta_p + delta_n_hat * delta_n_hat)
    tau = m / (1.0 + m)

    # Direct closed-form V = sqrt(a) * C * B_n * diag(Q, 1, 1) without 4x4 matmul overhead.
    # Columns of C * B_n (scaled by sqrt(a * rho / gamma)):
    #   c0 = [1, u, v, k + a^2/gm1]
    #   c1 = [0, a*nx, a*ny, a*(u*nx + v*ny)]
    #   c2 = [0, -a*ny, a*nx, a*(-u*ny + v*nx)]
    #   c3 = -sqrt(gm1) * [1, u, v, k]
    scale_v = np.sqrt(sound * rho / gas.gamma)
    ke = 0.5 * (u * u + v * v)
    h_tot = ke + (sound * sound) / gm1
    g_root = np.sqrt(gm1)
    un_m = u * nx + v * ny
    ut_m = -u * ny + v * nx

    t0_0 = scale_v
    t1_0 = scale_v * u
    t2_0 = scale_v * v
    t3_0 = scale_v * h_tot

    sa = scale_v * sound
    t1_1 = sa * nx
    t2_1 = sa * ny
    t3_1 = sa * un_m

    v_basis = np.empty(np.shape(m) + (4, 4), dtype=float)
    # Column 0: q00 * t_col0 + q10 * t_col1
    v_basis[..., 0, 0] = q00 * t0_0
    v_basis[..., 1, 0] = q00 * t1_0 + q10 * t1_1
    v_basis[..., 2, 0] = q00 * t2_0 + q10 * t2_1
    v_basis[..., 3, 0] = q00 * t3_0 + q10 * t3_1
    # Column 1: q01 * t_col0 + q11 * t_col1
    v_basis[..., 0, 1] = q01 * t0_0
    v_basis[..., 1, 1] = q01 * t1_0 + q11 * t1_1
    v_basis[..., 2, 1] = q01 * t2_0 + q11 * t2_1
    v_basis[..., 3, 1] = q01 * t3_0 + q11 * t3_1
    # Column 2: t_col2 (tangential shear eigenvector)
    v_basis[..., 0, 2] = 0.0
    v_basis[..., 1, 2] = -sa * ny
    v_basis[..., 2, 2] = sa * nx
    v_basis[..., 3, 2] = sa * ut_m
    # Column 3: t_col3 (contact/entropy eigenvector)
    sg = -g_root * scale_v
    v_basis[..., 0, 3] = sg
    v_basis[..., 1, 3] = sg * u
    v_basis[..., 2, 3] = sg * v
    v_basis[..., 3, 3] = sg * ke

    zeros = np.zeros_like(m)
    lambda_bg = np.stack((BETA_A * lam1, BETA_A * lam2, C_TC * tau * m, C_TC * tau * m), axis=-1)
    lambda_aa = np.stack((float(q_aa) * jump_scale, float(q_aa) * jump_scale, zeros, zeros), axis=-1)
    lambda_at = np.stack((zeros, zeros, float(q_at) * jump_scale, zeros), axis=-1)
    lambda_total = lambda_bg + lambda_aa + lambda_at

    return {
        "V": v_basis,
        "lambda_bg": lambda_bg,
        "lambda_aa": lambda_aa,
        "lambda_at": lambda_at,
        "lambda_total": lambda_total,
        "J": jump_scale,
        "m": m,
    }


# ---------------------------------------------------------------------------
# Two-layer ghost padding and sign-preserving reconstruction (FMT 2012)
# ---------------------------------------------------------------------------

def _inflow_slab(boundary: Boundary, shape: tuple[int, ...], gas: IdealGas) -> np.ndarray:
    assert boundary.primitive is not None
    cons = primitive_to_conservative(np.asarray(boundary.primitive, dtype=float), gas)
    return np.broadcast_to(cons, shape + (4,)).copy()


def with_two_ghost_layers(state: np.ndarray, boundaries: BoundarySet, gas: IdealGas) -> np.ndarray:
    """Pad a ``(ny, nx, 4)`` conservative state with two ghost cells per edge."""
    state = np.asarray(state, dtype=float)
    if state.ndim != 3 or state.shape[-1] != 4:
        raise ValueError("state must have shape (ny, nx, 4)")
    ny, nx, _ = state.shape
    if ny < 2 or nx < 2:
        raise ValueError("TeCNO-2 two-layer ghost padding requires nx >= 2 and ny >= 2")
    padded = np.empty((ny + 4, nx + 4, 4), dtype=float)
    padded[2:-2, 2:-2] = state

    # x-lower (columns 0, 1)
    if boundaries.x_lower.kind == "periodic":
        padded[2:-2, 0:2] = state[:, -2:]
    elif boundaries.x_lower.kind == "outflow":
        padded[2:-2, 0] = state[:, 0]
        padded[2:-2, 1] = state[:, 0]
    elif boundaries.x_lower.kind == "inflow":
        padded[2:-2, 0:2] = _inflow_slab(boundaries.x_lower, (ny, 2), gas)
    else:  # slip_wall
        padded[2:-2, 1] = state[:, 0]
        padded[2:-2, 0] = state[:, 1]
        padded[2:-2, 0:2, 1] *= -1.0

    # x-upper (columns -2, -1)
    if boundaries.x_upper.kind == "periodic":
        padded[2:-2, -2:] = state[:, 0:2]
    elif boundaries.x_upper.kind == "outflow":
        padded[2:-2, -2] = state[:, -1]
        padded[2:-2, -1] = state[:, -1]
    elif boundaries.x_upper.kind == "inflow":
        padded[2:-2, -2:] = _inflow_slab(boundaries.x_upper, (ny, 2), gas)
    else:  # slip_wall
        padded[2:-2, -2] = state[:, -1]
        padded[2:-2, -1] = state[:, -2]
        padded[2:-2, -2:, 1] *= -1.0

    # y-lower (rows 0, 1) including corners
    if boundaries.y_lower.kind == "periodic":
        padded[0:2, :] = padded[-4:-2, :]
    elif boundaries.y_lower.kind == "outflow":
        padded[0, :] = padded[2, :]
        padded[1, :] = padded[2, :]
    elif boundaries.y_lower.kind == "inflow":
        padded[0:2, :] = _inflow_slab(boundaries.y_lower, (2, nx + 4), gas)
    else:  # slip_wall
        padded[1, :] = padded[2, :]
        padded[0, :] = padded[3, :]
        padded[0:2, :, 2] *= -1.0

    # y-upper (rows -2, -1) including corners
    if boundaries.y_upper.kind == "periodic":
        padded[-2:, :] = padded[2:4, :]
    elif boundaries.y_upper.kind == "outflow":
        padded[-2, :] = padded[-3, :]
        padded[-1, :] = padded[-3, :]
    elif boundaries.y_upper.kind == "inflow":
        padded[-2:, :] = _inflow_slab(boundaries.y_upper, (2, nx + 4), gas)
    else:  # slip_wall
        padded[-2, :] = padded[-3, :]
        padded[-1, :] = padded[-4, :]
        padded[-2:, :, 2] *= -1.0

    return padded


def _minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    same = (a * b) > 0.0
    return np.where(same, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _eno2_slope(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """FMT (2012) Lemma 3.2 sign-preserving ENO2 undivided slope."""
    return np.where(np.abs(a) <= np.abs(b), a, b)


def _tecno2_directional_flux(
    u_m1: np.ndarray,
    u_0: np.ndarray,
    u_p1: np.ndarray,
    u_p2: np.ndarray,
    w_m1: np.ndarray,
    w_0: np.ndarray,
    w_p1: np.ndarray,
    w_p2: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    limiter: str = "minmod",
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate TeCNO-2 flux and exact per-face channel entropy production."""
    ec = chandrashekar_ec_flux(u_0, u_p1, normal, gas)
    eig = simultaneous_pathway_eigendecomposition(u_0, u_p1, normal, gas, q_aa=q_aa, q_at=q_at)
    v_mat = eig["V"]

    # Project cell entropy-variable differences onto the fixed face eigenbasis V_f.
    dv_left = np.einsum("...ji,...j->...i", v_mat, w_0 - w_m1)
    dv_center = np.einsum("...ji,...j->...i", v_mat, w_p1 - w_0)
    dv_right = np.einsum("...ji,...j->...i", v_mat, w_p2 - w_p1)

    if limiter == "minmod":
        slope_l = _minmod(dv_left, dv_center)
        slope_r = _minmod(dv_center, dv_right)
    elif limiter in ("eno2", "minabs"):
        slope_l = _eno2_slope(dv_left, dv_center)
        slope_r = _eno2_slope(dv_center, dv_right)
    else:
        raise ValueError(f"Unsupported sign-preserving TeCNO-2 limiter: {limiter!r}")

    rec_jump = dv_center - 0.5 * (slope_l + slope_r)
    diss = 0.5 * np.einsum("...ij,...j->...i", v_mat, eig["lambda_total"] * rec_jump)
    flux = ec - diss

    # Exact cell-contracted entropy production per channel (guaranteed >= 0).
    sign_prod = dv_center * rec_jump
    pi_bg = 0.5 * np.sum(eig["lambda_bg"] * sign_prod, axis=-1)
    pi_aa = 0.5 * np.sum(eig["lambda_aa"] * sign_prod, axis=-1)
    pi_at = 0.5 * np.sum(eig["lambda_at"] * sign_prod, axis=-1)
    pi_total = pi_bg + pi_aa + pi_at
    return flux, {
        "pi_bg": pi_bg,
        "pi_aa": pi_aa,
        "pi_at": pi_at,
        "pi_total": pi_total,
        "min_sign_product": float(np.min(sign_prod)),
        "J": eig["J"],
        "m": eig["m"],
    }


def tecno2_pathway_rhs_and_diagnostics(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    q_aa: float = 3.96,
    q_at: float = 0.396,
    limiter: str = "minmod",
) -> tuple[np.ndarray, dict[str, object]]:
    """Compute TeCNO-2 RHS and exact channelwise semi-discrete entropy diagnostics."""
    padded = with_two_ghost_layers(state, boundaries, gas)
    w_pad = entropy_variables(padded, gas)

    # x-faces: indices j in [2:-2], faces between i and i+1 for i in [1..nx+1] -> nx+1 faces.
    ux_m1 = padded[2:-2, :-3]
    ux_0 = padded[2:-2, 1:-2]
    ux_p1 = padded[2:-2, 2:-1]
    ux_p2 = padded[2:-2, 3:]
    wx_m1 = w_pad[2:-2, :-3]
    wx_0 = w_pad[2:-2, 1:-2]
    wx_p1 = w_pad[2:-2, 2:-1]
    wx_p2 = w_pad[2:-2, 3:]
    fx, x_info = _tecno2_directional_flux(
        ux_m1, ux_0, ux_p1, ux_p2, wx_m1, wx_0, wx_p1, wx_p2,
        np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at, limiter=limiter,
    )

    # y-faces: indices i in [2:-2], faces between j and j+1 -> ny+1 faces.
    uy_m1 = padded[:-3, 2:-2]
    uy_0 = padded[1:-2, 2:-2]
    uy_p1 = padded[2:-1, 2:-2]
    uy_p2 = padded[3:, 2:-2]
    wy_m1 = w_pad[:-3, 2:-2]
    wy_0 = w_pad[1:-2, 2:-2]
    wy_p1 = w_pad[2:-1, 2:-2]
    wy_p2 = w_pad[3:, 2:-2]
    fy, y_info = _tecno2_directional_flux(
        uy_m1, uy_0, uy_p1, uy_p2, wy_m1, wy_0, wy_p1, wy_p2,
        np.array([0.0, 1.0]), gas, q_aa=q_aa, q_at=q_at, limiter=limiter,
    )

    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

    # Unique faces for periodic seams, full wall faces for non-periodic boundaries.
    xs = slice(0, -1) if boundaries.x_lower.kind == "periodic" else slice(None)
    ys = slice(0, -1) if boundaries.y_lower.kind == "periodic" else slice(None)
    rates = {
        f"dotE_{k}": float(
            mesh.dy * np.sum(x_info[f"pi_{k}"][:, xs]) + mesh.dx * np.sum(y_info[f"pi_{k}"][ys, :])
        )
        for k in ("bg", "aa", "at", "total")
    }
    w_int = w_pad[2:-2, 2:-2]
    g_val = float(mesh.dx * mesh.dy * np.sum(w_int * rhs))
    denom = max(abs(g_val), abs(rates["dotE_total"]), 1.0e-300)
    closure_rel = abs(g_val + rates["dotE_total"]) / denom
    return rhs, {
        "G_residual": g_val,
        **rates,
        "closure_rel_periodic": closure_rel,
        "min_sign_product": min(x_info["min_sign_product"], y_info["min_sign_product"]),
        "x_pi_at": x_info["pi_at"],
        "y_pi_at": y_info["pi_at"],
        "max_pi_at": max(float(np.max(x_info["pi_at"])), float(np.max(y_info["pi_at"]))),
    }


# ---------------------------------------------------------------------------
# Exact semi-discrete entropy-balance defect auditor for primitive MUSCL-MC
# ---------------------------------------------------------------------------

def _mc_slope(backward: np.ndarray, forward: np.ndarray) -> np.ndarray:
    centered = 0.5 * (backward + forward)
    same = (backward * forward) > 0.0
    return np.where(
        same,
        np.sign(centered) * np.minimum(np.abs(centered), np.minimum(2.0 * np.abs(backward), 2.0 * np.abs(forward))),
        0.0,
    )


def muscl_mc_reconstruct_faces(
    state: np.ndarray, boundaries: BoundarySet, gas: IdealGas
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the exact primitive MUSCL-MC face states of ``high_order_transfer.py``."""
    padded = with_ghost_cells(state, boundaries, gas)
    padded[0, 0] = padded[0, 1]
    padded[0, -1] = padded[0, -2]
    padded[-1, 0] = padded[-1, 1]
    padded[-1, -1] = padded[-1, -2]
    prim = conservative_to_primitive(padded, gas)
    sx = np.zeros_like(prim)
    sy = np.zeros_like(prim)
    sx[:, 1:-1] = _mc_slope(prim[:, 1:-1] - prim[:, :-2], prim[:, 2:] - prim[:, 1:-1])
    sy[1:-1, :] = _mc_slope(prim[1:-1, :] - prim[:-2, :], prim[2:, :] - prim[1:-1, :])
    if boundaries.x_lower.kind == "periodic":
        sx[:, 0] = sx[:, -2]
        sx[:, -1] = sx[:, 1]
    if boundaries.y_lower.kind == "periodic":
        sy[0, :] = sy[-2, :]
        sy[-1, :] = sy[1, :]
    x_l = primitive_to_conservative(prim[1:-1, :-1] + 0.5 * sx[1:-1, :-1], gas)
    x_r = primitive_to_conservative(prim[1:-1, 1:] - 0.5 * sx[1:-1, 1:], gas)
    y_l = primitive_to_conservative(prim[:-1, 1:-1] + 0.5 * sy[:-1, 1:-1], gas)
    y_r = primitive_to_conservative(prim[1:, 1:-1] - 0.5 * sy[1:, 1:-1], gas)
    return padded, x_l, x_r, y_l, y_r


def audit_muscl_mc_entropy_balance(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    q_aa: float = 3.96,
    q_at: float = 0.396,
) -> dict[str, float]:
    """Decompose the exact semi-discrete entropy balance under primitive MUSCL-MC.

    Verifies the exact identity (for periodic BCs, and with explicit boundary flux
    accounting for non-periodic BCs):
        G(U) = -D_rec(U) + R_EC(U) - R_diss(U) + B_boundary(U)
    where:
    - ``D_rec(U) >= 0`` is the reconstructed-face pathway quadratic form (observability),
    - ``R_EC(U)`` is the EC telescoping defect from evaluating F_EC at reconstructed states,
    - ``R_diss(U)`` is the dissipation contraction mismatch between cell & face jumps,
    - ``Delta_rec(U) = R_EC(U) - R_diss(U)`` is the total reconstruction entropy defect.
    """
    padded, xl, xr, yl, yr = muscl_mc_reconstruct_faces(state, boundaries, gas)
    fx = cross_mode_ec_unified_flux(xl, xr, np.array([1.0, 0.0]), gas, q_aa=q_aa, q_at=q_at)
    fy = cross_mode_ec_unified_flux(yl, yr, np.array([0.0, 1.0]), gas, q_aa=q_aa, q_at=q_at)
    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

    w_pad = entropy_variables(padded, gas)
    w_int = w_pad[1:-1, 1:-1]
    g_val = float(mesh.dx * mesh.dy * np.sum(w_int * rhs))

    def _dir_audit(
        u_rec_l: np.ndarray,
        u_rec_r: np.ndarray,
        u_cell_l: np.ndarray,
        u_cell_r: np.ndarray,
        w_cell_l: np.ndarray,
        w_cell_r: np.ndarray,
        normal: np.ndarray,
        face_len: float,
    ) -> tuple[float, float, float, float, float]:
        f_ec = chandrashekar_ec_flux(u_rec_l, u_rec_r, normal, gas)
        dw_mat, _ = cross_mode_ec_unified_dissipation(
            u_rec_l, u_rec_r, normal, gas, q_aa=q_aa, q_at=q_at
        )
        dw_cell = w_cell_r - w_cell_l
        dw_rec = entropy_variables(u_rec_r, gas) - entropy_variables(u_rec_l, gas)

        # Entropy potential flux psi_n = rho * u_n (conservative momentum projected on normal).
        psi_l = u_cell_l[..., 1] * normal[0] + u_cell_l[..., 2] * normal[1]
        psi_r = u_cell_r[..., 1] * normal[0] + u_cell_r[..., 2] * normal[1]

        r_ec = np.einsum("...i,...i->...", dw_cell, f_ec) - (psi_r - psi_l)
        d_times_rec = np.einsum("...ij,...j->...i", dw_mat, dw_rec)
        pi_rec = 0.5 * np.einsum("...i,...i->...", dw_rec, d_times_rec)
        r_diss = 0.5 * np.einsum("...i,...i->...", dw_cell - dw_rec, d_times_rec)
        # Actual facewise entropy contribution: (dw_cell)^T F_hat - d(psi).
        actual_prod = -r_ec + pi_rec + r_diss
        neg_actual_faces = float(np.count_nonzero(actual_prod < -1.0e-15))
        return (
            float(face_len * np.sum(pi_rec)),
            float(face_len * np.sum(r_ec)),
            float(face_len * np.sum(r_diss)),
            float(np.min(actual_prod)),
            neg_actual_faces,
        )

    # Interior faces (and periodic seam counted once).
    if boundaries.x_lower.kind == "periodic":
        x_int_slice = slice(0, -1)
        b_x = 0.0
    else:
        x_int_slice = slice(1, -1)
        psi_x_lo = state[:, 0, 1]
        psi_x_hi = state[:, -1, 1]
        b_x = float(
            mesh.dy * np.sum(
                np.einsum("ij,ij->i", w_int[:, 0], fx[:, 0]) - psi_x_lo
                - (np.einsum("ij,ij->i", w_int[:, -1], fx[:, -1]) - psi_x_hi)
            )
        )

    if boundaries.y_lower.kind == "periodic":
        y_int_slice = slice(0, -1)
        b_y = 0.0
    else:
        y_int_slice = slice(1, -1)
        psi_y_lo = state[0, :, 2]
        psi_y_hi = state[-1, :, 2]
        b_y = float(
            mesh.dx * np.sum(
                np.einsum("ij,ij->i", w_int[0, :], fy[0, :]) - psi_y_lo
                - (np.einsum("ij,ij->i", w_int[-1, :], fy[-1, :]) - psi_y_hi)
            )
        )

    d_rec_x, r_ec_x, r_diss_x, min_act_x, neg_x = _dir_audit(
        xl[:, x_int_slice], xr[:, x_int_slice],
        padded[1:-1, :-1][:, x_int_slice], padded[1:-1, 1:][:, x_int_slice],
        w_pad[1:-1, :-1][:, x_int_slice], w_pad[1:-1, 1:][:, x_int_slice],
        np.array([1.0, 0.0]), mesh.dy,
    )
    d_rec_y, r_ec_y, r_diss_y, min_act_y, neg_y = _dir_audit(
        yl[y_int_slice, :], yr[y_int_slice, :],
        padded[:-1, 1:-1][y_int_slice, :], padded[1:, 1:-1][y_int_slice, :],
        w_pad[:-1, 1:-1][y_int_slice, :], w_pad[1:, 1:-1][y_int_slice, :],
        np.array([0.0, 1.0]), mesh.dx,
    )

    d_rec = d_rec_x + d_rec_y
    r_ec = r_ec_x + r_ec_y
    r_diss = r_diss_x + r_diss_y
    delta_rec = r_ec - r_diss
    b_total = b_x + b_y
    identity_residual = g_val - (-d_rec + delta_rec + b_total)
    scale = max(abs(g_val), abs(d_rec), abs(delta_rec), 1.0e-300)

    return {
        "G_residual": g_val,
        "D_rec": d_rec,
        "R_EC": r_ec,
        "R_diss": r_diss,
        "Delta_rec": delta_rec,
        "B_boundary": b_total,
        "relative_defect_vs_D_rec": abs(delta_rec) / max(abs(d_rec), 1.0e-300),
        "identity_check_abs": abs(identity_residual),
        "identity_check_rel": abs(identity_residual) / scale,
        "min_actual_face_entropy_prod": min(min_act_x, min_act_y),
        "negative_actual_face_count": neg_x + neg_y,
    }
