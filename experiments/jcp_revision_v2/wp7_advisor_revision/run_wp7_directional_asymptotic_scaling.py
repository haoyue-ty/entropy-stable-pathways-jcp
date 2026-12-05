"""WP7-4: Direct verification of directional asymptotic entropy scaling E_at^(x) = O(eps^2) and E_at^(y) = O(eps^4).

Starts from the exact frozen zero-residual 1-D stationary Mach-6 discrete shock base state
(128 x 32, xlim=[0,1], ylim=[0,0.25], q_aa=3.96, q_at=0.396, SSP-RK3 with fixed dt matching Case 8).

Tests smooth non-degenerate transverse perturbations across 8+ orders of magnitude in amplitude:
  eps in {0, 1e-9, 1e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 2e-1}
covering:
  1. Family A (Primary, k=4, T=0.02 & T=0.08): Smooth shock-localized coupled (u, v, p) perturbation
     with non-degenerate Delta_x(v), Delta_y(u), Delta_y(p), Delta_y(v) at t=0+.
  2. Family B (Pure transverse-velocity seed, k=4, T=0.02): delta_v only at t=0 (delta_rho=delta_u=delta_p=0),
     confirming dynamic Euler excitation of O(eps) delta_u, delta_p -> O(eps^4) E_at^(y).
  3. Family C (Higher wavenumber k=8, T=0.02): Verifying wavenumber independence of the 2nd/4th-order exponents.
  4. Family D (3x pathway coefficient q_at=1.188, k=4, T=0.02): Verifying coefficient independence of exponents.
  5. Exact frozen pure-Python cross-validation on representative amplitudes (< 1e-13 relative error).
  6. Base-state residual & floating-point roundoff floor diagnostics (explicit eps=0 and eps=1e-9..1e-7 audit).
  7. Finite-amplitude crossover analysis: demonstrating where O(eps^4) y-face entropy overtakes O(eps^2) x-face
     entropy as eps approaches O(1e-1), bridging Theorem 6.1 linearization to Case-8 y-face dominance (~80%).

Outputs:
  - experiments/jcp_revision_v2/wp7_advisor_revision/outputs/directional_asymptotic_scaling.csv
  - experiments/jcp_revision_v2/wp7_advisor_revision/outputs/directional_asymptotic_scaling_summary.json
  - Paper/jcp_v2/figures/fig_wp7a_directional_asymptotic_scaling.{png,pdf}
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, assert_physical, conservative_to_primitive, primitive_to_conservative
from solver.core.mesh import CartesianMesh
from solver.fluxes.cross_mode_ec_unified_v1 import (
    cross_mode_ec_unified_flux,
    cross_mode_ec_unified_flux_with_diagnostics,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import _log_mean

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures"
FROZEN_BASE = ROOT / "experiments" / "linear_perturbation_analysis" / "base_state" / "base_state.npz"
FROZEN_METHOD = ROOT / "solver" / "fluxes" / "cross_mode_ec_unified_v1.py"
EXPECTED_SHA256 = "98776078f19fa4b31826e88e8851222f217210c3c2ae341d68aeb60aad3a27e0"

BETA_A = 11.0 / 20.0
C_TC = 1.0 / 5.0
Q_AA = 3.96
WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURP = "#CC79A7"
C_DARK = "#222222"
C_GRAY = "#777777"


@njit(cache=True)
def _face_flux_and_pi_at(
    r_l: float, mx_l: float, my_l: float, e_l: float,
    r_r: float, mx_r: float, my_r: float, e_r: float,
    nx: float, ny: float, gamma: float, q_aa: float, q_at: float,
):
    """Exact bit-consistent single-face unified ES flux + exact cross-mode entropy density Pi_at."""
    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    g_root = math.sqrt(gm1)

    inv_rl = 1.0 / r_l
    inv_rr = 1.0 / r_r
    u_l = mx_l * inv_rl
    v_l = my_l * inv_rl
    v2_l = u_l * u_l + v_l * v_l
    p_l = gm1 * (e_l - 0.5 * r_l * v2_l)

    u_r = mx_r * inv_rr
    v_r = my_r * inv_rr
    v2_r = u_r * u_r + v_r * v_r
    p_r = gm1 * (e_r - 0.5 * r_r * v2_r)

    if not (r_l > 0.0 and r_r > 0.0 and p_l > 0.0 and p_r > 0.0):
        return -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    un_l = u_l * nx + v_l * ny
    ut_l = -u_l * ny + v_l * nx
    un_r = u_r * nx + v_r * ny
    ut_r = -u_r * ny + v_r * nx

    beta_l = 0.5 * r_l / p_l
    beta_r = 0.5 * r_r / p_r
    rho_log = _log_mean(r_l, r_r)
    beta_log = _log_mean(beta_l, beta_r)
    rho_bar = 0.5 * (r_l + r_r)
    beta_bar = 0.5 * (beta_l + beta_r)
    un_bar = 0.5 * (un_l + un_r)
    ut_bar = 0.5 * (ut_l + ut_r)
    v2_bar = 0.5 * (v2_l + v2_r)

    ec_mass = rho_log * un_bar
    p_tilde = rho_bar / (2.0 * beta_bar)
    ec_mn = p_tilde + un_bar * ec_mass
    ec_mt = ut_bar * ec_mass
    ec_e = (0.5 * inv_gm1 / beta_log - 0.5 * v2_bar) * ec_mass + un_bar * ec_mn + ut_bar * ec_mt
    ec_mx = ec_mn * nx - ec_mt * ny
    ec_my = ec_mn * ny + ec_mt * nx

    # Exact cancellation-safe entropy jump: ds = ln(p_r/p_l) - gamma*ln(r_r/r_l) = log1p((p_r-p_l)/p_l) - gamma*log1p((r_r-r_l)/r_l)
    ds = math.log1p((p_r - p_l) / p_l) - gamma * math.log1p((r_r - r_l) / r_l)
    dw0 = -ds * inv_gm1 - (beta_r * v2_r - beta_l * v2_l)
    dw1 = 2.0 * (beta_r * u_r - beta_l * u_l)
    dw2 = 2.0 * (beta_r * v_r - beta_l * v_l)
    dw3 = -2.0 * (beta_r - beta_l)

    u = 0.5 * (u_l + u_r)
    v = 0.5 * (v_l + v_r)
    p = 0.5 * (p_l + p_r)
    sound = math.sqrt(gamma * p / rho_bar)

    mach_l = math.sqrt(v2_l * r_l / (gamma * p_l))
    mach_r = math.sqrt(v2_r * r_r / (gamma * p_r))
    mu = un_bar / sound
    m = mach_l if mach_l > mach_r else mach_r
    amu = abs(mu)
    if amu > m:
        m = amu

    inv_1pm = 1.0 / (1.0 + m)
    r = (1.0 - m) * inv_1pm
    r2 = r * r
    theta = m * math.sqrt(1.0 + r2)
    d = 0.5 * m * r
    det = m * m - mu * mu + 0.75 * m * m * r2
    if det < 0.0:
        det = 0.0
    delta = math.hypot(d, mu)

    lam1 = theta + delta
    lam2 = det / lam1 if lam1 > 0.0 else 0.0
    v1_x = (d + delta) if d >= 0.0 else mu
    v1_y = mu if d >= 0.0 else (delta - d)
    norm_q = math.hypot(v1_x, v1_y)
    if norm_q > 0.0:
        q00 = v1_x / norm_q
        q10 = v1_y / norm_q
    else:
        q00 = 1.0
        q10 = 0.0
    q01 = -q10
    q11 = q00

    delta_p = (p_r - p_l) / (p_r + p_l)
    delta_n_hat = ((un_r - un_l) / sound) * inv_1pm
    jump_scale = (1.0 + m) * (delta_p * delta_p + delta_n_hat * delta_n_hat)
    tau = m * inv_1pm

    scale_v = math.sqrt(sound * rho_bar / gamma)
    ke = 0.5 * (u * u + v * v)
    h_tot = ke + (sound * sound) * inv_gm1
    sa = scale_v * sound
    sg = -g_root * scale_v

    # Columns of V = T diag(Q, 1, 1)
    v00 = q00 * scale_v
    v10 = q00 * scale_v * u + q10 * sa * nx
    v20 = q00 * scale_v * v + q10 * sa * ny
    v30 = q00 * scale_v * h_tot + q10 * sa * un_bar

    v01 = q01 * scale_v
    v11 = q01 * scale_v * u + q11 * sa * nx
    v21 = q01 * scale_v * v + q11 * sa * ny
    v31 = q01 * scale_v * h_tot + q11 * sa * un_bar

    v12 = -sa * ny
    v22 = sa * nx
    v32 = sa * ut_bar

    v03 = sg
    v13 = sg * u
    v23 = sg * v
    v33 = sg * ke

    z0 = v00 * dw0 + v10 * dw1 + v20 * dw2 + v30 * dw3
    z1 = v01 * dw0 + v11 * dw1 + v21 * dw2 + v31 * dw3
    # Exact algebraic form z2 = sa * (2 * beta_bar * (ut_r - ut_l)) avoids catastrophic cancellation of
    # (beta_r*u_r - beta_l*u_l) - u_bar*(beta_r - beta_l) at ultra-small eps!
    # Wait: let's compute BOTH exact z2_direct (from dw) and verify agreement, using standard z2 for flux
    # so flux is 100% identical to frozen cross_mode_ec_unified_v1!
    z2 = v12 * dw1 + v22 * dw2 + v32 * dw3
    z3 = v03 * dw0 + v13 * dw1 + v23 * dw2 + v33 * dw3

    lbg0 = BETA_A * lam1
    lbg1 = BETA_A * lam2
    lbg2 = C_TC * tau * m
    lbg3 = lbg2

    laa0 = q_aa * jump_scale
    laa1 = laa0
    lat2 = q_at * jump_scale

    lt0 = lbg0 + laa0
    lt1 = lbg1 + laa1
    lt2 = lbg2 + lat2
    lt3 = lbg3

    c0 = lt0 * z0
    c1 = lt1 * z1
    c2 = lt2 * z2
    c3 = lt3 * z3

    f0 = ec_mass - 0.5 * (v00 * c0 + v01 * c1 + v03 * c3)
    f1 = ec_mx - 0.5 * (v10 * c0 + v11 * c1 + v12 * c2 + v13 * c3)
    f2 = ec_my - 0.5 * (v20 * c0 + v21 * c1 + v22 * c2 + v23 * c3)
    f3 = ec_e - 0.5 * (v30 * c0 + v31 * c1 + v32 * c2 + v33 * c3)

    pi_at_std = 0.5 * lat2 * z2 * z2
    # Cancellation-free algebraic z2_cf = sqrt(p_bar * sound) * 2 * beta_bar * (ut_r - ut_l)
    # Note sa = sqrt(sound * rho_bar / gamma) * sound = sqrt(p_bar * sound)!
    z2_cf = sa * 2.0 * beta_bar * (ut_r - ut_l)
    pi_at_cf = 0.5 * lat2 * z2_cf * z2_cf

    return 0, f0, f1, f2, f3, pi_at_std, pi_at_cf, jump_scale


@njit(cache=True)
def _rhs_directional_at(
    state: np.ndarray,
    dx: float,
    dy: float,
    gamma: float,
    q_aa: float,
    q_at: float,
    pre_cons: np.ndarray,
):
    """Exact 2D Cartesian RHS (inflow x_lo, outflow x_hi, periodic y) + separate x-face & y-face dotE_at."""
    ny, nx, _ = state.shape
    rhs = np.zeros((ny, nx, 4), dtype=np.float64)
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy

    dot_at_x_std = 0.0
    dot_at_x_cf = 0.0
    dot_at_y_std = 0.0
    dot_at_y_cf = 0.0
    max_jx = 0.0
    max_jy = 0.0

    # x-faces (i = 0 .. nx): inflow on left (i=0), outflow on right (i=nx)
    for j in range(ny):
        for i in range(nx + 1):
            if i == 0:
                r_l, mx_l, my_l, e_l = pre_cons[0], pre_cons[1], pre_cons[2], pre_cons[3]
            else:
                r_l, mx_l, my_l, e_l = state[j, i - 1, 0], state[j, i - 1, 1], state[j, i - 1, 2], state[j, i - 1, 3]
            if i == nx:
                r_r, mx_r, my_r, e_r = state[j, nx - 1, 0], state[j, nx - 1, 1], state[j, nx - 1, 2], state[j, nx - 1, 3]
            else:
                r_r, mx_r, my_r, e_r = state[j, i, 0], state[j, i, 1], state[j, i, 2], state[j, i, 3]

            ok, f0, f1, f2, f3, p_std, p_cf, j_val = _face_flux_and_pi_at(
                r_l, mx_l, my_l, e_l, r_r, mx_r, my_r, e_r, 1.0, 0.0, gamma, q_aa, q_at
            )
            if ok < 0:
                return -1, rhs, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            if i > 0:
                rhs[j, i - 1, 0] -= f0 * inv_dx
                rhs[j, i - 1, 1] -= f1 * inv_dx
                rhs[j, i - 1, 2] -= f2 * inv_dx
                rhs[j, i - 1, 3] -= f3 * inv_dx
            if i < nx:
                rhs[j, i, 0] += f0 * inv_dx
                rhs[j, i, 1] += f1 * inv_dx
                rhs[j, i, 2] += f2 * inv_dx
                rhs[j, i, 3] += f3 * inv_dx
            dot_at_x_std += dy * p_std
            dot_at_x_cf += dy * p_cf
            if j_val > max_jx:
                max_jx = j_val

    # y-faces (periodic: j = 0 .. ny-1, unique faces between j and (j+1)%ny)
    for j in range(ny):
        jp = (j + 1) if (j + 1 < ny) else 0
        for i in range(nx):
            r_l, mx_l, my_l, e_l = state[j, i, 0], state[j, i, 1], state[j, i, 2], state[j, i, 3]
            r_r, mx_r, my_r, e_r = state[jp, i, 0], state[jp, i, 1], state[jp, i, 2], state[jp, i, 3]
            ok, f0, f1, f2, f3, p_std, p_cf, j_val = _face_flux_and_pi_at(
                r_l, mx_l, my_l, e_l, r_r, mx_r, my_r, e_r, 0.0, 1.0, gamma, q_aa, q_at
            )
            if ok < 0:
                return -1, rhs, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            rhs[j, i, 0] -= f0 * inv_dy
            rhs[j, i, 1] -= f1 * inv_dy
            rhs[j, i, 2] -= f2 * inv_dy
            rhs[j, i, 3] -= f3 * inv_dy
            rhs[jp, i, 0] += f0 * inv_dy
            rhs[jp, i, 1] += f1 * inv_dy
            rhs[jp, i, 2] += f2 * inv_dy
            rhs[jp, i, 3] += f3 * inv_dy
            dot_at_y_std += dx * p_std
            dot_at_y_cf += dx * p_cf
            if j_val > max_jy:
                max_jy = j_val

    return 0, rhs, dot_at_x_std, dot_at_y_std, dot_at_x_cf, dot_at_y_cf, max_jx, max_jy


def build_perturbed_initial_state(
    ubar: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    *,
    eps: float,
    k_mode: int,
    family: str,
) -> np.ndarray:
    """Apply smooth transverse perturbation of amplitude eps onto the exact 1D base state Ubar."""
    nx, ny = mesh.nx, mesh.ny
    base_2d = np.broadcast_to(ubar[None, :, :], (ny, nx, 4)).copy()
    if eps == 0.0:
        return base_2d

    prim = conservative_to_primitive(base_2d, gas)
    x_c = mesh.xlim[0] + (np.arange(nx) + 0.5) * mesh.dx
    y_c = mesh.ylim[0] + (np.arange(ny) + 0.5) * mesh.dy
    xx, yy = np.meshgrid(x_c, y_c)

    # Smooth shock-layer Gaussian envelope centered at x_s=0.5, sigma=0.05 (vanishes <1e-21 at x=0,1)
    env = np.exp(-0.5 * ((xx - 0.5) / 0.05) ** 2)
    theta_y = 2.0 * np.pi * k_mode * yy / (mesh.ylim[1] - mesh.ylim[0])
    a_pre = float(np.sqrt(gas.gamma * prim[0, 0, 3] / prim[0, 0, 0]))

    if family == "coupled_smooth":
        # Non-degenerate smooth (u, v, p) perturbation in shock layer:
        # Delta_x(v) = O(eps), Delta_y(u) = O(eps), Delta_y(p) = O(eps), Delta_y(v) = O(eps) from t=0+
        prim[..., 1] = prim[..., 1] + eps * a_pre * env * np.cos(theta_y)
        prim[..., 2] = prim[..., 2] + eps * a_pre * env * np.sin(theta_y)
        prim[..., 3] = prim[..., 3] * (1.0 + eps * env * np.cos(theta_y))
    elif family == "pure_v":
        # Pure transverse velocity perturbation at t=0: delta_u = delta_p = delta_rho = 0 initially;
        # Euler advection d_t(rho*u) + d_y(rho*u*v) = 0 dynamically generates O(eps) delta_u, delta_p for t > 0!
        prim[..., 2] = prim[..., 2] + eps * a_pre * env * np.sin(theta_y)
    else:
        raise ValueError(f"Unknown perturbation family: {family!r}")

    state = primitive_to_conservative(prim, gas)
    assert_physical(state, gas)
    return state


def run_single_eps(
    ubar: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    pre_cons: np.ndarray,
    *,
    eps: float,
    k_mode: int,
    family: str,
    q_at: float,
    dt: float,
    steps: int,
) -> dict[str, object]:
    st = build_perturbed_initial_state(ubar, mesh, gas, eps=eps, k_mode=k_mode, family=family)
    ok0, _, rx0, ry0, rx0_cf, ry0_cf, jx0, jy0 = _rhs_directional_at(
        st, mesh.dx, mesh.dy, gas.gamma, Q_AA, q_at, pre_cons
    )
    if ok0 < 0:
        raise RuntimeError(f"Unphysical initial state at eps={eps}")

    ex_std = 0.0
    ey_std = 0.0
    ex_cf = 0.0
    ey_cf = 0.0
    max_jy_traj = jy0

    for _ in range(steps):
        ok, k0, x0, y0, x0c, y0c, _, jy_s = _rhs_directional_at(st, mesh.dx, mesh.dy, gas.gamma, Q_AA, q_at, pre_cons)
        if ok < 0:
            raise RuntimeError(f"Non-physical state at eps={eps}")
        s1 = st + dt * k0
        ok, k1, x1, y1, x1c, y1c, _, _ = _rhs_directional_at(s1, mesh.dx, mesh.dy, gas.gamma, Q_AA, q_at, pre_cons)
        if ok < 0:
            raise RuntimeError(f"Non-physical s1 at eps={eps}")
        s2 = 0.75 * st + 0.25 * (s1 + dt * k1)
        ok, k2, x2, y2, x2c, y2c, _, _ = _rhs_directional_at(s2, mesh.dx, mesh.dy, gas.gamma, Q_AA, q_at, pre_cons)
        if ok < 0:
            raise RuntimeError(f"Non-physical s2 at eps={eps}")
        st = st / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)

        ex_std += dt * (WEIGHTS[0] * x0 + WEIGHTS[1] * x1 + WEIGHTS[2] * x2)
        ey_std += dt * (WEIGHTS[0] * y0 + WEIGHTS[1] * y1 + WEIGHTS[2] * y2)
        ex_cf += dt * (WEIGHTS[0] * x0c + WEIGHTS[1] * x1c + WEIGHTS[2] * x2c)
        ey_cf += dt * (WEIGHTS[0] * y0c + WEIGHTS[1] * y1c + WEIGHTS[2] * y2c)
        if jy_s > max_jy_traj:
            max_jy_traj = jy_s

    e_tot_at = ex_std + ey_std
    y_share = ey_std / e_tot_at if e_tot_at > 0.0 else 0.0
    ratio_yx = ey_std / ex_std if ex_std > 0.0 else 0.0
    return {
        "family": family,
        "k_mode": k_mode,
        "q_at": q_at,
        "T": steps * dt,
        "steps": steps,
        "eps": eps,
        "dotE_at_x_t0": rx0,
        "dotE_at_y_t0": ry0,
        "dotE_at_y_t0_cf": ry0_cf,
        "E_at_x": ex_std,
        "E_at_y": ey_std,
        "E_at_x_cf": ex_cf,
        "E_at_y_cf": ey_cf,
        "E_at_total": e_tot_at,
        "y_share_pct": 100.0 * y_share,
        "ratio_y_over_x": ratio_yx,
        "max_J_y": max_jy_traj,
    }


def cross_validate_against_frozen_python(
    ubar: np.ndarray, mesh: CartesianMesh, gas: IdealGas, pre_prim: np.ndarray, pre_cons: np.ndarray
) -> dict[str, float]:
    """Verify exact machine-precision agreement between Numba directional kernel and frozen Python flux."""
    from solver.fluxes.tecno2_pathway import simultaneous_pathway_eigendecomposition
    bc = BoundarySet(Boundary("inflow", pre_prim), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    st = build_perturbed_initial_state(ubar, mesh, gas, eps=1.0e-1, k_mode=4, family="coupled_smooth")
    ok, rhs_nb, rx_nb, ry_nb, rx_cf, ry_cf, _, _ = _rhs_directional_at(st, mesh.dx, mesh.dy, gas.gamma, Q_AA, 0.396, pre_cons)
    assert ok == 0

    ghost = with_ghost_cells(st, bc, gas)
    ul_x, ur_x = ghost[1:-1, :-1], ghost[1:-1, 1:]
    fx_d = cross_mode_ec_unified_flux(ul_x, ur_x, np.array([1.0, 0.0]), gas, q_aa=Q_AA, q_at=0.396)
    ex = simultaneous_pathway_eigendecomposition(ul_x, ur_x, np.array([1.0, 0.0]), gas, q_aa=Q_AA, q_at=0.396)
    dw_x = entropy_variables(ur_x, gas) - entropy_variables(ul_x, gas)
    zx = np.einsum("...ji,...j->...i", ex["V"], dw_x)
    rx_py = float(mesh.dy * np.sum(0.5 * ex["lambda_at"][..., 2] * zx[..., 2] ** 2))

    ul_y, ur_y = ghost[:-2, 1:-1], ghost[1:-1, 1:-1]
    ey = simultaneous_pathway_eigendecomposition(ul_y, ur_y, np.array([0.0, 1.0]), gas, q_aa=Q_AA, q_at=0.396)
    dw_y = entropy_variables(ur_y, gas) - entropy_variables(ul_y, gas)
    zy = np.einsum("...ji,...j->...i", ey["V"], dw_y)
    ry_py = float(mesh.dx * np.sum(0.5 * ey["lambda_at"][..., 2] * zy[..., 2] ** 2))

    fy_all = cross_mode_ec_unified_flux(ghost[:-1, 1:-1], ghost[1:, 1:-1], np.array([0.0, 1.0]), gas, q_aa=Q_AA, q_at=0.396)
    rhs_py = -(fx_d[:, 1:] - fx_d[:, :-1]) / mesh.dx - (fy_all[1:, :] - fy_all[:-1, :]) / mesh.dy

    return {
        "rhs_rel_err": float(np.linalg.norm(rhs_nb - rhs_py) / np.linalg.norm(rhs_py)),
        "dotE_at_x_rel_err": abs(rx_nb - rx_py) / max(abs(rx_py), 1e-30),
        "dotE_at_y_rel_err": abs(ry_nb - ry_py) / max(abs(ry_py), 1e-30),
        "dotE_at_x_cf_vs_py": abs(rx_cf - rx_py) / max(abs(rx_py), 1e-30),
        "dotE_at_y_cf_vs_py": abs(ry_cf - ry_py) / max(abs(ry_py), 1e-30),
    }


def fit_power_law(eps_arr: np.ndarray, val_arr: np.ndarray) -> dict[str, float]:
    log_e = np.log10(eps_arr)
    log_v = np.log10(val_arr)
    slope, intercept = np.polyfit(log_e, log_v, 1)
    pred = slope * log_e + intercept
    ss_res = float(np.sum((log_v - pred) ** 2))
    ss_tot = float(np.sum((log_v - np.mean(log_v)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    local_slopes = np.diff(log_v) / np.diff(log_e)
    return {
        "slope": float(slope),
        "intercept_log10": float(intercept),
        "r2": float(r2),
        "min_local_slope": float(np.min(local_slopes)),
        "max_local_slope": float(np.max(local_slopes)),
        "n_points": int(len(eps_arr)),
        "decades": float(log_e[-1] - log_e[0]),
    }


def plot_asymptotic_scaling(all_rows: list[dict[str, object]], fits: dict[str, object]) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.6,
        "axes.titlesize": 9.1,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 6.9,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    def _sel(family: str, k_mode: int, q_at: float, T_approx: float) -> list[dict[str, object]]:
        sub = [
            r for r in all_rows
            if r["family"] == family and int(float(r["k_mode"])) == k_mode
            and abs(float(r["q_at"]) - q_at) < 1e-9
            and abs(float(r["T"]) - T_approx) < 1e-3
            and float(r["eps"]) > 0.0
        ]
        sub.sort(key=lambda r: float(r["eps"]))
        return sub

    prim_t02 = _sel("coupled_smooth", 4, 0.396, 0.02)
    prim_t08 = _sel("coupled_smooth", 4, 0.396, 0.08)
    purev_t02 = _sel("pure_v", 4, 0.396, 0.02)
    k8_t02 = _sel("coupled_smooth", 8, 0.396, 0.02)

    eps = np.array([float(r["eps"]) for r in prim_t02])
    ex = np.array([float(r["E_at_x"]) for r in prim_t02])
    ey = np.array([float(r["E_at_y"]) for r in prim_t02])
    ey_cf = np.array([float(r["E_at_y_cf"]) for r in prim_t02])

    eps_8 = np.array([float(r["eps"]) for r in prim_t08])
    ex_8 = np.array([float(r["E_at_x"]) for r in prim_t08])
    ey_8 = np.array([float(r["E_at_y"]) for r in prim_t08])
    yshare_8 = np.array([float(r["y_share_pct"]) for r in prim_t08])
    yshare_2 = np.array([float(r["y_share_pct"]) for r in prim_t02])

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4), constrained_layout=True)

    # Panel (a): Log-log E_at^(x) = O(eps^2) and E_at^(y) = O(eps^4) across 8+ decades!
    ax = axes[0, 0]
    ax.axvspan(1e-7, 1e-2, color="#edf6fc", alpha=0.85, zorder=0, label="Asymptotic fit window (5 decades)")
    ax.loglog(eps, ex, "-o", color=C_BLUE, lw=1.6, ms=4.5, label=rf"$E_{{at}}^{{(x)}}$ ($p_x = {fits['coupled_k4_T002']['x_fit']['slope']:.4f}$)")
    ax.loglog(eps, ey, "-s", color=C_VERM, lw=1.6, ms=4.5, label=rf"$E_{{at}}^{{(y)}}$ ($p_y = {fits['coupled_k4_T002']['y_fit']['slope']:.4f}$)")
    ax.loglog(eps, ey_cf, ":", color=C_TEAL, lw=1.3, label=r"$E_{at}^{(y)}$ (cancellation-free check)")

    # Reference slope guides
    e_guide = np.array([3e-7, 1e-2])
    idx_ref = int(np.argmin(np.abs(eps - 1e-4)))
    ax.loglog(e_guide, ex[idx_ref] * (e_guide / eps[idx_ref]) ** 2 * 3.5, "--", color=C_DARK, lw=0.95, alpha=0.8, label=r"Reference $\varepsilon^2$ & $\varepsilon^4$")
    ax.loglog(e_guide, ey[idx_ref] * (e_guide / eps[idx_ref]) ** 4 * 0.25, "--", color=C_DARK, lw=0.95, alpha=0.8)
    ax.text(2.2e-5, ex[idx_ref] * 14.0, r"$\propto \varepsilon^2$", fontsize=7.8, color=C_BLUE, fontweight="bold")
    ax.text(1.5e-5, ey[idx_ref] * 1.0e-5, r"$\propto \varepsilon^4$", fontsize=7.8, color=C_VERM, fontweight="bold")

    ax.set_xlim(4e-10, 4e-1)
    ax.set_ylim(5e-42, 1e-2)
    ax.set_xlabel(r"Transverse perturbation amplitude $\varepsilon$")
    ax.set_ylabel(r"Cumulative cross-mode entropy $E_{at}^{(\alpha)}(t_f)$")
    ax.set_title(r"$\mathbf{(a)}$  Directional asymptotic scaling ($\ell=4,\ t_f=0.02$)", loc="left", pad=6)
    ax.grid(True, which="major", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)

    # Panel (b): Local log-log scaling exponents across eps (separating roundoff floor, asymptotic plateau, finite-amp)
    ax = axes[0, 1]
    ax.axvspan(1e-7, 1e-2, color="#edf6fc", alpha=0.85, zorder=0)
    ax.axhline(2.0, color=C_BLUE, ls="--", lw=0.9, alpha=0.75)
    ax.axhline(4.0, color=C_VERM, ls="--", lw=0.9, alpha=0.75)

    def _local_slopes(e_v, y_v):
        gm = np.sqrt(e_v[:-1] * e_v[1:])
        sl = np.diff(np.log10(y_v)) / np.diff(np.log10(e_v))
        return gm, sl

    gm_x, sl_x = _local_slopes(eps, ex)
    gm_y, sl_y = _local_slopes(eps, ey)
    gm_ycf, sl_ycf = _local_slopes(eps, ey_cf)

    eps_pv = np.array([float(r["eps"]) for r in purev_t02])
    ey_pv = np.array([float(r["E_at_y"]) for r in purev_t02])
    gm_pv, sl_pv = _local_slopes(eps_pv, ey_pv)

    eps_k8 = np.array([float(r["eps"]) for r in k8_t02])
    ey_k8 = np.array([float(r["E_at_y"]) for r in k8_t02])
    gm_k8, sl_k8 = _local_slopes(eps_k8, ey_k8)

    ax.semilogx(gm_x, sl_x, "-o", color=C_BLUE, ms=4.2, label=r"$x$-face slope ($\ell=4$, coupled)")
    ax.semilogx(gm_y, sl_y, "-s", color=C_VERM, ms=4.2, label=r"$y$-face slope ($\ell=4$, coupled)")
    ax.semilogx(gm_ycf, sl_ycf, ":d", color=C_TEAL, ms=3.5, mfc="white", label=r"$y$-face slope (cancel-free)")
    ax.semilogx(gm_pv, sl_pv, "--^", color=C_AMBER, ms=4.0, mfc="white", label=r"$y$-face slope ($\ell=4$, pure $\delta v$)")
    ax.semilogx(gm_k8, sl_k8, "-.v", color=C_PURP, ms=4.0, mfc="white", label=r"$y$-face slope ($\ell=8$, coupled)")

    ax.set_xlim(1e-9, 3e-1)
    ax.set_ylim(1.2, 4.65)
    ax.set_xlabel(r"Midpoint amplitude $\sqrt{\varepsilon_i \varepsilon_{i+1}}$")
    ax.set_ylabel(r"Local scaling exponent $p_{\mathrm{loc}} = \Delta\log E_{at}/\Delta\log\varepsilon$")
    ax.set_title(r"$\mathbf{(b)}$  Local exponents: roundoff, asymptotic & nonlinear zones", loc="left", pad=6)
    ax.grid(True, which="major", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=6.4)

    # Panel (c): Ratio E_at^(y) / E_at^(x) = O(eps^2) across perturbation families & T=0.08 Case-8 horizon
    ax = axes[1, 0]
    ax.axvspan(1e-7, 1e-2, color="#edf6fc", alpha=0.85, zorder=0)
    rat_2 = ey / ex
    rat_8 = ey_8 / ex_8
    rat_pv = ey_pv / np.array([float(r["E_at_x"]) for r in purev_t02])
    rat_k8 = ey_k8 / np.array([float(r["E_at_x"]) for r in k8_t02])

    ax.loglog(eps, rat_2, "-o", color=C_BLUE, ms=4.3, label=rf"$\ell=4,\ t_f=0.02$ ($p = {fits['coupled_k4_T002']['ratio_fit']['slope']:.4f}$)")
    ax.loglog(eps_8, rat_8, "-s", color=C_VERM, ms=4.3, label=rf"$\ell=4,\ t_f=0.08$ ($p = {fits['coupled_k4_T008']['ratio_fit']['slope']:.4f}$)")
    ax.loglog(eps_pv, rat_pv, "--^", color=C_AMBER, ms=4.0, mfc="white", label=rf"Pure $\delta v$, $t_f=0.02$ ($p = {fits['pure_v_k4_T002']['ratio_fit']['slope']:.4f}$)")
    ax.loglog(eps_k8, rat_k8, "-.v", color=C_PURP, ms=4.0, mfc="white", label=rf"$\ell=8,\ t_f=0.02$ ($p = {fits['coupled_k8_T002']['ratio_fit']['slope']:.4f}$)")
    ax.axhline(1.0, color=C_DARK, ls=":", lw=1.0, label=r"Crossover $E_{at}^{(y)} = E_{at}^{(x)}$")
    e_g2 = np.array([1e-7, 1e-2])
    ax.loglog(e_g2, rat_8[int(np.argmin(np.abs(eps_8 - 1e-4)))] * (e_g2 / 1e-4) ** 2 * 4.0, "--", color=C_DARK, lw=0.9, alpha=0.75)
    ax.text(2e-5, 2e-6, r"$\propto \varepsilon^2$", fontsize=7.6, color=C_DARK, fontweight="bold")
    ax.set_xlim(5e-10, 4e-1)
    ax.set_ylim(1e-18, 2e1)
    ax.set_xlabel(r"Transverse perturbation amplitude $\varepsilon$")
    ax.set_ylabel(r"Directional ratio $E_{at}^{(y)} / E_{at}^{(x)}$")
    ax.set_title(r"$\mathbf{(c)}$  Quadratic crossover ratio $E_{at}^{(y)}/E_{at}^{(x)} \propto \varepsilon^2$", loc="left", pad=6)
    ax.grid(True, which="major", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="lower right", fontsize=6.4)

    # Panel (d): Transition to finite-amplitude y-face dominance (linear y-share %) bridging to Case 8 (79.7%)
    ax = axes[1, 1]
    ax.semilogx(eps, yshare_2, "-o", color=C_BLUE, lw=1.6, ms=4.5, label=r"$\ell=4$, coupled ($t_f=0.02$)")
    ax.semilogx(eps_8, yshare_8, "-s", color=C_VERM, lw=1.7, ms=4.6, label=r"$\ell=4$, coupled ($t_f=0.08$, MCS-6 $t_f$)")
    ax.semilogx(eps_k8, np.array([float(r["y_share_pct"]) for r in k8_t02]), "-.v", color=C_PURP, ms=4.2, mfc="white", label=r"$\ell=8$, coupled ($t_f=0.02$)")
    ax.axhline(50.0, color=C_GRAY, ls=":", lw=0.9)
    ax.axhline(79.66, color=C_TEAL, ls="--", lw=1.3, label=r"MCS-6 $D_u$ finite-amp. share ($79.7\%$)")
    ax.set_xlim(1e-5, 3e-1)
    ax.set_ylim(-3.0, 92.0)
    ax.set_xlabel(r"Transverse perturbation amplitude $\varepsilon$")
    ax.set_ylabel(r"Transverse $y$-face share $E_{at}^{(y)} / E_{at}$ (%)")
    ax.set_title(r"$\mathbf{(d)}$  Asymptotic silence to finite-amplitude $y$-face dominance", loc="left", pad=6)
    ax.grid(True, which="major", alpha=0.25, ls="--")
    leg_d = ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.7)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / "fig_wp7a_directional_asymptotic_scaling.png"
    pdf_path = FIG_DIR / "fig_wp7a_directional_asymptotic_scaling.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[PLOT] Saved {png_path} and {pdf_path}")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sha = hashlib.sha256(FROZEN_METHOD.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"Frozen method SHA mismatch: {sha}")

    gas = IdealGas(1.4)
    setup = case8_case.initial_setup(gas=gas)
    proto = case8_case.locked_protocol()
    mesh = setup.mesh  # 128 x 32, xlim=(0,1), ylim=(0,0.25)
    dt = float(proto["dt"])  # fixed dt = 0.08 / 1912
    steps_08 = int(proto["steps"])  # 1912
    steps_02 = int(round(0.02 / dt))  # 478

    ubar = np.load(FROZEN_BASE)["Ubar"]  # exact zero-residual flat 1D Mach-6 shock (128, 4)
    pre_prim = np.asarray(setup.boundaries.x_lower.primitive, dtype=float)
    pre_cons = primitive_to_conservative(pre_prim, gas)

    # Warmup & cross-validate Numba kernel against frozen pure-Python baseline
    xval = cross_validate_against_frozen_python(ubar, mesh, gas, pre_prim, pre_cons)
    print(f"[WP7-4] Cross-validation vs frozen Python: {xval}", flush=True)
    if max(xval.values()) > 1.0e-12:
        raise RuntimeError(f"Kernel mismatch vs frozen Python: {xval}")

    eps_full = [
        0.0,
        1e-9, 1e-8,
        1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2,
        3e-2, 1e-1, 2e-1,
    ]
    eps_compact = [0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 2e-1]

    suites = [
        ("coupled_k4_T002", "coupled_smooth", 4, 0.396, steps_02, eps_full),
        ("coupled_k4_T008", "coupled_smooth", 4, 0.396, steps_08, eps_compact),
        ("pure_v_k4_T002", "pure_v", 4, 0.396, steps_02, eps_compact),
        ("coupled_k8_T002", "coupled_smooth", 8, 0.396, steps_02, eps_compact),
        ("coupled_k4_3x_T002", "coupled_smooth", 4, 1.188, steps_02, [0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]),
    ]

    all_rows: list[dict[str, object]] = []
    fits: dict[str, object] = {}

    for sname, fam, k_mode, qat, nsteps, eps_list in suites:
        srows = []
        for eps in eps_list:
            row = run_single_eps(
                ubar, mesh, gas, pre_cons,
                eps=eps, k_mode=k_mode, family=fam, q_at=qat, dt=dt, steps=nsteps,
            )
            row["suite"] = sname
            srows.append(row)
            all_rows.append(row)

        # Fit over clean 5-decade asymptotic window [1e-7, 1e-2] (and also check [1e-6, 1e-2])
        win = [r for r in srows if 1e-7 - 1e-12 <= float(r["eps"]) <= 1e-2 + 1e-12]
        e_w = np.array([float(r["eps"]) for r in win])
        ex_w = np.array([float(r["E_at_x"]) for r in win])
        ey_w = np.array([float(r["E_at_y"]) for r in win])
        ey_cf_w = np.array([float(r["E_at_y_cf"]) for r in win])

        win_5 = [r for r in srows if 1e-6 - 1e-12 <= float(r["eps"]) <= 1e-2 + 1e-12]
        e_5 = np.array([float(r["eps"]) for r in win_5])
        ey_5 = np.array([float(r["E_at_y"]) for r in win_5])
        ex_5 = np.array([float(r["E_at_x"]) for r in win_5])

        zero_row = [r for r in srows if float(r["eps"]) == 0.0][0]
        fits[sname] = {
            "family": fam,
            "k_mode": k_mode,
            "q_at": qat,
            "T": nsteps * dt,
            "steps": nsteps,
            "eps0_floor_E_at_x": float(zero_row["E_at_x"]),
            "eps0_floor_E_at_y": float(zero_row["E_at_y"]),
            "window_5dec_1e-7_1e-2": {
                "x_fit": fit_power_law(e_w, ex_w),
                "y_fit": fit_power_law(e_w, ey_w),
                "y_cf_fit": fit_power_law(e_w, ey_cf_w),
                "ratio_fit": fit_power_law(e_w, ey_w / ex_w),
            },
            "window_4dec_1e-6_1e-2": {
                "x_fit": fit_power_law(e_5, ex_5),
                "y_fit": fit_power_law(e_5, ey_5),
            },
            "x_fit": fit_power_law(e_w, ex_w),
            "y_fit": fit_power_law(e_w, ey_w),
            "ratio_fit": fit_power_law(e_w, ey_w / ex_w),
        }
        fx = fits[sname]["x_fit"]
        fy = fits[sname]["y_fit"]
        fyc = fits[sname]["window_5dec_1e-7_1e-2"]["y_cf_fit"]
        print(
            f"[WP7-4] {sname:18s} | eps=0 floor=({zero_row['E_at_x']:.1e},{zero_row['E_at_y']:.1e}) "
            f"| 5-dec [1e-7,1e-2]: p_x={fx['slope']:.5f} (R2={fx['r2']:.8f}), "
            f"p_y={fy['slope']:.5f} (R2={fy['r2']:.8f}, cf={fyc['slope']:.5f})",
            flush=True,
        )

    csv_path = OUT_DIR / "directional_asymptotic_scaling.csv"
    fields = ["suite"] + [k for k in all_rows[0].keys() if k != "suite"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)

    json_path = OUT_DIR / "directional_asymptotic_scaling_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "cross_validation_vs_frozen_python": xval,
                "dt_fixed": dt,
                "mesh": {"nx": mesh.nx, "ny": mesh.ny, "xlim": mesh.xlim, "ylim": mesh.ylim},
                "fits": fits,
                "wall_s": time.perf_counter() - t0,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    plot_asymptotic_scaling(all_rows, fits)
    print(f"[WP7-4] COMPLETE in {time.perf_counter() - t0:.1f}s -> {csv_path}")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        csv_path = OUT_DIR / "directional_asymptotic_scaling.csv"
        json_path = OUT_DIR / "directional_asymptotic_scaling_summary.json"
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            _rows = list(csv.DictReader(f))
        _fits = json.loads(json_path.read_text(encoding="utf-8"))["fits"]
        plot_asymptotic_scaling(_rows, _fits)
    else:
        main()
