"""WP9 Addendum (Dim 5d): Background-Kernel (beta_a, C_tc) One-Factor Sensitivity Study.

Strictly leaves all frozen solver defaults (BETA_A=0.55, C_TC=0.20 in
solver/fluxes/unbounded_cross_mode.py) untouched.

Implements clean standalone Numba kernels parameterized by (beta_a, c_tc) for:
  - 1st-order ES-Ac (D_u: q_aa=3.96, q_at=0.396)
  - 2nd-order TeCNO-2-SG (D_u: q_aa=3.96, q_at=0.396, alpha_sg=25.0, minmod)

Verification & Sweep:
  0. Automated machine-precision equivalence check asserting that at
     (beta_a=0.55, c_tc=0.20) both parameterized kernels match the frozen
     Numba kernels (nb_unified_flux / nb_tecno2_sg_flux) to < 1e-13.
  1. One-factor-at-a-time sweep over the 5 unique parameter pairs around
     default (0.55, 0.20):
       (0.55, 0.10), (0.55, 0.20), (0.55, 0.40), (0.40, 0.20), (0.70, 0.20)
     on:
     (a) Quirk (1994) Mach-6 perturbed duct (400x20, delta_y=1e-3, t_f=55.0,
         CFL=0.35, exact GCL=0, 1st-order ES-Ac Du).
     (b) Isolated grid-aligned slip line + density contact (8x64, a_1*t_f=0.5,
         M_s=3.0 at CFL=0.25 and M_s=6.0 at CFL=0.15, both 1st-order ES-Ac
         and 2nd-order TeCNO-2-SG).
  2. Anchor consistency check against published wp3a_quirk1994_summary.csv
     and part2a_isolated_slip_contact.csv.

Output:
  outputs/dim5_shuosher_sensitivity/part5d_bg_kernel_sensitivity.csv
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from numba import njit

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_cartesian_dt,
    nb_is_physical,
    nb_unified_flux,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.wp3a_quirk.run_wp3a_quirk import (
    _extract_front_metrics as quirk_front_metrics,
    moving_shock_states,
)
from experiments.jcp_revision_v2.wp9_jcp_strengthening.wp9_kernels import (
    nb_tecno2_sg_flux,
)
from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    primitive_to_conservative,
)
from solver.core.mesh import CartesianMesh
from solver.core.structured_curvilinear_fv import (
    _assemble_face_pairs,
    quirk_1994_mesh,
    structured_curvilinear_timestep,
)
from solver.fluxes.tecno2_pathway import with_two_ghost_layers

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "dim5_shuosher_sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SSPRK3_W = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)

PARAM_PAIRS: tuple[tuple[float, float], ...] = (
    (0.55, 0.10),
    (0.55, 0.20),  # default anchor
    (0.55, 0.40),
    (0.40, 0.20),
    (0.70, 0.20),
)

Q_AA_DEFAULT = 3.96
Q_AT_DEFAULT = 0.396
ALPHA_SG_DEFAULT = 25.0


# =============================================================================
# 1. Parameterized Numba Kernels: ES-Ac(beta_a, c_tc) & TeCNO-2-SG(beta_a, c_tc)
# =============================================================================

@njit(cache=True)
def _log_mean(a: float, b: float) -> float:
    s = a + b
    mean = 0.5 * s
    x = (b - a) / s
    ax = abs(x)
    if ax < 1.0e-4:
        x2 = x * x
        return mean * (1.0 - x2 * (1.0 / 3.0 + x2 * (4.0 / 45.0 + x2 * (44.0 / 945.0))))
    if ax >= 0.5:
        return (b - a) / (math.log(b) - math.log(a))
    return (mean * x) / math.atanh(x)


@njit(cache=True)
def _minmod(a: float, b: float) -> float:
    if a * b > 0.0:
        aa = abs(a)
        ab = abs(b)
        return (1.0 if a > 0.0 else -1.0) * (aa if aa < ab else ab)
    return 0.0


@njit(cache=True)
def _unified_es_param_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    q_aa: float,
    q_at: float,
    beta_a: float,
    c_tc: float,
    compute_channels: bool,
):
    n = ul.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    if compute_channels:
        pi_bg = np.empty(n, dtype=np.float64)
        pi_aa = np.empty(n, dtype=np.float64)
        pi_at = np.empty(n, dtype=np.float64)
    else:
        pi_bg = np.empty(0, dtype=np.float64)
        pi_aa = np.empty(0, dtype=np.float64)
        pi_at = np.empty(0, dtype=np.float64)

    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    g_root = math.sqrt(gm1)
    m_max = 0.0
    c_nx = 1.0
    c_ny = 0.0
    if const_normal:
        nn = math.hypot(normal[0, 0], normal[0, 1])
        c_nx = normal[0, 0] / nn
        c_ny = normal[0, 1] / nn

    for i in range(n):
        rho_l = ul[i, 0]
        rho_r = ur[i, 0]
        if not (rho_l > 0.0) or not (rho_r > 0.0):
            return -1, fout, pi_bg, pi_aa, pi_at, m_max
        inv_rl = 1.0 / rho_l
        inv_rr = 1.0 / rho_r
        u_l = ul[i, 1] * inv_rl
        v_l = ul[i, 2] * inv_rl
        v2_l = u_l * u_l + v_l * v_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * v2_l)

        u_r = ur[i, 1] * inv_rr
        v_r = ur[i, 2] * inv_rr
        v2_r = u_r * u_r + v_r * v_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * v2_r)
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout, pi_bg, pi_aa, pi_at, m_max

        if const_normal:
            nx = c_nx
            ny = c_ny
        else:
            rx = normal[i, 0]
            ry = normal[i, 1]
            nn = math.hypot(rx, ry)
            nx = rx / nn
            ny = ry / nn

        un_l = u_l * nx + v_l * ny
        ut_l = -u_l * ny + v_l * nx
        un_r = u_r * nx + v_r * ny
        ut_r = -u_r * ny + v_r * nx

        beta_l = 0.5 * rho_l / p_l
        beta_r = 0.5 * rho_r / p_r
        rho_log = _log_mean(rho_l, rho_r)
        beta_log = _log_mean(beta_l, beta_r)
        rho_bar = 0.5 * (rho_l + rho_r)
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

        ds = math.log(p_r / p_l) - gamma * math.log(rho_r / rho_l)
        dw0 = -ds * inv_gm1 - (beta_r * v2_r - beta_l * v2_l)
        dw1 = 2.0 * (beta_r * u_r - beta_l * u_l)
        dw2 = 2.0 * (beta_r * v_r - beta_l * v_l)
        dw3 = -2.0 * (beta_r - beta_l)

        u = 0.5 * (u_l + u_r)
        v = 0.5 * (v_l + v_r)
        p = 0.5 * (p_l + p_r)
        sound = math.sqrt(gamma * p / rho_bar)

        mach_l = math.sqrt(v2_l * rho_l / (gamma * p_l))
        mach_r = math.sqrt(v2_r * rho_r / (gamma * p_r))
        mu = un_bar / sound
        m = mach_l if mach_l > mach_r else mach_r
        amu = abs(mu)
        if amu > m:
            m = amu
        if m > m_max:
            m_max = m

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

        base_dot = dw0 + u * dw1 + v * dw2
        tdw0 = scale_v * (base_dot + h_tot * dw3)
        tdw1 = sa * (nx * dw1 + ny * dw2 + un_bar * dw3)
        tdw2 = sa * (-ny * dw1 + nx * dw2 + ut_bar * dw3)
        tdw3 = sg * (base_dot + ke * dw3)

        p0 = q00 * tdw0 + q10 * tdw1
        p1 = q01 * tdw0 + q11 * tdw1
        p2 = tdw2
        p3 = tdw3

        lbg0 = beta_a * lam1
        lbg1 = beta_a * lam2
        lbg2 = c_tc * tau * m
        lbg3 = lbg2
        laa = q_aa * jump_scale
        lat = q_at * jump_scale

        c0 = 0.5 * (lbg0 + laa) * p0
        c1 = 0.5 * (lbg1 + laa) * p1
        ct0 = q00 * c0 + q01 * c1
        ct1 = q10 * c0 + q11 * c1
        ct2 = 0.5 * (lbg2 + lat) * p2
        ct3 = 0.5 * lbg3 * p3

        sv_ct0 = scale_v * ct0
        sg_ct3 = sg * ct3
        d0 = sv_ct0 + sg_ct3
        d1 = d0 * u + sa * (nx * ct1 - ny * ct2)
        d2 = d0 * v + sa * (ny * ct1 + nx * ct2)
        d3 = sv_ct0 * h_tot + sa * (un_bar * ct1 + ut_bar * ct2) + sg_ct3 * ke

        fout[i, 0] = ec_mass - d0
        fout[i, 1] = ec_mx - d1
        fout[i, 2] = ec_my - d2
        fout[i, 3] = ec_e - d3

        if compute_channels:
            pi_bg[i] = 0.5 * (lbg0 * p0 * p0 + lbg1 * p1 * p1 + lbg2 * p2 * p2 + lbg3 * p3 * p3)
            pi_aa[i] = 0.5 * laa * (p0 * p0 + p1 * p1)
            pi_at[i] = 0.5 * lat * (p2 * p2)

    return 0, fout, pi_bg, pi_aa, pi_at, m_max


@njit(cache=True)
def _tecno2_sg_param_loop(
    u0: np.ndarray,
    up1: np.ndarray,
    wm1: np.ndarray,
    w0: np.ndarray,
    wp1: np.ndarray,
    wp2: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    q_aa: float,
    q_at: float,
    alpha_sg: float,
    beta_a: float,
    c_tc: float,
    compute_channels: bool,
):
    n = u0.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    if compute_channels:
        pi_bg = np.empty(n, dtype=np.float64)
        pi_aa = np.empty(n, dtype=np.float64)
        pi_at = np.empty(n, dtype=np.float64)
    else:
        pi_bg = np.empty(0, dtype=np.float64)
        pi_aa = np.empty(0, dtype=np.float64)
        pi_at = np.empty(0, dtype=np.float64)

    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    g_root = math.sqrt(gm1)
    m_max = 0.0
    c_nx = 1.0
    c_ny = 0.0
    if const_normal:
        nn = math.hypot(normal[0, 0], normal[0, 1])
        c_nx = normal[0, 0] / nn
        c_ny = normal[0, 1] / nn

    for i in range(n):
        rho_l = u0[i, 0]
        rho_r = up1[i, 0]
        if not (rho_l > 0.0) or not (rho_r > 0.0):
            return -1, fout, pi_bg, pi_aa, pi_at, m_max
        u_l = u0[i, 1] / rho_l
        v_l = u0[i, 2] / rho_l
        v2_l = u_l * u_l + v_l * v_l
        p_l = gm1 * (u0[i, 3] - 0.5 * rho_l * v2_l)
        u_r = up1[i, 1] / rho_r
        v_r = up1[i, 2] / rho_r
        v2_r = u_r * u_r + v_r * v_r
        p_r = gm1 * (up1[i, 3] - 0.5 * rho_r * v2_r)
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout, pi_bg, pi_aa, pi_at, m_max

        if const_normal:
            nx = c_nx
            ny = c_ny
        else:
            rx = normal[i, 0]
            ry = normal[i, 1]
            nn = math.hypot(rx, ry)
            nx = rx / nn
            ny = ry / nn

        un_l = u_l * nx + v_l * ny
        ut_l = -u_l * ny + v_l * nx
        un_r = u_r * nx + v_r * ny
        ut_r = -u_r * ny + v_r * nx

        beta_l = 0.5 * rho_l / p_l
        beta_r = 0.5 * rho_r / p_r
        rho_log = _log_mean(rho_l, rho_r)
        beta_log = _log_mean(beta_l, beta_r)
        rho_bar = 0.5 * (rho_l + rho_r)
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

        u = 0.5 * (u_l + u_r)
        v = 0.5 * (v_l + v_r)
        p = 0.5 * (p_l + p_r)
        sound = math.sqrt(gamma * p / rho_bar)
        mach_l = math.sqrt(v2_l * rho_l / (gamma * p_l))
        mach_r = math.sqrt(v2_r * rho_r / (gamma * p_r))
        mu = un_bar / sound
        m = mach_l if mach_l > mach_r else mach_r
        amu = abs(mu)
        if amu > m:
            m = amu
        if m > m_max:
            m_max = m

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
        q00 = v1_x / norm_q if norm_q > 0.0 else 1.0
        q10 = v1_y / norm_q if norm_q > 0.0 else 0.0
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

        # Left diff w0 - wm1
        dw0 = w0[i, 0] - wm1[i, 0]
        dw1 = w0[i, 1] - wm1[i, 1]
        dw2 = w0[i, 2] - wm1[i, 2]
        dw3 = w0[i, 3] - wm1[i, 3]
        bd = dw0 + u * dw1 + v * dw2
        t0 = scale_v * (bd + h_tot * dw3)
        t1 = sa * (nx * dw1 + ny * dw2 + un_bar * dw3)
        dvl0 = q00 * t0 + q10 * t1
        dvl1 = q01 * t0 + q11 * t1
        dvl2 = sa * (-ny * dw1 + nx * dw2 + ut_bar * dw3)
        dvl3 = sg * (bd + ke * dw3)

        # Center diff wp1 - w0
        dw0 = wp1[i, 0] - w0[i, 0]
        dw1 = wp1[i, 1] - w0[i, 1]
        dw2 = wp1[i, 2] - w0[i, 2]
        dw3 = wp1[i, 3] - w0[i, 3]
        bd = dw0 + u * dw1 + v * dw2
        t0 = scale_v * (bd + h_tot * dw3)
        t1 = sa * (nx * dw1 + ny * dw2 + un_bar * dw3)
        dvc0 = q00 * t0 + q10 * t1
        dvc1 = q01 * t0 + q11 * t1
        dvc2 = sa * (-ny * dw1 + nx * dw2 + ut_bar * dw3)
        dvc3 = sg * (bd + ke * dw3)

        # Right diff wp2 - wp1
        dw0 = wp2[i, 0] - wp1[i, 0]
        dw1 = wp2[i, 1] - wp1[i, 1]
        dw2 = wp2[i, 2] - wp1[i, 2]
        dw3 = wp2[i, 3] - wp1[i, 3]
        bd = dw0 + u * dw1 + v * dw2
        t0 = scale_v * (bd + h_tot * dw3)
        t1 = sa * (nx * dw1 + ny * dw2 + un_bar * dw3)
        dvr0 = q00 * t0 + q10 * t1
        dvr1 = q01 * t0 + q11 * t1
        dvr2 = sa * (-ny * dw1 + nx * dw2 + ut_bar * dw3)
        dvr3 = sg * (bd + ke * dw3)

        blend = 1.0 / (1.0 + alpha_sg * jump_scale) if alpha_sg > 0.0 else 1.0
        half_b = 0.5 * blend
        rec0 = dvc0 - half_b * (_minmod(dvl0, dvc0) + _minmod(dvc0, dvr0))
        rec1 = dvc1 - half_b * (_minmod(dvl1, dvc1) + _minmod(dvc1, dvr1))
        rec2 = dvc2 - half_b * (_minmod(dvl2, dvc2) + _minmod(dvc2, dvr2))
        rec3 = dvc3 - half_b * (_minmod(dvl3, dvc3) + _minmod(dvc3, dvr3))

        lbg0 = beta_a * lam1
        lbg1 = beta_a * lam2
        lbg2 = c_tc * tau * m
        lbg3 = lbg2
        laa = q_aa * jump_scale
        lat = q_at * jump_scale

        c0 = 0.5 * (lbg0 + laa) * rec0
        c1 = 0.5 * (lbg1 + laa) * rec1
        ct0 = q00 * c0 + q01 * c1
        ct1 = q10 * c0 + q11 * c1
        ct2 = 0.5 * (lbg2 + lat) * rec2
        ct3 = 0.5 * lbg3 * rec3

        sv_ct0 = scale_v * ct0
        sg_ct3 = sg * ct3
        d0 = sv_ct0 + sg_ct3
        fout[i, 0] = ec_mass - d0
        fout[i, 1] = ec_mx - (d0 * u + sa * (nx * ct1 - ny * ct2))
        fout[i, 2] = ec_my - (d0 * v + sa * (ny * ct1 + nx * ct2))
        fout[i, 3] = ec_e - (sv_ct0 * h_tot + sa * (un_bar * ct1 + ut_bar * ct2) + sg_ct3 * ke)

        if compute_channels:
            sp0 = dvc0 * rec0
            sp1 = dvc1 * rec1
            sp2 = dvc2 * rec2
            sp3 = dvc3 * rec3
            pi_bg[i] = 0.5 * (lbg0 * sp0 + lbg1 * sp1 + lbg2 * sp2 + lbg3 * sp3)
            pi_aa[i] = 0.5 * laa * (sp0 + sp1)
            pi_at[i] = 0.5 * lat * sp2

    return 0, fout, pi_bg, pi_aa, pi_at, m_max


def _prep_2d(left: np.ndarray, right: np.ndarray, normal: np.ndarray | tuple[float, float]):
    ul = np.ascontiguousarray(left, dtype=np.float64)
    ur = np.ascontiguousarray(right, dtype=np.float64)
    shape = ul.shape[:-1]
    n_arr = np.ascontiguousarray(normal, dtype=np.float64)
    if n_arr.ndim == 1:
        n2 = n_arr.reshape(1, 2)
        const_n = True
    else:
        n2 = np.ascontiguousarray(np.broadcast_to(n_arr, shape + (2,)).reshape(-1, 2), dtype=np.float64)
        const_n = False
    return ul.reshape(-1, 4), ur.reshape(-1, 4), n2, const_n, shape


def nb_unified_param_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray | tuple[float, float],
    gas: IdealGas,
    *,
    q_aa: float = Q_AA_DEFAULT,
    q_at: float = Q_AT_DEFAULT,
    beta_a: float = 0.55,
    c_tc: float = 0.20,
    return_channels: bool = False,
):
    ul, ur, n2, const_n, shape = _prep_2d(left, right, normal)
    rc, fout, pbg, paa, pat, mmax = _unified_es_param_loop(
        ul, ur, n2, const_n, float(gas.gamma),
        float(q_aa), float(q_at), float(beta_a), float(c_tc),
        bool(return_channels),
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_unified_param_flux")
    flux = fout.reshape(shape + (4,))
    if return_channels:
        return flux, {
            "pi_bg": pbg.reshape(shape),
            "pi_aa": paa.reshape(shape),
            "pi_at": pat.reshape(shape),
            "m_max": float(mmax),
        }
    return flux


def nb_tecno2_sg_param_flux(
    u0: np.ndarray,
    up1: np.ndarray,
    wm1: np.ndarray,
    w0: np.ndarray,
    wp1: np.ndarray,
    wp2: np.ndarray,
    normal: np.ndarray | tuple[float, float],
    gas: IdealGas,
    *,
    q_aa: float = Q_AA_DEFAULT,
    q_at: float = Q_AT_DEFAULT,
    alpha_sg: float = ALPHA_SG_DEFAULT,
    beta_a: float = 0.55,
    c_tc: float = 0.20,
    return_channels: bool = False,
):
    u0_c = np.ascontiguousarray(u0, dtype=np.float64)
    shape = u0_c.shape[:-1]
    n_arr = np.ascontiguousarray(normal, dtype=np.float64)
    if n_arr.ndim == 1:
        n2 = n_arr.reshape(1, 2)
        const_n = True
    else:
        n2 = np.ascontiguousarray(np.broadcast_to(n_arr, shape + (2,)).reshape(-1, 2), dtype=np.float64)
        const_n = False
    rc, fout, pbg, paa, pat, mmax = _tecno2_sg_param_loop(
        u0_c.reshape(-1, 4),
        np.ascontiguousarray(up1, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(wm1, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(w0, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(wp1, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(wp2, dtype=np.float64).reshape(-1, 4),
        n2,
        const_n,
        float(gas.gamma),
        float(q_aa),
        float(q_at),
        float(alpha_sg),
        float(beta_a),
        float(c_tc),
        bool(return_channels),
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_tecno2_sg_param_flux")
    flux = fout.reshape(shape + (4,))
    if return_channels:
        return flux, {
            "pi_bg": pbg.reshape(shape),
            "pi_aa": paa.reshape(shape),
            "pi_at": pat.reshape(shape),
            "m_max": float(mmax),
        }
    return flux


# =============================================================================
# 2. Machine-Precision Equivalence Check at Default (beta_a=0.55, c_tc=0.20)
# =============================================================================

def verify_param_kernels(gas: IdealGas) -> dict[str, float]:
    """Assert parameterized kernels match frozen kernels to < 1e-13 at (0.55, 0.20)."""
    rng = np.random.default_rng(20261206)
    shape = (24, 32)

    def _rand_u():
        prim = np.stack([
            rng.uniform(0.3, 12.0, shape),
            rng.uniform(-15.0, 25.0, shape),
            rng.uniform(-12.0, 12.0, shape),
            rng.uniform(0.3, 250.0, shape),
        ], axis=-1)
        return primitive_to_conservative(prim, gas)

    um1, u0, up1, up2 = _rand_u(), _rand_u(), _rand_u(), _rand_u()
    wm1, w0, wp1, wp2 = [entropy_variables(x, gas) for x in (um1, u0, up1, up2)]
    ang = rng.uniform(0.0, 2.0 * np.pi, shape)
    n_curv = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
    n_cart = np.array([1.0, 0.0])

    def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.max(np.abs(b)))
        return float(np.max(np.abs(a - b)) / (denom if denom > 0.0 else 1.0))

    errs: dict[str, float] = {}
    for tag, nvec in (("curv", n_curv), ("cart", n_cart)):
        f_ref, c_ref = nb_unified_flux(u0, up1, nvec, gas, q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, return_channels=True)
        f_new, c_new = nb_unified_param_flux(
            u0, up1, nvec, gas, q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, beta_a=0.55, c_tc=0.20, return_channels=True
        )
        errs[f"es_ac_{tag}_flux"] = _rel_err(f_new, f_ref)
        errs[f"es_ac_{tag}_pi_bg"] = _rel_err(c_new["pi_bg"], c_ref["pi_bg"])
        errs[f"es_ac_{tag}_pi_aa"] = _rel_err(c_new["pi_aa"], c_ref["pi_aa"])
        errs[f"es_ac_{tag}_pi_at"] = _rel_err(c_new["pi_at"], c_ref["pi_at"])

        ft_ref, ct_ref = nb_tecno2_sg_flux(
            u0, up1, wm1, w0, wp1, wp2, nvec, gas,
            q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, alpha_sg=ALPHA_SG_DEFAULT, limiter="minmod", return_channels=True,
        )
        ft_new, ct_new = nb_tecno2_sg_param_flux(
            u0, up1, wm1, w0, wp1, wp2, nvec, gas,
            q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, alpha_sg=ALPHA_SG_DEFAULT, beta_a=0.55, c_tc=0.20, return_channels=True,
        )
        errs[f"tecno2sg_{tag}_flux"] = _rel_err(ft_new, ft_ref)
        errs[f"tecno2sg_{tag}_pi_bg"] = _rel_err(ct_new["pi_bg"], ct_ref["pi_bg"])
        errs[f"tecno2sg_{tag}_pi_aa"] = _rel_err(ct_new["pi_aa"], ct_ref["pi_aa"])
        errs[f"tecno2sg_{tag}_pi_at"] = _rel_err(ct_new["pi_at"], ct_ref["pi_at"])

    for k, v in errs.items():
        assert v < 1.0e-13, f"Kernel equivalence failed on {k}: {v:.3e} >= 1e-13"
    return errs


# =============================================================================
# 3. Benchmark (a): Quirk (1994) 400x20 Mach-6 Perturbed Duct (delta_y=1e-3)
# =============================================================================

def _run_quirk_param(beta_a: float, c_tc: float, gas: IdealGas) -> dict[str, object]:
    nx, ny = 400, 20
    delta_y = 1.0e-3
    final_time = 55.0
    cfl = 0.35
    x0 = 20.0
    band_half_width = 12.0

    mesh = quirk_1994_mesh(nx=nx, ny=ny, xlim=(0.0, float(nx)), ylim=(0.0, float(ny)), delta_y=delta_y)
    gcl_error = float(mesh.max_gcl_error())
    pre, post, shock_speed = moving_shock_states(6.0, gas)
    xc = mesh.cell_centers[..., 0]
    prim0 = np.broadcast_to(pre, (ny, nx, 4)).copy()
    prim0[xc <= x0] = post
    state = primitive_to_conservative(prim0, gas)
    bcs = BoundarySet(Boundary("inflow", post), Boundary("outflow"), Boundary("slip_wall"), Boundary("slip_wall"))

    areas = mesh.areas[..., None]
    xi_len = mesh.xi_face_lengths
    eta_len = mesh.eta_face_lengths

    def _stage_rhs(st_in: np.ndarray, x_s_ref: float):
        xi_l, xi_r, eta_l, eta_r = _assemble_face_pairs(st_in, mesh, bcs, gas)
        xi_f, xi_ch = nb_unified_param_flux(
            xi_l, xi_r, mesh.xi_face_normals, gas,
            q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, beta_a=beta_a, c_tc=c_tc, return_channels=True,
        )
        eta_f, eta_ch = nb_unified_param_flux(
            eta_l, eta_r, mesh.eta_face_normals, gas,
            q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, beta_a=beta_a, c_tc=c_tc, return_channels=True,
        )
        xi_fl = xi_f * xi_len[..., None]
        eta_fl = eta_f * eta_len[..., None]
        rhs = -(xi_fl[:, 1:] - xi_fl[:, :-1] + eta_fl[1:, :] - eta_fl[:-1, :]) / areas

        xi_mask = np.abs(mesh.xi_face_centers[..., 0] - x_s_ref) <= band_half_width
        eta_mask = np.abs(mesh.eta_face_centers[..., 0] - x_s_ref) <= band_half_width
        dot_bg = float(np.sum(xi_len * xi_ch["pi_bg"]) + np.sum(eta_len * eta_ch["pi_bg"]))
        dot_aa = float(np.sum(xi_len * xi_ch["pi_aa"]) + np.sum(eta_len * eta_ch["pi_aa"]))
        dot_at = float(np.sum(xi_len * xi_ch["pi_at"]) + np.sum(eta_len * eta_ch["pi_at"]))
        dot_at_shock = float(
            np.sum(xi_len[xi_mask] * xi_ch["pi_at"][xi_mask])
            + np.sum(eta_len[eta_mask] * eta_ch["pi_at"][eta_mask])
        )
        neg_f = (
            int(np.count_nonzero(xi_ch["pi_bg"] < -1.0e-14))
            + int(np.count_nonzero(xi_ch["pi_aa"] < -1.0e-14))
            + int(np.count_nonzero(xi_ch["pi_at"] < -1.0e-14))
            + int(np.count_nonzero(eta_ch["pi_bg"] < -1.0e-14))
            + int(np.count_nonzero(eta_ch["pi_aa"] < -1.0e-14))
            + int(np.count_nonzero(eta_ch["pi_at"] < -1.0e-14))
        )
        return rhs, (dot_bg, dot_aa, dot_at, dot_at_shock, neg_f)

    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    rejections = 0
    dt_try: float | None = None
    e_bg = 0.0
    e_aa = 0.0
    e_at = 0.0
    e_at_shock = 0.0
    neg_faces = 0
    status = "COMPLETED"

    while t < final_time - 1.0e-12 and steps < 25000:
        dt_cap = min(structured_curvilinear_timestep(state, mesh, gas, cfl), final_time - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        accepted = False
        for trial_idx in range(20):
            try:
                r0, d0 = _stage_rhs(state, x0 + shock_speed * t)
                u1 = state + dt * r0
                if not nb_is_physical(u1, gas):
                    dt *= 0.5
                    continue
                r1, d1 = _stage_rhs(u1, x0 + shock_speed * (t + dt))
                u2 = 0.75 * state + 0.25 * (u1 + dt * r1)
                if not nb_is_physical(u2, gas):
                    dt *= 0.5
                    continue
                r2, d2 = _stage_rhs(u2, x0 + shock_speed * (t + 0.5 * dt))
                u3 = (state + 2.0 * (u2 + dt * r2)) / 3.0
                if not nb_is_physical(u3, gas):
                    dt *= 0.5
                    continue
                state = u3
                w0, w1, w2 = SSPRK3_W
                e_bg += dt * (w0 * d0[0] + w1 * d1[0] + w2 * d2[0])
                e_aa += dt * (w0 * d0[1] + w1 * d1[1] + w2 * d2[1])
                e_at += dt * (w0 * d0[2] + w1 * d1[2] + w2 * d2[2])
                e_at_shock += dt * (w0 * d0[3] + w1 * d1[3] + w2 * d2[3])
                neg_faces += d0[4] + d1[4] + d2[4]
                rejections += trial_idx
                dt_try = 1.25 * dt
                accepted = True
                break
            except Exception:
                dt *= 0.5
        if not accepted:
            status = "POSITIVITY_BREAKDOWN"
            break
        t += dt
        steps += 1

    wall_s = time.perf_counter() - t0
    m = quirk_front_metrics(state, mesh, gas, pre, post)
    e_tot = e_bg + e_aa + e_at
    lam_s_pct = 100.0 * e_at_shock / e_at if e_at > 1.0e-30 else float("nan")
    e_at_pct = 100.0 * e_at / e_tot if e_tot > 1.0e-30 else float("nan")

    row = {
        "benchmark": "quirk_400x20_dy1e-3",
        "scheme": "ES-Ac",
        "mach": 6.0,
        "beta_a": beta_a,
        "c_tc": c_tc,
        "is_default": (beta_a == 0.55 and c_tc == 0.20),
        "status": status,
        "steps": steps,
        "rejections": rejections,
        "gcl_error": gcl_error,
        "delta_y_rho": m["y_span_rho"],
        "max_abs_v": m["max_abs_v"],
        "front_rms_cells": m["front_rms_cells"],
        "Ws_cells": m["shock_width_10_90_cells"],
        "rho_min": m["rho_min"],
        "W_u_cells": "",
        "W_rho_cells": "",
        "L1_rho": "",
        "L1_u_norm": "",
        "E_bg": e_bg,
        "E_aa": e_aa,
        "E_at": e_at,
        "E_tot": e_tot,
        "E_at_pct": e_at_pct,
        "Lambda_s_pct": lam_s_pct,
        "max_eps_sd": "",
        "neg_faces": neg_faces,
        "wall_s": wall_s,
    }
    print(
        f"  [Quirk 400x20 (ba={beta_a:.2f}, Ctc={c_tc:.2f})] {status} "
        f"dy_rho={row['delta_y_rho']:.4e} max|v|={row['max_abs_v']:.3e} "
        f"RMS={row['front_rms_cells']:.3e} Ws={row['Ws_cells']:.3f} "
        f"E_tot={e_tot:.2f} E_at={e_at:.3e} Ls={lam_s_pct:.4f}% "
        f"steps={steps} rej={rejections} neg={neg_faces} ({wall_s:.2f}s)",
        flush=True,
    )
    return row


# =============================================================================
# 4. Benchmark (b): Isolated Grid-Aligned Slip Line (8x64, M_s in {3.0, 6.0})
# =============================================================================

def _slip_rhs_param(
    state: np.ndarray,
    mesh: CartesianMesh,
    bcs: BoundarySet,
    gas: IdealGas,
    scheme: str,
    beta_a: float,
    c_tc: float,
):
    nx_vec = np.array([1.0, 0.0])
    ny_vec = np.array([0.0, 1.0])
    dx, dy = mesh.dx, mesh.dy

    if scheme == "TeCNO-2-SG":
        pad = with_two_ghost_layers(state, bcs, gas)
        w = entropy_variables(pad, gas)
        fx, chx = nb_tecno2_sg_param_flux(
            pad[2:-2, 1:-2], pad[2:-2, 2:-1],
            w[2:-2, :-3], w[2:-2, 1:-2], w[2:-2, 2:-1], w[2:-2, 3:],
            nx_vec, gas,
            q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, alpha_sg=ALPHA_SG_DEFAULT,
            beta_a=beta_a, c_tc=c_tc, return_channels=True,
        )
        fy, chy = nb_tecno2_sg_param_flux(
            pad[1:-2, 2:-2], pad[2:-1, 2:-2],
            w[:-3, 2:-2], w[1:-2, 2:-2], w[2:-1, 2:-2], w[3:, 2:-2],
            ny_vec, gas,
            q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, alpha_sg=ALPHA_SG_DEFAULT,
            beta_a=beta_a, c_tc=c_tc, return_channels=True,
        )
        wc = w[2:-2, 2:-2]
    elif scheme == "ES-Ac":
        pad = with_ghost_cells(state, bcs, gas)
        fx, chx = nb_unified_param_flux(
            pad[1:-1, :-1], pad[1:-1, 1:], nx_vec, gas,
            q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, beta_a=beta_a, c_tc=c_tc, return_channels=True,
        )
        fy, chy = nb_unified_param_flux(
            pad[:-1, 1:-1], pad[1:, 1:-1], ny_vec, gas,
            q_aa=Q_AA_DEFAULT, q_at=Q_AT_DEFAULT, beta_a=beta_a, c_tc=c_tc, return_channels=True,
        )
        wc = entropy_variables(state, gas)
    else:
        raise ValueError(f"Unknown slip scheme: {scheme!r}")

    rhs = -(fx[:, 1:] - fx[:, :-1]) / dx - (fy[1:, :] - fy[:-1, :]) / dy
    g_rate = float(np.sum(dx * dy * np.sum(wc * rhs, axis=-1)))
    pbg_x, paa_x, pat_x = chx["pi_bg"][:, :-1], chx["pi_aa"][:, :-1], chx["pi_at"][:, :-1]
    pbg_y, paa_y, pat_y = chy["pi_bg"][:-1, :], chy["pi_aa"][:-1, :], chy["pi_at"][:-1, :]
    d_bg = float(dy * np.sum(pbg_x) + dx * np.sum(pbg_y))
    d_aa = float(dy * np.sum(paa_x) + dx * np.sum(paa_y))
    d_at = float(dy * np.sum(pat_x) + dx * np.sum(pat_y))
    d_tot = d_bg + d_aa + d_at
    eps_sd = abs(g_rate + d_tot) / (abs(g_rate) + abs(d_tot) + 1.0e-30)
    neg_f = (
        int(np.count_nonzero(pbg_x < -1.0e-14))
        + int(np.count_nonzero(paa_x < -1.0e-14))
        + int(np.count_nonzero(pat_x < -1.0e-14))
        + int(np.count_nonzero(pbg_y < -1.0e-14))
        + int(np.count_nonzero(paa_y < -1.0e-14))
        + int(np.count_nonzero(pat_y < -1.0e-14))
    )
    return rhs, (d_bg, d_aa, d_at, d_tot, eps_sd, neg_f)


def _width_cells(arr: np.ndarray) -> float:
    def _c(val: float) -> float:
        idx = np.flatnonzero((arr[:-1] - val) * (arr[1:] - val) <= 0.0)
        if idx.size == 0:
            return float("nan")
        k = int(idx[0])
        d = arr[k + 1] - arr[k]
        return float(k + (val - arr[k]) / d) if d != 0.0 else float(k)

    c10, c90 = _c(0.1), _c(0.9)
    return float(abs(c90 - c10)) if np.isfinite(c10) and np.isfinite(c90) else 0.0


def _run_slip_param(mach: float, scheme: str, beta_a: float, c_tc: float, gas: IdealGas) -> dict[str, object]:
    nx, ny = 8, 64
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 0.125), ylim=(0.0, 1.0))
    bcs = BoundarySet(Boundary("periodic"), Boundary("periodic"), Boundary("periodic"), Boundary("periodic"))
    y = (np.arange(ny) + 0.5) * mesh.dy
    a1 = float(np.sqrt(gas.gamma))
    u_slip = mach * a1
    t_final = 0.5 / a1
    cfl = 0.15 if mach >= 5.0 else 0.25

    inner = np.abs(y - 0.5) < 0.25
    prim0 = np.zeros((ny, nx, 4), dtype=np.float64)
    prim0[..., 0] = np.where(inner[:, None], 2.0, 1.0)
    prim0[..., 1] = np.where(inner[:, None], 0.0, u_slip)
    prim0[..., 2] = 0.0
    prim0[..., 3] = 1.0
    st = primitive_to_conservative(prim0, gas)

    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    rejections = 0
    dt_try: float | None = None
    e_bg = 0.0
    e_aa = 0.0
    e_at = 0.0
    e_tot = 0.0
    max_eps_sd = 0.0
    neg_faces = 0
    status = "COMPLETED"

    while t < t_final - 1.0e-12:
        dt_cap = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, cfl), t_final - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        accepted = False
        for _ in range(20):
            try:
                r1, d1 = _slip_rhs_param(st, mesh, bcs, gas, scheme, beta_a, c_tc)
                u1 = st + dt * r1
                if not nb_is_physical(u1, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                r2, d2 = _slip_rhs_param(u1, mesh, bcs, gas, scheme, beta_a, c_tc)
                u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                if not nb_is_physical(u2, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                r3, d3 = _slip_rhs_param(u2, mesh, bcs, gas, scheme, beta_a, c_tc)
                u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                if not nb_is_physical(u3, gas):
                    dt *= 0.5
                    rejections += 1
                    continue
                st = u3
                t += dt
                steps += 1
                dt_try = min(dt_cap, 1.25 * dt)
                accepted = True
                for wi, di in zip(SSPRK3_W, (d1, d2, d3)):
                    e_bg += dt * wi * di[0]
                    e_aa += dt * wi * di[1]
                    e_at += dt * wi * di[2]
                    e_tot += dt * wi * di[3]
                    max_eps_sd = max(max_eps_sd, di[4])
                    neg_faces += di[5]
                break
            except Exception:
                dt *= 0.5
                rejections += 1
        if not accepted:
            status = "POSITIVITY_BREAKDOWN"
            break

    wall_s = time.perf_counter() - t0
    prim = conservative_to_primitive(st, gas)
    rho_prof = prim[:, 0, 0]
    u_prof = prim[:, 0, 1]
    max_abs_v = float(np.max(np.abs(prim[..., 2])))
    rho_min = float(np.min(prim[..., 0]))
    l1_rho = float(np.mean(np.abs(rho_prof - prim0[:, 0, 0])))
    l1_u_norm = float(np.mean(np.abs(u_prof - prim0[:, 0, 1])) / u_slip)
    half = ny // 2
    w_rho = _width_cells((rho_prof[:half] - 1.0) / 1.0)
    w_u = _width_cells((u_slip - u_prof[:half]) / u_slip)
    e_at_pct = 100.0 * e_at / e_tot if e_tot > 1.0e-30 else 0.0

    row = {
        "benchmark": "isolated_slip_8x64",
        "scheme": scheme,
        "mach": mach,
        "beta_a": beta_a,
        "c_tc": c_tc,
        "is_default": (beta_a == 0.55 and c_tc == 0.20),
        "status": status,
        "steps": steps,
        "rejections": rejections,
        "gcl_error": "",
        "delta_y_rho": "",
        "max_abs_v": max_abs_v,
        "front_rms_cells": "",
        "Ws_cells": "",
        "rho_min": rho_min,
        "W_u_cells": w_u,
        "W_rho_cells": w_rho,
        "L1_rho": l1_rho,
        "L1_u_norm": l1_u_norm,
        "E_bg": e_bg,
        "E_aa": e_aa,
        "E_at": e_at,
        "E_tot": e_tot,
        "E_at_pct": e_at_pct,
        "Lambda_s_pct": "",
        "max_eps_sd": max_eps_sd,
        "neg_faces": neg_faces,
        "wall_s": wall_s,
    }
    print(
        f"  [Slip M={mach:.1f} {scheme:10s} (ba={beta_a:.2f}, Ctc={c_tc:.2f})] {status} "
        f"W_u={w_u:5.2f}c W_rho={w_rho:5.2f}c L1_rho={l1_rho:.4e} L1_u={l1_u_norm:.4e} "
        f"E_tot={e_tot:.4e} E_at%={e_at_pct:.2f}% eps_sd={max_eps_sd:.2e} neg={neg_faces} ({wall_s:.2f}s)",
        flush=True,
    )
    return row


# =============================================================================
# 5. Anchor Cross-Check Against Published CSVs
# =============================================================================

def _verify_anchor_against_published(rows: list[dict[str, object]]) -> None:
    wp3a_csv = (
        ROOT
        / "experiments"
        / "jcp_revision_v2"
        / "wp3_multidim_robustness"
        / "wp3a_quirk"
        / "outputs"
        / "wp3a_quirk1994_summary.csv"
    )
    part2a_csv = (
        Path(__file__).resolve().parent
        / "outputs"
        / "dim2_shear_kh"
        / "part2a_isolated_slip_contact.csv"
    )

    print("\n=== ANCHOR CONSISTENCY CHECK AT (beta_a=0.55, C_tc=0.20) ===", flush=True)

    # Check Quirk 400x20 D_u anchor against wp3a_quirk1994_summary.csv
    if wp3a_csv.exists():
        with wp3a_csv.open("r", encoding="utf-8", newline="") as f:
            wp3a_rows = list(csv.DictReader(f))
        ref_q = next(
            r for r in wp3a_rows
            if r["grid"] == "400x20" and abs(float(r["delta_y"]) - 1e-3) < 1e-12 and r["label"] == "D_u"
        )
        cur_q = next(
            r for r in rows
            if r["benchmark"] == "quirk_400x20_dy1e-3" and r["is_default"]
        )
        checks_q = [
            ("delta_y_rho", float(cur_q["delta_y_rho"]), float(ref_q["y_span_rho"])),
            ("max_abs_v", float(cur_q["max_abs_v"]), float(ref_q["max_abs_v"])),
            ("front_rms_cells", float(cur_q["front_rms_cells"]), float(ref_q["front_rms_cells"])),
            ("Ws_cells", float(cur_q["Ws_cells"]), float(ref_q["shock_width_10_90_cells"])),
            ("E_tot", float(cur_q["E_tot"]), float(ref_q["E_total"])),
            ("E_at", float(cur_q["E_at"]), float(ref_q["E_at"])),
            ("Lambda_s_pct", float(cur_q["Lambda_s_pct"]), 100.0 * float(ref_q["front_localization_Lambda_s"])),
        ]
        for name, val, ref in checks_q:
            rel = abs(val - ref) / (abs(ref) if abs(ref) > 0 else 1.0)
            tol = 1.0e-7 if name == "front_rms_cells" else 1.0e-10
            print(f"  [Quirk anchor {name:16s}] cur={val:.12g} ref={ref:.12g} rel_err={rel:.3e}", flush=True)
            assert rel < tol, f"Quirk anchor mismatch on {name}: cur={val}, ref={ref}, rel={rel}"
        assert int(cur_q["steps"]) == int(ref_q["steps"]), (
            f"Quirk step count mismatch: {cur_q['steps']} vs {ref_q['steps']}"
        )
        assert int(cur_q["rejections"]) == int(ref_q["rejected_trials"]), (
            f"Quirk rejection mismatch: {cur_q['rejections']} vs {ref_q['rejected_trials']}"
        )

    # Check Isolated Slip Line anchor against part2a_isolated_slip_contact.csv
    if part2a_csv.exists():
        with part2a_csv.open("r", encoding="utf-8", newline="") as f:
            p2a_rows = list(csv.DictReader(f))
        for mach in (3.0, 6.0):
            for scheme in ("ES-Ac", "TeCNO-2-SG"):
                ref_s = next(
                    r for r in p2a_rows
                    if abs(float(r["mach"]) - mach) < 1e-12 and r["scheme"] == scheme
                )
                cur_s = next(
                    r for r in rows
                    if r["benchmark"] == "isolated_slip_8x64"
                    and abs(float(r["mach"]) - mach) < 1e-12
                    and r["scheme"] == scheme
                    and r["is_default"]
                )
                checks_s = [
                    ("W_u_cells", float(cur_s["W_u_cells"]), float(ref_s["width_u_cells"])),
                    ("W_rho_cells", float(cur_s["W_rho_cells"]), float(ref_s["width_rho_cells"])),
                    ("L1_rho", float(cur_s["L1_rho"]), float(ref_s["L1_rho"])),
                    ("L1_u_norm", float(cur_s["L1_u_norm"]), float(ref_s["L1_u_rel"])),
                    ("E_tot", float(cur_s["E_tot"]), float(ref_s["E_total"])),
                    ("E_at", float(cur_s["E_at"]), float(ref_s["E_at"])),
                ]
                for name, val, ref in checks_s:
                    rel = abs(val - ref) / (abs(ref) if abs(ref) > 0 else 1.0)
                    print(
                        f"  [Slip M={mach:.0f} {scheme:10s} {name:12s}] "
                        f"cur={val:.12g} ref={ref:.12g} rel_err={rel:.3e}",
                        flush=True,
                    )
                    assert rel < 1.0e-12, (
                        f"Slip anchor mismatch on M={mach} {scheme} {name}: cur={val}, ref={ref}, rel={rel}"
                    )


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    gas = IdealGas(1.4)
    t_all = time.perf_counter()

    print("=== STEP 0: MACHINE-PRECISION KERNEL VERIFICATION AT (0.55, 0.20) ===", flush=True)
    errs = verify_param_kernels(gas)
    for k, v in errs.items():
        print(f"  {k:26s}: {v:.3e}", flush=True)
    print("  [PASS] All parameterized kernels match frozen kernels to < 1e-13.", flush=True)

    rows: list[dict[str, object]] = []

    print("\n=== PART A: QUIRK (1994) 400x20 MACH-6 PERTURBED DUCT (delta_y=1e-3, ES-Ac) ===", flush=True)
    for beta_a, c_tc in PARAM_PAIRS:
        rows.append(_run_quirk_param(beta_a, c_tc, gas))

    print("\n=== PART B: ISOLATED GRID-ALIGNED SLIP LINE (8x64, a1*tf=0.5, M_s in {3, 6}) ===", flush=True)
    for mach in (3.0, 6.0):
        for scheme in ("ES-Ac", "TeCNO-2-SG"):
            for beta_a, c_tc in PARAM_PAIRS:
                rows.append(_run_slip_param(mach, scheme, beta_a, c_tc, gas))

    out_csv = OUT_DIR / "part5d_bg_kernel_sensitivity.csv"
    _write_csv(out_csv, rows)
    print(f"\nSaved {len(rows)} rows -> {out_csv}", flush=True)

    _verify_anchor_against_published(rows)
    print(f"\n[DONE] Background-kernel sensitivity sweep complete in {time.perf_counter() - t_all:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
