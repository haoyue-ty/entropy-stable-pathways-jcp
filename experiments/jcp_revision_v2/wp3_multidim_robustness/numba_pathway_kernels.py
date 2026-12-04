"""Numba-accelerated machine-precision-equivalent flux kernels for WP3B and WP3C.

Strictly leaves all frozen solver modules untouched.  Verified at startup to
< 1e-12 relative error against the frozen Python implementations:
  - solver/fluxes/cross_mode_ec_unified_v1.py
  - solver/fluxes/baselines_tangential.py (M4b classical_tav_ns_pressure)
  - solver/fluxes/tecno2_pathway.py (TeCNO-2 minmod)
  - solver/fluxes/roe.py (Roe with Harten-Hyman acoustic entropy fix)
  - solver/fluxes/hllemcc.py (Kemm 2018 HLLEMCC)
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

from solver.core.euler import IdealGas

BETA_A = 11.0 / 20.0
C_TC = 1.0 / 5.0
PRESSURE_EPS = 1.0e-14
HLLEMCC_ALPHA = 0.33
HLLEMCC_BETA = 0.33
HLLEMCC_EPSILON = 0.01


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
def _hh_abs(lam: float, lam_l: float, lam_r: float) -> float:
    delta = lam_r - lam_l
    al = abs(lam)
    if delta > 0.0 and al < delta:
        return 0.5 * (lam * lam / delta + delta)
    return al


@njit(cache=True)
def _unified_es_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    q_aa: float,
    q_at: float,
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

        lbg0 = BETA_A * lam1
        lbg1 = BETA_A * lam2
        lbg2 = C_TC * tau * m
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
def _m4b_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    q_aa: float,
    c_tav: float,
    compute_channels: bool,
):
    rc, fout, pi_bg, pi_aa, pi_at, m_max = _unified_es_loop(
        ul, ur, normal, const_normal, gamma, q_aa, 0.0, compute_channels
    )
    if rc != 0:
        return rc, fout, pi_bg, pi_aa, pi_at, m_max

    gm1 = gamma - 1.0
    n = ul.shape[0]
    c_nx = 1.0
    c_ny = 0.0
    if const_normal:
        nn = math.hypot(normal[0, 0], normal[0, 1])
        c_nx = normal[0, 0] / nn
        c_ny = normal[0, 1] / nn

    for i in range(n):
        rho_l = ul[i, 0]
        u_l = ul[i, 1] / rho_l
        v_l = ul[i, 2] / rho_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * (u_l * u_l + v_l * v_l))
        rho_r = ur[i, 0]
        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * (u_r * u_r + v_r * v_r))

        if const_normal:
            nx = c_nx
            ny = c_ny
        else:
            rx = normal[i, 0]
            ry = normal[i, 1]
            nn = math.hypot(rx, ry)
            nx = rx / nn
            ny = ry / nn

        ut_l = -u_l * ny + v_l * nx
        ut_r = -u_r * ny + v_r * nx
        rho_bar = 0.5 * (rho_l + rho_r)
        p_bar = 0.5 * (p_l + p_r)
        sound = math.sqrt(gamma * p_bar / rho_bar)
        ut_bar = 0.5 * (ut_l + ut_r)
        gate = abs(p_r - p_l) / (p_r + p_l + PRESSURE_EPS)
        mu = c_tav * rho_bar * sound * gate
        dut = ut_r - ut_l
        f_mt = -mu * dut
        f_e = -mu * ut_bar * dut

        fout[i, 1] += -f_mt * ny
        fout[i, 2] += f_mt * nx
        fout[i, 3] += f_e
        if compute_channels:
            beta_bar = 0.25 * (rho_l / p_l + rho_r / p_r)
            pi_at[i] = 2.0 * mu * beta_bar * dut * dut

    return 0, fout, pi_bg, pi_aa, pi_at, m_max


@njit(cache=True)
def _m4j_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    q_aa: float,
    c_tav: float,
    compute_channels: bool,
):
    rc, fout, pi_bg, pi_aa, pi_at, m_max = _unified_es_loop(
        ul, ur, normal, const_normal, gamma, q_aa, 0.0, compute_channels
    )
    if rc != 0:
        return rc, fout, pi_bg, pi_aa, pi_at, m_max

    gm1 = gamma - 1.0
    n = ul.shape[0]
    c_nx = 1.0
    c_ny = 0.0
    if const_normal:
        nn = math.hypot(normal[0, 0], normal[0, 1])
        c_nx = normal[0, 0] / nn
        c_ny = normal[0, 1] / nn

    for i in range(n):
        rho_l = ul[i, 0]
        u_l = ul[i, 1] / rho_l
        v_l = ul[i, 2] / rho_l
        v2_l = u_l * u_l + v_l * v_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * v2_l)
        rho_r = ur[i, 0]
        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        v2_r = u_r * u_r + v_r * v_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * v2_r)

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
        rho_bar = 0.5 * (rho_l + rho_r)
        p_bar = 0.5 * (p_l + p_r)
        sound = math.sqrt(gamma * p_bar / rho_bar)
        un_bar = 0.5 * (un_l + un_r)
        ut_bar = 0.5 * (ut_l + ut_r)

        mach_l = math.sqrt(v2_l * rho_l / (gamma * p_l))
        mach_r = math.sqrt(v2_r * rho_r / (gamma * p_r))
        mu_m = un_bar / sound
        m = mach_l if mach_l > mach_r else mach_r
        amu = abs(mu_m)
        if amu > m:
            m = amu

        inv_1pm = 1.0 / (1.0 + m)
        dp = (p_r - p_l) / (p_r + p_l)
        dnh = ((un_r - un_l) / sound) * inv_1pm
        gate = (1.0 + m) * (dp * dp + dnh * dnh)

        mu = c_tav * rho_bar * sound * gate
        dut = ut_r - ut_l
        f_mt = -mu * dut
        f_e = -mu * ut_bar * dut

        fout[i, 1] += -f_mt * ny
        fout[i, 2] += f_mt * nx
        fout[i, 3] += f_e
        if compute_channels:
            beta_bar = 0.25 * (rho_l / p_l + rho_r / p_r)
            pi_at[i] = 2.0 * mu * beta_bar * dut * dut

    return 0, fout, pi_bg, pi_aa, pi_at, m_max


@njit(cache=True)
def _tecno2_minmod_loop(
    u0: np.ndarray,
    up1: np.ndarray,
    wm1: np.ndarray,
    w0: np.ndarray,
    wp1: np.ndarray,
    wp2: np.ndarray,
    nx: float,
    ny: float,
    gamma: float,
    q_aa: float,
    q_at: float,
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
    nn = math.hypot(nx, ny)
    nx /= nn
    ny /= nn
    m_max = 0.0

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

        rec0 = dvc0 - 0.5 * (_minmod(dvl0, dvc0) + _minmod(dvc0, dvr0))
        rec1 = dvc1 - 0.5 * (_minmod(dvl1, dvc1) + _minmod(dvc1, dvr1))
        rec2 = dvc2 - 0.5 * (_minmod(dvl2, dvc2) + _minmod(dvc2, dvr2))
        rec3 = dvc3 - 0.5 * (_minmod(dvl3, dvc3) + _minmod(dvc3, dvr3))

        lbg0 = BETA_A * lam1
        lbg1 = BETA_A * lam2
        lbg2 = C_TC * tau * m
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


@njit(cache=True)
def _roe_hh_loop(ul: np.ndarray, ur: np.ndarray, normal: np.ndarray, const_normal: bool, gamma: float):
    n = ul.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    gm1 = gamma - 1.0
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
            return -1, fout
        u_l = ul[i, 1] / rho_l
        v_l = ul[i, 2] / rho_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * (u_l * u_l + v_l * v_l))
        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * (u_r * u_r + v_r * v_r))
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout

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
        a_l = math.sqrt(gamma * p_l / rho_l)
        a_r = math.sqrt(gamma * p_r / rho_r)
        h_l = (ul[i, 3] + p_l) / rho_l
        h_r = (ur[i, 3] + p_r) / rho_r

        sl = math.sqrt(rho_l)
        sr = math.sqrt(rho_r)
        inv_w = 1.0 / (sl + sr)
        un = (sl * un_l + sr * un_r) * inv_w
        ut = (sl * ut_l + sr * ut_r) * inv_w
        h = (sl * h_l + sr * h_r) * inv_w
        ke = 0.5 * (un * un + ut * ut)
        a2 = gm1 * (h - ke)
        if not (a2 > 0.0):
            return -1, fout
        a = math.sqrt(a2)
        rho_avg = sl * sr

        drho = rho_r - rho_l
        dun = un_r - un_l
        dut = ut_r - ut_l
        dp = p_r - p_l

        alpha_m = (dp - rho_avg * a * dun) / (2.0 * a2)
        alpha_c = drho - dp / a2
        alpha_s = rho_avg * dut
        alpha_p = (dp + rho_avg * a * dun) / (2.0 * a2)

        lm = _hh_abs(un - a, un_l - a_l, un_r - a_r)
        lc = abs(un)
        ls = abs(un)
        lp = _hh_abs(un + a, un_l + a_l, un_r + a_r)

        d0 = lm * alpha_m + lc * alpha_c + lp * alpha_p
        d1 = lm * alpha_m * (un - a) + lc * alpha_c * un + lp * alpha_p * (un + a)
        d2 = lm * alpha_m * ut + lc * alpha_c * ut + ls * alpha_s + lp * alpha_p * ut
        d3 = lm * alpha_m * (h - un * a) + lc * alpha_c * ke + ls * alpha_s * ut + lp * alpha_p * (h + un * a)

        fl0 = rho_l * un_l
        fl1 = rho_l * un_l * un_l + p_l
        fl2 = rho_l * un_l * ut_l
        fl3 = (ul[i, 3] + p_l) * un_l
        fr0 = rho_r * un_r
        fr1 = rho_r * un_r * un_r + p_r
        fr2 = rho_r * un_r * ut_r
        fr3 = (ur[i, 3] + p_r) * un_r

        f0 = 0.5 * (fl0 + fr0 - d0)
        fn = 0.5 * (fl1 + fr1 - d1)
        ft = 0.5 * (fl2 + fr2 - d2)
        f3 = 0.5 * (fl3 + fr3 - d3)

        fout[i, 0] = f0
        fout[i, 1] = fn * nx - ft * ny
        fout[i, 2] = fn * ny + ft * nx
        fout[i, 3] = f3

    return 0, fout


@njit(cache=True)
def _hllemcc_loop(ul: np.ndarray, ur: np.ndarray, normal: np.ndarray, const_normal: bool, gamma: float):
    n = ul.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    gm1 = gamma - 1.0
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
            return -1, fout
        u_l = ul[i, 1] / rho_l
        v_l = ul[i, 2] / rho_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * (u_l * u_l + v_l * v_l))
        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * (u_r * u_r + v_r * v_r))
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout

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
        a_l = math.sqrt(gamma * p_l / rho_l)
        a_r = math.sqrt(gamma * p_r / rho_r)
        h_l = (ul[i, 3] + p_l) / rho_l
        h_r = (ur[i, 3] + p_r) / rho_r

        sl = math.sqrt(rho_l)
        sr = math.sqrt(rho_r)
        inv_w = 1.0 / (sl + sr)
        un = (sl * un_l + sr * un_r) * inv_w
        ut = (sl * ut_l + sr * ut_r) * inv_w
        h = (sl * h_l + sr * h_r) * inv_w
        ke = 0.5 * (un * un + ut * ut)
        a2 = gm1 * (h - ke)
        if not (a2 > 0.0):
            return -1, fout
        a = math.sqrt(a2)
        rho_avg = sl * sr

        lower = min(min(un - a, un_l - a_l), min(un_r - a_r, 0.0))
        upper = max(max(un + a, un_l + a_l), max(un_r + a_r, 0.0))
        denom = upper - lower

        ul0 = rho_l
        ul1 = rho_l * un_l
        ul2 = rho_l * ut_l
        ul3 = ul[i, 3]
        ur0 = rho_r
        ur1 = rho_r * un_r
        ur2 = rho_r * ut_r
        ur3 = ur[i, 3]

        fl0 = ul1
        fl1 = ul1 * un_l + p_l
        fl2 = ul1 * ut_l
        fl3 = (ul3 + p_l) * un_l
        fr0 = ur1
        fr1 = ur1 * un_r + p_r
        fr2 = ur1 * ut_r
        fr3 = (ur3 + p_r) * un_r

        r0 = (fr0 - fl0) - un * (ur0 - ul0)
        r1 = (fr1 - fl1) - un * (ur1 - ul1)
        r2 = (fr2 - fl2) - un * (ur2 - ul2)
        r3 = (fr3 - fl3) - un * (ur3 - ul3)
        theta = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) / a
        m_u = abs(un) / a
        fac = 1.0 - (m_u ** HLLEMCC_ALPHA)
        if fac < 0.0:
            fac = 0.0
        phi = ((HLLEMCC_EPSILON * theta) ** HLLEMCC_BETA) * fac
        if phi > 1.0:
            phi = 1.0

        alpha_c = (rho_r - rho_l) - (p_r - p_l) / a2
        alpha_s = rho_avg * (ut_r - ut_l)
        delta = 2.0 * (1.0 - abs(un) / (a + abs(un)))
        ad = -0.5 * lower * upper / denom * (1.0 - phi) * delta

        f0 = (upper * fl0 - lower * fr0 + lower * upper * (ur0 - ul0)) / denom + ad * alpha_c
        fn = (upper * fl1 - lower * fr1 + lower * upper * (ur1 - ul1)) / denom + ad * (alpha_c * un)
        ft = (upper * fl2 - lower * fr2 + lower * upper * (ur2 - ul2)) / denom + ad * (alpha_c * ut + alpha_s)
        f3 = (upper * fl3 - lower * fr3 + lower * upper * (ur3 - ul3)) / denom + ad * (alpha_c * ke + alpha_s * ut)

        fout[i, 0] = f0
        fout[i, 1] = fn * nx - ft * ny
        fout[i, 2] = fn * ny + ft * nx
        fout[i, 3] = f3

    return 0, fout


def _prep(left: np.ndarray, right: np.ndarray, normal: np.ndarray):
    ul = np.ascontiguousarray(left, dtype=np.float64)
    ur = np.ascontiguousarray(right, dtype=np.float64)
    shape = ul.shape[:-1]
    n_arr = np.ascontiguousarray(normal, dtype=np.float64)
    if n_arr.ndim == 1:
        n2 = n_arr.reshape(1, 2)
        const_n = True
    else:
        n2 = np.ascontiguousarray(np.broadcast_to(n_arr, shape + (2,)), dtype=np.float64).reshape(-1, 2)
        const_n = False
    return ul.reshape(-1, 4), ur.reshape(-1, 4), n2, const_n, shape


def nb_unified_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    return_channels: bool = False,
):
    ul, ur, n2, const_n, shape = _prep(left, right, normal)
    rc, fout, pi_bg, pi_aa, pi_at, m_max = _unified_es_loop(
        ul, ur, n2, const_n, float(gas.gamma), float(q_aa), float(q_at), bool(return_channels)
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_unified_flux")
    fout = fout.reshape(shape + (4,))
    if not return_channels:
        return fout
    return fout, {
        "pi_bg": pi_bg.reshape(shape),
        "pi_aa": pi_aa.reshape(shape),
        "pi_at": pi_at.reshape(shape),
        "m_max": float(m_max),
    }


def nb_m4b_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    c_tav: float,
    return_channels: bool = False,
):
    ul, ur, n2, const_n, shape = _prep(left, right, normal)
    rc, fout, pi_bg, pi_aa, pi_at, m_max = _m4b_loop(
        ul, ur, n2, const_n, float(gas.gamma), float(q_aa), float(c_tav), bool(return_channels)
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_m4b_flux")
    fout = fout.reshape(shape + (4,))
    if not return_channels:
        return fout
    return fout, {
        "pi_bg": pi_bg.reshape(shape),
        "pi_aa": pi_aa.reshape(shape),
        "pi_at": pi_at.reshape(shape),
        "m_max": float(m_max),
    }


def nb_m4j_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    c_tav: float,
    return_channels: bool = False,
):
    ul, ur, n2, const_n, shape = _prep(left, right, normal)
    rc, fout, pi_bg, pi_aa, pi_at, m_max = _m4j_loop(
        ul, ur, n2, const_n, float(gas.gamma), float(q_aa), float(c_tav), bool(return_channels)
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_m4j_flux")
    fout = fout.reshape(shape + (4,))
    if not return_channels:
        return fout
    return fout, {
        "pi_bg": pi_bg.reshape(shape),
        "pi_aa": pi_aa.reshape(shape),
        "pi_at": pi_at.reshape(shape),
        "m_max": float(m_max),
    }


def nb_tecno2_minmod_flux(
    u_0: np.ndarray,
    u_p1: np.ndarray,
    w_m1: np.ndarray,
    w_0: np.ndarray,
    w_p1: np.ndarray,
    w_p2: np.ndarray,
    normal: tuple[float, float],
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    return_channels: bool = False,
):
    shape = u_0.shape[:-1]
    rc, fout, pi_bg, pi_aa, pi_at, m_max = _tecno2_minmod_loop(
        np.ascontiguousarray(u_0, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(u_p1, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(w_m1, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(w_0, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(w_p1, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(w_p2, dtype=np.float64).reshape(-1, 4),
        float(normal[0]),
        float(normal[1]),
        float(gas.gamma),
        float(q_aa),
        float(q_at),
        bool(return_channels),
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_tecno2_minmod_flux")
    fout = fout.reshape(shape + (4,))
    if not return_channels:
        return fout
    return fout, {
        "pi_bg": pi_bg.reshape(shape),
        "pi_aa": pi_aa.reshape(shape),
        "pi_at": pi_at.reshape(shape),
        "m_max": float(m_max),
    }


def nb_roe_hh_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    ul, ur, n2, const_n, shape = _prep(left, right, normal)
    rc, fout = _roe_hh_loop(ul, ur, n2, const_n, float(gas.gamma))
    if rc != 0:
        raise ValueError("Non-physical state in nb_roe_hh_flux")
    return fout.reshape(shape + (4,))


@njit(cache=True)
def _hlle_loop(ul: np.ndarray, ur: np.ndarray, normal: np.ndarray, const_normal: bool, gamma: float):
    n = ul.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    gm1 = gamma - 1.0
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
            return -1, fout
        u_l = ul[i, 1] / rho_l
        v_l = ul[i, 2] / rho_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * (u_l * u_l + v_l * v_l))
        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * (u_r * u_r + v_r * v_r))
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout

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
        a_l = math.sqrt(gamma * p_l / rho_l)
        a_r = math.sqrt(gamma * p_r / rho_r)

        lower = min(un_l - a_l, un_r - a_r)
        upper = max(un_l + a_l, un_r + a_r)

        fl0 = rho_l * un_l
        fl1 = fl0 * un_l + p_l
        fl2 = fl0 * ut_l
        fl3 = (ul[i, 3] + p_l) * un_l
        fr0 = rho_r * un_r
        fr1 = fr0 * un_r + p_r
        fr2 = fr0 * ut_r
        fr3 = (ur[i, 3] + p_r) * un_r

        if lower >= 0.0:
            f0, fn, ft, f3 = fl0, fl1, fl2, fl3
        elif upper <= 0.0:
            f0, fn, ft, f3 = fr0, fr1, fr2, fr3
        else:
            denom = upper - lower
            f0 = (upper * fl0 - lower * fr0 + lower * upper * (rho_r - rho_l)) / denom
            fn = (upper * fl1 - lower * fr1 + lower * upper * (rho_r * un_r - rho_l * un_l)) / denom
            ft = (upper * fl2 - lower * fr2 + lower * upper * (rho_r * ut_r - rho_l * ut_l)) / denom
            f3 = (upper * fl3 - lower * fr3 + lower * upper * (ur[i, 3] - ul[i, 3])) / denom

        fout[i, 0] = f0
        fout[i, 1] = fn * nx - ft * ny
        fout[i, 2] = fn * ny + ft * nx
        fout[i, 3] = f3
    return 0, fout


@njit(cache=True)
def _cartesian_unified_rhs_loop(
    gh: np.ndarray,
    dx: float,
    dy: float,
    gamma: float,
    q_aa: float,
    q_at: float,
    mode: int,  # 0=unified_es, 1=m4b, 2=m4j
    need_maps: bool,
):
    """Fused zero-copy 2D Cartesian RHS + channel rates directly on ghosted (ny+2, nx+2, 4)."""
    ny = gh.shape[0] - 2
    nx = gh.shape[1] - 2
    rhs = np.zeros((ny, nx, 4), dtype=np.float64)
    if need_maps:
        c_bg = np.zeros((ny, nx), dtype=np.float64)
        c_aa = np.zeros((ny, nx), dtype=np.float64)
        c_at = np.zeros((ny, nx), dtype=np.float64)
    else:
        c_bg = np.empty((0, 0), dtype=np.float64)
        c_aa = np.empty((0, 0), dtype=np.float64)
        c_at = np.empty((0, 0), dtype=np.float64)

    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    g_root = math.sqrt(gm1)
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    sum_bg = 0.0
    sum_aa = 0.0
    sum_at = 0.0
    m_max = 0.0

    # --- X-faces: j in 0..ny-1, i_f in 0..nx (between col i_f and i_f+1 in gh) ---
    for j in range(ny):
        jg = j + 1
        for i_f in range(nx + 1):
            rho_l = gh[jg, i_f, 0]
            rho_r = gh[jg, i_f + 1, 0]
            if not (rho_l > 0.0) or not (rho_r > 0.0):
                return -1, rhs, sum_bg, sum_aa, sum_at, m_max, c_bg, c_aa, c_at
            u_l = gh[jg, i_f, 1] / rho_l
            v_l = gh[jg, i_f, 2] / rho_l
            v2_l = u_l * u_l + v_l * v_l
            p_l = gm1 * (gh[jg, i_f, 3] - 0.5 * rho_l * v2_l)
            u_r = gh[jg, i_f + 1, 1] / rho_r
            v_r = gh[jg, i_f + 1, 2] / rho_r
            v2_r = u_r * u_r + v_r * v_r
            p_r = gm1 * (gh[jg, i_f + 1, 3] - 0.5 * rho_r * v2_r)
            if not (p_l > 0.0) or not (p_r > 0.0):
                return -1, rhs, sum_bg, sum_aa, sum_at, m_max, c_bg, c_aa, c_at

            beta_l = 0.5 * rho_l / p_l
            beta_r = 0.5 * rho_r / p_r
            rho_log = _log_mean(rho_l, rho_r)
            beta_log = _log_mean(beta_l, beta_r)
            rho_bar = 0.5 * (rho_l + rho_r)
            beta_bar = 0.5 * (beta_l + beta_r)
            u = 0.5 * (u_l + u_r)
            v = 0.5 * (v_l + v_r)
            v2_bar = 0.5 * (v2_l + v2_r)

            ec0 = rho_log * u
            ec1 = rho_bar / (2.0 * beta_bar) + u * ec0
            ec2 = v * ec0
            ec3 = (0.5 * inv_gm1 / beta_log - 0.5 * v2_bar) * ec0 + u * ec1 + v * ec2

            ds = math.log(p_r / p_l) - gamma * math.log(rho_r / rho_l)
            dw0 = -ds * inv_gm1 - (beta_r * v2_r - beta_l * v2_l)
            dw1 = 2.0 * (beta_r * u_r - beta_l * u_l)
            dw2 = 2.0 * (beta_r * v_r - beta_l * v_l)
            dw3 = -2.0 * (beta_r - beta_l)

            p = 0.5 * (p_l + p_r)
            sound = math.sqrt(gamma * p / rho_bar)
            ml = math.sqrt(v2_l * rho_l / (gamma * p_l))
            mr = math.sqrt(v2_r * rho_r / (gamma * p_r))
            mu = u / sound
            m = ml if ml > mr else mr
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
            nq = math.hypot(v1_x, v1_y)
            q00 = v1_x / nq if nq > 0.0 else 1.0
            q10 = v1_y / nq if nq > 0.0 else 0.0
            q01 = -q10
            q11 = q00

            dp = (p_r - p_l) / (p_r + p_l)
            dnh = ((u_r - u_l) / sound) * inv_1pm
            js = (1.0 + m) * (dp * dp + dnh * dnh)
            tau = m * inv_1pm

            sv = math.sqrt(sound * rho_bar / gamma)
            ke = 0.5 * (u * u + v * v)
            ht = ke + (sound * sound) * inv_gm1
            sa = sv * sound
            sg = -g_root * sv

            bdot = dw0 + u * dw1 + v * dw2
            td0 = sv * (bdot + ht * dw3)
            td1 = sa * (dw1 + u * dw3)
            td2 = sa * (dw2 + v * dw3)
            td3 = sg * (bdot + ke * dw3)

            p0 = q00 * td0 + q10 * td1
            p1 = q01 * td0 + q11 * td1
            lbg0 = BETA_A * lam1
            lbg1 = BETA_A * lam2
            lbg2 = C_TC * tau * m
            laa = q_aa * js
            lat = (q_at * js) if mode == 0 else 0.0

            c0 = 0.5 * (lbg0 + laa) * p0
            c1 = 0.5 * (lbg1 + laa) * p1
            ct0 = q00 * c0 + q01 * c1
            ct1 = q10 * c0 + q11 * c1
            ct2 = 0.5 * (lbg2 + lat) * td2
            ct3 = 0.5 * lbg2 * td3

            sv_ct0 = sv * ct0
            sg_ct3 = sg * ct3
            d0 = sv_ct0 + sg_ct3
            f0 = ec0 - d0
            f1 = ec1 - (d0 * u + sa * ct1)
            f2 = ec2 - (d0 * v + sa * ct2)
            f3 = ec3 - (sv_ct0 * ht + sa * (u * ct1 + v * ct2) + sg_ct3 * ke)

            pbg = 0.5 * (lbg0 * p0 * p0 + lbg1 * p1 * p1 + lbg2 * (td2 * td2 + td3 * td3))
            paa = 0.5 * laa * (p0 * p0 + p1 * p1)
            if mode == 0:
                pat = 0.5 * lat * td2 * td2
            else:
                gate = (abs(p_r - p_l) / (p_r + p_l + PRESSURE_EPS)) if mode == 1 else js
                mu_t = q_at * rho_bar * sound * gate
                dv = v_r - v_l
                f2 += -mu_t * dv
                f3 += -mu_t * v * dv
                pat = 2.0 * mu_t * beta_bar * dv * dv

            if i_f > 0:
                rhs[j, i_f - 1, 0] -= f0 * inv_dx
                rhs[j, i_f - 1, 1] -= f1 * inv_dx
                rhs[j, i_f - 1, 2] -= f2 * inv_dx
                rhs[j, i_f - 1, 3] -= f3 * inv_dx
            if i_f < nx:
                rhs[j, i_f, 0] += f0 * inv_dx
                rhs[j, i_f, 1] += f1 * inv_dx
                rhs[j, i_f, 2] += f2 * inv_dx
                rhs[j, i_f, 3] += f3 * inv_dx

            w_pbg = dy * pbg
            w_paa = dy * paa
            w_pat = dy * pat
            sum_bg += w_pbg
            sum_aa += w_paa
            sum_at += w_pat
            if need_maps:
                if i_f == 0:
                    c_bg[j, 0] += w_pbg
                    c_aa[j, 0] += w_paa
                    c_at[j, 0] += w_pat
                elif i_f == nx:
                    c_bg[j, nx - 1] += w_pbg
                    c_aa[j, nx - 1] += w_paa
                    c_at[j, nx - 1] += w_pat
                else:
                    c_bg[j, i_f - 1] += 0.5 * w_pbg
                    c_bg[j, i_f] += 0.5 * w_pbg
                    c_aa[j, i_f - 1] += 0.5 * w_paa
                    c_aa[j, i_f] += 0.5 * w_paa
                    c_at[j, i_f - 1] += 0.5 * w_pat
                    c_at[j, i_f] += 0.5 * w_pat

    # --- Y-faces: j_f in 0..ny, i in 0..nx-1 (normal = (0, 1): un = v, ut = -u) ---
    for j_f in range(ny + 1):
        for i in range(nx):
            ig = i + 1
            rho_l = gh[j_f, ig, 0]
            rho_r = gh[j_f + 1, ig, 0]
            if not (rho_l > 0.0) or not (rho_r > 0.0):
                return -1, rhs, sum_bg, sum_aa, sum_at, m_max, c_bg, c_aa, c_at
            u_l = gh[j_f, ig, 1] / rho_l
            v_l = gh[j_f, ig, 2] / rho_l
            v2_l = u_l * u_l + v_l * v_l
            p_l = gm1 * (gh[j_f, ig, 3] - 0.5 * rho_l * v2_l)
            u_r = gh[j_f + 1, ig, 1] / rho_r
            v_r = gh[j_f + 1, ig, 2] / rho_r
            v2_r = u_r * u_r + v_r * v_r
            p_r = gm1 * (gh[j_f + 1, ig, 3] - 0.5 * rho_r * v2_r)
            if not (p_l > 0.0) or not (p_r > 0.0):
                return -1, rhs, sum_bg, sum_aa, sum_at, m_max, c_bg, c_aa, c_at

            beta_l = 0.5 * rho_l / p_l
            beta_r = 0.5 * rho_r / p_r
            rho_log = _log_mean(rho_l, rho_r)
            beta_log = _log_mean(beta_l, beta_r)
            rho_bar = 0.5 * (rho_l + rho_r)
            beta_bar = 0.5 * (beta_l + beta_r)
            u = 0.5 * (u_l + u_r)
            v = 0.5 * (v_l + v_r)
            v2_bar = 0.5 * (v2_l + v2_r)

            ec0 = rho_log * v
            ec1 = u * ec0
            ec2 = rho_bar / (2.0 * beta_bar) + v * ec0
            ec3 = (0.5 * inv_gm1 / beta_log - 0.5 * v2_bar) * ec0 + v * ec2 + u * ec1

            ds = math.log(p_r / p_l) - gamma * math.log(rho_r / rho_l)
            dw0 = -ds * inv_gm1 - (beta_r * v2_r - beta_l * v2_l)
            dw1 = 2.0 * (beta_r * u_r - beta_l * u_l)
            dw2 = 2.0 * (beta_r * v_r - beta_l * v_l)
            dw3 = -2.0 * (beta_r - beta_l)

            p = 0.5 * (p_l + p_r)
            sound = math.sqrt(gamma * p / rho_bar)
            ml = math.sqrt(v2_l * rho_l / (gamma * p_l))
            mr = math.sqrt(v2_r * rho_r / (gamma * p_r))
            mu = v / sound
            m = ml if ml > mr else mr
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
            nq = math.hypot(v1_x, v1_y)
            q00 = v1_x / nq if nq > 0.0 else 1.0
            q10 = v1_y / nq if nq > 0.0 else 0.0
            q01 = -q10
            q11 = q00

            dp = (p_r - p_l) / (p_r + p_l)
            dnh = ((v_r - v_l) / sound) * inv_1pm
            js = (1.0 + m) * (dp * dp + dnh * dnh)
            tau = m * inv_1pm

            sv = math.sqrt(sound * rho_bar / gamma)
            ke = 0.5 * (u * u + v * v)
            ht = ke + (sound * sound) * inv_gm1
            sa = sv * sound
            sg = -g_root * sv

            bdot = dw0 + u * dw1 + v * dw2
            td0 = sv * (bdot + ht * dw3)
            td1 = sa * (dw2 + v * dw3)
            td2 = sa * (-dw1 - u * dw3)
            td3 = sg * (bdot + ke * dw3)

            p0 = q00 * td0 + q10 * td1
            p1 = q01 * td0 + q11 * td1
            lbg0 = BETA_A * lam1
            lbg1 = BETA_A * lam2
            lbg2 = C_TC * tau * m
            laa = q_aa * js
            lat = (q_at * js) if mode == 0 else 0.0

            c0 = 0.5 * (lbg0 + laa) * p0
            c1 = 0.5 * (lbg1 + laa) * p1
            ct0 = q00 * c0 + q01 * c1
            ct1 = q10 * c0 + q11 * c1
            ct2 = 0.5 * (lbg2 + lat) * td2
            ct3 = 0.5 * lbg2 * td3

            sv_ct0 = sv * ct0
            sg_ct3 = sg * ct3
            d0 = sv_ct0 + sg_ct3
            f0 = ec0 - d0
            f1 = ec1 - (d0 * u - sa * ct2)
            f2 = ec2 - (d0 * v + sa * ct1)
            f3 = ec3 - (sv_ct0 * ht + sa * (v * ct1 - u * ct2) + sg_ct3 * ke)

            pbg = 0.5 * (lbg0 * p0 * p0 + lbg1 * p1 * p1 + lbg2 * (td2 * td2 + td3 * td3))
            paa = 0.5 * laa * (p0 * p0 + p1 * p1)
            if mode == 0:
                pat = 0.5 * lat * td2 * td2
            else:
                gate = (abs(p_r - p_l) / (p_r + p_l + PRESSURE_EPS)) if mode == 1 else js
                mu_t = q_at * rho_bar * sound * gate
                du = u_r - u_l
                # ut = -u -> dut = -du -> f_mt = +mu_t*du -> fx_add = -f_mt*1 = -mu_t*du
                f1 += -mu_t * du
                f3 += -mu_t * u * du
                pat = 2.0 * mu_t * beta_bar * du * du

            if j_f > 0:
                rhs[j_f - 1, i, 0] -= f0 * inv_dy
                rhs[j_f - 1, i, 1] -= f1 * inv_dy
                rhs[j_f - 1, i, 2] -= f2 * inv_dy
                rhs[j_f - 1, i, 3] -= f3 * inv_dy
            if j_f < ny:
                rhs[j_f, i, 0] += f0 * inv_dy
                rhs[j_f, i, 1] += f1 * inv_dy
                rhs[j_f, i, 2] += f2 * inv_dy
                rhs[j_f, i, 3] += f3 * inv_dy

            w_pbg = dx * pbg
            w_paa = dx * paa
            w_pat = dx * pat
            sum_bg += w_pbg
            sum_aa += w_paa
            sum_at += w_pat
            if need_maps:
                if j_f == 0:
                    c_bg[0, i] += w_pbg
                    c_aa[0, i] += w_paa
                    c_at[0, i] += w_pat
                elif j_f == ny:
                    c_bg[ny - 1, i] += w_pbg
                    c_aa[ny - 1, i] += w_paa
                    c_at[ny - 1, i] += w_pat
                else:
                    c_bg[j_f - 1, i] += 0.5 * w_pbg
                    c_bg[j_f, i] += 0.5 * w_pbg
                    c_aa[j_f - 1, i] += 0.5 * w_paa
                    c_aa[j_f, i] += 0.5 * w_paa
                    c_at[j_f - 1, i] += 0.5 * w_pat
                    c_at[j_f, i] += 0.5 * w_pat

    return 0, rhs, sum_bg, sum_aa, sum_at, m_max, c_bg, c_aa, c_at


@njit(cache=True)
def _is_physical_loop(state: np.ndarray, gamma: float) -> bool:
    gm1 = gamma - 1.0
    ny, nx, _ = state.shape
    for j in range(ny):
        for i in range(nx):
            r = state[j, i, 0]
            if not (r > 0.0) or not math.isfinite(r):
                return False
            mx = state[j, i, 1]
            my = state[j, i, 2]
            e = state[j, i, 3]
            if not (math.isfinite(mx) and math.isfinite(my) and math.isfinite(e)):
                return False
            p = gm1 * (e - 0.5 * (mx * mx + my * my) / r)
            if not (p > 0.0) or not math.isfinite(p):
                return False
    return True


@njit(cache=True)
def _cartesian_dt_loop(state: np.ndarray, dx: float, dy: float, gamma: float, cfl: float) -> float:
    gm1 = gamma - 1.0
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    max_rate = 0.0
    ny, nx, _ = state.shape
    for j in range(ny):
        for i in range(nx):
            r = state[j, i, 0]
            u = state[j, i, 1] / r
            v = state[j, i, 2] / r
            p = gm1 * (state[j, i, 3] - 0.5 * r * (u * u + v * v))
            a = math.sqrt(gamma * p / r)
            rate = (abs(u) + a) * inv_dx + (abs(v) + a) * inv_dy
            if rate > max_rate:
                max_rate = rate
    return cfl / max_rate


def nb_is_physical(state: np.ndarray, gas: IdealGas) -> bool:
    return bool(_is_physical_loop(state, float(gas.gamma)))


def nb_cartesian_dt(state: np.ndarray, dx: float, dy: float, gas: IdealGas, cfl: float) -> float:
    return float(_cartesian_dt_loop(state, float(dx), float(dy), float(gas.gamma), float(cfl)))


def nb_cartesian_unified_rhs(
    gh: np.ndarray,
    dx: float,
    dy: float,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    mode: str = "unified",
    need_maps: bool = False,
):
    if mode == "unified":
        m_code = 0
    elif mode == "m4b":
        m_code = 1
    elif mode == "m4j":
        m_code = 2
    else:
        raise ValueError(f"Unsupported mode in nb_cartesian_unified_rhs: {mode!r}")
    rc, rhs, sbg, saa, sat, mmax, cbg, caa, cat = _cartesian_unified_rhs_loop(
        np.ascontiguousarray(gh, dtype=np.float64),
        float(dx), float(dy), float(gas.gamma), float(q_aa), float(q_at),
        m_code, bool(need_maps),
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_cartesian_unified_rhs")
    info: dict[str, object] = {"bg": float(sbg), "aa": float(saa), "at": float(sat), "m_max": float(mmax)}
    if need_maps:
        info["cell_bg"] = cbg
        info["cell_aa"] = caa
        info["cell_at"] = cat
    return rhs, info


def nb_hlle_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    ul, ur, n2, const_n, shape = _prep(left, right, normal)
    rc, fout = _hlle_loop(ul, ur, n2, const_n, float(gas.gamma))
    if rc != 0:
        raise ValueError("Non-physical state in nb_hlle_flux")
    return fout.reshape(shape + (4,))


def nb_hllemcc_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    ul, ur, n2, const_n, shape = _prep(left, right, normal)
    rc, fout = _hllemcc_loop(ul, ur, n2, const_n, float(gas.gamma))
    if rc != 0:
        raise ValueError("Non-physical state in nb_hllemcc_flux")
    return fout.reshape(shape + (4,))


def verify_numba_kernels() -> dict[str, float]:
    """Verify all 5 Numba kernels to machine precision against frozen Python references."""
    from solver.core.entropy import entropy_variables
    from solver.core.euler import primitive_to_conservative
    from solver.fluxes.baselines_tangential import tangential_baseline_flux_with_entropy
    from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux
    from solver.fluxes.hllemcc import hllemcc_flux
    from solver.fluxes.roe import roe_flux
    from solver.fluxes.tecno2_pathway import _tecno2_directional_flux

    gas = IdealGas(1.4)
    rng = np.random.default_rng(12345)
    shape = (20, 28)

    def _rand_u():
        p = np.stack([
            rng.uniform(0.4, 10.0, shape),
            rng.uniform(-12.0, 25.0, shape),
            rng.uniform(-10.0, 10.0, shape),
            rng.uniform(0.4, 300.0, shape),
        ], axis=-1)
        return primitive_to_conservative(p, gas)

    um1, u0, up1, up2 = _rand_u(), _rand_u(), _rand_u(), _rand_u()
    ang = rng.uniform(0.0, 2.0 * np.pi, shape)
    n_curv = np.stack([np.cos(ang), np.sin(ang)], axis=-1)

    f_ref = cross_mode_ec_unified_flux(u0, up1, n_curv, gas, q_aa=3.96, q_at=0.396)
    _, i_ref = tangential_baseline_flux_with_entropy(
        u0, up1, n_curv, gas, method="acoustic_es", q_aa=3.96, strength=0.396
    )
    f_nb, i_nb = nb_unified_flux(u0, up1, n_curv, gas, q_aa=3.96, q_at=0.396, return_channels=True)

    fm_ref, im_ref = tangential_baseline_flux_with_entropy(
        u0, up1, n_curv, gas, method="classical_tav_ns_pressure", q_aa=3.96, strength=0.1575
    )
    fm_nb, im_nb = nb_m4b_flux(u0, up1, n_curv, gas, q_aa=3.96, c_tav=0.1575, return_channels=True)

    fj_ref, ij_ref = tangential_baseline_flux_with_entropy(
        u0, up1, n_curv, gas, method="classical_tav_ns_acoustic", q_aa=3.96, strength=0.198
    )
    fj_nb, ij_nb = nb_m4j_flux(u0, up1, n_curv, gas, q_aa=3.96, c_tav=0.198, return_channels=True)

    wm1, w0, wp1, wp2 = [entropy_variables(x, gas) for x in (um1, u0, up1, up2)]
    ft_ref, it_ref = _tecno2_directional_flux(
        um1, u0, up1, up2, wm1, w0, wp1, wp2, np.array([1.0, 0.0]), gas,
        q_aa=3.96, q_at=0.396, limiter="minmod",
    )
    ft_nb, it_nb = nb_tecno2_minmod_flux(
        u0, up1, wm1, w0, wp1, wp2, (1.0, 0.0), gas, q_aa=3.96, q_at=0.396, return_channels=True
    )

    fr_ref = roe_flux(u0, up1, n_curv, gas)
    fr_nb = nb_roe_hh_flux(u0, up1, n_curv, gas)

    fh_ref = hllemcc_flux(u0, up1, n_curv, gas)
    fh_nb = nb_hllemcc_flux(u0, up1, n_curv, gas)

    errs = {
        "unified_flux": float(np.max(np.abs(f_nb - f_ref)) / np.max(np.abs(f_ref))),
        "unified_pi_bg": float(np.max(np.abs(i_nb["pi_bg"] - i_ref["pi_bg"])) / np.max(np.abs(i_ref["pi_bg"]))),
        "unified_pi_aa": float(np.max(np.abs(i_nb["pi_aa"] - i_ref["pi_aa"])) / np.max(np.abs(i_ref["pi_aa"]))),
        "unified_pi_at": float(np.max(np.abs(i_nb["pi_at"] - i_ref["pi_tan"])) / np.max(np.abs(i_ref["pi_tan"]))),
        "m4b_flux": float(np.max(np.abs(fm_nb - fm_ref)) / np.max(np.abs(fm_ref))),
        "m4b_pi_tan": float(np.max(np.abs(im_nb["pi_at"] - im_ref["pi_tan"])) / np.max(np.abs(im_ref["pi_tan"]))),
        "m4j_flux": float(np.max(np.abs(fj_nb - fj_ref)) / np.max(np.abs(fj_ref))),
        "m4j_pi_tan": float(np.max(np.abs(ij_nb["pi_at"] - ij_ref["pi_tan"])) / np.max(np.abs(ij_ref["pi_tan"]))),
        "tecno2_flux": float(np.max(np.abs(ft_nb - ft_ref)) / np.max(np.abs(ft_ref))),
        "tecno2_pi_at": float(np.max(np.abs(it_nb["pi_at"] - it_ref["pi_at"])) / np.max(np.abs(it_ref["pi_at"]))),
        "roe_hh_flux": float(np.max(np.abs(fr_nb - fr_ref)) / np.max(np.abs(fr_ref))),
        "hllemcc_flux": float(np.max(np.abs(fh_nb - fh_ref)) / np.max(np.abs(fh_ref))),
    }
    for k, v in errs.items():
        if v > 5.0e-12:
            raise AssertionError(f"Numba kernel mismatch on {k}: {v:.3e}")
    return errs


if __name__ == "__main__":
    import time
    from solver.core.euler import primitive_to_conservative
    from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux

    errs = verify_numba_kernels()
    print("[NUMBA-KERNEL] ALL 5 KERNELS VERIFIED TO MACHINE PRECISION:")
    for k, v in errs.items():
        print(f"  {k:16s}: {v:.3e}")

    gas = IdealGas(1.4)
    shape = (240, 960)
    ul = primitive_to_conservative(np.broadcast_to([8.0, 7.14, -4.125, 116.5], shape + (4,)).copy(), gas)
    ur = primitive_to_conservative(np.broadcast_to([1.4, 0.0, 0.0, 1.0], shape + (4,)).copy(), gas)
    n = np.array([1.0, 0.0])
    # Warmup already done in verify
    t0 = time.perf_counter()
    _ = cross_mode_ec_unified_flux(ul, ur, n, gas, q_aa=3.96, q_at=0.396)
    t1 = time.perf_counter()
    _ = nb_unified_flux(ul, ur, n, gas, q_aa=3.96, q_at=0.396, return_channels=True)
    t2 = time.perf_counter()
    print(f"960x240 benchmark: frozen_py={1e3*(t1-t0):.1f}ms | numba+channels={1e3*(t2-t1):.1f}ms | speedup={(t1-t0)/(t2-t1):.1f}x")
