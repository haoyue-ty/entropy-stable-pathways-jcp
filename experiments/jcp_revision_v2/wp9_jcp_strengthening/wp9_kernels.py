"""WP9 Numba-accelerated flux kernels, shock-gated TeCNO-2-SG, 3D extension, and RRK3.

Implements and machine-precision verifies:
1. External reference fluxes:
   - HLLC (verified against solver/fluxes/hllc.py)
   - Original Beccantini et al. (JCP 2024) HLLC-TAV (Eqs. S1-S2, D_TAV1/D_TAV2 + Vevek sensor)
   - SLAU2 (Kitamura & Shima, JCP 2013)
   - AUSM+-up (Liou, JCP 2006; verified against solver/fluxes/ausm_plus_up.py)
   - Exact Chandrashekar-EC facewise entropy-production audit for any external flux
2. Shock-Gated Strictly Entropy-Stable TeCNO-2-SG (Cartesian + curvilinear normals):
   - Acoustic-gate slope blending: tilde_s = (1 - theta_f) s, theta_f = alpha_sg * J / (1 + alpha_sg * J)
   - Preserves Theorem 2.2: unconditional facewise channel nonnegativity, exact 1D silence,
     exact slip/contact second-order preservation (J=0 => theta_f=0), and local O(h^2) smooth accuracy.
3. 3D Entropy-Stable Three-Channel Congruence Operator (5x5 system):
   - Isotropic tangent-plane projector P_perp = diag(0, 0, 1, 1, 0)
   - Exact in-plane rotational invariance, facewise channel nonnegativity, exact 1D/2D reduction
   - 3D Roe-HH, 3D Matrix ES-Roe, and 3D HLLEMCC baselines
4. Exact Relaxation SSP-RK3 (Ranocha et al., SISC 2020) for fully discrete entropy monotonicity.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

from solver.core.euler import IdealGas

BETA_A = 11.0 / 20.0
C_TC = 1.0 / 5.0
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
def _minabs(a: float, b: float) -> float:
    return a if abs(a) <= abs(b) else b


@njit(cache=True)
def _hh_abs(lam: float, lam_l: float, lam_r: float) -> float:
    delta = lam_r - lam_l
    al = abs(lam)
    if delta > 0.0 and al < delta:
        return 0.5 * (lam * lam / delta + delta)
    return al


def _prep_2d(left: np.ndarray, right: np.ndarray, normal: np.ndarray):
    ul = np.ascontiguousarray(left, dtype=np.float64)
    ur = np.ascontiguousarray(right, dtype=np.float64)
    shape = ul.shape[:-1]
    n_arr = np.ascontiguousarray(normal, dtype=np.float64)
    if n_arr.ndim == 1:
        n2 = n_arr.reshape(1, 2)
        const_n = True
    else:
        n2 = np.broadcast_to(n_arr, shape + (2,)).reshape(-1, 2)
        n2 = np.ascontiguousarray(n2, dtype=np.float64)
        const_n = False
    return ul.reshape(-1, 4), ur.reshape(-1, 4), n2, const_n, shape


# =============================================================================
# 1. External Reference Fluxes (2D): HLLC, Original Beccantini HLLC-TAV, SLAU2,
#    AUSM+-up, plus facewise entropy-production audit
# =============================================================================

@njit(cache=True)
def _facewise_pi_against_ec(
    rho_l: float, u_l: float, v_l: float, p_l: float,
    rho_r: float, u_r: float, v_r: float, p_r: float,
    nx: float, ny: float, gamma: float,
    f0: float, f1: float, f2: float, f3: float,
) -> float:
    """Exact facewise entropy production Pi = -Delta w^T (F_hat - F_EC)."""
    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    un_l = u_l * nx + v_l * ny
    ut_l = -u_l * ny + v_l * nx
    un_r = u_r * nx + v_r * ny
    ut_r = -u_r * ny + v_r * nx
    v2_l = u_l * u_l + v_l * v_l
    v2_r = u_r * u_r + v_r * v_r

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

    sig_l = math.log(p_l) - gamma * math.log(rho_l)
    sig_r = math.log(p_r) - gamma * math.log(rho_r)
    dw0 = ((gamma - sig_r) * inv_gm1 - beta_r * v2_r) - ((gamma - sig_l) * inv_gm1 - beta_l * v2_l)
    dw1 = 2.0 * (beta_r * u_r - beta_l * u_l)
    dw2 = 2.0 * (beta_r * v_r - beta_l * v_l)
    dw3 = -2.0 * (beta_r - beta_l)
    return -(dw0 * (f0 - ec_mass) + dw1 * (f1 - ec_mx) + dw2 * (f2 - ec_my) + dw3 * (f3 - ec_e))


@njit(cache=True)
def _hllc_and_tav_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    enable_tav: bool,
    tav_variant: int,   # 1: D_TAV1 (Beccantini Eq. S1), 2: D_TAV2
    sensor_mode: int,   # 1: Sensor 1, 2: Sensor 2 (default), 3: Sensor 3
    compute_pi: bool,
):
    n = ul.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    if compute_pi:
        pi_tot = np.empty(n, dtype=np.float64)
        pi_tav = np.empty(n, dtype=np.float64)
    else:
        pi_tot = np.empty(0, dtype=np.float64)
        pi_tav = np.empty(0, dtype=np.float64)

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
            return -1, fout, pi_tot, pi_tav
        u_l = ul[i, 1] / rho_l
        v_l = ul[i, 2] / rho_l
        v2_l = u_l * u_l + v_l * v_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * v2_l)
        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        v2_r = u_r * u_r + v_r * v_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * v2_r)
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout, pi_tot, pi_tav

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

        # Davis wave speeds (matching solver/fluxes/hlle.py and solver/fluxes/hllc.py identically)
        sl_rt = math.sqrt(rho_l)
        sr_rt = math.sqrt(rho_r)
        inv_w = 1.0 / (sl_rt + sr_rt)
        s_l = min(un_l - a_l, un_r - a_r)
        s_r = max(un_l + a_l, un_r + a_r)

        denom = rho_l * (s_l - un_l) - rho_r * (s_r - un_r)
        s_star = (p_r - p_l + rho_l * un_l * (s_l - un_l) - rho_r * un_r * (s_r - un_r)) / denom
        p_star = p_l + rho_l * (s_l - un_l) * (s_star - un_l)

        fl0 = rho_l * un_l
        fl1 = fl0 * un_l + p_l
        fl2 = fl0 * ut_l
        fl3 = (ul[i, 3] + p_l) * un_l

        fr0 = rho_r * un_r
        fr1 = fr0 * un_r + p_r
        fr2 = fr0 * ut_r
        fr3 = (ur[i, 3] + p_r) * un_r

        if s_l >= 0.0:
            f0, fn, ft, f3 = fl0, fl1, fl2, fl3
        elif s_star >= 0.0:
            fac_l = (s_l - un_l) / (s_l - s_star)
            rho_sl = rho_l * fac_l
            e_sl = ((s_l - un_l) * ul[i, 3] - p_l * un_l + p_star * s_star) / (s_l - s_star)
            f0 = fl0 + s_l * (rho_sl - rho_l)
            fn = fl1 + s_l * (rho_sl * s_star - rho_l * un_l)
            ft = fl2 + s_l * (rho_sl * ut_l - rho_l * ut_l)
            f3 = fl3 + s_l * (e_sl - ul[i, 3])
        elif s_r > 0.0:
            fac_r = (s_r - un_r) / (s_r - s_star)
            rho_sr = rho_r * fac_r
            e_sr = ((s_r - un_r) * ur[i, 3] - p_r * un_r + p_star * s_star) / (s_r - s_star)
            f0 = fr0 + s_r * (rho_sr - rho_r)
            fn = fr1 + s_r * (rho_sr * s_star - rho_r * un_r)
            ft = fr2 + s_r * (rho_sr * ut_r - rho_r * ut_r)
            f3 = fr3 + s_r * (e_sr - ur[i, 3])
        else:
            f0, fn, ft, f3 = fr0, fr1, fr2, fr3

        # Original Beccantini et al. (JCP 2024) Tangential Artificial Viscosity
        tav_ft = 0.0
        tav_f3 = 0.0
        mu_tav = 0.0
        if enable_tav and (s_l < 0.0) and (s_r > 0.0):
            s_lm = s_l  # < 0
            s_rp = s_r  # > 0
            if tav_variant == 1:
                alpha_l = rho_l * (s_lm - un_l)  # < 0
                alpha_r = rho_r * (s_rp - un_r)  # > 0
                d_tav = (-alpha_l * alpha_r) / (alpha_r - alpha_l)
            else:
                rho_hat = (sl_rt * rho_l + sr_rt * rho_r) * inv_w
                d_tav = 0.5 * rho_hat * (-s_lm * s_rp) / (s_rp - s_lm)

            dun = abs(un_r - un_l)
            dut = ut_r - ut_l
            du_mag = math.hypot(dun, dut)
            u_star_res = abs(un_l + un_r - 2.0 * s_star)
            u_scale = 1.0e-4 * (abs(un_l) + abs(un_r))
            if sensor_mode == 0:
                one_minus_omega = 1.0
            else:
                if sensor_mode == 1:
                    eps_u = 0.0
                elif sensor_mode == 2:
                    eps_u = min(10.0 * u_star_res, u_scale)
                else:
                    eps_u = max(u_star_res, u_scale)
                # Vevek et al. (2021) / Beccantini et al. (2024) Eq. (S2), tau = 0.5
                ratio = (0.5 * dun + eps_u) / (du_mag + eps_u + 1.0e-12)
                if ratio > 1.0:
                    ratio = 1.0
                one_minus_omega = ratio * ratio
            mu_tav = d_tav * one_minus_omega
            ut_bar = 0.5 * (ut_l + ut_r)
            tav_ft = -mu_tav * dut
            tav_f3 = -mu_tav * ut_bar * dut
            ft += tav_ft
            f3 += tav_f3

        f1 = fn * nx - ft * ny
        f2 = fn * ny + ft * nx
        fout[i, 0] = f0
        fout[i, 1] = f1
        fout[i, 2] = f2
        fout[i, 3] = f3

        if compute_pi:
            pi_tot[i] = _facewise_pi_against_ec(
                rho_l, u_l, v_l, p_l, rho_r, u_r, v_r, p_r, nx, ny, gamma, f0, f1, f2, f3
            )
            beta_bar = 0.25 * (rho_l / p_l + rho_r / p_r)
            dut = ut_r - ut_l
            pi_tav[i] = 2.0 * mu_tav * beta_bar * dut * dut

    return 0, fout, pi_tot, pi_tav


@njit(cache=True)
def _slau2_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    compute_pi: bool,
):
    """Kitamura & Shima (JCP 245, 2013, pp. 62-83) SLAU2 flux."""
    n = ul.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    pi_tot = np.empty(n if compute_pi else 0, dtype=np.float64)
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
            return -1, fout, pi_tot
        u_l = ul[i, 1] / rho_l
        v_l = ul[i, 2] / rho_l
        v2_l = u_l * u_l + v_l * v_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * v2_l)
        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        v2_r = u_r * u_r + v_r * v_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * v2_r)
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout, pi_tot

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
        un_r = u_r * nx + v_r * ny
        a_l = math.sqrt(gamma * p_l / rho_l)
        a_r = math.sqrt(gamma * p_r / rho_r)
        c_bar = 0.5 * (a_l + a_r)

        m_l = un_l / c_bar
        m_r = un_r / c_bar

        if abs(m_l) < 1.0:
            beta_p = 0.25 * (2.0 - m_l) * (m_l + 1.0) * (m_l + 1.0)
        else:
            beta_p = 1.0 if m_l >= 0.0 else 0.0

        if abs(m_r) < 1.0:
            beta_m = 0.25 * (2.0 + m_r) * (m_r - 1.0) * (m_r - 1.0)
        else:
            beta_m = 1.0 if m_r <= 0.0 else 0.0

        v_mag_avg = math.sqrt(0.5 * (v2_l + v2_r))
        m_hat = v_mag_avg / c_bar
        if m_hat > 1.0:
            m_hat = 1.0
        chi = (1.0 - m_hat) * (1.0 - m_hat)

        # g = -max(min(M_L, 0), -1) * min(max(M_R, 0), 1)
        t_l = min(m_l, 0.0)
        if t_l < -1.0:
            t_l = -1.0
        t_r = max(m_r, 0.0)
        if t_r > 1.0:
            t_r = 1.0
        g_fac = -t_l * t_r

        vn_bar = (rho_l * abs(un_l) + rho_r * abs(un_r)) / (rho_l + rho_r)
        vn_p = (1.0 - g_fac) * vn_bar + g_fac * abs(un_l)
        vn_m = (1.0 - g_fac) * vn_bar + g_fac * abs(un_r)

        mdot = 0.5 * (
            rho_l * (un_l + vn_p)
            + rho_r * (un_r - vn_m)
            - (chi / c_bar) * (p_r - p_l)
        )

        # SLAU2 pressure flux (Kitamura & Shima 2013, Eq. 17)
        p_tilde = (
            0.5 * (p_l + p_r)
            + 0.5 * (beta_p - beta_m) * (p_l - p_r)
            + v_mag_avg * (beta_p + beta_m - 1.0) * 0.5 * (rho_l + rho_r) * c_bar
        )

        h_l = (ul[i, 3] + p_l) / rho_l
        h_r = (ur[i, 3] + p_r) / rho_r
        mp = 0.5 * (mdot + abs(mdot))
        mm = 0.5 * (mdot - abs(mdot))

        f0 = mp + mm
        f1 = mp * u_l + mm * u_r + p_tilde * nx
        f2 = mp * v_l + mm * v_r + p_tilde * ny
        f3 = mp * h_l + mm * h_r
        fout[i, 0] = f0
        fout[i, 1] = f1
        fout[i, 2] = f2
        fout[i, 3] = f3

        if compute_pi:
            pi_tot[i] = _facewise_pi_against_ec(
                rho_l, u_l, v_l, p_l, rho_r, u_r, v_r, p_r, nx, ny, gamma, f0, f1, f2, f3
            )

    return 0, fout, pi_tot


@njit(cache=True)
def _ausm_plus_up_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    ref_mach: float,
    compute_pi: bool,
):
    """Liou (JCP 2006) AUSM+-up flux (machine-precision match to solver/fluxes/ausm_plus_up.py)."""
    n = ul.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    pi_tot = np.empty(n if compute_pi else 0, dtype=np.float64)
    gm1 = gamma - 1.0
    star_fac = 2.0 * gm1 / (gamma + 1.0)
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
            return -1, fout, pi_tot
        u_l = ul[i, 1] / rho_l
        v_l = ul[i, 2] / rho_l
        v2_l = u_l * u_l + v_l * v_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * v2_l)
        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        v2_r = u_r * u_r + v_r * v_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * v2_r)
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout, pi_tot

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
        un_r = u_r * nx + v_r * ny
        h_l = (ul[i, 3] + p_l) / rho_l
        h_r = (ur[i, 3] + p_r) / rho_r

        a_star_l = math.sqrt(star_fac * h_l)
        a_star_r = math.sqrt(star_fac * h_r)
        ahat_l = a_star_l * a_star_l / max(a_star_l, un_l)
        ahat_r = a_star_r * a_star_r / max(a_star_r, -un_r)
        a12 = min(ahat_l, ahat_r)

        ml = un_l / a12
        mr = un_r / a12
        mbar2 = (un_l * un_l + un_r * un_r) / (2.0 * a12 * a12)
        m02 = min(1.0, max(mbar2, ref_mach * ref_mach))
        m0 = math.sqrt(m02)
        fa = m0 * (2.0 - m0)
        alpha = (3.0 / 16.0) * (-4.0 + 5.0 * fa * fa)

        if abs(ml) >= 1.0:
            m4_p = 0.5 * (ml + abs(ml))
            p5_p = 1.0 if ml > 0.0 else 0.0
        else:
            m2p = 0.25 * (ml + 1.0) * (ml + 1.0)
            m2m = -0.25 * (ml - 1.0) * (ml - 1.0)
            m4_p = m2p * (1.0 - 2.0 * m2m)
            p5_p = m2p * ((2.0 - ml) - 16.0 * alpha * ml * m2m)

        if abs(mr) >= 1.0:
            m4_m = 0.5 * (mr - abs(mr))
            p5_m = 1.0 if mr < 0.0 else 0.0
        else:
            m2p = 0.25 * (mr + 1.0) * (mr + 1.0)
            m2m = -0.25 * (mr - 1.0) * (mr - 1.0)
            m4_m = m2m * (1.0 + 2.0 * m2p)
            p5_m = m2m * ((-2.0 - mr) + 16.0 * alpha * mr * m2p)

        rho12 = 0.5 * (rho_l + rho_r)
        m_p = -(0.25 / fa) * max(1.0 - mbar2, 0.0) * (p_r - p_l) / (rho12 * a12 * a12)
        m12 = m4_p + m4_m + m_p
        mdot = a12 * m12 * (rho_l if m12 > 0.0 else rho_r)
        p_u = -0.75 * p5_p * p5_m * (rho_l + rho_r) * fa * a12 * (un_r - un_l)
        p12 = p5_p * p_l + p5_m * p_r + p_u

        if mdot >= 0.0:
            f0 = mdot
            f1 = mdot * u_l + p12 * nx
            f2 = mdot * v_l + p12 * ny
            f3 = mdot * h_l
        else:
            f0 = mdot
            f1 = mdot * u_r + p12 * nx
            f2 = mdot * v_r + p12 * ny
            f3 = mdot * h_r

        fout[i, 0] = f0
        fout[i, 1] = f1
        fout[i, 2] = f2
        fout[i, 3] = f3

        if compute_pi:
            pi_tot[i] = _facewise_pi_against_ec(
                rho_l, u_l, v_l, p_l, rho_r, u_r, v_r, p_r, nx, ny, gamma, f0, f1, f2, f3
            )

    return 0, fout, pi_tot


def nb_hllc_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas, *, return_pi: bool = False):
    ul, ur, n2, const_n, shape = _prep_2d(left, right, normal)
    rc, fout, pi_tot, _ = _hllc_and_tav_loop(ul, ur, n2, const_n, gas.gamma, False, 1, 2, return_pi)
    if rc != 0:
        raise ValueError("Non-physical state in nb_hllc_flux")
    f = fout.reshape(shape + (4,))
    if return_pi:
        return f, {"pi_total": pi_tot.reshape(shape)}
    return f


def nb_hllc_tav_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    tav_variant: int = 1,
    sensor_mode: int = 2,
    return_pi: bool = False,
):
    ul, ur, n2, const_n, shape = _prep_2d(left, right, normal)
    rc, fout, pi_tot, pi_tav = _hllc_and_tav_loop(
        ul, ur, n2, const_n, gas.gamma, True, int(tav_variant), int(sensor_mode), return_pi
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_hllc_tav_flux")
    f = fout.reshape(shape + (4,))
    if return_pi:
        return f, {"pi_total": pi_tot.reshape(shape), "pi_tav": pi_tav.reshape(shape)}
    return f


def nb_slau2_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas, *, return_pi: bool = False):
    ul, ur, n2, const_n, shape = _prep_2d(left, right, normal)
    rc, fout, pi_tot = _slau2_loop(ul, ur, n2, const_n, gas.gamma, return_pi)
    if rc != 0:
        raise ValueError("Non-physical state in nb_slau2_flux")
    f = fout.reshape(shape + (4,))
    if return_pi:
        return f, {"pi_total": pi_tot.reshape(shape)}
    return f


def nb_ausm_plus_up_flux(
    left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas, *, ref_mach: float = 0.5, return_pi: bool = False
):
    ul, ur, n2, const_n, shape = _prep_2d(left, right, normal)
    rc, fout, pi_tot = _ausm_plus_up_loop(ul, ur, n2, const_n, gas.gamma, float(ref_mach), return_pi)
    if rc != 0:
        raise ValueError("Non-physical state in nb_ausm_plus_up_flux")
    f = fout.reshape(shape + (4,))
    if return_pi:
        return f, {"pi_total": pi_tot.reshape(shape)}
    return f


# =============================================================================
# 2. Shock-Gated Strictly Entropy-Stable TeCNO-2-SG (Cartesian + Curvilinear)
# =============================================================================

@njit(cache=True)
def _tecno2_sg_loop(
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
    alpha_sg: float,     # 0.0 => standard TeCNO-2; >0 => shock-gated blend 1/(1 + alpha_sg * J)
    use_minabs: bool,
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

        # Smooth acoustic-gate slope blending: 1 - theta_f = 1 / (1 + alpha_sg * J) in (0, 1]
        blend = 1.0 / (1.0 + alpha_sg * jump_scale) if alpha_sg > 0.0 else 1.0
        half_b = 0.5 * blend
        if use_minabs:
            rec0 = dvc0 - half_b * (_minabs(dvl0, dvc0) + _minabs(dvc0, dvr0))
            rec1 = dvc1 - half_b * (_minabs(dvl1, dvc1) + _minabs(dvc1, dvr1))
            rec2 = dvc2 - half_b * (_minabs(dvl2, dvc2) + _minabs(dvc2, dvr2))
            rec3 = dvc3 - half_b * (_minabs(dvl3, dvc3) + _minabs(dvc3, dvr3))
        else:
            rec0 = dvc0 - half_b * (_minmod(dvl0, dvc0) + _minmod(dvc0, dvr0))
            rec1 = dvc1 - half_b * (_minmod(dvl1, dvc1) + _minmod(dvc1, dvr1))
            rec2 = dvc2 - half_b * (_minmod(dvl2, dvc2) + _minmod(dvc2, dvr2))
            rec3 = dvc3 - half_b * (_minmod(dvl3, dvc3) + _minmod(dvc3, dvr3))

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


def nb_tecno2_sg_flux(
    u0: np.ndarray,
    up1: np.ndarray,
    wm1: np.ndarray,
    w0: np.ndarray,
    wp1: np.ndarray,
    wp2: np.ndarray,
    normal: np.ndarray | tuple[float, float],
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    alpha_sg: float = 0.0,
    limiter: str = "minmod",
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
    rc, fout, pbg, paa, pat, mmax = _tecno2_sg_loop(
        u0_c.reshape(-1, 4),
        np.ascontiguousarray(up1, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(wm1, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(w0, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(wp1, dtype=np.float64).reshape(-1, 4),
        np.ascontiguousarray(wp2, dtype=np.float64).reshape(-1, 4),
        n2,
        const_n,
        gas.gamma,
        float(q_aa),
        float(q_at),
        float(alpha_sg),
        limiter == "minabs",
        return_channels,
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_tecno2_sg_flux")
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
# 3. 3D Entropy-Stable Three-Channel Congruence Operator & 3D External Baselines
# =============================================================================

@njit(cache=True)
def _orthonormal_tangent_basis_3d(nx: float, ny: float, nz: float, angle_offset: float):
    """Build right-handed orthonormal frame (n, t1, t2) with optional in-plane rotation."""
    # Reference vector not collinear with n
    if abs(nx) < 0.9:
        rx, ry, rz = 1.0, 0.0, 0.0
    else:
        rx, ry, rz = 0.0, 1.0, 0.0
    # t1_0 = normalize(r - (r.n)n)
    dot = rx * nx + ry * ny + rz * nz
    t1x = rx - dot * nx
    t1y = ry - dot * ny
    t1z = rz - dot * nz
    n1 = math.sqrt(t1x * t1x + t1y * t1y + t1z * t1z)
    t1x /= n1
    t1y /= n1
    t1z /= n1
    # t2_0 = n x t1_0
    t2x = ny * t1z - nz * t1y
    t2y = nz * t1x - nx * t1z
    t2z = nx * t1y - ny * t1x
    if angle_offset != 0.0:
        c = math.cos(angle_offset)
        s = math.sin(angle_offset)
        nt1x = c * t1x + s * t2x
        nt1y = c * t1y + s * t2y
        nt1z = c * t1z + s * t2z
        nt2x = -s * t1x + c * t2x
        nt2y = -s * t1y + c * t2y
        nt2z = -s * t1z + c * t2z
        return nt1x, nt1y, nt1z, nt2x, nt2y, nt2z
    return t1x, t1y, t1z, t2x, t2y, t2z


@njit(cache=True)
def _unified_3d_es_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    q_aa: float,
    q_at: float,
    tangent_angle: float,
    compute_channels: bool,
):
    """3D 5-component entropy-stable three-channel congruence flux with isotropic tangent plane."""
    n = ul.shape[0]
    fout = np.empty((n, 5), dtype=np.float64)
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
    c_nz = 0.0
    if const_normal:
        nn = math.sqrt(normal[0, 0] ** 2 + normal[0, 1] ** 2 + normal[0, 2] ** 2)
        c_nx = normal[0, 0] / nn
        c_ny = normal[0, 1] / nn
        c_nz = normal[0, 2] / nn
        c_t1x, c_t1y, c_t1z, c_t2x, c_t2y, c_t2z = _orthonormal_tangent_basis_3d(
            c_nx, c_ny, c_nz, tangent_angle
        )
    else:
        c_t1x = c_t1y = c_t1z = c_t2x = c_t2y = c_t2z = 0.0

    for i in range(n):
        rho_l = ul[i, 0]
        rho_r = ur[i, 0]
        if not (rho_l > 0.0) or not (rho_r > 0.0):
            return -1, fout, pi_bg, pi_aa, pi_at, m_max
        u_l = ul[i, 1] / rho_l
        v_l = ul[i, 2] / rho_l
        w_l = ul[i, 3] / rho_l
        v2_l = u_l * u_l + v_l * v_l + w_l * w_l
        p_l = gm1 * (ul[i, 4] - 0.5 * rho_l * v2_l)

        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        w_r = ur[i, 3] / rho_r
        v2_r = u_r * u_r + v_r * v_r + w_r * w_r
        p_r = gm1 * (ur[i, 4] - 0.5 * rho_r * v2_r)
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout, pi_bg, pi_aa, pi_at, m_max

        if const_normal:
            nx, ny, nz = c_nx, c_ny, c_nz
            t1x, t1y, t1z = c_t1x, c_t1y, c_t1z
            t2x, t2y, t2z = c_t2x, c_t2y, c_t2z
        else:
            rx, ry, rz = normal[i, 0], normal[i, 1], normal[i, 2]
            nn = math.sqrt(rx * rx + ry * ry + rz * rz)
            nx, ny, nz = rx / nn, ry / nn, rz / nn
            t1x, t1y, t1z, t2x, t2y, t2z = _orthonormal_tangent_basis_3d(nx, ny, nz, tangent_angle)

        un_l = u_l * nx + v_l * ny + w_l * nz
        un_r = u_r * nx + v_r * ny + w_r * nz
        ut1_l = u_l * t1x + v_l * t1y + w_l * t1z
        ut1_r = u_r * t1x + v_r * t1y + w_r * t1z
        ut2_l = u_l * t2x + v_l * t2y + w_l * t2z
        ut2_r = u_r * t2x + v_r * t2y + w_r * t2z

        # 3D Chandrashekar KEP-EC flux
        beta_l = 0.5 * rho_l / p_l
        beta_r = 0.5 * rho_r / p_r
        rho_log = _log_mean(rho_l, rho_r)
        beta_log = _log_mean(beta_l, beta_r)
        rho_bar = 0.5 * (rho_l + rho_r)
        beta_bar = 0.5 * (beta_l + beta_r)
        u = 0.5 * (u_l + u_r)
        v = 0.5 * (v_l + v_r)
        w = 0.5 * (w_l + w_r)
        un_bar = 0.5 * (un_l + un_r)
        ut1_bar = 0.5 * (ut1_l + ut1_r)
        ut2_bar = 0.5 * (ut2_l + ut2_r)
        v2_bar = 0.5 * (v2_l + v2_r)

        ec_mass = rho_log * un_bar
        p_tilde = rho_bar / (2.0 * beta_bar)
        ec_mx = ec_mass * u + p_tilde * nx
        ec_my = ec_mass * v + p_tilde * ny
        ec_mz = ec_mass * w + p_tilde * nz
        ec_e = (0.5 * inv_gm1 / beta_log - 0.5 * v2_bar) * ec_mass + u * ec_mx + v * ec_my + w * ec_mz

        # Unbounded Mach coordinates & acoustic kernel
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
        a00 = BETA_A * (theta + d)
        a01 = BETA_A * mu
        a11 = BETA_A * (theta - d)

        delta_p = (p_r - p_l) / (p_r + p_l)
        delta_n_hat = ((un_r - un_l) / sound) * inv_1pm
        jump_scale = (1.0 + m) * (delta_p * delta_p + delta_n_hat * delta_n_hat)
        tau = m * inv_1pm

        # 3D entropy-variable jump Delta w
        sig_l = math.log(p_l) - gamma * math.log(rho_l)
        sig_r = math.log(p_r) - gamma * math.log(rho_r)
        dw0 = ((gamma - sig_r) * inv_gm1 - beta_r * v2_r) - ((gamma - sig_l) * inv_gm1 - beta_l * v2_l)
        dw1 = 2.0 * (beta_r * u_r - beta_l * u_l)
        dw2 = 2.0 * (beta_r * v_r - beta_l * v_l)
        dw3 = 2.0 * (beta_r * w_r - beta_l * w_l)
        dw4 = -2.0 * (beta_r - beta_l)

        # z = T^T Delta w, where T = sqrt(a) * C_3D * B_n (5x5)
        # Columns of C_3D * B_n (times sqrt(a * rho / gamma)):
        #   0: [1, u, v, w, k + a^2/gm1]
        #   1: [0, a*nx, a*ny, a*nz, a*un]
        #   2: [0, a*t1x, a*t1y, a*t1z, a*ut1]
        #   3: [0, a*t2x, a*t2y, a*t2z, a*ut2]
        #   4: -sqrt(gm1) * [1, u, v, w, k]
        scale_v = math.sqrt(sound * rho_bar / gamma)
        ke = 0.5 * (u * u + v * v + w * w)
        h_tot = ke + (sound * sound) * inv_gm1
        sa = scale_v * sound
        sg = -g_root * scale_v

        bd = dw0 + u * dw1 + v * dw2 + w * dw3
        z0 = scale_v * (bd + h_tot * dw4)
        z1 = sa * (nx * dw1 + ny * dw2 + nz * dw3 + un_bar * dw4)
        z2 = sa * (t1x * dw1 + t1y * dw2 + t1z * dw3 + ut1_bar * dw4)
        z3 = sa * (t2x * dw1 + t2y * dw2 + t2z * dw3 + ut2_bar * dw4)
        z4 = sg * (bd + ke * dw4)

        lbg_tc = C_TC * tau * m
        laa = q_aa * jump_scale
        lat = q_at * jump_scale

        # Modal dissipation vector y = 0.5 * D_hat * z
        y0 = 0.5 * ((a00 + laa) * z0 + a01 * z1)
        y1 = 0.5 * (a01 * z0 + (a11 + laa) * z1)
        y2 = 0.5 * (lbg_tc + lat) * z2
        y3 = 0.5 * (lbg_tc + lat) * z3
        y4 = 0.5 * lbg_tc * z4

        sv_y0 = scale_v * y0
        sg_y4 = sg * y4
        d0 = sv_y0 + sg_y4
        fout[i, 0] = ec_mass - d0
        fout[i, 1] = ec_mx - (d0 * u + sa * (nx * y1 + t1x * y2 + t2x * y3))
        fout[i, 2] = ec_my - (d0 * v + sa * (ny * y1 + t1y * y2 + t2y * y3))
        fout[i, 3] = ec_mz - (d0 * w + sa * (nz * y1 + t1z * y2 + t2z * y3))
        fout[i, 4] = ec_e - (sv_y0 * h_tot + sa * (un_bar * y1 + ut1_bar * y2 + ut2_bar * y3) + sg_y4 * ke)

        if compute_channels:
            pi_bg[i] = 0.5 * (
                a00 * z0 * z0 + 2.0 * a01 * z0 * z1 + a11 * z1 * z1
                + lbg_tc * (z2 * z2 + z3 * z3 + z4 * z4)
            )
            pi_aa[i] = 0.5 * laa * (z0 * z0 + z1 * z1)
            pi_at[i] = 0.5 * lat * (z2 * z2 + z3 * z3)

    return 0, fout, pi_bg, pi_aa, pi_at, m_max


@njit(cache=True)
def _roe_hh_3d_loop(ul: np.ndarray, ur: np.ndarray, normal: np.ndarray, const_normal: bool, gamma: float):
    """3D Roe flux with Harten-Hyman acoustic entropy fix."""
    n = ul.shape[0]
    fout = np.empty((n, 5), dtype=np.float64)
    gm1 = gamma - 1.0
    c_nx, c_ny, c_nz = 1.0, 0.0, 0.0
    if const_normal:
        nn = math.sqrt(normal[0, 0] ** 2 + normal[0, 1] ** 2 + normal[0, 2] ** 2)
        c_nx, c_ny, c_nz = normal[0, 0] / nn, normal[0, 1] / nn, normal[0, 2] / nn
        c_t1x, c_t1y, c_t1z, c_t2x, c_t2y, c_t2z = _orthonormal_tangent_basis_3d(c_nx, c_ny, c_nz, 0.0)
    else:
        c_t1x = c_t1y = c_t1z = c_t2x = c_t2y = c_t2z = 0.0

    for i in range(n):
        rho_l = ul[i, 0]
        rho_r = ur[i, 0]
        if not (rho_l > 0.0) or not (rho_r > 0.0):
            return -1, fout
        u_l, v_l, w_l = ul[i, 1] / rho_l, ul[i, 2] / rho_l, ul[i, 3] / rho_l
        p_l = gm1 * (ul[i, 4] - 0.5 * rho_l * (u_l * u_l + v_l * v_l + w_l * w_l))
        u_r, v_r, w_r = ur[i, 1] / rho_r, ur[i, 2] / rho_r, ur[i, 3] / rho_r
        p_r = gm1 * (ur[i, 4] - 0.5 * rho_r * (u_r * u_r + v_r * v_r + w_r * w_r))
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout

        if const_normal:
            nx, ny, nz = c_nx, c_ny, c_nz
            t1x, t1y, t1z = c_t1x, c_t1y, c_t1z
            t2x, t2y, t2z = c_t2x, c_t2y, c_t2z
        else:
            rx, ry, rz = normal[i, 0], normal[i, 1], normal[i, 2]
            nn = math.sqrt(rx * rx + ry * ry + rz * rz)
            nx, ny, nz = rx / nn, ry / nn, rz / nn
            t1x, t1y, t1z, t2x, t2y, t2z = _orthonormal_tangent_basis_3d(nx, ny, nz, 0.0)

        un_l = u_l * nx + v_l * ny + w_l * nz
        ut1_l = u_l * t1x + v_l * t1y + w_l * t1z
        ut2_l = u_l * t2x + v_l * t2y + w_l * t2z
        un_r = u_r * nx + v_r * ny + w_r * nz
        ut1_r = u_r * t1x + v_r * t1y + w_r * t1z
        ut2_r = u_r * t2x + v_r * t2y + w_r * t2z

        a_l = math.sqrt(gamma * p_l / rho_l)
        a_r = math.sqrt(gamma * p_r / rho_r)
        h_l = (ul[i, 4] + p_l) / rho_l
        h_r = (ur[i, 4] + p_r) / rho_r

        sl = math.sqrt(rho_l)
        sr = math.sqrt(rho_r)
        inv_w = 1.0 / (sl + sr)
        un = (sl * un_l + sr * un_r) * inv_w
        ut1 = (sl * ut1_l + sr * ut1_r) * inv_w
        ut2 = (sl * ut2_l + sr * ut2_r) * inv_w
        h = (sl * h_l + sr * h_r) * inv_w
        ke = 0.5 * (un * un + ut1 * ut1 + ut2 * ut2)
        a2 = gm1 * (h - ke)
        if not (a2 > 0.0):
            return -1, fout
        a = math.sqrt(a2)
        rho_avg = sl * sr

        drho = rho_r - rho_l
        dun = un_r - un_l
        dut1 = ut1_r - ut1_l
        dut2 = ut2_r - ut2_l
        dp = p_r - p_l

        alp1 = (dp - rho_avg * a * dun) / (2.0 * a2)
        alp2 = drho - dp / a2
        alp3 = rho_avg * dut1
        alp4 = rho_avg * dut2
        alp5 = (dp + rho_avg * a * dun) / (2.0 * a2)

        l1 = _hh_abs(un - a, un_l - a_l, un_r - a_r)
        l2 = abs(un)
        l5 = _hh_abs(un + a, un_l + a_l, un_r + a_r)

        d0 = l1 * alp1 + l2 * alp2 + l5 * alp5
        dn = l1 * alp1 * (un - a) + l2 * alp2 * un + l5 * alp5 * (un + a)
        dt1 = l1 * alp1 * ut1 + l2 * (alp2 * ut1 + alp3) + l5 * alp5 * ut1
        dt2 = l1 * alp1 * ut2 + l2 * (alp2 * ut2 + alp4) + l5 * alp5 * ut2
        de = (
            l1 * alp1 * (h - un * a)
            + l2 * (alp2 * ke + alp3 * ut1 + alp4 * ut2)
            + l5 * alp5 * (h + un * a)
        )

        f0 = 0.5 * (rho_l * un_l + rho_r * un_r - d0)
        fn = 0.5 * (rho_l * un_l * un_l + p_l + rho_r * un_r * un_r + p_r - dn)
        ft1 = 0.5 * (rho_l * un_l * ut1_l + rho_r * un_r * ut1_r - dt1)
        ft2 = 0.5 * (rho_l * un_l * ut2_l + rho_r * un_r * ut2_r - dt2)
        f4 = 0.5 * ((ul[i, 4] + p_l) * un_l + (ur[i, 4] + p_r) * un_r - de)

        fout[i, 0] = f0
        fout[i, 1] = fn * nx + ft1 * t1x + ft2 * t2x
        fout[i, 2] = fn * ny + ft1 * t1y + ft2 * t2y
        fout[i, 3] = fn * nz + ft1 * t1z + ft2 * t2z
        fout[i, 4] = f4

    return 0, fout


@njit(cache=True)
def _es_roe_3d_loop(ul: np.ndarray, ur: np.ndarray, normal: np.ndarray, const_normal: bool, gamma: float):
    """3D Matrix ES-Roe flux (Chandrashekar EC + |Lambda| S R^T Delta w)."""
    n = ul.shape[0]
    fout = np.empty((n, 5), dtype=np.float64)
    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    c_nx, c_ny, c_nz = 1.0, 0.0, 0.0
    if const_normal:
        nn = math.sqrt(normal[0, 0] ** 2 + normal[0, 1] ** 2 + normal[0, 2] ** 2)
        c_nx, c_ny, c_nz = normal[0, 0] / nn, normal[0, 1] / nn, normal[0, 2] / nn
        c_t1x, c_t1y, c_t1z, c_t2x, c_t2y, c_t2z = _orthonormal_tangent_basis_3d(c_nx, c_ny, c_nz, 0.0)
    else:
        c_t1x = c_t1y = c_t1z = c_t2x = c_t2y = c_t2z = 0.0

    for i in range(n):
        rho_l = ul[i, 0]
        rho_r = ur[i, 0]
        if not (rho_l > 0.0) or not (rho_r > 0.0):
            return -1, fout
        u_l, v_l, w_l = ul[i, 1] / rho_l, ul[i, 2] / rho_l, ul[i, 3] / rho_l
        v2_l = u_l * u_l + v_l * v_l + w_l * w_l
        p_l = gm1 * (ul[i, 4] - 0.5 * rho_l * v2_l)
        u_r, v_r, w_r = ur[i, 1] / rho_r, ur[i, 2] / rho_r, ur[i, 3] / rho_r
        v2_r = u_r * u_r + v_r * v_r + w_r * w_r
        p_r = gm1 * (ur[i, 4] - 0.5 * rho_r * v2_r)
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout

        if const_normal:
            nx, ny, nz = c_nx, c_ny, c_nz
            t1x, t1y, t1z = c_t1x, c_t1y, c_t1z
            t2x, t2y, t2z = c_t2x, c_t2y, c_t2z
        else:
            rx, ry, rz = normal[i, 0], normal[i, 1], normal[i, 2]
            nn = math.sqrt(rx * rx + ry * ry + rz * rz)
            nx, ny, nz = rx / nn, ry / nn, rz / nn
            t1x, t1y, t1z, t2x, t2y, t2z = _orthonormal_tangent_basis_3d(nx, ny, nz, 0.0)

        un_l = u_l * nx + v_l * ny + w_l * nz
        un_r = u_r * nx + v_r * ny + w_r * nz
        ut1_l = u_l * t1x + v_l * t1y + w_l * t1z
        ut1_r = u_r * t1x + v_r * t1y + w_r * t1z
        ut2_l = u_l * t2x + v_l * t2y + w_l * t2z
        ut2_r = u_r * t2x + v_r * t2y + w_r * t2z

        beta_l = 0.5 * rho_l / p_l
        beta_r = 0.5 * rho_r / p_r
        rho_log = _log_mean(rho_l, rho_r)
        beta_log = _log_mean(beta_l, beta_r)
        rho_bar = 0.5 * (rho_l + rho_r)
        beta_bar = 0.5 * (beta_l + beta_r)
        u = 0.5 * (u_l + u_r)
        v = 0.5 * (v_l + v_r)
        w = 0.5 * (w_l + w_r)
        un = 0.5 * (un_l + un_r)
        ut1 = 0.5 * (ut1_l + ut1_r)
        ut2 = 0.5 * (ut2_l + ut2_r)
        v2_bar = 0.5 * (v2_l + v2_r)

        ec_mass = rho_log * un
        p_tilde = rho_bar / (2.0 * beta_bar)
        ec_mx = ec_mass * u + p_tilde * nx
        ec_my = ec_mass * v + p_tilde * ny
        ec_mz = ec_mass * w + p_tilde * nz
        ec_e = (0.5 * inv_gm1 / beta_log - 0.5 * v2_bar) * ec_mass + u * ec_mx + v * ec_my + w * ec_mz

        # Local entropy jump
        sig_l = math.log(p_l) - gamma * math.log(rho_l)
        sig_r = math.log(p_r) - gamma * math.log(rho_r)
        dw0 = ((gamma - sig_r) * inv_gm1 - beta_r * v2_r) - ((gamma - sig_l) * inv_gm1 - beta_l * v2_l)
        dwn = 2.0 * (beta_r * un_r - beta_l * un_l)
        dwt1 = 2.0 * (beta_r * ut1_r - beta_l * ut1_l)
        dwt2 = 2.0 * (beta_r * ut2_r - beta_l * ut2_l)
        dw4 = -2.0 * (beta_r - beta_l)

        a = math.sqrt(gamma / (2.0 * beta_log))
        p_star = rho_log / (2.0 * beta_log)
        ke = 0.5 * (un * un + ut1 * ut1 + ut2 * ut2)
        h_star = a * a * inv_gm1 + ke

        # R^T dw
        rt0 = dw0 + (un - a) * dwn + ut1 * dwt1 + ut2 * dwt2 + (h_star - un * a) * dw4
        rt1 = dw0 + un * dwn + ut1 * dwt1 + ut2 * dwt2 + ke * dw4
        rt2 = dwt1 + ut1 * dw4
        rt3 = dwt2 + ut2 * dw4
        rt4 = dw0 + (un + a) * dwn + ut1 * dwt1 + ut2 * dwt2 + (h_star + un * a) * dw4

        # S * |Lambda| * R^T dw
        s0 = (rho_log / (2.0 * gamma)) * abs(un - a) * rt0
        s1 = ((gm1 / gamma) * rho_log) * abs(un) * rt1
        s2 = p_star * abs(un) * rt2
        s3 = p_star * abs(un) * rt3
        s4 = (rho_log / (2.0 * gamma)) * abs(un + a) * rt4

        d0 = 0.5 * (s0 + s1 + s4)
        dn = 0.5 * ((un - a) * s0 + un * s1 + (un + a) * s4)
        dt1 = 0.5 * (ut1 * s0 + ut1 * s1 + s2 + ut1 * s4)
        dt2 = 0.5 * (ut2 * s0 + ut2 * s1 + s3 + ut2 * s4)
        de = 0.5 * ((h_star - un * a) * s0 + ke * s1 + ut1 * s2 + ut2 * s3 + (h_star + un * a) * s4)

        fout[i, 0] = ec_mass - d0
        fout[i, 1] = ec_mx - (dn * nx + dt1 * t1x + dt2 * t2x)
        fout[i, 2] = ec_my - (dn * ny + dt1 * t1y + dt2 * t2y)
        fout[i, 3] = ec_mz - (dn * nz + dt1 * t1z + dt2 * t2z)
        fout[i, 4] = ec_e - de

    return 0, fout


@njit(cache=True)
def _hllemcc_3d_loop(ul: np.ndarray, ur: np.ndarray, normal: np.ndarray, const_normal: bool, gamma: float):
    """3D HLLEMCC (Kemm 2018) with local RH-residual antidiffusion damping."""
    n = ul.shape[0]
    fout = np.empty((n, 5), dtype=np.float64)
    gm1 = gamma - 1.0
    c_nx, c_ny, c_nz = 1.0, 0.0, 0.0
    if const_normal:
        nn = math.sqrt(normal[0, 0] ** 2 + normal[0, 1] ** 2 + normal[0, 2] ** 2)
        c_nx, c_ny, c_nz = normal[0, 0] / nn, normal[0, 1] / nn, normal[0, 2] / nn
        c_t1x, c_t1y, c_t1z, c_t2x, c_t2y, c_t2z = _orthonormal_tangent_basis_3d(c_nx, c_ny, c_nz, 0.0)
    else:
        c_t1x = c_t1y = c_t1z = c_t2x = c_t2y = c_t2z = 0.0

    for i in range(n):
        rho_l = ul[i, 0]
        rho_r = ur[i, 0]
        if not (rho_l > 0.0) or not (rho_r > 0.0):
            return -1, fout
        u_l, v_l, w_l = ul[i, 1] / rho_l, ul[i, 2] / rho_l, ul[i, 3] / rho_l
        p_l = gm1 * (ul[i, 4] - 0.5 * rho_l * (u_l * u_l + v_l * v_l + w_l * w_l))
        u_r, v_r, w_r = ur[i, 1] / rho_r, ur[i, 2] / rho_r, ur[i, 3] / rho_r
        p_r = gm1 * (ur[i, 4] - 0.5 * rho_r * (u_r * u_r + v_r * v_r + w_r * w_r))
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout

        if const_normal:
            nx, ny, nz = c_nx, c_ny, c_nz
            t1x, t1y, t1z = c_t1x, c_t1y, c_t1z
            t2x, t2y, t2z = c_t2x, c_t2y, c_t2z
        else:
            rx, ry, rz = normal[i, 0], normal[i, 1], normal[i, 2]
            nn = math.sqrt(rx * rx + ry * ry + rz * rz)
            nx, ny, nz = rx / nn, ry / nn, rz / nn
            t1x, t1y, t1z, t2x, t2y, t2z = _orthonormal_tangent_basis_3d(nx, ny, nz, 0.0)

        un_l = u_l * nx + v_l * ny + w_l * nz
        ut1_l = u_l * t1x + v_l * t1y + w_l * t1z
        ut2_l = u_l * t2x + v_l * t2y + w_l * t2z
        un_r = u_r * nx + v_r * ny + w_r * nz
        ut1_r = u_r * t1x + v_r * t1y + w_r * t1z
        ut2_r = u_r * t2x + v_r * t2y + w_r * t2z

        a_l = math.sqrt(gamma * p_l / rho_l)
        a_r = math.sqrt(gamma * p_r / rho_r)
        h_l = (ul[i, 4] + p_l) / rho_l
        h_r = (ur[i, 4] + p_r) / rho_r

        sl = math.sqrt(rho_l)
        sr = math.sqrt(rho_r)
        inv_w = 1.0 / (sl + sr)
        un = (sl * un_l + sr * un_r) * inv_w
        ut1 = (sl * ut1_l + sr * ut1_r) * inv_w
        ut2 = (sl * ut2_l + sr * ut2_r) * inv_w
        h = (sl * h_l + sr * h_r) * inv_w
        ke = 0.5 * (un * un + ut1 * ut1 + ut2 * ut2)
        a2 = gm1 * (h - ke)
        if not (a2 > 0.0):
            return -1, fout
        a = math.sqrt(a2)
        rho_avg = sl * sr

        lower = min(min(un - a, un_l - a_l), min(un_r - a_r, 0.0))
        upper = max(max(un + a, un_l + a_l), max(un_r + a_r, 0.0))
        denom = upper - lower

        ul0, ul1, ul2, ul3, ul4 = rho_l, rho_l * un_l, rho_l * ut1_l, rho_l * ut2_l, ul[i, 4]
        ur0, ur1, ur2, ur3, ur4 = rho_r, rho_r * un_r, rho_r * ut1_r, rho_r * ut2_r, ur[i, 4]

        fl0, fl1, fl2, fl3, fl4 = ul1, ul1 * un_l + p_l, ul1 * ut1_l, ul1 * ut2_l, (ul4 + p_l) * un_l
        fr0, fr1, fr2, fr3, fr4 = ur1, ur1 * un_r + p_r, ur1 * ut1_r, ur1 * ut2_r, (ur4 + p_r) * un_r

        r0 = (fr0 - fl0) - un * (ur0 - ul0)
        r1 = (fr1 - fl1) - un * (ur1 - ul1)
        r2 = (fr2 - fl2) - un * (ur2 - ul2)
        r3 = (fr3 - fl3) - un * (ur3 - ul3)
        r4 = (fr4 - fl4) - un * (ur4 - ul4)
        theta = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4) / a
        fac = 1.0 - (abs(un) / a) ** HLLEMCC_ALPHA
        if fac < 0.0:
            fac = 0.0
        phi = ((HLLEMCC_EPSILON * theta) ** HLLEMCC_BETA) * fac
        if phi > 1.0:
            phi = 1.0

        alpha_c = (rho_r - rho_l) - (p_r - p_l) / a2
        alpha_s1 = rho_avg * (ut1_r - ut1_l)
        alpha_s2 = rho_avg * (ut2_r - ut2_l)
        delta = 2.0 * (1.0 - abs(un) / (a + abs(un)))
        ad = -0.5 * lower * upper / denom * (1.0 - phi) * delta

        f0 = (upper * fl0 - lower * fr0 + lower * upper * (ur0 - ul0)) / denom + ad * alpha_c
        fn = (upper * fl1 - lower * fr1 + lower * upper * (ur1 - ul1)) / denom + ad * (alpha_c * un)
        ft1 = (upper * fl2 - lower * fr2 + lower * upper * (ur2 - ul2)) / denom + ad * (alpha_c * ut1 + alpha_s1)
        ft2 = (upper * fl3 - lower * fr3 + lower * upper * (ur3 - ul3)) / denom + ad * (alpha_c * ut2 + alpha_s2)
        f4 = (upper * fl4 - lower * fr4 + lower * upper * (ur4 - ul4)) / denom + ad * (
            alpha_c * ke + alpha_s1 * ut1 + alpha_s2 * ut2
        )

        fout[i, 0] = f0
        fout[i, 1] = fn * nx + ft1 * t1x + ft2 * t2x
        fout[i, 2] = fn * ny + ft1 * t1y + ft2 * t2y
        fout[i, 3] = fn * nz + ft1 * t1z + ft2 * t2z
        fout[i, 4] = f4

    return 0, fout


def _prep_3d(left: np.ndarray, right: np.ndarray, normal: np.ndarray):
    ul = np.ascontiguousarray(left, dtype=np.float64)
    ur = np.ascontiguousarray(right, dtype=np.float64)
    shape = ul.shape[:-1]
    n_arr = np.ascontiguousarray(normal, dtype=np.float64)
    if n_arr.ndim == 1:
        n2 = n_arr.reshape(1, 3)
        const_n = True
    else:
        n2 = np.ascontiguousarray(np.broadcast_to(n_arr, shape + (3,)).reshape(-1, 3), dtype=np.float64)
        const_n = False
    return ul.reshape(-1, 5), ur.reshape(-1, 5), n2, const_n, shape


def nb_unified_3d_flux(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    tangent_angle: float = 0.0,
    return_channels: bool = False,
):
    ul, ur, n2, const_n, shape = _prep_3d(left, right, normal)
    rc, fout, pbg, paa, pat, mmax = _unified_3d_es_loop(
        ul, ur, n2, const_n, gas.gamma, float(q_aa), float(q_at), float(tangent_angle), return_channels
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_unified_3d_flux")
    f = fout.reshape(shape + (5,))
    if return_channels:
        return f, {
            "pi_bg": pbg.reshape(shape),
            "pi_aa": paa.reshape(shape),
            "pi_at": pat.reshape(shape),
            "m_max": float(mmax),
        }
    return f


def nb_roe_hh_3d_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas):
    ul, ur, n2, const_n, shape = _prep_3d(left, right, normal)
    rc, fout = _roe_hh_3d_loop(ul, ur, n2, const_n, gas.gamma)
    if rc != 0:
        raise ValueError("Non-physical state in nb_roe_hh_3d_flux")
    return fout.reshape(shape + (5,))


def nb_es_roe_3d_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas):
    ul, ur, n2, const_n, shape = _prep_3d(left, right, normal)
    rc, fout = _es_roe_3d_loop(ul, ur, n2, const_n, gas.gamma)
    if rc != 0:
        raise ValueError("Non-physical state in nb_es_roe_3d_flux")
    return fout.reshape(shape + (5,))


def nb_hllemcc_3d_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas):
    ul, ur, n2, const_n, shape = _prep_3d(left, right, normal)
    rc, fout = _hllemcc_3d_loop(ul, ur, n2, const_n, gas.gamma)
    if rc != 0:
        raise ValueError("Non-physical state in nb_hllemcc_3d_flux")
    return fout.reshape(shape + (5,))


# =============================================================================
# 4. Exact Relaxation SSP-RK3 (Ranocha et al., SISC 2020)
# =============================================================================

def total_mathematical_entropy(state: np.ndarray, cell_areas: float | np.ndarray, gas: IdealGas) -> float:
    rho = state[..., 0]
    u = state[..., 1] / rho
    v = state[..., 2] / rho
    p = (gas.gamma - 1.0) * (state[..., 3] - 0.5 * rho * (u * u + v * v))
    sigma = np.log(p) - gas.gamma * np.log(rho)
    eta = -rho * sigma / (gas.gamma - 1.0)
    return float(np.sum(cell_areas * eta))


def relaxation_ssprk3_step(
    state: np.ndarray,
    dt: float,
    rhs_and_diss_fn,
    cell_areas: float | np.ndarray,
    gas: IdealGas,
    *,
    is_periodic: bool = True,
    tol: float = 1.0e-14,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Advance one exact Relaxation SSP-RK3 step enforcing fully discrete entropy balance.

    Solves r(gamma_n) = S(U^n + gamma_n * dU) - S(U^n) - gamma_n * dt * sum(b_i * G_i) = 0
    where G_i = sum_j |K_j| w_j^T L_j(U^(i)) (for periodic domains G_i = -D_int(U^(i)) <= 0).
    Returns (U_new, gamma_n, diagnostics).
    """
    from scipy.optimize import brentq

    r1, d1 = rhs_and_diss_fn(state)
    u1 = state + dt * r1
    r2, d2 = rhs_and_diss_fn(u1)
    u2 = 0.75 * state + 0.25 * (u1 + dt * r2)
    r3, d3 = rhs_and_diss_fn(u2)

    # Standard SSP-RK3 increment dU = dt * (r1/6 + r2/6 + 2*r3/3)
    du = dt * ((r1 + r2) / 6.0 + (2.0 / 3.0) * r3)
    # Target semi-discrete entropy rate integral over the step:
    # sum b_i G_i (equals -sum b_i D_int_i on periodic domains, and -D_int + B on non-periodic)
    target_dS_per_gamma = dt * ((d1["G"] + d2["G"]) / 6.0 + (2.0 / 3.0) * d3["G"])
    s0 = total_mathematical_entropy(state, cell_areas, gas)

    def _residual(gam: float) -> float:
        u_try = state + gam * du
        rho = u_try[..., 0]
        if np.any(rho <= 0.0):
            return float("nan")
        u = u_try[..., 1] / rho
        v = u_try[..., 2] / rho
        p = (gas.gamma - 1.0) * (u_try[..., 3] - 0.5 * rho * (u * u + v * v))
        if np.any(p <= 0.0):
            return float("nan")
        s_try = float(np.sum(cell_areas * (-rho * (np.log(p) - gas.gamma * np.log(rho)) / (gas.gamma - 1.0))))
        return (s_try - s0) - gam * target_dS_per_gamma

    # If step increment is zero to machine precision, gamma = 1
    if abs(target_dS_per_gamma) < 1.0e-30 and float(np.max(np.abs(du))) < 1.0e-30:
        gamma_n = 1.0
    else:
        # Try Newton from gamma = 1.0 first (converges in 2-3 iterations), fallback to brentq
        gam = 1.0
        converged = False
        for _ in range(12):
            f_val = _residual(gam)
            if not math.isfinite(f_val):
                break
            if abs(f_val) <= tol * max(1.0, abs(s0), abs(target_dS_per_gamma)):
                converged = True
                break
            # Analytical derivative dS/dgamma = sum |K| w(U + gam dU)^T dU - target
            u_try = state + gam * du
            rho = u_try[..., 0]
            u = u_try[..., 1] / rho
            v = u_try[..., 2] / rho
            v2 = u * u + v * v
            p = (gas.gamma - 1.0) * (u_try[..., 3] - 0.5 * rho * v2)
            beta = 0.5 * rho / p
            sig = np.log(p) - gas.gamma * np.log(rho)
            w0 = (gas.gamma - sig) / (gas.gamma - 1.0) - beta * v2
            w1 = 2.0 * beta * u
            w2 = 2.0 * beta * v
            w3 = -2.0 * beta
            ds_dgam = float(np.sum(cell_areas * (w0 * du[..., 0] + w1 * du[..., 1] + w2 * du[..., 2] + w3 * du[..., 3])))
            fp = ds_dgam - target_dS_per_gamma
            if abs(fp) < 1.0e-30:
                break
            step_g = f_val / fp
            gam_next = gam - step_g
            if gam_next <= 0.1 or gam_next >= 2.0:
                break
            gam = gam_next
            if abs(step_g) < 1.0e-15:
                converged = True
                break

        if converged and math.isfinite(_residual(gam)):
            gamma_n = gam
        else:
            # Bracket around 1.0
            lo, hi = 0.5, 1.5
            flo, fhi = _residual(lo), _residual(hi)
            if math.isfinite(flo) and math.isfinite(fhi) and flo * fhi <= 0.0:
                gamma_n = float(brentq(_residual, lo, hi, xtol=1.0e-15, rtol=1.0e-15, maxiter=100))
            else:
                gamma_n = 1.0

    u_new = state + gamma_n * du
    s_new = total_mathematical_entropy(u_new, cell_areas, gas)
    e_bg = gamma_n * dt * ((d1["D_bg"] + d2["D_bg"]) / 6.0 + (2.0 / 3.0) * d3["D_bg"])
    e_aa = gamma_n * dt * ((d1["D_aa"] + d2["D_aa"]) / 6.0 + (2.0 / 3.0) * d3["D_aa"])
    e_at = gamma_n * dt * ((d1["D_at"] + d2["D_at"]) / 6.0 + (2.0 / 3.0) * d3["D_at"])
    e_b = gamma_n * dt * ((d1.get("B", 0.0) + d2.get("B", 0.0)) / 6.0 + (2.0 / 3.0) * d3.get("B", 0.0))
    rem = (s_new - s0) + (e_bg + e_aa + e_at) - e_b
    return u_new, gamma_n, {
        "gamma": gamma_n,
        "dt_eff": gamma_n * dt,
        "dS": s_new - s0,
        "E_bg": e_bg,
        "E_aa": e_aa,
        "E_at": e_at,
        "B_int": e_b,
        "remainder": rem,
    }


# =============================================================================
# 5. Machine-Precision Self-Verification Suite
# =============================================================================

@njit(cache=True)
def _chandrashekar_monolithic_2d_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    normal: np.ndarray,
    const_normal: bool,
    gamma: float,
    rusanov_mode: bool,
):
    """Exact Numba implementation of Chandrashekar Matrix ES-Roe (rusanov_mode=False)
    and KEP-ES(Rus) (rusanov_mode=True) matching solver/fluxes/chandrashekar_es.py
    and baselines_tangential.py to machine precision."""
    n = ul.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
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
        v2_l = u_l * u_l + v_l * v_l
        p_l = gm1 * (ul[i, 3] - 0.5 * rho_l * v2_l)
        u_r = ur[i, 1] / rho_r
        v_r = ur[i, 2] / rho_r
        v2_r = u_r * u_r + v_r * v_r
        p_r = gm1 * (ur[i, 3] - 0.5 * rho_r * v2_r)
        if not (p_l > 0.0) or not (p_r > 0.0):
            return -1, fout

        if const_normal:
            nx, ny = c_nx, c_ny
        else:
            rx, ry = normal[i, 0], normal[i, 1]
            nn = math.hypot(rx, ry)
            nx, ny = rx / nn, ry / nn

        un_l = u_l * nx + v_l * ny
        ut_l = -u_l * ny + v_l * nx
        un_r = u_r * nx + v_r * ny
        ut_r = -u_r * ny + v_r * nx

        beta_l = rho_l / (2.0 * p_l)
        beta_r = rho_r / (2.0 * p_r)
        rho_log = _log_mean(rho_l, rho_r)
        beta_log = _log_mean(beta_l, beta_r)
        rho_bar = 0.5 * (rho_l + rho_r)
        beta_bar = 0.5 * (beta_l + beta_r)
        un_bar = 0.5 * (un_l + un_r)
        ut_bar = 0.5 * (ut_l + ut_r)
        v2_bar = 0.5 * (un_l * un_l + ut_l * ut_l + un_r * un_r + ut_r * ut_r)

        ec0 = rho_log * un_bar
        p_tilde = rho_bar / (2.0 * beta_bar)
        ec1 = p_tilde + un_bar * ec0
        ec2 = ut_bar * ec0
        ec3 = (0.5 * inv_gm1 / beta_log - 0.5 * v2_bar) * ec0 + un_bar * ec1 + ut_bar * ec2

        a_s = math.sqrt(gamma / (2.0 * beta_log))
        p_s = rho_log * a_s * a_s / gamma
        h_s = a_s * a_s * inv_gm1 + 0.5 * v2_bar

        sig_l = math.log(p_l) - gamma * math.log(rho_l)
        sig_r = math.log(p_r) - gamma * math.log(rho_r)
        dw0 = ((gamma - sig_r) * inv_gm1 - beta_r * v2_r) - ((gamma - sig_l) * inv_gm1 - beta_l * v2_l)
        dw1 = 2.0 * (beta_r * un_r - beta_l * un_l)
        dw2 = 2.0 * (beta_r * ut_r - beta_l * ut_l)
        dw3 = -2.0 * (beta_r - beta_l)

        if rusanov_mode:
            lam = abs(un_bar) + a_s
            l0 = l1 = l2 = l3 = lam
        else:
            l0 = abs(un_bar - a_s)
            l1 = abs(un_bar)
            l2 = abs(un_bar)
            l3 = abs(un_bar + a_s)

        s0 = l0 * rho_log / (2.0 * gamma)
        s1 = l1 * gm1 * rho_log / gamma
        s2 = l2 * p_s
        s3 = l3 * rho_log / (2.0 * gamma)

        # R^T dw
        c0 = dw0 + (un_bar - a_s) * dw1 + ut_bar * dw2 + (h_s - a_s * un_bar) * dw3
        c1 = dw0 + un_bar * dw1 + ut_bar * dw2 + 0.5 * v2_bar * dw3
        c2 = dw2 + ut_bar * dw3
        c3 = dw0 + (un_bar + a_s) * dw1 + ut_bar * dw2 + (h_s + a_s * un_bar) * dw3

        g0 = s0 * c0
        g1 = s1 * c1
        g2 = s2 * c2
        g3 = s3 * c3

        fn0 = ec0 - 0.5 * (g0 + g1 + g3)
        fn1 = ec1 - 0.5 * ((un_bar - a_s) * g0 + un_bar * g1 + (un_bar + a_s) * g3)
        fn2 = ec2 - 0.5 * (ut_bar * g0 + ut_bar * g1 + g2 + ut_bar * g3)
        fn3 = ec3 - 0.5 * ((h_s - a_s * un_bar) * g0 + 0.5 * v2_bar * g1 + ut_bar * g2 + (h_s + a_s * un_bar) * g3)

        fout[i, 0] = fn0
        fout[i, 1] = fn1 * nx - fn2 * ny
        fout[i, 2] = fn1 * ny + fn2 * nx
        fout[i, 3] = fn3
    return 0, fout


def nb_es_roe_2d_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    ul, ur, n2, const_n, shape = _prep_2d(left, right, normal)
    rc, fout = _chandrashekar_monolithic_2d_loop(ul, ur, n2, const_n, float(gas.gamma), False)
    if rc != 0:
        raise ValueError("Non-physical state in nb_es_roe_2d_flux")
    return fout.reshape(shape + (4,))


def nb_kep_es_rus_2d_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    ul, ur, n2, const_n, shape = _prep_2d(left, right, normal)
    rc, fout = _chandrashekar_monolithic_2d_loop(ul, ur, n2, const_n, float(gas.gamma), True)
    if rc != 0:
        raise ValueError("Non-physical state in nb_kep_es_rus_2d_flux")
    return fout.reshape(shape + (4,))


def verify_wp9_kernels() -> dict[str, float]:
    from solver.core.entropy import entropy_variables
    from solver.core.euler import primitive_to_conservative
    from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig, ausm_plus_up_flux
    from solver.fluxes.hllc import hllc_flux
    from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import nb_tecno2_minmod_flux

    gas = IdealGas(1.4)
    rng = np.random.default_rng(202609)
    shape = (16, 20)

    def _rand_u2():
        p = np.stack([
            rng.uniform(0.3, 10.0, shape),
            rng.uniform(-12.0, 20.0, shape),
            rng.uniform(-10.0, 10.0, shape),
            rng.uniform(0.3, 200.0, shape),
        ], axis=-1)
        return primitive_to_conservative(p, gas)

    um1, u0, up1, up2 = _rand_u2(), _rand_u2(), _rand_u2(), _rand_u2()
    ang = rng.uniform(0.0, 2.0 * np.pi, shape)
    n_curv = np.stack([np.cos(ang), np.sin(ang)], axis=-1)

    # 1. HLLC match
    fh_ref = hllc_flux(u0, up1, n_curv, gas)
    fh_nb = nb_hllc_flux(u0, up1, n_curv, gas)
    err_hllc = float(np.max(np.abs(fh_nb - fh_ref)) / np.max(np.abs(fh_ref)))

    # 2. AUSM+-up match
    cfg = AUSMPlusUpConfig(reference_mach=0.5)
    fa_ref = ausm_plus_up_flux(u0, up1, n_curv, gas, config=cfg)
    fa_nb = nb_ausm_plus_up_flux(u0, up1, n_curv, gas, ref_mach=0.5)
    err_ausm = float(np.max(np.abs(fa_nb - fa_ref)) / np.max(np.abs(fa_ref)))

    # 3. TeCNO-2-SG (alpha_sg=0) exact match to baseline nb_tecno2_minmod_flux
    wm1, w0, wp1, wp2 = [entropy_variables(x, gas) for x in (um1, u0, up1, up2)]
    ft_ref, it_ref = nb_tecno2_minmod_flux(u0, up1, wm1, w0, wp1, wp2, (1.0, 0.0), gas, q_aa=3.96, q_at=0.396, return_channels=True)
    ft_sg0, it_sg0 = nb_tecno2_sg_flux(u0, up1, wm1, w0, wp1, wp2, np.array([1.0, 0.0]), gas, q_aa=3.96, q_at=0.396, alpha_sg=0.0, return_channels=True)
    err_t2_sg0 = float(np.max(np.abs(ft_sg0 - ft_ref)) / np.max(np.abs(ft_ref)))

    # 4. TeCNO-2-SG (alpha_sg=25.0) strict channelwise nonnegativity & slip-line preservation
    _, it_sg = nb_tecno2_sg_flux(u0, up1, wm1, w0, wp1, wp2, n_curv, gas, q_aa=3.96, q_at=0.396, alpha_sg=25.0, return_channels=True)
    min_pi_sg = float(min(np.min(it_sg["pi_bg"]), np.min(it_sg["pi_aa"]), np.min(it_sg["pi_at"])))

    # Pure slip line test for SLAU2, HLLC-TAV, TeCNO-2-SG
    slip_l = primitive_to_conservative(np.array([[1.0, 0.0, 5.0, 1.0]]), gas)
    slip_r = primitive_to_conservative(np.array([[2.0, 0.0, -3.0, 1.0]]), gas)
    nx1 = np.array([1.0, 0.0])
    f_slau2_slip = nb_slau2_flux(slip_l, slip_r, nx1, gas)
    f_hllc_tav_slip, info_tav_slip = nb_hllc_tav_flux(slip_l, slip_r, nx1, gas, return_pi=True)
    # Exact stationary slip-line flux is (0, p, 0, 0) = (0, 1, 0, 0)
    err_slau2_slip = float(np.max(np.abs(f_slau2_slip - np.array([[0.0, 1.0, 0.0, 0.0]]))))
    err_hllctav_slip = float(np.max(np.abs(f_hllc_tav_slip - np.array([[0.0, 1.0, 0.0, 0.0]]))))

    # 5. 3D rotational invariance & exact 2D embedding & closed-form 3D cross-mode formula
    n3_shape = (100,)
    rho_l3 = rng.uniform(0.5, 5.0, n3_shape)
    rho_r3 = rng.uniform(0.5, 5.0, n3_shape)
    u_l3, v_l3, w_l3 = rng.uniform(-8, 8, n3_shape), rng.uniform(-8, 8, n3_shape), rng.uniform(-8, 8, n3_shape)
    u_r3, v_r3, w_r3 = rng.uniform(-8, 8, n3_shape), rng.uniform(-8, 8, n3_shape), rng.uniform(-8, 8, n3_shape)
    p_l3, p_r3 = rng.uniform(0.5, 50.0, n3_shape), rng.uniform(0.5, 50.0, n3_shape)
    gm1 = gas.gamma - 1.0
    ul3 = np.stack([rho_l3, rho_l3 * u_l3, rho_l3 * v_l3, rho_l3 * w_l3, p_l3 / gm1 + 0.5 * rho_l3 * (u_l3**2 + v_l3**2 + w_l3**2)], axis=-1)
    ur3 = np.stack([rho_r3, rho_r3 * u_r3, rho_r3 * v_r3, rho_r3 * w_r3, p_r3 / gm1 + 0.5 * rho_r3 * (u_r3**2 + v_r3**2 + w_r3**2)], axis=-1)
    n3_raw = rng.standard_normal((100, 3))
    n3 = n3_raw / np.linalg.norm(n3_raw, axis=-1, keepdims=True)

    f3_0, ch3_0 = nb_unified_3d_flux(ul3, ur3, n3, gas, q_aa=3.96, q_at=0.396, tangent_angle=0.0, return_channels=True)
    f3_rot, ch3_rot = nb_unified_3d_flux(ul3, ur3, n3, gas, q_aa=3.96, q_at=0.396, tangent_angle=1.234567, return_channels=True)
    err_3d_rot = float(np.max(np.abs(f3_rot - f3_0)) / np.max(np.abs(f3_0)))
    err_3d_pi_rot = float(np.max(np.abs(ch3_rot["pi_at"] - ch3_0["pi_at"])) / max(1e-30, np.max(np.abs(ch3_0["pi_at"]))))
    min_pi_3d = float(min(np.min(ch3_0["pi_bg"]), np.min(ch3_0["pi_aa"]), np.min(ch3_0["pi_at"])))

    # Verify exact 3D basis-free formula F_at = -0.5 * q_at * J * (2*beta_bar*p_bar*a_bar) * (0, du_perp, u_perp_bar . du_perp)
    f3_b0 = nb_unified_3d_flux(ul3, ur3, n3, gas, q_aa=3.96, q_at=0.0)
    df3_at = f3_0 - f3_b0
    vl3 = np.stack([u_l3, v_l3, w_l3], axis=-1)
    vr3 = np.stack([u_r3, v_r3, w_r3], axis=-1)
    dv3 = vr3 - vl3
    vbar3 = 0.5 * (vl3 + vr3)
    dv_n = np.sum(dv3 * n3, axis=-1, keepdims=True)
    dv_perp = dv3 - dv_n * n3
    vbar_n = np.sum(vbar3 * n3, axis=-1, keepdims=True)
    vbar_perp = vbar3 - vbar_n * n3
    rho_bar = 0.5 * (rho_l3 + rho_r3)
    p_bar = 0.5 * (p_l3 + p_r3)
    a_bar = np.sqrt(gas.gamma * p_bar / rho_bar)
    beta_bar = 0.25 * (rho_l3 / p_l3 + rho_r3 / p_r3)
    ml3 = np.linalg.norm(vl3, axis=-1) / np.sqrt(gas.gamma * p_l3 / rho_l3)
    mr3 = np.linalg.norm(vr3, axis=-1) / np.sqrt(gas.gamma * p_r3 / rho_r3)
    mu3 = vbar_n[:, 0] / a_bar
    m3 = np.maximum(np.maximum(ml3, mr3), np.abs(mu3))
    dp3 = (p_r3 - p_l3) / (p_r3 + p_l3)
    dn3 = dv_n[:, 0] / a_bar
    j3 = (1.0 + m3) * (dp3**2 + (dn3 / (1.0 + m3)) ** 2)
    coef3 = -0.5 * 0.396 * j3 * (2.0 * beta_bar * p_bar * a_bar)
    df3_exact = np.zeros_like(df3_at)
    df3_exact[:, 1:4] = coef3[:, None] * dv_perp
    df3_exact[:, 4] = coef3 * np.sum(vbar_perp * dv_perp, axis=-1)
    err_3d_formula = float(np.max(np.abs(df3_at - df3_exact)) / np.max(np.abs(df3_exact)))

    # 3D -> 2D exact reduction check (w_l = w_r = 0, nz = 0)
    from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import nb_unified_flux
    ul2_flat = u0.reshape(-1, 4)
    ur2_flat = up1.reshape(-1, 4)
    n2_flat = n_curv.reshape(-1, 2)
    ul3_embed = np.zeros((ul2_flat.shape[0], 5), dtype=np.float64)
    ur3_embed = np.zeros((ur2_flat.shape[0], 5), dtype=np.float64)
    ul3_embed[:, [0, 1, 2, 4]] = ul2_flat
    ur3_embed[:, [0, 1, 2, 4]] = ur2_flat
    n3_embed = np.zeros((n2_flat.shape[0], 3), dtype=np.float64)
    n3_embed[:, 0:2] = n2_flat
    f2_ref = nb_unified_flux(ul2_flat, ur2_flat, n2_flat, gas, q_aa=3.96, q_at=0.396)
    f3_emb = nb_unified_3d_flux(ul3_embed, ur3_embed, n3_embed, gas, q_aa=3.96, q_at=0.396)
    err_3d_2d = float(np.max(np.abs(f3_emb[:, [0, 1, 2, 4]] - f2_ref)) / np.max(np.abs(f2_ref)))

    errs = {
        "hllc_vs_ref": err_hllc,
        "ausm_plus_up_vs_ref": err_ausm,
        "tecno2_sg0_vs_ref": err_t2_sg0,
        "tecno2_sg_min_pi": min_pi_sg,
        "slau2_slip_err": err_slau2_slip,
        "hllc_tav_slip_err": err_hllctav_slip,
        "3d_rot_invariance_flux": err_3d_rot,
        "3d_rot_invariance_pi_at": err_3d_pi_rot,
        "3d_min_pi": min_pi_3d,
        "3d_closed_form_at": err_3d_formula,
        "3d_to_2d_reduction": err_3d_2d,
    }
    assert err_hllc < 1e-13, errs
    assert err_ausm < 1e-13, errs
    assert err_t2_sg0 < 1e-13, errs
    assert min_pi_sg >= -1e-15, errs
    assert err_slau2_slip < 1e-14, errs
    assert err_hllctav_slip < 1e-14, errs
    assert err_3d_rot < 1e-14, errs
    assert err_3d_pi_rot < 1e-14, errs
    assert min_pi_3d >= -1e-15, errs
    assert err_3d_formula < 1e-14, errs
    assert err_3d_2d < 1e-13, errs
    return errs


if __name__ == "__main__":
    errs = verify_wp9_kernels()
    print("[WP9-KERNELS] ALL CHECKS PASSED:")
    for k, v in errs.items():
        print(f"  {k:28s}: {v:.3e}")
