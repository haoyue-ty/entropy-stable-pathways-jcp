"""High-throughput machine-precision-equivalent evaluators for WP3 benchmarks.

Strictly preserves frozen ``solver/fluxes/cross_mode_ec_unified_v1.py`` untouched.
Uses Theorem 2.2's exact simultaneous orthogonal eigendecomposition
    D_w = V (Lambda_bg + Lambda_aa + Lambda_at) V^T
in scalar-unrolled vectorized NumPy (zero 4x4 matrix allocations) to evaluate the
identical numerical flux and channelwise entropy productions (Pi_bg, Pi_aa, Pi_at)
in a single fused pass, typically 6-10x faster than the 4x4 tensor reference.
"""
from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas
from solver.fluxes.chandrashekar_es import log_mean
from solver.fluxes.unbounded_cross_mode import BETA_A, C_TC

PRESSURE_EPS = 1.0e-14


def _unit_normal_components(normal: np.ndarray, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=float)
    if n.ndim == 1:
        norm = float(np.hypot(n[0], n[1]))
        nx = np.broadcast_to(n[0] / norm, shape)
        ny = np.broadcast_to(n[1] / norm, shape)
        return nx, ny
    norm = np.hypot(n[..., 0], n[..., 1])
    return n[..., 0] / norm, n[..., 1] / norm


def fast_unified_flux_and_channels(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    q_at: float,
    return_channels: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate exact frozen cross_mode_ec_unified_v1 flux (and optional channel Pi)."""
    gamma = gas.gamma
    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    g_root = np.sqrt(gm1)

    rho_l = left[..., 0]
    u_l = left[..., 1] / rho_l
    v_l = left[..., 2] / rho_l
    v2_l = u_l * u_l + v_l * v_l
    p_l = gm1 * (left[..., 3] - 0.5 * rho_l * v2_l)

    rho_r = right[..., 0]
    u_r = right[..., 1] / rho_r
    v_r = right[..., 2] / rho_r
    v2_r = u_r * u_r + v_r * v_r
    p_r = gm1 * (right[..., 3] - 0.5 * rho_r * v2_r)

    if np.any(rho_l <= 0.0) or np.any(rho_r <= 0.0) or np.any(p_l <= 0.0) or np.any(p_r <= 0.0):
        raise ValueError("Non-physical state in fast_unified_flux_and_channels")

    nx, ny = _unit_normal_components(normal, rho_l.shape)

    # Local normal/tangential velocities
    un_l = u_l * nx + v_l * ny
    ut_l = -u_l * ny + v_l * nx
    un_r = u_r * nx + v_r * ny
    ut_r = -u_r * ny + v_r * nx

    # 1. Exact Chandrashekar EC flux in global coordinates (identical to chandrashekar_ec_flux)
    beta_l = 0.5 * rho_l / p_l
    beta_r = 0.5 * rho_r / p_r
    rho_log = log_mean(rho_l, rho_r)
    beta_log = log_mean(beta_l, beta_r)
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

    # 2. Global entropy variable jump dw = w_r - w_l (single log pair!)
    # s_r - s_l = ln(p_r / p_l) - gamma * ln(rho_r / rho_l)
    ds = np.log(p_r / p_l) - gamma * np.log(rho_r / rho_l)
    dw0 = -ds * inv_gm1 - (beta_r * v2_r - beta_l * v2_l)
    dw1 = 2.0 * (beta_r * u_r - beta_l * u_l)
    dw2 = 2.0 * (beta_r * v_r - beta_l * v_l)
    dw3 = -2.0 * (beta_r - beta_l)

    # 3. Unbounded-Mach simultaneous eigendecomposition (Theorem 2.2, zero 4x4 alloc)
    u = 0.5 * (u_l + u_r)
    v = 0.5 * (v_l + v_r)
    p = 0.5 * (p_l + p_r)
    sound = np.sqrt(gamma * p / rho_bar)

    mach_l = np.sqrt(v2_l * rho_l / (gamma * p_l))
    mach_r = np.sqrt(v2_r * rho_r / (gamma * p_r))
    mu = un_bar / sound
    m = np.maximum(np.maximum(mach_l, mach_r), np.abs(mu))

    r = (1.0 - m) / (1.0 + m)
    theta = m * np.sqrt(1.0 + r * r)
    d = 0.5 * m * r
    det = np.maximum(m * m - mu * mu + 0.75 * m * m * r * r, 0.0)
    delta = np.hypot(d, mu)

    lam1 = theta + delta
    lam2 = np.divide(det, lam1, out=np.zeros_like(lam1), where=lam1 > 0.0)

    pos_d = d >= 0.0
    v1_x = np.where(pos_d, d + delta, mu)
    v1_y = np.where(pos_d, mu, delta - d)
    norm_q = np.hypot(v1_x, v1_y)
    nonzero = norm_q > 0.0
    q00 = np.divide(v1_x, norm_q, out=np.ones_like(norm_q), where=nonzero)
    q10 = np.divide(v1_y, norm_q, out=np.zeros_like(norm_q), where=nonzero)
    q01 = -q10
    q11 = q00

    delta_p = (p_r - p_l) / (p_r + p_l)
    delta_n_hat = ((un_r - un_l) / sound) / (1.0 + m)
    jump_scale = (1.0 + m) * (delta_p * delta_p + delta_n_hat * delta_n_hat)
    tau = m / (1.0 + m)

    # Basis columns of T = sqrt(a) * C * B_n:
    scale_v = np.sqrt(sound * rho_bar / gamma)
    ke = 0.5 * (u * u + v * v)
    h_tot = ke + (sound * sound) * inv_gm1
    sa = scale_v * sound

    # Dot products of T columns with dw:
    # t_col0 = scale_v * [1, u, v, h_tot]
    # t_col1 = sa * [0, nx, ny, un_bar]
    # t_col2 = sa * [0, -ny, nx, ut_bar]
    # t_col3 = -g_root * scale_v * [1, u, v, ke]
    tdw0 = scale_v * (dw0 + u * dw1 + v * dw2 + h_tot * dw3)
    tdw1 = sa * (nx * dw1 + ny * dw2 + un_bar * dw3)
    tdw2 = sa * (-ny * dw1 + nx * dw2 + ut_bar * dw3)
    tdw3 = (-g_root * scale_v) * (dw0 + u * dw1 + v * dw2 + ke * dw3)

    # Projections onto V = T * diag(Q, 1, 1):
    p0 = q00 * tdw0 + q10 * tdw1
    p1 = q01 * tdw0 + q11 * tdw1
    p2 = tdw2
    p3 = tdw3

    # Eigenvalues per channel
    lbg0 = BETA_A * lam1
    lbg1 = BETA_A * lam2
    lbg2 = C_TC * tau * m
    lbg3 = lbg2

    laa = float(q_aa) * jump_scale
    lat = float(q_at) * jump_scale

    lt0 = lbg0 + laa
    lt1 = lbg1 + laa
    lt2 = lbg2 + lat
    lt3 = lbg3

    # Coefficients in T-basis: Q * diag(lt0, lt1) * [p0, p1]
    c0 = 0.5 * lt0 * p0
    c1 = 0.5 * lt1 * p1
    ct0 = q00 * c0 + q01 * c1
    ct1 = q10 * c0 + q11 * c1
    ct2 = 0.5 * lt2 * p2
    ct3 = 0.5 * lt3 * p3

    sg = -g_root * scale_v
    d0 = scale_v * ct0 + sg * ct3
    d1 = scale_v * u * ct0 + sa * nx * ct1 - sa * ny * ct2 + sg * u * ct3
    d2 = scale_v * v * ct0 + sa * ny * ct1 + sa * nx * ct2 + sg * v * ct3
    d3 = scale_v * h_tot * ct0 + sa * un_bar * ct1 + sa * ut_bar * ct2 + sg * ke * ct3

    flux = np.empty_like(left, dtype=float)
    flux[..., 0] = ec_mass - d0
    flux[..., 1] = ec_mx - d1
    flux[..., 2] = ec_my - d2
    flux[..., 3] = ec_e - d3

    if not return_channels:
        return flux

    pi_bg = 0.5 * (lbg0 * p0 * p0 + lbg1 * p1 * p1 + lbg2 * p2 * p2 + lbg3 * p3 * p3)
    pi_aa = 0.5 * laa * (p0 * p0 + p1 * p1)
    pi_at = 0.5 * lat * (p2 * p2)
    return flux, {
        "pi_bg": pi_bg,
        "pi_aa": pi_aa,
        "pi_at": pi_at,
        "pi_total": pi_bg + pi_aa + pi_at,
        "m": m,
        "J": jump_scale,
    }


def fast_m4b_ns_tav_flux_and_channels(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    q_aa: float,
    c_tav: float,
    return_channels: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate Beccantini-style pressure-gated NS-TAV (M4b) on identical base flux."""
    if return_channels:
        base_flux, info = fast_unified_flux_and_channels(
            left, right, normal, gas, q_aa=q_aa, q_at=0.0, return_channels=True
        )
    else:
        base_flux = fast_unified_flux_and_channels(
            left, right, normal, gas, q_aa=q_aa, q_at=0.0, return_channels=False
        )
        info = None

    gamma = gas.gamma
    gm1 = gamma - 1.0
    rho_l = left[..., 0]
    u_l = left[..., 1] / rho_l
    v_l = left[..., 2] / rho_l
    p_l = gm1 * (left[..., 3] - 0.5 * rho_l * (u_l * u_l + v_l * v_l))

    rho_r = right[..., 0]
    u_r = right[..., 1] / rho_r
    v_r = right[..., 2] / rho_r
    p_r = gm1 * (right[..., 3] - 0.5 * rho_r * (u_r * u_r + v_r * v_r))

    nx, ny = _unit_normal_components(normal, rho_l.shape)
    ut_l = -u_l * ny + v_l * nx
    ut_r = -u_r * ny + v_r * nx
    rho_bar = 0.5 * (rho_l + rho_r)
    p_bar = 0.5 * (p_l + p_r)
    sound = np.sqrt(gamma * p_bar / rho_bar)
    ut_bar = 0.5 * (ut_l + ut_r)
    gate = np.abs(p_r - p_l) / (p_r + p_l + PRESSURE_EPS)
    mu = float(c_tav) * rho_bar * sound * gate
    dut = ut_r - ut_l
    f_mt = -mu * dut
    f_e = -mu * ut_bar * dut

    flux = base_flux.copy()
    flux[..., 1] += -f_mt * ny
    flux[..., 2] += f_mt * nx
    flux[..., 3] += f_e

    if not return_channels:
        return flux

    beta_bar = 0.25 * (rho_l / p_l + rho_r / p_r)
    # Exact analytical entropy production of NS-TAV with arithmetic-mean work:
    # Pi_tan = 2 * mu * beta_bar * (Delta u_t)^2 >= 0
    pi_tan = 2.0 * mu * beta_bar * dut * dut
    assert info is not None
    return flux, {
        "pi_bg": info["pi_bg"],
        "pi_aa": info["pi_aa"],
        "pi_at": pi_tan,
        "pi_total": info["pi_bg"] + info["pi_aa"] + pi_tan,
        "m": info["m"],
    }


def verify_against_frozen_baseline() -> dict[str, float]:
    """Assert machine-precision agreement with frozen cross_mode_ec_unified_v1 & M4b."""
    from solver.core.euler import primitive_to_conservative
    from solver.fluxes.baselines_tangential import tangential_baseline_flux_with_entropy
    from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux

    gas = IdealGas(1.4)
    rng = np.random.default_rng(2026)
    shape = (24, 32)
    pl = np.stack([
        rng.uniform(0.3, 12.0, shape),
        rng.uniform(-15.0, 25.0, shape),
        rng.uniform(-10.0, 10.0, shape),
        rng.uniform(0.2, 400.0, shape),
    ], axis=-1)
    pr = np.stack([
        rng.uniform(0.3, 12.0, shape),
        rng.uniform(-15.0, 25.0, shape),
        rng.uniform(-10.0, 10.0, shape),
        rng.uniform(0.2, 400.0, shape),
    ], axis=-1)
    ul = primitive_to_conservative(pl, gas)
    ur = primitive_to_conservative(pr, gas)
    ang = rng.uniform(0.0, 2.0 * np.pi, shape)
    n = np.stack([np.cos(ang), np.sin(ang)], axis=-1)

    # 1. Verify Acoustic ES unified flux & channels
    f_ref = cross_mode_ec_unified_flux(ul, ur, n, gas, q_aa=3.96, q_at=0.396)
    _, info_ref = tangential_baseline_flux_with_entropy(
        ul, ur, n, gas, method="acoustic_es", q_aa=3.96, strength=0.396
    )
    f_fast, info_fast = fast_unified_flux_and_channels(
        ul, ur, n, gas, q_aa=3.96, q_at=0.396, return_channels=True
    )
    err_f = float(np.max(np.abs(f_fast - f_ref)) / np.max(np.abs(f_ref)))
    err_bg = float(np.max(np.abs(info_fast["pi_bg"] - info_ref["pi_bg"])) / np.max(np.abs(info_ref["pi_bg"])))
    err_aa = float(np.max(np.abs(info_fast["pi_aa"] - info_ref["pi_aa"])) / np.max(np.abs(info_ref["pi_aa"])))
    err_at = float(np.max(np.abs(info_fast["pi_at"] - info_ref["pi_tan"])) / np.max(np.abs(info_ref["pi_tan"])))

    # 2. Verify M4b Beccantini NS-TAV flux & channels
    fm_ref, infom_ref = tangential_baseline_flux_with_entropy(
        ul, ur, n, gas, method="classical_tav_ns_pressure", q_aa=3.96, strength=0.1575
    )
    fm_fast, infom_fast = fast_m4b_ns_tav_flux_and_channels(
        ul, ur, n, gas, q_aa=3.96, c_tav=0.1575, return_channels=True
    )
    err_fm = float(np.max(np.abs(fm_fast - fm_ref)) / np.max(np.abs(fm_ref)))
    err_pm = float(np.max(np.abs(infom_fast["pi_at"] - infom_ref["pi_tan"])) / np.max(np.abs(infom_ref["pi_tan"])))

    res = {
        "flux_rel_err": err_f,
        "pi_bg_rel_err": err_bg,
        "pi_aa_rel_err": err_aa,
        "pi_at_rel_err": err_at,
        "m4b_flux_rel_err": err_fm,
        "m4b_pi_tan_rel_err": err_pm,
    }
    for k, v in res.items():
        if v > 1.0e-12:
            raise AssertionError(f"Fast kernel mismatch on {k}: {v:.3e}")
    return res


if __name__ == "__main__":
    import time
    from solver.core.euler import primitive_to_conservative
    from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux

    errs = verify_against_frozen_baseline()
    print("Verification against frozen cross_mode_ec_unified_v1 & M4b PASS:", errs)

    gas = IdealGas(1.4)
    shape = (120, 480)
    ul = primitive_to_conservative(np.broadcast_to([8.0, 7.14, -4.125, 116.5], shape + (4,)).copy(), gas)
    ur = primitive_to_conservative(np.broadcast_to([1.4, 0.0, 0.0, 1.0], shape + (4,)).copy(), gas)
    n = np.array([1.0, 0.0])
    t0 = time.perf_counter()
    _ = cross_mode_ec_unified_flux(ul, ur, n, gas, q_aa=3.96, q_at=0.396)
    t1 = time.perf_counter()
    _ = fast_unified_flux_and_channels(ul, ur, n, gas, q_aa=3.96, q_at=0.396, return_channels=True)
    t2 = time.perf_counter()
    print(f"480x120 benchmark: frozen={1e3*(t1-t0):.1f}ms | fast+channels={1e3*(t2-t1):.1f}ms | speedup={(t1-t0)/(t2-t1):.2f}x")
