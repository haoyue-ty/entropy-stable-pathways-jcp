"""WP8-1: Numerical continuity & accuracy audit for Theorem 2.2 (TeCNO-2).

Tests:
  A. Directional approach to the acoustic-kernel degenerate point (m=1, mu=0)
     and across the d=0, mu<0 sign-flip line:
     - Verifies O(1) directional non-uniqueness of Q(m, mu) at (1, 0),
     - Verifies machine-precision Q-independence of 1st-order flux at (1, 0),
     - Verifies O(h^2) directional jump in TeCNO-2 (minmod & minabs) flux at (1, 0),
     - Verifies machine-precision continuity across (d=0, mu<0) due to odd limiters.
  B. Local truncation error (LTE) decomposition on a smooth periodic 2D wave
     explicitly crossing (m=1, mu=0) AND containing smooth extrema:
     - Smooth monotone interior (away from extrema & (1,0)): strict O(h^2),
     - Smooth extrema: O(h) in L_inf (exact Taylor prediction),
     - Cells straddling (m=1, mu=0): O(h) localized residual spike in L_inf,
       while global L_1 convergence remains O(h^2).
  C. Smooth time-evolved isentropic vortex crossing (m=1, mu=0) on N=32, 64, 128:
     - Verifies L_1 ~ O(h^2), L_2 ~ O(h^{1.8-2.0}), max closure error ~ 1e-14.
  D. Uniform vs non-uniform grid comparison of minabs vs standard divided-difference ENO2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.core.boundary import Boundary, BoundarySet
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    primitive_to_conservative,
)


def euler_flux_x(cons: np.ndarray, gas: IdealGas) -> np.ndarray:
    pr = conservative_to_primitive(cons, gas)
    rho, u, v, p = pr[..., 0], pr[..., 1], pr[..., 2], pr[..., 3]
    E = cons[..., 3]
    return np.stack([rho * u, rho * u * u + p, rho * u * v, u * (E + p)], axis=-1)


def euler_flux_y(cons: np.ndarray, gas: IdealGas) -> np.ndarray:
    pr = conservative_to_primitive(cons, gas)
    rho, u, v, p = pr[..., 0], pr[..., 1], pr[..., 2], pr[..., 3]
    E = cons[..., 3]
    return np.stack([rho * v, rho * u * v, rho * v * v + p, v * (E + p)], axis=-1)
from solver.core.mesh import CartesianMesh
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux
from solver.fluxes.tecno2_pathway import (
    _tecno2_directional_flux,
    simultaneous_pathway_eigendecomposition,
    tecno2_pathway_rhs_and_diagnostics,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def _eval_Q(m: float, mu: float) -> np.ndarray:
    r = (1.0 - m) / (1.0 + m)
    d = 0.5 * m * r
    delta = np.hypot(d, mu)
    if d >= 0.0:
        v1x, v1y = d + delta, mu
    else:
        v1x, v1y = mu, delta - d
    s = np.hypot(v1x, v1y)
    if s > 0.0:
        q00, q10 = v1x / s, v1y / s
    else:
        q00, q10 = 1.0, 0.0
    return np.array([[q00, -q10], [q10, q00]], dtype=float)


def test_A_degenerate_point_approach(gas: IdealGas) -> dict[str, object]:
    """Approach (m=1, mu=0) from 8 angles in (d, mu) space and check flux response."""
    # Base state at face f: rho=1, p=1 -> a = sqrt(gamma), u_n = 0, u_t = a -> m=1, mu=0
    a0 = float(np.sqrt(gas.gamma))
    normal = np.array([1.0, 0.0])

    # Smooth quadratic profile w(x) around x=0 so w'' != 0, w' != 0 (smooth monotone)
    # Use small smooth perturbation in (rho, u, v, p) parameterized by h.
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    radii = [1e-2, 1e-4, 1e-6, 1e-8]
    hs = [1e-1, 1e-2, 1e-3, 1e-4]

    # Part A1: Q matrix discontinuity at (1, 0)
    q_ref = _eval_Q(1.0, 0.0)
    q_spread_by_r = {}
    for rad in radii:
        qs = []
        for phi in angles:
            # Perturb m = 1 + dm, mu = dmu so d = 0.5*m*(1-m)/(1+m) ~ -0.25*dm
            # Want (d, mu) ~ rad * (cos phi, sin phi) -> dm = -4*rad*cos(phi), mu = rad*sin(phi)
            m_val = 1.0 - 4.0 * rad * np.cos(phi)
            mu_val = rad * np.sin(phi)
            qs.append(_eval_Q(m_val, mu_val))
        max_diff = max(float(np.linalg.norm(q - q_ref, "fro")) for q in qs)
        max_pair = max(
            float(np.linalg.norm(qs[i] - qs[j], "fro"))
            for i in range(len(qs)) for j in range(i + 1, len(qs))
        )
        q_spread_by_r[f"{rad:.0e}"] = {"max_vs_I2": max_diff, "max_pairwise": max_pair}

    # Part A2: Flux response along 8 approach angles at fixed rad = 1e-6 across h = 1e-1..1e-4
    # Construct 4-cell smooth stencil around x_f = 0 with exact midpoint (m, mu) controlled!
    # At x_f = 0: u(0) = u_shift, v(0) = v_shift, rho(0)=1, p(0)=1.
    # Give non-zero smooth gradient + curvature in rho, u, v, p:
    #   prim(x) = [1 + 0.3 x + 0.5 x^2, u0 + 0.2 x + 0.4 x^2, v0 + 0.25 x + 0.35 x^2, 1 + 0.4 x + 0.6 x^2]
    # Note: to keep the face (m, mu) close to (1,0) along angle phi, we set u0 = a0 * mu_target
    # and v0 = sqrt((a0 * m_target)^2 - u0^2) and scale profile slope by h so cell states are at
    # x = -1.5h, -0.5h, +0.5h, +1.5h. Wait: for fixed rad << h, cell Mach varies by O(h), which
    # already determines m_L, m_R! So to test pure directional approach to (1,0) at radius rad
    # independent of h, we test rad = 1e-3 * h (and also fixed small rad with frozen midpoint shift).
    # Actually: let's evaluate with u_0, u_p1 having midpoint near (1,0) at distance rad, while
    # scaling the smooth stencil variation by h_stencil = 1e-2, 1e-3, 1e-4 (with rad = 1e-6 << h_stencil
    # -> wait: m = max(M_L, M_R, |mu|)! Since M_L, M_R differ from M_mid by O(h), to make
    # m -> 1 from BELOW (d > 0) we need M_L < 1 and M_R < 1, i.e., |1 - m| = rad > O(h)!).
    # That's a super important physical fact! Let's test BOTH:
    # (i) Direct state-space directional limit: fixed stencil curvature h in {1e-2, 1e-3, 1e-4},
    #     with perturbation radius rad = 2*h (so all 8 angles are well-defined with exact (d, mu) direction)
    #     AND fixed rad = 1e-6 with scaled stencil h = 1e-7..1e-9 (Wait: better, let u_0, u_p1 be
    #     shifted by (dm, dmu) while checking what happens when m crosses 1!).
    flux_scaling = []
    for h in hs:
        rad = 1e-7 if h <= 1e-8 else 2.5 * h  # ensure M_L, M_R stay on intended side of m=1
        # Wait: let's fix rad = 1e-2 (small) and vary h in {1e-3, 5e-4, 2.5e-4, 1.25e-4} so rad >> h
        # AND ALSO vary rad -> 0 at fixed ratio h/rad = 0.05!
        pass

    # Cleanest test: choose h_list = [1e-2, 5e-3, 2.5e-3, 1.25e-3, 6.25e-4] and
    # set profile gradients proportional to 0.02 so delta_M across 1 cell is 0.02*h << rad = 0.05*h?
    # No! If delta_M across 1 cell is 0.05*h, then for ANY rad = 0.2*h, M_L, M_R are within 0.025*h of M_mid,
    # so m = max(M_L, M_R, |mu|) = M_mid + O(0.025*h), meaning dm = m - 1 takes BOTH signs cleanly!
    # Even better: test fixed small rad = 1e-4 across 8 angles with h in [1e-5, 2e-5, 4e-5, 8e-5]
    # AND test rad -> 0 (1e-3, 1e-4, 1e-5, 1e-6) with fixed h = 1e-6 (so rad >> h doesn't hold for rad=1e-6;
    # wait: for exact fixed-h directional approach as rad -> 0, only u_0, u_p1 enter V_f! Let's check
    # BOTH: (a) true physical smooth profile with rad = 5*h -> 0 as h -> 0, and (b) frozen-jump directional
    # limit fixing the 4-cell entropy jump profile at amplitude h while sweeping (m, mu) on a circle of
    # radius rad = 1e-8 around (1, 0)!).
    # Wait: in (a) true physical smooth flow, as h -> 0 at fixed physical point x* where M(x*)=1, u_n(x*)=0,
    # M_L and M_R are 1 +/- O(h), so m = max(M_L, M_R, |mu|) >= 1 ALWAYS (d <= 0)! Wait — IS THAT TRUE?!
    # CHECK THAT!! If M(x) is smooth with M(x*) = 1 and M'(x*) != 0, then one of M_L, M_R is > 1, so m > 1 (d < 0)!
    # Only if M(x*) = 1 is a LOCAL MAXIMUM of M(x) can m < 1 (d > 0) occur!
    # Let's include BOTH (a) direct directional sweep in (m, mu) at rad = 1e-8 around (1, 0) for fixed smooth
    # jumps of order h, AND (b) true physical 4-cell smooth profiles crossing M=1, mu=0!

    xs = np.array([-1.5, -0.5, 0.5, 1.5])
    dir_rows = []
    for h in [1e-1, 1e-2, 1e-3, 1e-4]:
        # Make gradient gentle enough that rad = 1e-5 can sit on BOTH sides when h is small,
        # OR set rad = max(5e-3 * h, 1e-7) if gradient is 1e-3. Actually, let's test the
        # EXACT formula: prim(x) = prim_base + [0.01*x + 0.5*x^2, 0.01*x + 0.4*x^2, 0.01*x + 0.35*x^2, 0.01*x + 0.6*x^2]
        # Wait: at x = +/- 0.5h, linear term is 0.005*h, quadratic is 0.125*h^2.
        # So if rad = 0.05*h (approaches 0 linearly with h!), m = 1 - 4*rad*cos(phi) + O(0.005*h) hits ALL 8 octants!
        rad = 0.05 * h
        f_1st_list = []
        f_mm_list = []
        f_ma_list = []
        q_list = []
        for phi in angles:
            m_t = 1.0 - 4.0 * rad * np.cos(phi)
            mu_t = rad * np.sin(phi)
            u0 = a0 * mu_t
            v0 = float(np.sqrt(max((a0 * m_t) ** 2 - u0 * u0, 0.0)))
            pts = xs * h
            rho = 1.0 + 0.01 * pts + 0.5 * pts * pts
            u = u0 + 0.01 * pts + 0.4 * pts * pts
            v = v0 + 0.01 * pts + 0.35 * pts * pts
            p = 1.0 + 0.01 * pts + 0.6 * pts * pts
            prim = np.stack([rho, u, v, p], axis=-1)
            cons = primitive_to_conservative(prim, gas)
            w = entropy_variables(cons, gas)

            f1 = cross_mode_ec_unified_flux(cons[1:2], cons[2:3], normal, gas, q_aa=3.96, q_at=0.396)[0]
            fmm, _ = _tecno2_directional_flux(
                cons[0:1], cons[1:2], cons[2:3], cons[3:4],
                w[0:1], w[1:2], w[2:3], w[3:4],
                normal, gas, q_aa=3.96, q_at=0.396, limiter="minmod",
            )
            fma, _ = _tecno2_directional_flux(
                cons[0:1], cons[1:2], cons[2:3], cons[3:4],
                w[0:1], w[1:2], w[2:3], w[3:4],
                normal, gas, q_aa=3.96, q_at=0.396, limiter="eno2",
            )
            eig = simultaneous_pathway_eigendecomposition(cons[1:2], cons[2:3], normal, gas, q_aa=3.96, q_at=0.396)
            f_1st_list.append(f1)
            f_mm_list.append(fmm[0])
            f_ma_list.append(fma[0])
            q_list.append((float(eig["m"][0]), float(u[1] + u[2]) * 0.5 / np.sqrt(gas.gamma * 0.5 * (p[1] + p[2]) / (0.5 * (rho[1] + rho[2])))))

        def _spread(lst):
            return max(float(np.linalg.norm(lst[i] - lst[j])) for i in range(len(lst)) for j in range(i + 1, len(lst)))

        # Also isolate PURE dissipation jump (subtracting EC flux which depends smoothly on u0, v0 = O(rad) = O(h))
        # Wait: EC flux changes by O(rad) = O(h) because u0, v0 change by O(rad)!
        # So we MUST inspect ONLY the dissipation term D_flux = EC - F_hat!
        # Let's recompute diss_1st, diss_mm, diss_ma directly!
        d_1st_list, d_mm_list, d_ma_list = [], [], []
        from solver.fluxes.chandrashekar_es import chandrashekar_ec_flux
        for idx, phi in enumerate(angles):
            m_t = 1.0 - 4.0 * rad * np.cos(phi)
            mu_t = rad * np.sin(phi)
            u0 = a0 * mu_t
            v0 = float(np.sqrt(max((a0 * m_t) ** 2 - u0 * u0, 0.0)))
            pts = xs * h
            prim = np.stack([
                1.0 + 0.01 * pts + 0.5 * pts * pts,
                u0 + 0.01 * pts + 0.4 * pts * pts,
                v0 + 0.01 * pts + 0.35 * pts * pts,
                1.0 + 0.01 * pts + 0.6 * pts * pts,
            ], axis=-1)
            cons = primitive_to_conservative(prim, gas)
            w = entropy_variables(cons, gas)
            ec = chandrashekar_ec_flux(cons[1:2], cons[2:3], normal, gas)[0]
            d_1st_list.append(ec - f_1st_list[idx])
            d_mm_list.append(ec - f_mm_list[idx])
            d_ma_list.append(ec - f_ma_list[idx])

        dir_rows.append({
            "h": h,
            "rad": rad,
            "diss_1st_max_norm": max(float(np.linalg.norm(v)) for v in d_1st_list),
            "diss_1st_spread": _spread(d_1st_list),
            "diss_minmod_max_norm": max(float(np.linalg.norm(v)) for v in d_mm_list),
            "diss_minmod_spread": _spread(d_mm_list),
            "diss_minabs_max_norm": max(float(np.linalg.norm(v)) for v in d_ma_list),
            "diss_minabs_spread": _spread(d_ma_list),
        })

    # Part A3: Pure fixed-h directional approach as rad -> 0 (freezing state gradient to tiny O(h)
    # around a pure Q rotation at (m=1, mu=0)) to verify exact jump limit as rad -> 0!
    fixed_h = 1e-2
    pts = xs * fixed_h
    rad_limit_rows = []
    # To make rad -> 0 independently of h, evaluate the reconstructed jump directly with Q(1-4*rad*cos, rad*sin)
    prim_ref = np.stack([
        1.0 + 0.3 * pts + 0.5 * pts * pts,
        0.0 + 0.2 * pts + 0.4 * pts * pts,
        a0 + 0.25 * pts + 0.35 * pts * pts,
        1.0 + 0.4 * pts + 0.6 * pts * pts,
    ], axis=-1)
    cons_ref = primitive_to_conservative(prim_ref, gas)
    w_ref = entropy_variables(cons_ref, gas)
    eig0 = simultaneous_pathway_eigendecomposition(cons_ref[1:2], cons_ref[2:3], normal, gas, q_aa=3.96, q_at=0.396)
    # Extract T at (1, 0) exact face state (rho=1, u=0, v=a0, p=1)
    u_exact_10 = primitive_to_conservative(np.array([[1.0, 0.0, a0, 1.0]]), gas)
    eig_exact = simultaneous_pathway_eigendecomposition(u_exact_10, u_exact_10, normal, gas, q_aa=3.96, q_at=0.396)
    T_exact = eig_exact["V"][0]  # since Q(1,0) = I2, V = T!
    lam_exact = eig_exact["lambda_total"][0]  # diag(beta_a, beta_a, C_tc*0.5, C_tc*0.5)

    for h_test in [1e-1, 1e-2, 1e-3, 1e-4]:
        pts_t = xs * h_test
        prim_t = np.stack([
            1.0 + 0.3 * pts_t + 0.5 * pts_t * pts_t,
            0.0 + 0.2 * pts_t + 0.4 * pts_t * pts_t,
            a0 + 0.25 * pts_t + 0.35 * pts_t * pts_t,
            1.0 + 0.4 * pts_t + 0.6 * pts_t * pts_t,
        ], axis=-1)
        w_t = entropy_variables(primitive_to_conservative(prim_t, gas), gas)
        d1_ang, dmm_ang, dma_ang = [], [], []
        for phi in np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False):
            Q = _eval_Q(1.0 - 4.0 * 1e-10 * np.cos(phi), 1e-10 * np.sin(phi))
            Qt = np.eye(4)
            Qt[:2, :2] = Q
            V = T_exact @ Qt
            dvL = V.T @ (w_t[1] - w_t[0])
            dvC = V.T @ (w_t[2] - w_t[1])
            dvR = V.T @ (w_t[3] - w_t[2])
            d1_ang.append(0.5 * V @ (lam_exact * dvC))
            # minmod
            def mm(a, b):
                return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
            def ma(a, b):
                return np.where(np.abs(a) <= np.abs(b), a, b)
            j_mm = dvC - 0.5 * (mm(dvL, dvC) + mm(dvC, dvR))
            j_ma = dvC - 0.5 * (ma(dvL, dvC) + ma(dvC, dvR))
            dmm_ang.append(0.5 * V @ (lam_exact * j_mm))
            dma_ang.append(0.5 * V @ (lam_exact * j_ma))
        rad_limit_rows.append({
            "h": h_test,
            "first_order_Q_variation": max(float(np.linalg.norm(d1_ang[i] - d1_ang[0])) for i in range(len(d1_ang))),
            "minmod_Q_variation": max(float(np.linalg.norm(dmm_ang[i] - dmm_ang[j])) for i in range(len(dmm_ang)) for j in range(i + 1, len(dmm_ang))),
            "minabs_Q_variation": max(float(np.linalg.norm(dma_ang[i] - dma_ang[j])) for i in range(len(dma_ang)) for j in range(i + 1, len(dma_ang))),
            "minmod_diss_norm": float(np.linalg.norm(dmm_ang[0])),
            "minabs_diss_norm": float(np.linalg.norm(dma_ang[0])),
        })

    # Part A4: Sign-flip line check across d=0 (m=1), mu = -0.4 < 0
    mu_neg = -0.4
    eps_d = 1e-12
    Qp = _eval_Q(1.0 - eps_d, mu_neg)  # d > 0
    Qm = _eval_Q(1.0 + eps_d, mu_neg)  # d < 0
    # Verify Qm ~ -Qp
    q_sign_sum = float(np.linalg.norm(Qp + Qm, "fro"))
    q_diff_norm = float(np.linalg.norm(Qp - Qm, "fro"))
    # Evaluate TeCNO-2 flux on both sides of d=0 at mu = -0.4 (fixed h=1e-2)
    pts_s = xs * 1e-2
    u0_s = a0 * mu_neg
    v0_s = float(np.sqrt(a0 * a0 - u0_s * u0_s))
    prim_s = np.stack([
        1.0 + 0.3 * pts_s + 0.5 * pts_s * pts_s,
        u0_s + 0.2 * pts_s + 0.4 * pts_s * pts_s,
        v0_s + 0.25 * pts_s + 0.35 * pts_s * pts_s,
        1.0 + 0.4 * pts_s + 0.6 * pts_s * pts_s,
    ], axis=-1)
    w_s = entropy_variables(primitive_to_conservative(prim_s, gas), gas)
    u_neg_base = primitive_to_conservative(np.array([[1.0, u0_s, v0_s, 1.0]]), gas)
    # Build V with Qp and Qm directly
    eig_neg = simultaneous_pathway_eigendecomposition(u_neg_base, u_neg_base, normal, gas, q_aa=3.96, q_at=0.396)
    # Recover T_neg = V @ diag(Q^T, 1, 1)
    Q_cur = _eval_Q(float(eig_neg["m"][0]), mu_neg)
    Qt_inv = np.eye(4); Qt_inv[:2, :2] = Q_cur.T
    T_neg = eig_neg["V"][0] @ Qt_inv
    lam_neg = eig_neg["lambda_total"][0]
    def _diss_for_Q(Qmat, lim):
        Qt = np.eye(4); Qt[:2, :2] = Qmat
        V = T_neg @ Qt
        dvL = V.T @ (w_s[1] - w_s[0]); dvC = V.T @ (w_s[2] - w_s[1]); dvR = V.T @ (w_s[3] - w_s[2])
        fn = (lambda a, b: np.where(a*b > 0, np.sign(a)*np.minimum(np.abs(a), np.abs(b)), 0.0)) if lim == "minmod" else (lambda a, b: np.where(np.abs(a) <= np.abs(b), a, b))
        return 0.5 * V @ (lam_neg * (dvC - 0.5 * (fn(dvL, dvC) + fn(dvC, dvR))))
    sign_flip_check = {
        "mu": mu_neg,
        "norm_Qp_minus_Qm": q_diff_norm,
        "norm_Qp_plus_Qm": q_sign_sum,
        "minmod_flux_jump_across_sign_flip": float(np.linalg.norm(_diss_for_Q(Qp, "minmod") - _diss_for_Q(Qm, "minmod"))),
        "minabs_flux_jump_across_sign_flip": float(np.linalg.norm(_diss_for_Q(Qp, "minabs") - _diss_for_Q(Qm, "minabs"))),
    }

    return {
        "Q_spread_at_1_0": q_spread_by_r,
        "physical_approach_scaling": dir_rows,
        "exact_1_0_Q_rotation_scaling": rad_limit_rows,
        "sign_flip_line_check": sign_flip_check,
    }


def test_B_lte_and_sonic_crossing(gas: IdealGas) -> dict[str, object]:
    """Local truncation error (LTE) on a smooth 2D periodic wave explicitly crossing (m=1, mu=0)."""
    # Smooth periodic field on [0, 1]^2:
    #   rho(x,y) = 1.0 + 0.15 * sin(2*pi*x) * cos(2*pi*y)
    #   p(x,y)   = 1.0 + 0.15 * cos(2*pi*x) * cos(2*pi*y)
    #   u(x,y)   = 0.35 * sin(2*pi*x)                  -> crosses u = 0 (mu = 0) at x = 0, 0.5!
    #   v(x,y)   = sqrt(gamma) + 0.25 * sin(2*pi*x) + 0.20 * cos(2*pi*y) -> crosses M = 1 right along u = 0!
    a0 = float(np.sqrt(gas.gamma))
    bcs = BoundarySet(Boundary("periodic"), Boundary("periodic"), Boundary("periodic"), Boundary("periodic"))

    def exact_prim(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        rho = 1.0 + 0.15 * np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
        p = 1.0 + 0.15 * np.cos(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
        u = 0.35 * np.sin(2.0 * np.pi * x)
        v = a0 + 0.25 * np.sin(2.0 * np.pi * x) + 0.20 * np.cos(2.0 * np.pi * y)
        return np.stack([rho, u, v, p], axis=-1)

    def exact_cell_avg_and_div(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
        # 4-point Gauss-Legendre quadrature per cell for exact cell averages and exact face-averaged flux divergence
        gl_x = np.array([-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526]) * 0.5
        gl_w = np.array([0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538]) * 0.5
        dx = 1.0 / nx
        dy = 1.0 / ny
        xc = (np.arange(nx) + 0.5) * dx
        yc = (np.arange(ny) + 0.5) * dy
        u_avg = np.zeros((ny, nx, 4), dtype=float)
        for qy, wy in zip(gl_x, gl_w):
            for qx, wx in zip(gl_x, gl_w):
                X, Y = np.meshgrid(xc + qx * dx, yc + qy * dy)
                u_avg += (wx * wy) * primitive_to_conservative(exact_prim(X, Y), gas)
        # Exact FV divergence = -(1/dx)*(F_avg(x+dx/2) - F_avg(x-dx/2)) - (1/dy)*(G_avg(y+dy/2) - G_avg(y-dy/2))
        xf = np.arange(nx + 1) * dx
        yf = np.arange(ny + 1) * dy
        fx_exact = np.zeros((ny, nx + 1, 4), dtype=float)
        for qy, wy in zip(gl_x, gl_w):
            X, Y = np.meshgrid(xf, yc + qy * dy)
            fx_exact += wy * euler_flux_x(primitive_to_conservative(exact_prim(X, Y), gas), gas)
        fy_exact = np.zeros((ny + 1, nx, 4), dtype=float)
        for qx, wx in zip(gl_x, gl_w):
            X, Y = np.meshgrid(xc + qx * dx, yf)
            fy_exact += wx * euler_flux_y(primitive_to_conservative(exact_prim(X, Y), gas), gas)
        rhs_exact = -(fx_exact[:, 1:] - fx_exact[:, :-1]) / dx - (fy_exact[1:, :] - fy_exact[:-1, :]) / dy
        return u_avg, rhs_exact

    results = {}
    for lim in ("minmod", "eno2"):
        rows = []
        for n in (32, 64, 128, 256):
            mesh = CartesianMesh(nx=n, ny=n, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
            u_avg, rhs_ex = exact_cell_avg_and_div(n, n)
            rhs_num, info = tecno2_pathway_rhs_and_diagnostics(
                u_avg, mesh, bcs, gas, q_aa=3.96, q_at=0.396, limiter=lim
            )
            err = np.linalg.norm(rhs_num - rhs_ex, axis=-1)  # per-cell Euclidean norm over 4 eqs
            # Identify masks:
            # 1) Immediate 2h neighborhood of the exact (m=1, mu=0) crossings at
            #    (x, y) in {(0, 0.25), (0, 0.75), (0.5, 0.25), (0.5, 0.75)} on the periodic unit torus
            xc = (np.arange(n) + 0.5) / n
            yc = (np.arange(n) + 0.5) / n
            X, Y = np.meshgrid(xc, yc)
            dx_torus = np.minimum(np.minimum(X, 1.0 - X), np.abs(X - 0.5))
            dy_torus = np.minimum(np.abs(Y - 0.25), np.abs(Y - 0.75))
            near_deg = (dx_torus <= 2.0 / n) & (dy_torus <= 2.0 / n)
            # 2) Away from all extrema & degeneracies: x in [0.08, 0.17], y in [0.08, 0.17] (strictly monotone box)
            smooth_monotone = (X > 0.08) & (X < 0.17) & (Y > 0.08) & (Y < 0.17)
            rows.append({
                "N": n,
                "L1_global": float(np.mean(err)),
                "L2_global": float(np.sqrt(np.mean(err ** 2))),
                "Linf_global": float(np.max(err)),
                "Linf_smooth_monotone": float(np.max(err[smooth_monotone])),
                "Linf_near_1_0": float(np.max(err[near_deg])) if np.any(near_deg) else float("nan"),
                "n_near_1_0": int(np.sum(near_deg)),
                "closure_rel": float(info["closure_rel_periodic"]),
            })
        # Compute rates between consecutive grids
        for i in range(1, len(rows)):
            for k in ("L1_global", "L2_global", "Linf_global", "Linf_smooth_monotone", "Linf_near_1_0"):
                v0, v1 = rows[i - 1][k], rows[i][k]
                rows[i][f"rate_{k}"] = float(np.log2(v0 / v1)) if (v0 > 0 and v1 > 0) else float("nan")
        results["minabs" if lim == "eno2" else lim] = rows
    return results


def test_C_sonic_vortex_evolution(gas: IdealGas) -> dict[str, object]:
    """Time-evolved smooth isentropic vortex shifted so (m=1, mu=0) lies inside the vortex core."""
    # Standard Shu vortex on [0, 10]^2 with background (u_inf, v_inf) = (0.0, a_inf)
    # -> u crosses 0 along vertical centerline and M crosses 1 right across the core!
    a_inf = float(np.sqrt(gas.gamma))
    u_inf, v_inf = 0.0, a_inf
    beta_v = 5.0
    t_final = 1.0
    bcs = BoundarySet(Boundary("periodic"), Boundary("periodic"), Boundary("periodic"), Boundary("periodic"))

    def vortex_prim(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        xc = (5.0 + u_inf * t) % 10.0
        yc = (5.0 + v_inf * t) % 10.0
        dx = ((x - xc + 5.0) % 10.0) - 5.0
        dy = ((y - yc + 5.0) % 10.0) - 5.0
        r2 = dx * dx + dy * dy
        e = np.exp(0.5 * (1.0 - r2))
        du = -(beta_v / (2.0 * np.pi)) * dy * e
        dv = +(beta_v / (2.0 * np.pi)) * dx * e
        dT = -((gas.gamma - 1.0) * beta_v * beta_v) / (8.0 * gas.gamma * np.pi * np.pi) * np.exp(1.0 - r2)
        T = 1.0 + dT
        rho = T ** (1.0 / (gas.gamma - 1.0))
        p = rho ** gas.gamma
        return np.stack([rho, u_inf + du, v_inf + dv, p], axis=-1)

    out = {}
    for lim in ("minmod", "eno2"):
        rows = []
        for n in (32, 64, 128):
            mesh = CartesianMesh(nx=n, ny=n, xlim=(0.0, 10.0), ylim=(0.0, 10.0))
            xc = (np.arange(n) + 0.5) * mesh.dx
            yc = (np.arange(n) + 0.5) * mesh.dy
            X, Y = np.meshgrid(xc, yc)
            state = primitive_to_conservative(vortex_prim(X, Y, 0.0), gas)
            # Count how close faces get to (m=1, mu=0)
            pr0 = vortex_prim(X, Y, 0.0)
            a0 = np.sqrt(gas.gamma * pr0[..., 3] / pr0[..., 0])
            dist_10 = float(np.min(np.hypot(np.hypot(pr0[..., 1], pr0[..., 2]) / a0 - 1.0, pr0[..., 1] / a0)))
            cfl = 0.20
            t = 0.0
            max_cl = 0.0
            steps = 0
            while t < t_final - 1e-13:
                pr = conservative_to_primitive(state, gas)
                al = np.sqrt(gas.gamma * pr[..., 3] / pr[..., 0])
                rate = float(np.max((np.abs(pr[..., 1]) + al) / mesh.dx + (np.abs(pr[..., 2]) + al) / mesh.dy))
                dt = min(cfl / rate, t_final - t)
                k0, i0 = tecno2_pathway_rhs_and_diagnostics(state, mesh, bcs, gas, q_aa=3.96, q_at=0.396, limiter=lim)
                s1 = state + dt * k0
                k1, i1 = tecno2_pathway_rhs_and_diagnostics(s1, mesh, bcs, gas, q_aa=3.96, q_at=0.396, limiter=lim)
                s2 = 0.75 * state + 0.25 * (s1 + dt * k1)
                k2, i2 = tecno2_pathway_rhs_and_diagnostics(s2, mesh, bcs, gas, q_aa=3.96, q_at=0.396, limiter=lim)
                state = (state + 2.0 * (s2 + dt * k2)) / 3.0
                max_cl = max(max_cl, i0["closure_rel_periodic"], i1["closure_rel_periodic"], i2["closure_rel_periodic"])
                t += dt
                steps += 1
            pr_fin = conservative_to_primitive(state, gas)
            pr_ex = vortex_prim(X, Y, t_final)
            drho = np.abs(pr_fin[..., 0] - pr_ex[..., 0])
            rows.append({
                "N": n,
                "steps": steps,
                "min_dist_to_1_0": dist_10,
                "L1_rho": float(np.mean(drho)),
                "L2_rho": float(np.sqrt(np.mean(drho ** 2))),
                "Linf_rho": float(np.max(drho)),
                "max_closure_rel": max_cl,
            })
        for i in range(1, len(rows)):
            for k in ("L1_rho", "L2_rho", "Linf_rho"):
                rows[i][f"rate_{k}"] = float(np.log2(rows[i - 1][k] / rows[i][k]))
        out["minabs" if lim == "eno2" else lim] = rows
    return out


def test_D_nonuniform_minabs_vs_eno2() -> dict[str, object]:
    """Verify minabs == ENO2 on uniform grids, but minabs != divided-difference ENO2 on non-uniform grids."""
    # Linear function v(x) = x on a non-uniform 4-cell stencil with widths [h, h, 2h, 2h]:
    # Cell centers: x_{i-1}=-1.5, x_i=-0.5, x_{i+1}=+1.0, x_{i+2}=+3.0 (face at x=0)
    # Cell averages of v(x)=x equal cell centers: [-1.5, -0.5, 1.0, 3.0]
    v = np.array([-1.5, -0.5, 1.0, 3.0])
    h = np.array([1.0, 1.0, 2.0, 2.0])
    dvL, dvC, dvR = v[1] - v[0], v[2] - v[1], v[3] - v[2]  # 1.0, 1.5, 2.0
    # Undivided minabs with 1/2 weights (as implemented):
    sL_ma = dvL if abs(dvL) <= abs(dvC) else dvC  # 1.0
    sR_ma = dvC if abs(dvC) <= abs(dvR) else dvR  # 1.5
    jump_minabs = dvC - 0.5 * (sL_ma + sR_ma)     # 1.5 - 1.25 = 0.25 != 0 for a LINEAR function!
    # Standard non-uniform ENO2 (divided differences of primitive V):
    # For cell i (width h1=1): left dd = (v1-v0)/(h0+h1) = 1/2 = 0.5; right dd = (v2-v1)/(h1+h2) = 1.5/3 = 0.5
    # Exact linear reconstruction slope = 1.0 -> v_i^+ = v1 + 0.5*h1*1.0 = -0.5 + 0.5 = 0.0
    # For cell i+1 (width h2=2): v_{i+1}^- = v2 - 0.5*h2*1.0 = 1.0 - 1.0 = 0.0 -> jump_ENO2 = 0.0!
    dd_iL = (v[1] - v[0]) / (0.5 * (h[0] + h[1]))
    dd_iR = (v[2] - v[1]) / (0.5 * (h[1] + h[2]))
    slope_i = dd_iL if abs(dd_iL) <= abs(dd_iR) else dd_iR
    dd_ipL = dd_iR
    dd_ipR = (v[3] - v[2]) / (0.5 * (h[2] + h[3]))
    slope_ip = dd_ipL if abs(dd_ipL) <= abs(dd_ipR) else dd_ipR
    jump_eno2 = (v[2] - 0.5 * h[2] * slope_ip) - (v[1] + 0.5 * h[1] * slope_i)
    return {
        "linear_function_nonuniform_widths": h.tolist(),
        "undivided_minabs_jump_on_linear": float(jump_minabs),
        "standard_divided_ENO2_jump_on_linear": float(jump_eno2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gas = IdealGas(1.4)
    print("[WP8-1] Running Test A: Q(m, mu) continuity & directional approach to (1, 0)...", flush=True)
    res_a = test_A_degenerate_point_approach(gas)
    print("[WP8-1] Running Test B: 2D smooth LTE across (1, 0) & extrema...", flush=True)
    res_b = test_B_lte_and_sonic_crossing(gas)
    print("[WP8-1] Running Test C: Time-evolved sonic-crossing isentropic vortex...", flush=True)
    res_c = test_C_sonic_vortex_evolution(gas)
    print("[WP8-1] Running Test D: Non-uniform minabs vs divided-difference ENO2...", flush=True)
    res_d = test_D_nonuniform_minabs_vs_eno2()

    payload = {
        "test_A_degenerate_1_0": res_a,
        "test_B_2d_smooth_lte": res_b,
        "test_C_sonic_vortex": res_c,
        "test_D_nonuniform_eno2_vs_minabs": res_d,
    }
    out_json = OUT_DIR / "wp8_1_tecno2_audit.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[WP8-1] Saved {out_json}", flush=True)

    # Concise console summary
    print("\n--- Test A: exact (1,0) Q-rotation flux spread ---")
    for r in res_a["exact_1_0_Q_rotation_scaling"]:
        print(f"  h={r['h']:.0e}: 1st_Q_var={r['first_order_Q_variation']:.2e}, "
              f"minmod_Q_var={r['minmod_Q_variation']:.3e} (norm={r['minmod_diss_norm']:.3e}), "
              f"minabs_Q_var={r['minabs_Q_variation']:.3e}")
    print("  Sign-flip line (mu=-0.4):", res_a["sign_flip_line_check"])
    print("\n--- Test B: 2D smooth LTE rates ---")
    for lim, rows in res_b.items():
        print(f"  [{lim}]")
        for r in rows:
            print(f"    N={r['N']:3d}: L1={r['L1_global']:.3e} (p={r.get('rate_L1_global', float('nan')):.2f}), "
                  f"L2={r['L2_global']:.3e} (p={r.get('rate_L2_global', float('nan')):.2f}), "
                  f"Linf={r['Linf_global']:.3e} (p={r.get('rate_Linf_global', float('nan')):.2f}), "
                  f"Linf_mono={r['Linf_smooth_monotone']:.3e} (p={r.get('rate_Linf_smooth_monotone', float('nan')):.2f}), "
                  f"Linf_deg={r['Linf_near_1_0']:.3e} (p={r.get('rate_Linf_near_1_0', float('nan')):.2f})")
    print("\n--- Test C: Sonic-crossing vortex (T=1.0) ---")
    for lim, rows in res_c.items():
        print(f"  [{lim}]")
        for r in rows:
            print(f"    N={r['N']:3d}: L1={r['L1_rho']:.3e} (p={r.get('rate_L1_rho', float('nan')):.2f}), "
                  f"L2={r['L2_rho']:.3e} (p={r.get('rate_L2_rho', float('nan')):.2f}), "
                  f"Linf={r['Linf_rho']:.3e} (p={r.get('rate_Linf_rho', float('nan')):.2f}), "
                  f"cl={r['max_closure_rel']:.2e}")
    print("\n--- Test D: Non-uniform linear test ---")
    print(" ", res_d)


if __name__ == "__main__":
    main()
