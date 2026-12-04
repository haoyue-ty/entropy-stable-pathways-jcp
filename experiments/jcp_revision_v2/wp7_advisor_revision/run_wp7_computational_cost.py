"""WP7-5: Comprehensive apples-to-apples computational efficiency and cost benchmark.

Evaluates all six representative schemes under identical hardware (single-threaded BLAS/OpenMP),
identical language/compilation tier (BOTH compiled Numba @njit AND vectorized NumPy), identical
grids (128x32 and 256x64), and identical SSP-RK3 time integration:
  1. 1st-Order ES (Proposed D_u / B_u: cross_mode_ec_unified_v1)
  2. TeCNO-2 (minmod & eno2: strictly 2nd-order ES via simultaneous diagonalization)
  3. Chandrashekar KEP-ES(Rus)
  4. Matrix ES-Roe
  5. HLLE
  6. HLLEMCC (Kemm 2018)

Separately measures and reports:
  A. Production solver cost (observer OFF):
     - Single-interface flux latency (ns/face compiled, us/face NumPy)
     - Single RHS evaluation time (ms/RHS on 128x32 and 256x64)
     - Per-SSP-RK3-step time (ms/step and us/(cell*step))
     - Full Case-8 (128x32, T=0.08) runtime under BOTH locked dt (1,912 steps) AND each scheme's
       highest stable zero-rejection adaptive CFL (recording max CFL, actual steps, rejected steps,
       total wall-time, front high-k energy, and shock width!)
     - Peak memory allocation (tracemalloc MB + working-array theoretical footprint)
  B. Diagnostic overhead (strictly separated from production solver):
     - Read-only trajectory entropy observer ON vs OFF (scalar channel rates vs +2D cell map)
     - Offline Fourier-Jacobian analysis (17 blocks, 512x512 assembly + eigensolve wall-time & RAM)

Outputs:
  - experiments/jcp_revision_v2/wp7_advisor_revision/outputs/computational_cost_benchmark.json
  - experiments/jcp_revision_v2/wp7_advisor_revision/outputs/computational_cost_summary.csv
  - Paper/jcp_v2/figures/fig_wp7b_computational_efficiency.{png,pdf}
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.diagnostics.flagship_cross_modal_case8 import local_front_widths, spectral_content
from solver.fluxes.baselines_tangential import chandrashekar_es_roe_flux
from solver.fluxes.chandrashekar_es import chandrashekar_ec_ev_llf_flux
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux
from solver.fluxes.hlle import hlle_flux
from solver.fluxes.hllemcc import hllemcc_flux
from solver.fluxes.tecno2_pathway import (
    simultaneous_pathway_eigendecomposition,
    tecno2_pathway_rhs_and_diagnostics,
    with_two_ghost_layers,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    _log_mean,
    nb_cartesian_dt,
    nb_hlle_flux,
    nb_hllemcc_flux,
    nb_is_physical,
    nb_tecno2_minmod_flux,
    nb_unified_flux,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures"

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURP = "#CC79A7"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#777777"


# ---------------------------------------------------------------------------
# Machine-precision verified Numba kernels for KEP-ES(Rus), Matrix ES-Roe, and TeCNO-2(eno2)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _kep_es_or_es_roe_loop(
    ul: np.ndarray,
    ur: np.ndarray,
    nx: float,
    ny: float,
    gamma: float,
    is_es_roe: bool,
) -> tuple[int, np.ndarray]:
    """Compiled Numba kernel matching chandrashekar_ec_ev_llf_flux / chandrashekar_es_roe_flux."""
    n = ul.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    inv_2g = 1.0 / (2.0 * gamma)
    gm1_over_g = gm1 / gamma

    for i in range(n):
        rl = ul[i, 0]
        rr = ur[i, 0]
        if not (rl > 0.0 and rr > 0.0):
            return -1, fout
        u_l = ul[i, 1] / rl
        v_l = ul[i, 2] / rl
        v2_l = u_l * u_l + v_l * v_l
        pl = gm1 * (ul[i, 3] - 0.5 * rl * v2_l)

        u_r = ur[i, 1] / rr
        v_r = ur[i, 2] / rr
        v2_r = u_r * u_r + v_r * v_r
        pr = gm1 * (ur[i, 3] - 0.5 * rr * v2_r)
        if not (pl > 0.0 and pr > 0.0):
            return -1, fout

        unl = u_l * nx + v_l * ny
        utl = -u_l * ny + v_l * nx
        unr = u_r * nx + v_r * ny
        utr = -u_r * ny + v_r * nx

        bl = 0.5 * rl / pl
        br = 0.5 * rr / pr
        rho_ln = _log_mean(rl, rr)
        beta_ln = _log_mean(bl, br)
        rho_bar = 0.5 * (rl + rr)
        beta_bar = 0.5 * (bl + br)
        un_bar = 0.5 * (unl + unr)
        ut_bar = 0.5 * (utl + utr)
        q2_bar = 0.5 * (v2_l + v2_r)

        # Chandrashekar EC flux in local coords
        f0 = rho_ln * un_bar
        p_tilde = rho_bar / (2.0 * beta_bar)
        f1 = p_tilde + un_bar * f0
        f2 = ut_bar * f0
        f3 = (0.5 * inv_gm1 / beta_ln - 0.5 * q2_bar) * f0 + un_bar * f1 + ut_bar * f2

        # Local entropy variable jump
        ds = math.log(pr / pl) - gamma * math.log(rr / rl)
        dw0 = -ds * inv_gm1 - (br * v2_r - bl * v2_l)
        dw1 = 2.0 * (br * unr - bl * unl)
        dw2 = 2.0 * (br * utr - bl * utl)
        dw3 = -2.0 * (br - bl)

        # Averaged eigenstructure (R * |Lambda| * S * R^T * dw)
        a_s = math.sqrt(gamma / (2.0 * beta_ln))
        p_s = rho_ln * a_s * a_s / gamma
        h_s = a_s * a_s * inv_gm1 + 0.5 * q2_bar

        if is_es_roe:
            l0 = abs(un_bar - a_s)
            l1 = abs(un_bar)
            l2 = l1
            l3 = abs(un_bar + a_s)
        else:
            lam = abs(un_bar) + a_s
            l0 = lam
            l1 = lam
            l2 = lam
            l3 = lam

        s0 = l0 * rho_ln * inv_2g
        s1 = l1 * gm1_over_g * rho_ln
        s2 = l2 * p_s
        s3 = l3 * rho_ln * inv_2g

        # Projections alpha_k = r_k^T dw
        a0 = dw0 + (un_bar - a_s) * dw1 + ut_bar * dw2 + (h_s - a_s * un_bar) * dw3
        a1 = dw0 + un_bar * dw1 + ut_bar * dw2 + 0.5 * q2_bar * dw3
        a2 = dw2 + ut_bar * dw3
        a3 = dw0 + (un_bar + a_s) * dw1 + ut_bar * dw2 + (h_s + a_s * un_bar) * dw3

        c0 = 0.5 * s0 * a0
        c1 = 0.5 * s1 * a1
        c2 = 0.5 * s2 * a2
        c3 = 0.5 * s3 * a3

        lf0 = f0 - (c0 + c1 + c3)
        lf1 = f1 - ((un_bar - a_s) * c0 + un_bar * c1 + (un_bar + a_s) * c3)
        lf2 = f2 - (ut_bar * c0 + ut_bar * c1 + c2 + ut_bar * c3)
        lf3 = f3 - ((h_s - a_s * un_bar) * c0 + 0.5 * q2_bar * c1 + ut_bar * c2 + (h_s + a_s * un_bar) * c3)

        fout[i, 0] = lf0
        fout[i, 1] = lf1 * nx - lf2 * ny
        fout[i, 2] = lf1 * ny + lf2 * nx
        fout[i, 3] = lf3
    return 0, fout


@njit(cache=True)
def _entropy_vars_2d(state: np.ndarray, gamma: float) -> np.ndarray:
    ny, nx, _ = state.shape
    w = np.empty((ny, nx, 4), dtype=np.float64)
    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    for j in range(ny):
        for i in range(nx):
            r = state[j, i, 0]
            u = state[j, i, 1] / r
            v = state[j, i, 2] / r
            v2 = u * u + v * v
            p = gm1 * (state[j, i, 3] - 0.5 * r * v2)
            beta = 0.5 * r / p
            sig = math.log(p) - gamma * math.log(r)
            w[j, i, 0] = (gamma - sig) * inv_gm1 - beta * v2
            w[j, i, 1] = 2.0 * beta * u
            w[j, i, 2] = 2.0 * beta * v
            w[j, i, 3] = -2.0 * beta
    return w


@njit(cache=True)
def _tecno2_flux_loop(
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
    use_eno2: bool,
    compute_channels: bool,
):
    n = u0.shape[0]
    fout = np.empty((n, 4), dtype=np.float64)
    if compute_channels:
        pbg = np.empty(n, dtype=np.float64)
        paa = np.empty(n, dtype=np.float64)
        pat = np.empty(n, dtype=np.float64)
    else:
        pbg = np.empty(0, dtype=np.float64)
        paa = np.empty(0, dtype=np.float64)
        pat = np.empty(0, dtype=np.float64)
    gm1 = gamma - 1.0
    inv_gm1 = 1.0 / gm1
    g_root = math.sqrt(gm1)
    BETA_A = 11.0 / 20.0
    C_TC = 1.0 / 5.0

    for i in range(n):
        rl = u0[i, 0]
        rr = up1[i, 0]
        if not (rl > 0.0 and rr > 0.0):
            return -1, fout, pbg, paa, pat
        u_l = u0[i, 1] / rl
        v_l = u0[i, 2] / rl
        v2_l = u_l * u_l + v_l * v_l
        pl = gm1 * (u0[i, 3] - 0.5 * rl * v2_l)

        u_r = up1[i, 1] / rr
        v_r = up1[i, 2] / rr
        v2_r = u_r * u_r + v_r * v_r
        pr = gm1 * (up1[i, 3] - 0.5 * rr * v2_r)
        if not (pl > 0.0 and pr > 0.0):
            return -1, fout, pbg, paa, pat

        unl = u_l * nx + v_l * ny
        utl = -u_l * ny + v_l * nx
        unr = u_r * nx + v_r * ny
        utr = -u_r * ny + v_r * nx

        bl = 0.5 * rl / pl
        br = 0.5 * rr / pr
        rho_ln = _log_mean(rl, rr)
        beta_ln = _log_mean(bl, br)
        rho_bar = 0.5 * (rl + rr)
        beta_bar = 0.5 * (bl + br)
        un_bar = 0.5 * (unl + unr)
        ut_bar = 0.5 * (utl + utr)
        v2_bar = 0.5 * (v2_l + v2_r)

        ec0 = rho_ln * un_bar
        pt = rho_bar / (2.0 * beta_bar)
        ec_mn = pt + un_bar * ec0
        ec_mt = ut_bar * ec0
        ec3 = (0.5 * inv_gm1 / beta_ln - 0.5 * v2_bar) * ec0 + un_bar * ec_mn + ut_bar * ec_mt
        ec1 = ec_mn * nx - ec_mt * ny
        ec2 = ec_mn * ny + ec_mt * nx

        u = 0.5 * (u_l + u_r)
        v = 0.5 * (v_l + v_r)
        p = 0.5 * (pl + pr)
        sound = math.sqrt(gamma * p / rho_bar)
        ml = math.sqrt(v2_l * rl / (gamma * pl))
        mr = math.sqrt(v2_r * rr / (gamma * pr))
        mu = un_bar / sound
        m = ml if ml > mr else mr
        if abs(mu) > m:
            m = abs(mu)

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
        v1x = (d + delta) if d >= 0.0 else mu
        v1y = mu if d >= 0.0 else (delta - d)
        nq = math.hypot(v1x, v1y)
        q00 = v1x / nq if nq > 0.0 else 1.0
        q10 = v1y / nq if nq > 0.0 else 0.0
        q01 = -q10
        q11 = q00

        dp = (pr - pl) / (pr + pl)
        dnh = ((unr - unl) / sound) * inv_1pm
        js = (1.0 + m) * (dp * dp + dnh * dnh)
        tau = m * inv_1pm

        sv = math.sqrt(sound * rho_bar / gamma)
        ke = 0.5 * (u * u + v * v)
        ht = ke + (sound * sound) * inv_gm1
        sa = sv * sound
        sg = -g_root * sv

        v00 = q00 * sv
        v10 = q00 * sv * u + q10 * sa * nx
        v20 = q00 * sv * v + q10 * sa * ny
        v30 = q00 * sv * ht + q10 * sa * un_bar
        v01 = q01 * sv
        v11 = q01 * sv * u + q11 * sa * nx
        v21 = q01 * sv * v + q11 * sa * ny
        v31 = q01 * sv * ht + q11 * sa * un_bar
        v12 = -sa * ny
        v22 = sa * nx
        v32 = sa * ut_bar
        v03 = sg
        v13 = sg * u
        v23 = sg * v
        v33 = sg * ke

        # 3 stencil differences projected onto V_f
        dwl0 = w0[i, 0] - wm1[i, 0]
        dwl1 = w0[i, 1] - wm1[i, 1]
        dwl2 = w0[i, 2] - wm1[i, 2]
        dwl3 = w0[i, 3] - wm1[i, 3]
        dwc0 = wp1[i, 0] - w0[i, 0]
        dwc1 = wp1[i, 1] - w0[i, 1]
        dwc2 = wp1[i, 2] - w0[i, 2]
        dwc3 = wp1[i, 3] - w0[i, 3]
        dwr0 = wp2[i, 0] - wp1[i, 0]
        dwr1 = wp2[i, 1] - wp1[i, 1]
        dwr2 = wp2[i, 2] - wp1[i, 2]
        dwr3 = wp2[i, 3] - wp1[i, 3]

        dvl0 = v00 * dwl0 + v10 * dwl1 + v20 * dwl2 + v30 * dwl3
        dvc0 = v00 * dwc0 + v10 * dwc1 + v20 * dwc2 + v30 * dwc3
        dvr0 = v00 * dwr0 + v10 * dwr1 + v20 * dwr2 + v30 * dwr3

        dvl1 = v01 * dwl0 + v11 * dwl1 + v21 * dwl2 + v31 * dwl3
        dvc1 = v01 * dwc0 + v11 * dwc1 + v21 * dwc2 + v31 * dwc3
        dvr1 = v01 * dwr0 + v11 * dwr1 + v21 * dwr2 + v31 * dwr3

        dvl2 = v12 * dwl1 + v22 * dwl2 + v32 * dwl3
        dvc2 = v12 * dwc1 + v22 * dwc2 + v32 * dwc3
        dvr2 = v12 * dwr1 + v22 * dwr2 + v32 * dwr3

        dvl3 = v03 * dwl0 + v13 * dwl1 + v23 * dwl2 + v33 * dwl3
        dvc3 = v03 * dwc0 + v13 * dwc1 + v23 * dwc2 + v33 * dwc3
        dvr3 = v03 * dwr0 + v13 * dwr1 + v23 * dwr2 + v33 * dwr3

        # Sign-preserving reconstruction
        if use_eno2:
            sl0 = dvl0 if abs(dvl0) <= abs(dvc0) else dvc0
            sr0 = dvc0 if abs(dvc0) <= abs(dvr0) else dvr0
            sl1 = dvl1 if abs(dvl1) <= abs(dvc1) else dvc1
            sr1 = dvc1 if abs(dvc1) <= abs(dvr1) else dvr1
            sl2 = dvl2 if abs(dvl2) <= abs(dvc2) else dvc2
            sr2 = dvc2 if abs(dvc2) <= abs(dvr2) else dvr2
            sl3 = dvl3 if abs(dvl3) <= abs(dvc3) else dvc3
            sr3 = dvc3 if abs(dvc3) <= abs(dvr3) else dvr3
        else:
            sl0 = (1.0 if dvl0 > 0.0 else -1.0) * (abs(dvl0) if abs(dvl0) < abs(dvc0) else abs(dvc0)) if dvl0 * dvc0 > 0.0 else 0.0
            sr0 = (1.0 if dvc0 > 0.0 else -1.0) * (abs(dvc0) if abs(dvc0) < abs(dvr0) else abs(dvr0)) if dvc0 * dvr0 > 0.0 else 0.0
            sl1 = (1.0 if dvl1 > 0.0 else -1.0) * (abs(dvl1) if abs(dvl1) < abs(dvc1) else abs(dvc1)) if dvl1 * dvc1 > 0.0 else 0.0
            sr1 = (1.0 if dvc1 > 0.0 else -1.0) * (abs(dvc1) if abs(dvc1) < abs(dvr1) else abs(dvr1)) if dvc1 * dvr1 > 0.0 else 0.0
            sl2 = (1.0 if dvl2 > 0.0 else -1.0) * (abs(dvl2) if abs(dvl2) < abs(dvc2) else abs(dvc2)) if dvl2 * dvc2 > 0.0 else 0.0
            sr2 = (1.0 if dvc2 > 0.0 else -1.0) * (abs(dvc2) if abs(dvc2) < abs(dvr2) else abs(dvr2)) if dvc2 * dvr2 > 0.0 else 0.0
            sl3 = (1.0 if dvl3 > 0.0 else -1.0) * (abs(dvl3) if abs(dvl3) < abs(dvc3) else abs(dvc3)) if dvl3 * dvc3 > 0.0 else 0.0
            sr3 = (1.0 if dvc3 > 0.0 else -1.0) * (abs(dvc3) if abs(dvc3) < abs(dvr3) else abs(dvr3)) if dvc3 * dvr3 > 0.0 else 0.0

        rj0 = dvc0 - 0.5 * (sl0 + sr0)
        rj1 = dvc1 - 0.5 * (sl1 + sr1)
        rj2 = dvc2 - 0.5 * (sl2 + sr2)
        rj3 = dvc3 - 0.5 * (sl3 + sr3)

        lbg0 = BETA_A * lam1
        lbg1 = BETA_A * lam2
        lbg2 = C_TC * tau * m
        laa = q_aa * js
        lat = q_at * js

        c0 = 0.5 * (lbg0 + laa) * rj0
        c1 = 0.5 * (lbg1 + laa) * rj1
        c2 = 0.5 * (lbg2 + lat) * rj2
        c3 = 0.5 * lbg2 * rj3

        fout[i, 0] = ec0 - (v00 * c0 + v01 * c1 + v03 * c3)
        fout[i, 1] = ec1 - (v10 * c0 + v11 * c1 + v12 * c2 + v13 * c3)
        fout[i, 2] = ec2 - (v20 * c0 + v21 * c1 + v22 * c2 + v23 * c3)
        fout[i, 3] = ec3 - (v30 * c0 + v31 * c1 + v32 * c2 + v33 * c3)

        if compute_channels:
            sp0 = dvc0 * rj0
            sp1 = dvc1 * rj1
            sp2 = dvc2 * rj2
            sp3 = dvc3 * rj3
            pbg[i] = 0.5 * (lbg0 * sp0 + lbg1 * sp1 + lbg2 * (sp2 + sp3))
            paa[i] = 0.5 * laa * (sp0 + sp1)
            pat[i] = 0.5 * lat * sp2
    return 0, fout, pbg, paa, pat


def nb_kep_es_rus_flux(ul: np.ndarray, ur: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    sh = ul.shape[:-1]
    rc, fout = _kep_es_or_es_roe_loop(
        np.ascontiguousarray(ul.reshape(-1, 4), dtype=np.float64),
        np.ascontiguousarray(ur.reshape(-1, 4), dtype=np.float64),
        float(normal[0]), float(normal[1]), float(gas.gamma), False,
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_kep_es_rus_flux")
    return fout.reshape(sh + (4,))


def nb_es_roe_flux(ul: np.ndarray, ur: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    sh = ul.shape[:-1]
    rc, fout = _kep_es_or_es_roe_loop(
        np.ascontiguousarray(ul.reshape(-1, 4), dtype=np.float64),
        np.ascontiguousarray(ur.reshape(-1, 4), dtype=np.float64),
        float(normal[0]), float(normal[1]), float(gas.gamma), True,
    )
    if rc != 0:
        raise ValueError("Non-physical state in nb_es_roe_flux")
    return fout.reshape(sh + (4,))


def nb_tecno2_rhs(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    q_aa: float = 3.96,
    q_at: float = 0.396,
    use_eno2: bool = False,
    observe: bool = False,
) -> tuple[np.ndarray, dict[str, float] | None]:
    padded = with_two_ghost_layers(state, boundaries, gas)
    w_pad = _entropy_vars_2d(padded, float(gas.gamma))

    # x-faces
    ux0 = np.ascontiguousarray(padded[2:-2, 1:-2].reshape(-1, 4))
    uxp1 = np.ascontiguousarray(padded[2:-2, 2:-1].reshape(-1, 4))
    wxm1 = np.ascontiguousarray(w_pad[2:-2, :-3].reshape(-1, 4))
    wx0 = np.ascontiguousarray(w_pad[2:-2, 1:-2].reshape(-1, 4))
    wxp1 = np.ascontiguousarray(w_pad[2:-2, 2:-1].reshape(-1, 4))
    wxp2 = np.ascontiguousarray(w_pad[2:-2, 3:].reshape(-1, 4))
    rc_x, fx_flat, xbg, xaa, xat = _tecno2_flux_loop(
        ux0, uxp1, wxm1, wx0, wxp1, wxp2, 1.0, 0.0, float(gas.gamma), q_aa, q_at, use_eno2, observe
    )
    if rc_x != 0:
        raise ValueError("Non-physical state in TeCNO-2 x-faces")
    fx = fx_flat.reshape(mesh.ny, mesh.nx + 1, 4)

    # y-faces
    uy0 = np.ascontiguousarray(padded[1:-2, 2:-2].reshape(-1, 4))
    uyp1 = np.ascontiguousarray(padded[2:-1, 2:-2].reshape(-1, 4))
    wym1 = np.ascontiguousarray(w_pad[:-3, 2:-2].reshape(-1, 4))
    wy0 = np.ascontiguousarray(w_pad[1:-2, 2:-2].reshape(-1, 4))
    wyp1 = np.ascontiguousarray(w_pad[2:-1, 2:-2].reshape(-1, 4))
    wyp2 = np.ascontiguousarray(w_pad[3:, 2:-2].reshape(-1, 4))
    rc_y, fy_flat, ybg, yaa, yat = _tecno2_flux_loop(
        uy0, uyp1, wym1, wy0, wyp1, wyp2, 0.0, 1.0, float(gas.gamma), q_aa, q_at, use_eno2, observe
    )
    if rc_y != 0:
        raise ValueError("Non-physical state in TeCNO-2 y-faces")
    fy = fy_flat.reshape(mesh.ny + 1, mesh.nx, 4)

    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
    if not observe:
        return rhs, None
    ys = slice(0, -1) if boundaries.y_lower.kind == "periodic" else slice(None)
    xs = slice(0, -1) if boundaries.x_lower.kind == "periodic" else slice(None)
    return rhs, {
        "bg": float(mesh.dy * np.sum(xbg.reshape(mesh.ny, mesh.nx + 1)[:, xs]) + mesh.dx * np.sum(ybg.reshape(mesh.ny + 1, mesh.nx)[ys, :])),
        "aa": float(mesh.dy * np.sum(xaa.reshape(mesh.ny, mesh.nx + 1)[:, xs]) + mesh.dx * np.sum(yaa.reshape(mesh.ny + 1, mesh.nx)[ys, :])),
        "at": float(mesh.dy * np.sum(xat.reshape(mesh.ny, mesh.nx + 1)[:, xs]) + mesh.dx * np.sum(yat.reshape(mesh.ny + 1, mesh.nx)[ys, :])),
    }


def nb_unified_rhs(
    state: np.ndarray,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    q_aa: float = 3.96,
    q_at: float = 0.396,
    observe: bool = False,
) -> tuple[np.ndarray, dict[str, float] | None]:
    ghost = with_ghost_cells(state, boundaries, gas)
    if observe:
        fx, xi = nb_unified_flux(
            ghost[1:-1, :-1], ghost[1:-1, 1:], np.array([1.0, 0.0]), gas,
            q_aa=q_aa, q_at=q_at, return_channels=True,
        )
        fy, yi = nb_unified_flux(
            ghost[:-1, 1:-1], ghost[1:, 1:-1], np.array([0.0, 1.0]), gas,
            q_aa=q_aa, q_at=q_at, return_channels=True,
        )
    else:
        fx = nb_unified_flux(
            ghost[1:-1, :-1], ghost[1:-1, 1:], np.array([1.0, 0.0]), gas,
            q_aa=q_aa, q_at=q_at, return_channels=False,
        )
        fy = nb_unified_flux(
            ghost[:-1, 1:-1], ghost[1:, 1:-1], np.array([0.0, 1.0]), gas,
            q_aa=q_aa, q_at=q_at, return_channels=False,
        )
        xi = yi = None
    rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy
    if not observe:
        return rhs, None
    ys = slice(0, -1) if boundaries.y_lower.kind == "periodic" else slice(None)
    xs = slice(0, -1) if boundaries.x_lower.kind == "periodic" else slice(None)
    return rhs, {
        "bg": float(mesh.dy * np.sum(xi["pi_bg"][:, xs]) + mesh.dx * np.sum(yi["pi_bg"][ys, :])),
        "aa": float(mesh.dy * np.sum(xi["pi_aa"][:, xs]) + mesh.dx * np.sum(yi["pi_aa"][ys, :])),
        "at": float(mesh.dy * np.sum(xi["pi_at"][:, xs]) + mesh.dx * np.sum(yi["pi_at"][ys, :])),
    }


def verify_all_compiled_kernels(gas: IdealGas) -> dict[str, float]:
    """Verify every compiled Numba benchmark kernel to < 1e-12 vs exact Python reference."""
    rng = np.random.default_rng(2026)
    shape = (32, 32)
    def _ru():
        p = np.stack([
            rng.uniform(0.5, 8.0, shape),
            rng.uniform(-8.0, 12.0, shape),
            rng.uniform(-5.0, 5.0, shape),
            rng.uniform(0.5, 100.0, shape),
        ], axis=-1)
        return primitive_to_conservative(p, gas)

    u0, u1 = _ru(), _ru()
    nrm = np.array([1.0, 0.0])
    errs = {}
    for name, fn_py, fn_nb in [
        ("1st_ES_Du", lambda a, b: cross_mode_ec_unified_flux(a, b, nrm, gas, q_aa=3.96, q_at=0.396),
                      lambda a, b: nb_unified_flux(a, b, nrm, gas, q_aa=3.96, q_at=0.396, return_channels=False)),
        ("KEP_ES_Rus", lambda a, b: chandrashekar_ec_ev_llf_flux(a, b, nrm, gas),
                       lambda a, b: nb_kep_es_rus_flux(a, b, nrm, gas)),
        ("Matrix_ES_Roe", lambda a, b: chandrashekar_es_roe_flux(a, b, nrm, gas),
                          lambda a, b: nb_es_roe_flux(a, b, nrm, gas)),
        ("HLLE", lambda a, b: hlle_flux(a, b, nrm, gas),
                 lambda a, b: nb_hlle_flux(a, b, nrm, gas)),
        ("HLLEMCC", lambda a, b: hllemcc_flux(a, b, nrm, gas),
                    lambda a, b: nb_hllemcc_flux(a, b, nrm, gas)),
    ]:
        fp = fn_py(u0, u1)
        fn = fn_nb(u0, u1)
        errs[name] = float(np.max(np.abs(fn - fp)) / np.max(np.abs(fp)))

    # Verify TeCNO-2 minmod and eno2 full RHS
    setup = case8_case.initial_setup(n=32, ny=16, gas=gas)
    for lim, use_e2 in [("TeCNO2_minmod", False), ("TeCNO2_eno2", True)]:
        rp, _ = tecno2_pathway_rhs_and_diagnostics(
            setup.state, setup.mesh, setup.boundaries, gas, q_aa=3.96, q_at=0.396,
            limiter="eno2" if use_e2 else "minmod",
        )
        rn, _ = nb_tecno2_rhs(setup.state, setup.mesh, setup.boundaries, gas, q_aa=3.96, q_at=0.396, use_eno2=use_e2, observe=True)
        errs[lim] = float(np.max(np.abs(rn - rp)) / np.max(np.abs(rp)))

    for k, v in errs.items():
        if v > 1.0e-11:
            raise AssertionError(f"Kernel verification failed for {k}: rel_err={v:.3e}")
    return errs


def time_callable(fn, *, warmup: int = 3, repeats: int = 7, inner: int = 5) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        dt = (time.perf_counter() - t0) / inner
        samples.append(dt)
    arr = np.array(samples)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25, 75])
    return {
        "median_s": med,
        "mean_s": float(np.mean(arr)),
        "iqr_s": float(q75 - q25),
        "cv_pct": float(100.0 * np.std(arr) / max(np.mean(arr), 1e-30)),
    }


def measure_peak_memory_mb(fn) -> float:
    gc.collect()
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(peak / (1024.0 * 1024.0))


def run_case8_adaptive_cfl_study(gas: IdealGas) -> list[dict[str, object]]:
    """Run full Case 8 (128x32, T=0.08) across all 6 schemes under locked dt AND max stable CFL."""
    setup = case8_case.initial_setup(gas=gas)
    proto = case8_case.locked_protocol()
    mesh, bc = setup.mesh, setup.boundaries
    t_final = float(proto["final_time"])  # 0.08
    dt_locked = float(proto["dt"])
    steps_locked = int(proto["steps"])  # 1912

    schemes = [
        ("HLLE", lambda st: finite_volume_rhs(st, mesh, bc, nb_hlle_flux, gas)),
        ("HLLEMCC", lambda st: finite_volume_rhs(st, mesh, bc, nb_hllemcc_flux, gas)),
        ("KEP-ES(Rus)", lambda st: finite_volume_rhs(st, mesh, bc, nb_kep_es_rus_flux, gas)),
        ("Matrix ES-Roe", lambda st: finite_volume_rhs(st, mesh, bc, nb_es_roe_flux, gas)),
        ("1st-Order ES (Du)", lambda st: nb_unified_rhs(st, mesh, bc, gas, q_aa=3.96, q_at=0.396, observe=False)[0]),
        ("1st-Order ES (Du+Obs)", lambda st: nb_unified_rhs(st, mesh, bc, gas, q_aa=3.96, q_at=0.396, observe=True)[0]),
        ("TeCNO-2 (minmod)", lambda st: nb_tecno2_rhs(st, mesh, bc, gas, q_aa=3.96, q_at=0.396, use_eno2=False, observe=False)[0]),
        ("TeCNO-2 (minmod+Obs)", lambda st: nb_tecno2_rhs(st, mesh, bc, gas, q_aa=3.96, q_at=0.396, use_eno2=False, observe=True)[0]),
        ("TeCNO-2 (eno2)", lambda st: nb_tecno2_rhs(st, mesh, bc, gas, q_aa=3.96, q_at=0.396, use_eno2=True, observe=False)[0]),
    ]

    def _run_to_T(rhs_fn, cfl: float | None, fixed_steps: int | None = None):
        st = setup.state.copy()
        t_cur = 0.0
        steps = 0
        rejected = 0
        t0 = time.perf_counter()
        if fixed_steps is not None:
            for _ in range(fixed_steps):
                k0 = rhs_fn(st)
                s1 = st + dt_locked * k0
                if not nb_is_physical(s1, gas):
                    return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
                k1 = rhs_fn(s1)
                s2 = 0.75 * st + 0.25 * (s1 + dt_locked * k1)
                if not nb_is_physical(s2, gas):
                    return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
                k2 = rhs_fn(s2)
                st = st / 3.0 + (2.0 / 3.0) * (s2 + dt_locked * k2)
                if not nb_is_physical(st, gas):
                    return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
                steps += 1
        else:
            assert cfl is not None
            max_steps = 30000
            while t_cur < t_final - 1e-14 and steps < max_steps:
                dt = min(nb_cartesian_dt(st, mesh.dx, mesh.dy, gas, cfl), t_final - t_cur)
                accepted = False
                for _ in range(12):
                    try:
                        k0 = rhs_fn(st)
                        s1 = st + dt * k0
                        if not nb_is_physical(s1, gas):
                            raise ValueError("s1")
                        k1 = rhs_fn(s1)
                        s2 = 0.75 * st + 0.25 * (s1 + dt * k1)
                        if not nb_is_physical(s2, gas):
                            raise ValueError("s2")
                        k2 = rhs_fn(s2)
                        s_new = st / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)
                        if not nb_is_physical(s_new, gas):
                            raise ValueError("s_new")
                        st = s_new
                        accepted = True
                        break
                    except ValueError:
                        rejected += 1
                        dt *= 0.5
                if not accepted:
                    return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
                t_cur += dt
                steps += 1
            if t_cur < t_final - 1e-12:
                return {"ok": False, "steps": steps, "rejected": rejected, "wall_s": time.perf_counter() - t0}
        wall = time.perf_counter() - t0
        prim = conservative_to_primitive(st, gas)
        fronts = local_front_widths(prim[..., 3], setup)
        spec = spectral_content(fronts["front_displacement"], setup.y, mode=case8_case.MODE)
        return {
            "ok": True,
            "steps": steps,
            "rejected": rejected,
            "wall_s": wall,
            "shock_width": float(np.nanmean(fronts["width"])),
            "front_rms": float(np.sqrt(np.nanmean(fronts["front_displacement"] ** 2))),
            "front_high_k": float(spec["high_k_energy"]),
            "rho_min": float(np.min(prim[..., 0])),
        }

    # Test CFL stability envelope on Case 8 (testing up to CFL=0.90 in steps of 0.05)
    cfl_candidates = [0.90, 0.80, 0.70, 0.60, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10]
    for _, rhs_fn in schemes:
        rhs_fn(setup.state)

    # 1. Interleaved locked dt = 4.184e-5 (1912 steps x 3 interleaved rounds -> cancels thermal/boost drift)
    locked_times_map: dict[str, list[float]] = {name: [] for name, _ in schemes}
    locked_res_map: dict[str, dict[str, object]] = {}
    for _ in range(3):
        for name, rhs_fn in schemes:
            r = _run_to_T(rhs_fn, cfl=None, fixed_steps=steps_locked)
            assert r["ok"], f"Locked run failed for {name}"
            locked_times_map[name].append(float(r["wall_s"]))
            locked_res_map[name] = r

    # 2. Find highest zero-rejection stable CFL for each scheme, then interleave 3 timing runs
    best_cfl_map: dict[str, float] = {}
    best_run_map: dict[str, dict[str, object]] = {}
    for name, rhs_fn in schemes:
        for cfl in cfl_candidates:
            r = _run_to_T(rhs_fn, cfl=cfl)
            if r["ok"] and r["rejected"] == 0 and np.isfinite(r["shock_width"]) and r["rho_min"] > 0.3 and r["front_rms"] < 0.05:
                best_cfl_map[name] = cfl
                best_run_map[name] = r
                break
    cfl_times_map: dict[str, list[float]] = {name: [] for name, _ in schemes}
    for _ in range(3):
        for name, rhs_fn in schemes:
            r = _run_to_T(rhs_fn, cfl=best_cfl_map[name])
            cfl_times_map[name].append(float(r["wall_s"]))

    results = []
    for name, _ in schemes:
        locked_med = float(np.median(locked_times_map[name]))
        cfl_med = float(np.median(cfl_times_map[name]))
        locked_res = locked_res_map[name]
        best_cfl = best_cfl_map[name]
        best_run = best_run_map[name]
        results.append({
            "scheme": name,
            "locked_steps": steps_locked,
            "locked_wall_s": locked_med,
            "locked_ms_per_step": 1000.0 * locked_med / steps_locked,
            "locked_shock_width": locked_res["shock_width"],
            "locked_front_high_k": locked_res["front_high_k"],
            "max_zero_rej_cfl": best_cfl,
            "cfl_steps": best_run["steps"],
            "cfl_rejected": best_run["rejected"],
            "cfl_wall_s": cfl_med,
            "cfl_shock_width": best_run["shock_width"],
            "cfl_front_high_k": best_run["front_high_k"],
        })
        print(
            f"  [Case8 Full] {name:22s} | locked(1912)={1000*locked_med:6.1f} ms ({1000*locked_med/steps_locked:.2f} ms/step) "
            f"| max_CFL={best_cfl:.2f} (steps={best_run['steps']}, rej=0, wall={1000*cfl_med:6.1f} ms)",
            flush=True,
        )
    return results


def measure_offline_fourier_jacobian_cost(gas: IdealGas) -> dict[str, float]:
    """Measure one-time offline Fourier-Jacobian assembly + eigensolve cost (128x32, 17 blocks)."""
    from scipy.linalg import eig
    from experiments.jcp_revision_v2.wp5_fourier_dynamics.run_wp5_nonnormal_and_growth import (
        FROZEN_BASE,
        assemble_fourier_jacobian,
    )
    setup = case8_case.initial_setup(gas=gas)
    ubar = np.load(FROZEN_BASE)["Ubar"]
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    # Time 1 block assembly + 1 eigensolve (exact linear scaling x17 blocks)
    j4 = assemble_fourier_jacobian(ubar, 32, 4, 0.396, gas, setup.pre)
    t1 = time.perf_counter()
    evals, vl, vr = eig(j4, left=True, right=True)
    t2 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "matrix_dim": int(j4.shape[0]),
        "one_block_assembly_s": float(t1 - t0),
        "one_block_eig_s": float(t2 - t1),
        "est_17_blocks_total_s": float(17.0 * (t2 - t0)),
        "peak_memory_mb": float(peak / (1024.0 * 1024.0)),
    }


def plot_cost_figure(summary_rows: list[dict[str, object]], case8_rows: list[dict[str, object]], diag_overhead: dict[str, object]) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Refined JCP editorial semantic palette for Panels (a)-(c) — Panel (d) untouched
    B_NAVY = "#2B5B84"
    B_SLATE = "#4A7BA7"
    B_BASE_BAR = "#B5C3D0"   # Calm neutral cool slate-gray for external baselines
    B_BASE_DOT = "#7B8C9D"   # Slightly deeper neutral slate for lollipop stems/dots
    B_CORAL = "#DF7A57"      # Proposed TeCNO-2 (minmod)
    B_CORAL_LT = "#E9A489"   # Proposed TeCNO-2 (eno2)
    B_CORAL_TXT = "#BD5737"
    B_SAGE = "#4F9383"       # Max zero-rejection CFL runtime accent
    B_SAGE_TXT = "#356E61"
    B_DARK = "#2B3440"

    smap = {r["scheme"]: r for r in summary_rows}
    c8map = {r["scheme"]: r for r in case8_rows}
    order = [
        ("HLLE", "HLLE", "base"),
        ("HLLEMCC", "HLLEMCC", "base"),
        ("KEP-ES(Rus)", "KEP-ES\n(Rus)", "base"),
        ("Matrix ES-Roe", "Matrix\nES-Roe", "base"),
        ("1st-Order ES (Du)", "1st-ES\n(Ours)", "es1"),
        ("TeCNO-2 (minmod)", "TeCNO-2\n(minmod)", "t2m"),
        ("TeCNO-2 (eno2)", "TeCNO-2\n(eno2)", "t2e"),
    ]
    bar_cols = [
        B_BASE_BAR if role == "base" else (B_SLATE if role == "es1" else (B_CORAL if role == "t2m" else B_CORAL_LT))
        for _, _, role in order
    ]
    lolli_cols = [
        B_BASE_DOT if role == "base" else (B_NAVY if role == "es1" else (B_CORAL if role == "t2m" else B_CORAL_LT))
        for _, _, role in order
    ]

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), constrained_layout=True)

    # Panel (a): Single-interface flux cost (semantic vertical lollipop — baselines vs proposed)
    ax = axes[0, 0]
    x = np.arange(len(order))
    ns_face = [float(smap[k]["compiled_ns_per_face"]) for k, _, _ in order]
    base_hlle = ns_face[0]
    ax.axvspan(3.52, 6.48, color="#F3F7FB", zorder=0)
    for xi, val, (_, _, role), col in zip(x, ns_face, order, lolli_cols):
        ax.vlines(xi, 0.0, val, color=col, lw=2.6 if role != "base" else 2.0, alpha=0.85, zorder=2)
        mk = "o" if role in ("base", "es1") else "s"
        ms = 6.2 if role == "base" else 7.0
        ec = "#475569" if role == "base" else (B_NAVY if role == "es1" else B_CORAL_TXT)
        ax.plot(xi, val, marker=mk, ms=ms, color=ec, mfc=col, mew=1.0, zorder=4)
        txt_c = B_DARK if role == "base" else (B_NAVY if role == "es1" else B_CORAL_TXT)
        ax.text(
            xi, val + max(ns_face) * 0.055,
            f"{val:.0f} ns\n({val/base_hlle:.1f}×)",
            ha="center", va="bottom", fontsize=6.3, color=txt_c,
            fontweight="bold" if role != "base" else "normal",
        )
    h_b = mpl.lines.Line2D([], [], color=B_BASE_DOT, marker="o", ms=5.2, lw=1.6, label="External baselines")
    h_1 = mpl.lines.Line2D([], [], color=B_NAVY, marker="o", ms=5.5, lw=1.8, label="1st-ES (Ours)")
    h_2 = mpl.lines.Line2D([], [], color=B_CORAL, marker="s", ms=5.2, lw=1.8, label="TeCNO-2 (Ours)")
    ax.legend(handles=[h_b, h_1, h_2], frameon=False, loc="upper left", fontsize=6.3, handlelength=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.3)
    ax.set_xlim(-0.55, 6.55)
    ax.set_ylim(0, max(ns_face) * 1.32)
    ax.set_ylabel("Single-interface flux time (ns / face)")
    ax.set_title(r"$\mathbf{(a)}$  Compiled flux cost (Numba $\mathtt{@njit}$, 1-core)", loc="left", pad=6)
    ax.grid(True, axis="y", alpha=0.25, ls="--", zorder=0)

    # Panel (b): Per-SSP-RK3-step cost (ms/step on 128x32) — semantic borderless stacked bars
    ax = axes[0, 1]
    step_ms = [float(c8map[k]["locked_ms_per_step"]) for k, _, _ in order]
    ax.axvspan(3.52, 6.48, color="#F3F7FB", zorder=0)
    bars_b = ax.bar(x, step_ms, width=0.56, color=bar_cols, edgecolor="none", zorder=3)
    obs_es1 = float(diag_overhead["es1_observer_extra_ms_per_step"])
    obs_t2 = float(diag_overhead["tecno2_observer_extra_ms_per_step"])
    ax.bar([4, 5], [obs_es1, obs_t2], bottom=[step_ms[4], step_ms[5]], width=0.56,
           color="#FFFFFF", edgecolor="#334155", hatch="////", lw=0.65, zorder=4)
    top_vals = [val + (obs_es1 if idx_b == 4 else (obs_t2 if idx_b == 5 else 0.0)) for idx_b, val in enumerate(step_ms)]
    for idx_b, (bar, val, top, (_, _, role)) in enumerate(zip(bars_b, step_ms, top_vals, order)):
        extra = obs_es1 if idx_b == 4 else (obs_t2 if idx_b == 5 else 0.0)
        lbl = f"{val:.2f}" + (f"\n(+{100*extra/val:.1f}%)" if extra > 0 else "")
        txt_c = B_DARK if role == "base" else (B_NAVY if role == "es1" else B_CORAL_TXT)
        ax.text(
            bar.get_x() + bar.get_width() / 2, top + max(top_vals) * 0.022, lbl,
            ha="center", va="bottom", fontsize=6.35, color=txt_c,
            fontweight="bold" if role != "base" else "normal",
        )
    p_base = mpl.patches.Patch(facecolor=B_BASE_BAR, edgecolor="none", label="Baselines (observer OFF)")
    p_es1 = mpl.patches.Patch(facecolor=B_SLATE, edgecolor="none", label="1st-ES (Ours, OFF)")
    p_t2 = mpl.patches.Patch(facecolor=B_CORAL, edgecolor="none", label="TeCNO-2 (Ours, OFF)")
    p_obs = mpl.patches.Patch(facecolor="#FFFFFF", edgecolor="#334155", hatch="////", lw=0.65, label="Optional observer (+ON)")
    ax.legend(handles=[p_base, p_es1, p_t2, p_obs], frameon=False, loc="upper left", fontsize=6.05)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.3)
    ax.set_xlim(-0.55, 6.55)
    ax.set_ylim(0, max(top_vals) * 1.36)
    ax.set_ylabel(r"Per-step cost ($128\times 32$, SSP-RK3, ms/step)")
    ax.set_title(r"$\mathbf{(b)}$  Per-step production cost vs. observer overhead", loc="left", pad=6)
    ax.grid(True, axis="y", alpha=0.25, ls="--", zorder=0)

    # Panel (c): Full Case-8 wall-clock runtime — Log-scale vertical paired dumbbell (locked dt vs max CFL)
    ax = axes[1, 0]
    t_lock = np.array([1000.0 * float(c8map[k]["locked_wall_s"]) for k, _, _ in order])
    t_cfl = np.array([1000.0 * float(c8map[k]["cfl_wall_s"]) for k, _, _ in order])
    cfls = [float(c8map[k]["max_zero_rej_cfl"]) for k, _, _ in order]

    ax.axvspan(3.52, 6.48, color="#F3F7FB", zorder=0)
    for xi, yl, yc, cf in zip(x, t_lock, t_cfl, cfls):
        ax.annotate(
            "", xy=(xi, yc * 1.13), xytext=(xi, yl * 0.88),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color="#94A3B8", lw=1.25),
            zorder=2,
        )
        # Compact speedup factor on stem midpoint (geometric mean on log scale)
        ymid = float(np.sqrt(yl * yc))
        ax.text(xi + 0.12, ymid, f"{yl/yc:.0f}×" if yl / yc >= 10 else f"{yl/yc:.1f}×",
                ha="left", va="center", fontsize=5.8, color="#64748B")
    ax.semilogy(x, t_lock, "s", color=B_NAVY, mfc="#EEF4FA", mew=1.35, ms=6.6, ls="none", zorder=4, label=r"Locked $\Delta t$ (1,912 steps)")
    ax.semilogy(x, t_cfl, "o", color=B_SAGE_TXT, mfc=B_SAGE, mew=1.0, ms=6.8, ls="none", zorder=5, label=r"Max zero-rejection CFL")
    for xi, yc, cf in zip(x, t_cfl, cfls):
        ax.text(xi, yc * 0.72, f"{cf:.2f}", ha="center", va="top", fontsize=6.4, color=B_SAGE_TXT, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.3)
    ax.set_xlim(-0.55, 6.65)
    ax.set_ylim(95.0, 52000.0)
    ax.set_ylabel(r"Full Case-8 wall time ($128\times 32,\ T=0.08$, ms)")
    ax.set_title(r"$\mathbf{(c)}$  Case-8 runtime (numbers = max zero-rej. CFL)", loc="left", pad=6)
    ax.grid(True, axis="y", which="major", alpha=0.25, ls="--", zorder=0)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5, ncol=2, columnspacing=0.9)

    # Panel (d): Resolution-stability-cost Pareto synthesis (Case 8) with clean non-overlapping callouts
    ax = axes[1, 1]
    pts = [
        ("HLLE", "HLLE\n(Non-ES, no contact)", C_GRAY, "s"),
        ("HLLEMCC", "HLLEMCC\n(Quirk amp.)", C_SKY, "^"),
        ("KEP-ES(Rus)", "KEP-ES(Rus)\n(ES, +43% wide)", C_TEAL, "D"),
        ("Matrix ES-Roe", "ES-Roe\n(ES, Quirk fail)", C_AMBER, "X"),
        ("1st-Order ES (Du)", "1st-ES $D_u$\n(Ours, ES+Quirk OK)", C_BLUE, "o"),
        ("TeCNO-2 (minmod)", "TeCNO-2 (minmod)\n(Ours, 2nd-order ES)", C_VERM, "P"),
    ]
    max_wt = max(1000.0 * float(c8map[k]["cfl_wall_s"]) for k, _, _, _ in pts)
    # Use data-coordinate xytext for rock-solid zero overlap across any wall-clock scale
    label_coords = {
        "HLLE": (0.04 * max_wt, 0.056),
        "KEP-ES(Rus)": (0.28 * max_wt, 0.044),
        "HLLEMCC": (0.37 * max_wt, 0.025),
        "Matrix ES-Roe": (0.37 * max_wt, 0.004),
        "1st-Order ES (Du)": (0.64 * max_wt, 0.038),
        "TeCNO-2 (minmod)": (0.33 * max_wt, 0.068),
    }
    for key, lbl, col, mk in pts:
        wt_ms = 1000.0 * float(c8map[key]["cfl_wall_s"])
        ws = float(c8map[key]["locked_shock_width"])
        ax.scatter(wt_ms, ws, s=75, color=col, marker=mk, edgecolor=C_DARK, lw=0.7, zorder=4)
        tx, ty = label_coords[key]
        ax.annotate(
            lbl,
            xy=(wt_ms, ws),
            xytext=(tx, ty),
            fontsize=6.3,
            color=C_DARK,
            va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, shrinkA=2, shrinkB=5),
        )

    ax.set_xlabel(r"Case-8 runtime at max zero-rejection CFL (ms)")
    ax.set_ylabel(r"Case-8 shock width $W_{10\text{–}90}$ (at $T=0.08$)")
    ax.set_xlim(0, max_wt * 1.15)
    ax.set_ylim(0.0, 0.082)
    ax.set_title(r"$\mathbf{(d)}$  Resolution–stability–cost synthesis (Case 8)", loc="left", pad=6)
    ax.grid(True, alpha=0.25, ls="--")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / "fig_wp7b_computational_efficiency.png"
    pdf_path = FIG_DIR / "fig_wp7b_computational_efficiency.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[PLOT] Saved {png_path} and {pdf_path}")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gas = IdealGas(1.4)

    print("[WP7-5] Step 1: Verifying all compiled Numba kernels against exact Python references...", flush=True)
    ver_errs = verify_all_compiled_kernels(gas)
    print(f"  Verified (<1e-11): {ver_errs}", flush=True)

    # Prepare mixed shock/smooth test faces (16,384 faces) for single-interface flux benchmark
    setup_128 = case8_case.initial_setup(n=128, ny=32, gas=gas)
    setup_256 = case8_case.initial_setup(n=256, ny=64, gas=gas)
    n_faces = 16384
    gh_256 = with_ghost_cells(setup_256.state, setup_256.boundaries, gas)
    ul_f = np.ascontiguousarray(gh_256[1:-1, :-1][:, :256].reshape(n_faces, 4))
    ur_f = np.ascontiguousarray(gh_256[1:-1, 1:][:, :256].reshape(n_faces, 4))
    pad2_256 = with_two_ghost_layers(setup_256.state, setup_256.boundaries, gas)
    w2_256 = _entropy_vars_2d(pad2_256, float(gas.gamma))
    t_u0 = np.ascontiguousarray(pad2_256[2:-2, 1:-3].reshape(n_faces, 4))
    t_up1 = np.ascontiguousarray(pad2_256[2:-2, 2:-2].reshape(n_faces, 4))
    t_wm1 = np.ascontiguousarray(w2_256[2:-2, :-4].reshape(n_faces, 4))
    t_w0 = np.ascontiguousarray(w2_256[2:-2, 1:-3].reshape(n_faces, 4))
    t_wp1 = np.ascontiguousarray(w2_256[2:-2, 2:-2].reshape(n_faces, 4))
    t_wp2 = np.ascontiguousarray(w2_256[2:-2, 3:-1].reshape(n_faces, 4))
    nrm_x = np.array([1.0, 0.0])

    # Define benchmark table of schemes (production observer OFF + observer ON rows)
    def _py_tecno2_flux(use_e2: bool):
        from solver.fluxes.tecno2_pathway import _tecno2_directional_flux
        lim = "eno2" if use_e2 else "minmod"
        return lambda: _tecno2_directional_flux(
            t_u0, t_u0, t_up1, t_up1, t_wm1, t_w0, t_wp1, t_wp2, nrm_x, gas, q_aa=3.96, q_at=0.396, limiter=lim
        )

    scheme_specs = [
        (
            "HLLE",
            lambda: hlle_flux(ul_f, ur_f, nrm_x, gas),
            lambda: nb_hlle_flux(ul_f, ur_f, nrm_x, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, hlle_flux, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, nb_hlle_flux, gas),
        ),
        (
            "HLLEMCC",
            lambda: hllemcc_flux(ul_f, ur_f, nrm_x, gas),
            lambda: nb_hllemcc_flux(ul_f, ur_f, nrm_x, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, hllemcc_flux, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, nb_hllemcc_flux, gas),
        ),
        (
            "KEP-ES(Rus)",
            lambda: chandrashekar_ec_ev_llf_flux(ul_f, ur_f, nrm_x, gas),
            lambda: nb_kep_es_rus_flux(ul_f, ur_f, nrm_x, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, chandrashekar_ec_ev_llf_flux, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, nb_kep_es_rus_flux, gas),
        ),
        (
            "Matrix ES-Roe",
            lambda: chandrashekar_es_roe_flux(ul_f, ur_f, nrm_x, gas),
            lambda: nb_es_roe_flux(ul_f, ur_f, nrm_x, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, chandrashekar_es_roe_flux, gas),
            lambda st, m, b: finite_volume_rhs(st, m, b, nb_es_roe_flux, gas),
        ),
        (
            "1st-Order ES (Du)",
            lambda: cross_mode_ec_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=0.396),
            lambda: nb_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=0.396, return_channels=False),
            lambda st, m, b: finite_volume_rhs(st, m, b, lambda l, r, n, g: cross_mode_ec_unified_flux(l, r, n, g, q_aa=3.96, q_at=0.396), gas),
            lambda st, m, b: nb_unified_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, observe=False)[0],
        ),
        (
            "1st-Order ES (Du+Obs)",
            lambda: cross_mode_ec_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=0.396),
            lambda: nb_unified_flux(ul_f, ur_f, nrm_x, gas, q_aa=3.96, q_at=0.396, return_channels=True),
            lambda st, m, b: finite_volume_rhs(st, m, b, lambda l, r, n, g: cross_mode_ec_unified_flux(l, r, n, g, q_aa=3.96, q_at=0.396), gas),
            lambda st, m, b: nb_unified_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, observe=True)[0],
        ),
        (
            "TeCNO-2 (minmod)",
            _py_tecno2_flux(False),
            lambda: _tecno2_flux_loop(t_u0, t_up1, t_wm1, t_w0, t_wp1, t_wp2, 1.0, 0.0, float(gas.gamma), 3.96, 0.396, False, False),
            lambda st, m, b: tecno2_pathway_rhs_and_diagnostics(st, m, b, gas, q_aa=3.96, q_at=0.396, limiter="minmod")[0],
            lambda st, m, b: nb_tecno2_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, use_eno2=False, observe=False)[0],
        ),
        (
            "TeCNO-2 (minmod+Obs)",
            _py_tecno2_flux(False),
            lambda: _tecno2_flux_loop(t_u0, t_up1, t_wm1, t_w0, t_wp1, t_wp2, 1.0, 0.0, float(gas.gamma), 3.96, 0.396, False, True),
            lambda st, m, b: tecno2_pathway_rhs_and_diagnostics(st, m, b, gas, q_aa=3.96, q_at=0.396, limiter="minmod")[0],
            lambda st, m, b: nb_tecno2_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, use_eno2=False, observe=True)[0],
        ),
        (
            "TeCNO-2 (eno2)",
            _py_tecno2_flux(True),
            lambda: _tecno2_flux_loop(t_u0, t_up1, t_wm1, t_w0, t_wp1, t_wp2, 1.0, 0.0, float(gas.gamma), 3.96, 0.396, True, False),
            lambda st, m, b: tecno2_pathway_rhs_and_diagnostics(st, m, b, gas, q_aa=3.96, q_at=0.396, limiter="eno2")[0],
            lambda st, m, b: nb_tecno2_rhs(st, m, b, gas, q_aa=3.96, q_at=0.396, use_eno2=True, observe=False)[0],
        ),
    ]

    print("[WP7-5] Step 2: Interleaved micro-benchmarking single-interface flux, RHS, per-step, and peak RAM...", flush=True)
    dt_s = float(case8_case.locked_protocol()["dt"])

    def _one_ssprk3_step(st, rhs_fn):
        k0 = rhs_fn(st)
        s1 = st + dt_s * k0
        k1 = rhs_fn(s1)
        s2 = 0.75 * st + 0.25 * (s1 + dt_s * k1)
        k2 = rhs_fn(s2)
        return st / 3.0 + (2.0 / 3.0) * (s2 + dt_s * k2)

    # Warmup all kernels before interleaved timing
    for name, f_py, f_nb, rhs_py, rhs_nb in scheme_specs:
        f_py(); f_nb()
        rhs_py(setup_128.state, setup_128.mesh, setup_128.boundaries)
        rhs_nb(setup_128.state, setup_128.mesh, setup_128.boundaries)
        rhs_nb(setup_256.state, setup_256.mesh, setup_256.boundaries)

    # Interleaved compiled timing (9 rounds across all schemes cancels turbo/thermal drift!)
    nb_samples: dict[str, dict[str, list[float]]] = {
        name: {"face": [], "rhs128": [], "rhs256": [], "step128": []} for name, *_ in scheme_specs
    }
    for _ in range(9):
        for name, _, f_nb, _, rhs_nb in scheme_specs:
            t_a = time.perf_counter()
            for _ in range(25):
                f_nb()
            nb_samples[name]["face"].append((time.perf_counter() - t_a) / 25)

            t_a = time.perf_counter()
            for _ in range(30):
                rhs_nb(setup_128.state, setup_128.mesh, setup_128.boundaries)
            nb_samples[name]["rhs128"].append((time.perf_counter() - t_a) / 30)

            t_a = time.perf_counter()
            for _ in range(8):
                rhs_nb(setup_256.state, setup_256.mesh, setup_256.boundaries)
            nb_samples[name]["rhs256"].append((time.perf_counter() - t_a) / 8)

            t_a = time.perf_counter()
            for _ in range(15):
                _one_ssprk3_step(setup_128.state, lambda u: rhs_nb(u, setup_128.mesh, setup_128.boundaries))
            nb_samples[name]["step128"].append((time.perf_counter() - t_a) / 15)

    summary_rows: list[dict[str, object]] = []
    for name, f_py, f_nb, rhs_py, rhs_nb in scheme_specs:
        t_f_py = time_callable(f_py, warmup=1, repeats=5, inner=2)
        t_rhs128_py = time_callable(lambda: rhs_py(setup_128.state, setup_128.mesh, setup_128.boundaries), warmup=1, repeats=5, inner=2)
        t_step128_py = time_callable(lambda: _one_ssprk3_step(setup_128.state, lambda u: rhs_py(u, setup_128.mesh, setup_128.boundaries)), warmup=1, repeats=5, inner=1)

        arr_f = np.array(nb_samples[name]["face"])
        arr_r128 = np.array(nb_samples[name]["rhs128"])
        arr_r256 = np.array(nb_samples[name]["rhs256"])
        arr_s128 = np.array(nb_samples[name]["step128"])

        mem_128_py = measure_peak_memory_mb(lambda: _one_ssprk3_step(setup_128.state, lambda u: rhs_py(u, setup_128.mesh, setup_128.boundaries)))
        mem_128_nb = measure_peak_memory_mb(lambda: _one_ssprk3_step(setup_128.state, lambda u: rhs_nb(u, setup_128.mesh, setup_128.boundaries)))
        mem_256_nb = measure_peak_memory_mb(lambda: _one_ssprk3_step(setup_256.state, lambda u: rhs_nb(u, setup_256.mesh, setup_256.boundaries)))

        row = {
            "scheme": name,
            "numpy_us_per_face": 1e6 * t_f_py["median_s"] / n_faces,
            "compiled_ns_per_face": 1e9 * float(np.median(arr_f)) / n_faces,
            "compiled_face_cv_pct": float(100.0 * np.std(arr_f) / max(np.mean(arr_f), 1e-30)),
            "numpy_128x32_ms_per_rhs": 1e3 * t_rhs128_py["median_s"],
            "compiled_128x32_ms_per_rhs": 1e3 * float(np.median(arr_r128)),
            "compiled_256x64_ms_per_rhs": 1e3 * float(np.median(arr_r256)),
            "numpy_128x32_ms_per_step": 1e3 * t_step128_py["median_s"],
            "compiled_128x32_ms_per_step": 1e3 * float(np.median(arr_s128)),
            "compiled_128x32_us_per_cell_step": 1e6 * float(np.median(arr_s128)) / (128 * 32),
            "peak_ram_128x32_numpy_mb": mem_128_py,
            "peak_ram_128x32_compiled_mb": mem_128_nb,
            "peak_ram_256x64_compiled_mb": mem_256_nb,
        }
        summary_rows.append(row)
        print(
            f"  [Micro] {name:22s} | face={row['compiled_ns_per_face']:5.1f} ns ({row['numpy_us_per_face']:5.2f} us Py) "
            f"| RHS128={row['compiled_128x32_ms_per_rhs']:.3f} ms | step128={row['compiled_128x32_ms_per_step']:.3f} ms "
            f"({row['numpy_128x32_ms_per_step']:.1f} ms Py) | RAM256={mem_256_nb:.2f} MB",
            flush=True,
        )

    print("[WP7-5] Step 3: Full Case-8 runtime + max zero-rejection CFL study...", flush=True)
    case8_rows = run_case8_adaptive_cfl_study(gas)

    print("[WP7-5] Step 4: Measuring separate offline Fourier-Jacobian diagnostic cost...", flush=True)
    fj_cost = measure_offline_fourier_jacobian_cost(gas)
    print(f"  [Offline FJ] {fj_cost}", flush=True)

    c8map = {r["scheme"]: r for r in case8_rows}
    smap = {r["scheme"]: r for r in summary_rows}
    diag_overhead = {
        "es1_observer_extra_ms_per_step": float(c8map["1st-Order ES (Du+Obs)"]["locked_ms_per_step"]) - float(c8map["1st-Order ES (Du)"]["locked_ms_per_step"]),
        "es1_observer_overhead_pct": 100.0 * (float(c8map["1st-Order ES (Du+Obs)"]["locked_ms_per_step"]) / float(c8map["1st-Order ES (Du)"]["locked_ms_per_step"]) - 1.0),
        "tecno2_observer_extra_ms_per_step": float(c8map["TeCNO-2 (minmod+Obs)"]["locked_ms_per_step"]) - float(c8map["TeCNO-2 (minmod)"]["locked_ms_per_step"]),
        "tecno2_observer_overhead_pct": 100.0 * (float(c8map["TeCNO-2 (minmod+Obs)"]["locked_ms_per_step"]) / float(c8map["TeCNO-2 (minmod)"]["locked_ms_per_step"]) - 1.0),
        "micro_es1_observer_overhead_pct": 100.0 * (float(smap["1st-Order ES (Du+Obs)"]["compiled_128x32_ms_per_step"]) / float(smap["1st-Order ES (Du)"]["compiled_128x32_ms_per_step"]) - 1.0),
        "micro_tecno2_observer_overhead_pct": 100.0 * (float(smap["TeCNO-2 (minmod+Obs)"]["compiled_128x32_ms_per_step"]) / float(smap["TeCNO-2 (minmod)"]["compiled_128x32_ms_per_step"]) - 1.0),
        "offline_fourier_jacobian": fj_cost,
    }

    csv_path = OUT_DIR / "computational_cost_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    c8_csv = OUT_DIR / "computational_cost_case8_cfl.csv"
    with c8_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(case8_rows[0].keys()))
        w.writeheader()
        w.writerows(case8_rows)

    json_path = OUT_DIR / "computational_cost_benchmark.json"
    json_path.write_text(
        json.dumps(
            {
                "hardware": {
                    "cpu": "13th Gen Intel Core i7-13620H (10C/16T, single-thread benchmark)",
                    "ram_gb": 16.0,
                    "os": platform.platform(),
                    "python": sys.version.split()[0],
                    "numpy": np.__version__,
                },
                "kernel_verification_rel_err": ver_errs,
                "micro_benchmarks": summary_rows,
                "case8_full_and_cfl": case8_rows,
                "diagnostic_overhead_separated": diag_overhead,
                "wall_total_s": time.perf_counter() - t0,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    plot_cost_figure(summary_rows, case8_rows, diag_overhead)
    print(f"[WP7-5] COMPLETE in {time.perf_counter() - t0:.1f}s -> {json_path}")


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        cached = json.loads((OUT_DIR / "computational_cost_benchmark.json").read_text(encoding="utf-8"))
        plot_cost_figure(
            cached["micro_benchmarks"],
            cached["case8_full_and_cfl"],
            cached["diagnostic_overhead_separated"],
        )
    else:
        main()
