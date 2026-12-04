"""WP2: Matched-total-budget tangential dissipation comparison & Gouasmi (2022) M6 audit.

Runs four controlled, method-agnostic verification suites on frozen Case 8 and Case 7:
  Part A1 (Regime I):  Baseline D_u matched-budget comparison on Case 8 (128x32, M=6, T=0.08)
                       across M1 (acoustic_es), M2a (pressure_es), M2b (compression_pressure_es),
                       M3 (ungated_es), M4a (classical_tav_cons), M4b (Beccantini-style NS-TAV),
                       M4b' (ungated NS-TAV), M4c (momentum-only TAV), and M5 (normal_acoustic_only
                       matched to exact E_total^*).
  Part A2 (Regime II): 3x strengthened tangential budget (q_at=1.188 for M1) matched comparison
                       for M1, M2a, M2b, M3, M4a, M4b, and M5.
  Part B:              Zero-recalibration parasitic leakage audit on smooth periodic isentropic
                       vortex (64x64, T=10.0) using exact Regime-I Case-8 calibrated parameters.
  Part C:              Mach-scaling thermodynamic (2*beta_bar*p_bar*a) vs. mechanical (rho_bar*a)
                       weight audit and facewise Pi_tan sign audit across M in [2, 20].
  Part D (M6):         Gouasmi (2022)-style a posteriori eigenfamily entropy breakdown on Case 8
                       for monolithic Chandrashekar KEP-ES(Rus) and matrix ES-Roe.

All frozen solver modules remain strictly untouched.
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
from solver.core.boundary import BoundarySet, with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    assert_physical,
    conservative_to_primitive,
    primitive_to_conservative,
)
from solver.diagnostics.flagship_cross_modal_case8 import (
    local_front_widths,
    spectral_content,
)
from solver.fluxes.baselines_tangential import (
    PRESSURE_EPS,
    chandrashekar_es_roe_flux,
    gouasmi_posteriori_modal_breakdown,
    tangential_baseline_flux_with_entropy,
)
from solver.fluxes.chandrashekar_es import chandrashekar_ec_ev_llf_flux, chandrashekar_ec_flux
from solver.fluxes.common import normalised_normal
from solver.fluxes.tecno2_pathway import simultaneous_pathway_eigendecomposition


OUT_DIR = Path(__file__).resolve().parent / "outputs"
WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)
Q_AA_REF = 3.96
Q_AT_REF = 0.396
Q_AT_HIGH = 1.188


# ---------------------------------------------------------------------------
# Fast single-pass fused interface flux + exact channel entropy evaluator
# ---------------------------------------------------------------------------

def fused_interface_flux_and_entropy(
    left: np.ndarray,
    right: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    method: str,
    q_aa: float,
    strength: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Single-pass vectorized flux & exact signed facewise entropy production.

    Verified against ``baselines_tangential.tangential_baseline_flux_with_entropy``
    to < 1e-12 across all 9 methods before any production run starts.
    """
    unit = normalised_normal(normal)
    nx = unit[..., 0]
    ny = unit[..., 1]

    eff_q_aa = float(strength) if method == "normal_acoustic_only" else float(q_aa)
    eff_q_at = float(strength) if method == "acoustic_es" else 0.0

    ec = chandrashekar_ec_flux(left, right, unit, gas)
    eig = simultaneous_pathway_eigendecomposition(
        left, right, unit, gas, q_aa=eff_q_aa, q_at=eff_q_at
    )
    v_mat = eig["V"]
    jump_w = entropy_variables(right, gas) - entropy_variables(left, gas)
    z = np.einsum("...ji,...j->...i", v_mat, jump_w)

    pi_bg = 0.5 * np.sum(eig["lambda_bg"] * z * z, axis=-1)
    pi_aa = 0.5 * np.sum(eig["lambda_aa"] * z * z, axis=-1)

    if method == "normal_acoustic_only":
        diss = 0.5 * np.einsum("...ij,...j->...i", v_mat, (eig["lambda_bg"] + eig["lambda_aa"]) * z)
        flux = ec - diss
        pi_tan = np.zeros_like(pi_bg)
        return flux, {
            "pi_bg": pi_bg,
            "pi_aa": pi_aa,
            "pi_tan": pi_tan,
            "pi_total": pi_bg + pi_aa,
            "neg_mask": pi_tan < -1.0e-15,
        }

    if method == "acoustic_es":
        diss = 0.5 * np.einsum("...ij,...j->...i", v_mat, eig["lambda_total"] * z)
        flux = ec - diss
        pi_tan = 0.5 * np.sum(eig["lambda_at"] * z * z, axis=-1)
        return flux, {
            "pi_bg": pi_bg,
            "pi_aa": pi_aa,
            "pi_tan": pi_tan,
            "pi_total": pi_bg + pi_aa + pi_tan,
            "neg_mask": pi_tan < -1.0e-15,
        }

    # Shared frozen base flux (q_aa, q_at=0)
    base_diss = 0.5 * np.einsum("...ij,...j->...i", v_mat, (eig["lambda_bg"] + eig["lambda_aa"]) * z)
    base_flux = ec - base_diss

    gm1 = gas.gamma - 1.0
    rho_l = left[..., 0]
    u_l = left[..., 1] / rho_l
    v_l = left[..., 2] / rho_l
    p_l = gm1 * (left[..., 3] - 0.5 * rho_l * (u_l * u_l + v_l * v_l))

    rho_r = right[..., 0]
    u_r = right[..., 1] / rho_r
    v_r = right[..., 2] / rho_r
    p_r = gm1 * (right[..., 3] - 0.5 * rho_r * (u_r * u_r + v_r * v_r))

    gp = np.abs(p_r - p_l) / (p_r + p_l + PRESSURE_EPS)

    if method in ("pressure_es", "compression_pressure_es", "ungated_es"):
        if method == "pressure_es":
            gate = gp
        elif method == "compression_pressure_es":
            rho_bar = 0.5 * (rho_l + rho_r)
            p_bar = 0.5 * (p_l + p_r)
            sound = np.sqrt(gas.gamma * p_bar / rho_bar)
            un_l = u_l * nx + v_l * ny
            un_r = u_r * nx + v_r * ny
            delta_n = (un_r - un_l) / sound
            m = eig["m"]
            gate = (1.0 + m) * gp * np.maximum(0.0, -delta_n / (1.0 + m))
        else:
            gate = np.ones_like(gp)
        # Column 2 of V is exact t_w; z[..., 2] is exact t_w^T Delta w.
        t_vec = v_mat[..., :, 2]
        z_t = z[..., 2]
        tan_flux = -0.5 * (float(strength) * gate * z_t)[..., None] * t_vec
        flux = base_flux + tan_flux
        pi_tan = 0.5 * float(strength) * gate * z_t * z_t
        return flux, {
            "pi_bg": pi_bg,
            "pi_aa": pi_aa,
            "pi_tan": pi_tan,
            "pi_total": pi_bg + pi_aa + pi_tan,
            "neg_mask": pi_tan < -1.0e-15,
        }

    # Classical tangential artificial viscosity variants (M4a, M4b, M4b', M4c)
    rho_bar = 0.5 * (rho_l + rho_r)
    p_bar = 0.5 * (p_l + p_r)
    sound = np.sqrt(gas.gamma * p_bar / rho_bar)
    ut_l = -u_l * ny + v_l * nx
    ut_r = -u_r * ny + v_r * nx
    ut_bar = 0.5 * (ut_l + ut_r)

    if method == "classical_tav_ns_ungated":
        gate = np.ones_like(gp)
    elif method == "classical_tav_ns_acoustic":
        gate = eig["J"]
    else:
        gate = gp
    tan_flux = np.zeros_like(left, dtype=float)
    if method == "classical_tav_cons":
        nu = float(strength) * sound * gate
        delta_mt = rho_r * ut_r - rho_l * ut_l
        f_t = -nu * delta_mt
        f_e = -nu * ut_bar * delta_mt
    elif method in ("classical_tav_ns_pressure", "classical_tav_ns_acoustic", "classical_tav_ns_ungated"):
        mu = float(strength) * rho_bar * sound * gate
        delta_ut = ut_r - ut_l
        f_t = -mu * delta_ut
        f_e = -mu * ut_bar * delta_ut
    elif method == "classical_tav_mom_only":
        mu = float(strength) * rho_bar * sound * gate
        delta_ut = ut_r - ut_l
        f_t = -mu * delta_ut
        f_e = np.zeros_like(f_t)
    else:
        raise ValueError(f"Unknown method: {method!r}")

    # Rotate local tangential momentum flux (0, 0, f_t, f_e) back to global (x, y).
    tan_flux[..., 1] = -ny * f_t
    tan_flux[..., 2] = nx * f_t
    tan_flux[..., 3] = f_e
    flux = base_flux + tan_flux
    pi_tan = -np.einsum("...i,...i->...", jump_w, tan_flux)
    return flux, {
        "pi_bg": pi_bg,
        "pi_aa": pi_aa,
        "pi_tan": pi_tan,
        "pi_total": pi_bg + pi_aa + pi_tan,
        "neg_mask": pi_tan < -1.0e-15,
    }


def verify_fused_equivalence() -> None:
    """Assert fused evaluator matches baselines_tangential.py to < 1e-12 on all 9 methods."""
    setup = case8_case.initial_setup()
    ghost = with_ghost_cells(setup.state, setup.boundaries, setup.gas)
    xl, xr = ghost[1:-1, :-1], ghost[1:-1, 1:]
    yl, yr = ghost[:-1, 1:-1], ghost[1:, 1:-1]
    methods = (
        "acoustic_es",
        "pressure_es",
        "compression_pressure_es",
        "ungated_es",
        "classical_tav_cons",
        "classical_tav_ns_pressure",
        "classical_tav_ns_acoustic",
        "classical_tav_ns_ungated",
        "classical_tav_mom_only",
        "normal_acoustic_only",
    )
    for m in methods:
        s_val = 3.96 if m == "normal_acoustic_only" else 0.396
        for (l_st, r_st, nrm) in ((xl, xr, np.array([1.0, 0.0])), (yl, yr, np.array([0.0, 1.0]))):
            f_ref, i_ref = tangential_baseline_flux_with_entropy(
                l_st, r_st, nrm, setup.gas, method=m, q_aa=Q_AA_REF, strength=s_val
            )
            f_new, i_new = fused_interface_flux_and_entropy(
                l_st, r_st, nrm, setup.gas, method=m, q_aa=Q_AA_REF, strength=s_val
            )
            f_err = float(np.max(np.abs(f_new - f_ref))) / max(1.0, float(np.max(np.abs(f_ref))))
            if f_err > 1.0e-12:
                raise RuntimeError(f"Fused flux mismatch for {m}: {f_err}")
            for k in ("pi_bg", "pi_aa", "pi_tan", "pi_total"):
                p_err = float(np.max(np.abs(i_new[k] - i_ref[k]))) / max(
                    1.0, float(np.max(np.abs(i_ref[k])))
                )
                if p_err > 1.0e-12:
                    raise RuntimeError(f"Fused {k} mismatch for {m}: {p_err}")
    print("[CHECK] Fused single-pass evaluator verified to < 1e-12 across all 9 methods.", flush=True)


# ---------------------------------------------------------------------------
# Case 8 runner (fused single-pass + exact J2B localization + negative audit)
# ---------------------------------------------------------------------------

def _case8_front_masks(setup: object) -> tuple[np.ndarray, np.ndarray]:
    mesh = setup.mesh
    x_face = mesh.xlim[0] + np.arange(mesh.nx + 1) * mesh.dx
    x_cell = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y_face = mesh.ylim[0] + np.arange(mesh.ny) * mesh.dy
    x_mask = np.abs(x_face[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    y_mask = np.abs(x_cell[None, :] - setup.shock_front(y_face)[:, None]) <= 0.08
    return x_mask, y_mask


def run_case8_method(
    method: str,
    strength: float,
    *,
    q_aa: float = Q_AA_REF,
    save_cell_map: bool = False,
) -> dict[str, object]:
    """Run frozen Case 8 (128x32, 1912 SSP-RK3 steps, T=0.08) for one comparison method."""
    t0 = time.perf_counter()
    setup = case8_case.initial_setup()
    proto = case8_case.locked_protocol()
    mesh = setup.mesh
    gas = setup.gas
    boundaries = setup.boundaries
    dt = float(proto["dt"])
    steps = int(proto["steps"])
    x_mask, y_mask = _case8_front_masks(setup)
    nx_arr = np.array([1.0, 0.0])
    ny_arr = np.array([0.0, 1.0])

    state = np.array(setup.state, copy=True)
    acc = {
        "bg": 0.0,
        "aa": 0.0,
        "tan": 0.0,
        "tan_pos": 0.0,
        "tan_neg": 0.0,
        "tan_abs": 0.0,
        "total": 0.0,
        "front_tan": 0.0,
        "front_tan_abs": 0.0,
    }
    min_pi_tan = 0.0
    max_pi_tan = 0.0
    max_neg_faces_stage = 0
    total_neg_face_events = 0
    total_face_events = 0
    cell_map = np.zeros(state.shape[:2], dtype=float) if save_cell_map else None

    def _stage(u_st: np.ndarray) -> tuple[np.ndarray, dict[str, float], np.ndarray | None]:
        nonlocal min_pi_tan, max_pi_tan, max_neg_faces_stage, total_neg_face_events, total_face_events
        ghost = with_ghost_cells(u_st, boundaries, gas)
        fx, xi = fused_interface_flux_and_entropy(
            ghost[1:-1, :-1], ghost[1:-1, 1:], nx_arr, gas, method=method, q_aa=q_aa, strength=strength
        )
        fy, yi = fused_interface_flux_and_entropy(
            ghost[:-1, 1:-1], ghost[1:, 1:-1], ny_arr, gas, method=method, q_aa=q_aa, strength=strength
        )
        rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

        # Periodic y seam counted once ([:-1, :]), matching frozen J2B observer.
        y_bg = yi["pi_bg"][:-1, :]
        y_aa = yi["pi_aa"][:-1, :]
        y_tan = yi["pi_tan"][:-1, :]
        y_tot = yi["pi_total"][:-1, :]
        x_tan = xi["pi_tan"]

        dot_bg = float(mesh.dy * np.sum(xi["pi_bg"]) + mesh.dx * np.sum(y_bg))
        dot_aa = float(mesh.dy * np.sum(xi["pi_aa"]) + mesh.dx * np.sum(y_aa))
        dot_tan = float(mesh.dy * np.sum(x_tan) + mesh.dx * np.sum(y_tan))
        dot_tot = float(mesh.dy * np.sum(xi["pi_total"]) + mesh.dx * np.sum(y_tot))
        dot_tan_pos = float(
            mesh.dy * np.sum(np.maximum(x_tan, 0.0)) + mesh.dx * np.sum(np.maximum(y_tan, 0.0))
        )
        dot_tan_neg = float(
            mesh.dy * np.sum(np.minimum(x_tan, 0.0)) + mesh.dx * np.sum(np.minimum(y_tan, 0.0))
        )
        dot_tan_abs = float(
            mesh.dy * np.sum(np.abs(x_tan)) + mesh.dx * np.sum(np.abs(y_tan))
        )
        dot_front_tan = float(
            mesh.dy * np.sum(x_tan[x_mask]) + mesh.dx * np.sum(y_tan[y_mask])
        )
        dot_front_tan_abs = float(
            mesh.dy * np.sum(np.abs(x_tan[x_mask])) + mesh.dx * np.sum(np.abs(y_tan[y_mask]))
        )

        mn = min(float(np.min(x_tan)), float(np.min(y_tan)))
        mx = max(float(np.max(x_tan)), float(np.max(y_tan)))
        if mn < min_pi_tan:
            min_pi_tan = mn
        if mx > max_pi_tan:
            max_pi_tan = mx
        n_neg = int(np.count_nonzero(xi["neg_mask"]) + np.count_nonzero(yi["neg_mask"][:-1, :]))
        n_tot = int(x_tan.size + y_tan.size)
        if n_neg > max_neg_faces_stage:
            max_neg_faces_stage = n_neg
        total_neg_face_events += n_neg
        total_face_events += n_tot

        cmap = None
        if save_cell_map:
            cmap = mesh.dy * (0.5 * x_tan[:, :-1] + 0.5 * x_tan[:, 1:])
            cmap[:, 0] += 0.5 * mesh.dy * x_tan[:, 0]
            cmap[:, -1] += 0.5 * mesh.dy * x_tan[:, -1]
            cmap += 0.5 * mesh.dx * (y_tan + np.roll(y_tan, -1, axis=0))

        return rhs, {
            "bg": dot_bg,
            "aa": dot_aa,
            "tan": dot_tan,
            "tan_pos": dot_tan_pos,
            "tan_neg": dot_tan_neg,
            "tan_abs": dot_tan_abs,
            "total": dot_tot,
            "front_tan": dot_front_tan,
            "front_tan_abs": dot_front_tan_abs,
        }, cmap

    for _ in range(steps):
        k0, r0, c0 = _stage(state)
        s1 = state + dt * k0
        assert_physical(s1, gas)
        k1, r1, c1 = _stage(s1)
        s2 = 0.75 * state + 0.25 * (s1 + dt * k1)
        assert_physical(s2, gas)
        k2, r2, c2 = _stage(s2)
        state = state / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)
        assert_physical(state, gas)

        for key in acc:
            acc[key] += dt * (WEIGHTS[0] * r0[key] + WEIGHTS[1] * r1[key] + WEIGHTS[2] * r2[key])
        if cell_map is not None:
            cell_map += dt * (WEIGHTS[0] * c0 + WEIGHTS[1] * c1 + WEIGHTS[2] * c2)

    prim = conservative_to_primitive(state, gas)
    fronts = local_front_widths(prim[..., 3], setup)
    spec = spectral_content(fronts["front_displacement"], setup.y, mode=case8_case.MODE)
    # Transverse high-k energy inside |x - x_s(y)| <= 0.08 matching baseline_case8_production
    x_c = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    win = np.abs(x_c[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    v_prof = np.array([
        float(np.mean(prim[j, win[j], 2])) if np.any(win[j]) else 0.0 for j in range(mesh.ny)
    ])
    v_spec = spectral_content(v_prof, setup.y, mode=case8_case.MODE)

    loc_signed = acc["front_tan"] / acc["tan"] if abs(acc["tan"]) > 1.0e-18 else 0.0
    loc_abs = acc["front_tan_abs"] / acc["tan_abs"] if acc["tan_abs"] > 1.0e-18 else 0.0
    res: dict[str, object] = {
        "method": method,
        "q_aa": float(strength) if method == "normal_acoustic_only" else float(q_aa),
        "strength": float(strength),
        "E_bg": acc["bg"],
        "E_aa": acc["aa"],
        "E_tan": acc["tan"],
        "E_tan_pos": acc["tan_pos"],
        "E_tan_neg": acc["tan_neg"],
        "E_tan_abs": acc["tan_abs"],
        "E_total": acc["total"],
        "f_tan": acc["tan"] / acc["total"],
        "front_localization_signed": loc_signed,
        "front_localization_abs": loc_abs,
        "min_pi_tan": min_pi_tan,
        "max_pi_tan": max_pi_tan,
        "max_neg_faces_stage": max_neg_faces_stage,
        "neg_face_event_fraction": total_neg_face_events / max(total_face_events, 1),
        "shock_width": float(np.nanmean(fronts["width"])),
        "front_rms": float(np.sqrt(np.nanmean(fronts["front_displacement"] ** 2))),
        "front_high_k": float(spec["high_k_energy"]),
        "transverse_high_k": float(v_spec["high_k_energy"]),
        "rho_min": float(np.min(prim[..., 0])),
        "p_min": float(np.min(prim[..., 3])),
        "wall_s": time.perf_counter() - t0,
    }
    if cell_map is not None:
        res["cell_map"] = cell_map
        res["final_state"] = state
    return res


def calibrate_case8_method(
    method: str,
    target_key: str,
    target_val: float,
    s_init: float,
    *,
    tol_rel: float = 0.005,
    max_iter: int = 6,
) -> dict[str, object]:
    """Calibrate ``strength`` on Case 8 by secant iteration to match target_val."""
    if method == "normal_acoustic_only":
        # Match E_total strictly via q_aa
        s0 = s_init
        r0 = run_case8_method(method, s0)
        if abs(r0[target_key] - target_val) / abs(target_val) <= tol_rel:
            return r0
        s1 = s0 * 0.985 if r0[target_key] > target_val else s0 * 1.015
        r1 = run_case8_method(method, s1)
        hist = [(s0, r0), (s1, r1)]
        for _ in range(max_iter):
            best_s, best_r = min(hist, key=lambda x: abs(x[1][target_key] - target_val))
            if abs(best_r[target_key] - target_val) / abs(target_val) <= tol_rel:
                return best_r
            (sa, ra), (sb, rb) = hist[-2], hist[-1]
            denom = rb[target_key] - ra[target_key]
            if abs(denom) < 1.0e-15:
                break
            s_new = max(0.5, sb + (target_val - rb[target_key]) * (sb - sa) / denom)
            r_new = run_case8_method(method, s_new)
            hist.append((s_new, r_new))
        return min(hist, key=lambda x: abs(x[1][target_key] - target_val))[1]

    # Tangential methods: first probe s_init, then proportional + secant refinement.
    r0 = run_case8_method(method, s_init)
    val0 = float(r0[target_key])
    if abs(val0 - target_val) / abs(target_val) <= tol_rel:
        return run_case8_method(method, s_init, save_cell_map=True)

    # Initial proportional scaling
    if abs(val0) < 1.0e-14:
        s1 = s_init * 2.0
    else:
        ratio = max(0.05, min(20.0, target_val / abs(val0)))
        s1 = s_init * ratio
    r1 = run_case8_method(method, s1)
    hist = [(s_init, r0), (s1, r1)]
    for _ in range(max_iter):
        best_s, best_r = min(hist, key=lambda x: abs(float(x[1][target_key]) - target_val))
        if abs(float(best_r[target_key]) - target_val) / abs(target_val) <= tol_rel:
            return run_case8_method(method, best_s, save_cell_map=True)
        (sa, ra), (sb, rb) = hist[-2], hist[-1]
        va, vb = float(ra[target_key]), float(rb[target_key])
        if abs(vb - va) < 1.0e-15:
            break
        s_new = sb + (target_val - vb) * (sb - sa) / (vb - va)
        if s_new <= 0.0:
            s_new = 0.5 * min(sa, sb)
        r_new = run_case8_method(method, s_new)
        hist.append((s_new, r_new))
    best_s, _ = min(hist, key=lambda x: abs(float(x[1][target_key]) - target_val))
    return run_case8_method(method, best_s, save_cell_map=True)


# ---------------------------------------------------------------------------
# Part B: Smooth periodic isentropic vortex zero-recalibration leakage audit
# ---------------------------------------------------------------------------

def run_vortex_leakage(method: str, strength: float, *, n: int = 64, cfl_scale: float = 2.0) -> dict[str, object]:
    """Run smooth periodic isentropic vortex (64x64, T=10) with Case-8 calibrated parameters."""
    t0 = time.perf_counter()
    gas = IdealGas(gamma=1.4)
    mesh, initial = vortex_case.initial_state(n=n, gas=gas)
    proto = vortex_case.locked_protocol(n=n, gas=gas)
    boundaries = BoundarySet.periodic()
    # Use CFL=0.2 (cfl_scale=2.0 vs frozen 0.1) so 1724 steps finish in ~12s per method while exact T=10.
    steps = int(math.ceil(proto["steps"] / cfl_scale))
    dt = float(vortex_case.FINAL_TIME) / steps
    nx_arr = np.array([1.0, 0.0])
    ny_arr = np.array([0.0, 1.0])

    state = initial.copy()
    acc = {"bg": 0.0, "aa": 0.0, "tan": 0.0, "tan_abs": 0.0, "tan_neg": 0.0, "total": 0.0}
    min_pi_tan = 0.0
    max_pi_tan = 0.0
    neg_events = 0
    tot_events = 0

    def _stage(u_st: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        nonlocal min_pi_tan, max_pi_tan, neg_events, tot_events
        ghost = with_ghost_cells(u_st, boundaries, gas)
        fx, xi = fused_interface_flux_and_entropy(
            ghost[1:-1, :-1], ghost[1:-1, 1:], nx_arr, gas, method=method, q_aa=Q_AA_REF, strength=strength
        )
        fy, yi = fused_interface_flux_and_entropy(
            ghost[:-1, 1:-1], ghost[1:, 1:-1], ny_arr, gas, method=method, q_aa=Q_AA_REF, strength=strength
        )
        rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

        x_tan = xi["pi_tan"][:, :-1]
        y_tan = yi["pi_tan"][:-1, :]
        dot_bg = float(mesh.dy * np.sum(xi["pi_bg"][:, :-1]) + mesh.dx * np.sum(yi["pi_bg"][:-1, :]))
        dot_aa = float(mesh.dy * np.sum(xi["pi_aa"][:, :-1]) + mesh.dx * np.sum(yi["pi_aa"][:-1, :]))
        dot_tan = float(mesh.dy * np.sum(x_tan) + mesh.dx * np.sum(y_tan))
        dot_tan_abs = float(mesh.dy * np.sum(np.abs(x_tan)) + mesh.dx * np.sum(np.abs(y_tan)))
        dot_tan_neg = float(
            mesh.dy * np.sum(np.minimum(x_tan, 0.0)) + mesh.dx * np.sum(np.minimum(y_tan, 0.0))
        )
        dot_tot = float(mesh.dy * np.sum(xi["pi_total"][:, :-1]) + mesh.dx * np.sum(yi["pi_total"][:-1, :]))
        min_pi_tan = min(min_pi_tan, float(np.min(x_tan)), float(np.min(y_tan)))
        max_pi_tan = max(max_pi_tan, float(np.max(x_tan)), float(np.max(y_tan)))
        neg_events += int(np.count_nonzero(xi["neg_mask"][:, :-1]) + np.count_nonzero(yi["neg_mask"][:-1, :]))
        tot_events += int(x_tan.size + y_tan.size)
        return rhs, {
            "bg": dot_bg,
            "aa": dot_aa,
            "tan": dot_tan,
            "tan_abs": dot_tan_abs,
            "tan_neg": dot_tan_neg,
            "total": dot_tot,
        }

    for _ in range(steps):
        k0, r0 = _stage(state)
        s1 = state + dt * k0
        assert_physical(s1, gas)
        k1, r1 = _stage(s1)
        s2 = 0.75 * state + 0.25 * (s1 + dt * k1)
        assert_physical(s2, gas)
        k2, r2 = _stage(s2)
        state = state / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)
        assert_physical(state, gas)
        for key in acc:
            acc[key] += dt * (WEIGHTS[0] * r0[key] + WEIGHTS[1] * r1[key] + WEIGHTS[2] * r2[key])

    prim = conservative_to_primitive(state, gas)
    exact = vortex_case.exact_fields(mesh, vortex_case.FINAL_TIME, gas)["primitive"]
    l1_rho = float(np.mean(np.abs(prim[..., 0] - exact[..., 0])))
    l2_vel = float(np.sqrt(np.mean(np.sum((prim[..., 1:3] - exact[..., 1:3]) ** 2, axis=-1))))
    return {
        "method": method,
        "strength": float(strength),
        "mesh": f"{n}x{n}",
        "steps": steps,
        "E_bg": acc["bg"],
        "E_aa": acc["aa"],
        "E_tan": acc["tan"],
        "E_tan_abs": acc["tan_abs"],
        "E_tan_neg": acc["tan_neg"],
        "E_total": acc["total"],
        "f_tan_vortex": acc["tan"] / acc["total"],
        "min_pi_tan": min_pi_tan,
        "max_pi_tan": max_pi_tan,
        "neg_face_fraction": neg_events / max(tot_events, 1),
        "L1_density": l1_rho,
        "L2_velocity": l2_vel,
        "wall_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Part C: Mach-scaling thermodynamic vs mechanical weight & sign audit
# ---------------------------------------------------------------------------

def run_mach_scaling_audit() -> list[dict[str, float]]:
    """Evaluate exact 1D RH normal-shock interface weights & Pi_tan signs for M in [2, 20]."""
    gas = IdealGas(gamma=1.4)
    g = gas.gamma
    rows: list[dict[str, float]] = []
    normal = np.array([1.0, 0.0])
    for mach in (2.0, 3.0, 6.0, 10.0, 15.0, 20.0):
        rho1, p1 = 1.0, 1.0
        a1 = math.sqrt(g * p1 / rho1)
        u1 = mach * a1
        # Exact Rankine-Hugoniot downstream state
        rho2 = rho1 * ((g + 1.0) * mach * mach) / (2.0 + (g - 1.0) * mach * mach)
        p2 = p1 * (1.0 + 2.0 * g / (g + 1.0) * (mach * mach - 1.0))
        u2 = u1 * rho1 / rho2
        # Add small oblique transverse shear perturbation v1 = 0.05*a1, v2 = -0.05*a1
        # and also test same-sign non-zero v1=0.5*a1, v2=0.45*a1 where Delta(rho*v) opposes Delta(v)!
        ul = primitive_to_conservative(np.array([rho1, u1, 0.5 * a1, p1]), gas)
        ur = primitive_to_conservative(np.array([rho2, u2, 0.45 * a1, p2]), gas)

        rho_bar = 0.5 * (rho1 + rho2)
        p_bar = 0.5 * (p1 + p2)
        a_bar = math.sqrt(g * p_bar / rho_bar)
        beta_l = 0.5 * rho1 / p1
        beta_r = 0.5 * rho2 / p2
        beta_bar = 0.5 * (beta_l + beta_r)
        w_thermo = 2.0 * beta_bar * p_bar * a_bar
        w_mech = rho_bar * a_bar

        row: dict[str, float] = {
            "mach": mach,
            "rho_ratio": rho2 / rho1,
            "p_ratio": p2 / p1,
            "beta_ratio": beta_l / beta_r,
            "thermo_weight_2bp_a": w_thermo,
            "mech_weight_rho_a": w_mech,
            "thermo_to_mech_ratio": w_thermo / w_mech,
        }
        for m_name in ("acoustic_es", "classical_tav_ns_pressure", "classical_tav_cons", "classical_tav_mom_only"):
            _, info = tangential_baseline_flux_with_entropy(
                ul, ur, normal, gas, method=m_name, q_aa=Q_AA_REF, strength=0.396
            )
            row[f"pi_tan_{m_name}"] = float(info["pi_tan"])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Part D: M6 Gouasmi (2022) a posteriori eigenfamily breakdown on Case 8
# ---------------------------------------------------------------------------

def run_m6_gouasmi_case8(scheme: str) -> dict[str, object]:
    """Run monolithic ES scheme on Case 8 and record Gouasmi-style a posteriori modal shares."""
    t0 = time.perf_counter()
    setup = case8_case.initial_setup()
    proto = case8_case.locked_protocol()
    mesh = setup.mesh
    gas = setup.gas
    boundaries = setup.boundaries
    dt = float(proto["dt"])
    steps = int(proto["steps"])
    x_mask, y_mask = _case8_front_masks(setup)
    nx_arr = np.array([1.0, 0.0])
    ny_arr = np.array([0.0, 1.0])
    flux_fn = chandrashekar_ec_ev_llf_flux if scheme == "kep_es_rus" else chandrashekar_es_roe_flux

    state = np.array(setup.state, copy=True)
    keys = ("acoustic_minus", "contact", "shear", "acoustic_plus", "acoustic", "total")
    acc = {k: 0.0 for k in keys}
    acc["front_shear"] = 0.0

    def _stage(u_st: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        ghost = with_ghost_cells(u_st, boundaries, gas)
        xl, xr = ghost[1:-1, :-1], ghost[1:-1, 1:]
        yl, yr = ghost[:-1, 1:-1], ghost[1:, 1:-1]
        fx = flux_fn(xl, xr, nx_arr, gas)
        fy = flux_fn(yl, yr, ny_arr, gas)
        rhs = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:, :] - fy[:-1, :]) / mesh.dy

        bx = gouasmi_posteriori_modal_breakdown(xl, xr, nx_arr, gas, scheme=scheme)
        by = gouasmi_posteriori_modal_breakdown(yl[:-1, :], yr[:-1, :], ny_arr, gas, scheme=scheme)
        rates = {
            k: float(mesh.dy * np.sum(bx[f"pi_{k}"]) + mesh.dx * np.sum(by[f"pi_{k}"]))
            for k in keys
        }
        rates["front_shear"] = float(
            mesh.dy * np.sum(bx["pi_shear"][x_mask]) + mesh.dx * np.sum(by["pi_shear"][y_mask])
        )
        return rhs, rates

    for _ in range(steps):
        k0, r0 = _stage(state)
        s1 = state + dt * k0
        assert_physical(s1, gas)
        k1, r1 = _stage(s1)
        s2 = 0.75 * state + 0.25 * (s1 + dt * k1)
        assert_physical(s2, gas)
        k2, r2 = _stage(s2)
        state = state / 3.0 + (2.0 / 3.0) * (s2 + dt * k2)
        assert_physical(state, gas)
        for k in acc:
            acc[k] += dt * (WEIGHTS[0] * r0[k] + WEIGHTS[1] * r1[k] + WEIGHTS[2] * r2[k])

    prim = conservative_to_primitive(state, gas)
    fronts = local_front_widths(prim[..., 3], setup)
    spec = spectral_content(fronts["front_displacement"], setup.y, mode=case8_case.MODE)
    x_c = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    win = np.abs(x_c[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    v_prof = np.array([
        float(np.mean(prim[j, win[j], 2])) if np.any(win[j]) else 0.0 for j in range(mesh.ny)
    ])
    v_spec = spectral_content(v_prof, setup.y, mode=case8_case.MODE)
    return {
        "scheme": scheme,
        "E_acoustic_minus": acc["acoustic_minus"],
        "E_contact": acc["contact"],
        "E_shear": acc["shear"],
        "E_acoustic_plus": acc["acoustic_plus"],
        "E_acoustic": acc["acoustic"],
        "E_total": acc["total"],
        "share_acoustic": acc["acoustic"] / acc["total"],
        "share_contact": acc["contact"] / acc["total"],
        "share_shear": acc["shear"] / acc["total"],
        "shear_front_localization": acc["front_shear"] / max(acc["shear"], 1.0e-30),
        "shock_width": float(np.nanmean(fronts["width"])),
        "front_rms": float(np.sqrt(np.nanmean(fronts["front_displacement"] ** 2))),
        "front_high_k": float(spec["high_k_energy"]),
        "transverse_high_k": float(v_spec["high_k_energy"]),
        "rho_min": float(np.min(prim[..., 0])),
        "p_min": float(np.min(prim[..., 3])),
        "wall_s": time.perf_counter() - t0,
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _strip_arrays(d: dict[str, object]) -> dict[str, object]:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def main() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    verify_fused_equivalence()

    # 1. Part C: Instant Mach-scaling thermodynamic vs mechanical audit
    mach_rows = run_mach_scaling_audit()
    _write_csv(OUT_DIR / "partC_mach_scaling_audit.csv", mach_rows)
    print("[WP2 Part C] Mach-scaling audit saved.", flush=True)

    # 2. Compute exact reference M1 (Regime I: q_at=0.396, Regime II: q_at=1.188) and B_u + M6 in parallel
    print("[WP2] Running references (B_u, M1-I, M1-II, M6 KEP-ES & ES-Roe)...", flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        f_bu = pool.submit(run_case8_method, "normal_acoustic_only", Q_AA_REF, save_cell_map=True)
        f_m1_i = pool.submit(run_case8_method, "acoustic_es", Q_AT_REF, save_cell_map=True)
        f_m1_ii = pool.submit(run_case8_method, "acoustic_es", Q_AT_HIGH, save_cell_map=True)
        f_m6_rus = pool.submit(run_m6_gouasmi_case8, "kep_es_rus")
        f_m6_roe = pool.submit(run_m6_gouasmi_case8, "es_roe")
        res_bu = f_bu.result()
        res_m1_i = f_m1_i.result()
        res_m1_ii = f_m1_ii.result()
        res_m6_rus = f_m6_rus.result()
        res_m6_roe = f_m6_roe.result()

    e_tan_star_i = float(res_m1_i["E_tan"])
    e_tot_star_i = float(res_m1_i["E_total"])
    e_tan_star_ii = float(res_m1_ii["E_tan"])
    e_tot_star_ii = float(res_m1_ii["E_total"])
    print(
        f"[WP2 Ref] B_u: E_tot={res_bu['E_total']:.6f}  "
        f"M1-I: E_tot={e_tot_star_i:.6f}, E_tan={e_tan_star_i:.6e}  "
        f"M1-II: E_tot={e_tot_star_ii:.6f}, E_tan={e_tan_star_ii:.6e}",
        flush=True,
    )

    _write_csv(OUT_DIR / "partD_m6_gouasmi_case8.csv", [res_m6_rus, res_m6_roe])
    print(
        f"[WP2 Part D] KEP-ES(Rus) E_tot={res_m6_rus['E_total']:.4f} shear={res_m6_rus['share_shear']*100:.2f}% | "
        f"ES-Roe E_tot={res_m6_roe['E_total']:.4f} shear={res_m6_roe['share_shear']*100:.2f}%",
        flush=True,
    )

    # 3. Part A1 (Regime I): Calibrate M2a, M2b, M3, M4a, M4b, M4b', M5 in parallel
    # Initial guesses informed by frozen gate_ablation and Mach-6 thermo/mech ratio (~3.84)
    cal_jobs_i = [
        ("pressure_es", "E_tan", e_tan_star_i, 0.25),
        ("compression_pressure_es", "E_tan", e_tan_star_i, 0.14),
        ("ungated_es", "E_tan", e_tan_star_i, 0.16),
        ("classical_tav_cons", "E_tan_abs", e_tan_star_i, 0.25),
        ("classical_tav_ns_pressure", "E_tan", e_tan_star_i, 1.00),
        ("classical_tav_ns_ungated", "E_tan", e_tan_star_i, 0.65),
        ("normal_acoustic_only", "E_total", e_tot_star_i, 3.92),
    ]
    print("[WP2 Part A1] Calibrating 7 comparison methods for Regime I (parallel)...", flush=True)
    reg1_results: dict[str, dict[str, object]] = {"B_u": res_bu, "acoustic_es": res_m1_i}
    with ProcessPoolExecutor(max_workers=7) as pool:
        futs = {
            pool.submit(
                calibrate_case8_method, m, tkey, tval, s0, tol_rel=(0.0002 if m == "normal_acoustic_only" else 0.005)
            ): m
            for (m, tkey, tval, s0) in cal_jobs_i
        }
        for fut in as_completed(futs):
            m = futs[fut]
            r = fut.result()
            reg1_results[m] = r
            print(
                f"  [Reg I] {m:26s} strength={r['strength']:.5f} E_tot={r['E_total']:.6f} "
                f"E_tan={r['E_tan']:.5e} loc_abs={r['front_localization_abs']*100:.2f}% "
                f"neg_frac={r['neg_face_event_fraction']*100:.2f}% HF={r['front_high_k']:.3e}",
                flush=True,
            )

    # Also run M4c (momentum-only TAV) at the exact calibrated c_tav of M4b (Beccantini NS-TAV)
    # to isolate the entropy violation caused by omitting viscous work!
    c_m4b_i = float(reg1_results["classical_tav_ns_pressure"]["strength"])
    reg1_results["classical_tav_mom_only"] = run_case8_method(
        "classical_tav_mom_only", c_m4b_i, save_cell_map=True
    )
    r_m4c = reg1_results["classical_tav_mom_only"]
    print(
        f"  [Reg I] {'classical_tav_mom_only':26s} strength={r_m4c['strength']:.5f} E_tot={r_m4c['E_total']:.6f} "
        f"E_tan={r_m4c['E_tan']:.5e} min_pi={r_m4c['min_pi_tan']:.3e} "
        f"neg_frac={r_m4c['neg_face_event_fraction']*100:.2f}%",
        flush=True,
    )

    order_i = [
        "B_u",
        "acoustic_es",
        "pressure_es",
        "compression_pressure_es",
        "ungated_es",
        "classical_tav_ns_pressure",
        "classical_tav_ns_ungated",
        "classical_tav_cons",
        "classical_tav_mom_only",
        "normal_acoustic_only",
    ]
    rows_i = []
    cell_maps_i: dict[str, np.ndarray] = {}
    for key in order_i:
        r = reg1_results[key]
        row = _strip_arrays(r)
        row["label"] = key
        row["E_total_rel_diff_pct"] = 100.0 * (float(r["E_total"]) - e_tot_star_i) / e_tot_star_i
        row["E_tan_rel_diff_pct"] = 100.0 * (float(r["E_tan"]) - e_tan_star_i) / e_tan_star_i
        rows_i.append(row)
        if "cell_map" in r:
            cell_maps_i[f"pi_tan_{key}"] = np.asarray(r["cell_map"])
            cell_maps_i[f"rho_{key}"] = conservative_to_primitive(np.asarray(r["final_state"]), IdealGas())[..., 0]
    _write_csv(OUT_DIR / "partA1_regime1_case8_matched_budget.csv", rows_i)
    np.savez_compressed(OUT_DIR / "partA1_cell_maps.npz", **cell_maps_i)

    # 4. Part A2 (Regime II: 3x tangential budget) & Part B (Smooth vortex leakage) in parallel!
    cal_jobs_ii = [
        ("pressure_es", "E_tan", e_tan_star_ii, 3.0 * float(reg1_results["pressure_es"]["strength"])),
        ("compression_pressure_es", "E_tan", e_tan_star_ii, 3.0 * float(reg1_results["compression_pressure_es"]["strength"])),
        ("ungated_es", "E_tan", e_tan_star_ii, 3.0 * float(reg1_results["ungated_es"]["strength"])),
        ("classical_tav_ns_pressure", "E_tan", e_tan_star_ii, 3.0 * c_m4b_i),
        ("classical_tav_cons", "E_tan_abs", e_tan_star_ii, 3.0 * float(reg1_results["classical_tav_cons"]["strength"])),
        ("normal_acoustic_only", "E_total", e_tot_star_ii, 3.85),
    ]
    print("[WP2 Part A2] Calibrating Regime II (3x tangential budget)...", flush=True)
    reg2_results: dict[str, dict[str, object]] = {"acoustic_es": res_m1_ii}
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(
                calibrate_case8_method, m, tkey, tval, s0, tol_rel=(0.0003 if m == "normal_acoustic_only" else 0.005)
            ): m
            for (m, tkey, tval, s0) in cal_jobs_ii
        }
        for fut in as_completed(futs):
            m = futs[fut]
            r = fut.result()
            reg2_results[m] = r
            print(
                f"  [Reg II] {m:26s} strength={r['strength']:.5f} E_tot={r['E_total']:.6f} "
                f"E_tan={r['E_tan']:.5e} loc_abs={r['front_localization_abs']*100:.2f}% HF={r['front_high_k']:.3e}",
                flush=True,
            )

    order_ii = [
        "acoustic_es",
        "pressure_es",
        "compression_pressure_es",
        "ungated_es",
        "classical_tav_ns_pressure",
        "classical_tav_cons",
        "normal_acoustic_only",
    ]
    rows_ii = []
    for key in order_ii:
        r = reg2_results[key]
        row = _strip_arrays(r)
        row["label"] = key
        row["E_total_rel_diff_pct"] = 100.0 * (float(r["E_total"]) - e_tot_star_ii) / e_tot_star_ii
        row["E_tan_rel_diff_pct"] = 100.0 * (float(r["E_tan"]) - e_tan_star_ii) / e_tan_star_ii
        rows_ii.append(row)
    _write_csv(OUT_DIR / "partA2_regime2_case8_3x_budget.csv", rows_ii)

    # 5. Part B: Smooth periodic isentropic vortex zero-recalibration leakage audit
    vortex_jobs = [
        ("B_u", "normal_acoustic_only", Q_AA_REF),
        ("acoustic_es", "acoustic_es", float(reg1_results["acoustic_es"]["strength"])),
        ("pressure_es", "pressure_es", float(reg1_results["pressure_es"]["strength"])),
        ("compression_pressure_es", "compression_pressure_es", float(reg1_results["compression_pressure_es"]["strength"])),
        ("ungated_es", "ungated_es", float(reg1_results["ungated_es"]["strength"])),
        ("classical_tav_ns_pressure", "classical_tav_ns_pressure", float(reg1_results["classical_tav_ns_pressure"]["strength"])),
        ("classical_tav_ns_ungated", "classical_tav_ns_ungated", float(reg1_results["classical_tav_ns_ungated"]["strength"])),
        ("classical_tav_cons", "classical_tav_cons", float(reg1_results["classical_tav_cons"]["strength"])),
        ("classical_tav_mom_only", "classical_tav_mom_only", float(reg1_results["classical_tav_mom_only"]["strength"])),
    ]
    print("[WP2 Part B] Running zero-recalibration smooth vortex leakage audit (64x64, T=10)...", flush=True)
    vortex_map: dict[str, dict[str, object]] = {}
    with ProcessPoolExecutor(max_workers=9) as pool:
        futs = {
            pool.submit(run_vortex_leakage, m, s_val): lbl
            for (lbl, m, s_val) in vortex_jobs
        }
        for fut in as_completed(futs):
            lbl = futs[fut]
            r = fut.result()
            r["label"] = lbl
            vortex_map[lbl] = r
            print(
                f"  [Vortex] {lbl:26s} E_tan={r['E_tan']:.4e} E_tan_abs={r['E_tan_abs']:.4e} "
                f"E_tot={r['E_total']:.5f} L1={r['L1_density']:.5f} neg={r['neg_face_fraction']*100:.2f}%",
                flush=True,
            )

    ref_v_tan = float(vortex_map["acoustic_es"]["E_tan_abs"])
    vortex_rows = []
    for lbl, _, _ in vortex_jobs:
        r = vortex_map[lbl]
        r["leakage_ratio_vs_acoustic"] = float(r["E_tan_abs"]) / max(ref_v_tan, 1.0e-30)
        vortex_rows.append(r)
    _write_csv(OUT_DIR / "partB_vortex_leakage_audit.csv", vortex_rows)

    summary = {
        "total_wall_s": time.perf_counter() - t_start,
        "regime1_target_E_total": e_tot_star_i,
        "regime1_target_E_tan": e_tan_star_i,
        "regime2_target_E_total": e_tot_star_ii,
        "regime2_target_E_tan": e_tan_star_ii,
        "regime1": rows_i,
        "regime2": rows_ii,
        "vortex_leakage": vortex_rows,
        "mach_scaling": mach_rows,
        "m6_gouasmi": [res_m6_rus, res_m6_roe],
    }
    (OUT_DIR / "wp2_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"[WP2] COMPLETE in {summary['total_wall_s']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
