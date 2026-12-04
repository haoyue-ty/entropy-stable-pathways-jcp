"""WP3C: Refined Curved Cylinder Bow Shock (M=3, 6, 10) & Three-Zone Attribution.

Evaluates inviscid supersonic/hypersonic flow past a circular cylinder (R=0.5) on
stretched body-fitted O-grids:
  - Historical continuity bridge: 32 x 128 at M=3 (D_u)
  - Refined main suite: 64 x 256 at M=3, 6, 10
    (Roe_HH, HLLE, HLLEMCC, A_u, B_u, D_u, D_u_3x, M4b_Beccantini)
  - High-resolution verification: 96 x 384 at M=6, 10
    (Roe_HH, HLLEMCC, B_u, D_u, M4b_Beccantini)

Implements the exact complementary three-zone spatial decomposition of E_at:
  1. Omega_stag    : stagnation sub-band (|phi| <= 15 deg along bow front, u_t ~ 0)
  2. Omega_oblique : oblique bow-shock wing band (|phi| > 15 deg along tracked bow front)
     (Full bow-shock band: Omega_bow = Omega_stag U Omega_oblique)
  3. Omega_post    : post-shock / wake / off-front region (Omega \\ Omega_bow)
Resolving the historical Fig. 15 narrow-stagnation-window artifact (0.78%).
"""
from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_hlle_flux,
    nb_hllemcc_flux,
    nb_m4b_flux,
    nb_roe_hh_flux,
    nb_unified_flux,
    verify_numba_kernels,
)
from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.curvilinear_fv import curvilinear_initial_timestep
from solver.core.curvilinear_mesh import OGridMesh
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
)
from solver.diagnostics.cylinder import (
    bow_shock_front_diagnostics,
    centerline_bow_shock_metrics,
    upper_lower_symmetry_error,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"
SSPRK3_W = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)


def _is_physical(state: np.ndarray, gas: IdealGas) -> bool:
    if not np.all(np.isfinite(state)) or np.any(state[..., 0] <= 0.0):
        return False
    p = pressure(state, gas)
    return bool(np.all(np.isfinite(p)) and np.all(p > 0.0))


def _ogrid_face_geometry(mesh: OGridMesh) -> dict[str, np.ndarray]:
    """Precompute unit normals, lengths, and face centers (r, phi_from_stag) for OGridMesh."""
    # Inner wall radial faces: shape (ntheta, 2)
    v_in = mesh.radial_face_vectors_for_right[0]
    len_in = np.linalg.norm(v_in, axis=-1)
    n_in = v_in / len_in[..., None]
    c_in = 0.5 * (mesh.vertices[0, :-1] + mesh.vertices[0, 1:])

    # Interior radial faces: shape (nr-1, ntheta, 2)
    v_rad = mesh.radial_face_vectors_for_left[1:mesh.nr]
    len_rad = np.linalg.norm(v_rad, axis=-1)
    n_rad = v_rad / len_rad[..., None]
    c_rad = 0.5 * (mesh.vertices[1:mesh.nr, :-1] + mesh.vertices[1:mesh.nr, 1:])

    # Outer farfield radial faces: shape (ntheta, 2)
    v_out = mesh.radial_face_vectors_for_left[mesh.nr]
    len_out = np.linalg.norm(v_out, axis=-1)
    n_out = v_out / len_out[..., None]
    c_out = 0.5 * (mesh.vertices[mesh.nr, :-1] + mesh.vertices[mesh.nr, 1:])

    # Polar (theta) faces: shape (nr, ntheta, 2)
    v_th = mesh.theta_face_vectors_for_lower
    len_th = np.linalg.norm(v_th, axis=-1)
    n_th = v_th / len_th[..., None]
    c_th = 0.5 * (mesh.vertices[:-1, :-1] + mesh.vertices[1:, :-1])

    def _r_phi(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.hypot(xy[..., 0], xy[..., 1])
        theta = np.arctan2(xy[..., 1], xy[..., 0])
        # Angle from upstream stagnation axis (theta = pi), wrapped to (-pi, pi]
        phi = np.angle(np.exp(1j * (theta - np.pi)))
        return r, phi

    r_in, phi_in = _r_phi(c_in)
    r_rad, phi_rad = _r_phi(c_rad)
    r_out, phi_out = _r_phi(c_out)
    r_th, phi_th = _r_phi(c_th)

    return {
        "v_in": v_in, "len_in": len_in, "n_in": n_in, "r_in": r_in, "phi_in": phi_in,
        "v_rad": v_rad, "len_rad": len_rad, "n_rad": n_rad, "r_rad": r_rad, "phi_rad": phi_rad,
        "v_out": v_out, "len_out": len_out, "n_out": n_out, "r_out": r_out, "phi_out": phi_out,
        "v_th": v_th, "len_th": len_th, "n_th": n_th, "r_th": r_th, "phi_th": phi_th,
    }


def _track_full_bow_shock(
    state: np.ndarray,
    mesh: OGridMesh,
    gas: IdealGas,
    far_p: float = 1.0,
) -> dict[str, np.ndarray]:
    """Track the complete curved bow-shock locus r_s(theta) and local width along all rays."""
    p = pressure(state, gas)
    r_cells = np.hypot(mesh.cell_centers[..., 0], mesh.cell_centers[..., 1])  # (nr, ntheta)
    r_1d = r_cells[:, 0]
    dr_1d = np.gradient(r_1d)
    theta_cells = np.arctan2(mesh.cell_centers[0, :, 1], mesh.cell_centers[0, :, 0])
    phi_cells = np.angle(np.exp(1j * (theta_cells - np.pi)))  # 0 at upstream stagnation

    r_s = np.full(mesh.ntheta, np.nan, dtype=np.float64)
    w_s = np.full(mesh.ntheta, np.nan, dtype=np.float64)
    has_shock = np.zeros(mesh.ntheta, dtype=bool)

    for k in range(mesh.ntheta):
        pk = p[:, k]
        # Only look for bow shock in rays where pressure rises cleanly above freestream
        # March inward from outer boundary to locate the outermost compressive bow front
        # Normalized radial pressure gradient: (p[i] - p[i+1]) / (p[i] + p[i+1]) > 0
        dp_norm = (pk[:-1] - pk[1:]) / (pk[:-1] + pk[1:] + 1.0e-14)
        # Find outermost cell where p exceeds 1.15 * far_p
        above = np.flatnonzero(pk > 1.15 * far_p)
        if above.size == 0:
            continue
        i_outer = int(above[-1])
        # Exclude rays where the bow shock has already exited the outer boundary (i_outer >= nr - 2)
        # Still track up to nr - 2 so full domain bow shock is captured!
        lo = max(0, i_outer - 10)
        hi = min(mesh.nr - 2, i_outer + 2)
        if hi < lo:
            continue
        seg = dp_norm[lo : hi + 1]
        i_peak = lo + int(np.argmax(seg))
        if dp_norm[i_peak] < 0.04:
            continue

        # Local post-shock pressure peak just inside the front
        i_post = max(0, i_peak - 3)
        p_post_loc = float(np.max(pk[i_post : i_peak + 1]))
        jump_loc = p_post_loc - far_p
        if jump_loc <= 0.15 * far_p:
            continue

        # Interpolate 50% crossing near i_peak
        p_mid = far_p + 0.5 * jump_loc
        # Search small window around i_peak for 50% crossing
        w_lo = max(0, i_peak - 4)
        w_hi = min(mesh.nr - 2, i_peak + 4)
        p_seg = pk[w_lo : w_hi + 2]
        cross = np.flatnonzero((p_seg[:-1] - p_mid) * (p_seg[1:] - p_mid) <= 0.0)
        if cross.size > 0:
            ic = w_lo + int(cross[-1])
            denom = pk[ic + 1] - pk[ic]
            r50 = r_1d[ic] + (p_mid - pk[ic]) * (r_1d[ic + 1] - r_1d[ic]) / denom if denom != 0 else r_1d[ic]
        else:
            r50 = 0.5 * (r_1d[i_peak] + r_1d[i_peak + 1])

        # Local 10-90 width estimate around the bow front
        p90 = far_p + 0.9 * jump_loc
        p10 = far_p + 0.1 * jump_loc
        r90 = r_1d[max(0, i_peak - 2)]
        r10 = r_1d[min(mesh.nr - 1, i_peak + 2)]
        c90 = np.flatnonzero((pk[w_lo : i_peak + 2] - p90)[:-1] * (pk[w_lo : i_peak + 2] - p90)[1:] <= 0.0)
        if c90.size > 0:
            ic = w_lo + int(c90[-1])
            d = pk[ic + 1] - pk[ic]
            r90 = r_1d[ic] + (p90 - pk[ic]) * (r_1d[ic + 1] - r_1d[ic]) / d if d != 0 else r_1d[ic]
        c10 = np.flatnonzero((pk[i_peak : w_hi + 2] - p10)[:-1] * (pk[i_peak : w_hi + 2] - p10)[1:] <= 0.0)
        if c10.size > 0:
            ic = i_peak + int(c10[0])
            d = pk[ic + 1] - pk[ic]
            r10 = r_1d[ic] + (p10 - pk[ic]) * (r_1d[ic + 1] - r_1d[ic]) / d if d != 0 else r_1d[ic]

        loc_width = max(abs(r10 - r90), 1.0e-6)
        # Band half-width adapts to local stretched mesh spacing & oblique shock projection
        dr_loc = float(dr_1d[i_peak])
        band_hw = max(3.5 * dr_loc, 1.8 * loc_width)

        r_s[k] = float(r50)
        w_s[k] = float(band_hw)
        has_shock[k] = True

    return {"phi": phi_cells, "r_s": r_s, "w_s": w_s, "has_shock": has_shock}


def _three_zone_face_masks(
    geom: dict[str, np.ndarray],
    bow: dict[str, np.ndarray],
    stag_half_angle_deg: float = 15.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Classify every radial and polar face into strictly disjoint (stag, oblique, post)."""
    stag_rad = np.deg2rad(stag_half_angle_deg)
    r_s = bow["r_s"]         # (ntheta,)
    w_s = bow["w_s"]         # (ntheta,)
    has_s = bow["has_shock"] # (ntheta,)

    # For polar faces at index k (between k-1 and k), average adjacent ray bow curves
    r_s_th = 0.5 * (r_s + np.roll(r_s, 1))
    w_s_th = 0.5 * (w_s + np.roll(w_s, 1))
    has_th = has_s & np.roll(has_s, 1)

    def _classify(r_arr: np.ndarray, phi_arr: np.ndarray, rs_row: np.ndarray, ws_row: np.ndarray, has_row: np.ndarray):
        in_bow = has_row & (np.abs(r_arr - np.nan_to_num(rs_row, nan=-1e9)) <= np.nan_to_num(ws_row, nan=0.0))
        stag = in_bow & (np.abs(phi_arr) <= stag_rad)
        oblique = in_bow & (~stag)
        post = ~in_bow
        return {"stag": stag, "oblique": oblique, "post": post}

    return {
        "in": _classify(geom["r_in"], geom["phi_in"], r_s, w_s, has_s),
        "rad": _classify(geom["r_rad"], geom["phi_rad"], r_s[None, :], w_s[None, :], has_s[None, :]),
        "out": _classify(geom["r_out"], geom["phi_out"], r_s, w_s, has_s),
        "th": _classify(geom["r_th"], geom["phi_th"], r_s_th[None, :], w_s_th[None, :], has_th[None, :]),
    }


def _nose_smoothness_rms(state: np.ndarray, mesh: OGridMesh, gas: IdealGas, bow: dict[str, np.ndarray]) -> float:
    """Measure bow-front ripple RMS over +/-45 deg nose sector (in local radial cells)."""
    phi = bow["phi"]
    r_s = bow["r_s"]
    mask = bow["has_shock"] & (np.abs(phi) <= np.deg2rad(45.0))
    if np.count_nonzero(mask) < 8:
        return float("nan")
    order = np.argsort(phi[mask])
    ph = phi[mask][order]
    rs = r_s[mask][order]
    # Smooth even-symmetry 4th-degree polynomial fit in phi
    coeff = np.polyfit(ph, rs, 4)
    res = rs - np.polyval(coeff, ph)
    hp = res[1:-1] - 0.5 * (res[:-2] + res[2:])
    r_1d = np.hypot(mesh.cell_centers[:, 0, 0], mesh.cell_centers[:, 0, 1])
    dr_1d = np.gradient(r_1d)
    idx = np.clip(np.searchsorted(r_1d, rs[1:-1]), 0, mesh.nr - 1)
    dr_loc = dr_1d[idx]
    return float(np.sqrt(np.mean((hp / dr_loc) ** 2)))


def _run_cylinder_case(job: dict[str, object]) -> dict[str, object]:
    nr = int(job["nr"])
    ntheta = int(job["ntheta"])
    mach = float(job["mach"])
    label = str(job["label"])
    kind = str(job["kind"])
    q_aa = float(job["q_aa"])
    q_at = float(job["q_at"])
    cfl = float(job["cfl"])
    save_field = bool(job.get("save_field", False))

    gas = IdealGas(1.4)
    mesh = OGridMesh(nr=nr, ntheta=ntheta)
    geom = _ogrid_face_geometry(mesh)
    farfield = np.array([1.0, mach * np.sqrt(gas.gamma), 0.0, 1.0], dtype=np.float64)
    u_far = primitive_to_conservative(farfield, gas)
    u_outer_row = np.broadcast_to(u_far, (ntheta, 4)).copy()
    state = np.broadcast_to(u_far, (nr, ntheta, 4)).copy()

    # Keep identical convective travel distance U_inf * T / D = 7.10 across M=3, 6, 10
    final_time = 2.0 * (3.0 / mach)
    has_channels = kind in ("unified", "m4b")
    areas = mesh.areas[..., None]

    def _eval_ogrid(st: np.ndarray, track_faces: bool = False):
        inner_ghost = reflect_slip_state(st[0], geom["v_in"], gas)
        if kind in ("roe", "hlle", "hllemcc"):
            fn = nb_roe_hh_flux if kind == "roe" else (nb_hlle_flux if kind == "hlle" else nb_hllemcc_flux)
            f_in = fn(st[0], inner_ghost, geom["n_in"], gas) * geom["len_in"][..., None]
            f_rad = fn(st[:-1], st[1:], geom["n_rad"], gas) * geom["len_rad"][..., None]
            f_out = fn(st[-1], u_outer_row, geom["n_out"], gas) * geom["len_out"][..., None]
            f_th = fn(st, np.roll(st, 1, axis=1), geom["n_th"], gas) * geom["len_th"][..., None]
            rhs = np.zeros_like(st)
            rhs[0] -= f_in / areas[0]
            rhs[:-1] -= f_rad / areas[:-1]
            rhs[1:] += f_rad / areas[1:]
            rhs[-1] -= f_out / areas[-1]
            rhs -= f_th / areas
            rhs += np.roll(f_th, -1, axis=1) / areas
            return rhs, None

        fn_ch = nb_unified_flux if kind == "unified" else nb_m4b_flux
        kw = {"q_aa": q_aa, "q_at": q_at} if kind == "unified" else {"q_aa": q_aa, "c_tav": q_at}
        f_in_raw, c_in = fn_ch(st[0], inner_ghost, geom["n_in"], gas, return_channels=True, **kw)
        f_rad_raw, c_rad = fn_ch(st[:-1], st[1:], geom["n_rad"], gas, return_channels=True, **kw)
        f_out_raw, c_out = fn_ch(st[-1], u_outer_row, geom["n_out"], gas, return_channels=True, **kw)
        f_th_raw, c_th = fn_ch(st, np.roll(st, 1, axis=1), geom["n_th"], gas, return_channels=True, **kw)

        f_in = f_in_raw * geom["len_in"][..., None]
        f_rad = f_rad_raw * geom["len_rad"][..., None]
        f_out = f_out_raw * geom["len_out"][..., None]
        f_th = f_th_raw * geom["len_th"][..., None]

        rhs = np.zeros_like(st)
        rhs[0] -= f_in / areas[0]
        rhs[:-1] -= f_rad / areas[:-1]
        rhs[1:] += f_rad / areas[1:]
        rhs[-1] -= f_out / areas[-1]
        rhs -= f_th / areas
        rhs += np.roll(f_th, -1, axis=1) / areas

        # Exact facewise weighted channel rates (sum over all unique faces!)
        w_in_at = geom["len_in"] * c_in["pi_at"]
        w_rad_at = geom["len_rad"] * c_rad["pi_at"]
        w_out_at = geom["len_out"] * c_out["pi_at"]
        w_th_at = geom["len_th"] * c_th["pi_at"]

        dot_bg = float(
            np.sum(geom["len_in"] * c_in["pi_bg"])
            + np.sum(geom["len_rad"] * c_rad["pi_bg"])
            + np.sum(geom["len_out"] * c_out["pi_bg"])
            + np.sum(geom["len_th"] * c_th["pi_bg"])
        )
        dot_aa = float(
            np.sum(geom["len_in"] * c_in["pi_aa"])
            + np.sum(geom["len_rad"] * c_rad["pi_aa"])
            + np.sum(geom["len_out"] * c_out["pi_aa"])
            + np.sum(geom["len_th"] * c_th["pi_aa"])
        )
        dot_at_rad_tot = float(np.sum(w_in_at) + np.sum(w_rad_at) + np.sum(w_out_at))
        dot_at_th_tot = float(np.sum(w_th_at))
        dot_at = dot_at_rad_tot + dot_at_th_tot
        m_max_s = max(float(c_in["m_max"]), float(c_rad["m_max"]), float(c_out["m_max"]), float(c_th["m_max"]))

        info: dict[str, object] = {
            "bg": dot_bg, "aa": dot_aa, "at": dot_at,
            "at_rad": dot_at_rad_tot, "at_th": dot_at_th_tot, "m_max": m_max_s,
        }
        if track_faces:
            info["w_in_at"] = w_in_at
            info["w_rad_at"] = w_rad_at
            info["w_out_at"] = w_out_at
            info["w_th_at"] = w_th_at
            info["w_rad_aa"] = geom["len_rad"] * c_rad["pi_aa"]
            info["w_th_aa"] = geom["len_th"] * c_th["pi_aa"]
            info["w_in_aa"] = geom["len_in"] * c_in["pi_aa"]
            info["w_out_aa"] = geom["len_out"] * c_out["pi_aa"]
        return rhs, info

    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    rejected = 0
    dt_try = None
    status = "COMPLETED"
    err_msg = ""

    e_bg = e_aa = e_at = e_at_rad = e_at_th = m_max = 0.0
    # Cumulative trajectory facewise E_at arrays (exact stage-weighted SSP-RK3 integral!)
    cum_in_at = np.zeros(ntheta, dtype=np.float64)
    cum_rad_at = np.zeros((nr - 1, ntheta), dtype=np.float64)
    cum_out_at = np.zeros(ntheta, dtype=np.float64)
    cum_th_at = np.zeros((nr, ntheta), dtype=np.float64)

    max_steps = 40000
    while t < final_time - 1.0e-12 and steps < max_steps:
        dt_cap = min(curvilinear_initial_timestep(state, mesh, gas, cfl), final_time - t)
        dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
        accepted = False
        for tr in range(20):
            try:
                r0, d0 = _eval_ogrid(state, track_faces=has_channels)
                u1 = state + dt * r0
                if not _is_physical(u1, gas):
                    dt *= 0.5
                    continue
                r1, d1 = _eval_ogrid(u1, track_faces=has_channels)
                u2 = 0.75 * state + 0.25 * (u1 + dt * r1)
                if not _is_physical(u2, gas):
                    dt *= 0.5
                    continue
                r2, d2 = _eval_ogrid(u2, track_faces=has_channels)
                u3 = (state + 2.0 * (u2 + dt * r2)) / 3.0
                if not _is_physical(u3, gas):
                    dt *= 0.5
                    continue
                state = u3
                if has_channels and d0 is not None and d1 is not None and d2 is not None:
                    w0, w1, w2 = SSPRK3_W
                    e_bg += dt * (w0 * d0["bg"] + w1 * d1["bg"] + w2 * d2["bg"])
                    e_aa += dt * (w0 * d0["aa"] + w1 * d1["aa"] + w2 * d2["aa"])
                    e_at += dt * (w0 * d0["at"] + w1 * d1["at"] + w2 * d2["at"])
                    e_at_rad += dt * (w0 * d0["at_rad"] + w1 * d1["at_rad"] + w2 * d2["at_rad"])
                    e_at_th += dt * (w0 * d0["at_th"] + w1 * d1["at_th"] + w2 * d2["at_th"])
                    m_max = max(m_max, d0["m_max"], d1["m_max"], d2["m_max"])
                    cum_in_at += dt * (w0 * d0["w_in_at"] + w1 * d1["w_in_at"] + w2 * d2["w_in_at"])
                    cum_rad_at += dt * (w0 * d0["w_rad_at"] + w1 * d1["w_rad_at"] + w2 * d2["w_rad_at"])
                    cum_out_at += dt * (w0 * d0["w_out_at"] + w1 * d1["w_out_at"] + w2 * d2["w_out_at"])
                    cum_th_at += dt * (w0 * d0["w_th_at"] + w1 * d1["w_th_at"] + w2 * d2["w_th_at"])
                rejected += tr
                dt_try = 1.25 * dt
                accepted = True
                break
            except Exception as exc:
                dt *= 0.5
                err_msg = f"{type(exc).__name__}: {exc}"
        if not accepted:
            status = "FAILED_POSITIVITY"
            break
        t += dt
        steps += 1

    wall_s = time.perf_counter() - t0
    prim = conservative_to_primitive(state, gas)
    rho_min = float(np.min(prim[..., 0]))
    p_min = float(np.min(prim[..., 3]))
    sym_err = upper_lower_symmetry_error(state)
    cl_metrics = centerline_bow_shock_metrics(state, mesh, gas)
    try:
        front8 = bow_shock_front_diagnostics(state, mesh, gas, far_pressure=1.0)
        hf_rms_8ray = float(front8["rms_local_radial_cells"])
    except Exception:
        hf_rms_8ray = float("nan")

    bow = _track_full_bow_shock(state, mesh, gas, far_p=1.0)
    nose_rms = _nose_smoothness_rms(state, mesh, gas, bow)
    masks = _three_zone_face_masks(geom, bow, stag_half_angle_deg=15.0)

    # Three-zone attribution: BOTH steady-state instantaneous (at t=T) AND full trajectory [0,T]
    def _sum_zones(w_in, w_rad, w_out, w_th) -> dict[str, float]:
        tot = float(np.sum(w_in) + np.sum(w_rad) + np.sum(w_out) + np.sum(w_th))
        if tot <= 0.0:
            return {"stag": 0.0, "oblique": 0.0, "bow": 0.0, "post": 0.0, "total": tot}
        z = {}
        for name in ("stag", "oblique", "post"):
            z[name] = float(
                (
                    np.sum(w_in[masks["in"][name]])
                    + np.sum(w_rad[masks["rad"][name]])
                    + np.sum(w_out[masks["out"][name]])
                    + np.sum(w_th[masks["th"][name]])
                )
                / tot
            )
        z["bow"] = z["stag"] + z["oblique"]
        z["total"] = tot
        return z

    if has_channels and status == "COMPLETED":
        _, fin = _eval_ogrid(state, track_faces=True)
        inst_at = _sum_zones(fin["w_in_at"], fin["w_rad_at"], fin["w_out_at"], fin["w_th_at"])
        inst_aa = _sum_zones(fin["w_in_aa"], fin["w_rad_aa"], fin["w_out_aa"], fin["w_th_aa"])
        traj_at = _sum_zones(cum_in_at, cum_rad_at, cum_out_at, cum_th_at)
        # Allocate instantaneous & cumulative E_at to cells (for 2D spatial map plotting)
        def _faces_to_cells(w_in, w_rad, w_out, w_th):
            cell = np.zeros((nr, ntheta), dtype=np.float64)
            cell[0] += w_in
            cell[:-1] += 0.5 * w_rad
            cell[1:] += 0.5 * w_rad
            cell[-1] += w_out
            cell += 0.5 * w_th + 0.5 * np.roll(w_th, -1, axis=1)
            return cell
        cell_inst_at = _faces_to_cells(fin["w_in_at"], fin["w_rad_at"], fin["w_out_at"], fin["w_th_at"])
        cell_traj_at = _faces_to_cells(cum_in_at, cum_rad_at, cum_out_at, cum_th_at)
        # Angular sector distribution (32 bins across [-180, 180] deg of phi)
        n_bins = 36
        phi_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
        phi_cell_2d = np.broadcast_to(bow["phi"][None, :], (nr, ntheta))
        sector_inst = np.zeros(n_bins, dtype=np.float64)
        sector_traj = np.zeros(n_bins, dtype=np.float64)
        for b in range(n_bins):
            bm = (phi_cell_2d >= phi_edges[b]) & (phi_cell_2d < phi_edges[b + 1])
            sector_inst[b] = float(np.sum(cell_inst_at[bm]))
            sector_traj[b] = float(np.sum(cell_traj_at[bm]))
    else:
        inst_at = {"stag": float("nan"), "oblique": float("nan"), "bow": float("nan"), "post": float("nan"), "total": float("nan")}
        inst_aa = {"stag": float("nan"), "oblique": float("nan"), "bow": float("nan"), "post": float("nan"), "total": float("nan")}
        traj_at = {"stag": float("nan"), "oblique": float("nan"), "bow": float("nan"), "post": float("nan"), "total": float("nan")}
        cell_inst_at = cell_traj_at = sector_inst = sector_traj = None

    e_tot = e_bg + e_aa + e_at
    row = {
        "grid": f"{nr}x{ntheta}", "nr": nr, "ntheta": ntheta,
        "mach": mach, "label": label, "kind": kind, "q_aa": q_aa, "q_at": q_at,
        "status": status, "error": err_msg, "final_time": t, "steps": steps,
        "rejected_trials": rejected, "wall_s": wall_s,
        "m_max": m_max if has_channels else float("nan"),
        "rho_min": rho_min, "p_min": p_min,
        "rho_max": float(np.max(prim[..., 0])), "p_max": float(np.max(prim[..., 3])),
        "symmetry_error": sym_err,
        "standoff_distance": float(cl_metrics["standoff_distance"]),
        "shock_width_10_90": float(cl_metrics["shock_width_10_90"]),
        "front_hf_rms_8ray": hf_rms_8ray,
        "nose_45deg_rms_cells": nose_rms,
        "E_bg": e_bg if has_channels else float("nan"),
        "E_aa": e_aa if has_channels else float("nan"),
        "E_at": e_at if has_channels else float("nan"),
        "E_total": e_tot if has_channels else float("nan"),
        "E_at_radial_share": (e_at_rad / e_at) if (has_channels and e_at > 0) else float("nan"),
        "E_at_polar_share": (e_at_th / e_at) if (has_channels and e_at > 0) else float("nan"),
        # Steady-state (t=T) three-zone attribution (strictly sums to 1.0000!)
        "inst_at_stag_share": inst_at["stag"],
        "inst_at_oblique_share": inst_at["oblique"],
        "inst_at_bow_total_share": inst_at["bow"],
        "inst_at_post_share": inst_at["post"],
        "inst_aa_bow_total_share": inst_aa["bow"],
        # Full trajectory [0,T] three-zone attribution
        "traj_at_stag_share": traj_at["stag"],
        "traj_at_oblique_share": traj_at["oblique"],
        "traj_at_bow_total_share": traj_at["bow"],
        "traj_at_post_share": traj_at["post"],
    }
    print(
        f"[WP3C] {row['grid']:7s} M={mach:2.0f} {label:15s} {status:9s} steps={steps:5d} ({wall_s:5.1f}s) | "
        f"stag_d={row['standoff_distance']:.4f} W_s={row['shock_width_10_90']:.4f} "
        f"HF8={hf_rms_8ray:.4f} nose45={nose_rms:.4f} sym={sym_err:.2e} | "
        f"inst_at[stag/obl/bow/post]={100*row['inst_at_stag_share']:.2f}/"
        f"{100*row['inst_at_oblique_share']:.1f}/{100*row['inst_at_bow_total_share']:.1f}/"
        f"{100*row['inst_at_post_share']:.1f}%",
        flush=True,
    )
    payload: dict[str, object] = {"row": row, "key": f"{nr}x{ntheta}_M{int(mach)}_{label}"}
    if save_field:
        payload["rho"] = prim[..., 0].astype(np.float32)
        payload["p"] = prim[..., 3].astype(np.float32)
        payload["r_s"] = bow["r_s"].astype(np.float32)
        payload["w_s"] = bow["w_s"].astype(np.float32)
        payload["phi"] = bow["phi"].astype(np.float32)
        if cell_inst_at is not None:
            payload["cell_inst_at"] = cell_inst_at.astype(np.float32)
            payload["cell_traj_at"] = cell_traj_at.astype(np.float32)
            payload["sector_inst"] = sector_inst
            payload["sector_traj"] = sector_traj
    return payload


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    verify_errs = verify_numba_kernels()
    print("[WP3C] All Numba kernels verified against frozen baselines:", verify_errs, flush=True)

    jobs: list[dict[str, object]] = []

    # 1. Historical continuity bridge: 32x128 at M=3 (D_u)
    jobs.append({
        "nr": 32, "ntheta": 128, "mach": 3.0, "label": "D_u", "kind": "unified",
        "q_aa": 3.96, "q_at": 0.396, "cfl": 0.25, "save_field": True,
    })

    # 2. Refined main suite: 64x256 at M = 3, 6, 10
    schemes_64 = [
        ("Roe_HH", "roe", 0.0, 0.0, 0.35, True),
        ("HLLE", "hlle", 0.0, 0.0, 0.35, False),
        ("HLLEMCC", "hllemcc", 0.0, 0.0, 0.35, True),
        ("A_u", "unified", 13.2, 0.0, 0.12, False),
        ("B_u", "unified", 3.96, 0.0, 0.25, True),
        ("D_u", "unified", 3.96, 0.396, 0.25, True),
        ("D_u_3x", "unified", 3.96, 1.188, 0.25, False),
        ("M4b_Beccantini", "m4b", 3.96, 0.1575, 0.25, True),
    ]
    for mach in (3.0, 6.0, 10.0):
        for label, kind, q_aa, q_at, cfl, save_f in schemes_64:
            jobs.append({
                "nr": 64, "ntheta": 256, "mach": mach, "label": label, "kind": kind,
                "q_aa": q_aa, "q_at": q_at, "cfl": cfl, "save_field": save_f,
            })

    # 3. High-resolution verification: 96x384 at M = 6, 10
    schemes_96 = [
        ("Roe_HH", "roe", 0.0, 0.0, 0.35, True),
        ("HLLEMCC", "hllemcc", 0.0, 0.0, 0.35, True),
        ("B_u", "unified", 3.96, 0.0, 0.25, True),
        ("D_u", "unified", 3.96, 0.396, 0.25, True),
        ("M4b_Beccantini", "m4b", 3.96, 0.1575, 0.25, False),
    ]
    for mach in (6.0, 10.0):
        for label, kind, q_aa, q_at, cfl, save_f in schemes_96:
            jobs.append({
                "nr": 96, "ntheta": 384, "mach": mach, "label": label, "kind": kind,
                "q_aa": q_aa, "q_at": q_at, "cfl": cfl, "save_field": save_f,
            })

    print(f"[WP3C] Launching {len(jobs)} refined curved-cylinder runs across 8 workers...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(_run_cylinder_case, j) for j in jobs]):
            results.append(fut.result())

    results.sort(key=lambda item: (item["row"]["nr"], item["row"]["mach"], item["row"]["label"]))
    rows = [item["row"] for item in results]
    csv_path = OUT_DIR / "wp3c_curved_cylinder_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fields = {}
    for item in results:
        k = str(item["key"])
        for fn in ("rho", "p", "r_s", "w_s", "phi", "cell_inst_at", "cell_traj_at", "sector_inst", "sector_traj"):
            if fn in item:
                fields[f"{k}__{fn}"] = item[fn]
    np.savez_compressed(OUT_DIR / "wp3c_cylinder_fields.npz", **fields)

    manifest = {
        "benchmark": "WP3C Refined Curved Cylinder Bow Shock (M=3, 6, 10) & Three-Zone Spatial Attribution",
        "numba_kernel_verification": verify_errs,
        "total_runs": len(rows),
        "total_wall_s": time.perf_counter() - t_all,
    }
    (OUT_DIR / "wp3c_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[WP3C] ALL {len(rows)} cylinder runs COMPLETE in {manifest['total_wall_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
