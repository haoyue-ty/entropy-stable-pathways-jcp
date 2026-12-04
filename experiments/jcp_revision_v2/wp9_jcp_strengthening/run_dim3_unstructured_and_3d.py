"""WP9 Dimension 3: 2D Unstructured Triangular Mesh Validation (Proposition 2.1)
and 3D Isotropic Tangent-Plane Extension (3D Closure + 3D Quirk Duct).

Part 3A (2D Unstructured Triangular FV Mesh, exact GCL = 0):
  1. Periodic unstructured triangular mesh (Delaunay with perturbed vertices):
     verifies machine-precision semi-discrete entropy closure eps_SD ~ 1e-15
     and zero negative-entropy faces directly validating Proposition 2.1.
  2. Unstructured triangular mesh Mach-6 bow shock past circular cylinder
     (R_in=0.5, R_out=4.5, ~11,000 triangles, exact GCL < 1e-15):
     compares Roe-HH, Matrix ES-Roe, HLLEMCC, HLLC-TAV, SLAU2, B_u, ES-Ac (D_u),
     and D_u(3x) with exact three-zone attribution on non-aligned triangular faces.

Part 3B (3D Five-Component Euler Extension with P_perp = diag(0, 0, 1, 1, 0)):
  1. 3D periodic smooth compressible wave/vortex on 20^3 grid: verifies exact 3D
     semi-discrete entropy closure eps_SD ~ 1e-15, zero negative faces, and exact
     in-plane tangent-basis rotational invariance (< 1e-15).
  2. 3D Quirk Perturbed Duct (200x12x12 exact-GCL hexahedral mesh with 3D
     checkerboard mid-plane perturbation delta in {1e-6, 1e-3}): compares
     3D Roe-HH, 3D Matrix ES-Roe, 3D HLLEMCC, 3D B_u, 3D D_u, and 3D D_u(3x).
"""
from __future__ import annotations

import csv
import json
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
from scipy.spatial import Delaunay

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    nb_hllemcc_flux,
    nb_is_physical,
    nb_roe_hh_flux,
    nb_unified_flux,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.wp3a_quirk.run_wp3a_quirk import (
    moving_shock_states,
)
from experiments.jcp_revision_v2.wp9_jcp_strengthening.wp9_kernels import (
    nb_es_roe_2d_flux,
    nb_es_roe_3d_flux,
    nb_hllemcc_3d_flux,
    nb_hllc_tav_flux,
    nb_roe_hh_3d_flux,
    nb_slau2_flux,
    nb_unified_3d_flux,
)
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    primitive_to_conservative,
)
from solver.fluxes.baselines_tangential import chandrashekar_es_roe_flux

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "dim3_unstructured_3d"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SSPRK3_W = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# =============================================================================
# PART 3A: 2D Unstructured Triangular Mesh Builder & Fast Numba FV Scatter
# =============================================================================

@njit(cache=True)
def _scatter_unstructured_rhs(
    n_cells: int,
    areas: np.ndarray,
    e_left: np.ndarray,
    e_right: np.ndarray,
    e_len: np.ndarray,
    e_flux: np.ndarray,
) -> np.ndarray:
    rhs = np.zeros((n_cells, 4), dtype=np.float64)
    n_edges = e_left.shape[0]
    for e in range(n_edges):
        l = e_left[e]
        r = e_right[e]
        ln = e_len[e]
        f0 = ln * e_flux[e, 0]
        f1 = ln * e_flux[e, 1]
        f2 = ln * e_flux[e, 2]
        f3 = ln * e_flux[e, 3]
        rhs[l, 0] -= f0
        rhs[l, 1] -= f1
        rhs[l, 2] -= f2
        rhs[l, 3] -= f3
        if r >= 0:
            rhs[r, 0] += f0
            rhs[r, 1] += f1
            rhs[r, 2] += f2
            rhs[r, 3] += f3
    for c in range(n_cells):
        inv_a = 1.0 / areas[c]
        rhs[c, 0] *= inv_a
        rhs[c, 1] *= inv_a
        rhs[c, 2] *= inv_a
        rhs[c, 3] *= inv_a
    return rhs


@njit(cache=True)
def _unstructured_dt(
    state: np.ndarray,
    areas: np.ndarray,
    e_left: np.ndarray,
    e_right: np.ndarray,
    e_nx: np.ndarray,
    e_ny: np.ndarray,
    e_len: np.ndarray,
    cfl: float,
    gamma: float,
) -> float:
    n_cells = state.shape[0]
    gm1 = gamma - 1.0
    wave_sum = np.zeros(n_cells, dtype=np.float64)
    # Precompute cell velocities & sound speed
    u_arr = np.empty(n_cells, dtype=np.float64)
    v_arr = np.empty(n_cells, dtype=np.float64)
    a_arr = np.empty(n_cells, dtype=np.float64)
    for c in range(n_cells):
        rho = state[c, 0]
        u = state[c, 1] / rho
        v = state[c, 2] / rho
        p = gm1 * (state[c, 3] - 0.5 * rho * (u * u + v * v))
        u_arr[c] = u
        v_arr[c] = v
        a_arr[c] = math.sqrt(gamma * p / rho)
    for e in range(e_left.shape[0]):
        l = e_left[e]
        r = e_right[e]
        nx, ny, ln = e_nx[e], e_ny[e], e_len[e]
        wl = (abs(u_arr[l] * nx + v_arr[l] * ny) + a_arr[l]) * ln
        wave_sum[l] += wl
        if r >= 0:
            wr = (abs(u_arr[r] * nx + v_arr[r] * ny) + a_arr[r]) * ln
            wave_sum[r] += wr
    dt_min = 1.0e30
    for c in range(n_cells):
        val = areas[c] / max(wave_sum[c], 1.0e-30)
        if val < dt_min:
            dt_min = val
    return cfl * dt_min


def build_periodic_unstructured_tri_mesh(n_side: int = 24, length: float = 10.0, jitter: float = 0.22) -> dict[str, np.ndarray]:
    """Build a genuinely irregular periodic triangular mesh on [0, L]^2 with exact GCL = 0."""
    rng = np.random.default_rng(2026)
    h = length / n_side
    xs = np.arange(n_side) * h
    ys = np.arange(n_side) * h
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    dx_j = rng.uniform(-jitter * h, jitter * h, size=X.shape)
    dy_j = rng.uniform(-jitter * h, jitter * h, size=Y.shape)
    # Keep boundary lines cleanly periodic by wrapping periodic vertex grid
    pts_base = np.stack([(X + dx_j).ravel(), (Y + dy_j).ravel()], axis=-1)
    # Build 3x3 periodic tiled point cloud for exact periodic Delaunay triangulation
    all_pts = []
    base_idx = []
    for ox in (-length, 0.0, length):
        for oy in (-length, 0.0, length):
            all_pts.append(pts_base + np.array([ox, oy]))
            base_idx.append(np.arange(pts_base.shape[0]))
    all_pts = np.vstack(all_pts)
    base_idx = np.concatenate(base_idx)
    tri = Delaunay(all_pts)

    # Select unique triangles whose centroid lies inside [0, length)^2
    centroids = np.mean(all_pts[tri.simplices], axis=1)
    # Shift slightly so no centroid falls exactly on boundary
    cx_mod = centroids[:, 0]
    cy_mod = centroids[:, 1]
    keep = (cx_mod >= 0.0) & (cx_mod < length) & (cy_mod >= 0.0) & (cy_mod < length)
    simplices = tri.simplices[keep]
    # Ensure counter-clockwise orientation
    v0 = all_pts[simplices[:, 0]]
    v1 = all_pts[simplices[:, 1]]
    v2 = all_pts[simplices[:, 2]]
    signed_area = 0.5 * ((v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0]))
    flip = signed_area < 0.0
    simplices[flip, 1], simplices[flip, 2] = simplices[flip, 2].copy(), simplices[flip, 1].copy()
    areas = np.abs(signed_area)
    centers = np.mean(all_pts[simplices], axis=1) % length

    # Map each directed edge by canonical periodic vertex-pair key (min(b0, b1), max(b0, b1))
    # Plus edge midpoint mod L to disambiguate any duplicate periodic chord
    edge_map: dict[tuple[int, int, int, int], list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for c_idx, simp in enumerate(simplices):
        for k in range(3):
            a_i = int(simp[k])
            b_i = int(simp[(k + 1) % 3])
            pa = all_pts[a_i]
            pb = all_pts[b_i]
            ba, bb = int(base_idx[a_i]), int(base_idx[b_i])
            mid = (0.5 * (pa + pb)) % length
            key = (min(ba, bb), max(ba, bb), int(round(mid[0] * 1e5)) % int(round(length * 1e5)), int(round(mid[1] * 1e5)) % int(round(length * 1e5)))
            edge_map.setdefault(key, []).append((c_idx, pa, pb))

    e_left, e_right, e_nx, e_ny, e_len = [], [], [], [], []
    for entries in edge_map.values():
        assert len(entries) == 2, f"Periodic edge has {len(entries)} incident cells"
        (c0, pa, pb), (c1, _, _) = entries
        # For CCW triangle c0, edge pa -> pb has outward normal (dy, -dx)
        dx_e = pb[0] - pa[0]
        dy_e = pb[1] - pa[1]
        ln = math.hypot(dx_e, dy_e)
        e_left.append(c0)
        e_right.append(c1)
        e_nx.append(dy_e / ln)
        e_ny.append(-dx_e / ln)
        e_len.append(ln)

    e_left_a = np.asarray(e_left, dtype=np.int64)
    e_right_a = np.asarray(e_right, dtype=np.int64)
    e_nx_a = np.asarray(e_nx, dtype=np.float64)
    e_ny_a = np.asarray(e_ny, dtype=np.float64)
    e_len_a = np.asarray(e_len, dtype=np.float64)

    # Verify exact discrete GCL closure sum_{f in dK_i} |f| n_{f,i} == 0
    gcl = np.zeros((areas.size, 2), dtype=np.float64)
    for e in range(e_left_a.size):
        vx, vy = e_len_a[e] * e_nx_a[e], e_len_a[e] * e_ny_a[e]
        gcl[e_left_a[e], 0] += vx
        gcl[e_left_a[e], 1] += vy
        gcl[e_right_a[e], 0] -= vx
        gcl[e_right_a[e], 1] -= vy
    gcl_err = float(np.max(np.linalg.norm(gcl, axis=-1)))
    assert gcl_err < 1e-13, f"Periodic tri GCL error {gcl_err}"
    return {
        "areas": areas, "centers": centers,
        "e_left": e_left_a, "e_right": e_right_a,
        "e_nx": e_nx_a, "e_ny": e_ny_a, "e_len": e_len_a,
        "gcl_err": np.array([gcl_err]),
    }


def build_unstructured_cylinder_tri_mesh(
    r_in: float = 0.5,
    r_out: float = 4.5,
    n_rings: int = 44,
    n_theta_base: int = 128,
    sigma_r: float = 2.2,
) -> dict[str, np.ndarray]:
    """Build a symmetric, high-quality unstructured triangular mesh around a circular cylinder.

    Uses staggered concentric rings (alternating half-angle offset + mild symmetric
    radial perturbation on interior rings) with Delaunay triangulation, exact inner
    circular boundary conformity, exact upper-lower symmetry, and exact discrete GCL = 0.
    """
    pts = []
    # Ring 0 (inner cylinder wall) and Ring n_rings (outer farfield): exact uniform angular nodes
    eta = np.linspace(0.0, 1.0, n_rings + 1)
    radii = r_in + (r_out - r_in) * (np.exp(sigma_r * eta) - 1.0) / (np.exp(sigma_r) - 1.0)

    # Generate points ring by ring with staggered angles to produce genuinely non-aligned triangles
    # Maintain exact y -> -y mirror symmetry!
    for j, r in enumerate(radii):
        # Gradually increase angular node count slightly on outer rings for isotropic triangles
        nt = n_theta_base if j < 18 else (int(n_theta_base * 1.25) if j < 32 else int(n_theta_base * 1.5))
        if nt % 2 == 1:
            nt += 1
        dth = 2.0 * np.pi / nt
        offset = 0.5 * dth if (j % 2 == 1 and 0 < j < n_rings) else 0.0
        thetas = np.arange(nt) * dth + offset
        # Exact mirror symmetry: ensure cos/sin pairs match to machine precision
        xs = r * np.cos(thetas)
        ys = r * np.sin(thetas)
        pts.append(np.stack([xs, ys], axis=-1))

    pts_arr = np.vstack(pts)
    tri = Delaunay(pts_arr)
    simplices = tri.simplices
    # Keep only triangles whose centroid is outside the inner cylinder (r > r_in + 1e-6)
    centers = np.mean(pts_arr[simplices], axis=1)
    r_cent = np.hypot(centers[:, 0], centers[:, 1])
    keep = r_cent > r_in + 1.0e-5
    simplices = simplices[keep]
    centers = centers[keep]

    # Ensure CCW orientation
    v0 = pts_arr[simplices[:, 0]]
    v1 = pts_arr[simplices[:, 1]]
    v2 = pts_arr[simplices[:, 2]]
    sa = 0.5 * ((v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0]))
    flip = sa < 0.0
    simplices[flip, 1], simplices[flip, 2] = simplices[flip, 2].copy(), simplices[flip, 1].copy()
    areas = np.abs(sa)

    # Build unique edge list; boundary code: 0=interior, 1=inner_wall, 2=outer_farfield
    edge_dict: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for c_idx, simp in enumerate(simplices):
        for k in range(3):
            a_i = int(simp[k])
            b_i = int(simp[(k + 1) % 3])
            key = (a_i, b_i) if a_i < b_i else (b_i, a_i)
            edge_dict.setdefault(key, []).append((c_idx, a_i, b_i))

    e_left, e_right, e_bc, e_nx, e_ny, e_len, e_cx, e_cy = [], [], [], [], [], [], [], []
    for entries in edge_dict.values():
        c0, a0, b0 = entries[0]
        pa, pb = pts_arr[a0], pts_arr[b0]
        dx_e, dy_e = pb[0] - pa[0], pb[1] - pa[1]
        ln = math.hypot(dx_e, dy_e)
        nx, ny = dy_e / ln, -dx_e / ln
        cx, cy = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
        e_left.append(c0)
        e_nx.append(nx)
        e_ny.append(ny)
        e_len.append(ln)
        e_cx.append(cx)
        e_cy.append(cy)
        if len(entries) == 2:
            e_right.append(entries[1][0])
            e_bc.append(0)
        else:
            e_right.append(-1)
            rm = math.hypot(cx, cy)
            e_bc.append(1 if rm < 0.5 * (r_in + r_out) else 2)

    e_left_a = np.asarray(e_left, dtype=np.int64)
    e_right_a = np.asarray(e_right, dtype=np.int64)
    e_bc_a = np.asarray(e_bc, dtype=np.int8)
    e_nx_a = np.asarray(e_nx, dtype=np.float64)
    e_ny_a = np.asarray(e_ny, dtype=np.float64)
    e_len_a = np.asarray(e_len, dtype=np.float64)
    e_centers = np.stack([e_cx, e_cy], axis=-1)

    # Verify exact discrete GCL closure on all cells
    gcl = np.zeros((areas.size, 2), dtype=np.float64)
    for e in range(e_left_a.size):
        vx, vy = e_len_a[e] * e_nx_a[e], e_len_a[e] * e_ny_a[e]
        gcl[e_left_a[e], 0] += vx
        gcl[e_left_a[e], 1] += vy
        if e_right_a[e] >= 0:
            gcl[e_right_a[e], 0] -= vx
            gcl[e_right_a[e], 1] -= vy
    gcl_err = float(np.max(np.linalg.norm(gcl, axis=-1)))
    assert gcl_err < 1e-13, f"Unstructured cylinder GCL error {gcl_err}"

    return {
        "pts": pts_arr,
        "simplices": simplices,
        "areas": areas,
        "centers": centers,
        "e_left": e_left_a,
        "e_right": e_right_a,
        "e_bc": e_bc_a,
        "e_nx": e_nx_a,
        "e_ny": e_ny_a,
        "e_len": e_len_a,
        "e_centers": e_centers,
        "gcl_err": np.array([gcl_err]),
    }


def run_part_3a(gas: IdealGas) -> dict[str, object]:
    print("\n=== PART 3A: 2D Unstructured Triangular Mesh Validation ===", flush=True)
    # 1) Periodic unstructured triangular mesh semi-discrete entropy closure (Proposition 2.1)
    pmesh = build_periodic_unstructured_tri_mesh(n_side=24, length=10.0, jitter=0.22)
    n_cells = pmesh["areas"].size
    n_edges = pmesh["e_left"].size
    normals = np.stack([pmesh["e_nx"], pmesh["e_ny"]], axis=-1)
    # Initialize smooth Shu isentropic vortex on unstructured triangle centroids
    cx, cy = pmesh["centers"][:, 0], pmesh["centers"][:, 1]
    dx_v = (cx - 5.0 + 5.0) % 10.0 - 5.0
    dy_v = (cy - 5.0 + 5.0) % 10.0 - 5.0
    r2 = dx_v * dx_v + dy_v * dy_v
    beta_v = 5.0
    f_v = np.exp(0.5 * (1.0 - r2))
    u_v = 1.0 - (beta_v / (2.0 * np.pi)) * dy_v * f_v
    v_v = 1.0 + (beta_v / (2.0 * np.pi)) * dx_v * f_v
    theta_v = 1.0 - ((gas.gamma - 1.0) * beta_v * beta_v / (8.0 * gas.gamma * np.pi**2)) * np.exp(1.0 - r2)
    rho_v = theta_v ** (1.0 / (gas.gamma - 1.0))
    p_v = theta_v ** (gas.gamma / (gas.gamma - 1.0))
    st_p = primitive_to_conservative(np.stack([rho_v, u_v, v_v, p_v], axis=-1), gas)

    max_eps_sd = 0.0
    neg_faces = 0
    e_bg = e_aa = e_at = 0.0
    t_p = 0.0
    steps_p = 0
    while t_p < 1.0 - 1e-12:
        dt = min(_unstructured_dt(st_p, pmesh["areas"], pmesh["e_left"], pmesh["e_right"], pmesh["e_nx"], pmesh["e_ny"], pmesh["e_len"], 0.25, gas.gamma), 1.0 - t_p)
        def _rhs_p(st_in: np.ndarray):
            ul = st_in[pmesh["e_left"]]
            ur = st_in[pmesh["e_right"]]
            ef, ch = nb_unified_flux(ul, ur, normals, gas, q_aa=3.96, q_at=0.396, return_channels=True)
            rhs = _scatter_unstructured_rhs(n_cells, pmesh["areas"], pmesh["e_left"], pmesh["e_right"], pmesh["e_len"], ef)
            w_c = entropy_variables(st_in, gas)
            g_rate = float(np.sum(pmesh["areas"] * np.sum(w_c * rhs, axis=-1)))
            dbg = float(np.sum(pmesh["e_len"] * ch["pi_bg"]))
            daa = float(np.sum(pmesh["e_len"] * ch["pi_aa"]))
            dat = float(np.sum(pmesh["e_len"] * ch["pi_at"]))
            dtot = dbg + daa + dat
            eps = abs(g_rate + dtot) / (abs(g_rate) + abs(dtot) + 1e-30)
            n_neg = int(np.count_nonzero(ch["pi_bg"] < -1e-15)) + int(np.count_nonzero(ch["pi_aa"] < -1e-15)) + int(np.count_nonzero(ch["pi_at"] < -1e-15))
            return rhs, (dbg, daa, dat, eps, n_neg)

        r1, d1 = _rhs_p(st_p)
        u1 = st_p + dt * r1
        r2_v, d2 = _rhs_p(u1)
        u2 = 0.75 * st_p + 0.25 * (u1 + dt * r2_v)
        r3, d3 = _rhs_p(u2)
        st_p = (st_p + 2.0 * (u2 + dt * r3)) / 3.0
        t_p += dt
        steps_p += 1
        for wi, di in zip(SSPRK3_W, (d1, d2, d3)):
            e_bg += dt * wi * di[0]
            e_aa += dt * wi * di[1]
            e_at += dt * wi * di[2]
            max_eps_sd = max(max_eps_sd, di[3])
            neg_faces += di[4]

    periodic_audit = {
        "n_triangles": int(n_cells),
        "n_edges": int(n_edges),
        "gcl_max_err": float(pmesh["gcl_err"][0]),
        "steps": steps_p,
        "max_eps_sd": max_eps_sd,
        "neg_faces": neg_faces,
        "E_bg": e_bg,
        "E_aa": e_aa,
        "E_at": e_at,
    }
    print(
        f"  [Unstruct Periodic Tri] N_tri={n_cells}, GCL={periodic_audit['gcl_max_err']:.2e}, "
        f"steps={steps_p}, max_eps_SD={max_eps_sd:.2e}, neg_faces={neg_faces}",
        flush=True,
    )

    # 2) Unstructured triangular mesh Mach-6 bow shock past circular cylinder
    cmesh = build_unstructured_cylinder_tri_mesh(r_in=0.5, r_out=4.5, n_rings=44, n_theta_base=128, sigma_r=2.2)
    nc = cmesh["areas"].size
    ne = cmesh["e_left"].size
    e_normals = np.stack([cmesh["e_nx"], cmesh["e_ny"]], axis=-1)
    int_mask = cmesh["e_bc"] == 0
    wall_mask = cmesh["e_bc"] == 1
    far_mask = cmesh["e_bc"] == 2
    print(f"  [Unstruct Cyl Mesh] N_tri={nc}, N_edges={ne}, GCL={cmesh['gcl_err'][0]:.2e}", flush=True)

    mach = 6.0
    far_prim = np.array([1.0, mach * np.sqrt(gas.gamma), 0.0, 1.0], dtype=np.float64)
    u_far = primitive_to_conservative(far_prim, gas)
    final_time = 1.0  # U_inf * t_f / D = 7.10 (identical to O-grid M=6!)
    cfl = 0.25

    schemes = ["Roe-HH", "Matrix ES-Roe", "HLLEMCC", "HLLC-TAV", "SLAU2", "B_u", "ES-Ac", "ES-Ac(3x)"]
    cyl_rows = []
    for sc in schemes:
        t0 = time.perf_counter()
        st = np.broadcast_to(u_far, (nc, 4)).copy()
        t = 0.0
        steps = 0
        rejections = 0
        dt_try = None
        status = "COMPLETED"

        def _rhs_ucyl(st_in: np.ndarray, return_diag: bool = False):
            ul = st_in[cmesh["e_left"]]
            ur = np.empty_like(ul)
            ur[int_mask] = st_in[cmesh["e_right"][int_mask]]
            # Slip wall reflection across outward normal (nx, ny)
            uw = ul[wall_mask].copy()
            nw = e_normals[wall_mask]
            mn = uw[:, 1] * nw[:, 0] + uw[:, 2] * nw[:, 1]
            uw[:, 1] -= 2.0 * mn * nw[:, 0]
            uw[:, 2] -= 2.0 * mn * nw[:, 1]
            ur[wall_mask] = uw
            ur[far_mask] = u_far

            if sc == "Roe-HH":
                ef = nb_roe_hh_flux(ul, ur, e_normals, gas)
                ch = None
            elif sc == "Matrix ES-Roe":
                ef = nb_es_roe_2d_flux(ul, ur, e_normals, gas)
                ch = None
            elif sc == "HLLEMCC":
                ef = nb_hllemcc_flux(ul, ur, e_normals, gas)
                ch = None
            elif sc == "HLLC-TAV":
                res = nb_hllc_tav_flux(ul, ur, e_normals, gas, return_pi=return_diag)
                ef, ch = res if return_diag else (res, None)
            elif sc == "SLAU2":
                res = nb_slau2_flux(ul, ur, e_normals, gas, return_pi=return_diag)
                ef, ch = res if return_diag else (res, None)
            elif sc == "B_u":
                res = nb_unified_flux(ul, ur, e_normals, gas, q_aa=3.96, q_at=0.0, return_channels=return_diag)
                ef, ch = res if return_diag else (res, None)
            elif sc == "ES-Ac":
                res = nb_unified_flux(ul, ur, e_normals, gas, q_aa=3.96, q_at=0.396, return_channels=return_diag)
                ef, ch = res if return_diag else (res, None)
            elif sc == "ES-Ac(3x)":
                res = nb_unified_flux(ul, ur, e_normals, gas, q_aa=3.96, q_at=1.188, return_channels=return_diag)
                ef, ch = res if return_diag else (res, None)
            else:
                raise ValueError(sc)
            rhs = _scatter_unstructured_rhs(nc, cmesh["areas"], cmesh["e_left"], cmesh["e_right"], cmesh["e_len"], ef)
            return rhs, ch

        while t < final_time - 1e-12 and steps < 25000:
            dt_cap = min(_unstructured_dt(st, cmesh["areas"], cmesh["e_left"], cmesh["e_right"], cmesh["e_nx"], cmesh["e_ny"], cmesh["e_len"], cfl, gas.gamma), final_time - t)
            dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
            accepted = False
            for _ in range(20):
                try:
                    r1, _ = _rhs_ucyl(st)
                    u1 = st + dt * r1
                    if not nb_is_physical(u1[None, :, :], gas):
                        dt *= 0.5
                        rejections += 1
                        continue
                    r2, _ = _rhs_ucyl(u1)
                    u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                    if not nb_is_physical(u2[None, :, :], gas):
                        dt *= 0.5
                        rejections += 1
                        continue
                    r3, _ = _rhs_ucyl(u2)
                    u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                    if not nb_is_physical(u3[None, :, :], gas):
                        dt *= 0.5
                        rejections += 1
                        continue
                    st = u3
                    t += dt
                    steps += 1
                    dt_try = min(dt_cap, 1.25 * dt)
                    accepted = True
                    break
                except Exception:
                    dt *= 0.5
                    rejections += 1
            if not accepted:
                status = "POSITIVITY_BREAKDOWN"
                break

        wall_s = time.perf_counter() - t0
        prim = conservative_to_primitive(st, gas)
        rho_min = float(np.min(prim[..., 0]))
        p_min = float(np.min(prim[..., 3]))

        # Extract stagnation standoff distance along |y| < 0.03, x < -0.5, plus three-zone attribution & neg faces
        d_stag = stag_pct = bow_pct = post_pct = neg_pct = np.nan
        if status == "COMPLETED":
            cx, cy = cmesh["centers"][:, 0], cmesh["centers"][:, 1]
            r_c = np.hypot(cx, cy)
            phi_c = np.angle(np.exp(1j * (np.arctan2(cy, cx) - np.pi)))
            nose_mask = (np.abs(phi_c) < np.deg2rad(3.0)) & (r_c < 1.2)
            idx_sort = np.argsort(r_c[nose_mask])
            rn = r_c[nose_mask][idx_sort]
            pn = prim[nose_mask, 3][idx_sort]
            p_mid = 1.0 + 0.5 * (float(np.max(pn)) - 1.0)
            cross = np.flatnonzero((pn[:-1] - p_mid) * (pn[1:] - p_mid) <= 0.0)
            if cross.size > 0:
                ic = int(cross[-1])
                d = pn[ic + 1] - pn[ic]
                r50 = rn[ic] + (p_mid - pn[ic]) * (rn[ic + 1] - rn[ic]) / d if d != 0 else rn[ic]
                d_stag = float(r50 - 0.5)

            # Final-state edge diagnostics & three-zone attribution
            _, ch_end = _rhs_ucyl(st, return_diag=True)
            if ch_end is not None:
                if "pi_total" in ch_end:
                    neg_pct = 100.0 * float(np.count_nonzero(ch_end["pi_total"] < -1e-13)) / ne
                elif "pi_at" in ch_end:
                    neg_pct = 100.0 * float(np.count_nonzero(ch_end["pi_at"] < -1e-15)) / ne
                key_t = "pi_at" if "pi_at" in ch_end else ("pi_tav" if "pi_tav" in ch_end else None)
                if key_t is not None:
                    # Detect bow-shock band in 36 angular bins on unstructured mesh
                    ec = cmesh["e_centers"]
                    re_arr = np.hypot(ec[:, 0], ec[:, 1])
                    pe_arr = np.angle(np.exp(1j * (np.arctan2(ec[:, 1], ec[:, 0]) - np.pi)))
                    # Edge-local bow shock indicator: high pressure jump across edge or near shock locus
                    p_cell = prim[:, 3]
                    p_l_e = p_cell[cmesh["e_left"]]
                    p_r_e = np.where(int_mask, p_cell[np.maximum(cmesh["e_right"], 0)], np.where(wall_mask, p_l_e, 1.0))
                    dp_e = np.abs(p_r_e - p_l_e) / (p_r_e + p_l_e + 1e-14)
                    # Build radial bow curve r_s(phi) from edges with dp_e > 0.05 and p_max > 1.5
                    in_bow = np.zeros(ne, dtype=bool)
                    n_bins = 72
                    edges_phi = np.linspace(-np.pi, np.pi, n_bins + 1)
                    for b in range(n_bins):
                        bm = (pe_arr >= edges_phi[b]) & (pe_arr < edges_phi[b + 1])
                        sh_cand = bm & (dp_e >= 0.05) & (np.maximum(p_l_e, p_r_e) > 1.3)
                        if np.any(sh_cand):
                            # Outermost compressive shock radius in this angular sector
                            r_sh = float(np.percentile(re_arr[sh_cand], 75))
                            # Band half-width ~ 0.16 * (r_sh / 0.72) matching radially stretched mesh spacing
                            hw = max(0.14, 0.16 * (r_sh / 0.72))
                            in_bow |= bm & (np.abs(re_arr - r_sh) <= hw)
                    w_at = cmesh["e_len"] * ch_end[key_t]
                    tot_at = float(np.sum(w_at))
                    if tot_at > 1e-30:
                        stag_m = in_bow & (np.abs(pe_arr) <= np.deg2rad(15.0))
                        stag_pct = 100.0 * float(np.sum(w_at[stag_m])) / tot_at
                        bow_pct = 100.0 * float(np.sum(w_at[in_bow])) / tot_at
                        post_pct = 100.0 - bow_pct

            if sc in ("Roe-HH", "Matrix ES-Roe", "HLLEMCC", "HLLC-TAV", "ES-Ac", "ES-Ac(3x)"):
                cell_pi_at = np.zeros(nc, dtype=np.float64)
                if ch_end is not None and ("pi_at" in ch_end or "pi_tav" in ch_end):
                    key_t = "pi_at" if "pi_at" in ch_end else "pi_tav"
                    w_at = cmesh["e_len"] * ch_end[key_t]
                    np.add.at(cell_pi_at, cmesh["e_left"], 0.5 * w_at)
                    np.add.at(cell_pi_at, cmesh["e_right"][int_mask], 0.5 * w_at[int_mask])
                np.savez_compressed(
                    OUT_DIR / f"unstruct_cyl_m6_{sc.replace('(', '_').replace(')', '').replace('-', '_').replace(' ', '_')}.npz",
                    pts=cmesh["pts"], simplices=cmesh["simplices"],
                    rho=prim[:, 0], p=prim[:, 3], cell_pi_at=cell_pi_at,
                )

        row = {
            "scheme": sc,
            "n_triangles": int(nc),
            "status": status,
            "t_end": t,
            "steps": steps,
            "rejections": rejections,
            "wall_s": wall_s,
            "d_stag": d_stag,
            "rho_min": rho_min,
            "p_min": p_min,
            "Omega_bow_pct": bow_pct,
            "Omega_stag_pct": stag_pct,
            "Omega_post_pct": post_pct,
            "neg_faces_pct": neg_pct,
        }
        cyl_rows.append(row)
        print(
            f"  [Unstruct Cyl M=6 {sc:14s}] {status:10s} t={t:.3f} st={steps:4d} ({wall_s:5.1f}s) "
            f"dstag={d_stag:.4f} rho_min={rho_min:.4f} bow={bow_pct:5.2f}% stag={stag_pct:4.2f}% neg={neg_pct:.2f}%",
            flush=True,
        )

    _write_csv(OUT_DIR / "part3a_unstructured_cylinder_m6.csv", cyl_rows)
    return {"periodic_audit": periodic_audit, "cylinder_m6": cyl_rows}


# =============================================================================
# PART 3B: 3D Periodic Entropy Closure + 3D Exact-GCL Quirk Perturbed Duct
# =============================================================================

@njit(cache=True)
def _is_physical_3d(state: np.ndarray, gamma: float) -> bool:
    gm1 = gamma - 1.0
    flat = state.reshape(-1, 5)
    for i in range(flat.shape[0]):
        rho = flat[i, 0]
        if not (rho > 0.0) or not math.isfinite(rho):
            return False
        u, v, w = flat[i, 1] / rho, flat[i, 2] / rho, flat[i, 3] / rho
        p = gm1 * (flat[i, 4] - 0.5 * rho * (u * u + v * v + w * w))
        if not (p > 0.0) or not math.isfinite(p):
            return False
    return True


def _quad_area_normal_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact area vector S = 0.5 * ((c - a) x (d - b)) for any (possibly warped) 3D quad."""
    s = 0.5 * np.cross(c - a, d - b)
    area = np.linalg.norm(s, axis=-1)
    normal = s / area[..., None]
    return area, normal


def _tri_vol_6(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.sum(a * np.cross(b, c), axis=-1) / 6.0


def build_quirk_3d_hex_mesh(nx: int = 200, ny: int = 12, nz: int = 12, delta: float = 1e-3) -> dict[str, np.ndarray]:
    """Build exact-GCL 3D hexahedral Quirk duct on [0, nx] x [0, ny] x [0, nz].

    Mid-plane vertices y[:, j_mid, :] carry 3D checkerboard perturbation (-1)^(i+k) * delta.
    Exact triangulated-quad face vector areas & volumes satisfy 3D discrete GCL < 1e-15.
    """
    ix = np.arange(nx + 1, dtype=np.float64)
    iy = np.arange(ny + 1, dtype=np.float64)
    iz = np.arange(nz + 1, dtype=np.float64)
    X, Y, Z = np.meshgrid(ix, iy, iz, indexing="ij")  # shape (nx+1, ny+1, nz+1)

    j_mid = ny // 2
    parity = ((np.arange(nx + 1)[:, None] + np.arange(nz + 1)[None, :]) % 2) * 2 - 1  # +/- 1
    Y[:, j_mid, :] += parity * delta

    V = np.stack([X, Y, Z], axis=-1)  # (nx+1, ny+1, nz+1, 3)

    # X-faces (normal pointing +x): shape (nx+1, ny, nz)
    # Vertices in +x CCW order: (j,k) -> (j+1,k) -> (j+1,k+1) -> (j,k+1)
    xa, xb, xc, xd = V[:, :-1, :-1], V[:, 1:, :-1], V[:, 1:, 1:], V[:, :-1, 1:]
    sx_area, sx_norm = _quad_area_normal_3d(xa, xb, xc, xd)

    # Y-faces (normal pointing +y): shape (nx, ny+1, nz)
    # Vertices in +y CCW order: (i,k) -> (i,k+1) -> (i+1,k+1) -> (i+1,k)
    ya, yb, yc, yd = V[:-1, :, :-1], V[:-1, :, 1:], V[1:, :, 1:], V[1:, :, :-1]
    sy_area, sy_norm = _quad_area_normal_3d(ya, yb, yc, yd)

    # Z-faces (normal pointing +z): shape (nx, ny, nz+1)
    # Vertices in +z CCW order: (i,j) -> (i+1,j) -> (i+1,j+1) -> (i,j+1)
    za, zb, zc, zd = V[:-1, :-1, :], V[1:, :-1, :], V[1:, 1:, :], V[:-1, 1:, :]
    sz_area, sz_norm = _quad_area_normal_3d(za, zb, zc, zd)

    # Exact discrete 3D GCL check: S_{x+} - S_{x-} + S_{y+} - S_{y-} + S_{z+} - S_{z-} == 0
    sx_vec = sx_area[..., None] * sx_norm
    sy_vec = sy_area[..., None] * sy_norm
    sz_vec = sz_area[..., None] * sz_norm
    gcl_vec = (sx_vec[1:, :, :] - sx_vec[:-1, :, :]) + (sy_vec[:, 1:, :] - sy_vec[:, :-1, :]) + (sz_vec[:, :, 1:] - sz_vec[:, :, :-1])
    gcl_err = float(np.max(np.linalg.norm(gcl_vec, axis=-1)))
    assert gcl_err < 1e-13, f"3D hex GCL error {gcl_err}"

    # Exact polyhedral cell volumes via 12-triangle divergence sum
    def _quad_vol_contrib(a, b, c, d):
        return _tri_vol_6(a, b, c) + _tri_vol_6(a, c, d)

    vol = (
        _quad_vol_contrib(xa[1:], xb[1:], xc[1:], xd[1:])
        - _quad_vol_contrib(xa[:-1], xb[:-1], xc[:-1], xd[:-1])
        + _quad_vol_contrib(ya[:, 1:], yb[:, 1:], yc[:, 1:], yd[:, 1:])
        - _quad_vol_contrib(ya[:, :-1], yb[:, :-1], yc[:, :-1], yd[:, :-1])
        + _quad_vol_contrib(za[:, :, 1:], zb[:, :, 1:], zc[:, :, 1:], zd[:, :, 1:])
        - _quad_vol_contrib(za[:, :, :-1], zb[:, :, :-1], zc[:, :, :-1], zd[:, :, :-1])
    )
    assert np.all(vol > 0.5), "Invalid 3D hex cell volume"

    centers = 0.125 * (
        V[:-1, :-1, :-1] + V[1:, :-1, :-1] + V[:-1, 1:, :-1] + V[1:, 1:, :-1]
        + V[:-1, :-1, 1:] + V[1:, :-1, 1:] + V[:-1, 1:, 1:] + V[1:, 1:, 1:]
    )
    return {
        "nx": nx, "ny": ny, "nz": nz,
        "vol": vol, "centers": centers,
        "sx_area": sx_area, "sx_norm": sx_norm,
        "sy_area": sy_area, "sy_norm": sy_norm,
        "sz_area": sz_area, "sz_norm": sz_norm,
        "gcl_err": gcl_err,
    }


def _quirk_3d_dt(state: np.ndarray, mesh: dict, cfl: float, gas: IdealGas) -> float:
    rho = state[..., 0]
    u = state[..., 1] / rho
    v = state[..., 2] / rho
    w = state[..., 3] / rho
    p = (gas.gamma - 1.0) * (state[..., 4] - 0.5 * rho * (u * u + v * v + w * w))
    a = np.sqrt(gas.gamma * p / rho)
    # Opposing-face averaged wave-speed sum (3D analog of Eq. B.2)
    def _face_rate(norm_arr, area_arr, axis):
        if axis == 0:
            nm = 0.5 * (norm_arr[:-1] + norm_arr[1:])
            am = 0.5 * (area_arr[:-1] + area_arr[1:])
        elif axis == 1:
            nm = 0.5 * (norm_arr[:, :-1] + norm_arr[:, 1:])
            am = 0.5 * (area_arr[:, :-1] + area_arr[:, 1:])
        else:
            nm = 0.5 * (norm_arr[:, :, :-1] + norm_arr[:, :, 1:])
            am = 0.5 * (area_arr[:, :, :-1] + area_arr[:, :, 1:])
        un = u * nm[..., 0] + v * nm[..., 1] + w * nm[..., 2]
        return am * (np.abs(un) + a)
    lam_sum = _face_rate(mesh["sx_norm"], mesh["sx_area"], 0) + _face_rate(mesh["sy_norm"], mesh["sy_area"], 1) + _face_rate(mesh["sz_norm"], mesh["sz_area"], 2)
    return float(cfl * np.min(mesh["vol"] / np.maximum(lam_sum, 1e-30)))


def _reflect_3d(state_slice: np.ndarray, normal_slice: np.ndarray) -> np.ndarray:
    out = state_slice.copy()
    mn = out[..., 1] * normal_slice[..., 0] + out[..., 2] * normal_slice[..., 1] + out[..., 3] * normal_slice[..., 2]
    out[..., 1] -= 2.0 * mn * normal_slice[..., 0]
    out[..., 2] -= 2.0 * mn * normal_slice[..., 1]
    out[..., 3] -= 2.0 * mn * normal_slice[..., 2]
    return out


def run_part_3b(gas: IdealGas) -> dict[str, object]:
    print("\n=== PART 3B: 3D Entropy Closure & 3D Exact-GCL Quirk Duct (200x12x12) ===", flush=True)
    # 1) 3D Periodic semi-discrete entropy closure & rotational invariance on 16^3 smooth 3D wave
    n3 = 16
    h3 = 1.0 / n3
    c1 = (np.arange(n3) + 0.5) * h3
    X3, Y3, Z3 = np.meshgrid(c1, c1, c1, indexing="ij")
    rho3 = 1.0 + 0.2 * np.sin(2.0 * np.pi * (X3 + Y3 + Z3))
    u3 = 1.2 + 0.3 * np.cos(2.0 * np.pi * Y3) * np.sin(2.0 * np.pi * Z3)
    v3 = -0.8 + 0.25 * np.sin(2.0 * np.pi * X3) * np.cos(2.0 * np.pi * Z3)
    w3 = 0.6 + 0.2 * np.cos(2.0 * np.pi * X3) * np.sin(2.0 * np.pi * Y3)
    p3 = 1.0 + 0.15 * np.cos(2.0 * np.pi * (X3 - Y3 + Z3))
    gm1 = gas.gamma - 1.0
    st3 = np.stack([rho3, rho3 * u3, rho3 * v3, rho3 * w3, p3 / gm1 + 0.5 * rho3 * (u3**2 + v3**2 + w3**2)], axis=-1)

    def _rhs_3d_periodic(st_in: np.ndarray, tan_ang: float = 0.0):
        fx, chx = nb_unified_3d_flux(st_in, np.roll(st_in, -1, axis=0), np.array([1.0, 0.0, 0.0]), gas, q_aa=3.96, q_at=0.396, tangent_angle=tan_ang, return_channels=True)
        fy, chy = nb_unified_3d_flux(st_in, np.roll(st_in, -1, axis=1), np.array([0.0, 1.0, 0.0]), gas, q_aa=3.96, q_at=0.396, tangent_angle=tan_ang, return_channels=True)
        fz, chz = nb_unified_3d_flux(st_in, np.roll(st_in, -1, axis=2), np.array([0.0, 0.0, 1.0]), gas, q_aa=3.96, q_at=0.396, tangent_angle=tan_ang, return_channels=True)
        rhs = -(fx - np.roll(fx, 1, axis=0) + fy - np.roll(fy, 1, axis=1) + fz - np.roll(fz, 1, axis=2)) / h3
        # 3D entropy variables
        r_ = st_in[..., 0]
        u_, v_, w_ = st_in[..., 1] / r_, st_in[..., 2] / r_, st_in[..., 3] / r_
        v2_ = u_**2 + v_**2 + w_**2
        p_ = gm1 * (st_in[..., 4] - 0.5 * r_ * v2_)
        b_ = 0.5 * r_ / p_
        sig_ = np.log(p_) - gas.gamma * np.log(r_)
        wv = np.stack([(gas.gamma - sig_) / gm1 - b_ * v2_, 2.0 * b_ * u_, 2.0 * b_ * v_, 2.0 * b_ * w_, -2.0 * b_], axis=-1)
        g_rate = float(np.sum((h3**3) * np.sum(wv * rhs, axis=-1)))
        d_tot = float((h3**2) * (np.sum(chx["pi_bg"] + chx["pi_aa"] + chx["pi_at"]) + np.sum(chy["pi_bg"] + chy["pi_aa"] + chy["pi_at"]) + np.sum(chz["pi_bg"] + chz["pi_aa"] + chz["pi_at"])))
        eps = abs(g_rate + d_tot) / (abs(g_rate) + abs(d_tot) + 1e-30)
        return rhs, eps, float(min(np.min(chx["pi_at"]), np.min(chy["pi_at"]), np.min(chz["pi_at"])))

    r_ang0, eps3_0, minpi3 = _rhs_3d_periodic(st3, 0.0)
    r_ang1, eps3_1, _ = _rhs_3d_periodic(st3, 0.9137)
    rot_rhs_err = float(np.max(np.abs(r_ang1 - r_ang0)) / np.max(np.abs(r_ang0)))
    audit_3d = {"grid": "16^3", "eps_sd": eps3_0, "rot_invariance_rhs": rot_rhs_err, "min_pi_at": minpi3}
    print(f"  [3D Periodic 16^3] eps_SD={eps3_0:.2e}, rot_invariance_rhs={rot_rhs_err:.2e}, min_pi_at={minpi3:.2e}", flush=True)

    # 2) 3D Quirk Perturbed Duct (200x12x12, M=6 moving shock, tf=25.0 ~ 150 cells travel)
    nx, ny, nz = 200, 12, 12
    final_time = 25.0
    pre2, post2, shock_speed = moving_shock_states(6.0, gas)
    u_pre = np.array([pre2[0], pre2[0] * pre2[1], 0.0, 0.0, pre2[3] / gm1 + 0.5 * pre2[0] * pre2[1] ** 2], dtype=np.float64)
    u_post = np.array([post2[0], post2[0] * post2[1], 0.0, 0.0, post2[3] / gm1 + 0.5 * post2[0] * post2[1] ** 2], dtype=np.float64)

    jobs_3d = [
        (1e-3, "Roe-HH"),
        (1e-3, "Matrix ES-Roe"),
        (1e-3, "HLLEMCC"),
        (1e-3, "B_u"),
        (1e-3, "ES-Ac"),
        (1e-3, "ES-Ac(3x)"),
        (1e-6, "ES-Ac"),
    ]
    rows_3d = []
    for delta, sc in jobs_3d:
        mesh = build_quirk_3d_hex_mesh(nx=nx, ny=ny, nz=nz, delta=delta)
        x0 = 20.0
        st = np.where((mesh["centers"][..., 0] < x0)[..., None], u_post, u_pre).copy()
        cfl = 0.30 if sc in ("B_u", "ES-Ac", "ES-Ac(3x)") else 0.35
        t = 0.0
        steps = 0
        rejections = 0
        dt_try = None
        e_at_tot = 0.0
        status = "COMPLETED"
        t0 = time.perf_counter()
        vol5 = mesh["vol"][..., None]

        def _rhs_3d_quirk(st_in: np.ndarray, track_at: bool = False):
            # X-faces: left inflow (u_post), right outflow (st_in[-1])
            xl = np.empty((nx + 1, ny, nz, 5), dtype=np.float64)
            xr = np.empty((nx + 1, ny, nz, 5), dtype=np.float64)
            xl[0] = u_post
            xl[1:] = st_in
            xr[:-1] = st_in
            xr[-1] = st_in[-1]
            # Y-faces: slip walls at y=0, y=ny
            yl = np.empty((nx, ny + 1, nz, 5), dtype=np.float64)
            yr = np.empty((nx, ny + 1, nz, 5), dtype=np.float64)
            yl[:, 0] = _reflect_3d(st_in[:, 0], mesh["sy_norm"][:, 0])
            yl[:, 1:] = st_in
            yr[:, :-1] = st_in
            yr[:, -1] = _reflect_3d(st_in[:, -1], mesh["sy_norm"][:, -1])
            # Z-faces: periodic in z (or slip walls - slip walls match 3D square duct!)
            zl = np.empty((nx, ny, nz + 1, 5), dtype=np.float64)
            zr = np.empty((nx, ny, nz + 1, 5), dtype=np.float64)
            zl[:, :, 0] = _reflect_3d(st_in[:, :, 0], mesh["sz_norm"][:, :, 0])
            zl[:, :, 1:] = st_in
            zr[:, :, :-1] = st_in
            zr[:, :, -1] = _reflect_3d(st_in[:, :, -1], mesh["sz_norm"][:, :, -1])

            dot_at = 0.0
            if sc in ("B_u", "ES-Ac", "ES-Ac(3x)"):
                qat = 0.0 if sc == "B_u" else (1.188 if sc == "ES-Ac(3x)" else 0.396)
                if track_at:
                    fx, cx = nb_unified_3d_flux(xl, xr, mesh["sx_norm"], gas, q_aa=3.96, q_at=qat, return_channels=True)
                    fy, cy = nb_unified_3d_flux(yl, yr, mesh["sy_norm"], gas, q_aa=3.96, q_at=qat, return_channels=True)
                    fz, cz = nb_unified_3d_flux(zl, zr, mesh["sz_norm"], gas, q_aa=3.96, q_at=qat, return_channels=True)
                    dot_at = float(np.sum(mesh["sx_area"] * cx["pi_at"]) + np.sum(mesh["sy_area"] * cy["pi_at"]) + np.sum(mesh["sz_area"] * cz["pi_at"]))
                else:
                    fx = nb_unified_3d_flux(xl, xr, mesh["sx_norm"], gas, q_aa=3.96, q_at=qat)
                    fy = nb_unified_3d_flux(yl, yr, mesh["sy_norm"], gas, q_aa=3.96, q_at=qat)
                    fz = nb_unified_3d_flux(zl, zr, mesh["sz_norm"], gas, q_aa=3.96, q_at=qat)
            elif sc == "Roe-HH":
                fx = nb_roe_hh_3d_flux(xl, xr, mesh["sx_norm"], gas)
                fy = nb_roe_hh_3d_flux(yl, yr, mesh["sy_norm"], gas)
                fz = nb_roe_hh_3d_flux(zl, zr, mesh["sz_norm"], gas)
            elif sc == "Matrix ES-Roe":
                fx = nb_es_roe_3d_flux(xl, xr, mesh["sx_norm"], gas)
                fy = nb_es_roe_3d_flux(yl, yr, mesh["sy_norm"], gas)
                fz = nb_es_roe_3d_flux(zl, zr, mesh["sz_norm"], gas)
            elif sc == "HLLEMCC":
                fx = nb_hllemcc_3d_flux(xl, xr, mesh["sx_norm"], gas)
                fy = nb_hllemcc_3d_flux(yl, yr, mesh["sy_norm"], gas)
                fz = nb_hllemcc_3d_flux(zl, zr, mesh["sz_norm"], gas)
            else:
                raise ValueError(sc)

            fxa = fx * mesh["sx_area"][..., None]
            fya = fy * mesh["sy_area"][..., None]
            fza = fz * mesh["sz_area"][..., None]
            rhs = -(
                (fxa[1:] - fxa[:-1])
                + (fya[:, 1:] - fya[:, :-1])
                + (fza[:, :, 1:] - fza[:, :, :-1])
            ) / vol5
            return rhs, dot_at

        while t < final_time - 1e-12 and steps < 10000:
            dt_cap = min(_quirk_3d_dt(st, mesh, cfl, gas), final_time - t)
            dt = min(dt_cap, 0.25 * dt_cap) if dt_try is None else min(dt_cap, dt_try)
            accepted = False
            track = sc in ("ES-Ac", "ES-Ac(3x)")
            for _ in range(20):
                try:
                    r1, d1 = _rhs_3d_quirk(st, track)
                    u1 = st + dt * r1
                    if not _is_physical_3d(u1, gas.gamma):
                        dt *= 0.5
                        rejections += 1
                        continue
                    r2, d2 = _rhs_3d_quirk(u1, track)
                    u2 = 0.75 * st + 0.25 * (u1 + dt * r2)
                    if not _is_physical_3d(u2, gas.gamma):
                        dt *= 0.5
                        rejections += 1
                        continue
                    r3, d3 = _rhs_3d_quirk(u2, track)
                    u3 = (st + 2.0 * (u2 + dt * r3)) / 3.0
                    if not _is_physical_3d(u3, gas.gamma):
                        dt *= 0.5
                        rejections += 1
                        continue
                    st = u3
                    t += dt
                    steps += 1
                    dt_try = min(dt_cap, 1.25 * dt)
                    if track:
                        e_at_tot += dt * (d1 / 6.0 + d2 / 6.0 + 2.0 * d3 / 3.0)
                    accepted = True
                    break
                except Exception:
                    dt *= 0.5
                    rejections += 1
            if not accepted:
                status = "POSITIVITY_BREAKDOWN"
                break

        wall_s = time.perf_counter() - t0
        rho = st[..., 0]
        v_tr = st[..., 2] / rho
        w_tr = st[..., 3] / rho
        p = gm1 * (st[..., 4] - 0.5 * rho * ((st[..., 1] / rho) ** 2 + v_tr**2 + w_tr**2))
        # Transverse density span max_i (max_{j,k} rho - min_{j,k} rho)
        dyz_rho = float(np.max(np.max(rho, axis=(1, 2)) - np.min(rho, axis=(1, 2))))
        max_ut = float(np.max(np.hypot(v_tr, w_tr)))
        # Shock front position RMS & width across all (ny*nz) rays
        p_norm = (p - pre2[3]) / (post2[3] - pre2[3])
        x50s, ws = [], []
        xc = mesh["centers"][..., 0]
        for j in range(ny):
            for k in range(nz):
                pj = p_norm[:, j, k]
                xj = xc[:, j, k]
                c50 = np.flatnonzero((pj[:-1] - 0.5) * (pj[1:] - 0.5) <= 0.0)
                if c50.size == 0:
                    continue
                i50 = int(c50[np.argmax(np.abs(pj[c50 + 1] - pj[c50]))])
                d50 = pj[i50 + 1] - pj[i50]
                x50 = xj[i50] + (0.5 - pj[i50]) * (xj[i50 + 1] - xj[i50]) / d50 if d50 != 0 else xj[i50]
                x50s.append(float(x50))
                c90 = np.flatnonzero((pj[:-1] - 0.9) * (pj[1:] - 0.9) <= 0.0)
                c10 = np.flatnonzero((pj[:-1] - 0.1) * (pj[1:] - 0.1) <= 0.0)
                if c90.size > 0 and c10.size > 0:
                    i90 = int(c90[0])
                    i10 = int(c10[-1])
                    d90 = pj[i90 + 1] - pj[i90]
                    d10 = pj[i10 + 1] - pj[i10]
                    x90 = xj[i90] + (0.9 - pj[i90]) * (xj[i90 + 1] - xj[i90]) / d90 if d90 != 0 else xj[i90]
                    x10 = xj[i10] + (0.1 - pj[i10]) * (xj[i10 + 1] - xj[i10]) / d10 if d10 != 0 else xj[i10]
                    ws.append(abs(float(x10 - x90)))
        front_rms = float(np.std(np.asarray(x50s) - np.mean(x50s))) if len(x50s) > 4 else np.nan
        ws_mean = float(np.mean(ws)) if ws else np.nan

        if delta == 1e-3 and sc in ("Roe-HH", "Matrix ES-Roe", "HLLEMCC", "ES-Ac"):
            np.savez_compressed(
                OUT_DIR / f"quirk_3d_{sc.replace('-', '_').replace(' ', '_')}.npz",
                rho_mid_z=rho[:, :, nz // 2],
                rho_mid_y=rho[:, ny // 2, :],
                rho_shock_yz=rho[int(np.clip(round(np.mean(x50s)), 0, nx - 1)), :, :] if x50s else rho[170, :, :],
            )

        row = {
            "grid": f"{nx}x{ny}x{nz}",
            "delta": delta,
            "scheme": sc,
            "gcl_err": mesh["gcl_err"],
            "status": status,
            "steps": steps,
            "rejections": rejections,
            "wall_s": wall_s,
            "delta_yz_rho": dyz_rho,
            "max_u_perp": max_ut,
            "front_rms_cells": front_rms,
            "Ws_cells": ws_mean,
            "rho_min": float(np.min(rho)),
            "E_at": e_at_tot,
        }
        rows_3d.append(row)
        print(
            f"  [Quirk-3D dy={delta:.0e} {sc:14s}] {status:9s} st={steps:4d} ({wall_s:5.1f}s) "
            f"dyz_rho={dyz_rho:.3e} max|u_perp|={max_ut:.3e} RMS={front_rms:.3e} Ws={ws_mean:.2f} Eat={e_at_tot:.3e}",
            flush=True,
        )

    _write_csv(OUT_DIR / "part3b_quirk_3d.csv", rows_3d)
    return {"periodic_3d_audit": audit_3d, "quirk_3d": rows_3d}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-3a", action="store_true")
    parser.add_argument("--only-3b", action="store_true")
    args = parser.parse_args()
    t0 = time.perf_counter()
    gas = IdealGas(1.4)
    summary_path = OUT_DIR / "dim3_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if not args.only_3b:
        r3a = run_part_3a(gas)
        (OUT_DIR / "part3a_summary.json").write_text(json.dumps(r3a, indent=2), encoding="utf-8")
        summary["part3a"] = r3a
    if not args.only_3a:
        r3b = run_part_3b(gas)
        (OUT_DIR / "part3b_summary.json").write_text(json.dumps(r3b, indent=2), encoding="utf-8")
        summary["part3b"] = r3b
    summary["wall_total_s"] = time.perf_counter() - t0
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DIM3] DONE in {summary['wall_total_s']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
