"""B4.2: Zero-recompute offline DMR adaptive 4-zone mask verification.

Loads saved DMR fields from ``wp3b_part2_dmr_fields.npz`` (and any cached runs in
``dmr_cache/``), inspects where the apparent 4.353% ``at_share_smooth`` on 960x240 D_u
comes from under the original fixed-threshold mask, and recomputes disjoint 4-zone
shares using the adaptive tracked-front shock mask:
  - Track the rightmost shock front x_front(y) (p >= 15 crossing) and triple point y_tp.
  - Define the adaptive Mach-stem band around the tracked front |x - x_front(y)| <= 3*dx
    (also checking 4.5*dx sensitivity) for y <= y_tp + 1.5*dy, plus dilated 1-cell shock
    halo for face-to-cell allocation boundary cells (since cell_at allocates 50% of each
    shock-face dissipation to both adjacent cells).
  - Verify that the 4.353% smooth-zone artifact on 960x240 D_u is completely resolved and
    produce a clean CSV/JSON comparison table for Appendix C and Table 5a.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIELDS_NPZ = OUT_DIR / "wp3b_part2_dmr_fields.npz"


def dmr_shock_x(y: np.ndarray, t: float) -> np.ndarray:
    return (1.0 / 6.0) + (y + 20.0 * t) / np.sqrt(3.0)


def _dilate1(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def analyze_dmr_key(key: str, rho: np.ndarray, p: np.ndarray, cell_bg: np.ndarray, cell_aa: np.ndarray, cell_at: np.ndarray, zone_map_orig: np.ndarray) -> dict[str, object]:
    ny, nx = p.shape
    dx = 4.0 / nx
    dy = 1.0 / ny
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    final_time = 0.2

    # Original zone shares directly from saved zone_map (0=smooth, 1=oblique, 2=stem, 3=slip)
    def _shares_from_masks(arr: np.ndarray, m_obl: np.ndarray, m_stem: np.ndarray, m_slip: np.ndarray, m_sm: np.ndarray) -> dict[str, float]:
        tot = float(np.sum(arr))
        if tot <= 0.0:
            return {"oblique": 0.0, "stem": 0.0, "slip": 0.0, "smooth": 0.0}
        return {
            "oblique": float(np.sum(arr[m_obl]) / tot),
            "stem": float(np.sum(arr[m_stem]) / tot),
            "slip": float(np.sum(arr[m_slip]) / tot),
            "smooth": float(np.sum(arr[m_sm]) / tot),
        }

    orig_at = _shares_from_masks(
        cell_at, zone_map_orig == 1, zone_map_orig == 2, zone_map_orig == 3, zone_map_orig == 0
    )

    # Inspect where smooth cell_at actually lives in the original zone_map
    sm_orig = (zone_map_orig == 0)
    tot_at = float(np.sum(cell_at))
    sm_at_arr = cell_at * sm_orig
    top_flat = np.argsort(sm_at_arr.ravel())[-5:][::-1]
    top_smooth_cells = []
    for idx in top_flat:
        jj, ii = divmod(int(idx), nx)
        top_smooth_cells.append({
            "i": ii, "j": jj, "x": float(x[ii]), "y": float(y[jj]),
            "p": float(p[jj, ii]), "rho": float(rho[jj, ii]),
            "pct_of_total_at": 100.0 * float(cell_at[jj, ii]) / max(tot_at, 1e-30),
        })

    # Recompute pressure & density cell indicators directly from (p, rho)
    dp_x = np.zeros_like(p, dtype=np.float64)
    dp_y = np.zeros_like(p, dtype=np.float64)
    p64 = p.astype(np.float64)
    r64 = rho.astype(np.float64)
    dp_x[:, 1:-1] = np.maximum(
        np.abs(p64[:, 1:-1] - p64[:, :-2]) / (p64[:, 1:-1] + p64[:, :-2]),
        np.abs(p64[:, 2:] - p64[:, 1:-1]) / (p64[:, 2:] + p64[:, 1:-1]),
    )
    dp_x[:, 0] = np.abs(p64[:, 1] - p64[:, 0]) / (p64[:, 1] + p64[:, 0])
    dp_x[:, -1] = np.abs(p64[:, -1] - p64[:, -2]) / (p64[:, -1] + p64[:, -2])
    dp_y[1:-1, :] = np.maximum(
        np.abs(p64[1:-1, :] - p64[:-2, :]) / (p64[1:-1, :] + p64[:-2, :]),
        np.abs(p64[2:, :] - p64[1:-1, :]) / (p64[2:, :] + p64[1:-1, :]),
    )
    dp_y[0, :] = np.abs(p64[1, :] - p64[0, :]) / (p64[1, :] + p64[0, :])
    dp_y[-1, :] = np.abs(p64[-1, :] - p64[-2, :]) / (p64[-1, :] + p64[-2, :])
    dp_ind = np.maximum(dp_x, dp_y)

    dr_x = np.zeros_like(r64)
    dr_y = np.zeros_like(r64)
    dr_x[:, 1:-1] = np.maximum(
        np.abs(r64[:, 1:-1] - r64[:, :-2]) / (r64[:, 1:-1] + r64[:, :-2]),
        np.abs(r64[:, 2:] - r64[:, 1:-1]) / (r64[:, 2:] + r64[:, 1:-1]),
    )
    dr_y[1:-1, :] = np.maximum(
        np.abs(r64[1:-1, :] - r64[:-2, :]) / (r64[1:-1, :] + r64[:-2, :]),
        np.abs(r64[2:, :] - r64[1:-1, :]) / (r64[2:, :] + r64[1:-1, :]),
    )
    dr_ind = np.maximum(dr_x, dr_y)

    # Track rightmost shock front x_front(y) where p >= 15.0
    x_front = np.full(ny, np.nan)
    for j in range(ny):
        idx = np.flatnonzero(p64[j] >= 15.0)
        if idx.size > 0:
            i_r = int(idx[-1])
            if i_r + 1 < nx and p64[j, i_r] > p64[j, i_r + 1]:
                frac = (15.0 - p64[j, i_r]) / (p64[j, i_r + 1] - p64[j, i_r])
                x_front[j] = x[i_r] + frac * dx
            else:
                x_front[j] = x[i_r]

    x_inc = dmr_shock_x(y, final_time)
    ahead = np.isfinite(x_front) & ((x_front - x_inc) > 2.5 * dx)
    tp_rows = np.flatnonzero(ahead)
    y_tp = float(y[int(tp_rows[-1])]) if tp_rows.size > 0 else 0.56

    # Check how much of original smooth cell_at lies:
    # (1) inside adaptive stem band |x - x_front(y)| <= 3*dx (y <= y_tp + 1.5*dy)
    # (2) inside 1-cell dilated shock halo (face-to-cell allocation boundary of dp_ind >= 0.04)
    # (3) inside low-dp shock shoulder (0.01 <= dp_ind < 0.04)
    stem_band_3dx = (
        (y[:, None] <= y_tp + 1.5 * dy)
        & np.isfinite(x_front[:, None])
        & (np.abs(x[None, :] - np.nan_to_num(x_front[:, None], nan=-10.0)) <= 3.0 * dx)
    )
    stem_band_45dx = (
        (y[:, None] <= y_tp + 1.5 * dy)
        & np.isfinite(x_front[:, None])
        & (np.abs(x[None, :] - np.nan_to_num(x_front[:, None], nan=-10.0)) <= 4.5 * dx)
    )
    shock_core = dp_ind >= 0.04
    shock_dil1 = _dilate1(shock_core)

    # Adaptive 4-zone mask A (tracked front +-3dx unconditionally assigned to stem + dilated shock halo for oblique)
    # Specifically:
    #   - Adaptive stem: (y <= y_tp + 1.5*dy) & |x - x_front(y)| <= 3*dx  (covers kinked stem + immediate pre/post shock shoulder)
    #   - Adaptive oblique: (shock_core | (shock_dil1 & (dp_ind >= 0.01)) | (dp_ind >= 0.02)) & (~mask_stem)
    #   Wait: let's evaluate TWO clean definitions so Appendix C is 100% transparent:
    #   (i)  Strict tracked-front +-3dx stem (no dp_ind cutoff inside stem band) + original dp_ind>=0.04 oblique
    #   (ii) Adaptive tracked-front +-3dx stem + 1-cell face-allocation halo on shock_core (dp_ind>=0.04)
    m_stem_a = stem_band_3dx
    m_obl_a = shock_core & (~m_stem_a)
    m_slip_a = (zone_map_orig == 3) & (~m_stem_a) & (~m_obl_a)
    m_sm_a = (~m_stem_a) & (~m_obl_a) & (~m_slip_a)
    adap_a_at = _shares_from_masks(cell_at, m_obl_a, m_stem_a, m_slip_a, m_sm_a)
    adap_a_bg = _shares_from_masks(cell_bg, m_obl_a, m_stem_a, m_slip_a, m_sm_a)

    # Definition B: tracked-front +-3dx stem OR (shock_core & stem_band_45dx), plus 1-cell shock halo for face allocation
    m_stem_b = stem_band_3dx | (shock_dil1 & stem_band_45dx)
    m_obl_b = shock_dil1 & (~m_stem_b)
    m_slip_b = (zone_map_orig == 3) & (~m_stem_b) & (~m_obl_b)
    m_sm_b = (~m_stem_b) & (~m_obl_b) & (~m_slip_b)
    adap_b_at = _shares_from_masks(cell_at, m_obl_b, m_stem_b, m_slip_b, m_sm_b)
    adap_b_bg = _shares_from_masks(cell_bg, m_obl_b, m_stem_b, m_slip_b, m_sm_b)

    # Also check how much of orig_smooth was in stem_band_3dx vs shock_dil1 vs elsewhere (e.g. near top boundary y=1!)
    sm_tot = float(np.sum(sm_at_arr))
    sm_in_stem3 = float(np.sum(sm_at_arr[stem_band_3dx])) / max(sm_tot, 1e-30)
    sm_in_dil1 = float(np.sum(sm_at_arr[shock_dil1])) / max(sm_tot, 1e-30)
    sm_at_top_row = float(np.sum(sm_at_arr[-2:, :])) / max(sm_tot, 1e-30)
    sm_at_bot_row = float(np.sum(sm_at_arr[:2, :])) / max(sm_tot, 1e-30)

    return {
        "key": key,
        "nx": nx,
        "ny": ny,
        "y_tp": y_tp,
        "orig_at_oblique": orig_at["oblique"],
        "orig_at_stem": orig_at["stem"],
        "orig_at_slip": orig_at["slip"],
        "orig_at_smooth": orig_at["smooth"],
        "adap3dx_at_oblique": adap_a_at["oblique"],
        "adap3dx_at_stem": adap_a_at["stem"],
        "adap3dx_at_slip": adap_a_at["slip"],
        "adap3dx_at_smooth": adap_a_at["smooth"],
        "adap3dx_halo_at_oblique": adap_b_at["oblique"],
        "adap3dx_halo_at_stem": adap_b_at["stem"],
        "adap3dx_halo_at_slip": adap_b_at["slip"],
        "adap3dx_halo_at_smooth": adap_b_at["smooth"],
        "adap3dx_halo_bg_slip": adap_b_bg["slip"],
        "orig_smooth_frac_in_stem3dx": sm_in_stem3,
        "orig_smooth_frac_in_shock_dil1": sm_in_dil1,
        "orig_smooth_frac_in_top2rows": sm_at_top_row,
        "orig_smooth_frac_in_bot2rows": sm_at_bot_row,
        "top_smooth_cells": top_smooth_cells,
    }


def main() -> None:
    z = np.load(FIELDS_NPZ)
    keys = sorted({k.split("__")[0] for k in z.files if k.endswith("__cell_at")})
    results = []
    for key in keys:
        if f"{key}__zone_map" not in z.files:
            continue
        cat = z[f"{key}__cell_at"]
        if float(np.sum(cat)) <= 0.0:
            continue
        res = analyze_dmr_key(
            key,
            z[f"{key}__rho"],
            z[f"{key}__p"],
            z[f"{key}__cell_bg"],
            z[f"{key}__cell_aa"],
            cat,
            z[f"{key}__zone_map"],
        )
        results.append(res)
        print(
            f"[B4.2] {key:24s} | orig smooth={100*res['orig_at_smooth']:6.3f}% "
            f"| adap(+-3dx) smooth={100*res['adap3dx_at_smooth']:6.3f}% "
            f"| adap(+-3dx+1halo) smooth={100*res['adap3dx_halo_at_smooth']:6.3f}% "
            f"(obl={100*res['adap3dx_halo_at_oblique']:.2f}%, stem={100*res['adap3dx_halo_at_stem']:.2f}%, slip={100*res['adap3dx_halo_at_slip']:.3f}%)",
            flush=True,
        )
        print(
            f"       orig_smooth anatomy: stem3dx={100*res['orig_smooth_frac_in_stem3dx']:.1f}%, "
            f"dil1={100*res['orig_smooth_frac_in_shock_dil1']:.1f}%, "
            f"top2={100*res['orig_smooth_frac_in_top2rows']:.1f}%, bot2={100*res['orig_smooth_frac_in_bot2rows']:.1f}% | "
            f"top1=({res['top_smooth_cells'][0]['x']:.3f},{res['top_smooth_cells'][0]['y']:.3f}, {res['top_smooth_cells'][0]['pct_of_total_at']:.3f}%)",
            flush=True,
        )

    flat_rows = [{k: v for k, v in r.items() if k != "top_smooth_cells"} for r in results]
    with (OUT_DIR / "b4_2_dmr_adaptive_mask_audit.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_rows)
    (OUT_DIR / "b4_2_dmr_adaptive_mask_audit.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[B4.2] Saved -> {OUT_DIR / 'b4_2_dmr_adaptive_mask_audit.csv'}", flush=True)


if __name__ == "__main__":
    main()
