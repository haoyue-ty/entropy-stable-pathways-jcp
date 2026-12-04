"""B1.2a + B1.2b incremental runner for TAV-Ac (M4-J / classical_tav_ns_acoustic).

Reuses the exact frozen Case 8 & periodic isentropic vortex runners from
``run_wp2_matched_budget.py`` without rerunning the 10 already-verified methods:
  1. Verifies fused evaluator equivalence (< 1e-12) across all 10 methods including TAV-Ac.
  2. Calibrates TAV-Ac on MCS-6 (Case 8) in Regime I (matching ES-Ac 1x E_tan) and
     Regime II (matching ES-Ac 3x E_tan) in parallel.
  3. Transfers the Regime-I calibrated c_tav_J^(I) with zero recalibration to the
     64x64 smooth periodic isentropic vortex (t_f = 10.0) to measure parasitic leakage.
  4. Saves dedicated provenance JSON + NPZ and idempotently merges TAV-Ac rows into
     the WP2 canonical CSV/NPZ/JSON outputs.
"""
from __future__ import annotations

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.jcp_revision_v2.wp2_matched_total_budget.run_wp2_matched_budget import (
    OUT_DIR,
    _strip_arrays,
    _write_csv,
    calibrate_case8_method,
    run_vortex_leakage,
    verify_fused_equivalence,
)
from solver.core.euler import IdealGas, conservative_to_primitive


METHOD = "classical_tav_ns_acoustic"
ANCHOR_AFTER = "classical_tav_ns_pressure"


def _read_csv(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _insert_or_replace(
    rows: list[dict[str, object]],
    new_row: dict[str, object],
    *,
    key: str = "label",
    after: str = ANCHOR_AFTER,
) -> list[dict[str, object]]:
    filtered = [r for r in rows if str(r.get(key, "")) != str(new_row[key])]
    idx = next((i for i, r in enumerate(filtered) if str(r.get(key, "")) == after), len(filtered) - 1)
    filtered.insert(idx + 1, new_row)
    return filtered


def main() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t_start = time.perf_counter()

    verify_fused_equivalence()

    rows_a1 = _read_csv(OUT_DIR / "partA1_regime1_case8_matched_budget.csv")
    rows_a2 = _read_csv(OUT_DIR / "partA2_regime2_case8_3x_budget.csv")
    rows_b = _read_csv(OUT_DIR / "partB_vortex_leakage_audit.csv")

    m1_i = next(r for r in rows_a1 if r["label"] == "acoustic_es")
    m1_ii = next(r for r in rows_a2 if r["label"] == "acoustic_es")
    m1_v = next(r for r in rows_b if r["label"] == "acoustic_es")

    e_tan_star_i = float(m1_i["E_tan"])
    e_tot_star_i = float(m1_i["E_total"])
    e_tan_star_ii = float(m1_ii["E_tan"])
    e_tot_star_ii = float(m1_ii["E_total"])
    ref_v_tan = float(m1_v["E_tan_abs"])

    print(
        f"[B1.2a] Calibrating {METHOD} (TAV-Ac / M4-J) in parallel for Regime I "
        f"(target E_tan={e_tan_star_i:.6e}) and Regime II (target E_tan={e_tan_star_ii:.6e})...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        f_i = pool.submit(calibrate_case8_method, METHOD, "E_tan", e_tan_star_i, 0.25, tol_rel=0.005)
        f_ii = pool.submit(calibrate_case8_method, METHOD, "E_tan", e_tan_star_ii, 0.80, tol_rel=0.005)
        res_i = f_i.result()
        res_ii = f_ii.result()

    c_i = float(res_i["strength"])
    c_ii = float(res_ii["strength"])
    print(
        f"  [Reg I ] {METHOD} c_tav_J={c_i:.6f} E_tot={res_i['E_total']:.6f} "
        f"E_tan={res_i['E_tan']:.6e} loc={res_i['front_localization_abs']*100:.3f}% "
        f"neg={res_i['neg_face_event_fraction']*100:.3f}% W_s={res_i['shock_width']:.5f} "
        f"RMS={res_i['front_rms']:.6f} HF={res_i['front_high_k']:.4e}",
        flush=True,
    )
    print(
        f"  [Reg II] {METHOD} c_tav_J={c_ii:.6f} E_tot={res_ii['E_total']:.6f} "
        f"E_tan={res_ii['E_tan']:.6e} loc={res_ii['front_localization_abs']*100:.3f}% "
        f"neg={res_ii['neg_face_event_fraction']*100:.3f}% W_s={res_ii['shock_width']:.5f} "
        f"RMS={res_ii['front_rms']:.6f} HF={res_ii['front_high_k']:.4e}",
        flush=True,
    )

    print(f"[B1.2b] Running zero-recalibration 64x64 vortex leakage with c_tav_J^(I)={c_i:.6f}...", flush=True)
    res_v = run_vortex_leakage(METHOD, c_i)
    res_v["label"] = METHOD
    res_v["leakage_ratio_vs_acoustic"] = float(res_v["E_tan_abs"]) / max(ref_v_tan, 1.0e-30)
    print(
        f"  [Vortex] {METHOD} E_tan={res_v['E_tan']:.6e} E_tot={res_v['E_total']:.6f} "
        f"ratio_vs_ES_Ac={res_v['leakage_ratio_vs_acoustic']:.4f}x "
        f"L1={res_v['L1_density']:.6f} neg={res_v['neg_face_fraction']*100:.3f}%",
        flush=True,
    )

    # Prepare rows matching exact schema of partA1, partA2, partB
    row_i = _strip_arrays(res_i)
    row_i["label"] = METHOD
    row_i["E_total_rel_diff_pct"] = 100.0 * (float(res_i["E_total"]) - e_tot_star_i) / e_tot_star_i
    row_i["E_tan_rel_diff_pct"] = 100.0 * (float(res_i["E_tan"]) - e_tan_star_i) / e_tan_star_i

    row_ii = _strip_arrays(res_ii)
    row_ii["label"] = METHOD
    row_ii["E_total_rel_diff_pct"] = 100.0 * (float(res_ii["E_total"]) - e_tot_star_ii) / e_tot_star_ii
    row_ii["E_tan_rel_diff_pct"] = 100.0 * (float(res_ii["E_tan"]) - e_tan_star_ii) / e_tan_star_ii

    # Save dedicated supplement provenance
    supp = {
        "method": METHOD,
        "formal_abbrev": "TAV-Ac",
        "reviewer_tag": "M4-J",
        "c_tav_J_regime1": c_i,
        "c_tav_J_regime2": c_ii,
        "regime1": row_i,
        "regime2": row_ii,
        "vortex_leakage": res_v,
        "wall_s": time.perf_counter() - t_start,
    }
    (OUT_DIR / "wp2_tav_ac_supplement.json").write_text(
        json.dumps(supp, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Save cell map separately AND merge into partA1_cell_maps.npz
    pi_map_i = np.asarray(res_i["cell_map"])
    rho_map_i = conservative_to_primitive(np.asarray(res_i["final_state"]), IdealGas())[..., 0]
    pi_map_ii = np.asarray(res_ii["cell_map"])
    rho_map_ii = conservative_to_primitive(np.asarray(res_ii["final_state"]), IdealGas())[..., 0]
    np.savez_compressed(
        OUT_DIR / "partA1_tav_ac_cell_map.npz",
        pi_tan_reg1=pi_map_i,
        rho_reg1=rho_map_i,
        pi_tan_reg2=pi_map_ii,
        rho_reg2=rho_map_ii,
    )
    existing_maps = dict(np.load(OUT_DIR / "partA1_cell_maps.npz"))
    existing_maps[f"pi_tan_{METHOD}"] = pi_map_i
    existing_maps[f"rho_{METHOD}"] = rho_map_i
    np.savez_compressed(OUT_DIR / "partA1_cell_maps.npz", **existing_maps)

    # Merge into canonical WP2 CSVs and summary JSON
    merged_a1 = _insert_or_replace(rows_a1, row_i)
    merged_a2 = _insert_or_replace(rows_a2, row_ii)
    merged_b = _insert_or_replace(rows_b, res_v)
    _write_csv(OUT_DIR / "partA1_regime1_case8_matched_budget.csv", merged_a1)
    _write_csv(OUT_DIR / "partA2_regime2_case8_3x_budget.csv", merged_a2)
    _write_csv(OUT_DIR / "partB_vortex_leakage_audit.csv", merged_b)

    summary_path = OUT_DIR / "wp2_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["regime1"] = _insert_or_replace(summary["regime1"], row_i)
    summary["regime2"] = _insert_or_replace(summary["regime2"], row_ii)
    summary["vortex_leakage"] = _insert_or_replace(summary["vortex_leakage"], res_v)
    summary["tav_ac_supplement_wall_s"] = supp["wall_s"]
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"[B1.2a+b] COMPLETE in {supp['wall_s']:.1f}s -> {OUT_DIR / 'wp2_tav_ac_supplement.json'}", flush=True)


if __name__ == "__main__":
    main()
