"""Track B supplement runner for WP3B (2D high-Mach M=10,20 & Mach-10 DMR).

Supports two CLI phases so independent heavy DMR jobs can start immediately while B1.2a
calibrates TAV-Ac (M4-J) in parallel:
  --phase1 :
    - B4.4: 2D M=10, 20 HLLE, HLLEMCC (and TAV-Pr 3x / M4b_3x)
    - B1.2d (Group 3): DMR 480x120 M4b_3x (TAV-Pr 3x, c_tav = 0.5017894055556844)
    - B3.1: DMR 960x240 HLLEMCC & M4b_Beccantini (TAV-Pr 1x)
    - B4.3 (bonus): DMR 480x120 TeCNO2_Du_3x (q_at = 1.188)
  --phase2 : (reads c_tav_J_regime1 & c_tav_J_regime2 from wp2_tav_ac_supplement.json)
    - B1.2c: 2D M=10, 20 TAV_Ac_1x & TAV_Ac_3x
    - B1.2d (Groups 1 & 2): DMR 480x120 TAV_Ac_1x & TAV_Ac_3x
    - B3.1 (bonus): DMR 960x240 TAV_Ac_3x

All individual DMR runs are cached in ``outputs/dmr_cache/`` and merged cleanly into
``wp3b_part1c_2d_high_mach.csv``, ``wp3b_part2_dmr_m10_summary.csv``, and
``wp3b_part2_dmr_fields.npz`` while also writing immutable Track-B supplement JSONs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
    verify_numba_kernels,
)
from experiments.jcp_revision_v2.wp3_multidim_robustness.wp3b_high_mach_dmr.run_wp3b_high_mach_and_dmr import (
    OUT_DIR,
    _run_2d_high_mach_shock,
    _run_dmr_case,
)


WP2_SUPP_JSON = (
    ROOT / "experiments/jcp_revision_v2/wp2_matched_total_budget/outputs/wp2_tav_ac_supplement.json"
)
M4B_3X_COEFF = 0.5017894055556844  # Exact Regime II matched-budget c_tav from partA2_regime2_case8_3x_budget.csv


def _merge_part1c(new_rows: list[dict[str, object]]) -> None:
    p1c_csv = OUT_DIR / "wp3b_part1c_2d_high_mach.csv"
    existing = []
    if p1c_csv.exists():
        with p1c_csv.open("r", encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))
    by_key = {(float(r["mach"]), str(r["label"])): r for r in existing}
    for r in new_rows:
        by_key[(float(r["mach"]), str(r["label"]))] = r
    merged = sorted(by_key.values(), key=lambda r: (float(r["mach"]), str(r["label"])))
    fields = list(new_rows[0].keys()) if new_rows else list(merged[0].keys())
    with p1c_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(merged)


def _merge_dmr_all() -> list[dict[str, object]]:
    """Rebuild canonical wp3b_part2_dmr_m10_summary.csv & wp3b_part2_dmr_fields.npz from existing + cache."""
    cache_dir = OUT_DIR / "dmr_cache"
    summary_csv = OUT_DIR / "wp3b_part2_dmr_m10_summary.csv"
    fields_npz = OUT_DIR / "wp3b_part2_dmr_fields.npz"

    # Load existing rows & fields
    rows_by_key: dict[str, dict[str, object]] = {}
    fieldnames: list[str] = []
    if summary_csv.exists():
        with summary_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            for r in reader:
                ck = f"{r['nx']}x{r['ny']}_{r['label']}"
                rows_by_key[ck] = r

    fields_map: dict[str, np.ndarray] = {}
    if fields_npz.exists():
        z = np.load(fields_npz)
        for k in z.files:
            fields_map[k] = z[k]

    # Overlay everything in dmr_cache/
    for jp in sorted(cache_dir.glob("*.json")):
        ck = jp.stem
        row = json.loads(jp.read_text(encoding="utf-8"))
        if not fieldnames:
            fieldnames = list(row.keys())
        rows_by_key[ck] = row
        npzp = cache_dir / f"{ck}.npz"
        if npzp.exists():
            z = np.load(npzp)
            for fn in z.files:
                fields_map[f"{ck}__{fn}"] = z[fn]

    merged_rows = sorted(rows_by_key.values(), key=lambda r: (int(r["nx"]), str(r["label"])))
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(merged_rows)
    np.savez_compressed(fields_npz, **fields_map)
    return merged_rows


def _run_dmr_jobs_cached(jobs: list[dict[str, object]], max_workers: int) -> list[dict[str, object]]:
    cache_dir = OUT_DIR / "dmr_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_rows = []
    pending = []
    for j in jobs:
        ck = f"{j['nx']}x{j['ny']}_{j['label']}"
        jp = cache_dir / f"{ck}.json"
        npzp = cache_dir / f"{ck}.npz"
        if jp.exists() and npzp.exists():
            row = json.loads(jp.read_text(encoding="utf-8"))
            print(f"[WP3B-Supp] Cached DMR {ck}: {row['status']} steps={row['steps']}", flush=True)
            out_rows.append(row)
        else:
            pending.append(j)
    if pending:
        print(f"[WP3B-Supp] Launching {len(pending)} DMR runs (workers={min(max_workers, len(pending))})...", flush=True)
        with ProcessPoolExecutor(max_workers=min(max_workers, len(pending))) as ex:
            for fut in as_completed([ex.submit(_run_dmr_case, j) for j in pending]):
                item = fut.result()
                ck = str(item["key"])
                (cache_dir / f"{ck}.json").write_text(json.dumps(item["row"], indent=2), encoding="utf-8")
                arrs = {fn: item[fn] for fn in ("rho", "p", "cell_bg", "cell_aa", "cell_at", "zone_map") if fn in item}
                np.savez_compressed(cache_dir / f"{ck}.npz", **arrs)
                out_rows.append(item["row"])
    _merge_dmr_all()
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["1", "2", "merge"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    verify_numba_kernels()

    if args.phase == "1":
        # B4.4: 2D M=10, 20 HLLE, HLLEMCC, and M4b_3x (takes < 15s)
        jobs_1c = []
        for mach in (10.0, 20.0):
            jobs_1c.extend([
                {"mach": mach, "label": "HLLE", "kind": "hlle", "q_aa": 0.0, "q_at": 0.0},
                {"mach": mach, "label": "HLLEMCC", "kind": "hllemcc", "q_aa": 0.0, "q_at": 0.0},
                {"mach": mach, "label": "M4b_3x", "kind": "m4b", "q_aa": 3.96, "q_at": M4B_3X_COEFF},
            ])
        rows_1c = []
        with ProcessPoolExecutor(max_workers=min(6, len(jobs_1c))) as ex:
            for fut in as_completed([ex.submit(_run_2d_high_mach_shock, j) for j in jobs_1c]):
                rows_1c.append(fut.result())
        _merge_part1c(rows_1c)
        (OUT_DIR / "wp3b_phase1_2d_supplement.json").write_text(
            json.dumps(rows_1c, indent=2) + "\n", encoding="utf-8"
        )

        # Heavy DMR jobs independent of c_tav_J:
        #   - 960x240 M4b_Beccantini (B3.1)
        #   - 960x240 HLLEMCC (B3.1)
        #   - 480x120 TeCNO2_Du_3x (B4.3 bonus)
        #   - 480x120 M4b_3x (B1.2d Group 3)
        dmr_jobs_1 = [
            {"nx": 960, "ny": 240, "label": "M4b_Beccantini", "kind": "m4b", "q_aa": 3.96, "q_at": 0.1575, "cfl": 0.22},
            {"nx": 960, "ny": 240, "label": "HLLEMCC", "kind": "hllemcc", "q_aa": 0.0, "q_at": 0.0, "cfl": 0.35},
            {"nx": 480, "ny": 120, "label": "TeCNO2_Du_3x", "kind": "tecno2", "q_aa": 3.96, "q_at": 1.188, "cfl": 0.15},
            {"nx": 480, "ny": 120, "label": "M4b_3x", "kind": "m4b", "q_aa": 3.96, "q_at": M4B_3X_COEFF, "cfl": 0.20},
        ]
        rows_dmr_1 = _run_dmr_jobs_cached(dmr_jobs_1, max_workers=args.workers)
        (OUT_DIR / "wp3b_phase1_dmr_supplement.json").write_text(
            json.dumps(rows_dmr_1, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[WP3B Phase 1] COMPLETE in {time.perf_counter()-t0:.1f}s", flush=True)

    elif args.phase == "2":
        supp = json.loads(WP2_SUPP_JSON.read_text(encoding="utf-8"))
        c_i = float(supp["c_tav_J_regime1"])
        c_ii = float(supp["c_tav_J_regime2"])
        print(f"[WP3B Phase 2] Using calibrated TAV-Ac coeffs: c_I={c_i:.6f}, c_II={c_ii:.6f}", flush=True)

        # B1.2c: 2D M=10, 20 TAV_Ac_1x & TAV_Ac_3x
        jobs_1c = []
        for mach in (10.0, 20.0):
            jobs_1c.extend([
                {"mach": mach, "label": "TAV_Ac_1x", "kind": "m4j", "q_aa": 3.96, "q_at": c_i},
                {"mach": mach, "label": "TAV_Ac_3x", "kind": "m4j", "q_aa": 3.96, "q_at": c_ii},
            ])
        rows_1c = []
        with ProcessPoolExecutor(max_workers=4) as ex:
            for fut in as_completed([ex.submit(_run_2d_high_mach_shock, j) for j in jobs_1c]):
                rows_1c.append(fut.result())
        _merge_part1c(rows_1c)
        (OUT_DIR / "wp3b_phase2_2d_tav_ac.json").write_text(
            json.dumps(rows_1c, indent=2) + "\n", encoding="utf-8"
        )

        # B1.2d Groups 1 & 2 (480x120 TAV_Ac_1x, TAV_Ac_3x) + B3.1 bonus (960x240 TAV_Ac_3x)
        dmr_jobs_2 = [
            {"nx": 960, "ny": 240, "label": "TAV_Ac_3x", "kind": "m4j", "q_aa": 3.96, "q_at": c_ii, "cfl": 0.20},
            {"nx": 480, "ny": 120, "label": "TAV_Ac_1x", "kind": "m4j", "q_aa": 3.96, "q_at": c_i, "cfl": 0.22},
            {"nx": 480, "ny": 120, "label": "TAV_Ac_3x", "kind": "m4j", "q_aa": 3.96, "q_at": c_ii, "cfl": 0.20},
        ]
        rows_dmr_2 = _run_dmr_jobs_cached(dmr_jobs_2, max_workers=args.workers)
        (OUT_DIR / "wp3b_phase2_dmr_tav_ac.json").write_text(
            json.dumps(rows_dmr_2, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[WP3B Phase 2] COMPLETE in {time.perf_counter()-t0:.1f}s", flush=True)

    else:
        _merge_dmr_all()
        print("[WP3B Merge] Merged all cached DMR runs cleanly.", flush=True)


if __name__ == "__main__":
    main()
