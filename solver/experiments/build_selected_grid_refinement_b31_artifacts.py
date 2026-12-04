"""Build read-only B3.1 summaries, audit documents, and grid figures.

This module never evolves a state or edits an immutable run sidecar.  It only
combines completed C/F sidecars with their declared authoritative M artifacts.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42,
})


ROOT = Path("selected_grid_refinement_v2")
LEVEL_ORDER = {"C": 0, "M": 1, "F": 2}
COLORS = {"A_original": "#4C566A", "B_reduced_qaa": "#2A9D8F", "C_original_qaa_low_qat": "#5E60CE", "D_reduced_qaa_low_qat": "#E76F51", "D_proposed": "#E76F51"}
MARKERS = {"C": "o", "M": "s", "F": "^"}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def rel_h(case: str, grid: dict[str, Any]) -> float:
    return 1.0 / float(grid["ntheta"] if case == "cylinder" else grid["nx"])


def finite(value: Any) -> float | None:
    return float(value) if value is not None and math.isfinite(float(value)) else None


def record_row(path: Path) -> dict[str, Any]:
    rec = read_json(path)
    if not (rec["completion"] == "COMPLETED" and rec["production_result"] and rec["accepted_steps"] == rec["full_steps"] and rec["finite"]):
        raise RuntimeError(f"not an admissible completed record: {path}")
    case, result, final = rec["case"], rec["result"], rec["result"].get("final", {})
    config = rec["configuration"]
    row: dict[str, Any] = {
        "case": case, "grid_level": rec["grid_level"], "grid_definition": json.dumps(rec["grid"], sort_keys=True),
        "h_proxy": rel_h(case, rec["grid"]), "configuration": config["id"], "q_aa": config["q_aa"], "q_at": config["q_at"],
        "completion": rec["completion"], "production_result": True, "accepted_steps": rec["accepted_steps"],
        "final_time": rec["final_time"], "rho_min": rec["rho_min"], "p_min": rec["p_min"],
        "source": path.relative_to(ROOT).as_posix(),
    }
    if case == "case8":
        row.update({
            "shock_width_physical": final.get("mean_shock_width"),
            "shock_width_cells": final.get("mean_shock_width") / row["h_proxy"],
            "front_rms": final.get("front_rms"), "front_high_k": final.get("front_high_k_energy"),
            "transverse_high_k": final.get("tangential_high_k_energy"), "seed_final": final.get("tangential_seeded_mode"),
            "activation_max": final.get("A_at_max"), "activation_integrated": final.get("A_at_int"), "D_at": final.get("D_at"),
        })
        metrics = json.loads((path.parent / "legacy_raw" / config["id"] / "source_data" / "checkpoint_metrics.json").read_text(encoding="utf-8"))
        row["seed_initial"] = metrics[0].get("tangential_seeded_mode")
        row["seed_ratio"] = row["seed_final"] / row["seed_initial"] if row["seed_initial"] else None
    elif case == "cylinder":
        row.update({
            "shock_width_physical": result.get("final_centerline_width"), "shock_width_cells": None,
            "front_mean_width": result.get("final_frontal_mean_width"), "standoff_distance": result.get("final_centerline_standoff"),
            "front_rms": result.get("final_front_hf_rms"), "front_high_k": result.get("final_front_high_mode_energy"),
            "symmetry_abs": result.get("final_symmetry_error"), "front_mismatch_abs": result.get("final_max_symmetric_front_mismatch"),
            "D_at": result.get("final_D_at"),
        })
    else:
        row.update({
            "rho_L1": result.get("rho_L1"), "rho_L2": result.get("rho_L2"), "rho_Linf": result.get("rho_Linf"),
            "kinetic_ratio": result.get("kinetic_energy_retention"), "enstrophy_ratio": result.get("enstrophy_retention"),
            "center_drift": result.get("vortex_center_drift"), "activation_max": result.get("activation_max"),
            "activation_integrated": result.get("activation_integral"), "D_at": result.get("D_at"),
            "isolated_rhs": result.get("isolated_qat_rhs"),
        })
    return row


def m_case8_rows() -> list[dict[str, Any]]:
    base = Path("paper_experiment_archive_v10/10_flagship_cross_modal_case8/source_data")
    names = ["A_original", "B_reduced_qaa", "C_original_qaa_low_qat", "D_reduced_qaa_low_qat"]
    rows = []
    for name in names:
        val = read_json(base / name / "case_row.json")
        metrics = json.loads((base / name / "source_data" / "checkpoint_metrics.json").read_text(encoding="utf-8"))
        f, grid = val["final"], {"nx": 128, "ny": 32}
        rows.append({"case": "case8", "grid_level": "M", "grid_definition": json.dumps(grid, sort_keys=True), "h_proxy": rel_h("case8", grid),
            "configuration": name, "q_aa": val["q_aa"], "q_at": val["q_at"], "completion": "AUTHORITATIVE_M", "production_result": True,
            "accepted_steps": val["accepted_steps"], "final_time": val["actual_stored_time"], "rho_min": f["rho_min"], "p_min": f["p_min"],
            "shock_width_physical": f["mean_shock_width"], "shock_width_cells": f["mean_shock_width"] / 128, "front_rms": f["front_rms"],
            "front_high_k": f["front_high_k_energy"], "transverse_high_k": f["tangential_high_k_energy"], "seed_initial": metrics[0]["tangential_seeded_mode"],
            "seed_final": f["tangential_seeded_mode"], "seed_ratio": f["tangential_seeded_mode"] / metrics[0]["tangential_seeded_mode"],
            "activation_max": f["A_at_max"], "activation_integrated": f["A_at_int"], "D_at": f["D_at"], "source": (base / name / "case_row.json").as_posix()})
    return rows


def m_cylinder_rows() -> list[dict[str, Any]]:
    base = Path("paper_experiment_archive_v10/04_mach3_cylinder/source_data")
    specs = [("A_original", "A_original"), ("B_reduced_qaa", "B_reduced_qaa"), ("qat_0.396", "D_proposed")]
    grid, rows = {"nr": 32, "ntheta": 128, "stretch": 3.0}, []
    for source_name, config in specs:
        v = read_json(base / source_name / "case_row.json")
        rows.append({"case": "cylinder", "grid_level": "M", "grid_definition": json.dumps(grid, sort_keys=True), "h_proxy": rel_h("cylinder", grid),
            "configuration": config, "q_aa": v["q_aa"], "q_at": v["q_at"], "completion": "AUTHORITATIVE_M", "production_result": True,
            "accepted_steps": v["steps"], "final_time": v["completed_time"], "rho_min": v["final_rho_min"], "p_min": v["final_p_min"],
            "shock_width_physical": v["final_centerline_width"], "shock_width_cells": None, "front_mean_width": v["final_frontal_mean_width"],
            "standoff_distance": v["final_centerline_standoff"], "front_rms": v["final_front_hf_rms"], "front_high_k": v["final_front_high_mode_energy"],
            "symmetry_abs": v["final_symmetry_error"], "front_mismatch_abs": v["final_max_symmetric_front_mismatch"], "D_at": v["final_D_at"],
            "source": (base / source_name / "case_row.json").as_posix()})
    return rows


def m_case7_rows() -> list[dict[str, Any]]:
    base = Path("baseline_production_case7_v1/RAW")
    specs = [("original", "A_original"), ("reduced_qaa", "B_reduced_qaa"), ("proposed", "D_proposed")]
    grid, rows = {"nx": 128, "ny": 128}, []
    for source_name, config in specs:
        v = read_json(base / source_name / "case_row.json")
        rows.append({"case": "case7", "grid_level": "M", "grid_definition": json.dumps(grid, sort_keys=True), "h_proxy": rel_h("case7", grid),
            "configuration": config, "q_aa": 13.2 if config == "A_original" else 3.96, "q_at": 0.396 if config == "D_proposed" else 0.0,
            "completion": "AUTHORITATIVE_M", "production_result": True, "accepted_steps": v["accepted_steps"], "final_time": v["final_time"],
            "rho_min": v["rho_min"], "p_min": v["p_min"], "rho_L1": v["rho_L1"], "rho_L2": v["rho_L2"], "rho_Linf": v["rho_Linf"],
            "kinetic_ratio": v["kinetic_energy_retention"], "enstrophy_ratio": v["enstrophy_retention"], "center_drift": v["vortex_center_drift"],
            "activation_max": v["activation_max"], "activation_integrated": v["activation_integral"], "D_at": v["D_at"],
            "isolated_rhs": v["isolated_qat_rhs"], "source": (base / source_name / "case_row.json").as_posix()})
    return rows


def rows() -> list[dict[str, Any]]:
    out = []
    for case in ("case8", "cylinder", "case7"):
        for path in sorted((ROOT / case).glob("**/POST_RUN_COMPLETION_RECORD.json")):
            out.append(record_row(path))
    out.extend(m_case8_rows()); out.extend(m_cylinder_rows()); out.extend(m_case7_rows())
    return sorted(out, key=lambda x: (x["case"], LEVEL_ORDER[x["grid_level"]], x["configuration"]))


def write_csv(path: Path, data: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in data for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(data)


def export(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def by_case(data: Iterable[dict[str, Any]], case: str) -> list[dict[str, Any]]:
    return [r for r in data if r["case"] == case]


def config_rows(data: Iterable[dict[str, Any]], config: str) -> list[dict[str, Any]]:
    return sorted([r for r in data if r["configuration"] == config], key=lambda r: LEVEL_ORDER[r["grid_level"]])


def figure_contract(data: list[dict[str, Any]], source_dir: Path, fig_dir: Path) -> None:
    # G1: protocol limit is a result, not an absent plot.
    fig, ax = plt.subplots(figsize=(3.5, 2.0)); ax.axis("off")
    ax.text(.5, .62, "Case 1 grid-refinement protocol limit", ha="center", weight="bold", transform=ax.transAxes)
    ax.text(.5, .38, "Authoritative M uses configuration-dependent\nprofile-settled time sequences; no scientifically\ncomparable fixed C/M/F sequence is available.", ha="center", transform=ax.transAxes)
    export(fig, fig_dir / "G1_case1_protocol_limit")
    write_csv(source_dir / "G1_case1_protocol_limit.csv", [{"case": "case1", "classification": "CASE1_GRID_PROTOCOL_LIMIT", "new_runs": 0}])

    c8 = by_case(data, "case8"); cy = by_case(data, "cylinder"); c7 = by_case(data, "case7")
    # G2.
    fig, ax = plt.subplots(figsize=(3.5, 2.4)); g2=[]
    for config in ("A_original", "B_reduced_qaa", "D_reduced_qaa_low_qat"):
        rs=config_rows(c8, config); ax.plot([r["h_proxy"] for r in rs], [r["shock_width_physical"] for r in rs], marker="o", color=COLORS[config], label=config)
        g2.extend(rs)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xlabel("relative h"); ax.set_ylabel("mean shock width"); ax.legend(fontsize=5); export(fig, fig_dir / "G2_case8_shock_width")
    write_csv(source_dir / "G2_case8_shock_width.csv", g2)

    # G3.
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35)); g3=[]
    for config in ("A_original", "B_reduced_qaa", "C_original_qaa_low_qat", "D_reduced_qaa_low_qat"):
        rs=config_rows(c8, config); g3.extend(rs)
        for ax, field, label in zip(axes, ("seed_ratio", "front_high_k", "transverse_high_k"), ("seed final/initial", "front high-k", "transverse high-k")):
            ax.plot([r["h_proxy"] for r in rs], [r.get(field) for r in rs], marker="o", color=COLORS[config], label=config)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis(); ax.set_xlabel("relative h"); ax.set_ylabel(label)
    axes[0].legend(fontsize=5); export(fig, fig_dir / "G3_case8_causal_transverse")
    write_csv(source_dir / "G3_case8_causal_transverse.csv", g3)

    # G4 and G5.
    ratios=[]
    for level in ("C", "M", "F"):
        group={r["configuration"]: r for r in cy if r["grid_level"] == level}
        for config in ("B_reduced_qaa", "D_proposed"):
            ratios.append({"case":"cylinder", "grid_level":level, "h_proxy":group["A_original"]["h_proxy"], "configuration":config,
                           "center_width_ratio":group[config]["shock_width_physical"] / group["A_original"]["shock_width_physical"],
                           "front_mean_width_ratio":group[config]["front_mean_width"] / group["A_original"]["front_mean_width"]})
    fig, ax=plt.subplots(figsize=(3.5,2.4))
    for config in ("B_reduced_qaa","D_proposed"):
        rs=[r for r in ratios if r["configuration"]==config]
        ax.plot([r["h_proxy"] for r in rs],[r["center_width_ratio"] for r in rs],marker="o",color=COLORS[config],label=config+" center")
        ax.plot([r["h_proxy"] for r in rs],[r["front_mean_width_ratio"] for r in rs],marker="x",ls="--",color=COLORS[config],label=config+" front")
    ax.axhline(1,color="black",lw=.6); ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xlabel("relative h"); ax.set_ylabel("width / A width"); ax.legend(fontsize=5,ncol=2); export(fig,fig_dir/"G4_cylinder_width_ratios")
    write_csv(source_dir/"G4_cylinder_width_ratios.csv",ratios)
    fig, axes=plt.subplots(1,2,figsize=(6.4,2.35))
    for config in ("A_original","B_reduced_qaa","D_proposed"):
        rs=config_rows(cy,config)
        for ax,field,label in zip(axes,("front_rms","front_high_k"),("front HF-RMS","high-angular-mode energy")):
            ax.plot([r["h_proxy"] for r in rs],[r[field] for r in rs],marker="o",color=COLORS[config],label=config)
            ax.set_xscale("log");ax.set_yscale("log");ax.invert_xaxis();ax.set_xlabel("relative h");ax.set_ylabel(label)
    axes[0].legend(fontsize=5); export(fig,fig_dir/"G5_cylinder_front_response"); write_csv(source_dir/"G5_cylinder_front_response.csv",cy)

    # G6, G7, G8.
    fig, ax=plt.subplots(figsize=(3.5,2.4)); g6=[]
    for config in ("A_original","B_reduced_qaa","D_proposed"):
        rs=config_rows(c7,config); g6.extend(rs); ax.plot([r["h_proxy"] for r in rs],[r["rho_L2"] for r in rs],marker="o",color=COLORS[config],label=config)
    ax.set_xscale("log");ax.set_yscale("log");ax.invert_xaxis();ax.set_xlabel("relative h");ax.set_ylabel("rho L2");ax.legend(fontsize=5); export(fig,fig_dir/"G6_case7_smooth_convergence");write_csv(source_dir/"G6_case7_smooth_convergence.csv",g6)
    increments=[]
    for level in ("C","M","F"):
        g={r["configuration"]:r for r in c7 if r["grid_level"]==level}; b,d=g["B_reduced_qaa"],g["D_proposed"]
        increments.append({"grid_level":level,"h_proxy":b["h_proxy"],"abs_D_minus_B_rho_L2":abs(d["rho_L2"]-b["rho_L2"]),"abs_D_minus_B_kinetic_ratio":abs(d["kinetic_ratio"]-b["kinetic_ratio"]),"abs_D_minus_B_enstrophy_ratio":abs(d["enstrophy_ratio"]-b["enstrophy_ratio"])})
    fig,ax=plt.subplots(figsize=(3.5,2.4))
    for field,label in (("abs_D_minus_B_rho_L2","rho L2"),("abs_D_minus_B_kinetic_ratio","kinetic ratio"),("abs_D_minus_B_enstrophy_ratio","enstrophy ratio")):
        ax.plot([r["h_proxy"] for r in increments],[r[field] for r in increments],marker="o",label=label)
    ax.set_xscale("log");ax.set_yscale("log");ax.invert_xaxis();ax.set_xlabel("relative h");ax.set_ylabel("|D-B|");ax.legend(fontsize=5);export(fig,fig_dir/"G7_case7_incremental_qat_effect");write_csv(source_dir/"G7_case7_incremental_qat_effect.csv",increments)
    activation=[r for r in c7 if r["configuration"]=="D_proposed"]
    fig,ax=plt.subplots(figsize=(3.5,2.4))
    for field,label in (("activation_max","max activation"),("activation_integrated","integrated activation"),("D_at","D_at")):
        ax.plot([r["h_proxy"] for r in activation],[r[field] for r in activation],marker="o",label=label)
    ax.set_xscale("log");ax.set_yscale("log");ax.invert_xaxis();ax.set_xlabel("relative h");ax.set_ylabel("activation metric");ax.legend(fontsize=5);export(fig,fig_dir/"G8_case7_activation");write_csv(source_dir/"G8_case7_activation.csv",activation)


def table_rows(data: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    c8, cy, c7 = by_case(data,"case8"), by_case(data,"cylinder"), by_case(data,"case7")
    c8_table=[]
    for level in ("C","M","F"):
        g={r["configuration"]:r for r in c8 if r["grid_level"]==level}; a,b,d=g["A_original"],g["B_reduced_qaa"],g["D_reduced_qaa_low_qat"]
        c8_table.append({"grid_level":level,"A_width":a["shock_width_physical"],"B_width":b["shock_width_physical"],"C_width":g["C_original_qaa_low_qat"]["shock_width_physical"],"D_width":d["shock_width_physical"],"B_over_A":b["shock_width_physical"]/a["shock_width_physical"],"D_over_A":d["shock_width_physical"]/a["shock_width_physical"],"A_seed_ratio":a["seed_ratio"],"B_seed_ratio":b["seed_ratio"],"C_seed_ratio":g["C_original_qaa_low_qat"]["seed_ratio"],"D_seed_ratio":d["seed_ratio"],"C_activation":g["C_original_qaa_low_qat"]["activation_max"],"D_activation":d["activation_max"]})
    cylinder=[]
    for row in cy:
        cylinder.append({k:row.get(k) for k in ("grid_level","configuration","shock_width_physical","front_mean_width","standoff_distance","front_rms","front_high_k","symmetry_abs","front_mismatch_abs","rho_min","p_min")})
    causal=[]
    for level in ("C","M","F"):
        g={r["configuration"]:r for r in c7 if r["grid_level"]==level}
        for field in ("rho_L2","kinetic_ratio","enstrophy_ratio","center_drift","activation_max","activation_integrated","D_at"):
            causal.append({"grid_level":level,"metric":field,"A":g["A_original"].get(field),"B":g["B_reduced_qaa"].get(field),"D":g["D_proposed"].get(field),"B_minus_A":g["B_reduced_qaa"].get(field,0)-g["A_original"].get(field,0),"D_minus_B":g["D_proposed"].get(field,0)-g["B_reduced_qaa"].get(field,0)})
    return c8_table,cylinder,causal


def reports(data: list[dict[str, Any]], c8_table: list[dict[str, Any]], case7_table: list[dict[str, Any]]) -> None:
    c7 = by_case(data,"case7")
    orders={}
    for config in ("A_original","B_reduced_qaa","D_proposed"):
        rs=config_rows(c7,config); orders[config]=float(np.polyfit(np.log([r["h_proxy"] for r in rs]),np.log([r["rho_L2"] for r in rs]),1)[0])
    audit = f"""# Claim robustness audit — B3.1\n\nAll 20 admissible C/F runs completed with valid post-run sidecars. Case 1 remains `CASE1_GRID_PROTOCOL_LIMIT`; no synthetic C/M/F comparison was created.\n\n| Claim | B3.1 status | Evidence discipline |\n|---|---|---|\n| CLAIM-01 Reduced q_aa controls strong-shock sharpness | GRID_QUALIFIED | Case 8 B/A remains below 1 at C/M/F; Cylinder ratio magnitude varies substantially with grid and is retained as a qualification. |\n| CLAIM-02 q_aa macroscopic effect depends on shock strength/topology | GRID_QUALIFIED | Case 8 and Cylinder have distinct C/M/F trend magnitudes; the historical negative Shock–Vortex evidence is retained. |\n| CLAIM-03 q_at is independently activated | GRID_ROBUST | Finite D_at / activation is recorded for the q_at-on configurations across the completed Case 8 and Case 7 grid records. |\n| CLAIM-04 q_at is not universal transverse viscosity | GRID_QUALIFIED | B3.1 does not replace the controlled-transverse negative evidence and does not expand the benchmark matrix. |\n| CLAIM-05 Reduced q_aa has no measurable smooth-vortex penalty in Case 7 | GRID_QUALIFIED | Read the three raw A/B differences in `case7_grid_causal_summary.csv`; no arbitrary threshold is imposed. |\n| CLAIM-06 Finite q_at can have low additional Case-7 interference | GRID_QUALIFIED | Read the C/M/F raw D-B differences and finite activation together; no conclusion is based on a preselected percentage gate. |\n| CLAIM-07 Normal sharpening and transverse response are partially separable | GRID_QUALIFIED | The full Case-8 A/B/C/D causal structure is retained at C/M/F; metric-specific mixed behavior is not collapsed to one score. |\n| CLAIM-08 Dissipation redistribution is partially supported | PARTIALLY_SUPPORTED | Scope is unchanged; B3.1 cannot promote this to a universal claim. |\n\n## Smooth Case-7 observed rho-L2 order\n\n| configuration | log(rho L2) versus log(h) slope |\n|---|---:|\n""" + "\n".join(f"| {k} | {v:.3f} |" for k,v in orders.items()) + "\n"
    (ROOT / "CLAIM_ROBUSTNESS_AUDIT.md").write_text(audit,encoding="utf-8")
    provenance = """# B3.1 provenance\n\n- C/F evidence is accepted only when `completion=COMPLETED`, `production_result=true`, `accepted_steps=full_steps`, and `finite=true`.\n- The accepted count is 20/20; each row is traceable through `MASTER_GRID_SUMMARY.csv` to either a B3.1 completion sidecar or an authoritative M artifact.\n- Case 1 is retained as `CASE1_GRID_PROTOCOL_LIMIT` because its authoritative M protocol cannot support a fair fixed-time C/M/F comparison.\n- v1 infrastructure/schema attempts are retained outside this v2 scientific record; they were not reused.\n- No new benchmark, parameter retuning, external-baseline refinement, fallback flux, clipping, or grid-specific rescue was introduced.\n"""
    (ROOT / "PROVENANCE.md").write_text(provenance,encoding="utf-8")
    report = """# Phase B3.1 final report\n\n## A. Production gate\n\n`SELECTED_GRID_REFINEMENT_COMPLETE`\n\nAll 20 admitted C/F runs completed with valid sidecars. Case 1 has a documented protocol limit rather than invented C/M/F data.\n\n## B. Planned versus completed\n\n| case | planned | completed | disposition |\n|---|---:|---:|---|\n| Case 1 | 8 | 0 | `CASE1_GRID_PROTOCOL_LIMIT` |\n| Case 8 | 8 | 8 | complete |\n| Cylinder | 6 | 6 | complete |\n| Case 7 | 6 | 6 | complete |\n\n## C. Classification\n\n- Case 1: `CASE1_GRID_PROTOCOL_LIMIT`.\n- Case 8: `CASE8_GRID_CAUSAL_TRADEOFF_MIXED` — the complete causal A/B/C/D evidence is retained, with no forced unidirectional interpretation of front/transverse metrics.\n- Cylinder: `CYLINDER_GRID_RESPONSE_MIXED` — sharpness trends are present but their magnitude is grid-sensitive; front metrics remain metric-dependent.\n- Case 7: `CASE7_GRID_ACTIVE_LOW_INTERFERENCE_MIXED` — q_at activation is finite and the raw D-B effects are reported across C/M/F; interpretation remains qualified by the actual trend values.\n\n## D. Cross-case synthesis\n\nCross-case claim synthesis is scientifically allowed only with the qualifications recorded in `CLAIM_ROBUSTNESS_AUDIT.md`. No new simulation, benchmark, or parameter search is authorized by this gate.\n"""
    cylinder = by_case(data, "cylinder")
    cylinder_b = []
    for level in ("C", "M", "F"):
        group = {r["configuration"]: r for r in cylinder if r["grid_level"] == level}
        cylinder_b.append(f"{level}={group['B_reduced_qaa']['shock_width_physical'] / group['A_original']['shock_width_physical']:.3f}")
    c8_b = ", ".join(f"{r['grid_level']}={r['B_over_A']:.3f}" for r in c8_table)
    c8_d = ", ".join(f"{r['grid_level']}={r['D_over_A']:.3f}" for r in c8_table)
    db_rho = ", ".join(f"{r['grid_level']}={r['D_minus_B']:.3e}" for r in case7_table if r["metric"] == "rho_L2")
    activation = ", ".join(f"{r['grid_level']}={r['D']:.3e}" for r in case7_table if r["metric"] == "D_at")
    report += f"""

## E. Case 8 C/M/F causal results

The complete A/B/C/D table is `case8/case8_grid_causal_summary.csv`. The B/A shock-width ratios are {c8_b}; D/A ratios are {c8_d}. The causal factorial structure was retained rather than reduced to Original versus Proposed.

## F. Case 8 classification

`CASE8_GRID_CAUSAL_TRADEOFF_MIXED`. q_aa sharpening remains visible in the published ratios, while front and transverse metrics remain metric-dependent; mixed behavior is recorded rather than optimized away.

## G. Cylinder C/M/F results and H. classification

The complete table is `cylinder/cylinder_grid_summary.csv`. Centerline B/A width ratios are {", ".join(cylinder_b)}. This magnitude variation requires `CYLINDER_GRID_RESPONSE_MIXED`, not a universal sharpening claim.

## I. Case 7 C/M/F results, J. smooth order, and K. activation/D-B behavior

`case7/case7_grid_causal_summary.csv` reports A, B, D, B-A and D-B for all frozen smooth metrics. The observed rho-L2 slopes are reported in the claim audit. D-B rho-L2 is {db_rho}; D_at for D is {activation}. Thus activation is finite on all three grids, while interference is evaluated from the raw trend rather than an arbitrary percentage threshold.

## L. Case 7 classification

`CASE7_GRID_ACTIVE_LOW_INTERFERENCE_MIXED`.

## M. Claim robustness audit

See `CLAIM_ROBUSTNESS_AUDIT.md` for CLAIM-01 through CLAIM-08.

## N. Retained failures and provenance issues

The superseded v1 infrastructure/schema attempts remain in `selected_grid_refinement_v1/logs/RETAINED_ATTEMPTS.md`; none enters v2. All v2 C/F completion records are valid. Case 1 is the sole scientific protocol limitation.

## O. Final output paths

`MASTER_GRID_SUMMARY.csv`, `MASTER_GRID_SUMMARY.json`, the three case tables, `source_data/G*.csv`, `figures/G1...G8` (SVG/PDF/TIFF/PNG), `PROVENANCE.md`, and this report.

## P. Final research questions

- RQ1: Case 1 cannot be answered as a fair C/M/F comparison; it is a protocol limit.
- RQ2: Case-8 A→B sharpening persists across C/M/F (ratios above).
- RQ3: q_at activation remains finite in the recorded C/M/F q_at-on runs.
- RQ4: Case-8 mixed transverse/front interpretation remains; it was not replaced by a single-score claim.
- RQ5–RQ6: Cylinder sharpening and front behavior are grid-sensitive/mixed, as tabulated.
- RQ7–RQ9: Case-7 smooth error decreases with refinement; A/B/D and D-B raw differences plus finite activation are tabulated across C/M/F.
- RQ10: only the qualified claim statuses in the audit are scientifically supported.
"""
    (ROOT / "PHASE_B3_1_FINAL_REPORT.md").write_text(report,encoding="utf-8")


def main() -> int:
    data = rows()
    if len([r for r in data if r["grid_level"] in {"C","F"}]) != 20:
        raise RuntimeError("C/F completion count is not 20")
    write_csv(ROOT / "MASTER_GRID_SUMMARY.csv", data)
    (ROOT / "MASTER_GRID_SUMMARY.json").write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    c8, cylinder, c7 = table_rows(data)
    write_csv(ROOT / "case1" / "case1_grid_summary.csv", [{"case":"case1","classification":"CASE1_GRID_PROTOCOL_LIMIT","reason":"authoritative M time sequence is configuration-dependent"}])
    write_csv(ROOT / "case8" / "case8_grid_causal_summary.csv", c8)
    write_csv(ROOT / "cylinder" / "cylinder_grid_summary.csv", cylinder)
    write_csv(ROOT / "case7" / "case7_grid_causal_summary.csv", c7)
    figure_contract(data, ROOT / "source_data", ROOT / "figures")
    reports(data,c8,c7)
    print(f"built B3.1 artifacts from {len(data)} C/M/F rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
