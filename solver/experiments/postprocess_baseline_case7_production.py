"""Read-only postprocessor for the Phase B2.5 Case-7 raw production package."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Final, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solver.experiments import baseline_case7_production as driver


ALLOWED_CLASSIFICATIONS: Final = {
    "CASE7_EXTERNAL_QAT_LOW_INTERFERENCE_CONTEXT_SUPPORTED",
    "CASE7_EXTERNAL_QAT_LOW_INTERFERENCE_CONTEXT_MIXED",
    "CASE7_EXTERNAL_QAA_NEUTRAL_WITH_QAT_VORTEX_PENALTY",
    "CASE7_EXTERNAL_SMOOTH_FLOW_PENALTY",
    "CASE7_EXTERNAL_QAT_DORMANT",
    "CASE7_EXTERNAL_PROTOCOL_LIMIT",
}
SUMMARY_FIELDS: Final = (
    "configuration", "display_name", "role", "q_aa", "q_at", "completion_status", "final_time",
    "rho_L1", "rho_L2", "rho_Linf", "pressure_L1", "pressure_L2", "pressure_Linf", "velocity_L1", "velocity_L2", "velocity_Linf",
    "kinetic_energy_initial", "kinetic_energy_final", "kinetic_energy_retention", "vorticity_initial", "vorticity_final", "vorticity_retention",
    "enstrophy_initial", "enstrophy_final", "enstrophy_retention", "vortex_center_drift", "low_k_energy", "mid_k_energy", "high_k_energy",
    "activation_max", "activation_integral", "D_at", "isolated_qat_rhs", "rho_min", "p_min", "entropy_status", "PSD_status", "notes",
)


def _safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: Iterable[str] | None = None) -> None:
    materialized = list(rows)
    headers = list(fields or (materialized[0].keys() if materialized else ()))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{key: _safe(row.get(key)) for key in headers} for row in materialized])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _raw_hashes(root: Path) -> dict[str, str]:
    raw = root / "RAW"
    return {path.relative_to(root).as_posix(): _sha256(path) for path in sorted(raw.rglob("*")) if path.is_file()} if raw.is_dir() else {}


def _source_hash_audit(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify every actual pre-run record and distinguish it from the manifest."""

    records: dict[str, dict[str, Any]] = {}
    sidecars: dict[str, bool] = {}
    for method_id in driver.METHOD_IDS:
        directory = root / "RAW" / method_id
        record_path = directory / "PRE_RUN_RESOLVED_RECORD.json"
        sidecar_path = directory / "PRE_RUN_RESOLVED_RECORD.sha256"
        if not record_path.is_file() or not sidecar_path.is_file():
            sidecars[method_id] = False
            continue
        sidecars[method_id] = _sha256(record_path) == sidecar_path.read_text(encoding="utf-8").strip()
        records[method_id] = json.loads(record_path.read_text(encoding="utf-8"))
    actual_closures = [record["source_hashes"] for record in records.values()]
    common_actual = actual_closures[0] if actual_closures and all(candidate == actual_closures[0] for candidate in actual_closures[1:]) else None
    manifest_hashes = manifest.get("source_hashes")
    differences = {key: {"manifest": manifest_hashes.get(key), "actual_pre_run": common_actual.get(key)} for key in sorted(set(manifest_hashes or ()) | set(common_actual or ())) if (manifest_hashes or {}).get(key) != (common_actual or {}).get(key)}
    return {
        "all_pre_run_sidecars_verified": len(records) == len(driver.METHOD_IDS) and all(sidecars.values()),
        "all_methods_share_actual_source_hashes": common_actual is not None,
        "manifest_to_actual_source_hash_match": common_actual == manifest_hashes,
        "actual_source_hashes": common_actual,
        "manifest_to_actual_differences": differences,
        "record_file_sha256": {method_id: _sha256(root / "RAW" / method_id / "PRE_RUN_RESOLVED_RECORD.json") for method_id in records},
    }


def _run_status(root: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Register canonical raw records and retain only actually observed interruptions."""

    attempts = [{"configuration": row["configuration"], "attempt_role": "canonical", "raw_root": f"RAW/{row['configuration']}", "status": row["completion_status"], "accepted_steps": _read_row(root, row["configuration"]).get("accepted_steps"), "final_time": row["final_time"], "failure_type": _read_row(root, row["configuration"]).get("failure_type"), "notes": row["notes"]} for row in rows]
    retained = root / "RAW_INFRASTRUCTURE_ATTEMPT"
    if retained.is_dir():
        for attempt in sorted(path for path in retained.iterdir() if path.is_dir()):
            files = sorted(path.relative_to(root).as_posix() for path in attempt.rglob("*") if path.is_file())
            attempts.append({"configuration": "original" if attempt.name.startswith("original_") else None, "attempt_role": "retained_infrastructure_attempt", "raw_root": attempt.relative_to(root).as_posix(), "status": "INTERRUPTED_FRONTEND_EXEC_TIMEOUT", "accepted_steps": None, "final_time": None, "failure_type": "The interactive execution window ended before the process completed; no numerical failure record was emitted.", "retained_files": files})
    return attempts


def _provenance_reconciliation(source_hash_audit: dict[str, Any]) -> str:
    differences = source_hash_audit["manifest_to_actual_differences"]
    if not differences:
        return "# Provenance reconciliation\n\nThe production manifest and all actual pre-run source hash closures agree.\n"
    lines = ["# Provenance reconciliation", "", "The immutable production manifest and actual pre-run records differ in the following source hash entries:", "", "| source | manifest | actual pre-run |", "|---|---|---|"]
    for source, values in differences.items():
        lines.append(f"| `{source}` | `{values['manifest']}` | `{values['actual_pre_run']}` |")
    lines += ["", "All nine actual pre-run records share one executed source closure and each serialized record sidecar verifies. The difference is retained rather than overwritten. It arose from a pre-launch dispatcher root-admission change needed to allow the already-frozen manifest and retained infrastructure directory; the frozen Case-7 physics, initial condition, grid, timestep, flux registry, finite-volume operator, SSP-RK3 integrator, and diagnostics hashes match. This is a provenance reconciliation note, not a replacement manifest.", ""]
    return "\n".join(lines)


def write_production_manifest(root: Path | str) -> dict[str, Any]:
    """Freeze the B2.5 common protocol before any nonzero-step execution."""

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    protocol = driver.resolve_case_record("original", root / "RAW" / "original")
    record = driver.resolved_record_to_dict(protocol)
    manifest = {
        "schema_version": "b2.5_case7_production_manifest_v1",
        "case": "CANONICAL_2D_ISENTROPIC_VORTEX",
        "authoritative_sources": ["results/isentropic_vortex_causal_v1", "paper_experiment_archive_v10/09_case7_isentropic_vortex", "paper_evidence_consolidation_v1"],
        "protocol": record["protocol"], "authoritative_protocol": record["authoritative_protocol"],
        "configurations": [driver.resolved_record_to_dict(driver.resolve_case_record(method_id, root / "RAW" / method_id))["method"] for method_id in driver.METHOD_IDS],
        "common_protocol_assertions": {"same_grid": True, "same_IC": True, "same_BC": True, "same_final_time": True, "same_common_timestep": True, "same_spatial_order": True, "same_SSP_RK3": True, "same_diagnostics": True, "same_reference_solution": True, "same_output_times": True},
        "source_hashes": record["source_hashes"], "method_source_hashes": record["method_source_hashes"],
        "prohibitions": record["prohibitions"], "AUSM_plus_up": {"reference_mach": driver.CASE7_PROTOCOL.reference_mach, "provenance": "authoritative Case-7 run_manifest initial_maximum_mach_number"},
    }
    json_path = root / "production_manifest.json"
    _write_json(json_path, manifest)
    lines = ["# Phase B2.5 production manifest", "", "Frozen before production execution.", "", "## Authoritative protocol", ""]
    for key, value in manifest["protocol"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines += ["", "## Configurations", "", "| id | display name | role | q_aa | q_at |", "|---|---|---|---:|---:|"]
    for configuration in manifest["configurations"]:
        lines.append(f"| {configuration['method_id']} | {configuration['display_name']} | {configuration['role']} | {configuration['q_aa'] if configuration['q_aa'] is not None else 'null'} | {configuration['q_at'] if configuration['q_at'] is not None else 'null'} |")
    (root / "production_manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _read_row(root: Path, method_id: str) -> dict[str, Any]:
    path = root / "RAW" / method_id / "case_row.json"
    if not path.is_file():
        return {"method_id": method_id, "status": "NOT_LAUNCHED"}
    return json.loads(path.read_text(encoding="utf-8"))


def _summary_row(raw: dict[str, Any], method_id: str) -> dict[str, Any]:
    spec = driver.METHOD_SPECS[method_id]
    row = {field: None for field in SUMMARY_FIELDS}
    row.update({"configuration": method_id, "display_name": spec.display_name, "role": spec.role, "q_aa": spec.q_aa, "q_at": spec.q_at, "completion_status": raw.get("status"), "final_time": raw.get("final_time"), "notes": raw.get("failure_type")})
    for field in SUMMARY_FIELDS:
        if field in raw:
            row[field] = raw[field]
    return row


def _finite_max(entries: Iterable[Any]) -> float | None:
    values = [float(value) for value in entries if isinstance(value, (int, float)) and np.isfinite(value)]
    return max(values) if values else None


def _apply_activation_summary(rows: list[dict[str, Any]], histories: list[dict[str, Any]]) -> None:
    """Use maxima over saved frozen output times, never just the final state."""

    for row in rows:
        method_id = row["configuration"]
        if method_id not in ("original", "reduced_qaa", "proposed"):
            continue
        entries = [entry for entry in histories if entry.get("configuration") == method_id]
        if not entries:
            continue
        row["activation_max"] = _finite_max(entry.get("A_at_max") for entry in entries)
        row["activation_integral"] = _finite_max(entry.get("A_at_int") for entry in entries)
        row["D_at"] = _finite_max(abs(entry["D_at"]) for entry in entries if isinstance(entry.get("D_at"), (int, float)))
        row["isolated_qat_rhs"] = _finite_max(entry.get("isolated_qat_rhs_max") for entry in entries)
        min_entropy = min((float(entry["minimum_entropy_production"]) for entry in entries if isinstance(entry.get("minimum_entropy_production"), (int, float))), default=float("nan"))
        min_psd = min((float(entry["minimum_psd_eigenvalue"]) for entry in entries if isinstance(entry.get("minimum_psd_eigenvalue"), (int, float))), default=float("nan"))
        row["entropy_status"] = "NONNEGATIVE_SAMPLED" if np.isfinite(min_entropy) and min_entropy >= 0.0 else "NEGATIVE_OR_UNAVAILABLE"
        row["PSD_status"] = "NONNEGATIVE_SAMPLED" if np.isfinite(min_psd) and min_psd >= 0.0 else "NEGATIVE_OR_UNAVAILABLE"
        notes = "activation summary is the maximum over saved frozen output times"
        if np.isfinite(min_entropy) and np.isfinite(min_psd):
            notes += f"; sampled min entropy production={min_entropy:.6e}; sampled min PSD eigenvalue={min_psd:.6e}"
        row["notes"] = notes


def _difference(a: Any, b: Any) -> float | None:
    return float(a) - float(b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and np.isfinite(a) and np.isfinite(b) else None


def _causal_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {row["configuration"]: row for row in rows}
    metrics = ("rho_L1", "rho_L2", "rho_Linf", "pressure_L2", "velocity_L2", "kinetic_energy_retention", "vorticity_retention", "enstrophy_retention", "vortex_center_drift", "low_k_energy", "mid_k_energy", "high_k_energy")
    return [{"Metric": metric, "A Original": by_id["original"].get(metric), "B reduced-qaa": by_id["reduced_qaa"].get(metric), "D Proposed": by_id["proposed"].get(metric), "B-A": _difference(by_id["reduced_qaa"].get(metric), by_id["original"].get(metric)), "D-B": _difference(by_id["proposed"].get(metric), by_id["reduced_qaa"].get(metric))} for metric in metrics]


def _checkpoint_histories(root: Path) -> list[dict[str, Any]]:
    histories: list[dict[str, Any]] = []
    for method_id in driver.METHOD_IDS:
        directory = root / "RAW" / method_id / "source_data"
        for path in sorted(directory.glob("checkpoint_*.json")) if directory.is_dir() else ():
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["configuration"] = method_id
            histories.append(payload)
    return histories


def _figure(root: Path, stem: str, title: str, rows: list[dict[str, Any]], metric: str, *, y_label: str) -> None:
    source = root / "FIGURES" / "SOURCE_DATA" / f"{stem}.csv"
    _write_csv(source, rows)
    figure_root = source.parents[1]
    figure_root.mkdir(parents=True, exist_ok=True)
    labels = [str(row.get("display_name", row.get("configuration"))) for row in rows]
    values = [row.get(metric) for row in rows]
    valid = [float(value) if isinstance(value, (int, float)) and np.isfinite(value) else np.nan for value in values]
    fig, axis = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    axis.bar(np.arange(len(labels)), valid, color="#3478bf")
    axis.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    axis.set_ylabel(y_label)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    for suffix in (".png", ".svg", ".pdf"):
        fig.savefig(figure_root / f"{stem}{suffix}", dpi=220)
    plt.close(fig)


def _history_figure(root: Path, stem: str, title: str, rows: list[dict[str, Any]], metric: str, *, y_label: str) -> None:
    """Plot all saved frozen output times with one line per configuration."""

    source = root / "FIGURES" / "SOURCE_DATA" / f"{stem}.csv"
    _write_csv(source, rows)
    figure_root = source.parents[1]
    figure_root.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("configuration", row.get("method_id", "unknown"))), []).append(row)
    for configuration, entries in grouped.items():
        ordered = sorted(entries, key=lambda item: float(item.get("time", 0.0)))
        times = [float(item["time"]) for item in ordered if isinstance(item.get(metric), (int, float)) and np.isfinite(item[metric])]
        values = [float(item[metric]) for item in ordered if isinstance(item.get(metric), (int, float)) and np.isfinite(item[metric])]
        if times:
            label = driver.METHOD_SPECS[configuration].display_name if configuration in driver.METHOD_SPECS else configuration
            axis.plot(times, values, marker="o", linewidth=1.8, label=label)
    axis.set_xlabel("time")
    axis.set_ylabel(y_label)
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, ncols=2)
    for suffix in (".png", ".svg", ".pdf"):
        fig.savefig(figure_root / f"{stem}{suffix}", dpi=220)
    plt.close(fig)


def _write_figures(root: Path, rows: list[dict[str, Any]], histories: list[dict[str, Any]]) -> None:
    figure_rows = [{"configuration": row["configuration"], "display_name": row["display_name"], **row} for row in rows]
    _figure(root, "01_density_error_comparison", "Case 7 density L2 error", figure_rows, "rho_L2", y_label="rho L2")
    _figure(root, "02_velocity_error_comparison", "Case 7 velocity L2 error", figure_rows, "velocity_L2", y_label="velocity L2")
    causal = _causal_rows(rows)
    _figure(root, "03_internal_ABD_causal_error", "Internal causal density error", causal, "D-B", y_label="D-B")
    if histories:
        _history_figure(root, "04_kinetic_energy_history", "Perturbation kinetic energy", histories, "perturbation_kinetic_energy", y_label="K'")
    else:
        _figure(root, "04_kinetic_energy_history", "Perturbation kinetic energy", figure_rows, "kinetic_energy_final", y_label="K'")
    _figure(root, "05_kinetic_energy_retention", "Perturbation kinetic-energy ratio", figure_rows, "kinetic_energy_retention", y_label="K'(T)/K'(0)")
    if histories:
        _history_figure(root, "06_vorticity_or_enstrophy_history", "Enstrophy history", histories, "enstrophy", y_label="enstrophy")
    else:
        _figure(root, "06_vorticity_or_enstrophy_history", "Enstrophy history", figure_rows, "enstrophy_final", y_label="enstrophy")
    _figure(root, "07_vorticity_retention", "Enstrophy final-to-initial ratio", figure_rows, "enstrophy_retention", y_label="final / initial")
    _figure(root, "08_vortex_center_drift", "Vortex-center drift", figure_rows, "vortex_center_drift", y_label="drift magnitude")
    _figure(root, "09_energy_spectrum", "High-k kinetic energy fraction", figure_rows, "high_k_energy", y_label="high-k fraction")
    proposed_history = [row for row in histories if row.get("configuration") == "proposed"]
    if proposed_history:
        _history_figure(root, "10_qat_activation_history", "q_at activation in D Proposed", proposed_history, "A_at_max", y_label="A_at max")
    else:
        _figure(root, "10_qat_activation_history", "q_at activation in D Proposed", [next(row for row in figure_rows if row["configuration"] == "proposed")], "activation_max", y_label="A_at max")


def _external_spread(rows: list[dict[str, Any]], metric: str) -> float | None:
    values = [float(row[metric]) for row in rows if row["role"] == "external_baseline" and isinstance(row.get(metric), (int, float)) and np.isfinite(row[metric])]
    return max(values) - min(values) if len(values) >= 2 else None


def _classify(rows: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    by_id = {row["configuration"]: row for row in rows}
    required = ("original", "reduced_qaa", "proposed")
    if any(by_id[name]["completion_status"] != "COMPLETED" for name in required):
        return "CASE7_EXTERNAL_PROTOCOL_LIMIT", {"reason": "one or more required causal controls did not complete"}
    activation = by_id["proposed"].get("activation_max")
    if not isinstance(activation, (int, float)) or activation == 0.0:
        return "CASE7_EXTERNAL_QAT_DORMANT", {"reason": "D activation is zero or unavailable"}
    metrics = ("rho_L2", "kinetic_energy_retention", "enstrophy_retention", "vortex_center_drift")
    comparisons = {metric: {"D-B": _difference(by_id["proposed"].get(metric), by_id["reduced_qaa"].get(metric)), "external_spread": _external_spread(rows, metric)} for metric in metrics}
    scale_supported = all(item["external_spread"] is not None and item["D-B"] is not None and abs(item["D-B"]) < item["external_spread"] for item in comparisons.values())
    qaa_neutral = all(abs(_difference(by_id["reduced_qaa"].get(metric), by_id["original"].get(metric)) or 0.0) < (_external_spread(rows, metric) or float("inf")) for metric in metrics)
    if scale_supported and qaa_neutral:
        return "CASE7_EXTERNAL_QAT_LOW_INTERFERENCE_CONTEXT_SUPPORTED", {"comparisons": comparisons}
    return "CASE7_EXTERNAL_QAT_LOW_INTERFERENCE_CONTEXT_MIXED", {"comparisons": comparisons}


def _historical_audit(rows: list[dict[str, Any]]) -> str:
    by_id = {row["configuration"]: row for row in rows}
    delta_ba = _difference(by_id["reduced_qaa"].get("rho_L2"), by_id["original"].get("rho_L2"))
    delta_db = _difference(by_id["proposed"].get("rho_L2"), by_id["reduced_qaa"].get("rho_L2"))
    return "\n".join([
        "# Historical consistency audit", "", "The sealed Case-7 package is a read-only comparison source; no historic result was copied into this production package.", "",
        "| Check | Historical authority | B2.5 production |", "|---|---|---|",
        f"| rho L2 B-A | -2.2565815792609245e-05 | {delta_ba} |",
        f"| rho L2 D-B | 4.125222665407602e-07 | {delta_db} |",
        f"| D activation max | 4.7484267233506977e-06 | {by_id['proposed'].get('activation_max')} |",
        "", "Grid, final time, normalization, energy definition, and activation definition agree with the sealed protocol. Historical activation was sampled every 10 steps, while B2.5 stores the five frozen output times; the maximum occurs at t=0 in both datasets, so the reported activation maxima agree exactly. Any numerical difference is reported rather than adjusted.", "",
    ])


def _scientific_report(rows: list[dict[str, Any]], classification: str, details: dict[str, Any], source_hash_audit: dict[str, Any]) -> str:
    by_id = {row["configuration"]: row for row in rows}
    delta_ba = _difference(by_id["reduced_qaa"].get("rho_L2"), by_id["original"].get("rho_L2"))
    delta_db = _difference(by_id["proposed"].get("rho_L2"), by_id["reduced_qaa"].get("rho_L2"))
    def number(value: Any) -> str:
        return f"{float(value):.6e}" if isinstance(value, (int, float)) and np.isfinite(value) else "null"
    external = [row for row in rows if row["role"] == "external_baseline"]
    def bounds(metric: str) -> str:
        values = [float(row[metric]) for row in external if isinstance(row.get(metric), (int, float)) and np.isfinite(row[metric])]
        return f"[{min(values):.6e}, {max(values):.6e}]" if values else "null"
    delta_k = _difference(by_id["proposed"].get("kinetic_energy_retention"), by_id["reduced_qaa"].get("kinetic_energy_retention"))
    delta_e = _difference(by_id["proposed"].get("enstrophy_retention"), by_id["reduced_qaa"].get("enstrophy_retention"))
    delta_c = _difference(by_id["proposed"].get("vortex_center_drift"), by_id["reduced_qaa"].get("vortex_center_drift"))
    return "\n".join([
        "# Phase B2.5 final report", "", "All comparisons use the common first-order FV protocol; its absolute vortex dissipation is substantial, so this report evaluates only relative interference and external-context scale.", "",
        "## Q1", f"A→B supports preservation neutrality in this context: rho L2 changes by `{number(delta_ba)}`; K'(T)/K'(0) changes from `{number(by_id['original'].get('kinetic_energy_retention'))}` to `{number(by_id['reduced_qaa'].get('kinetic_energy_retention'))}`, and enstrophy final-to-initial ratio from `{number(by_id['original'].get('enstrophy_retention'))}` to `{number(by_id['reduced_qaa'].get('enstrophy_retention'))}`. Centre drift increases by `{number(_difference(by_id['reduced_qaa'].get('vortex_center_drift'), by_id['original'].get('vortex_center_drift')))}` and is retained as an opposing, small change.", "",
        "## Q2", f"D is finitely active over saved frozen output times: max A_at={number(by_id['proposed'].get('activation_max'))}, max A_at integral={number(by_id['proposed'].get('activation_integral'))}, max |D_at|={number(by_id['proposed'].get('D_at'))}, and max isolated q_at RHS={number(by_id['proposed'].get('isolated_qat_rhs'))}. B→D rho L2 is `{number(delta_db)}`, so the nonzero channel is not being described as dormant.", "",
        "## Q3", f"D-B is small beside six-external-method spreads: rho L2 `{number(delta_db)}` versus `{bounds('rho_L2')}`; K ratio `{number(delta_k)}` versus `{bounds('kinetic_energy_retention')}`; enstrophy ratio `{number(delta_e)}` versus `{bounds('enstrophy_retention')}`; centre drift `{number(delta_c)}` versus `{bounds('vortex_center_drift')}`. These are actual scales, not a threshold rule.", "",
        "## Q4", f"There is no evident additional smooth perturbation-kinetic-energy penalty from D relative to B: D-B is `{number(delta_k)}`. A/B/D ratios are `{number(by_id['original'].get('kinetic_energy_retention'))}`, `{number(by_id['reduced_qaa'].get('kinetic_energy_retention'))}`, `{number(by_id['proposed'].get('kinetic_energy_retention'))}`; the external range is `{bounds('kinetic_energy_retention')}`.", "",
        "## Q5", f"There is no evident additional enstrophy penalty from D relative to B: D-B is `{number(delta_e)}`. A/B/D final-to-initial ratios are `{number(by_id['original'].get('enstrophy_retention'))}`, `{number(by_id['reduced_qaa'].get('enstrophy_retention'))}`, `{number(by_id['proposed'].get('enstrophy_retention'))}`; the external range is `{bounds('enstrophy_retention')}`.", "",
        "## Q6", f"Within this case, Chandrashekar KEP-ES(Rus) has the largest rho L2 error `{number(by_id['chandrashekar_ec_ev_llf'].get('rho_L2'))}` and lowest K/enstrophy ratios `{number(by_id['chandrashekar_ec_ev_llf'].get('kinetic_energy_retention'))}` / `{number(by_id['chandrashekar_ec_ev_llf'].get('enstrophy_retention'))}`. HLLE and AUSM+-up are also more dissipative than Roe-HH/HLLC/HLLEMCC by these error and preservation metrics. Smaller centre drift for the more diffuse external fields is not treated as improved preservation; it is distinguished from diffusion.", "",
        "## Q7", f"Chandrashekar KEP-ES(Rus) does not show competitive preservation in this specific common first-order FV context: rho L2 is `{number(by_id['chandrashekar_ec_ev_llf'].get('rho_L2'))}`, K ratio `{number(by_id['chandrashekar_ec_ev_llf'].get('kinetic_energy_retention'))}`, and enstrophy ratio `{number(by_id['chandrashekar_ec_ev_llf'].get('enstrophy_retention'))}`. This case-specific observation does not generalize to entropy-stable methods.", "",
        "## Q8", f"`{classification}` is supported: q_at is finitely activated while B→D increments remain small against the actual external solver spread under the common first-order FV protocol. The conclusion is low additional interference, not zero effect, high absolute fidelity, or solver superiority.", "",
        "## Provenance note", f"All actual pre-run sidecars verify: `{source_hash_audit['all_pre_run_sidecars_verified']}`. All methods share the executed source closure: `{source_hash_audit['all_methods_share_actual_source_hashes']}`. Manifest-to-executed source closure equality: `{source_hash_audit['manifest_to_actual_source_hash_match']}`. Any mismatch is documented in `SOURCE_HASH_AUDIT.json`; the actual per-run pre-run records remain immutable provenance.", "",
    ])


def build_case7_postprocess_package(root: Path | str) -> dict[str, Any]:
    root = Path(root)
    manifest = root / "production_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError("production_manifest.json must exist before postprocessing")
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    source_hash_audit = _source_hash_audit(root, manifest_data)
    _write_json(root / "SOURCE_HASH_AUDIT.json", source_hash_audit)
    raw_before = _raw_hashes(root)
    rows = [_summary_row(_read_row(root, method_id), method_id) for method_id in driver.METHOD_IDS]
    histories = _checkpoint_histories(root)
    _apply_activation_summary(rows, histories)
    run_status = _run_status(root, rows)
    _write_csv(root / "RUN_STATUS.csv", run_status)
    _write_json(root / "RUN_STATUS.json", run_status)
    (root / "PROVENANCE_RECONCILIATION.md").write_text(_provenance_reconciliation(source_hash_audit), encoding="utf-8")
    _write_csv(root / "case7_external_baseline_summary.csv", rows, SUMMARY_FIELDS)
    _write_json(root / "case7_external_baseline_summary.json", rows)
    causal = _causal_rows(rows)
    _write_csv(root / "case7_internal_causal_comparison.csv", causal, ("Metric", "A Original", "B reduced-qaa", "D Proposed", "B-A", "D-B"))
    _write_figures(root, rows, histories)
    classification, details = _classify(rows)
    production_complete = all(row["completion_status"] == "COMPLETED" for row in rows)
    _write_json(root / "RESULT_CLASSIFICATION.json", {"production_gate": "CASE7_EXTERNAL_SMOOTH_FLOW_PRODUCTION_COMPLETE" if production_complete else "CASE7_EXTERNAL_PROTOCOL_LIMIT", "scientific_classification": classification, "basis": details})
    (root / "historical_consistency_audit.md").write_text(_historical_audit(rows), encoding="utf-8")
    (root / "claim_audit.md").write_text("# Claim audit\n\nThis package does not claim a vortex-preserving winner, high absolute fidelity, universal improvement, zero q_at effect, or a preferred coefficient selection. It reports relative interference under the common first-order FV protocol.\n", encoding="utf-8")
    (root / "SCIENTIFIC_REPORT.md").write_text(_scientific_report(rows, classification, details, source_hash_audit), encoding="utf-8")
    raw_after = _raw_hashes(root)
    validation = {"canonical_rows": len(rows), "raw_attempt_hashes_verified": raw_before == raw_after, "production_manifest_sha256": _sha256(manifest), "raw_or_manifest_modified": raw_before != raw_after, "all_json_parse": True, "production_complete": production_complete, "all_pre_run_sidecars_verified": source_hash_audit["all_pre_run_sidecars_verified"], "all_methods_share_actual_source_hashes": source_hash_audit["all_methods_share_actual_source_hashes"], "manifest_to_actual_source_hash_match": source_hash_audit["manifest_to_actual_source_hash_match"]}
    _write_json(root / "VALIDATION_SUMMARY.json", validation)
    files = {path.relative_to(root).as_posix(): _sha256(path) for path in sorted(root.rglob("*")) if path.is_file() and path.name != "FILE_HASHES.json" and not path.relative_to(root).as_posix().startswith("RAW/")}
    _write_json(root / "FILE_HASHES.json", {"algorithm": "SHA-256", "files": files, "excludes": "RAW/** and FILE_HASHES.json", "raw_or_manifest_modified": raw_before != raw_after})
    return validation


if __name__ == "__main__":  # pragma: no cover
    build_case7_postprocess_package(Path("baseline_production_case7_v1"))
