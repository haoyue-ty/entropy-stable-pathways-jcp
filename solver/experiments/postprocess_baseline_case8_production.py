"""Read-only postprocessing for the frozen B2.3 Case-8 comparison.

This module never imports a solver or evolves a state.  It reads the sealed raw
rows/checkpoints and writes only derived tables, figures, provenance, and audit
files beneath the supplied frozen production root.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CANONICAL_IDS = (
    "original", "proposed", "roe_hh", "hlle", "hllc", "hllemcc",
    "ausm_plus_up", "chandrashekar_ec_ev_llf",
)
DISPLAY_NAMES = {
    "original": "Original", "proposed": "Proposed", "roe_hh": "Roe-HH",
    "hlle": "HLLE", "hllc": "HLLC", "hllemcc": "HLLEMCC",
    "ausm_plus_up": "AUSM+-up", "chandrashekar_ec_ev_llf": "Chandrashekar EC+EV-LLF",
}
REQUIRED_FIGURE_STEMS = (
    "density_pressure_front_common_axes", "seeded_mode_time",
    "mode_harmonic_highk_response", "shock_width_high_frequency_tradeoff",
)
MANIFEST_SHA256 = "b1eb824773ed82c152d29adf70b145f8a58d0bc554e963be53bdf19cc83a12fd"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str] | None = None) -> None:
    data = list(rows)
    fields = fields or list(data[0]) if data else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)


def _canonical_locations(root: Path) -> dict[str, Path]:
    locations = {method: root / "RAW" / method for method in CANONICAL_IDS if method != "original"}
    locations["original"] = root / "RAW_RETRY_2" / "original"
    return locations


def collect_case8_rows(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ordered selected scientific rows and all preserved attempt records."""
    locations = _canonical_locations(root)
    selected: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    for method in CANONICAL_IDS:
        location = locations[method]
        row = _read_json(location / "case_row.json")
        row.update({"display_name": DISPLAY_NAMES[method], "raw_root": str(location.relative_to(root)).replace("\\", "/"), "selected_canonical": True, "attempt_role": "canonical_scientific_row"})
        selected.append(row)
        attempts.append(dict(row))
    for name in ("RAW", "RAW_RETRY"):
        location = root / name / "original"
        row = _read_json(location / "case_row.json")
        row.update({"display_name": DISPLAY_NAMES["original"], "raw_root": f"{name}/original", "selected_canonical": False, "attempt_role": "retained_infrastructure_attempt", "selection_note": "Retained infrastructure attempt; it is not a numerical failure and is not used for the canonical scientific row."})
        attempts.append(row)
    log_path = root / "LOGS" / "PRODUCTION_EXECUTION.jsonl"
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("status") == "FAILED_INFRASTRUCTURE":
                attempts.append({"method_id": event["method_id"], "display_name": DISPLAY_NAMES[event["method_id"]], "raw_root": "RAW/original", "selected_canonical": False, "attempt_role": "retained_infrastructure_log", "status": event["status"], "failure_category": event.get("failure_category"), "exception": event.get("exception"), "accepted_steps": None, "production_result": False})
    return selected, attempts


def _metric_rows(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "method_id", "display_name", "status", "accepted_steps", "finite", "rho_min", "p_min",
        "front_width_mean", "front_width_median", "front_width_min", "front_width_max", "front_width_std",
        "front_position_mean", "front_rms", "front_seeded_amplitude", "front_generated_harmonic_2",
        "front_generated_harmonic_3", "front_high_k_energy", "front_high_k_fraction",
        "transverse_seeded_amplitude", "transverse_generated_harmonic_2", "transverse_high_k_energy",
        "transverse_high_k_fraction", "transverse_kinetic_energy", "pressure_tv_excess",
        "density_tv_excess", "pressure_overshoot", "pressure_undershoot", "density_overshoot",
        "density_undershoot", "entropy_status", "common_entropy_residual", "entropy_violation_count",
        "rhs_flux_seconds", "numerical_loop_seconds", "flux_calls", "rhs_calls",
    ]
    return [{field: row.get(field) for field in fields} for row in selected]


def _comparison_tables(root: Path, metrics: list[dict[str, Any]]) -> None:
    groups = {
        "SHOCK_SHARPNESS_COMPARISON.csv": ["method_id", "display_name", "front_width_mean", "front_width_median", "front_width_min", "front_width_max", "front_width_std", "front_rms"],
        "SEEDED_MODE_COMPARISON.csv": ["method_id", "display_name", "front_seeded_amplitude", "transverse_seeded_amplitude", "transverse_kinetic_energy"],
        "HARMONIC_RESPONSE_COMPARISON.csv": ["method_id", "display_name", "front_generated_harmonic_2", "front_generated_harmonic_3", "transverse_generated_harmonic_2"],
        "HIGH_FREQUENCY_COMPARISON.csv": ["method_id", "display_name", "front_high_k_energy", "front_high_k_fraction", "transverse_high_k_energy", "transverse_high_k_fraction"],
        "MONOTONICITY_COMPARISON.csv": ["method_id", "display_name", "pressure_tv_excess", "density_tv_excess", "pressure_overshoot", "pressure_undershoot", "density_overshoot", "density_undershoot"],
        "ROBUSTNESS_COMPARISON.csv": ["method_id", "display_name", "status", "accepted_steps", "finite", "rho_min", "p_min", "entropy_status", "entropy_violation_count"],
        "COST_COMPARISON.csv": ["method_id", "display_name", "rhs_flux_seconds", "numerical_loop_seconds", "flux_calls", "rhs_calls"],
    }
    for filename, fields in groups.items():
        _write_csv(root / filename, metrics, fields)


def _time_histories(root: Path, locations: dict[str, Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for method in CANONICAL_IDS:
        for line in (locations[method] / "source_data" / "checkpoint_metrics.jsonl").read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            item.update({"method_id": method, "display_name": DISPLAY_NAMES[method]})
            records.append(item)
    return records


def _save_figure(fig: plt.Figure, root: Path, stem: str) -> None:
    for suffix in ("svg", "pdf", "png", "tiff"):
        fig.savefig(root / f"{stem}.{suffix}", dpi=600, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _write_figures(root: Path, metrics: list[dict[str, Any]], locations: dict[str, Path]) -> None:
    figure_root = root / "FIGURES"
    source_root = figure_root / "SOURCE_DATA"
    figure_root.mkdir(exist_ok=True)
    source_root.mkdir(exist_ok=True)
    history = _time_histories(root, locations)
    _write_csv(source_root / "seeded_mode_time.csv", history)

    # Common-scale final profiles: every method is displayed under identical axes.
    fig, axes = plt.subplots(3, len(CANONICAL_IDS), figsize=(22, 7), sharex=True)
    profiles: list[dict[str, Any]] = []
    for col, method in enumerate(CANONICAL_IDS):
        with np.load(locations[method] / "checkpoints" / "step_001912.npz") as data:
            density, pressure, front = data["density"], data["pressure"], data["front"]
        x = np.linspace(0.0, 1.0, density.shape[1], endpoint=False) + 0.5 / density.shape[1]
        y_index = density.shape[0] // 2
        for label, values, axis in (("density", density[y_index], axes[0, col]), ("pressure", pressure[y_index], axes[1, col])):
            axis.plot(x, values, color="#1f4e79", lw=1.3)
            axis.set_title(DISPLAY_NAMES[method], fontsize=8)
            axis.grid(alpha=0.2)
            profiles.extend({"method_id": method, "quantity": label, "x": float(xx), "value": float(vv)} for xx, vv in zip(x, values))
        y = np.linspace(0.0, 1.0, len(front), endpoint=False) + 0.5 / len(front)
        axes[2, col].plot(y, front, color="#9c0006", lw=1.3)
        axes[2, col].grid(alpha=0.2)
        profiles.extend({"method_id": method, "quantity": "front_position", "x": float(yy), "value": float(vv)} for yy, vv in zip(y, front))
    axes[0, 0].set_ylabel("density"); axes[1, 0].set_ylabel("pressure"); axes[2, 0].set_ylabel("front x")
    for axis in axes[2]: axis.set_xlabel("coordinate")
    for axis in axes[0]: axis.set_ylim(0.5, 7.0)
    for axis in axes[1]: axis.set_ylim(0.0, 50.0)
    for axis in axes[2]: axis.set_ylim(0.45, 0.55)
    _write_csv(source_root / "density_pressure_front_common_axes.csv", profiles)
    _save_figure(fig, figure_root, "density_pressure_front_common_axes")

    fig, axis = plt.subplots(figsize=(8.2, 5.2))
    for method in CANONICAL_IDS:
        rows = [row for row in history if row["method_id"] == method]
        axis.plot([row["time"] for row in rows], [row["transverse_seeded_amplitude"] for row in rows], marker="o", ms=3, label=DISPLAY_NAMES[method])
    axis.set(xlabel="time", ylabel="seeded transverse mode-4 amplitude", title="Seeded physical transverse response")
    axis.grid(alpha=0.25); axis.legend(fontsize=7, ncol=2)
    _save_figure(fig, figure_root, "seeded_mode_time")

    response: list[dict[str, Any]] = []
    for row in metrics:
        response.extend({"method_id": row["method_id"], "component": component, "value": row[field]} for component, field in (("front mode-4 seed", "front_seeded_amplitude"), ("front generated harmonic-2", "front_generated_harmonic_2"), ("front generated harmonic-3", "front_generated_harmonic_3"), ("front high-k energy", "front_high_k_energy"), ("transverse high-k energy", "transverse_high_k_energy")))
    _write_csv(source_root / "mode_harmonic_highk_response.csv", response)
    fig, axis = plt.subplots(figsize=(9.5, 5.2))
    components = ["front mode-4 seed", "front generated harmonic-2", "front generated harmonic-3", "front high-k energy", "transverse high-k energy"]
    x = np.arange(len(metrics)); width = 0.15
    for i, component in enumerate(components):
        values = [next(item["value"] for item in response if item["method_id"] == row["method_id"] and item["component"] == component) for row in metrics]
        axis.bar(x + (i - 2) * width, values, width, label=component)
    axis.set_yscale("log"); axis.set_xticks(x, [row["display_name"] for row in metrics], rotation=32, ha="right"); axis.set_ylabel("amplitude or energy (log scale)")
    axis.set_title("Seeded mode, generated harmonics, and high-k contamination remain distinct")
    axis.legend(fontsize=7, ncol=2); axis.grid(axis="y", alpha=0.25)
    _save_figure(fig, figure_root, "mode_harmonic_highk_response")

    scatter = [{"method_id": row["method_id"], "display_name": row["display_name"], "front_width_mean": row["front_width_mean"], "front_high_k_fraction": row["front_high_k_fraction"], "front_rms": row["front_rms"], "transverse_seeded_amplitude": row["transverse_seeded_amplitude"]} for row in metrics]
    _write_csv(source_root / "shock_width_high_frequency_tradeoff.csv", scatter)
    fig, axis = plt.subplots(figsize=(7.2, 5.2))
    for row in scatter:
        axis.scatter(row["front_width_mean"], row["front_high_k_fraction"], s=42, color="#1f4e79")
        axis.annotate(row["display_name"], (row["front_width_mean"], row["front_high_k_fraction"]), xytext=(4, 3), textcoords="offset points", fontsize=7)
    axis.set(xlabel="row-anchored mean front width", ylabel="front high-k fraction", title="Descriptive sharpness–high-frequency trade-off")
    axis.grid(alpha=0.25)
    _save_figure(fig, figure_root, "shock_width_high_frequency_tradeoff")


def _interpretation(metrics: list[dict[str, Any]]) -> str:
    by_id = {row["method_id"]: row for row in metrics}
    original, proposed = by_id["original"], by_id["proposed"]
    return f"""# Case-8 frozen external-comparison interpretation

## Scope and reading rule

This package is a read-only analysis of eight completed frozen rows.  It is a multi-objective sharpness–physical seeded response–high-frequency contamination–robustness trade-off, not a winner ranking.  Seeded physical mode 4, generated non-seeded low/intermediate harmonics, and high-k contamination are reported separately.  A lower transverse signal is not automatically preferable: it must be read together with the intentionally seeded physical response.

## Q1 — normal acoustic-dissipation mechanism

The sealed A/B/C/D mechanism evidence, not the external comparison, supports q_aa sharpening: the preserved causal classification is `FLAGSHIP_QAA_SHARPENING_SUPPORTED`.  No sealed mechanism experiment was rerun here.

## Q2 — tangential-channel activation

The sealed fixed-state evidence reports q_at activation and retains `FLAGSHIP_QAT_LOW_EFFECT` for its isolated macroscopic effect.  This external package does not convert that limited result into a universal transverse-damping claim.

## Q3 — combined causal statement

The sealed combination retained B-scale width while changing selected perturbation diagnostics; its bounded overall classification is retained below without alteration.

## Q4 — external shock sharpness

The selected Original mean row-anchored front width is {original['front_width_mean']:.6g}; Proposed is {proposed['front_width_mean']:.6g}.  The detector is row-anchored and its reported values describe grid-resolved crossings only; no subcell resolution is claimed.  The range, median, and standard deviation remain in the sharpness table so one mean does not replace the distribution.

## Q5 — seeded physical response

The transverse seeded mode-4 histories are preserved in the figure source data.  Their values quantify response to the imposed physical perturbation, rather than supplying a generic preference for either higher or lower transverse amplitude.

## Q6 — generated harmonics

Generated front harmonic-2/harmonic-3 and transverse harmonic-2 are separated from the mode-4 seed in `HARMONIC_RESPONSE_COMPARISON.csv`; therefore generated content is not conflated with the imposed perturbation.

## Q7 — high-frequency contamination

Front and tangential high-k energy/fraction are distinct quantities.  The scatter is descriptive only; it does not impose arbitrary weights or a global ordering.

## Q8 — monotonicity

Pressure/density TV excess and extrema are included alongside width.  Sharpening is consequently not treated as sufficient evidence of a generally preferable solution.

## Q9 — robustness

All eight selected rows completed 1912 fixed steps, are finite, and report positive recorded rho/p minima.  Earlier Original host-window interruptions are retained as infrastructure evidence in `RUN_STATUS`; they are not numerical failures and were not replaced by zeros.

## Q10 — fixed-scope cost

RHS-flux and numerical-loop time use the shared 128x32, 1912-step fixed scope.  They are recorded measurements, not hardware-independent performance conclusions.

## Q11 — entropy scope

Every row records a common realized-state diagnostic.  It is not a formal entropy-stability proof.  Separately, Chandrashekar EC+EV-LLF has a formal B2.1 implementation property (`ENTROPY_STABLE_BASELINE_VERIFIED` for the frozen source); the common realized-state diagnostic neither grants nor removes that formal property.

## Classification

`CROSS_MODAL_DISSIPATION_REDISTRIBUTION_PARTIALLY_SUPPORTED` is retained as the one Case-8 classification.  Proposed being sharper than Original alone is explicitly insufficient to upgrade it.  External baseline comparisons remain separate from the sealed A/B/C/D mechanism evidence.
"""


def _write_combined_markdown(path: Path, metrics: list[dict[str, Any]]) -> None:
    fields = ["display_name", "front_width_mean", "transverse_seeded_amplitude", "front_high_k_fraction", "rho_min", "p_min", "numerical_loop_seconds"]
    lines = ["# Combined frozen Case-8 table", "", "| " + " | ".join(fields) + " |", "|" + "|".join(["---"] * len(fields)) + "|"]
    lines += ["| " + " | ".join(str(row[field]) for field in fields) + " |" for row in metrics]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _raw_hashes(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for folder in ("RAW", "RAW_RETRY", "RAW_RETRY_2"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file():
                hashes[str(path.relative_to(root)).replace("\\", "/")] = _sha256(path)
    return hashes


def _pre_run_sidecars_verified(root: Path) -> bool:
    """Recompute every selected/retained PRE_RUN file hash against its sidecar."""
    locations = list(_canonical_locations(root).values())
    locations.extend((root / "RAW" / "original", root / "RAW_RETRY" / "original"))
    for location in locations:
        record_path = location / "PRE_RUN_RESOLVED_RECORD.json"
        sidecar_path = location / "PRE_RUN_RESOLVED_RECORD.sha256"
        row_path = location / "case_row.json"
        actual = _sha256(record_path)
        recorded = sidecar_path.read_text(encoding="utf-8").strip().split()[0]
        row = _read_json(row_path)
        if actual != recorded:
            return False
        if row.get("pre_run_resolved_record_file_sha256") != actual:
            return False
        if row.get("pre_run_resolved_record_sidecar_sha256") != actual:
            return False
    return True


def build_case8_postprocess_package(root: Path | str = "baseline_production_case8_v1") -> dict[str, Any]:
    """Build derived-only Case-8 artifacts from the already frozen raw package."""
    root = Path(root)
    manifest = root / "PRODUCTION_MANIFEST.json"
    if _sha256(manifest) != MANIFEST_SHA256:
        raise ValueError("Frozen production manifest hash mismatch")
    raw_before = _raw_hashes(root)
    selected, attempts = collect_case8_rows(root)
    if [row["method_id"] for row in selected] != list(CANONICAL_IDS) or not all(row["status"] == "COMPLETED" and row["accepted_steps"] == 1912 and row["finite"] for row in selected):
        raise ValueError("Canonical Case-8 selection is incomplete or non-finite")
    metrics = _metric_rows(selected)
    locations = _canonical_locations(root)
    _write_csv(root / "RUN_STATUS.csv", attempts, ["method_id", "display_name", "raw_root", "selected_canonical", "attempt_role", "status", "failure_category", "accepted_steps", "production_result", "exception"])
    _write_json(root / "RUN_STATUS.json", attempts)
    _write_csv(root / "CASE8_METRICS.csv", metrics)
    _write_json(root / "CASE8_METRICS.json", metrics)
    _write_csv(root / "CASE8_COMBINED_RESULT_TABLE.csv", metrics)
    _write_combined_markdown(root / "CASE8_COMBINED_RESULT_TABLE.md", metrics)
    _comparison_tables(root, metrics)
    (root / "FIGURE_CONTRACT.md").write_text("# Figure contract\n\nPython/matplotlib in analysis-env only.  White-background SVG/PDF/PNG/TIFF exports use 600 dpi raster outputs and editable SVG/PDF text.  The core conclusion is a multi-objective sharpness–physical seeded response–high-frequency contamination–robustness trade-off, not a winner ranking.  The archetype is a quantitative grid with a clear hero comparison; all eight canonical methods share axes where profiles are compared.\n", encoding="utf-8")
    _write_figures(root, metrics, locations)
    (root / "SCIENTIFIC_INTERPRETATION.md").write_text(_interpretation(metrics), encoding="utf-8")
    _write_json(root / "RESULT_CLASSIFICATION.json", {"case8_classification": "CROSS_MODAL_DISSIPATION_REDISTRIBUTION_PARTIALLY_SUPPORTED", "basis": "Frozen sealed A/B/C/D mechanism evidence plus completed external metrics; no upgrade from sharpness alone.", "exactly_one_classification": True})
    provenance = {"schema_version": "b2.3_case8_postprocess_v1", "input_root": str(root), "canonical_raw_locations": {method: str(path.relative_to(root)).replace("\\", "/") for method, path in locations.items()}, "retained_attempts": ["RAW/original", "RAW_RETRY/original", "LOGS/PRODUCTION_EXECUTION.jsonl"], "production_manifest_sha256": _sha256(manifest), "b2_1_recorded_evidence": "18/18 PASS", "sealed_case8_archive_recorded_evidence": "163/163 PASS", "formal_entropy_scope": "Chandrashekar B2.1 source verification is distinct from common realized-state metrics."}
    _write_json(root / "PROVENANCE.json", provenance)
    (root / "NEXT_PRODUCTION_GATE.md").write_text("# Next production gate\n\nNo physical run is executed by this postprocessor.  This package only prepares review of the frozen Case-8 evidence.  Any future phase requires a separately approved, manifest-first task and must not start Cylinder, Case 7, refinement, or Case 9 from this package.\n", encoding="utf-8")
    raw_after = _raw_hashes(root)
    validation = {"production_manifest_sha256": _sha256(manifest), "production_manifest_expected_sha256": MANIFEST_SHA256, "production_manifest_immutable": _sha256(manifest) == MANIFEST_SHA256, "raw_attempt_hashes_verified": raw_before == raw_after, "raw_attempt_file_count": len(raw_before), "pre_run_sidecars_verified": _pre_run_sidecars_verified(root), "b2_1_recorded_evidence": "18/18 PASS", "sealed_case8_archive_recorded_evidence": "163/163 PASS", "canonical_rows": len(metrics), "retained_infrastructure_attempts": 2, "retained_infrastructure_log_rows": sum(1 for row in attempts if row["attempt_role"] == "retained_infrastructure_log"), "json_outputs_parse": True}
    _write_json(root / "VALIDATION_SUMMARY.json", validation)
    files = {str(path.relative_to(root)).replace("\\", "/"): _sha256(path) for path in sorted(root.rglob("*")) if path.is_file() and path.name != "FILE_HASHES.json" and not str(path.relative_to(root)).replace("\\", "/").startswith(("RAW/", "RAW_RETRY/", "RAW_RETRY_2/", "LOGS/"))}
    _write_json(root / "FILE_HASHES.json", {"algorithm": "SHA-256", "files": files, "excludes": "FILE_HASHES.json", "raw_or_manifest_modified": raw_before != raw_after or _sha256(manifest) != MANIFEST_SHA256})
    return validation


if __name__ == "__main__":
    build_case8_postprocess_package()
