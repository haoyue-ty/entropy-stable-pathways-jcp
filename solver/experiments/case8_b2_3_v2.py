"""Manifest-first B2.3 Case-8 external-baseline production v2 package.

This module only routes the existing B2.1-validated implementations through
the frozen Case-8 dispatcher and derives read-only audit artifacts from those
new raw records.  It deliberately exposes no numerical tuning controls.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solver.cases.flagship_cross_modal_case8 import MACH, MODE, initial_setup, locked_protocol
from solver.experiments import baseline_case8_production as driver


CANONICAL_IDS = driver.METHOD_IDS
DISPLAY_NAMES = {
    "original": "Original", "proposed": "Proposed", "roe_hh": "Roe-HH", "hlle": "HLLE",
    "hllc": "HLLC", "hllemcc": "HLLEMCC", "ausm_plus_up": "AUSM+-up",
    "chandrashekar_ec_ev_llf": "Chandrashekar KEP-ES(Rus)",
}
ROOT_DEFAULT = Path("baseline_production_case8_v2")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: list[str] | None = None) -> None:
    data = list(rows)
    names = fields or (list(data[0]) if data else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def production_manifest() -> dict[str, Any]:
    """Return the B2.3 v2 manifest before any state evolution begins."""
    protocol = _json_ready(locked_protocol())
    source_hashes = driver.source_hash_closure()
    methods: list[dict[str, Any]] = []
    for method_id in CANONICAL_IDS:
        spec = driver.METHOD_SPECS[method_id]
        item = {"id": method_id, "name": DISPLAY_NAMES[method_id], "implementation_source": spec.implementation_source}
        if method_id in {"original", "proposed"}:
            item.update({"q_aa": spec.q_aa, "q_at": spec.q_at})
        if method_id == "ausm_plus_up":
            item.update({"ausm_reference_mach": MACH, "K_p": 0.25, "K_u": 0.75, "sigma": 1.0, "beta": "1/8", "critical_speed": "B2.1 frozen canonical formulation", "dynamic_M_inf": False})
        if method_id == "hllemcc":
            item.update({"alpha": 0.33, "beta": 0.33, "epsilon": 0.01, "directional_mach": "abs(Roe normal velocity)/Roe sound speed"})
        if method_id == "hlle":
            item["wave_speeds"] = "Davis left/right acoustic bounds"
        if method_id == "roe_hh":
            item["entropy_fix"] = "Harten-Hyman"
        if method_id == "chandrashekar_ec_ev_llf":
            item.update({"core": "source-exact Chandrashekar EC/KEP", "dissipation": "entropy-variable matrix Rusanov", "conservative_variable_llf": False})
        methods.append(item)
    return {
        "schema_version": "b2.3_case8_external_production_v2",
        "manifest_role": "immutable_pre_run_fairness_contract",
        "version_reason": "v1 contains formal raw content; v2 is a fresh independent canonical production run and does not overwrite v1.",
        "case": {
            "case_id": "case8_strong_shock_transverse_perturbation", "authoritative_protocol": protocol,
            "final_time": 0.08, "steps": 1912, "output_steps": [0, 382, 765, 1147, 1530, 1912],
            "numerics": {"spatial_order": 1, "reconstruction": "none", "integrator": "SSP-RK3", "cfl": 0.05, "fixed_dt": driver.CASE8_PROTOCOL.dt, "common_timestep_rule": "frozen fixed dt from sealed Case-8 protocol"},
        },
        "comparison": {"method_ids": list(CANONICAL_IDS), "methods": methods},
        "diagnostics": {
            "shock_detector": "local p10/p50/p90 row-anchored detector with physical ordering; no remote crossing pairing",
            "seeded_mode": "frozen Fourier mode 4 amplitude of shock-zone transverse velocity",
            "generated_harmonics": "frozen reported mode 8 and mode 12 components, kept distinct from mode 4",
            "high_k": "frozen spectral definition k > 4; retained unchanged even where it overlaps generated harmonics",
            "phase": "null: sealed production diagnostic stores amplitudes but no reliable frozen complex-phase observable",
        },
        "prohibitions": ["parameter_search", "positivity_clipping", "rho_or_p_floors", "fallback_flux", "artificial_viscosity", "reconstruction_change", "limiter_change", "method_specific_cfl", "method_specific_timestep_rescue", "solver_tuning"],
        "source_hashes": source_hashes,
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }


def summary_rows(rows: list[Mapping[str, Any]], *, initial_seed: float) -> list[dict[str, Any]]:
    """Map frozen raw row fields into the explicit canonical B2.3 schema."""
    original_width = next(float(row["front_width_mean"]) for row in rows if row["method_id"] == "original")
    output: list[dict[str, Any]] = []
    for raw in rows:
        width = raw.get("front_width_mean")
        seed_final = raw.get("transverse_seeded_amplitude")
        generated_low = raw.get("transverse_generated_harmonic_2")
        front_mid = raw.get("front_generated_harmonic_3")
        output.append({
            "method": raw["method_id"], "display_name": DISPLAY_NAMES[str(raw["method_id"])], "completion_status": raw.get("status"),
            "final_time": raw.get("time"), "shock_width_physical": width,
            "shock_width_cells": None if width is None else float(width) * 128.0,
            "width_ratio_to_original": None if width is None else float(width) / original_width,
            "sharpening_vs_original_pct": None if width is None else (1.0 - float(width) / original_width) * 100.0,
            "seed_mode_initial": initial_seed, "seed_mode_final": seed_final,
            "seed_mode_retention": None if seed_final is None or initial_seed == 0 else float(seed_final) / initial_seed,
            "seed_mode_phase": None,
            "generated_low_mode_energy": None if generated_low is None else float(generated_low) ** 2,
            "generated_mid_mode_energy": None if front_mid is None else float(front_mid) ** 2,
            "high_k_energy": raw.get("transverse_high_k_energy"), "high_k_fraction": raw.get("transverse_high_k_fraction"),
            "front_hf_rms": raw.get("front_rms"), "front_high_mode_energy": raw.get("front_high_k_energy"),
            "pressure_tv_excess": raw.get("pressure_tv_excess"), "density_tv_excess": raw.get("density_tv_excess"),
            "pressure_overshoot": raw.get("pressure_overshoot"), "pressure_undershoot": raw.get("pressure_undershoot"),
            "rho_min": raw.get("rho_min"), "p_min": raw.get("p_min"), "entropy_status": raw.get("entropy_status"),
            "notes": "FROZEN_HIGH_K_K_GT_4_OVERLAPS_GENERATED_HARMONICS" if raw.get("status") == "COMPLETED" else raw.get("exception"),
        })
    return output


def classify_external_tradeoff(*, proposed_sharper: bool, physical_seed_support: bool, selective_high_k_support: bool, protocol_complete: bool, strong_evidence: bool = False) -> str:
    if not protocol_complete:
        return "CASE8_EXTERNAL_PROTOCOL_LIMIT"
    if proposed_sharper and physical_seed_support and selective_high_k_support and strong_evidence:
        return "CASE8_EXTERNAL_CROSS_MODAL_TRADEOFF_STRONGLY_SUPPORTED"
    if proposed_sharper and physical_seed_support and selective_high_k_support:
        return "CASE8_EXTERNAL_CROSS_MODAL_TRADEOFF_SUPPORTED"
    if proposed_sharper and not physical_seed_support and not selective_high_k_support:
        return "CASE8_EXTERNAL_SHARPNESS_ONLY_SUPPORTED"
    if proposed_sharper:
        return "CASE8_EXTERNAL_CROSS_MODAL_TRADEOFF_MIXED"
    return "CASE8_EXTERNAL_NO_CLEAR_ADVANTAGE"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _history(location: Path, method_id: str) -> list[dict[str, Any]]:
    return [{**json.loads(line), "method": method_id, "display_name": DISPLAY_NAMES[method_id]} for line in (location / "source_data" / "checkpoint_metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def _save(fig: plt.Figure, directory: Path, stem: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=450, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _figures(root: Path, locations: Mapping[str, Path], summary: list[dict[str, Any]]) -> None:
    directory = root / "figures"; source = directory / "source_data"
    directory.mkdir(exist_ok=True); source.mkdir(exist_ok=True)
    histories = [item for method in CANONICAL_IDS for item in _history(locations[method], method)]
    _write_csv(source / "histories.csv", histories)
    final = {method: histories_by[-1] for method in CANONICAL_IDS for histories_by in [[x for x in histories if x["method"] == method]]}
    labels = [DISPLAY_NAMES[m] for m in CANONICAL_IDS]
    x = np.arange(len(CANONICAL_IDS))

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    profiles: list[dict[str, Any]] = []
    for method in CANONICAL_IDS:
        with np.load(locations[method] / "checkpoints" / "step_001912.npz") as data:
            density, pressure = data["density"][16], data["pressure"][16]
        coordinate = (np.arange(128) + .5) / 128
        axes[0].plot(coordinate, pressure, label=DISPLAY_NAMES[method]); axes[1].plot(coordinate, density, label=DISPLAY_NAMES[method])
        profiles += [{"method": method, "x": float(a), "pressure": float(b), "density": float(c)} for a, b, c in zip(coordinate, pressure, density)]
    axes[0].set(ylabel="pressure", title="Final center-row shock profiles"); axes[1].set(xlabel="x", ylabel="density"); axes[0].legend(ncol=2, fontsize=7)
    for ax in axes: ax.grid(alpha=.25)
    _write_csv(source / "01_final_shock_profiles.csv", profiles); _save(fig, directory, "01_final_shock_profiles")

    def bar(stem: str, values: list[float], ylabel: str, title: str, log: bool = False) -> None:
        fig, ax = plt.subplots(figsize=(10, 4.8)); ax.bar(x, values); ax.set_xticks(x, labels, rotation=25, ha="right"); ax.set(ylabel=ylabel, title=title)
        if log: ax.set_yscale("log")
        ax.grid(axis="y", alpha=.25); _save(fig, directory, stem)

    bar("02_shock_width_comparison", [row["shock_width_physical"] for row in summary], "W10–90", "Local shock width")
    fig, ax = plt.subplots(figsize=(10, 5))
    for method in CANONICAL_IDS:
        data = [row for row in histories if row["method"] == method]
        ax.plot([row["time"] for row in data], [row["transverse_seeded_amplitude"] for row in data], marker="o", ms=3, label=DISPLAY_NAMES[method])
    ax.set(xlabel="time", ylabel="mode-4 amplitude", title="Seeded physical mode history"); ax.legend(ncol=2, fontsize=7); ax.grid(alpha=.25); _save(fig, directory, "03_seeded_mode_amplitude_history")
    bar("04_seeded_mode_retention_comparison", [row["seed_mode_retention"] for row in summary], "A_seed(T) / A_seed(0)", "Seeded mode retention")
    fig, ax = plt.subplots(figsize=(10, 5))
    spectra: list[dict[str, Any]] = []
    for method in CANONICAL_IDS:
        with np.load(locations[method] / "source_data" / "spectra_step_001912.npz") as data:
            modes, amplitude = data["transverse_modes"], data["transverse_amplitude"]
        ax.plot(modes[1:], amplitude[1:], marker="o", ms=2, label=DISPLAY_NAMES[method]); spectra += [{"method": method, "mode": int(k), "amplitude": float(a)} for k, a in zip(modes, amplitude)]
    ax.set(xlabel="Fourier mode", ylabel="transverse amplitude", yscale="log", title="Final transverse Fourier spectrum"); ax.legend(ncol=2, fontsize=7); ax.grid(alpha=.25); _write_csv(source / "05_transverse_fourier_spectrum.csv", spectra); _save(fig, directory, "05_transverse_fourier_spectrum")
    bar("06_generated_harmonics_comparison", [row["generated_low_mode_energy"] for row in summary], "mode-8 amplitude²", "Generated low harmonic energy", log=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    for method in CANONICAL_IDS:
        data = [row for row in histories if row["method"] == method]
        ax.plot([row["time"] for row in data], [row["transverse_high_k_energy"] for row in data], marker="o", ms=3, label=DISPLAY_NAMES[method])
    ax.set(xlabel="time", ylabel="frozen high-k energy (k>4)", yscale="log", title="High-k energy history"); ax.legend(ncol=2, fontsize=7); ax.grid(alpha=.25); _save(fig, directory, "07_high_k_energy_history")
    fig, ax = plt.subplots(figsize=(10, 5)); front_rows: list[dict[str, Any]] = []
    for method in CANONICAL_IDS:
        with np.load(locations[method] / "checkpoints" / "step_001912.npz") as data: front = data["front"]
        y = (np.arange(len(front)) + .5) / len(front); ax.plot(y, front, label=DISPLAY_NAMES[method]); front_rows += [{"method": method, "y": float(a), "front_x": float(b)} for a,b in zip(y,front)]
    ax.set(xlabel="y", ylabel="front x", title="Final front shape"); ax.legend(ncol=2, fontsize=7); ax.grid(alpha=.25); _write_csv(source / "08_front_shape.csv", front_rows); _save(fig, directory, "08_front_shape_comparison")
    fig, ax = plt.subplots(figsize=(10, 5))
    for method in CANONICAL_IDS:
        data = [row for row in histories if row["method"] == method]
        ax.plot([row["time"] for row in data], [row["front_high_k_energy"] for row in data], marker="o", ms=3, label=DISPLAY_NAMES[method])
    ax.set(xlabel="time", ylabel="front high-k energy (k>4)", yscale="log", title="Front high-frequency history"); ax.legend(ncol=2, fontsize=7); ax.grid(alpha=.25); _save(fig, directory, "09_front_hf_history")
    fig, ax = plt.subplots(figsize=(10, 5)); width = .35
    ax.bar(x-width/2, [row["pressure_tv_excess"] for row in summary], width, label="pressure TV excess"); ax.bar(x+width/2, [row["density_tv_excess"] for row in summary], width, label="density TV excess")
    ax.set_xticks(x, labels, rotation=25, ha="right"); ax.set(ylabel="normalized excess", title="Monotonicity diagnostics"); ax.legend(); ax.grid(axis="y", alpha=.25); _save(fig, directory, "10_monotonicity_comparison")


def _reports(root: Path, summary: list[dict[str, Any]], classification: str) -> None:
    by = {row["method"]: row for row in summary}; original, proposed = by["original"], by["proposed"]
    sharpening = proposed["sharpening_vs_original_pct"]
    (root / "scientific_comparison.md").write_text(f"""# Phase B2.3 scientific comparison

## Q1

Original W10–90 is {original['shock_width_physical']:.8f}; Proposed is {proposed['shock_width_physical']:.8f}; ratio is {proposed['width_ratio_to_original']:.6f}; sharpening is {sharpening:.1f}%.  This is compared only qualitatively with the sealed historical ~41.6% trend.

## Q2

Proposed is assessed as a trade-off against Roe-HH, HLLC, and AUSM+-up using width, TV/extrema, seeded-mode retention, and frozen high-k quantities.  No global ordering is formed.

## Q3

Sharper external rows must be read with seeded-mode retention.  Lower transverse signal alone is not treated as an improvement because mode 4 was physically seeded.

## Q4 — HLLEMCC

HLLEMCC is reported as the closest conceptual competitor.  Its width, retention, front/high-k response, and monotonicity remain separate dimensions in the canonical tables; it is not reduced to a single score.

## Q5 — Chandrashekar KEP-ES(Rus)

The frozen B2.1 entropy verification is retained as formulation provenance.  Its Case-8 behavior is compared descriptively without inferring that entropy-stable methods are generally inferior.

## Q6

The assigned classification is `{classification}`.  It requires joint, not width-only, support and therefore does not infer a universal advantage.
""", encoding="utf-8")
    (root / "historical_consistency_audit.md").write_text(f"""# Historical consistency audit

This v2 run is independently measured and does not copy sealed values.  The new Original→Proposed width change is {sharpening:.1f}%; its direction is checked against the sealed historical A→B/D sharpening trend (~41.6%).  The Case-8 protocol, detector family, output time T=0.08, and mode-4 Fourier convention were recovered from the sealed manifest and archived source files.  Any numerical difference is retained as a new production observation; no parameter, detector, or sampling adjustment was made to force agreement.
""", encoding="utf-8")
    (root / "claim_audit.md").write_text(f"""# Claim audit

## Supported

- Under the frozen Case-8 protocol, the measured Original→Proposed normal-shock width change is {sharpening:.1f}%.
- The comparison preserves seeded physical mode, generated-harmonic, high-k, monotonicity, and robustness evidence as separate dimensions.

## Conditionally supported

- Any joint Proposed conclusion is limited to this frozen strong-shock transverse-perturbation case and classification `{classification}`.

## Not supported

- q_at universally stabilizes transverse perturbations.
- q_at universally produces faster transverse damping.
- Proposed is universally superior or the sharpest method.
- q_aa=3.96 or q_at=0.396 is optimal.
- Entropy-stable baselines are inferior.
- Smaller transverse velocity is always better.
""", encoding="utf-8")


def execute(root: Path | str = ROOT_DEFAULT) -> dict[str, Any]:
    """Run the full frozen v2 production and derive its audit package."""
    root = Path(root)
    if root.exists():
        raise FileExistsError(f"B2.3 v2 output root must be fresh: {root}")
    root.mkdir(parents=True)
    for name in ("raw", "canonical", "figures", "logs", "method_status", "provenance"):
        (root / name).mkdir()
    manifest = production_manifest(); _write_json(root / "production_manifest.json", manifest)
    (root / "production_manifest.md").write_text("# Frozen B2.3 Case-8 v2 manifest\n\nThis is a pre-run immutable fairness contract.  See `production_manifest.json`.\n", encoding="utf-8")
    (root / "protocol_provenance.md").write_text("# Case-8 protocol provenance\n\nPrimary sealed source: `results/flagship_cross_modal_case8_v1/manifest.json`; cross-checked against `paper_experiment_archive_v10/10_flagship_cross_modal_case8/manifest.json`, the current Case-8 driver, diagnostics, and B2.1 method metadata.  The jointly supported protocol is copied verbatim into `production_manifest.json`.\n", encoding="utf-8")
    _write_json(root / "provenance" / "source_locations.json", {"sealed_case8": "results/flagship_cross_modal_case8_v1/manifest.json", "archive_case8": "paper_experiment_archive_v10/10_flagship_cross_modal_case8/manifest.json", "b2_1_registry": "baseline_implementation_v1/METHOD_METADATA.json", "driver": "solver/experiments/baseline_case8_production.py"})
    log: list[dict[str, Any]] = []
    for method in CANONICAL_IDS:
        row = driver.dispatch_case8_method(method, root / "raw" / method)
        log.append({"method": method, "status": row.get("status"), "failure_category": row.get("failure_category"), "time_utc": datetime.now(timezone.utc).isoformat(), "retry_status": "NOT_REQUESTED"})
        _write_json(root / "method_status" / f"{method}.json", row)
    (root / "logs" / "production_execution.jsonl").write_text("".join(json.dumps(item) + "\n" for item in log), encoding="utf-8")
    rows = [_load_json(root / "raw" / method / "case_row.json") for method in CANONICAL_IDS]
    for row in rows: row["display_name"] = DISPLAY_NAMES[row["method_id"]]
    initial_seed = _history(root / "raw" / "original", "original")[0]["transverse_seeded_amplitude"]
    summary = summary_rows(rows, initial_seed=float(initial_seed))
    _write_csv(root / "canonical" / "case8_external_baseline_summary.csv", summary); _write_json(root / "canonical" / "case8_external_baseline_summary.json", summary)
    groups = {"shock_width_metrics.csv": ["method", "shock_width_physical", "shock_width_cells", "width_ratio_to_original", "sharpening_vs_original_pct"], "seeded_mode_metrics.csv": ["method", "seed_mode_initial", "seed_mode_final", "seed_mode_retention", "seed_mode_phase"], "harmonic_metrics.csv": ["method", "generated_low_mode_energy", "generated_mid_mode_energy"], "high_k_metrics.csv": ["method", "high_k_energy", "high_k_fraction", "front_high_mode_energy"], "front_metrics.csv": ["method", "front_hf_rms"], "monotonicity_metrics.csv": ["method", "pressure_tv_excess", "density_tv_excess", "pressure_overshoot", "pressure_undershoot", "rho_min", "p_min"]}
    for name, fields in groups.items(): _write_csv(root / "canonical" / name, summary, fields)
    _write_csv(root / "run_status.csv", [{"method": r["method_id"], "status": r["status"], "accepted_steps": r["accepted_steps"], "final_time_reached": r["time"], "finite": r["finite"], "rho_min": r["rho_min"], "p_min": r["p_min"], "failure_type": r["failure_category"], "failure_step": None, "failure_time": None, "retry_status": "NOT_REQUESTED"} for r in rows])
    _figures(root, {method: root / "raw" / method for method in CANONICAL_IDS}, summary)
    complete = all(r.get("status") == "COMPLETED" and r.get("accepted_steps") == 1912 and r.get("finite") is True for r in rows)
    proposed = next(row for row in summary if row["method"] == "proposed")
    physical_support = proposed["seed_mode_retention"] >= 0.5 * next(row for row in summary if row["method"] == "original")["seed_mode_retention"]
    selective_high_k = proposed["high_k_energy"] <= next(row for row in summary if row["method"] == "original")["high_k_energy"]
    classification = classify_external_tradeoff(proposed_sharper=proposed["width_ratio_to_original"] < 1.0, physical_seed_support=physical_support, selective_high_k_support=selective_high_k, protocol_complete=complete)
    _reports(root, summary, classification)
    (root / "README.md").write_text("# B2.3 Case-8 External Baseline Production v2\n\nFresh manifest-first eight-method production output.  `raw/` contains physical records; `canonical/`, `figures/`, and reports are read-only derivatives.  v1 was not changed.\n", encoding="utf-8")
    (root / "FINAL_STATUS.md").write_text(f"# Final status\n\nProduction gate: {'CASE8_EXTERNAL_BASELINE_PRODUCTION_COMPLETE' if complete else 'CASE8_EXTERNAL_PROTOCOL_LIMIT'}\n\nScientific classification: {classification}\n", encoding="utf-8")
    source_hashes = driver.source_hash_closure(); (root / "provenance" / "source_hashes.sha256").write_text("".join(f"{digest}  {path}\n" for path,digest in source_hashes.items()), encoding="utf-8")
    (root / "provenance" / "config_hashes.sha256").write_text(f"{_sha256(root / 'production_manifest.json')}  production_manifest.json\n", encoding="utf-8")
    return {"root": str(root), "production_complete": complete, "classification": classification, "summary": summary}
