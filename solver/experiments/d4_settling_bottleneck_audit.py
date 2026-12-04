"""Read-only D4 settlement audit of persisted positivity-aware checkpoints.

This module intentionally parses artifacts only.  It imports no solver, RHS,
or time-integration component, and writes only its own ``diagnostics_d4``
directory.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


RESULT_ROOT = Path("results/normal_shock/fast_physics_ssprk3_positivity_aware")
CASE_DIRECTORIES = {"M3": "mach_3_qaa_13p2", "M10": "mach_10_qaa_13p2"}
COMPARISON_STEPS = 1_000
DRIFT_WINDOW_STEPS = 20_000
CLASSIFICATION_RULE = (
    "PHYSICAL_PROFILE_STILL_EVOLVING iff physicality passes but scalar morphology is nonstationary or fails; "
    "STATE_RMS_ONLY_BLOCKING iff physicality and all six non-RMS scalar criteria pass in every "
    "final-window comparison while RMS fails at least once; TRAVELING_PROFILE_SETTLED requires "
    "scalar settlement, physicality, and an available passing shock-aligned RMS; "
    "MULTIPLE_CRITERIA_BLOCKING otherwise (including physicality failure or insufficient data)."
)
NO_ALIGNED_RMS_REASON = (
    "Checkpoint state snapshots were not persisted; checkpoints contain scalar "
    "diagnostics only, so shock-aligned state RMS is unavailable."
)


def _upper(value: float, threshold: float) -> dict[str, float | bool]:
    """Return an existing upper-bound criterion with an auditable margin."""

    value = float(value)
    margin = threshold - value
    return {
        "current_value": value,
        "threshold": threshold,
        "pass": bool(value <= threshold),
        "normalized_margin_to_threshold": margin / threshold,
    }


def _physicality(now: dict[str, object]) -> dict[str, object]:
    finite = bool(now.get("finite", False))
    rho_min = float(now.get("rho_min", float("nan")))
    p_min = float(now.get("p_min", float("nan")))
    rho_pass = bool(np.isfinite(rho_min) and rho_min > 0.0)
    p_pass = bool(np.isfinite(p_min) and p_min > 0.0)
    return {
        "current_value": {"finite": finite, "rho_min": rho_min, "p_min": p_min},
        "threshold": "finite and each minimum strictly greater than zero",
        "pass": bool(finite and rho_pass and p_pass),
        "normalized_margin_to_threshold": min(1.0 if finite else -1.0, rho_min, p_min),
        "formula": "For strict zero bounds, normalized margin equals the dimensionless state value (value - 0); finite uses +1 for true and -1 for false.",
        "finite": {"current_value": finite, "threshold": True, "pass": finite, "normalized_margin_to_threshold": 1.0 if finite else -1.0},
        "rho_min": {"current_value": rho_min, "threshold": 0.0, "pass": rho_pass, "normalized_margin_to_threshold": rho_min},
        "p_min": {"current_value": p_min, "threshold": 0.0, "pass": p_pass, "normalized_margin_to_threshold": p_min},
    }


def _comparison(now: dict[str, object], old: dict[str, object], dx: float) -> dict[str, dict[str, object]]:
    """Reproduce the existing eight-rule settlement comparison exactly."""

    tiny = np.finfo(float).tiny
    criteria: dict[str, dict[str, object]] = {
        "relative_w10_90_change": _upper(
            abs(float(now["shock_width_cells"]) - float(old["shock_width_cells"])) / max(abs(float(old["shock_width_cells"])), tiny), 1.0e-3
        ),
        "relative_pressure_tv_change": _upper(
            abs(float(now["pressure_tv"]) - float(old["pressure_tv"])) / max(abs(float(old["pressure_tv"])), tiny), 1.0e-3
        ),
        "relative_density_tv_change": _upper(
            abs(float(now["density_tv"]) - float(old["density_tv"])) / max(abs(float(old["density_tv"])), tiny), 1.0e-3
        ),
        "pressure_overshoot_change": _upper(abs(float(now["pressure_overshoot"]) - float(old["pressure_overshoot"])), 1.0e-3),
        "pressure_undershoot_change": _upper(abs(float(now["pressure_undershoot"]) - float(old["pressure_undershoot"])), 1.0e-3),
        "shock_position_change_cells": _upper(abs(float(now["shock_position_x"]) - float(old["shock_position_x"])) / dx, 0.05),
        "scaled_state_rms_change": _upper(float(now["scaled_state_rms_change"]), 1.0e-6),
        "physicality": _physicality(now),
    }
    return criteria


def _load_history(path: Path) -> list[dict[str, object]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"checkpoint history is empty: {path}")
    records.sort(key=lambda record: int(record["steps"]))
    return records


def _endpoint_state_metadata(path: Path) -> dict[str, object]:
    """Read the saved endpoint file without deriving a checkpoint profile."""

    with np.load(path, allow_pickle=False) as state_file:
        if "state" not in state_file or "x" not in state_file:
            raise ValueError(f"endpoint artifact must contain state and x: {path}")
        return {"path": str(path), "state_shape": list(state_file["state"].shape), "x_points": int(state_file["x"].size)}


def _late_drift(records: list[dict[str, object]], final_step: int) -> dict[str, object]:
    late = [record for record in records if int(record["steps"]) >= final_step - DRIFT_WINDOW_STEPS]
    if len(late) < 2:
        raise ValueError("at least two checkpoints are required for the late-window drift fit")
    pseudo_time = np.asarray([float(record["pseudo_time"]) for record in late])
    positions = np.asarray([float(record["shock_position_x"]) for record in late])
    slope, intercept = np.linalg.lstsq(np.column_stack((pseudo_time, np.ones_like(pseudo_time))), positions, rcond=None)[0]
    trend = "increasing" if slope > 0.0 else "decreasing" if slope < 0.0 else "constant"
    return {
        "window_steps": DRIFT_WINDOW_STEPS,
        "window_start_step": int(late[0]["steps"]),
        "window_end_step": int(late[-1]["steps"]),
        "sample_count": len(late),
        "slope_x_per_pseudo_time": float(slope),
        "intercept_x": float(intercept),
        "trend": trend,
        "method": "ordinary_least_squares_shock_position_x_vs_pseudo_time",
    }


def _trend(comparisons: list[dict[str, object]], name: str) -> dict[str, object]:
    """Classify final-window evolution using only existing pass thresholds.

    All-pass means stationary at the prescribed settlement tolerance.  A
    transition into/out of pass is improving/worsening; when all entries fail,
    the endpoint normalized-margin sign gives the deterministic direction.
    """

    entries = [entry["criteria"][name] for entry in comparisons]
    assert all(isinstance(entry, dict) for entry in entries)
    passes = [bool(entry["pass"]) for entry in entries]
    margins = [float(entry["normalized_margin_to_threshold"]) for entry in entries]
    if all(passes):
        assessment = "stationary"
    elif passes[-1] and not passes[0]:
        assessment = "improving"
    elif not passes[-1] and passes[0]:
        assessment = "worsening"
    elif margins[-1] > margins[0]:
        assessment = "improving"
    elif margins[-1] < margins[0]:
        assessment = "worsening"
    else:
        assessment = "stationary"
    return {
        "assessment": assessment,
        "all_comparisons_pass": all(passes),
        "first_normalized_margin_to_threshold": margins[0],
        "last_normalized_margin_to_threshold": margins[-1],
    }


def _window_comparisons(history: list[dict[str, object]], final_step: int, dx: float) -> list[dict[str, object]]:
    by_step = {int(record["steps"]): record for record in history}
    comparisons: list[dict[str, object]] = []
    for now in history:
        now_step = int(now["steps"])
        if now_step < final_step - 10_000:
            continue
        old_step = now_step - COMPARISON_STEPS
        if old_step not in by_step:
            raise ValueError(f"checkpoint at step {now_step} lacks exact 1,000-step predecessor at step {old_step}")
        comparisons.append({"now_step": now_step, "old_step": old_step, "criteria": _comparison(now, by_step[old_step], dx)})
    if not comparisons:
        raise ValueError("no final-10,000-step checkpoints have an exact 1,000-step predecessor")
    return comparisons


def _classify(
    *,
    data_complete: bool,
    physicality_passes: bool,
    scalar_morphology_settled: bool,
    state_rms_passes: bool,
    aligned_rms_available: bool,
    aligned_rms_passes: bool,
) -> str:
    """Return one of the four mandatory D4 classifications."""

    if not data_complete or not physicality_passes:
        return "MULTIPLE_CRITERIA_BLOCKING"
    if not scalar_morphology_settled:
        return "PHYSICAL_PROFILE_STILL_EVOLVING"
    if not state_rms_passes:
        return "STATE_RMS_ONLY_BLOCKING"
    if aligned_rms_available and aligned_rms_passes:
        return "TRAVELING_PROFILE_SETTLED"
    return "MULTIPLE_CRITERIA_BLOCKING"


def _case_audit(label: str, directory: Path) -> dict[str, object]:
    history = _load_history(directory / "checkpoints.jsonl")
    now = history[-1]
    final_step = int(now["steps"])
    old_step = final_step - COMPARISON_STEPS
    try:
        old = next(record for record in history if int(record["steps"]) == old_step)
    except StopIteration as error:
        raise ValueError(f"{label} lacks the required {COMPARISON_STEPS}-accepted-step checkpoint at step {old_step}") from error
    initial = _endpoint_state_metadata(directory / "initial_state.npz")
    final = _endpoint_state_metadata(directory / "final_state.npz")
    with np.load(directory / "final_state.npz", allow_pickle=False) as state_file:
        x = np.asarray(state_file["x"], dtype=float)
    dx = float(np.mean(np.diff(x)))
    criteria = _comparison(now, old, dx)
    comparisons = _window_comparisons(history, final_step, dx)
    trend_names = tuple(criteria)
    trends = {name: _trend(comparisons, name) for name in trend_names}
    all_window_pass = {name: bool(trends[name]["all_comparisons_pass"]) for name in trend_names}
    non_rms = tuple(name for name in trend_names if name not in ("scaled_state_rms_change", "physicality"))
    aligned_available = False
    scalar_morphology_names = (
        "relative_w10_90_change", "relative_pressure_tv_change", "relative_density_tv_change",
        "pressure_overshoot_change", "pressure_undershoot_change",
    )
    scalar_morphology_stationary = all(trends[name]["assessment"] == "stationary" for name in scalar_morphology_names)
    classification = _classify(
        data_complete=True,
        physicality_passes=all_window_pass["physicality"],
        scalar_morphology_settled=scalar_morphology_stationary and all(all_window_pass[name] for name in non_rms),
        state_rms_passes=all_window_pass["scaled_state_rms_change"],
        aligned_rms_available=aligned_available,
        aligned_rms_passes=False,
    )
    return {
        "case_directory": str(directory),
        "endpoint_artifacts": {"initial_state": initial, "final_state": final},
        "final_comparison": {
            "comparison_accepted_steps": COMPARISON_STEPS,
            "now_step": final_step,
            "old_step": old_step,
            "dx": dx,
            "criteria": criteria,
            "all_eight_pass": all(bool(item["pass"]) for item in criteria.values()),
        },
        "final_10000_step_window": {
            "window_steps": 10_000,
            "comparison_count": len(comparisons),
            "comparisons": comparisons,
            "criterion_trends": trends,
            "trend_method": "stationary iff every exact existing-threshold comparison passes; otherwise pass/fail transition or endpoint normalized-margin direction determines improving/worsening.",
        },
        "traveling_profile": {
            "late_position_drift": _late_drift(history, final_step),
            "scalar_morphology_stationary": scalar_morphology_stationary,
            "scalar_morphology_stationary_basis": list(scalar_morphology_names),
            "shock_aligned_state_rms": {"available": aligned_available, "reason": NO_ALIGNED_RMS_REASON},
        },
        "classification": classification,
        "classification_rule": CLASSIFICATION_RULE,
        "classification_caveat": "TRAVELING_PROFILE_SETTLED cannot be confirmed because aligned checkpoint state snapshots were not persisted.",
    }


def run_audit(root: Path = RESULT_ROOT) -> dict[str, object]:
    """Audit saved M3/M10 artifacts; this function never evolves a solver state."""

    root = Path(root)
    return {
        "audit": "D4 settling bottleneck read-only checkpoint analysis",
        "read_only_policy": "parses persisted checkpoints and endpoint artifacts; does not invoke solver, RHS, or time integrator",
        "cases": {label: _case_audit(label, root / "references" / name) for label, name in CASE_DIRECTORIES.items()},
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _compact_criterion_definitions() -> dict[str, object]:
    """Shared schema metadata; rows store values in this insertion order."""

    definitions: dict[str, object] = {}
    for name, threshold in (
        ("relative_w10_90_change", 1.0e-3),
        ("relative_pressure_tv_change", 1.0e-3),
        ("relative_density_tv_change", 1.0e-3),
        ("pressure_overshoot_change", 1.0e-3),
        ("pressure_undershoot_change", 1.0e-3),
        ("shock_position_change_cells", 0.05),
        ("scaled_state_rms_change", 1.0e-6),
    ):
        definitions[name] = {"threshold": threshold, "row_fields": ["current_value", "pass", "normalized_margin_to_threshold"]}
    definitions["physicality"] = {
        "threshold": "finite and each minimum strictly greater than zero",
        "row_fields": ["finite", "rho_min", "p_min", "pass", "normalized_margin_to_threshold"],
        "zero_bound_formula": "rho_min and p_min normalized margins equal their dimensionless values (value - 0); finite is encoded as true/false.",
    }
    return definitions


def _compact_audit(audit: dict[str, object]) -> dict[str, object]:
    """Serialize all pair evidence once, using positional rows and shared schema."""

    compact_cases: dict[str, object] = {}
    cases = audit["cases"]
    assert isinstance(cases, dict)
    criterion_order = list(_compact_criterion_definitions())
    for label, case in cases.items():
        assert isinstance(case, dict)
        window = case["final_10000_step_window"]
        final = case["final_comparison"]
        traveling = case["traveling_profile"]
        assert isinstance(window, dict) and isinstance(final, dict) and isinstance(traveling, dict)
        rows = []
        for entry in window["comparisons"]:
            assert isinstance(entry, dict)
            values = []
            for name in criterion_order:
                criterion = entry["criteria"][name]
                assert isinstance(criterion, dict)
                if name == "physicality":
                    current = criterion["current_value"]
                    assert isinstance(current, dict)
                    values.append([current["finite"], current["rho_min"], current["p_min"], criterion["pass"], criterion["normalized_margin_to_threshold"]])
                else:
                    values.append([criterion["current_value"], criterion["pass"], criterion["normalized_margin_to_threshold"]])
            rows.append([entry["now_step"], entry["old_step"], values])
        compact_cases[label] = {
            "classification": case["classification"],
            "classification_caveat": case["classification_caveat"],
            "final_comparison_steps": [final["old_step"], final["now_step"]],
            "comparison_count": window["comparison_count"],
            "comparison_row_format": ["now_step", "old_step", "criteria_in_definition_order"],
            "comparison_rows": rows,
            "criterion_trends": window["criterion_trends"],
            "late_position_drift": traveling["late_position_drift"],
            "scalar_morphology_stationary": traveling["scalar_morphology_stationary"],
            "shock_aligned_state_rms": traveling["shock_aligned_state_rms"],
        }
    return {
        "audit": audit["audit"],
        "read_only_policy": audit["read_only_policy"],
        "criterion_definitions": _compact_criterion_definitions(),
        "cases": compact_cases,
    }


def _markdown(audit: dict[str, object]) -> str:
    cases = audit["cases"]
    assert isinstance(cases, dict)
    lines = [
        "# D4 settling-bottleneck audit", "", str(audit["read_only_policy"]), "", "## M3 vs M10", "",
        "| case | classification | final RMS normalized margin | morphology stationary | 20k position trend | drift x/pseudo-time |", 
        "| --- | --- | ---: | :---: | --- | ---: |",
    ]
    for label, case in cases.items():
        assert isinstance(case, dict)
        final = case["final_comparison"]
        traveling = case["traveling_profile"]
        assert isinstance(final, dict) and isinstance(traveling, dict)
        rms = final["criteria"]["scaled_state_rms_change"]
        drift = traveling["late_position_drift"]
        assert isinstance(rms, dict) and isinstance(drift, dict)
        lines.append(f"| {label} | {case['classification']} | {float(rms['normalized_margin_to_threshold']):.6e} | {traveling['scalar_morphology_stationary']} | {drift['trend']} | {float(drift['slope_x_per_pseudo_time']):.6e} |")
    lines.extend(["", "## Per-case evidence", ""])
    for label, case in cases.items():
        assert isinstance(case, dict)
        comparison = case["final_comparison"]
        traveling = case["traveling_profile"]
        assert isinstance(comparison, dict) and isinstance(traveling, dict)
        window = case["final_10000_step_window"]
        assert isinstance(window, dict)
        lines.extend([f"### {label}: {case['classification']}", "", f"Final comparison: steps {comparison['old_step']} to {comparison['now_step']}; all eight pass: {comparison['all_eight_pass']}. Final 10,000-step exact-predecessor comparisons: {window['comparison_count']}.", "", "| criterion | current value | threshold | normalized margin | pass | trend |", "| --- | ---: | ---: | ---: | :---: | --- |"])
        for name, criterion in comparison["criteria"].items():
            assert isinstance(criterion, dict)
            trend = window["criterion_trends"][name]
            assert isinstance(trend, dict)
            if name == "physicality":
                value = criterion["current_value"]
                assert isinstance(value, dict)
                lines.append(f"| physicality (finite/rho_min/p_min) | {value['finite']}/{float(value['rho_min']):.8e}/{float(value['p_min']):.8e} | strict > 0 | {float(criterion['normalized_margin_to_threshold']):.8e} | {criterion['pass']} | {trend['assessment']} |")
            else:
                lines.append("| {name} | {value:.8e} | {threshold:.8e} | {margin:.8e} | {passed} | {trend} |".format(name=name, value=float(criterion["current_value"]), threshold=float(criterion["threshold"]), margin=float(criterion["normalized_margin_to_threshold"]), passed=criterion["pass"], trend=trend["assessment"]))
        drift = traveling["late_position_drift"]
        aligned = traveling["shock_aligned_state_rms"]
        assert isinstance(drift, dict) and isinstance(aligned, dict)
        lines.extend(["", f"Trend method: {window['trend_method']}", "", f"Scalar morphology (W/TV/overshoot) stationary: {traveling['scalar_morphology_stationary']}, even with late 20,000-step position drift {drift['slope_x_per_pseudo_time']:.8e} x/pseudo-time ({drift['trend']}).", "", f"Shock-aligned state RMS available: {aligned['available']}. {aligned['reason']}", "", f"Classification rule: {case['classification_rule']}", "", str(case['classification_caveat']), ""])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULT_ROOT)
    args = parser.parse_args(argv)
    audit = run_audit(args.root)
    output = args.root / "diagnostics_d4"
    output.mkdir(parents=True, exist_ok=True)
    (output / "d4_settling_bottleneck_audit.json").write_text(json.dumps(_json_safe(_compact_audit(audit)), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    (output / "d4_settling_bottleneck_audit.md").write_text(_markdown(audit), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
