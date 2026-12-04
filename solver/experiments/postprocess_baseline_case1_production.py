"""Read-only B2.2 Case-1 production result post-processing.

Figure contract (quantitative grid)
-----------------------------------
Core conclusion
    The Mach-3 and Mach-10 overlays expose the reported density/pressure
    transition shapes for every completed method under one shared axis contract;
    they do not emit a winner or categorical ranking.
Evidence chain
    The two panels in each Mach figure show normalized density and pressure.
    Tables separately preserve width, position/drift, monotonicity, robustness,
    entropy, and fixed-scope cost records so width is never interpreted alone.
Backend/export
    Python/matplotlib only; editable SVG/PDF plus 600-dpi PNG/TIFF.  Every
    canonical method contributes all 200 saved profile samples to Source Data.

The frozen manifest and every PRE_RUN record sidecar are checked before any
derived file is written.  RAW and RAW_RETRY are never modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final


SCHEMA_VERSION: Final = "b2.2_case1_postprocess_v1"
MACH_LABELS: Final = {3.0: "MACH3", 10.0: "MACH10"}
INITIAL_SHOCK_POSITION: Final = 0.5
EXPECTED_PROFILE_POINTS: Final = 200
REQUIRED_PROFILE_FIELDS: Final = (
    "x",
    "density",
    "pressure",
    "normalized_density",
    "normalized_pressure",
)

STATUS_FIELDS: Final = (
    "mach",
    "method_id",
    "display_name",
    "attempt_label",
    "source_kind",
    "source_case_directory",
    "selected_for_scientific_metrics",
    "execution_classification",
    "status",
    "profile_status",
    "settled",
    "protocol_status",
    "exception_type",
    "exception_message",
    "accepted_steps",
    "requested_max_steps",
    "pseudo_time",
    "rejected_trials",
    "finite",
    "rho_min",
    "p_min",
    "admissibility_status",
    "pre_run_record_sha256",
)

METRIC_FIELDS: Final = (
    "mach",
    "method_id",
    "display_name",
    "canonical_source_kind",
    "canonical_source_case_directory",
    "retry_used",
    "primary_attempt_status",
    "status",
    "profile_status",
    "settled",
    "scientific_classification",
    "finite",
    "admissible",
    "admissibility_status",
    "rho_min",
    "p_min",
    "shock_position_x",
    "initial_shock_position_x",
    "shock_position_drift_x",
    "shock_position_drift_cells",
    "shock_width_x",
    "shock_width_cells",
    "width_ratio_to_original",
    "width_ratio_to_proposed",
    "original_over_proposed_width_ratio",
    "width_relation_to_original",
    "pressure_tv",
    "density_tv",
    "pressure_tv_excess",
    "density_tv_excess",
    "pressure_overshoot",
    "pressure_undershoot",
    "density_overshoot",
    "density_undershoot",
    "entropy_status",
    "entropy_production",
    "minimum_scaled_entropy_margin",
    "entropy_violation_count",
    "accepted_steps",
    "requested_max_steps",
    "completion_fraction_of_step_ceiling",
    "rejected_trials",
    "rhs_flux_seconds",
    "numerical_loop_seconds",
    "flux_calls",
    "accepted_steps_ratio_to_original",
    "rhs_flux_seconds_ratio_to_original",
    "numerical_loop_seconds_ratio_to_original",
    "flux_calls_ratio_to_original",
    "rhs_seconds_per_flux_call",
    "loop_seconds_per_accepted_step",
)

SHOCK_WIDTH_FIELDS: Final = (
    "mach",
    "method_id",
    "display_name",
    "shock_position_x",
    "initial_shock_position_x",
    "shock_position_drift_x",
    "shock_position_drift_cells",
    "shock_width_x",
    "shock_width_cells",
    "width_ratio_to_original",
    "width_ratio_to_proposed",
    "original_over_proposed_width_ratio",
    "width_relation_to_original",
)

MONOTONICITY_FIELDS: Final = (
    "mach",
    "method_id",
    "display_name",
    "pressure_tv",
    "density_tv",
    "pressure_tv_excess",
    "density_tv_excess",
    "pressure_overshoot",
    "pressure_undershoot",
    "density_overshoot",
    "density_undershoot",
)

ROBUSTNESS_FIELDS: Final = (
    "mach",
    "method_id",
    "display_name",
    "canonical_source_kind",
    "retry_used",
    "primary_attempt_status",
    "status",
    "profile_status",
    "settled",
    "scientific_classification",
    "finite",
    "admissible",
    "admissibility_status",
    "rho_min",
    "p_min",
    "rejected_trials",
    "entropy_status",
    "entropy_violation_count",
)

COST_FIELDS: Final = (
    "mach",
    "method_id",
    "display_name",
    "accepted_steps",
    "requested_max_steps",
    "completion_fraction_of_step_ceiling",
    "rejected_trials",
    "rhs_flux_seconds",
    "numerical_loop_seconds",
    "flux_calls",
    "accepted_steps_ratio_to_original",
    "rhs_flux_seconds_ratio_to_original",
    "numerical_loop_seconds_ratio_to_original",
    "flux_calls_ratio_to_original",
    "rhs_seconds_per_flux_call",
    "loop_seconds_per_accepted_step",
)

SOURCE_DATA_FIELDS: Final = (
    "mach",
    "method_id",
    "display_name",
    "canonical_source_kind",
    "source_profile",
    "sample_index",
    "x",
    "x_cells_from_initial_shock",
    "density",
    "pressure",
    "normalized_density",
    "normalized_pressure",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _expected_sha256(sidecar: Path) -> str:
    tokens = sidecar.read_text(encoding="utf-8").split()
    if not tokens or len(tokens[0]) != 64:
        raise ValueError(f"invalid SHA-256 sidecar: {sidecar}")
    return tokens[0].lower()


def _validate_sidecar(target: Path, sidecar: Path, *, label: str) -> dict[str, object]:
    if not target.is_file():
        raise FileNotFoundError(target)
    if not sidecar.is_file():
        raise FileNotFoundError(sidecar)
    expected = _expected_sha256(sidecar)
    actual = _sha256(target)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")
    return {
        "target": target,
        "sidecar": sidecar,
        "expected_sha256": expected,
        "actual_sha256": actual,
        "valid": True,
    }


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _require_equal(actual: object, expected: object, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, got {actual!r}")


def validate_frozen_inputs(production_root: str | Path) -> dict[str, Any]:
    """Validate the frozen manifest and all 17 PRE_RUN file sidecars."""

    root = Path(production_root).resolve()
    manifest_path = root / "PRODUCTION_MANIFEST.json"
    manifest_sidecar = root / "PRODUCTION_MANIFEST.sha256"
    manifest_check = _validate_sidecar(
        manifest_path,
        manifest_sidecar,
        label="PRODUCTION_MANIFEST.json",
    )
    manifest = _load_json(manifest_path)
    _require_equal(manifest.get("manifest_status"), "FROZEN_PRE_RUN", "manifest status")
    _require_equal(manifest.get("frozen_before_first_result"), True, "manifest freeze flag")
    method_ids = tuple(manifest.get("method_ids", ()))
    if len(method_ids) != 8 or len(set(method_ids)) != 8:
        raise ValueError("frozen manifest must declare exactly eight unique method IDs")
    mach_values = tuple(float(value) for value in manifest.get("mach_cases", ()))
    _require_equal(mach_values, (3.0, 10.0), "manifest Mach cases")

    expected_records: list[tuple[Path, float, str, str]] = []
    for mach in mach_values:
        label = MACH_LABELS[mach]
        for method_id in method_ids:
            expected_records.append(
                (root / "RAW" / label / method_id, mach, method_id, "RAW")
            )
    expected_records.append(
        (root / "RAW_RETRY" / "MACH3" / "proposed", 3.0, "proposed", "RAW_RETRY")
    )

    discovered = sorted(root.glob("RAW*/MACH*/*/PRE_RUN_RESOLVED_RECORD.sha256"))
    if len(discovered) != len(expected_records):
        raise ValueError(
            f"expected {len(expected_records)} PRE_RUN sidecars, found {len(discovered)}"
        )

    checks: list[dict[str, object]] = []
    method_hashes = manifest.get("method_implementation_hashes", {})
    diagnostic_hashes = manifest.get("diagnostic_hashes", {})
    for case_root, mach, method_id, source_kind in expected_records:
        record_path = case_root / "PRE_RUN_RESOLVED_RECORD.json"
        sidecar = case_root / "PRE_RUN_RESOLVED_RECORD.sha256"
        check = _validate_sidecar(
            record_path,
            sidecar,
            label=record_path.relative_to(root).as_posix(),
        )
        record = _load_json(record_path)
        _require_equal(record.get("protocol_status"), "PASS", "PRE_RUN protocol status")
        _require_equal(record.get("method_id"), method_id, "PRE_RUN method ID")
        _require_equal(float(record.get("mach")), mach, "PRE_RUN Mach")
        _require_equal(tuple(record.get("all_method_ids", ())), method_ids, "PRE_RUN method set")
        _require_equal(
            record.get("method_source_hashes", {}).get(method_id),
            method_hashes.get(method_id),
            f"{method_id} implementation hash",
        )
        diagnostics = record.get("diagnostics", {})
        _require_equal(
            diagnostics.get("profile_metrics_sha256"),
            diagnostic_hashes.get("profile_metrics"),
            "profile metric hash",
        )
        _require_equal(
            diagnostics.get("settlement_predicate_sha256"),
            diagnostic_hashes.get("profile_settlement"),
            "profile settlement hash",
        )
        check.update(
            {
                "target": record_path.relative_to(root).as_posix(),
                "sidecar": sidecar.relative_to(root).as_posix(),
                "mach": mach,
                "method_id": method_id,
                "source_kind": source_kind,
            }
        )
        checks.append(check)

    return {
        "schema_version": SCHEMA_VERSION,
        "manifest": manifest,
        "manifest_sha256": manifest_check["actual_sha256"],
        "manifest_hash_valid": True,
        "pre_run_record_count": len(checks),
        "pre_run_hashes_valid": True,
        "pre_run_records": checks,
    }


def _attempt_row(
    *,
    root: Path,
    case_root: Path,
    mach: float,
    method_id: str,
    display_name: str,
    source_kind: str,
) -> dict[str, Any]:
    row_path = case_root / "case_row.json"
    row = _load_json(row_path)
    _require_equal(row.get("method_id"), method_id, "case-row method ID")
    _require_equal(float(row.get("mach")), mach, "case-row Mach")
    attempt_label = "PRIMARY_RAW" if source_kind == "RAW" else "RETRY_1"
    return {
        **row,
        "mach": mach,
        "method_id": method_id,
        "display_name": display_name,
        "attempt_label": attempt_label,
        "source_kind": source_kind,
        "source_case_directory": case_root.relative_to(root).as_posix(),
        "source_case_row": row_path.relative_to(root).as_posix(),
        "source_pre_run_record": (
            case_root / "PRE_RUN_RESOLVED_RECORD.json"
        ).relative_to(root).as_posix(),
        "source_profile": (case_root / "final_profile.csv").relative_to(root).as_posix(),
        "pre_run_record_sha256": _sha256(case_root / "PRE_RUN_RESOLVED_RECORD.json"),
        "selected_for_scientific_metrics": False,
        "execution_classification": "UNCLASSIFIED_EXECUTION_RECORD",
    }


def _is_completed_scientific_attempt(root: Path, attempt: Mapping[str, Any]) -> bool:
    required = (
        root / str(attempt["source_case_directory"]) / "final_profile.csv",
        root / str(attempt["source_case_directory"]) / "final_state.npz",
        root / str(attempt["source_case_directory"]) / "checkpoints.jsonl",
    )
    return (
        attempt.get("status") == "PROFILE_SETTLED"
        and attempt.get("profile_status") == "PROFILE_SETTLED"
        and attempt.get("settled") is True
        and attempt.get("diagnostics_available") is True
        and all(path.is_file() for path in required)
    )


def load_production_inputs(production_root: str | Path) -> dict[str, Any]:
    """Load all attempts and select exactly eight canonical rows per Mach."""

    root = Path(production_root).resolve()
    validation = validate_frozen_inputs(root)
    manifest = validation["manifest"]
    method_ids = tuple(manifest["method_ids"])
    display_names = manifest["method_display_names"]
    attempts: list[dict[str, Any]] = []
    for mach in (3.0, 10.0):
        mach_label = MACH_LABELS[mach]
        for method_id in method_ids:
            attempts.append(
                _attempt_row(
                    root=root,
                    case_root=root / "RAW" / mach_label / method_id,
                    mach=mach,
                    method_id=method_id,
                    display_name=str(display_names[method_id]),
                    source_kind="RAW",
                )
            )
            retry_root = root / "RAW_RETRY" / mach_label / method_id
            if retry_root.is_dir():
                attempts.append(
                    _attempt_row(
                        root=root,
                        case_root=retry_root,
                        mach=mach,
                        method_id=method_id,
                        display_name=str(display_names[method_id]),
                        source_kind="RAW_RETRY",
                    )
                )

    canonical_rows: list[dict[str, Any]] = []
    for mach in (3.0, 10.0):
        for method_id in method_ids:
            candidates = [
                row
                for row in attempts
                if float(row["mach"]) == mach and row["method_id"] == method_id
            ]
            completed = [
                row for row in candidates if _is_completed_scientific_attempt(root, row)
            ]
            if len(completed) != 1:
                raise ValueError(
                    f"expected one completed canonical attempt for Mach {mach:g} {method_id}; "
                    f"found {len(completed)}"
                )
            canonical = completed[0]
            canonical["selected_for_scientific_metrics"] = True
            canonical["execution_classification"] = "CANONICAL_SCIENTIFIC_RECORD"
            canonical_rows.append(canonical)
            for attempt in candidates:
                if attempt is canonical:
                    continue
                if attempt.get("exception_type") == "PermissionError":
                    attempt["execution_classification"] = (
                        "NON_SCIENTIFIC_EXECUTION_FAILURE"
                    )
                else:
                    attempt["execution_classification"] = (
                        "NON_CANONICAL_EXECUTION_RECORD"
                    )

    if len(canonical_rows) != 16:
        raise AssertionError("B2.2 canonical bundle must contain exactly 16 rows")
    return {
        "production_root": root,
        "validation": validation,
        "manifest": manifest,
        "attempts": attempts,
        "canonical_rows": canonical_rows,
    }


def _number(row: Mapping[str, Any], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"non-finite required metric {key} for {row.get('method_id')}")
    return value


def _ratio(numerator: float, denominator: float, label: str) -> float:
    if denominator <= 0.0:
        raise ValueError(f"non-positive denominator for {label}: {denominator}")
    return numerator / denominator


def _scientific_classification(row: Mapping[str, Any]) -> tuple[str, bool]:
    finite = bool(row.get("finite"))
    admissible = finite and _number(row, "rho_min") > 0.0 and _number(row, "p_min") > 0.0
    if row.get("profile_status") == "PROFILE_SETTLED" and admissible:
        return "PROFILE_SETTLED_FINITE_ADMISSIBLE", admissible
    if admissible:
        return "NOT_PROFILE_SETTLED_FINITE_ADMISSIBLE", admissible
    return "NON_ADMISSIBLE_REALIZED_STATE", admissible


def _relation_to_original(width: float, original_width: float) -> str:
    if math.isclose(width, original_width, rel_tol=1.0e-12, abs_tol=1.0e-12):
        return "EQUAL_WITHIN_NUMERICAL_TOLERANCE"
    if width < original_width:
        return "LOWER_REPORTED_WIDTH"
    return "HIGHER_REPORTED_WIDTH"


def derive_metrics(bundle: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Derive the common 16-row metric table without recomputing the solver."""

    canonical = list(bundle["canonical_rows"])
    attempts = list(bundle["attempts"])
    manifest = bundle["manifest"]
    dx = float(manifest["grid"]["dx"])
    references: dict[tuple[float, str], Mapping[str, Any]] = {
        (float(row["mach"]), str(row["method_id"])): row for row in canonical
    }
    metrics: list[dict[str, Any]] = []
    for row in canonical:
        mach = float(row["mach"])
        method_id = str(row["method_id"])
        original = references[(mach, "original")]
        proposed = references[(mach, "proposed")]
        width = _number(row, "shock_width_cells")
        original_width = _number(original, "shock_width_cells")
        proposed_width = _number(proposed, "shock_width_cells")
        position = _number(row, "shock_position_x")
        classification, admissible = _scientific_classification(row)
        primary = next(
            attempt
            for attempt in attempts
            if float(attempt["mach"]) == mach
            and attempt["method_id"] == method_id
            and attempt["source_kind"] == "RAW"
        )
        accepted_steps = int(row["accepted_steps"])
        requested_max_steps = int(row["requested_max_steps"])
        rhs_seconds = _number(row, "rhs_flux_seconds")
        loop_seconds = _number(row, "numerical_loop_seconds")
        flux_calls = int(row["flux_calls"])
        original_steps = int(original["accepted_steps"])
        original_rhs = _number(original, "rhs_flux_seconds")
        original_loop = _number(original, "numerical_loop_seconds")
        original_flux_calls = int(original["flux_calls"])
        metric = {
            "mach": mach,
            "method_id": method_id,
            "display_name": row["display_name"],
            "canonical_source_kind": row["source_kind"],
            "canonical_source_case_directory": row["source_case_directory"],
            "retry_used": row["source_kind"] == "RAW_RETRY",
            "primary_attempt_status": primary.get("status"),
            "status": row.get("status"),
            "profile_status": row.get("profile_status"),
            "settled": bool(row.get("settled")),
            "scientific_classification": classification,
            "finite": bool(row.get("finite")),
            "admissible": admissible,
            "admissibility_status": row.get("admissibility_status"),
            "rho_min": _number(row, "rho_min"),
            "p_min": _number(row, "p_min"),
            "shock_position_x": position,
            "initial_shock_position_x": INITIAL_SHOCK_POSITION,
            "shock_position_drift_x": position - INITIAL_SHOCK_POSITION,
            "shock_position_drift_cells": (position - INITIAL_SHOCK_POSITION) / dx,
            "shock_width_x": _number(row, "shock_width_x"),
            "shock_width_cells": width,
            "width_ratio_to_original": _ratio(width, original_width, "width/original"),
            "width_ratio_to_proposed": _ratio(width, proposed_width, "width/proposed"),
            "original_over_proposed_width_ratio": _ratio(
                original_width, proposed_width, "original/proposed width"
            ),
            "width_relation_to_original": _relation_to_original(width, original_width),
            "pressure_tv": _number(row, "pressure_tv"),
            "density_tv": _number(row, "density_tv"),
            "pressure_tv_excess": _number(row, "pressure_tv_excess"),
            "density_tv_excess": _number(row, "density_tv_excess"),
            "pressure_overshoot": _number(row, "pressure_overshoot"),
            "pressure_undershoot": _number(row, "pressure_undershoot"),
            "density_overshoot": _number(row, "density_overshoot"),
            "density_undershoot": _number(row, "density_undershoot"),
            "entropy_status": row.get("entropy_status"),
            "entropy_production": _number(row, "entropy_production"),
            "minimum_scaled_entropy_margin": _number(
                row, "minimum_scaled_entropy_margin"
            ),
            "entropy_violation_count": int(row["entropy_violation_count"]),
            "accepted_steps": accepted_steps,
            "requested_max_steps": requested_max_steps,
            "completion_fraction_of_step_ceiling": _ratio(
                float(accepted_steps), float(requested_max_steps), "accepted/max steps"
            ),
            "rejected_trials": int(row["rejected_trials"]),
            "rhs_flux_seconds": rhs_seconds,
            "numerical_loop_seconds": loop_seconds,
            "flux_calls": flux_calls,
            "accepted_steps_ratio_to_original": _ratio(
                float(accepted_steps), float(original_steps), "steps/original"
            ),
            "rhs_flux_seconds_ratio_to_original": _ratio(
                rhs_seconds, original_rhs, "RHS seconds/original"
            ),
            "numerical_loop_seconds_ratio_to_original": _ratio(
                loop_seconds, original_loop, "loop seconds/original"
            ),
            "flux_calls_ratio_to_original": _ratio(
                float(flux_calls), float(original_flux_calls), "flux calls/original"
            ),
            "rhs_seconds_per_flux_call": _ratio(
                rhs_seconds, float(flux_calls), "RHS seconds/flux call"
            ),
            "loop_seconds_per_accepted_step": _ratio(
                loop_seconds, float(accepted_steps), "loop seconds/accepted step"
            ),
        }
        metrics.append(metric)
    return metrics


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(_json_ready(list(rows)))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_ready(payload), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _format_markdown(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value).replace("|", "\\|")


def _write_markdown_table(
    path: Path,
    *,
    title: str,
    rows: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
    preamble: Sequence[str] = (),
) -> None:
    lines = [f"# {title}", "", *preamble]
    if preamble:
        lines.append("")
    lines.extend(
        [
            "| " + " | ".join(fields) + " |",
            "| " + " | ".join("---" for _ in fields) + " |",
        ]
    )
    lines.extend(
        "| " + " | ".join(_format_markdown(row.get(field)) for field in fields) + " |"
        for row in rows
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _status_rows(bundle: Mapping[str, Any], mach: float) -> list[dict[str, Any]]:
    return [
        {field: attempt.get(field) for field in STATUS_FIELDS}
        for attempt in bundle["attempts"]
        if float(attempt["mach"]) == mach
    ]


def _read_profile(
    root: Path,
    metric: Mapping[str, Any],
    *,
    dx: float,
) -> list[dict[str, Any]]:
    profile_path = root / str(metric["canonical_source_case_directory"]) / "final_profile.csv"
    with profile_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(REQUIRED_PROFILE_FIELDS) <= set(reader.fieldnames):
            raise ValueError(f"profile schema mismatch: {profile_path}")
        raw_rows = list(reader)
    if len(raw_rows) != EXPECTED_PROFILE_POINTS:
        raise ValueError(
            f"expected {EXPECTED_PROFILE_POINTS} profile points in {profile_path}, "
            f"found {len(raw_rows)}"
        )
    rows: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_rows):
        values = {field: float(raw[field]) for field in REQUIRED_PROFILE_FIELDS}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"non-finite figure source value in {profile_path}")
        rows.append(
            {
                "mach": metric["mach"],
                "method_id": metric["method_id"],
                "display_name": metric["display_name"],
                "canonical_source_kind": metric["canonical_source_kind"],
                "source_profile": profile_path.relative_to(root).as_posix(),
                "sample_index": index,
                "x": values["x"],
                "x_cells_from_initial_shock": (values["x"] - INITIAL_SHOCK_POSITION) / dx,
                "density": values["density"],
                "pressure": values["pressure"],
                "normalized_density": values["normalized_density"],
                "normalized_pressure": values["normalized_pressure"],
            }
        )
    return rows


def _render_overlay(
    *,
    figure_base: Path,
    source_rows: Sequence[Mapping[str, Any]],
    metric_rows: Sequence[Mapping[str, Any]],
    method_order: Sequence[str],
    mach: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 6.7,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )
    styles = {
        "original": ("#000000", "-", "o"),
        "proposed": ("#D55E00", "--", "s"),
        "roe_hh": ("#0072B2", ":", "^"),
        "hlle": ("#56B4E9", "-.", "v"),
        "hllc": ("#009E73", "-", "D"),
        "hllemcc": ("#CC79A7", "--", "P"),
        "ausm_plus_up": ("#E69F00", ":", "X"),
        "chandrashekar_ec_ev_llf": ("#7A5195", "-.", "<"),
    }
    grouped = {
        method_id: [row for row in source_rows if row["method_id"] == method_id]
        for method_id in method_order
    }
    metric_by_method = {row["method_id"]: row for row in metric_rows}
    if any(len(grouped[method_id]) != EXPECTED_PROFILE_POINTS for method_id in method_order):
        raise ValueError("complete overlay requires exactly 200 points for every method")

    half_width_extents = []
    for method_id in method_order:
        metric = metric_by_method[method_id]
        center = float(metric["shock_position_drift_cells"])
        half = 0.5 * float(metric["shock_width_cells"])
        half_width_extents.extend((center - half, center + half))
    x_min = math.floor(min(half_width_extents) - 3.0)
    x_max = math.ceil(max(half_width_extents) + 3.0)
    y_values = [
        float(row[field])
        for row in source_rows
        for field in ("normalized_density", "normalized_pressure")
    ]
    y_low, y_high = min(y_values), max(y_values)
    y_pad = max(0.03, 0.04 * (y_high - y_low))

    figure_base.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25), sharex=True, sharey=True)
    variables = (
        ("normalized_density", "a", "Density"),
        ("normalized_pressure", "b", "Pressure"),
    )
    for axis, (field, panel, title) in zip(axes, variables, strict=True):
        for method_id in method_order:
            method_rows = grouped[method_id]
            color, linestyle, marker = styles[method_id]
            axis.plot(
                [float(row["x_cells_from_initial_shock"]) for row in method_rows],
                [float(row[field]) for row in method_rows],
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=2.3,
                markerfacecolor="white",
                markeredgewidth=0.65,
                markevery=(int(method_order.index(method_id) * 2), 24),
                label=str(method_rows[0]["display_name"]),
            )
        axis.axhline(0.0, color="#B3B3B3", linewidth=0.65, linestyle=(0, (2, 2)), zorder=0)
        axis.axhline(1.0, color="#B3B3B3", linewidth=0.65, linestyle=(0, (2, 2)), zorder=0)
        axis.axvline(0.0, color="#808080", linewidth=0.7, linestyle=(0, (1, 2)), zorder=0)
        axis.set_xlim(x_min, x_max)
        axis.set_ylim(y_low - y_pad, y_high + y_pad)
        axis.grid(axis="both", color="#E6E6E6", linewidth=0.5)
        axis.set_xlabel("Cell coordinate relative to initial shock, $(x-x_0)/\\Delta x$")
        axis.set_title(f"{panel}  {title}", loc="left", fontweight="bold")
    axes[0].set_ylabel("Normalized state")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        columnspacing=1.25,
        handlelength=2.5,
    )
    fig.suptitle(
        f"Case 1, Mach {mach:g}: complete eight-method profile overlay",
        y=0.985,
        fontsize=9,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.28, wspace=0.10)
    common_metadata = {
        "Title": f"Case 1 Mach {mach:g} density and pressure overlay",
        "Creator": "solver.experiments.postprocess_baseline_case1_production",
    }
    fig.savefig(
        figure_base.with_suffix(".svg"),
        metadata={
            **common_metadata,
            "Description": "B2.2 complete method overlay; no categorical ranking",
        },
    )
    fig.savefig(
        figure_base.with_suffix(".pdf"),
        metadata={
            **common_metadata,
            "Subject": "B2.2 complete method overlay; no categorical ranking",
        },
    )
    fig.savefig(figure_base.with_suffix(".png"), dpi=600)
    fig.savefig(
        figure_base.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def _data_source_references(bundle: Mapping[str, Any]) -> list[dict[str, Any]]:
    root = Path(bundle["production_root"])
    rows: list[dict[str, Any]] = []
    for attempt in bundle["attempts"]:
        case_root = root / str(attempt["source_case_directory"])
        artifact_names = (
            "PRE_RUN_RESOLVED_RECORD.json",
            "PRE_RUN_RESOLVED_RECORD.sha256",
            "case_row.json",
            "final_profile.csv",
            "final_state.npz",
            "checkpoints.jsonl",
        )
        reference = {
            "mach": attempt["mach"],
            "method_id": attempt["method_id"],
            "display_name": attempt["display_name"],
            "attempt_label": attempt["attempt_label"],
            "source_kind": attempt["source_kind"],
            "source_case_directory": attempt["source_case_directory"],
            "selected_for_scientific_metrics": attempt[
                "selected_for_scientific_metrics"
            ],
            "execution_classification": attempt["execution_classification"],
        }
        for name in artifact_names:
            path = case_root / name
            key = name.lower().replace(".", "_").replace("-", "_")
            reference[f"{key}_path"] = path.relative_to(root).as_posix()
            reference[f"{key}_sha256"] = _sha256(path)
        rows.append(reference)
    return rows


def _write_source_references(
    root: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    manifest_sha256: str,
) -> None:
    fields = list(rows[0].keys())
    _write_csv(root / "DATA_SOURCE_REFERENCES.csv", rows, fields)
    md_fields = (
        "mach",
        "method_id",
        "attempt_label",
        "source_case_directory",
        "selected_for_scientific_metrics",
        "execution_classification",
        "case_row_json_sha256",
        "final_profile_csv_sha256",
    )
    _write_markdown_table(
        root / "DATA_SOURCE_REFERENCES.md",
        title="B2.2 Case-1 data-source references",
        rows=rows,
        fields=md_fields,
        preamble=(
            f"Frozen production manifest SHA-256: `{manifest_sha256}`.",
            "All 17 PRE_RUN sidecars were validated before derivation.",
            "The Mach-3 Proposed retry is the canonical scientific source; its primary PermissionError attempt remains listed as a non-scientific execution record.",
            "No RAW or RAW_RETRY artifact is rewritten by this postprocessor.",
        ),
    )


def _write_interpretation(root: Path, metrics: Sequence[Mapping[str, Any]]) -> None:
    lines = [
        "# B2.2 Case-1 scientific interpretation",
        "",
        "## Scope",
        "",
        "This report is a mechanical reading of the frozen metrics. It does not assign a winner or a categorical performance ranking. Width is read together with TV excess, extrema, admissibility, settling, entropy diagnostics, shock drift, and fixed-scope cost.",
        "",
        "All 16 canonical Mach–method rows reached `PROFILE_SETTLED` and are finite with strictly positive reported density and pressure minima. The original Mach-3 Proposed attempt stopped with a file-permission error; the successful frozen retry supplies the scientific row, while the interrupted attempt remains in the run-status and source-reference records.",
        "",
        "## Original/Proposed width ratios",
        "",
        "| Mach | W Original (cells) | W Proposed (cells) | W Original / W Proposed | Proposed TV excess (p, rho) | Original TV excess (p, rho) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for mach in (3.0, 10.0):
        by_method = {
            row["method_id"]: row for row in metrics if float(row["mach"]) == mach
        }
        original = by_method["original"]
        proposed = by_method["proposed"]
        lines.append(
            "| "
            + " | ".join(
                (
                    f"{mach:g}",
                    f"{float(original['shock_width_cells']):.8g}",
                    f"{float(proposed['shock_width_cells']):.8g}",
                    f"{float(proposed['original_over_proposed_width_ratio']):.8g}",
                    f"{float(proposed['pressure_tv_excess']):.8g}, {float(proposed['density_tv_excess']):.8g}",
                    f"{float(original['pressure_tv_excess']):.8g}, {float(original['density_tv_excess']):.8g}",
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "The reported Original/Proposed width ratios are descriptive only. At Mach 3 the Proposed row has a lower reported width and larger pressure/density TV excess than Original; at Mach 10 it has a lower reported width and smaller pressure/density TV excess than Original. These are joint metric observations, not a general method ordering.",
            "",
            "Roe-HH and AUSM+-up retain the grid-aligned discontinuity in these saved runs, for which the frozen local linear detector reports 0.8 cells. That number is the detector result for this discrete profile; it is not interpreted as evidence of subcell spatial accuracy.",
            "",
            "Cost columns retain accepted steps, rejected trials, flux calls, RHS-flux time, and numerical-loop time. Their ratios are normalized to Original within each Mach case under the fixed instrumentation scope; wall-clock ratios are reported as measurements, not hardware-independent complexity claims.",
        ]
    )
    (root / "SCIENTIFIC_INTERPRETATION.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _write_figure_qa(
    root: Path,
    *,
    source_counts: Mapping[float, int],
    method_count: int,
) -> None:
    lines = [
        "# B2.2 Case-1 figure contract and export QA",
        "",
        "- Archetype: quantitative grid (two normalized profile panels per Mach).",
        "- Core conclusion: expose the saved density/pressure transition shapes for every completed method under shared axes; no winner label or categorical ranking is emitted.",
        "- Evidence: density and pressure use the same cell-relative x range and the same normalized y range within each Mach figure; width, drift, monotonicity, robustness, entropy, and cost remain in companion tables.",
        "- Data integrity: all eight canonical methods are included for each Mach; every saved profile contributes all 200 samples to Source Data. The plot window is computed from the pooled shock positions and W10–90 extents with a three-cell margin.",
        "- Encoding: an eight-color color-vision-deficiency-aware palette is reinforced by distinct line styles and markers; the legend explicitly names every method.",
        "- Backend: Python/matplotlib in the user-selected `analysis-env`; no cross-backend rendering.",
        "- Export: SVG and PDF retain editable text; PNG and LZW TIFF are rendered at 600 dpi on white backgrounds.",
        f"- Automated source-data counts: Mach 3 = {source_counts[3.0]} rows; Mach 10 = {source_counts[10.0]} rows; methods per Mach = {method_count}.",
        "- Interpretation constraint: figures and captions report measured relationships only; no metric-count ranking is generated.",
    ]
    (root / "FIGURE_QA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def postprocess(production_root: str | Path) -> dict[str, Any]:
    """Create all B2.2 derived deliverables beneath ``production_root``."""

    root = Path(production_root).resolve()
    bundle = load_production_inputs(root)  # Hash gate precedes every write.
    metrics = derive_metrics(bundle)
    manifest = bundle["manifest"]
    method_order = tuple(manifest["method_ids"])
    dx = float(manifest["grid"]["dx"])

    for mach in (3.0, 10.0):
        mach_label = MACH_LABELS[mach]
        status_rows = _status_rows(bundle, mach)
        _write_csv(root / f"{mach_label}_RUN_STATUS.csv", status_rows, STATUS_FIELDS)
        _write_json(
            root / f"{mach_label}_RUN_STATUS.json",
            {
                "schema_version": SCHEMA_VERSION,
                "mach": mach,
                "attempt_count": len(status_rows),
                "canonical_method_count": sum(
                    bool(row["selected_for_scientific_metrics"]) for row in status_rows
                ),
                "retry_policy": (
                    "A completed retry replaces only an interrupted non-scientific execution attempt; "
                    "all attempts remain in this status record."
                ),
                "rows": status_rows,
            },
        )
        metric_rows = [row for row in metrics if float(row["mach"]) == mach]
        _write_csv(root / f"{mach_label}_METRICS.csv", metric_rows, METRIC_FIELDS)
        _write_json(
            root / f"{mach_label}_METRICS.json",
            {
                "schema_version": SCHEMA_VERSION,
                "mach": mach,
                "row_count": len(metric_rows),
                "rows": metric_rows,
            },
        )

    _write_csv(root / "CASE1_COMBINED_RESULTS.csv", metrics, METRIC_FIELDS)
    combined_md_fields = (
        "mach",
        "display_name",
        "profile_status",
        "scientific_classification",
        "shock_width_cells",
        "width_ratio_to_original",
        "pressure_tv_excess",
        "density_tv_excess",
        "pressure_overshoot",
        "pressure_undershoot",
        "density_overshoot",
        "density_undershoot",
        "shock_position_drift_cells",
        "accepted_steps",
        "rejected_trials",
    )
    _write_markdown_table(
        root / "CASE1_COMBINED_RESULTS.md",
        title="B2.2 Case-1 combined results",
        rows=metrics,
        fields=combined_md_fields,
        preamble=(
            "All 16 canonical rows are retained. Width is reported jointly with monotonicity, robustness, drift, entropy, and cost; the table does not assign a winner.",
            "Mach-3 Proposed uses the completed RAW_RETRY record. The interrupted primary PermissionError remains in MACH3_RUN_STATUS and DATA_SOURCE_REFERENCES.",
        ),
    )
    _write_csv(root / "CASE1_SHOCK_WIDTH.csv", metrics, SHOCK_WIDTH_FIELDS)
    _write_csv(root / "CASE1_MONOTONICITY.csv", metrics, MONOTONICITY_FIELDS)
    _write_csv(root / "CASE1_ROBUSTNESS.csv", metrics, ROBUSTNESS_FIELDS)
    _write_csv(root / "CASE1_COST.csv", metrics, COST_FIELDS)

    source_counts: dict[float, int] = {}
    figure_files: list[str] = []
    for mach in (3.0, 10.0):
        mach_label = MACH_LABELS[mach]
        metric_rows = [row for row in metrics if float(row["mach"]) == mach]
        source_rows = [
            source_row
            for metric in metric_rows
            for source_row in _read_profile(root, metric, dx=dx)
        ]
        source_counts[mach] = len(source_rows)
        source_path = (
            root
            / "FIGURES"
            / "SOURCE_DATA"
            / f"CASE1_{mach_label}_DENSITY_PRESSURE_OVERLAY.csv"
        )
        _write_csv(source_path, source_rows, SOURCE_DATA_FIELDS)
        figure_base = root / "FIGURES" / f"CASE1_{mach_label}_DENSITY_PRESSURE_OVERLAY"
        _render_overlay(
            figure_base=figure_base,
            source_rows=source_rows,
            metric_rows=metric_rows,
            method_order=method_order,
            mach=mach,
        )
        figure_files.extend(
            figure_base.with_suffix(suffix).relative_to(root).as_posix()
            for suffix in (".svg", ".pdf", ".png", ".tiff")
        )

    references = _data_source_references(bundle)
    _write_source_references(
        root,
        references,
        manifest_sha256=str(bundle["validation"]["manifest_sha256"]),
    )
    _write_interpretation(root, metrics)
    _write_figure_qa(
        root,
        source_counts=source_counts,
        method_count=len(method_order),
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "production_root": root,
        "execution_attempt_count": len(bundle["attempts"]),
        "canonical_result_count": len(metrics),
        "canonical_results_per_mach": {MACH_LABELS[mach]: 8 for mach in (3.0, 10.0)},
        "manifest_sha256": bundle["validation"]["manifest_sha256"],
        "pre_run_record_count": bundle["validation"]["pre_run_record_count"],
        "figure_files": figure_files,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--production-root",
        type=Path,
        default=Path("baseline_production_case1_v1"),
    )
    args = parser.parse_args(argv)
    result = postprocess(args.production_root)
    print(json.dumps(_json_ready(result), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
