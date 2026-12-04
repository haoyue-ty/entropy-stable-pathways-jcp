"""Frozen-grid feasibility and selection logic for steady normal shocks."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from solver.diagnostics.steady_normal_shock import (
    compare_steady_profiles,
    overshoot_gate_limit,
    tv_excess_gate_limit,
)


QAA_SATURATED = Decimal("13.2")
GRID_SPACING = Decimal("0.025")
COARSE_RATIOS = tuple(
    Decimal(value) for value in ("1.0", "0.8", "0.6", "0.4", "0.3", "0.2")
)
ZERO_EXTENSION = tuple(Decimal(value) for value in ("0.15", "0.10", "0.05", "0"))
FAILURE_CODES = (
    "gmres_exhausted",
    "line_search_exhausted",
    "newton_exhausted",
    "preconditioner_failure",
    "jvp_perturbation_failure",
    "nonfinite_state",
    "nonphysical_state",
    "pseudo_cfl_floor",
    "reject_limit",
    "steady_step_limit",
    "attempt_limit",
    "ptc_no_progress",
    "steady_branch_mismatch",
    "unexpected_error",
)


@dataclass(frozen=True)
class CandidateFeasibility:
    """Primary feasibility and explicitly secondary comparisons for one Mach."""

    mach: float
    ratio: float
    q_aa: float
    feasible: bool
    primary_reasons: tuple[str, ...]
    width_reduction: float
    legacy_comparison_passed: bool | None


@dataclass(frozen=True)
class QaaDecision:
    """Minimum shared feasible point on the predeclared evaluated grid."""

    selected_ratio: float | None
    selected_qaa: float | None
    evaluated_ratios: tuple[float, ...]
    mach3_feasible_ratios: tuple[float, ...]
    mach10_feasible_ratios: tuple[float, ...]
    shared_feasible_ratios: tuple[float, ...]
    reason: str


@dataclass(frozen=True)
class PostSelectionValidation:
    """Mach 1.5/5 outcomes at an immutable selected coefficient."""

    selected_qaa: float
    passed: bool
    rows: tuple[dict[str, Any], ...]


def _decimal_ratio(value: object) -> Decimal:
    ratio = Decimal(str(value))
    if not ratio.is_finite() or ratio < 0 or ratio > 1:
        raise ValueError("q_aa ratio must be finite and lie in [0, 1]")
    return ratio


def coarse_qaa_ratios() -> tuple[float, ...]:
    """Return the exact frozen coarse scan in descending execution order."""

    return tuple(float(value) for value in COARSE_RATIOS)


def refine_qaa_ratios(evaluated: Mapping[float, bool]) -> tuple[float, ...]:
    """Generate only frozen extension and transition-refinement points."""

    statuses = {_decimal_ratio(key): bool(value) for key, value in evaluated.items()}
    additions: set[Decimal] = set()
    ordered = sorted(statuses, reverse=True)
    for upper, lower in zip(ordered, ordered[1:]):
        if statuses[upper] == statuses[lower]:
            continue
        point = upper - GRID_SPACING
        while point > lower:
            if point not in statuses:
                additions.add(point)
            point -= GRID_SPACING
    if statuses.get(Decimal("0.2"), False):
        additions.update(value for value in ZERO_EXTENSION if value not in statuses)
    return tuple(float(value) for value in sorted(additions, reverse=True))


def _spatial_gate_reasons(
    row: Mapping[str, Any], reference: Mapping[str, Any]
) -> list[str]:
    reasons: list[str] = []
    for field in (
        "pressure_overshoot",
        "pressure_undershoot",
        "density_overshoot",
        "density_undershoot",
    ):
        value = float(row.get(field, float("nan")))
        reference_value = float(reference.get(field, float("nan")))
        if not (
            np.isfinite(value)
            and np.isfinite(reference_value)
            and value <= overshoot_gate_limit(reference_value)
        ):
            reasons.append(f"{field}_same_family")
    for field in ("pressure_tv_excess", "density_tv_excess"):
        value = float(row.get(field, float("nan")))
        reference_value = float(reference.get(field, float("nan")))
        if not (
            np.isfinite(value)
            and np.isfinite(reference_value)
            and value <= tv_excess_gate_limit(reference_value)
        ):
            reasons.append(f"{field}_same_family")
    return reasons


def classify_candidate(
    *,
    mach: float,
    ratio: float,
    startup_rows: Sequence[Mapping[str, Any]],
    same_family_reference: Mapping[str, Any],
    invariance: Any,
    legacy_reference: Mapping[str, Any] | None = None,
) -> CandidateFeasibility:
    """Apply every primary gate using only the same-family saturated reference."""

    decimal_ratio = _decimal_ratio(ratio)
    reasons: list[str] = []
    if len(startup_rows) != 2:
        reasons.append("startup_matrix")
    startup_cfls = {
        float(row["initial_cfl"])
        for row in startup_rows
        if "initial_cfl" in row
    }
    if startup_cfls and startup_cfls != {0.05, 0.1}:
        reasons.append("startup_matrix")
    for row in startup_rows:
        if row.get("status") != "completed":
            reasons.append("startup_failure")
            continue
        r_abs = float(row.get("r_abs", float("nan")))
        r_rel = float(row.get("r_rel", float("nan")))
        if not np.isfinite(r_abs) or r_abs > 1.0e-8:
            reasons.append("steady_absolute_residual")
        if not np.isfinite(r_rel) or r_rel > 1.0e-10:
            reasons.append("steady_relative_residual")
        rho_min = float(row.get("rho_min", float("nan")))
        p_min = float(row.get("p_min", float("nan")))
        if not np.isfinite(rho_min) or rho_min <= 0.0:
            reasons.append("density_positivity")
        if not np.isfinite(p_min) or p_min <= 0.0:
            reasons.append("pressure_positivity")
        pressure_ratio = float(
            row.get("pressure_min_over_upstream", float("nan"))
        )
        if not np.isfinite(pressure_ratio) or pressure_ratio < 0.98:
            reasons.append("pressure_minimum")
        pressure_undershoot = float(
            row.get("pressure_undershoot", float("nan"))
        )
        if not np.isfinite(pressure_undershoot) or pressure_undershoot > 0.02:
            reasons.append("pressure_undershoot_absolute")
        entropy_margin = float(
            row.get("minimum_scaled_entropy_margin", float("nan"))
        )
        psd_margin = float(row.get("minimum_scaled_psd_margin", float("nan")))
        if not np.isfinite(entropy_margin) or entropy_margin < -1.0e-12:
            reasons.append("entropy_margin")
        if not np.isfinite(psd_margin) or psd_margin < -1.0e-11:
            reasons.append("psd_margin")
        reasons.extend(_spatial_gate_reasons(row, same_family_reference))
    if not bool(getattr(invariance, "passed", False)):
        reasons.append("steady_branch_mismatch")
    primary_reasons = tuple(dict.fromkeys(reasons))

    reference_width = float(
        same_family_reference.get("shock_width_cells", float("nan"))
    )
    candidate_widths = [
        float(row.get("shock_width_cells", float("nan"))) for row in startup_rows
    ]
    if (
        np.isfinite(reference_width)
        and reference_width > 0.0
        and candidate_widths
        and np.all(np.isfinite(candidate_widths))
    ):
        width_reduction = float(1.0 - np.mean(candidate_widths) / reference_width)
    else:
        width_reduction = float("nan")

    legacy_comparison: bool | None = None
    if legacy_reference is not None:
        legacy_comparison = all(
            not _spatial_gate_reasons(row, legacy_reference) for row in startup_rows
        )
    return CandidateFeasibility(
        mach=float(mach),
        ratio=float(decimal_ratio),
        q_aa=float(QAA_SATURATED * decimal_ratio),
        feasible=not primary_reasons,
        primary_reasons=primary_reasons,
        width_reduction=width_reduction,
        legacy_comparison_passed=legacy_comparison,
    )


def reference_solver_qualified(
    startup_rows: Sequence[Mapping[str, Any]], invariance: Any
) -> bool:
    """Qualify the common solver without applying candidate spatial gates."""

    if len(startup_rows) != 2 or not bool(getattr(invariance, "passed", False)):
        return False
    cfls = {float(row.get("initial_cfl", float("nan"))) for row in startup_rows}
    if cfls != {0.05, 0.1}:
        return False
    for row in startup_rows:
        if row.get("status") != "completed":
            return False
        checks = (
            float(row.get("r_abs", float("nan"))) <= 1.0e-8,
            float(row.get("r_rel", float("nan"))) <= 1.0e-10,
            float(row.get("rho_min", float("nan"))) > 0.0,
            float(row.get("p_min", float("nan"))) > 0.0,
            float(row.get("minimum_scaled_entropy_margin", float("nan")))
            >= -1.0e-12,
            float(row.get("minimum_scaled_psd_margin", float("nan")))
            >= -1.0e-11,
        )
        values = [
            float(row.get(field, float("nan")))
            for field in (
                "r_abs",
                "r_rel",
                "rho_min",
                "p_min",
                "minimum_scaled_entropy_margin",
                "minimum_scaled_psd_margin",
            )
        ]
        if not all(checks) or not np.all(np.isfinite(values)):
            return False
    return True


def classify_post_selection(
    *,
    mach: float,
    ratio: float,
    selected_rows: Sequence[Mapping[str, Any]],
    reference_rows: Sequence[Mapping[str, Any]],
    selected_invariance: Any,
    reference_invariance: Any,
) -> CandidateFeasibility:
    """Reapply the common-solver and all primary gates after selection."""

    if not reference_solver_qualified(reference_rows, reference_invariance):
        decimal_ratio = _decimal_ratio(ratio)
        return CandidateFeasibility(
            mach=float(mach),
            ratio=float(decimal_ratio),
            q_aa=float(QAA_SATURATED * decimal_ratio),
            feasible=False,
            primary_reasons=("post_selection_reference_solver_failure",),
            width_reduction=float("nan"),
            legacy_comparison_passed=None,
        )
    return classify_candidate(
        mach=mach,
        ratio=ratio,
        startup_rows=selected_rows,
        same_family_reference=_reference_summary(reference_rows),
        invariance=selected_invariance,
    )


def select_shared_qaa(
    by_mach: Mapping[float, Sequence[CandidateFeasibility]],
    evaluated_ratios: Sequence[float],
) -> QaaDecision:
    """Select only the minimum point in F3 intersect F10 intersect Q_eval."""

    evaluated = {_decimal_ratio(value) for value in evaluated_ratios}

    def feasible_for(mach: float) -> set[Decimal]:
        return {
            _decimal_ratio(assessment.ratio)
            for assessment in by_mach.get(mach, ())
            if assessment.feasible and _decimal_ratio(assessment.ratio) in evaluated
        }

    mach3 = feasible_for(3.0)
    mach10 = feasible_for(10.0)
    shared = mach3 & mach10 & evaluated
    selected = min(shared) if shared else None
    return QaaDecision(
        selected_ratio=None if selected is None else float(selected),
        selected_qaa=(
            None if selected is None else float(QAA_SATURATED * selected)
        ),
        evaluated_ratios=tuple(float(value) for value in sorted(evaluated)),
        mach3_feasible_ratios=tuple(float(value) for value in sorted(mach3)),
        mach10_feasible_ratios=tuple(float(value) for value in sorted(mach10)),
        shared_feasible_ratios=tuple(float(value) for value in sorted(shared)),
        reason=(
            "empty_shared_feasible_set"
            if selected is None
            else "selected_minimum_on_predeclared_grid"
        ),
    )


def run_post_selection_validation(
    decision: QaaDecision,
    runner: Callable[[float, float, float], Mapping[str, Any]],
) -> PostSelectionValidation:
    """Run Mach 1.5/5 without permitting the selected q_aa to change."""

    if decision.selected_qaa is None:
        raise ValueError("post-selection validation requires a selected q_aa")
    rows: list[dict[str, Any]] = []
    for mach in (1.5, 5.0):
        for initial_cfl in (0.05, 0.1):
            result = dict(runner(mach, decision.selected_qaa, initial_cfl))
            rows.append(
                {
                    "mach": mach,
                    "q_aa": decision.selected_qaa,
                    "initial_cfl": initial_cfl,
                    **result,
                }
            )
    return PostSelectionValidation(
        selected_qaa=decision.selected_qaa,
        passed=all(row.get("status") == "completed" for row in rows),
        rows=tuple(rows),
    )


def _strict_value(value: Any) -> Any:
    """Convert dataclasses/NumPy values and replace nonfinite numbers by null."""

    if is_dataclass(value):
        return _strict_value(asdict(value))
    if isinstance(value, np.ndarray):
        return _strict_value(value.tolist())
    if isinstance(value, np.generic):
        return _strict_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _strict_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_strict_value(item) for item in value]
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _write_strict_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = _strict_value(payload)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(
            normalized,
            stream,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    return path


def _startup_sort_key(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(row["mach"]),
        -float(row["ratio"]),
        float(row["initial_cfl"]),
        float(row.get("q_at", 0.0)),
    )


def _validate_startup_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    required = {
        "mach",
        "ratio",
        "q_aa",
        "q_at",
        "initial_cfl",
        "status",
        "failure_code",
    }
    for row in rows:
        missing = required - set(row)
        if missing:
            raise ValueError(f"startup row missing keys {sorted(missing)}")
        status = row["status"]
        code = row["failure_code"]
        if status not in {"completed", "failed"}:
            raise ValueError(f"invalid startup status {status!r}")
        if status == "failed" and code not in FAILURE_CODES:
            raise ValueError(f"invalid failure code {code!r}")
        if status == "completed" and code not in {None, ""}:
            raise ValueError("completed startup row cannot have a failure code")


def _export_tabular_rows(
    rows: Sequence[Mapping[str, Any]],
    output_directory: Path,
    stem: str,
    *,
    sort_key: Callable[[Mapping[str, Any]], Any],
) -> tuple[Path, Path]:
    normalized_rows = [_strict_value(dict(row)) for row in rows]
    normalized_rows.sort(key=sort_key)
    keys = set().union(*(row.keys() for row in normalized_rows)) if normalized_rows else set()
    preferred = [
        "mach",
        "ratio",
        "q_aa",
        "q_at",
        "initial_cfl",
        "status",
        "failure_code",
    ]
    fieldnames = [key for key in preferred if key in keys] + sorted(keys - set(preferred))
    normalized_rows = [
        {field: row.get(field) for field in fieldnames} for row in normalized_rows
    ]
    json_path = _write_strict_json(output_directory / f"{stem}.json", normalized_rows)
    csv_path = output_directory / f"{stem}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(normalized_rows)
    return json_path, csv_path


def export_startup_artifacts(
    rows: Sequence[Mapping[str, Any]], output_directory: str | Path
) -> tuple[Path, Path]:
    """Validate and export deterministic strict startup JSON and CSV."""

    _validate_startup_rows(rows)
    return _export_tabular_rows(
        rows,
        Path(output_directory),
        "startup_rows",
        sort_key=_startup_sort_key,
    )


def export_decision_artifact(
    by_mach: Mapping[float, Sequence[CandidateFeasibility]],
    evaluated_ratios: Sequence[float],
    decision: QaaDecision,
    output_directory: str | Path,
) -> Path:
    """Recompute the shared feasible set before writing the decision."""

    recomputed = select_shared_qaa(by_mach, evaluated_ratios)
    if decision != recomputed:
        raise ValueError("supplied q_aa decision does not match recomputed decision")
    return _write_strict_json(Path(output_directory) / "decision.json", decision)


def _reference_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    completed = [row for row in rows if row.get("status") == "completed"]
    if len(completed) != 2:
        raise ValueError("reference summary requires both completed startup rows")
    summary: dict[str, float] = {}
    for field in (
        "pressure_overshoot",
        "pressure_undershoot",
        "density_overshoot",
        "density_undershoot",
        "pressure_tv_excess",
        "density_tv_excess",
    ):
        summary[field] = max(float(row[field]) for row in completed)
    summary["shock_width_cells"] = float(
        np.mean([float(row["shock_width_cells"]) for row in completed])
    )
    return summary


def export_reference_artifact(
    startup_rows: Sequence[Mapping[str, Any]],
    references: Mapping[float, Mapping[str, Any]],
    output_directory: str | Path,
) -> Path:
    """Recompute Mach 3/10 saturated summaries before strict export."""

    recomputed = {
        mach: _reference_summary(
            [
                row
                for row in startup_rows
                if float(row.get("mach", float("nan"))) == mach
                and float(row.get("ratio", float("nan"))) == 1.0
                and float(row.get("q_at", float("nan"))) == 0.0
            ]
        )
        for mach in (3.0, 10.0)
    }
    supplied = {float(key): dict(value) for key, value in references.items()}
    if supplied != recomputed:
        raise ValueError("supplied references do not match recomputed references")
    return _write_strict_json(
        Path(output_directory) / "reference_summaries.json", recomputed
    )


def _run_to_row(run: Any, *, mach: float, ratio: float, q_at: float, initial_cfl: float) -> dict[str, Any]:
    return {
        "mach": float(mach),
        "ratio": float(ratio),
        "q_aa": float(QAA_SATURATED * _decimal_ratio(ratio)),
        "q_at": float(q_at),
        "initial_cfl": float(initial_cfl),
        "status": "completed",
        "failure_code": None,
        **dict(run.metrics),
    }


def _failed_row(
    *, mach: float, ratio: float, q_at: float, initial_cfl: float, error: Exception
) -> dict[str, Any]:
    code = getattr(error, "code", "unexpected_error")
    if code not in FAILURE_CODES:
        code = "unexpected_error"
    return {
        "mach": float(mach),
        "ratio": float(ratio),
        "q_aa": float(QAA_SATURATED * _decimal_ratio(ratio)),
        "q_at": float(q_at),
        "initial_cfl": float(initial_cfl),
        "status": "failed",
        "failure_code": code,
        "error": f"{type(error).__name__}: {error}",
        "r_abs": float("nan"),
        "r_rel": float("nan"),
    }


def execute_experiment(
    *,
    mode: str,
    nx: int,
    output: str | Path,
    steady_runner: Callable[..., Any] | None = None,
) -> str:
    """Execute the nonselecting pilot or frozen production scan."""

    from solver.cases.normal_shock import run_steady_normal_shock_with_method
    from solver.core.euler import IdealGas, conservative_to_primitive
    from solver.experiments.unbounded_variants import make_unbounded_method

    if mode not in {"pilot", "production"}:
        raise ValueError("mode must be 'pilot' or 'production'")
    if mode == "production" and nx != 200:
        raise ValueError("production mode fixes nx=200")
    runner = run_steady_normal_shock_with_method if steady_runner is None else steady_runner
    output_directory = Path(output)
    output_directory.mkdir(parents=True, exist_ok=True)
    startup_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    runs: dict[tuple[float, float, float, float], Any] = {}

    def run_ratio(ratio: float, *, mach_values: Sequence[float] = (3.0, 10.0), q_at: float = 0.0) -> None:
        q_aa = float(QAA_SATURATED * _decimal_ratio(ratio))
        for mach in mach_values:
            for initial_cfl in (0.05, 0.1):
                key = (float(mach), float(ratio), float(q_at), initial_cfl)
                if key in runs or any(
                    _startup_sort_key(row) == (mach, -ratio, initial_cfl, q_at)
                    for row in startup_rows
                ):
                    continue
                try:
                    run = runner(
                        make_unbounded_method(
                            f"steady_qaa_{q_aa:g}_qat_{q_at:g}", q_aa, q_at
                        ),
                        mach,
                        nx=nx,
                        initial_cfl=initial_cfl,
                    )
                except Exception as error:
                    row = _failed_row(
                        mach=mach,
                        ratio=ratio,
                        q_at=q_at,
                        initial_cfl=initial_cfl,
                        error=error,
                    )
                    history = getattr(error, "history", None)
                else:
                    runs[key] = run
                    row = _run_to_row(
                        run,
                        mach=mach,
                        ratio=ratio,
                        q_at=q_at,
                        initial_cfl=initial_cfl,
                    )
                    history = run.history
                startup_rows.append(row)
                audit_rows.append(
                    {
                        "mach": mach,
                        "ratio": ratio,
                        "q_aa": q_aa,
                        "q_at": q_at,
                        "initial_cfl": initial_cfl,
                        "status": row["status"],
                        "failure_code": row["failure_code"],
                        "history": history,
                    }
                )

    ratios = (1.0, 0.6) if mode == "pilot" else coarse_qaa_ratios()
    for ratio in ratios:
        run_ratio(ratio)
    try:
        references = {
            mach: _reference_summary(
                [
                    row
                    for row in startup_rows
                    if row["mach"] == mach
                    and row["ratio"] == 1.0
                    and row["q_at"] == 0.0
                ]
            )
            for mach in (3.0, 10.0)
        }
    except ValueError:
        export_startup_artifacts(startup_rows, output_directory)
        _write_strict_json(output_directory / "ptc_audits.json", audit_rows)
        return "solver_protocol_failure"

    def invariance_for(mach: float, ratio: float):
        keyed_runs = [runs.get((mach, ratio, 0.0, cfl)) for cfl in (0.05, 0.1)]
        if all(run is not None for run in keyed_runs):
            first, second = keyed_runs
            x = first.mesh.xlim[0] + (np.arange(first.mesh.nx) + 0.5) * first.mesh.dx
            primitive_first = conservative_to_primitive(first.state, IdealGas())[0]
            primitive_second = conservative_to_primitive(second.state, IdealGas())[0]
            return compare_steady_profiles(
                x,
                primitive_first[:, 0],
                primitive_first[:, 3],
                x,
                primitive_second[:, 0],
                primitive_second[:, 3],
                upstream=first.upstream,
                downstream=first.downstream,
                dx=first.mesh.dx,
            )
        return type(
            "FailedInvariance",
            (),
            {"passed": False, "failure_code": "steady_branch_mismatch"},
        )()

    def assessment_for(mach: float, ratio: float) -> CandidateFeasibility:
        rows = [
            row
            for row in startup_rows
            if row["mach"] == mach and row["ratio"] == ratio and row["q_at"] == 0.0
        ]
        return classify_candidate(
            mach=mach,
            ratio=ratio,
            startup_rows=rows,
            same_family_reference=references[mach],
            invariance=invariance_for(mach, ratio),
        )

    evaluated = set(float(ratio) for ratio in ratios)
    assessments: dict[float, list[CandidateFeasibility]] = {
        mach: [assessment_for(mach, ratio) for ratio in sorted(evaluated, reverse=True)]
        for mach in (3.0, 10.0)
    }
    export_reference_artifact(startup_rows, references, output_directory)
    export_startup_artifacts(startup_rows, output_directory)
    _write_strict_json(output_directory / "ptc_audits.json", audit_rows)

    if mode == "pilot":
        _export_tabular_rows(
            [asdict(item) for values in assessments.values() for item in values],
            output_directory,
            "candidate_feasibility",
            sort_key=lambda row: (float(row["mach"]), -float(row["ratio"])),
        )
        _write_strict_json(
            output_directory / "pilot_summary.json",
            {
                "mode": "pilot",
                "selection_permitted": False,
                "reason": "pilot_nonselecting",
                "nx": nx,
            },
        )
        qualified = all(
            reference_solver_qualified(
                [
                    row
                    for row in startup_rows
                    if row["mach"] == mach
                    and row["ratio"] == 1.0
                    and row["q_at"] == 0.0
                ],
                invariance_for(mach, 1.0),
            )
            for mach in (3.0, 10.0)
        )
        return "completed" if qualified else "solver_protocol_failure"

    reference_feasible = all(
        reference_solver_qualified(
            [
                row
                for row in startup_rows
                if row["mach"] == mach
                and row["ratio"] == 1.0
                and row["q_at"] == 0.0
            ],
            invariance_for(mach, 1.0),
        )
        for mach in (3.0, 10.0)
    )
    if not reference_feasible:
        return "solver_protocol_failure"

    while True:
        additions: set[float] = set()
        for mach in (3.0, 10.0):
            status = {item.ratio: item.feasible for item in assessments[mach]}
            additions.update(refine_qaa_ratios(status))
        additions.difference_update(evaluated)
        if not additions:
            break
        for ratio in sorted(additions, reverse=True):
            run_ratio(ratio)
            evaluated.add(ratio)
        assessments = {
            mach: [
                assessment_for(mach, ratio)
                for ratio in sorted(evaluated, reverse=True)
            ]
            for mach in (3.0, 10.0)
        }

    export_startup_artifacts(startup_rows, output_directory)
    _write_strict_json(output_directory / "ptc_audits.json", audit_rows)
    _export_tabular_rows(
        [asdict(item) for values in assessments.values() for item in values],
        output_directory,
        "candidate_feasibility",
        sort_key=lambda row: (float(row["mach"]), -float(row["ratio"])),
    )
    decision = select_shared_qaa(assessments, sorted(evaluated))
    export_decision_artifact(assessments, sorted(evaluated), decision, output_directory)
    if decision.selected_qaa is None:
        return "empty_shared_feasible_set"

    selected_ratio = float(decision.selected_ratio)
    qat_passed = True
    qat_rows: list[dict[str, Any]] = []
    for ratio in dict.fromkeys((1.0, selected_ratio)):
        run_ratio(ratio, q_at=1.32)
        for mach in (3.0, 10.0):
            for initial_cfl in (0.05, 0.1):
                without = runs.get((mach, ratio, 0.0, initial_cfl))
                with_channel = runs.get((mach, ratio, 1.32, initial_cfl))
                if without is None or with_channel is None:
                    qat_passed = False
                    qat_rows.append(
                        {
                            "mach": mach,
                            "ratio": ratio,
                            "initial_cfl": initial_cfl,
                            "passed": False,
                            "failure_code": "unexpected_error",
                        }
                    )
                    continue
                scale = np.maximum(1.0, np.abs(without.state))
                state_difference = (with_channel.state - without.state) / scale
                state_rms = float(
                    np.linalg.norm(state_difference.ravel())
                    / np.sqrt(state_difference.size)
                )
                state_linf = float(np.max(np.abs(state_difference)))
                x = without.mesh.xlim[0] + (
                    np.arange(without.mesh.nx) + 0.5
                ) * without.mesh.dx
                primitive_without = conservative_to_primitive(
                    without.state, IdealGas()
                )[0]
                primitive_with = conservative_to_primitive(
                    with_channel.state, IdealGas()
                )[0]
                profile = compare_steady_profiles(
                    x,
                    primitive_without[:, 0],
                    primitive_without[:, 3],
                    x,
                    primitive_with[:, 0],
                    primitive_with[:, 3],
                    upstream=without.upstream,
                    downstream=without.downstream,
                    dx=without.mesh.dx,
                )
                scalar_fields = (
                    "shock_width_cells",
                    "pressure_tv",
                    "density_tv",
                    "pressure_overshoot",
                    "pressure_undershoot",
                    "density_overshoot",
                    "density_undershoot",
                )
                scalar_differences = {
                    field: abs(
                        float(with_channel.metrics[field])
                        - float(without.metrics[field])
                    )
                    / max(
                        abs(float(with_channel.metrics[field])),
                        abs(float(without.metrics[field])),
                        np.finfo(float).tiny,
                    )
                    for field in scalar_fields
                }
                residual_difference = abs(
                    float(with_channel.metrics["r_abs"])
                    - float(without.metrics["r_abs"])
                )
                pair_passed = bool(
                    state_rms <= 1.0e-5
                    and state_linf <= 1.0e-4
                    and profile.passed
                    and all(value <= 1.0e-3 for value in scalar_differences.values())
                    and residual_difference <= 1.0e-8
                )
                qat_passed &= pair_passed
                qat_rows.append(
                    {
                        "mach": mach,
                        "ratio": ratio,
                        "q_aa": float(QAA_SATURATED * _decimal_ratio(ratio)),
                        "initial_cfl": initial_cfl,
                        "passed": pair_passed,
                        "failure_code": (
                            None if pair_passed else "steady_branch_mismatch"
                        ),
                        "state_rms": state_rms,
                        "state_linf": state_linf,
                        "residual_absolute_difference": residual_difference,
                        "profile": profile,
                        "scalar_relative_differences": scalar_differences,
                    }
                )
    export_startup_artifacts(startup_rows, output_directory)
    _write_strict_json(output_directory / "ptc_audits.json", audit_rows)
    _write_strict_json(
        output_directory / "qat_zero_interference.json",
        {
            "passed": qat_passed,
            "selected_qaa": decision.selected_qaa,
            "rows": qat_rows,
        },
    )
    if not qat_passed:
        return "post_selection_failure"

    post_rows: list[dict[str, Any]] = []
    post_runs: dict[tuple[float, str, float], Any] = {}
    post_passed = True
    for mach in (1.5, 5.0):
        for q_aa, role in ((13.2, "reference"), (decision.selected_qaa, "selected")):
            ratio = float(Decimal(str(q_aa)) / QAA_SATURATED)
            for initial_cfl in (0.05, 0.1):
                try:
                    run = runner(
                        make_unbounded_method(f"post_{role}", q_aa, 0.0),
                        mach,
                        nx=nx,
                        initial_cfl=initial_cfl,
                    )
                except Exception as error:
                    row = _failed_row(
                        mach=mach,
                        ratio=ratio,
                        q_at=0.0,
                        initial_cfl=initial_cfl,
                        error=error,
                    )
                    post_passed = False
                else:
                    post_runs[(mach, role, initial_cfl)] = run
                    row = _run_to_row(
                        run,
                        mach=mach,
                        ratio=ratio,
                        q_at=0.0,
                        initial_cfl=initial_cfl,
                    )
                row["role"] = role
                post_rows.append(row)
    post_assessments: list[CandidateFeasibility] = []

    def post_invariance(mach: float, role: str):
        pair = [post_runs.get((mach, role, cfl)) for cfl in (0.05, 0.1)]
        if not all(run is not None for run in pair):
            return type(
                "FailedInvariance",
                (),
                {"passed": False, "failure_code": "steady_branch_mismatch"},
            )()
        first, second = pair
        x = first.mesh.xlim[0] + (np.arange(first.mesh.nx) + 0.5) * first.mesh.dx
        primitive_first = conservative_to_primitive(first.state, IdealGas())[0]
        primitive_second = conservative_to_primitive(second.state, IdealGas())[0]
        return compare_steady_profiles(
            x,
            primitive_first[:, 0],
            primitive_first[:, 3],
            x,
            primitive_second[:, 0],
            primitive_second[:, 3],
            upstream=first.upstream,
            downstream=first.downstream,
            dx=first.mesh.dx,
        )

    for mach in (1.5, 5.0):
        reference_rows = [
            row
            for row in post_rows
            if row["mach"] == mach and row["role"] == "reference"
        ]
        selected_rows = [
            row
            for row in post_rows
            if row["mach"] == mach and row["role"] == "selected"
        ]
        assessment = classify_post_selection(
            mach=mach,
            ratio=selected_ratio,
            selected_rows=selected_rows,
            reference_rows=reference_rows,
            selected_invariance=post_invariance(mach, "selected"),
            reference_invariance=post_invariance(mach, "reference"),
        )
        post_assessments.append(assessment)
        post_passed &= assessment.feasible
    _write_strict_json(
        output_directory / "post_selection_validation.json",
        {
            "selected_qaa": decision.selected_qaa,
            "passed": post_passed,
            "rows": post_rows,
            "assessments": post_assessments,
        },
    )
    return "completed" if post_passed else "post_selection_failure"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Frozen steady PTC/JFNK normal-shock q_aa experiment"
    )
    parser.add_argument("--mode", required=True, choices=("pilot", "production"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--nx", type=int)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    experiment_runner: Callable[..., str] | None = None,
) -> int:
    """CLI with no parameter-specific or threshold override surface."""

    parser = _parser()
    args = parser.parse_args(argv)
    if args.nx is not None and args.nx <= 0:
        parser.error("--nx must be positive")
    if args.mode == "production":
        if args.nx not in {None, 200}:
            parser.error("production mode fixes --nx=200")
        nx = 200
    else:
        nx = 16 if args.nx is None else args.nx
    runner = execute_experiment if experiment_runner is None else experiment_runner
    try:
        outcome = runner(mode=args.mode, nx=nx, output=args.output)
    except Exception:
        return 5
    return {
        "completed": 0,
        "solver_protocol_failure": 2,
        "empty_shared_feasible_set": 3,
        "post_selection_failure": 4,
        "artifact_validation_failure": 5,
    }.get(outcome, 5)


if __name__ == "__main__":
    raise SystemExit(main())
