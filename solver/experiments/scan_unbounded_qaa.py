"""Frozen fixed-step Backward-Euler scan for the unbounded-Mach family."""

from __future__ import annotations

import csv
import json
import argparse
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Mapping

import numpy as np

from solver.cases.normal_shock import (
    NormalShockRun,
    run_normal_shock,
    run_normal_shock_with_method,
)
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.implicit_integrator import (
    DEFAULT_GMRES_MAXITER,
    DEFAULT_NEWTON_MAXITER,
    DEFAULT_NEWTON_TOLERANCE,
    ImplicitStepFailure,
)
from solver.experiments.unbounded_variants import make_unbounded_method


Q_AA_SCAN = (13.2, 10.56, 7.92, 6.60, 5.28, 3.96, 2.64, 1.32, 0.0)
WIDTH_TARGET = 0.8
TV_LIMIT = 1.05
P_MIN_LIMIT = 0.98
UNDERSHOOT_LIMIT = 0.02
OVERSHOOT_REFERENCE_EPSILON = 1.0e-8
OVERSHOOT_ABSOLUTE_FLOOR = 0.005
PSD_RELATIVE_TOLERANCE = 1.0e-11
TV_PENALTY = 1.0
QAT_AUDIT_VALUE = 1.32
QAT_AUDIT_TOLERANCE = 2.0e-13

REQUIRED_REFERENCES = ("legacy_m3", "saturated_m3", "saturated_m10")


@dataclass(frozen=True)
class CandidateAssessment:
    q_aa: float
    feasible: bool
    score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CandidateDecision:
    go: bool
    selected_qaa: float | None
    reason: str
    tie_break: str = "higher_q_aa_on_exact_score_tie"


@dataclass(frozen=True)
class QatAuditDecision:
    go: bool
    reason: str
    validation_errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScanEntry:
    method_family: str
    mach: float
    q_aa: float
    q_at: float
    nx: int
    final_time: float
    time_integrator: str
    steps: int
    status: str
    error: str
    result: NormalShockRun | None
    failure_fields: Mapping[str, object]


@dataclass(frozen=True)
class ScanMatrixValidation:
    valid: bool
    errors: tuple[str, ...]
    scope: str
    q_aa_values: tuple[float, ...]
    nx: int | None
    final_time: float | None
    steps: int | None


SCAN_FIELDS = (
    "method_family",
    "mach",
    "q_aa",
    "q_at",
    "nx",
    "final_time",
    "time_integrator",
    "steps",
    "dt",
    "status",
    "error",
    "shock_width_cells",
    "pressure_overshoot",
    "pressure_undershoot",
    "density_overshoot",
    "density_undershoot",
    "pressure_tv",
    "density_tv",
    "entropy_production",
    "rho_min",
    "p_min",
    "residual_l1",
    "m_max",
    "acoustic_min_eigenvalue",
    "acoustic_norm_max",
    "newton_iterations_total",
    "gmres_inner_iterations_total",
    "scaled_nonlinear_residual_rms_max",
    "newton_tolerance",
    "newton_max_iterations",
    "gmres_restart_cycle_limit",
)

FAILURE_FIELDS = (
    "failed_step",
    "newton_iteration",
    "gmres_inner_iterations_current",
    "failed_step_gmres_inner_iterations_total",
    "scaled_residual_rms",
    "failure_phase",
    "step_accepted",
    "original_reason_type",
    "original_reason",
    "accepted_steps_before_failure",
)

TIME_CONVERGENCE_STEPS = (50, 100, 200, 400)
WIDTH_RELATIVE_CHANGE_LIMIT = 0.01
TV_RELATIVE_CHANGE_LIMIT = 0.02


@dataclass(frozen=True)
class TimeConvergenceRepresentative:
    name: str
    method_family: str
    mach: float
    q_aa: float


TIME_CONVERGENCE_REPRESENTATIVES = (
    TimeConvergenceRepresentative("legacy_m3", "legacy_sos_v4", 3.0, 13.2),
    TimeConvergenceRepresentative("saturated_m3", "saturated_reference", 3.0, 13.2),
    TimeConvergenceRepresentative("low_qaa_m3", "low_qaa", 3.0, 1.32),
    TimeConvergenceRepresentative("saturated_m10", "saturated_reference", 10.0, 13.2),
    TimeConvergenceRepresentative("low_qaa_m10", "low_qaa", 10.0, 1.32),
)


@dataclass(frozen=True)
class TimeConvergenceDecision:
    go: bool
    selected_steps: int | None
    reason: str
    relative_changes: tuple[dict[str, object], ...]
    validation_errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class TimeMatrixValidation:
    valid: bool
    errors: tuple[str, ...]
    nx: int | None
    final_time: float | None
    structurally_valid: bool = True
    structural_errors: tuple[str, ...] = ()
    eligibility_errors: tuple[str, ...] = ()


def _finite(row: Mapping[str, object], field: str) -> bool:
    try:
        return bool(np.isfinite(float(row[field])))
    except (KeyError, TypeError, ValueError):
        return False


def _ratio(value: object, reference: object) -> float:
    try:
        numerator = float(value)
        denominator = float(reference)
    except (TypeError, ValueError):
        return np.inf
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0.0:
        return np.inf
    return numerator / denominator


def _overshoot_limit(reference: object) -> float:
    try:
        value = float(reference)
    except (TypeError, ValueError):
        return -np.inf
    if not np.isfinite(value) or value < 0.0:
        return -np.inf
    if value < OVERSHOOT_REFERENCE_EPSILON:
        return OVERSHOOT_ABSOLUTE_FLOOR
    return TV_LIMIT * value


def evaluate_candidate(
    rows: Mapping[float, Mapping[str, object]],
    references: Mapping[str, Mapping[str, object]],
    q_aa: float,
) -> CandidateAssessment:
    """Apply every frozen Mach-3/Mach-10 gate and retain all failures."""

    missing_references = [key for key in REQUIRED_REFERENCES if key not in references]
    if missing_references:
        raise ValueError(
            "references must contain legacy_m3, saturated_m3, and saturated_m10"
        )
    candidate_q_aa = float(q_aa)
    reasons: list[str] = []
    if not np.isfinite(candidate_q_aa) or candidate_q_aa <= 0.0:
        reasons.append("q_aa_nonzero")

    mach_rows: dict[float, Mapping[str, object]] = {
        mach: rows.get(mach, {}) for mach in (3.0, 10.0)
    }
    reference_metric_domains = {
        "legacy_m3": {
            "shock_width_cells": True,
            "pressure_tv": True,
            "pressure_overshoot": False,
            "density_overshoot": False,
        },
        "saturated_m3": {"shock_width_cells": True},
        "saturated_m10": {
            "shock_width_cells": True,
            "pressure_tv": True,
            "pressure_overshoot": False,
            "density_overshoot": False,
        },
    }
    reference_validity: dict[str, bool] = {}
    for reference_name, domains in reference_metric_domains.items():
        reference = references[reference_name]
        completed = reference.get("status", "completed") == "completed"
        if not completed:
            reasons.append(f"reference_{reference_name}_completed")
        invalid_reference = False
        for field, strictly_positive in domains.items():
            if not _finite(reference, field):
                invalid_reference = True
                continue
            value = float(reference[field])
            if value < 0.0 or (strictly_positive and value <= 0.0):
                invalid_reference = True
        if invalid_reference:
            reasons.append(f"reference_{reference_name}_metric_domain")
        reference_validity[reference_name] = completed and not invalid_reference

    for mach, row in mach_rows.items():
        label = f"mach_{mach:g}"
        if row.get("status") != "completed":
            reasons.append(f"{label}_completed")
        required_metrics = (
            "shock_width_cells",
            "pressure_tv",
            "pressure_overshoot",
            "density_overshoot",
            "pressure_undershoot",
            "p_min",
            "acoustic_min_eigenvalue",
            "acoustic_norm_max",
        )
        for field in required_metrics:
            if not _finite(row, field):
                reasons.append(f"{label}_{field}_finite")
        nonnegative_metrics = (
            "shock_width_cells",
            "pressure_tv",
            "pressure_overshoot",
            "density_overshoot",
            "pressure_undershoot",
            "p_min",
            "acoustic_norm_max",
        )
        if any(
            _finite(row, field) and float(row[field]) < 0.0
            for field in nonnegative_metrics
        ):
            reasons.append(f"{label}_metric_domain")

        try:
            undershoot = float(row["pressure_undershoot"])
        except (KeyError, TypeError, ValueError):
            undershoot = np.inf
        if not np.isfinite(undershoot) or undershoot > UNDERSHOOT_LIMIT:
            reasons.append(f"{label}_pressure_undershoot_limit")

        try:
            pressure_minimum = float(row["p_min"])
        except (KeyError, TypeError, ValueError):
            pressure_minimum = -np.inf
        if not np.isfinite(pressure_minimum) or pressure_minimum < P_MIN_LIMIT:
            reasons.append(f"{label}_pressure_positivity")

        try:
            minimum_eigenvalue = float(row["acoustic_min_eigenvalue"])
            acoustic_norm = float(row["acoustic_norm_max"])
        except (KeyError, TypeError, ValueError):
            minimum_eigenvalue, acoustic_norm = -np.inf, np.inf
        psd_threshold = -PSD_RELATIVE_TOLERANCE * max(1.0, acoustic_norm)
        if (
            not np.isfinite(minimum_eigenvalue)
            or not np.isfinite(acoustic_norm)
            or minimum_eigenvalue < psd_threshold
        ):
            reasons.append(f"{label}_scaled_acoustic_psd")

    legacy_m3 = references["legacy_m3"]
    saturated_m3 = references["saturated_m3"]
    saturated_m10 = references["saturated_m10"]
    row_m3, row_m10 = mach_rows[3.0], mach_rows[10.0]

    width_m3_legacy = width_m10_saturated = tv_m3 = tv_m10 = np.inf
    if reference_validity["saturated_m3"]:
        width_m3_saturated = _ratio(
            row_m3.get("shock_width_cells"), saturated_m3.get("shock_width_cells")
        )
        if width_m3_saturated > 1.0:
            reasons.append("mach_3_saturated_width_nonincrease")
    else:
        reasons.append("mach_3_saturated_width_nonincrease_unevaluable")

    if reference_validity["legacy_m3"]:
        width_m3_legacy = _ratio(
            row_m3.get("shock_width_cells"), legacy_m3.get("shock_width_cells")
        )
        tv_m3 = _ratio(row_m3.get("pressure_tv"), legacy_m3.get("pressure_tv"))
        if width_m3_legacy > WIDTH_TARGET:
            reasons.append("legacy_m3_width_target")
        if tv_m3 > TV_LIMIT:
            reasons.append("mach_3_pressure_tv_limit")
        for metric, reason in (
            ("pressure_overshoot", "pressure_overshoot_limit"),
            ("density_overshoot", "density_overshoot_limit"),
        ):
            try:
                value = float(row_m3[metric])
            except (KeyError, TypeError, ValueError):
                value = np.inf
            if not np.isfinite(value) or value > _overshoot_limit(legacy_m3.get(metric)):
                reasons.append(f"mach_3_{reason}")
    else:
        reasons.extend(
            (
                "legacy_m3_width_target_unevaluable",
                "mach_3_pressure_tv_limit_unevaluable",
                "mach_3_pressure_overshoot_limit_unevaluable",
                "mach_3_density_overshoot_limit_unevaluable",
            )
        )

    if reference_validity["saturated_m10"]:
        width_m10_saturated = _ratio(
            row_m10.get("shock_width_cells"), saturated_m10.get("shock_width_cells")
        )
        tv_m10 = _ratio(row_m10.get("pressure_tv"), saturated_m10.get("pressure_tv"))
        if width_m10_saturated > 1.0:
            reasons.append("mach_10_saturated_width_nonincrease")
        if width_m10_saturated > WIDTH_TARGET:
            reasons.append("saturated_m10_width_target")
        if tv_m10 > TV_LIMIT:
            reasons.append("mach_10_pressure_tv_limit")
        for metric, reason in (
            ("pressure_overshoot", "pressure_overshoot_limit"),
            ("density_overshoot", "density_overshoot_limit"),
        ):
            try:
                value = float(row_m10[metric])
            except (KeyError, TypeError, ValueError):
                value = np.inf
            if not np.isfinite(value) or value > _overshoot_limit(saturated_m10.get(metric)):
                reasons.append(f"mach_10_{reason}")
    else:
        reasons.extend(
            (
                "mach_10_saturated_width_nonincrease_unevaluable",
                "saturated_m10_width_target_unevaluable",
                "mach_10_pressure_tv_limit_unevaluable",
                "mach_10_pressure_overshoot_limit_unevaluable",
                "mach_10_density_overshoot_limit_unevaluable",
            )
        )

    tv_excess = max(0.0, tv_m3 - 1.0, tv_m10 - 1.0)
    score = max(width_m3_legacy, width_m10_saturated) + TV_PENALTY * tv_excess
    if not all(reference_validity.values()) or not np.isfinite(score):
        score = np.inf
    return CandidateAssessment(
        q_aa=candidate_q_aa,
        feasible=not reasons,
        score=float(score),
        reasons=tuple(reasons),
    )


def select_candidate(assessments: list[CandidateAssessment]) -> CandidateDecision:
    eligible = [
        item
        for item in assessments
        if item.feasible and item.q_aa > 0.0 and np.isfinite(item.score)
    ]
    if not eligible:
        return CandidateDecision(False, None, "no_feasible_nonzero_candidate")
    best_score = min(item.score for item in eligible)
    selected = max(item.q_aa for item in eligible if item.score == best_score)
    return CandidateDecision(True, selected, "selected_feasible_minimum_score")


ScanRunner = Callable[..., NormalShockRun]


def _default_scan_runner(
    method_family: str,
    mach: float,
    q_aa: float,
    **options: object,
) -> NormalShockRun:
    if method_family == "legacy_sos_v4":
        return run_normal_shock(
            mach=mach,
            variant_name="original",
            **options,
        )
    return run_normal_shock_with_method(
        make_unbounded_method(f"qaa_{q_aa:g}", q_aa=q_aa, q_at=0.0),
        mach=mach,
        **options,
    )


def _implicit_failure_fields(error: ImplicitStepFailure) -> dict[str, object]:
    accepted_residuals = list(error.history.residual_norms)
    return {
        "failed_step": error.failed_step,
        "newton_iteration": error.newton_iteration,
        "gmres_inner_iterations_current": error.gmres_inner_iterations_current,
        "failed_step_gmres_inner_iterations_total": error.gmres_inner_iterations_total,
        "gmres_inner_iterations_total": sum(error.history.gmres_iterations)
        + error.gmres_inner_iterations_total,
        "scaled_residual_rms": error.scaled_residual_rms,
        "failure_phase": error.failure_phase,
        "step_accepted": error.step_accepted,
        "original_reason_type": type(error.original_reason).__name__,
        "original_reason": str(error.original_reason),
        "accepted_steps_before_failure": len(error.history.newton_iterations),
        "newton_iterations_total": sum(error.history.newton_iterations)
        + error.newton_iteration,
        "scaled_nonlinear_residual_rms_max": max(
            [error.scaled_residual_rms, *accepted_residuals]
        ),
        "newton_tolerance": DEFAULT_NEWTON_TOLERANCE,
        "newton_max_iterations": DEFAULT_NEWTON_MAXITER,
        "gmres_restart_cycle_limit": DEFAULT_GMRES_MAXITER,
    }


def _run_scan_entry(
    *,
    runner: ScanRunner,
    method_family: str,
    mach: float,
    q_aa: float,
    nx: int,
    final_time: float,
    time_integrator: str,
    steps: int,
) -> ScanEntry:
    options = {
        "nx": nx,
        "final_time": final_time,
        "time_integrator": time_integrator,
        "steps": steps,
    }
    try:
        result = runner(method_family, mach, q_aa, **options)
    except ImplicitStepFailure as error:
        return ScanEntry(
            method_family=method_family,
            mach=float(mach),
            q_aa=float(q_aa),
            q_at=0.0,
            nx=nx,
            final_time=float(final_time),
            time_integrator=time_integrator,
            steps=steps,
            status="failed",
            error=f"{type(error).__name__}: {error}",
            result=None,
            failure_fields=_implicit_failure_fields(error),
        )
    except Exception as error:
        return ScanEntry(
            method_family=method_family,
            mach=float(mach),
            q_aa=float(q_aa),
            q_at=0.0,
            nx=nx,
            final_time=float(final_time),
            time_integrator=time_integrator,
            steps=steps,
            status="failed",
            error=f"{type(error).__name__}: {error}",
            result=None,
            failure_fields={
                "original_reason_type": type(error).__name__,
                "original_reason": str(error),
            },
        )
    return ScanEntry(
        method_family=method_family,
        mach=float(mach),
        q_aa=float(q_aa),
        q_at=0.0,
        nx=nx,
        final_time=float(final_time),
        time_integrator=time_integrator,
        steps=steps,
        status="completed",
        error="",
        result=result,
        failure_fields={},
    )


def run_qaa_scan(
    *,
    nx: int,
    final_time: float,
    time_integrator: str = "backward_euler",
    steps: int,
    q_aa_values: tuple[float, ...] = Q_AA_SCAN,
    runner: ScanRunner | None = None,
) -> list[ScanEntry]:
    """Run legacy Mach 3 and every Mach 3/10 candidate without retries."""

    if time_integrator != "backward_euler":
        raise ValueError("q_aa scans require time_integrator='backward_euler'")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    values = tuple(float(value) for value in q_aa_values)
    if (
        not values
        or any(not np.isfinite(value) or value < 0.0 for value in values)
        or len(set(values)) != len(values)
        or 13.2 not in values
    ):
        raise ValueError(
            "q_aa_values must be unique finite non-negative values including 13.2"
        )
    execute = _default_scan_runner if runner is None else runner
    entries = [
        _run_scan_entry(
            runner=execute,
            method_family="legacy_sos_v4",
            mach=3.0,
            q_aa=13.2,
            nx=nx,
            final_time=final_time,
            time_integrator=time_integrator,
            steps=steps,
        )
    ]
    for q_aa in values:
        family = "saturated_reference" if q_aa == 13.2 else "unbounded_qaa"
        for mach in (3.0, 10.0):
            entries.append(
                _run_scan_entry(
                    runner=execute,
                    method_family=family,
                    mach=mach,
                    q_aa=q_aa,
                    nx=nx,
                    final_time=final_time,
                    time_integrator=time_integrator,
                    steps=steps,
                )
            )
    return entries


def _entry_row(entry: ScanEntry) -> dict[str, object]:
    row: dict[str, object] = {
        "method_family": entry.method_family,
        "mach": entry.mach,
        "q_aa": entry.q_aa,
        "q_at": entry.q_at,
        "nx": entry.nx,
        "final_time": entry.final_time,
        "time_integrator": entry.time_integrator,
        "steps": entry.steps,
        "dt": entry.final_time / entry.steps,
        "status": entry.status,
        "error": entry.error,
    }
    if entry.result is not None:
        row.update(entry.result.metrics)
    row.update(entry.failure_fields)
    return row


def _candidate_assessments(entries: list[ScanEntry]) -> list[CandidateAssessment]:
    rows = [_entry_row(entry) for entry in entries]
    legacy = next(
        (row for row in rows if row["method_family"] == "legacy_sos_v4" and row["mach"] == 3.0),
        {},
    )
    saturated_m3 = next(
        (
            row
            for row in rows
            if row["method_family"] == "saturated_reference" and row["mach"] == 3.0
        ),
        {},
    )
    saturated_m10 = next(
        (
            row
            for row in rows
            if row["method_family"] == "saturated_reference" and row["mach"] == 10.0
        ),
        {},
    )
    references = {
        "legacy_m3": legacy,
        "saturated_m3": saturated_m3,
        "saturated_m10": saturated_m10,
    }
    assessments: list[CandidateAssessment] = []
    q_values = sorted(
        {float(row["q_aa"]) for row in rows if row["method_family"] != "legacy_sos_v4"},
        reverse=True,
    )
    for q_aa in q_values:
        candidate_rows = {
            float(row["mach"]): row
            for row in rows
            if row["method_family"] != "legacy_sos_v4" and float(row["q_aa"]) == q_aa
        }
        assessments.append(evaluate_candidate(candidate_rows, references, q_aa))
    return sorted(assessments, key=lambda item: (not item.feasible, item.score, -item.q_aa))


def _export_scan_profiles(entries: list[ScanEntry], output_directory: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: list[Path] = []
    for mach in (3.0, 10.0):
        completed = [
            entry for entry in entries if entry.mach == mach and entry.result is not None
        ]
        failed = [entry for entry in entries if entry.mach == mach and entry.status == "failed"]
        csv_path = output_directory / f"normal_shock_M{mach:g}_profiles.csv"
        figure_path = output_directory / f"normal_shock_M{mach:g}_profiles.png"
        columns: dict[str, np.ndarray] = {}
        figure, axes = plt.subplots(
            2, 1, figsize=(7.2, 6.0), sharex=True, constrained_layout=True
        )
        for entry in completed:
            assert entry.result is not None
            result = entry.result
            x = result.mesh.xlim[0] + (np.arange(result.mesh.nx) + 0.5) * result.mesh.dx
            if not columns:
                columns["x"] = x
            primitive = conservative_to_primitive(result.state, IdealGas())[0]
            label = f"{entry.method_family}_qaa_{entry.q_aa:g}"
            columns[f"{label}_rho"] = primitive[:, 0]
            columns[f"{label}_p"] = primitive[:, 3]
            axes[0].plot(x, primitive[:, 0], label=label)
            axes[1].plot(x, primitive[:, 3], label=label)
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if columns:
                writer.writerow(columns)
                writer.writerows(zip(*columns.values()))
            else:
                writer.writerow(("x",))
        axes[0].set_ylabel("Density")
        axes[1].set_ylabel("Pressure")
        axes[1].set_xlabel("x")
        axes[0].set_title(f"Stationary normal shock, Mach {mach:g}")
        if completed:
            axes[0].legend(fontsize=7)
        if failed:
            failed_text = "Failed: " + ", ".join(
                f"{entry.method_family} qaa={entry.q_aa:g}" for entry in failed
            )
            axes[0].text(
                0.01,
                0.02,
                failed_text,
                transform=axes[0].transAxes,
                fontsize=7,
                color="crimson",
                va="bottom",
                wrap=True,
            )
        for axis in axes:
            axis.grid(alpha=0.25)
        figure.savefig(figure_path, dpi=200)
        plt.close(figure)
        paths.extend((csv_path, figure_path))
    return paths


def _export_metric_plots(entries: list[ScanEntry], output_directory: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_paths: list[Path] = []
    for metric, filename, ylabel in (
        ("shock_width_cells", "width_vs_qaa.png", "10%-90% width (cells)"),
        ("pressure_tv", "tv_vs_qaa.png", "Normalized pressure TV"),
    ):
        figure, axis = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
        for mach in (3.0, 10.0):
            points = [
                (entry.q_aa, float(entry.result.metrics[metric]))
                for entry in entries
                if entry.method_family != "legacy_sos_v4"
                and entry.mach == mach
                and entry.result is not None
                and metric in entry.result.metrics
            ]
            if points:
                points.sort(reverse=True)
                axis.plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="o",
                    label=f"Mach {mach:g}",
                )
            failed_qaa = [
                entry.q_aa
                for entry in entries
                if entry.method_family != "legacy_sos_v4"
                and entry.mach == mach
                and entry.status == "failed"
            ]
            if failed_qaa:
                axis.scatter(
                    failed_qaa,
                    [0.04 + 0.04 * (mach == 10.0)] * len(failed_qaa),
                    transform=axis.get_xaxis_transform(),
                    marker="x",
                    color="crimson" if mach == 3.0 else "darkred",
                    label=f"Mach {mach:g} failed (axis floor)",
                    clip_on=False,
                )
        axis.set_xlabel("q_aa")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend()
        path = output_directory / filename
        figure.savefig(path, dpi=200)
        plt.close(figure)
        output_paths.append(path)
    return output_paths


def _strict_json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_value(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def validate_scan_matrix(
    entries: list[ScanEntry], *, scope: str | None = None
) -> ScanMatrixValidation:
    errors: list[str] = []
    for entry in entries:
        if not np.isfinite(entry.q_aa) or entry.q_aa < 0.0:
            errors.append("scan matrix entry q_aa must be finite and non-negative")
    candidate_qaa = tuple(
        sorted(
            {entry.q_aa for entry in entries if entry.method_family != "legacy_sos_v4"},
            reverse=True,
        )
    )
    inferred_scope = "formal" if candidate_qaa == Q_AA_SCAN else "diagnostic_subset"
    effective_scope = inferred_scope if scope is None else scope
    if effective_scope not in {"formal", "diagnostic_subset"}:
        raise ValueError("scope must be 'formal' or 'diagnostic_subset'")
    if effective_scope == "formal" and candidate_qaa != Q_AA_SCAN:
        errors.append("formal scan matrix must contain the exact frozen Q_AA_SCAN")
    if 13.2 not in candidate_qaa:
        errors.append("scan matrix is missing saturated q_aa=13.2")
    keys = [(entry.method_family, entry.mach, entry.q_aa) for entry in entries]
    if len(keys) != len(set(keys)):
        errors.append("duplicate scan matrix row")
    expected = {("legacy_sos_v4", 3.0, 13.2)}
    for q_aa in candidate_qaa:
        family = "saturated_reference" if q_aa == 13.2 else "unbounded_qaa"
        expected.update({(family, 3.0, q_aa), (family, 10.0, q_aa)})
    extras = set(keys) - expected
    missing = expected - set(keys)
    if extras:
        errors.append(f"extra scan matrix rows: {sorted(extras)}")
    if missing:
        errors.append(f"missing scan matrix rows: {sorted(missing)}")
    contexts = {
        "nx": {entry.nx for entry in entries},
        "final_time": {entry.final_time for entry in entries},
        "time_integrator": {entry.time_integrator for entry in entries},
        "steps": {entry.steps for entry in entries},
        "q_at": {entry.q_at for entry in entries},
    }
    for field, values in contexts.items():
        expected_value = (
            "backward_euler"
            if field == "time_integrator"
            else 0.0
            if field == "q_at"
            else None
        )
        if len(values) != 1 or (
            expected_value is not None and values != {expected_value}
        ):
            errors.append(f"scan matrix context mismatch for {field}")
    if len(contexts["nx"]) == 1:
        nx_value = next(iter(contexts["nx"]))
        if isinstance(nx_value, bool) or not isinstance(nx_value, int) or nx_value <= 0:
            errors.append("scan matrix context invalid for nx")
    if len(contexts["final_time"]) == 1:
        final_value = float(next(iter(contexts["final_time"])))
        if not np.isfinite(final_value) or final_value < 0.0:
            errors.append("scan matrix context invalid for final_time")
    if len(contexts["steps"]) == 1:
        steps_value = next(iter(contexts["steps"]))
        if isinstance(steps_value, bool) or not isinstance(steps_value, int) or steps_value <= 0:
            errors.append("scan matrix context invalid for steps")
    return ScanMatrixValidation(
        valid=not errors,
        errors=tuple(errors),
        scope=effective_scope,
        q_aa_values=candidate_qaa,
        nx=next(iter(contexts["nx"])) if len(contexts["nx"]) == 1 else None,
        final_time=(
            next(iter(contexts["final_time"]))
            if len(contexts["final_time"]) == 1
            else None
        ),
        steps=next(iter(contexts["steps"])) if len(contexts["steps"]) == 1 else None,
    )


def _default_qat_runner(
    method_family: str,
    mach: float,
    q_aa: float,
    q_at: float,
    **options: object,
) -> NormalShockRun:
    return run_normal_shock_with_method(
        make_unbounded_method(
            f"{method_family}_qaa_{q_aa:g}_qat_{q_at:g}", q_aa=q_aa, q_at=q_at
        ),
        mach=mach,
        **options,
    )


def run_qat_zero_contribution_audit(
    entries: list[ScanEntry],
    *,
    selected_qaa: float | None,
    runner: Callable[..., NormalShockRun] | None = None,
    q_at: float = QAT_AUDIT_VALUE,
    tolerance: float = QAT_AUDIT_TOLERANCE,
) -> list[dict[str, object]]:
    """Audit q_at zero contribution against retained q_at=0 scan states."""

    execute = _default_qat_runner if runner is None else runner
    q_values = [13.2]
    if selected_qaa is not None and selected_qaa != 13.2:
        q_values.append(float(selected_qaa))
    rows: list[dict[str, object]] = []
    for q_aa in q_values:
        for mach in (3.0, 10.0):
            baseline = next(
                (
                    entry
                    for entry in entries
                    if entry.method_family != "legacy_sos_v4"
                    and entry.q_aa == q_aa
                    and entry.mach == mach
                ),
                None,
            )
            row: dict[str, object] = {
                "method_family": (
                    "saturated_reference" if q_aa == 13.2 else "selected_candidate"
                ),
                "mach": mach,
                "q_aa": q_aa,
                "q_at": q_at,
                "tolerance": tolerance,
                "nx": None if baseline is None else baseline.nx,
                "final_time": None if baseline is None else baseline.final_time,
                "steps": None if baseline is None else baseline.steps,
                "time_integrator": "backward_euler",
                "claim": "one_dimensional_zero_contribution_only",
                "status": "not_run",
                "error": "",
                "passed": False,
                "max_conservative_state_diff": None,
            }
            if baseline is None or baseline.result is None:
                row["error"] = "q_at=0 baseline unavailable"
                rows.append(row)
                continue
            try:
                result = execute(
                    row["method_family"],
                    mach,
                    q_aa,
                    q_at,
                    nx=baseline.nx,
                    final_time=baseline.final_time,
                    time_integrator="backward_euler",
                    steps=baseline.steps,
                )
            except ImplicitStepFailure as error:
                row["status"] = "failed"
                row["error"] = f"{type(error).__name__}: {error}"
                row.update(_implicit_failure_fields(error))
            except Exception as error:
                row["status"] = "failed"
                row["error"] = f"{type(error).__name__}: {error}"
            else:
                difference = float(np.max(np.abs(result.state - baseline.result.state)))
                row["status"] = "completed"
                row["max_conservative_state_diff"] = difference
                row["passed"] = difference <= tolerance
            rows.append(row)
    return rows


def validate_qat_audit(
    rows: list[Mapping[str, object]],
    *,
    entries: list[ScanEntry],
    selected_qaa: float | None,
) -> QatAuditDecision:
    errors: list[str] = []
    q_values = [13.2]
    if selected_qaa is not None and selected_qaa != 13.2:
        q_values.append(float(selected_qaa))
    expected = {(q_aa, mach) for q_aa in q_values for mach in (3.0, 10.0)}
    keys: list[tuple[float, float]] = []
    scan_validation = validate_scan_matrix(entries)
    if not scan_validation.valid:
        errors.append("scan context is invalid")
    for index, row in enumerate(rows):
        try:
            key = (float(row["q_aa"]), float(row["mach"]))
        except (KeyError, TypeError, ValueError):
            errors.append(f"row {index} has invalid qaa/mach")
            continue
        keys.append(key)
        if key not in expected:
            errors.append(f"extra q_at audit row {key}")
            continue
        expected_family = "saturated_reference" if key[0] == 13.2 else "selected_candidate"
        required = {
            "method_family": expected_family,
            "q_at": QAT_AUDIT_VALUE,
            "tolerance": QAT_AUDIT_TOLERANCE,
            "nx": scan_validation.nx,
            "final_time": scan_validation.final_time,
            "steps": scan_validation.steps,
            "time_integrator": "backward_euler",
            "claim": "one_dimensional_zero_contribution_only",
        }
        for field, value in required.items():
            if row.get(field) != value:
                errors.append(f"row {key} metadata mismatch for {field}")
        if row.get("status") != "completed":
            errors.append(f"row {key} did not complete")
            continue
        if row.get("error") != "":
            errors.append(f"row {key} completed with nonempty error")
        try:
            difference = float(row["max_conservative_state_diff"])
        except (KeyError, TypeError, ValueError):
            difference = np.inf
        if (
            not np.isfinite(difference)
            or difference < 0.0
            or difference > QAT_AUDIT_TOLERANCE
            or row.get("passed") is not True
        ):
            errors.append(f"row {key} failed zero-contribution tolerance")
    if len(keys) != len(set(keys)):
        errors.append("duplicate q_at audit row")
    for key in expected - set(keys):
        errors.append(f"missing q_at audit row {key}")
    return QatAuditDecision(
        go=not errors,
        reason="q_at_zero_contribution_passed" if not errors else "q_at_zero_contribution_no_go",
        validation_errors=tuple(errors),
    )


def export_qaa_scan(
    entries: list[ScanEntry],
    output_directory: str | Path,
    *,
    steps_source: str = "explicit_unverified",
    scope: str | None = None,
    qat_audit: list[Mapping[str, object]] | None = None,
) -> list[Path]:
    """Export raw rows, frozen gate manifest, ranking, profiles and plots."""

    if not entries:
        raise ValueError("entries must not be empty")
    allowed_steps_sources = {
        "generated_time_convergence_decision",
        "loaded_time_convergence_decision",
        "explicit_unverified",
    }
    if steps_source not in allowed_steps_sources:
        raise ValueError("steps_source is not a frozen allowed value")
    validation = validate_scan_matrix(entries, scope=scope)
    if not validation.valid:
        raise ValueError("; ".join(validation.errors))
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    rows = [_entry_row(entry) for entry in entries]
    summary_path = output_directory / "scan_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*SCAN_FIELDS, *FAILURE_FIELDS])
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in (*SCAN_FIELDS, *FAILURE_FIELDS)}
            for row in rows
        )

    assessments = _candidate_assessments(entries)
    candidate_decision = select_candidate(assessments)
    qat_decision = (
        QatAuditDecision(False, "q_at_audit_not_supplied", ("audit rows missing",))
        if qat_audit is None
        else validate_qat_audit(
            list(qat_audit),
            entries=entries,
            selected_qaa=candidate_decision.selected_qaa,
        )
    )
    ranking_path = output_directory / "candidate_ranking.csv"
    with ranking_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("q_aa", "feasible", "score", "reasons"))
        writer.writeheader()
        for assessment in assessments:
            writer.writerow(
                {
                    "q_aa": assessment.q_aa,
                    "feasible": assessment.feasible,
                    "score": assessment.score,
                    "reasons": ";".join(assessment.reasons),
                }
            )

    manifest = {
        "case": "one-dimensional stationary ideal-gas normal shock",
        "mach_values": [3.0, 10.0],
        "q_aa_scan": sorted(
            {entry.q_aa for entry in entries if entry.method_family != "legacy_sos_v4"},
            reverse=True,
        ),
        "q_at": 0.0,
        "nx": validation.nx,
        "final_time": validation.final_time,
        "time_integrator": "backward_euler",
        "common_steps": validation.steps,
        "steps_source": steps_source,
        "dt": validation.final_time / validation.steps,
        "scope": validation.scope,
        "retry_policy": "none",
        "state_clipping": "none",
        "frozen_gates": {
            "q_aa_nonzero": "q_aa > 0",
            "completed_and_positive": "both Mach runs complete with positive state",
            "saturated_width_nonincrease": "both widths <= saturated reference",
            "legacy_m3_width_target": "W3/W3_legacy <= 0.8",
            "saturated_m10_width_target": "W10/W10_saturated <= 0.8",
            "pressure_undershoot_limit": UNDERSHOOT_LIMIT,
            "pressure_positivity": P_MIN_LIMIT,
            "pressure_tv_limit": TV_LIMIT,
            "pressure_overshoot_limit": {
                "relative": TV_LIMIT,
                "zero_reference_floor": OVERSHOOT_ABSOLUTE_FLOOR,
            },
            "density_overshoot_limit": {
                "relative": TV_LIMIT,
                "zero_reference_floor": OVERSHOOT_ABSOLUTE_FLOOR,
            },
            "scaled_acoustic_psd": "lambda_min >= -1e-11*max(1, acoustic_norm_max)",
        },
        "entries": rows,
        "ranking": [
            {
                "q_aa": item.q_aa,
                "feasible": item.feasible,
                "score": item.score,
                "reasons": item.reasons,
            }
            for item in assessments
        ],
        "candidate_decision": {
            "go": candidate_decision.go,
            "selected_qaa": candidate_decision.selected_qaa,
            "reason": candidate_decision.reason,
            "tie_break": candidate_decision.tie_break,
        },
        "qat_zero_contribution_audit": {
            "q_at": QAT_AUDIT_VALUE,
            "tolerance": QAT_AUDIT_TOLERANCE,
            "claim": "one_dimensional_zero_contribution_only_not_q_at_optimization",
            "rows": [] if qat_audit is None else list(qat_audit),
            "not_run_reason": (
                "audit not supplied to exporter" if qat_audit is None else None
            ),
            "decision": {
                "go": qat_decision.go,
                "reason": qat_decision.reason,
                "validation_errors": list(qat_decision.validation_errors),
            },
        },
        "plot_audit": {
            "candidate_failures_by_mach": {
                f"{mach:g}": [
                    {"method_family": entry.method_family, "q_aa": entry.q_aa}
                    for entry in entries
                    if entry.mach == mach
                    and entry.status == "failed"
                    and entry.method_family != "legacy_sos_v4"
                ]
                for mach in (3.0, 10.0)
            },
            "reference_failures": [
                {
                    "method_family": entry.method_family,
                    "mach": entry.mach,
                    "q_aa": entry.q_aa,
                }
                for entry in entries
                if entry.status == "failed" and entry.method_family == "legacy_sos_v4"
            ],
            "failed_points_rendering": (
                "x markers at the axes-coordinate floor; no metric value is imputed"
            ),
            "profile_failure_annotation": True,
            "failure_legend": True,
        },
    }
    manifest_path = output_directory / "scan_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(
            _strict_json_value(manifest),
            stream,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    metric_paths = _export_metric_plots(entries, output_directory)
    profile_paths = _export_scan_profiles(entries, output_directory)
    return [summary_path, manifest_path, ranking_path, *metric_paths, *profile_paths]


def _time_convergence_row(
    representative: TimeConvergenceRepresentative,
    steps: int,
    *,
    nx: int,
    final_time: float,
    runner: ScanRunner,
) -> dict[str, object]:
    row: dict[str, object] = {
        "representative": representative.name,
        "method_family": representative.method_family,
        "mach": representative.mach,
        "q_aa": representative.q_aa,
        "q_at": 0.0,
        "nx": nx,
        "final_time": float(final_time),
        "time_integrator": "backward_euler",
        "steps": steps,
        "dt": float(final_time) / steps,
        "status": "failed",
        "error": "",
    }
    try:
        result = runner(
            representative.method_family,
            representative.mach,
            representative.q_aa,
            nx=nx,
            final_time=final_time,
            time_integrator="backward_euler",
            steps=steps,
        )
    except ImplicitStepFailure as error:
        row["error"] = f"{type(error).__name__}: {error}"
        row.update(_implicit_failure_fields(error))
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
        row.update(
            {
                "original_reason_type": type(error).__name__,
                "original_reason": str(error),
            }
        )
    else:
        row["status"] = "completed"
        row.update(result.metrics)
    return row


def run_time_convergence_study(
    *,
    nx: int,
    final_time: float,
    runner: ScanRunner | None = None,
) -> list[dict[str, object]]:
    """Run the exact frozen five-member/four-step BE convergence matrix."""

    execute = _default_scan_runner if runner is None else runner
    return [
        _time_convergence_row(
            representative,
            steps,
            nx=nx,
            final_time=final_time,
            runner=execute,
        )
        for representative in TIME_CONVERGENCE_REPRESENTATIVES
        for steps in TIME_CONVERGENCE_STEPS
    ]


def _positive_finite_metric(row: Mapping[str, object], field: str) -> bool:
    return _finite(row, field) and float(row[field]) > 0.0


def validate_time_convergence_matrix(
    rows: list[Mapping[str, object]],
) -> TimeMatrixValidation:
    """Validate the exact frozen 5-by-4 time-convergence matrix."""

    structural_errors: list[str] = []
    eligibility_errors: list[str] = []
    errors = structural_errors
    expected = {
        (representative.name, steps): representative
        for representative in TIME_CONVERGENCE_REPRESENTATIVES
        for steps in TIME_CONVERGENCE_STEPS
    }
    seen: dict[tuple[str, int], int] = {}
    for index, row in enumerate(rows):
        try:
            key = (str(row["representative"]), int(row["steps"]))
        except (KeyError, TypeError, ValueError):
            errors.append(f"row {index} has invalid representative/steps metadata")
            continue
        seen[key] = seen.get(key, 0) + 1
        if key not in expected:
            errors.append(f"extra matrix key {key}")
            continue
        representative = expected[key]
        if isinstance(row.get("steps"), bool) or row.get("steps") != key[1]:
            errors.append(f"row {key} steps metadata mismatch")
        metadata = {
            "method_family": representative.method_family,
            "mach": representative.mach,
            "q_aa": representative.q_aa,
            "q_at": 0.0,
        }
        for field, value in metadata.items():
            if row.get(field) != value:
                errors.append(f"row {key} metadata mismatch for {field}")
        if row.get("time_integrator") != "backward_euler":
            errors.append(f"row {key} metadata mismatch for time_integrator")
        if row.get("status") != "completed":
            eligibility_errors.append(f"row {key} failed or incomplete")
        for field in ("shock_width_cells", "pressure_tv"):
            if not _positive_finite_metric(row, field):
                eligibility_errors.append(f"row {key} has invalid {field}")
        work_values: dict[str, float] = {}
        for field in (
            "newton_iterations_total",
            "gmres_inner_iterations_total",
            "scaled_nonlinear_residual_rms_max",
            "newton_tolerance",
            "newton_max_iterations",
            "gmres_restart_cycle_limit",
        ):
            try:
                value = float(row[field])
            except (KeyError, TypeError, ValueError):
                value = np.nan
            work_values[field] = value
            if not np.isfinite(value) or value < 0.0:
                eligibility_errors.append(f"row {key} has invalid {field}")
        for field in (
            "newton_iterations_total",
            "gmres_inner_iterations_total",
            "newton_max_iterations",
            "gmres_restart_cycle_limit",
        ):
            value = work_values[field]
            if isinstance(row.get(field), bool) or (np.isfinite(value) and value != int(value)):
                eligibility_errors.append(f"row {key} has noninteger {field}")
        if (
            isinstance(row.get("newton_tolerance"), bool)
            or work_values["newton_tolerance"] != DEFAULT_NEWTON_TOLERANCE
        ):
            eligibility_errors.append(f"row {key} newton_tolerance differs from frozen value")
        if work_values["newton_max_iterations"] != DEFAULT_NEWTON_MAXITER:
            eligibility_errors.append(f"row {key} newton_max_iterations differs from frozen value")
        if work_values["gmres_restart_cycle_limit"] != DEFAULT_GMRES_MAXITER:
            eligibility_errors.append(f"row {key} gmres_restart_cycle_limit differs from frozen value")
        if (
            np.isfinite(work_values["scaled_nonlinear_residual_rms_max"])
            and np.isfinite(work_values["newton_tolerance"])
            and work_values["scaled_nonlinear_residual_rms_max"]
            > work_values["newton_tolerance"]
        ):
            eligibility_errors.append(f"row {key} nonlinear residual exceeds tolerance")
        try:
            final_time = float(row["final_time"])
            dt = float(row["dt"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"row {key} has invalid final_time/dt context")
        else:
            if (
                not np.isfinite(final_time)
                or final_time < 0.0
                or not np.isfinite(dt)
                or dt != final_time / key[1]
            ):
                errors.append(f"row {key} context mismatch for dt")
        try:
            nx = int(row["nx"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"row {key} has invalid nx context")
        else:
            if isinstance(row.get("nx"), bool) or nx <= 0 or row.get("nx") != nx:
                errors.append(f"row {key} has invalid nx context")

    for key in expected:
        count = seen.get(key, 0)
        if count == 0:
            errors.append(f"missing matrix key {key}")
        elif count > 1:
            errors.append(f"duplicate matrix key {key}")

    nx_values: set[int] = set()
    final_time_values: set[float] = set()
    for row in rows:
        try:
            nx_values.add(int(row["nx"]))
            final_time_values.add(float(row["final_time"]))
        except (KeyError, TypeError, ValueError):
            continue
    if len(nx_values) != 1:
        errors.append("matrix context mismatch for nx")
    if len(final_time_values) != 1:
        errors.append("matrix context mismatch for final_time")
    combined = (*structural_errors, *eligibility_errors)
    return TimeMatrixValidation(
        valid=not combined,
        errors=tuple(combined),
        nx=next(iter(nx_values)) if len(nx_values) == 1 else None,
        final_time=next(iter(final_time_values)) if len(final_time_values) == 1 else None,
        structurally_valid=not structural_errors,
        structural_errors=tuple(structural_errors),
        eligibility_errors=tuple(eligibility_errors),
    )


def _relative_change(current: object, previous: object) -> float:
    try:
        current_value = float(current)
        previous_value = float(previous)
    except (TypeError, ValueError):
        return np.inf
    if (
        not np.isfinite(current_value)
        or not np.isfinite(previous_value)
        or previous_value <= 0.0
        or current_value < 0.0
    ):
        return np.inf
    return abs(current_value - previous_value) / abs(previous_value)


def _strict_relative_change_below(current: object, previous: object, limit: str) -> bool:
    """Compare the represented decimal values with the frozen strict limit."""

    try:
        current_decimal = Decimal(str(current))
        previous_decimal = Decimal(str(previous))
        limit_decimal = Decimal(limit)
    except (InvalidOperation, ValueError):
        return False
    if (
        not current_decimal.is_finite()
        or not previous_decimal.is_finite()
        or current_decimal < 0
        or previous_decimal <= 0
    ):
        return False
    return abs(current_decimal - previous_decimal) / abs(previous_decimal) < limit_decimal


def _convergence_changes(rows: list[Mapping[str, object]]) -> list[dict[str, object]]:
    indexed = {
        (str(row.get("representative")), int(row.get("steps", -1))): row
        for row in rows
    }
    changes: list[dict[str, object]] = []
    for representative in TIME_CONVERGENCE_REPRESENTATIVES:
        for previous_steps, steps in zip(
            TIME_CONVERGENCE_STEPS[:-1], TIME_CONVERGENCE_STEPS[1:]
        ):
            previous = indexed.get((representative.name, previous_steps), {})
            current = indexed.get((representative.name, steps), {})
            pair_completed = (
                previous.get("status") == "completed"
                and current.get("status") == "completed"
                and _positive_finite_metric(previous, "shock_width_cells")
                and _positive_finite_metric(current, "shock_width_cells")
                and _positive_finite_metric(previous, "pressure_tv")
                and _positive_finite_metric(current, "pressure_tv")
            )
            width_change = (
                _relative_change(
                    current.get("shock_width_cells"), previous.get("shock_width_cells")
                )
                if pair_completed
                else np.inf
            )
            tv_change = (
                _relative_change(current.get("pressure_tv"), previous.get("pressure_tv"))
                if pair_completed
                else np.inf
            )
            changes.append(
                {
                    "representative": representative.name,
                    "previous_steps": previous_steps,
                    "steps": steps,
                    "pair_completed": pair_completed,
                    "relative_width_change": float(width_change),
                    "relative_pressure_tv_change": float(tv_change),
                    "qualifies": bool(
                        pair_completed
                        and _strict_relative_change_below(
                            current.get("shock_width_cells"),
                            previous.get("shock_width_cells"),
                            "0.01",
                        )
                        and _strict_relative_change_below(
                            current.get("pressure_tv"),
                            previous.get("pressure_tv"),
                            "0.02",
                        )
                    ),
                }
            )
    return changes


def select_common_steps(
    rows: list[Mapping[str, object]],
) -> TimeConvergenceDecision:
    """Select the first doubling passing strict thresholds for all five members."""

    validation = validate_time_convergence_matrix(rows)
    changes = _convergence_changes(rows)
    if not validation.valid:
        return TimeConvergenceDecision(
            go=False,
            selected_steps=None,
            reason=(
                "invalid_time_convergence_matrix"
                if not validation.structurally_valid
                else "time_convergence_rows_ineligible"
            ),
            relative_changes=tuple(changes),
            validation_errors=validation.errors,
        )
    for steps in TIME_CONVERGENCE_STEPS[1:]:
        at_steps = [change for change in changes if change["steps"] == steps]
        if len(at_steps) == len(TIME_CONVERGENCE_REPRESENTATIVES) and all(
            bool(change["qualifies"]) for change in at_steps
        ):
            return TimeConvergenceDecision(
                go=True,
                selected_steps=steps,
                reason="selected_common_steps",
                relative_changes=tuple(changes),
            )
    return TimeConvergenceDecision(
        go=False,
        selected_steps=None,
        reason="no_common_converged_steps_through_400",
        relative_changes=tuple(changes),
    )


def _rows_with_relative_changes(
    rows: list[Mapping[str, object]], decision: TimeConvergenceDecision
) -> list[dict[str, object]]:
    changes = {
        (str(change["representative"]), int(change["steps"])): change
        for change in decision.relative_changes
    }
    exported: list[dict[str, object]] = []
    for source in rows:
        row = dict(source)
        change = changes.get((str(row.get("representative")), int(row.get("steps", -1))))
        row["relative_width_change"] = (
            None if change is None else change["relative_width_change"]
        )
        row["relative_pressure_tv_change"] = (
            None if change is None else change["relative_pressure_tv_change"]
        )
        row["doubling_qualifies"] = None if change is None else change["qualifies"]
        exported.append(row)
    return exported


def export_time_convergence(
    rows: list[Mapping[str, object]],
    decision: TimeConvergenceDecision,
    output_directory: str | Path,
) -> list[Path]:
    """Export raw convergence work and the machine-readable Go/No-Go decision."""

    validation = validate_time_convergence_matrix(rows)
    recomputed = select_common_steps(rows)
    if decision != recomputed:
        raise ValueError("supplied decision does not match recomputed decision")
    if not validation.structurally_valid:
        raise ValueError(
            "structurally invalid time matrix: " + "; ".join(validation.structural_errors)
        )
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    exported_rows = _rows_with_relative_changes(rows, decision)
    fields = [
        "representative",
        "method_family",
        "mach",
        "q_aa",
        "q_at",
        "nx",
        "final_time",
        "time_integrator",
        "steps",
        "dt",
        "status",
        "error",
        "shock_width_cells",
        "pressure_tv",
        "relative_width_change",
        "relative_pressure_tv_change",
        "doubling_qualifies",
        "newton_iterations_total",
        "gmres_inner_iterations_total",
        "scaled_nonlinear_residual_rms_max",
        *FAILURE_FIELDS,
    ]
    csv_path = output_directory / "time_convergence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in fields} for row in exported_rows
        )
    payload = {
        "nx": validation.nx,
        "final_time": validation.final_time,
        "representatives": [
            {
                "name": representative.name,
                "method_family": representative.method_family,
                "mach": representative.mach,
                "q_aa": representative.q_aa,
                "q_at": 0.0,
            }
            for representative in TIME_CONVERGENCE_REPRESENTATIVES
        ],
        "requested_step_counts": list(TIME_CONVERGENCE_STEPS),
        "time_integrator": "backward_euler",
        "thresholds": {
            "shock_width_relative_change_strictly_less_than": WIDTH_RELATIVE_CHANGE_LIMIT,
            "pressure_tv_relative_change_strictly_less_than": TV_RELATIVE_CHANGE_LIMIT,
        },
        "decision": {
            "go": decision.go,
            "selected_steps": decision.selected_steps,
            "reason": decision.reason,
            "validation_errors": list(decision.validation_errors),
        },
        "relative_changes": list(decision.relative_changes),
        "rows": exported_rows,
    }
    json_path = output_directory / "time_convergence.json"
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(
            _strict_json_value(payload),
            stream,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    return [csv_path, json_path]


def _load_time_convergence_decision(
    path: str | Path, *, expected_nx: int, expected_final_time: float
) -> dict[str, object]:
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    decision = payload.get("decision")
    if not isinstance(decision, dict):
        raise ValueError("time-convergence JSON must contain a decision object")
    if payload.get("time_integrator") != "backward_euler":
        raise ValueError("time_integrator in loaded decision must be backward_euler")
    if payload.get("nx") != expected_nx:
        raise ValueError("nx in loaded decision does not match this scan")
    try:
        loaded_final_time = float(payload.get("final_time"))
    except (TypeError, ValueError) as error:
        raise ValueError("final_time in loaded decision is invalid") from error
    if loaded_final_time != float(expected_final_time):
        raise ValueError("final_time in loaded decision does not match this scan")
    if payload.get("requested_step_counts") != list(TIME_CONVERGENCE_STEPS):
        raise ValueError("loaded decision step counts do not match the frozen step counts")
    expected_representatives = [
        {
            "name": representative.name,
            "method_family": representative.method_family,
            "mach": representative.mach,
            "q_aa": representative.q_aa,
            "q_at": 0.0,
        }
        for representative in TIME_CONVERGENCE_REPRESENTATIVES
    ]
    if payload.get("representatives") != expected_representatives:
        raise ValueError("representatives in loaded decision do not match the frozen set")
    selected = decision.get("selected_steps")
    if decision.get("go") is True and (
        isinstance(selected, bool)
        or not isinstance(selected, int)
        or selected not in TIME_CONVERGENCE_STEPS[1:]
    ):
        raise ValueError("selected_steps must be one of the frozen choices 100, 200, 400")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("loaded decision must include supporting rows")
    validation = validate_time_convergence_matrix(rows)
    if not validation.structurally_valid:
        raise ValueError(
            "loaded decision rows form a structurally invalid matrix: "
            + "; ".join(validation.structural_errors)
        )
    if validation.nx != expected_nx or validation.final_time != float(expected_final_time):
        raise ValueError("loaded decision row context does not match this scan")
    recomputed = select_common_steps(rows)
    if (
        decision.get("go") is not recomputed.go
        or decision.get("selected_steps") != recomputed.selected_steps
        or decision.get("reason") != recomputed.reason
        or decision.get("validation_errors", []) != list(recomputed.validation_errors)
        or payload.get("relative_changes")
        != _strict_json_value(list(recomputed.relative_changes))
    ):
        raise ValueError("loaded decision does not match recomputed supporting rows")
    if decision.get("go") is not True:
        return {
            "go": False,
            "selected_steps": None,
            "reason": str(decision.get("reason", "loaded_no_go_decision")),
        }
    return {
        "go": True,
        "selected_steps": selected,
        "reason": str(decision.get("reason", "selected_common_steps")),
    }


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Frozen fixed-step Backward-Euler unbounded q_aa scan"
    )
    parser.add_argument("--nx", type=int, default=200)
    parser.add_argument("--final-time", type=float, default=0.2)
    parser.add_argument("--time-integrator", default="backward_euler")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--run-time-convergence", action="store_true")
    parser.add_argument("--time-convergence-decision", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/normal_shock/unbounded_optimization/coarse_n200"),
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    scan_runner: ScanRunner | None = None,
    convergence_runner: ScanRunner | None = None,
    qat_runner: Callable[..., NormalShockRun] | None = None,
) -> int:
    """Run/load the convergence decision, then scan with one frozen step count."""

    parser = _argument_parser()
    arguments = parser.parse_args(argv)
    if arguments.time_integrator != "backward_euler":
        parser.error("formal scans require --time-integrator backward_euler")
    if arguments.run_time_convergence and arguments.time_convergence_decision is not None:
        parser.error("choose either --run-time-convergence or --time-convergence-decision")

    decision_steps: int | None = None
    if arguments.run_time_convergence:
        convergence_rows = run_time_convergence_study(
            nx=arguments.nx,
            final_time=arguments.final_time,
            runner=convergence_runner,
        )
        convergence_decision = select_common_steps(convergence_rows)
        export_time_convergence(convergence_rows, convergence_decision, arguments.output)
        if not convergence_decision.go:
            return 2
        decision_steps = convergence_decision.selected_steps
    elif arguments.time_convergence_decision is not None:
        loaded = _load_time_convergence_decision(
            arguments.time_convergence_decision,
            expected_nx=arguments.nx,
            expected_final_time=arguments.final_time,
        )
        if loaded["go"] is not True:
            return 2
        decision_steps = int(loaded["selected_steps"])

    if arguments.steps is not None and decision_steps is not None:
        if arguments.steps != decision_steps:
            parser.error("--steps must match the selected time-convergence decision")
    selected_steps = arguments.steps if arguments.steps is not None else decision_steps
    if selected_steps is None:
        parser.error(
            "provide --steps, --run-time-convergence, or --time-convergence-decision"
        )
    entries = run_qaa_scan(
        nx=arguments.nx,
        final_time=arguments.final_time,
        time_integrator="backward_euler",
        steps=selected_steps,
        q_aa_values=Q_AA_SCAN,
        runner=scan_runner,
    )
    if arguments.run_time_convergence:
        steps_source = "generated_time_convergence_decision"
    elif arguments.time_convergence_decision is not None:
        steps_source = "loaded_time_convergence_decision"
    else:
        steps_source = "explicit_unverified"
    candidate_decision = select_candidate(_candidate_assessments(entries))
    qat_audit = run_qat_zero_contribution_audit(
        entries, selected_qaa=candidate_decision.selected_qaa, runner=qat_runner
    )
    qat_decision = validate_qat_audit(
        qat_audit, entries=entries, selected_qaa=candidate_decision.selected_qaa
    )
    export_qaa_scan(
        entries,
        arguments.output,
        steps_source=steps_source,
        scope="formal",
        qat_audit=qat_audit,
    )
    if not candidate_decision.go:
        return 3
    return 0 if qat_decision.go else 4


if __name__ == "__main__":
    raise SystemExit(main())
