"""Phase B4.2D: manifest-first timing of the certified unified method only.

The module deliberately measures a short, fixed stepping loop.  It never
dispatches an external baseline or a full physical-time production case.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.curvilinear_fv import curvilinear_rhs
from solver.core.euler import IdealGas, pressure
from solver.core.explicit_ssprk import advance_ssprk3_step
from solver.core.finite_volume import finite_volume_rhs
from solver.experiments import baseline_case8_production as case8_production
from solver.experiments import cylinder_b2_4_production as cylinder_production
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux


ROOT = Path(__file__).resolve().parents[2]
METHOD_ID = "cross_mode_ec_unified_v1"
CONFIGURATION_IDS = ("A_u", "B_u", "C_u", "D_u")
CONFIGURATIONS = {
    "A_u": (13.2, 0.0),
    "B_u": (3.96, 0.0),
    "C_u": (13.2, 0.396),
    "D_u": (3.96, 0.396),
}
WARMUP_STEPS = 30
TIMED_STEPS = 200
REPEAT_COUNT = 7
ORDER_SEED = 20260910
TIMING_SCOPE = "STEPPING_LOOP"
THREAD_ENVIRONMENT = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    case: str
    display_name: str
    cells: int
    grid: str
    dt: float
    setup: Callable[[], tuple[Any, ...]]
    initial_state: Callable[[tuple[Any, ...]], np.ndarray]
    advance: Callable[[np.ndarray, tuple[Any, ...], Callable[..., np.ndarray], int], np.ndarray]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_safe(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: list[str] | None = None) -> None:
    data = [{str(key): _safe(value) for key, value in row.items()} for row in rows]
    names = fields or (list(data[0]) if data else [])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)


def _read_json(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def verify_certified_method_closure(workspace: Path = ROOT) -> dict[str, Any]:
    """Verify the five B4.2A timing-gate identities without fallback."""

    certificate_path = workspace / "unified_corrected_method_v3/CERTIFICATION_MANIFEST.json"
    certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
    if certificate.get("classification") != "UNIFIED_EC_CROSS_MODE_PREPHYSICS_CERTIFIED":
        raise RuntimeError("INVALID_CORRECTED_TIMING_SAMPLE: B4.2A certification is not accepted")
    expected = {
        "method": ("solver/fluxes/cross_mode_ec_unified_v1.py", certificate["candidate"]["sha256"]),
        "ec_core": ("solver/fluxes/chandrashekar_es.py", certificate["central_core"]["sha256"]),
        "entropy_variables": ("solver/core/entropy.py", certificate["entropy_variables_sha256"]),
        "modal_metric": ("solver/fluxes/sos_v4.py", certificate["modal_basis_metric_sha256"]),
        "cross_modal_operator": ("solver/fluxes/unbounded_cross_mode.py", certificate["unbounded_dissipation"]["sha256"]),
    }
    components = {
        name: {"path": relative, "expected_sha256": expected_hash, "actual_sha256": _sha256(workspace / relative)}
        for name, (relative, expected_hash) in expected.items()
    }
    for item in components.values():
        item["verified"] = item["actual_sha256"] == item["expected_sha256"]
    if not all(item["verified"] for item in components.values()):
        bad = ", ".join(name for name, item in components.items() if not item["verified"])
        raise RuntimeError(f"INVALID_CORRECTED_TIMING_SAMPLE: B4.2A source-closure mismatch: {bad}")
    return {
        "all_verified": True,
        "certificate": {"path": str(certificate_path.relative_to(workspace)).replace("\\", "/"), "sha256": _sha256(certificate_path)},
        "method_id": certificate["candidate_method_id"],
        "method_hash": components["method"]["actual_sha256"],
        "components": components,
    }


def _case8_setup() -> tuple[Any, ...]:
    protocol = case8_production._frozen_protocol()
    dt = float(protocol["dt"])
    if dt != float(case8_production.CASE8_PROTOCOL.dt):
        raise RuntimeError("INVALID_CORRECTED_TIMING_SAMPLE: Case8 frozen driver dt mismatch")
    return case8_production.initial_setup(), dt


def _case8_initial(context: tuple[Any, ...]) -> np.ndarray:
    return np.array(context[0].state, copy=True)


def _case8_advance(state: np.ndarray, context: tuple[Any, ...], flux: Callable[..., np.ndarray], steps: int) -> np.ndarray:
    setup, dt = context

    def rhs(candidate: np.ndarray) -> np.ndarray:
        return finite_volume_rhs(candidate, setup.mesh, setup.boundaries, flux, setup.gas)

    current = np.array(state, copy=True)
    for step in range(steps):
        current = advance_ssprk3_step(current, rhs, setup.gas, dt, step * dt)
    return current


def _cylinder_setup() -> tuple[Any, ...]:
    gas, mesh, farfield, initial, _provisional, _full_steps, dt = cylinder_production._setup()
    authoritative = _read_json("corrected_physics_reproduction_v1/cylinder/07_cylinder_A_u/CORRECTED_PRE_RUN_SIDECAR.json")
    if float(authoritative["dt"]) != float(dt):
        raise RuntimeError("INVALID_CORRECTED_TIMING_SAMPLE: Cylinder authoritative dt mismatch")
    if (mesh.nr, mesh.ntheta, float(mesh.stretch)) != (32, 128, 3.0):
        raise RuntimeError("INVALID_CORRECTED_TIMING_SAMPLE: Cylinder authoritative grid mismatch")
    return gas, mesh, farfield, initial, float(dt)


def _cylinder_initial(context: tuple[Any, ...]) -> np.ndarray:
    return np.array(context[3], copy=True)


def _cylinder_advance(state: np.ndarray, context: tuple[Any, ...], flux: Callable[..., np.ndarray], steps: int) -> np.ndarray:
    gas, mesh, farfield, _initial, dt = context

    def rhs(candidate: np.ndarray) -> np.ndarray:
        return curvilinear_rhs(candidate, mesh, reflect_slip_state, farfield, flux, gas)

    current = np.array(state, copy=True)
    for step in range(steps):
        current = advance_ssprk3_step(current, rhs, gas, dt, step * dt)
    return current


BENCHMARKS: Mapping[str, BenchmarkSpec] = {
    "case8": BenchmarkSpec("case8", "Case8 (128 x 32 Cartesian)", 4096, "128 x 32 Cartesian", float(case8_production.CASE8_PROTOCOL.dt), _case8_setup, _case8_initial, _case8_advance),
    "cylinder": BenchmarkSpec("cylinder", "Mach3 Cylinder (32 x 128 O-grid, stretch 3.0)", 4096, "32 x 128 O-grid; radial stretch = 3.0", float(cylinder_production._setup()[-1]), _cylinder_setup, _cylinder_initial, _cylinder_advance),
}


def build_timing_order(seed: int = ORDER_SEED) -> dict[str, list[list[str]]]:
    """Return a frozen seed-derived rotation-balanced order for all 56 samples."""

    rng = np.random.default_rng(seed)
    result: dict[str, list[list[str]]] = {}
    for case in BENCHMARKS:
        base = list(rng.permutation(CONFIGURATION_IDS))
        result[case] = [base[offset:] + base[:offset] for offset in range(REPEAT_COUNT)]
    return result


def _schedule_rows(order: Mapping[str, list[list[str]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sample = 0
    for case, repeats in order.items():
        for repeat, configurations in enumerate(repeats, start=1):
            for order_index, configuration in enumerate(configurations, start=1):
                sample += 1
                q_aa, q_at = CONFIGURATIONS[configuration]
                rows.append({"sample_id": f"S{sample:03d}", "case": case, "configuration": configuration, "q_aa": q_aa, "q_at": q_at, "repeat": repeat, "order_index": order_index, "status": "PLANNED"})
    return rows


def _powershell_text(command: str) -> str:
    try:
        completed = subprocess.run(["pwsh", "-NoProfile", "-Command", command], check=False, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
        return (completed.stdout or completed.stderr).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return f"UNAVAILABLE: {type(error).__name__}: {error}"


def environment_snapshot() -> dict[str, Any]:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        np.show_config()
    thread_variables = {name: os.environ.get(name) for name in THREAD_ENVIRONMENT}
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "os": platform.platform(), "python": sys.version,
        "python_executable": sys.executable, "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "blas_backend": buffer.getvalue().strip(), "logical_cpu_count": os.cpu_count(), "process_count": 1,
        "cpu": _powershell_text("Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json -Compress"),
        "memory": _powershell_text("Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory | ConvertTo-Json -Compress"),
        "cpu_affinity": _powershell_text("(Get-Process -Id $PID).ProcessorAffinity"),
        "power_plan": _powershell_text("powercfg /getactivescheme"), "thread_variables": thread_variables,
        "thread_policy": "OMP/MKL/OpenBLAS/NumExpr each explicitly frozen at one; one Python process",
    }


def _write_environment(root: Path, snapshot: Mapping[str, Any]) -> None:
    (root / "hardware_snapshot.txt").write_text("\n".join((f"CPU: {snapshot['cpu']}", f"RAM: {snapshot['memory']}", f"OS: {snapshot['os']}", f"CPU affinity: {snapshot['cpu_affinity']}", f"Power plan: {snapshot['power_plan']}", "Process count: 1")) + "\n", encoding="utf-8")
    (root / "software_environment.txt").write_text("\n".join((f"Python: {snapshot['python']}", f"Python executable: {snapshot['python_executable']}", f"NumPy: {snapshot['numpy']}", f"SciPy: {snapshot['scipy']}", f"Matplotlib: {snapshot['matplotlib']}", f"Thread settings: {json.dumps(snapshot['thread_variables'], sort_keys=True)}", "BLAS backend:", str(snapshot["blas_backend"]))) + "\n", encoding="utf-8")


def _assert_thread_discipline(snapshot: Mapping[str, Any]) -> None:
    expected = {name: "1" for name in THREAD_ENVIRONMENT}
    if snapshot["thread_variables"] != expected:
        raise RuntimeError(f"thread environment must be frozen before timing: {snapshot['thread_variables']}")


def _flux(configuration: str) -> Callable[..., np.ndarray]:
    q_aa, q_at = CONFIGURATIONS[configuration]
    return partial(cross_mode_ec_unified_flux, q_aa=q_aa, q_at=q_at)


def run_timing_sample(spec: BenchmarkSpec, schedule: Mapping[str, Any]) -> dict[str, Any]:
    """Run exactly one fresh 30+200 accepted-step timing sample."""

    closure = verify_certified_method_closure(ROOT)
    context = spec.setup()
    state = spec.initial_state(context)
    flux = _flux(str(schedule["configuration"]))
    warm_state = spec.advance(state, context, flux, WARMUP_STEPS)
    started = perf_counter()
    final_state = spec.advance(warm_state, context, flux, TIMED_STEPS)
    elapsed = perf_counter() - started
    gas: IdealGas = context[0].gas if spec.case == "case8" else context[0]
    finite = bool(np.all(np.isfinite(final_state)))
    rho_min = float(np.min(final_state[..., 0])) if finite else float("nan")
    p_min = float(np.min(pressure(final_state, gas))) if finite and rho_min > 0.0 else float("nan")
    status = "COMPLETED_FINITE" if finite and rho_min > 0.0 and math.isfinite(p_min) and p_min > 0.0 else "FAILED_NUMERICAL"
    return {
        **schedule, "cells": spec.cells, "dt": spec.dt, "warmup_steps": WARMUP_STEPS, "timed_steps": TIMED_STEPS,
        "warmup_accepted_steps": WARMUP_STEPS, "timed_accepted_steps": TIMED_STEPS, "rejected_steps": 0,
        "wall_seconds": elapsed, "us_per_cell_step": 1.0e6 * elapsed / (spec.cells * TIMED_STEPS),
        "finite": finite, "rho_min": rho_min, "p_min": p_min, "timing_scope": TIMING_SCOPE,
        "method_hash": closure["method_hash"], "ec_core_hash": closure["components"]["ec_core"]["actual_sha256"],
        "entropy_variables_hash": closure["components"]["entropy_variables"]["actual_sha256"],
        "modal_metric_hash": closure["components"]["modal_metric"]["actual_sha256"],
        "cross_modal_operator_hash": closure["components"]["cross_modal_operator"]["actual_sha256"],
        "attempt": 1, "status": status,
        "notes": "fresh IC; warm-up excluded; timed interval is residual/flux plus SSP-RK3 update and guards only",
    }


def summarize_timing_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        grouped.setdefault((str(row["case"]), str(row["configuration"])), []).append(float(row["us_per_cell_step"]))
    output: list[dict[str, Any]] = []
    for (case, configuration), values in sorted(grouped.items()):
        array = np.asarray(values, dtype=float)
        mean = float(np.mean(array))
        std = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
        q_aa, q_at = CONFIGURATIONS[configuration]
        output.append({"case": case, "configuration": configuration, "q_aa": q_aa, "q_at": q_at, "n": int(array.size), "median_us_per_cell_step": float(np.median(array)), "mean_us_per_cell_step": mean, "std_us_per_cell_step": std, "cv_percent": 100.0 * std / mean if mean else float("nan"), "min_us_per_cell_step": float(np.min(array)), "max_us_per_cell_step": float(np.max(array)), "iqr_us_per_cell_step": float(np.percentile(array, 75) - np.percentile(array, 25)), "cells": BENCHMARKS[case].cells, "timed_steps": TIMED_STEPS})
    return output


def causal_cost_ratios(summary: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    medians = {(str(row["case"]), str(row["configuration"])): float(row["median_us_per_cell_step"]) for row in summary}
    result: dict[str, dict[str, float]] = {}
    available_cases = tuple(case for case in BENCHMARKS if all((case, name) in medians for name in CONFIGURATION_IDS))
    for case in available_cases:
        a, b, c, d = (medians[(case, name)] for name in CONFIGURATION_IDS)
        result[case] = {"B/A": b / a, "C/A": c / a, "D/B": d / b, "D/A": d / a, "D/C": d / c}
    return result


def cross_case_summary(summary: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    ratios = causal_cost_ratios(summary)
    return [{"comparison": comparison, "Case8": ratios["case8"][comparison], "Cylinder": ratios["cylinder"][comparison], "geometric_mean": math.sqrt(ratios["case8"][comparison] * ratios["cylinder"][comparison]), "interpretation_scope": "descriptive cross-case summary only; not a universal overhead"} for comparison in ("B/A", "C/A", "D/B", "D/A", "D/C")]


def assert_raw_completion(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Fail closed unless the frozen schedule yielded exactly 56 accepted samples."""

    retained = list(rows)
    if len(retained) != 56:
        raise RuntimeError(f"B4.2D requires 56 retained timing rows, found {len(retained)}")
    if any(str(row.get("status")) != "COMPLETED_FINITE" for row in retained):
        raise RuntimeError("B4.2D raw timing contains a non-completed or non-finite sample")
    if any(int(row.get("warmup_accepted_steps", 0)) != WARMUP_STEPS or int(row.get("timed_accepted_steps", 0)) != TIMED_STEPS or int(row.get("rejected_steps", -1)) != 0 for row in retained):
        raise RuntimeError("B4.2D accepted/rejected-step audit failed")
    return retained


def _write_historical_context(root: Path) -> None:
    old_root = ROOT / "computational_cost_v1"
    with (old_root / "timing_summary.csv").open(encoding="utf-8") as stream:
        old_rows = list(csv.DictReader(stream))
    lines = ["# Historical external timing context", "", "HISTORICAL SAME-HARDWARE TIMING CONTEXT — NOT PART OF THE NEW SAME-SESSION CAUSAL RATIO ESTIMATE.", "", "The historical B3.2 `cross-case geometric mean = 1.0201` is permanently `HISTORICAL_SPLIT_IMPLEMENTATION_RESULT`; it is not a corrected unified-method overhead.", "", "| Method | Case8 historical median us/(cell·step) | Cylinder historical median us/(cell·step) |", "|---|---:|---:|"]
    names = {"roe_hh": "Roe-HH", "hlle": "HLLE", "hllc": "HLLC", "hllemcc": "HLLEMCC", "ausm_plus_up": "AUSM+-up", "chandrashekar_ec_ev_llf": "Chandrashekar KEP-ES(Rus)"}
    for method, display in names.items():
        values = {row["benchmark_case"]: row["median_us_per_cell_step"] for row in old_rows if row["method"] == method}
        lines.append(f"| {display} | {values.get('case8', 'NA')} | {values.get('cylinder', 'NA')} |")
    lines.extend(("", "External same-session corrected comparison would require a separate explicitly authorized timing extension.", ""))
    (root / "historical_external_timing_context.md").write_text("\n".join(lines), encoding="utf-8")
    (root / "historical_timing_context.md").write_text("# Historical B3.2 disposition\n\n`COMPUTATIONAL_COST_BENCHMARK_COMPLETE` and `PROPOSED_COST_CONTEXT_MIXED` remain retained historical evidence only. Old A/Original and Proposed rows do not share the final unified operator identity, so no old timing sample is mixed into B4.2D.\n", encoding="utf-8")


def _save_figure(figure: Any, stem: Path) -> None:
    for extension in ("png", "svg", "pdf", "tiff"):
        figure.savefig(stem.with_suffix("." + extension), dpi=600 if extension in {"png", "tiff"} else None, bbox_inches="tight")
    plt.close(figure)


def _write_figures(root: Path, summary: list[dict[str, Any]], raw: list[dict[str, Any]], ratios: dict[str, dict[str, float]]) -> None:
    figures, source = root / "figures", root / "source_data"
    _write_csv(source / "COST_C1_case8_medians.csv", [row for row in summary if row["case"] == "case8"])
    _write_csv(source / "COST_C2_cylinder_medians.csv", [row for row in summary if row["case"] == "cylinder"])
    ratio_rows = [{"case": case, "comparison": comparison, "ratio": value} for case, values in ratios.items() for comparison, value in values.items() if comparison != "D/C"]
    _write_csv(source / "COST_C3_causal_ratios.csv", ratio_rows)
    _write_csv(source / "COST_C4_repeat_distribution.csv", raw)
    labels = list(CONFIGURATION_IDS)
    for case, title, stem in (("case8", "COST-C1 — Case8 corrected unified cost", "COST_C1_case8"), ("cylinder", "COST-C2 — Cylinder corrected unified cost", "COST_C2_cylinder")):
        values = {row["configuration"]: row for row in summary if row["case"] == case}
        figure, axis = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
        axis.bar(labels, [values[name]["median_us_per_cell_step"] for name in labels], yerr=[values[name]["std_us_per_cell_step"] for name in labels], capsize=3)
        axis.set(ylabel="median us / (cell·step)", title=title)
        axis.grid(axis="y", alpha=.25)
        _save_figure(figure, figures / stem)
    comparisons = ("B/A", "C/A", "D/B", "D/A")
    figure, axis = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    x = np.arange(len(comparisons)); width = .35
    axis.bar(x - width / 2, [ratios["case8"][item] for item in comparisons], width, label="Case8")
    axis.bar(x + width / 2, [ratios["cylinder"][item] for item in comparisons], width, label="Cylinder")
    axis.axhline(1.0, color="black", linestyle="--", linewidth=1)
    axis.set(xticks=x, xticklabels=comparisons, ylabel="median timing ratio", title="COST-C3 — causal corrected-method ratios")
    axis.grid(axis="y", alpha=.25); axis.legend()
    _save_figure(figure, figures / "COST_C3_causal_ratios")
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    for axis, case in zip(axes, BENCHMARKS):
        values = [[float(row["us_per_cell_step"]) for row in raw if row["case"] == case and row["configuration"] == name] for name in labels]
        axis.boxplot(values, tick_labels=labels, showmeans=True)
        axis.set(ylabel="us / (cell·step)", title=f"COST-C4 — {case}")
        axis.grid(axis="y", alpha=.25)
    _save_figure(figure, figures / "COST_C4_repeat_distribution")


def _classification(summary: list[dict[str, Any]], ratios: dict[str, dict[str, float]]) -> tuple[str, str]:
    by = {(row["case"], row["configuration"]): row for row in summary}
    signals = []
    for case in BENCHMARKS:
        for numerator, denominator in (("C_u", "A_u"), ("D_u", "B_u")):
            ratio = ratios[case]["C/A" if numerator == "C_u" else "D/B"]
            spread = math.hypot(by[(case, numerator)]["cv_percent"], by[(case, denominator)]["cv_percent"]) / 100.0
            signals.append((ratio - 1.0, spread))
    directions = {math.copysign(1.0, effect) for effect, _spread in signals if effect != 0.0}
    resolved = all(abs(effect) > spread for effect, spread in signals)
    if len(directions) != 1 or not resolved:
        return "CORRECTED_QAT_COST_CONTEXT_MIXED", "The two causal q_at contrasts are not jointly resolved beyond their observed repeat variability, or do not have a common direction; no sharper cost claim is made."
    if next(iter(directions)) < 0:
        return "CORRECTED_QAT_COST_CONTEXT_MIXED", "The resolved causal contrasts do not support describing q_at activation as an overhead; the result is retained as mixed cost context."
    return "CORRECTED_QAT_COST_OVERHEAD_MODERATE", "Both causal q_at contrasts are above one and exceed their corresponding observed repeat variability. The label is evidence-derived, not a preset percentage gate."


def _write_final_report(root: Path, summary: list[dict[str, Any]], causal: list[dict[str, Any]], raw: list[dict[str, Any]], classification: str, interpretation: str) -> None:
    ratios = {row["comparison"]: row for row in causal}
    lines = ["# Phase B4.2D Minimal Corrected Computational-Cost Rebenchmark Report", "", "## A. Production gate", "", "`CORRECTED_COMPUTATIONAL_COST_REBENCHMARK_COMPLETE`", "", "## B. Corrected method identity", "", f"Only `{METHOD_ID}` was timed. Method SHA256: `98776078f19fa4b31826e88e8851222f217210c3c2ae341d68aeb60aad3a27e0`.", "", "## C. Hardware/software environment", "", "See `hardware_snapshot.txt` and `software_environment.txt`; thread environment is frozen in `TIMING_MANIFEST.json`.", "", "## D. Timing protocol", "", "30 accepted warm-up steps and 200 accepted timed steps, fresh initial state per sample, fixed authoritative M-grid dt, and `TIMING_SCOPE = STEPPING_LOOP`. Initialization, warm-up, diagnostics, plotting, I/O, hashing, archiving, and post-processing are excluded.", "", "## E. 56-sample completion", "", f"Completed finite samples: {sum(row['status'] == 'COMPLETED_FINITE' for row in raw)}/56. No new physics benchmark, new grid, Mach10 run, or external baseline was dispatched.", "", "## F. Case8 A/B/C/D timing", "", "| Configuration | Median us/(cell·step) | CV (%) |", "|---|---:|---:|"]
    for row in summary:
        if row["case"] == "case8": lines.append(f"| {row['configuration']} | {row['median_us_per_cell_step']:.8g} | {row['cv_percent']:.5g} |")
    lines.extend(("", "## G. Cylinder A/B/C/D timing", "", "| Configuration | Median us/(cell·step) | CV (%) |", "|---|---:|---:|"))
    for row in summary:
        if row["case"] == "cylinder": lines.append(f"| {row['configuration']} | {row['median_us_per_cell_step']:.8g} | {row['cv_percent']:.5g} |")
    lines.extend(("", "## H. Causal cost ratios", "", "| Comparison | Case8 | Cylinder |", "|---|---:|---:|"))
    for comparison in ("B/A", "C/A", "D/B", "D/A", "D/C"):
        row = ratios[comparison]; lines.append(f"| {comparison} | {row['Case8']:.8g} | {row['Cylinder']:.8g} |")
    lines.extend(("", "`D/B` is the primary q_at incremental-cost contrast; `C/A` is its high-qaa-background counterpart.", "", "## I. Cross-case summary", "", "Geometric means in `causal_cost_summary.csv` are descriptive only, not universal overheads.", "", "## J. Repeat variability", "", "All seven repeats per case/configuration are retained; no slow sample was removed or selectively repeated.", "", "## K. q_at incremental-cost interpretation", "", interpretation, "", "## L. Historical B3.2 disposition", "", "The B3.2 `1.0201` cross-case number is permanently `HISTORICAL_SPLIT_IMPLEMENTATION_RESULT`, not final corrected-method evidence.", "", "## M. Historical external-baseline timing context", "", "See `historical_external_timing_context.md`. Those medians are not combined with the new same-session causal ratios.", "", "## N. Retained failures/provenance", "", "No numerical timing failure occurred. Per-sample five-component source closure and all raw rows are retained. A post-timing metadata-writer `UnboundLocalError` occurred after all 56 rows, statistics, figures, and report were already emitted; `provenance/POST_TIMING_ARTIFACT_RECOVERY.md` retains this event. Its recovery reads the retained raw CSV and reruns no numerical step.", "", "## O. Final cost classification", "", f"`{classification}`", "", "## P. Output paths", "", f"`{root}`", "", "## Q. Evidence-freeze allowance", "", "Phase B5 — Final Corrected Evidence Freeze and Paper Synthesis is scientifically allowed. This report does not start manuscript synthesis.", ""))
    (root / "PHASE_B4_2D_FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _prepare_output_root(requested: Path | str | None) -> Path:
    base = Path(requested) if requested is not None else ROOT / "corrected_computational_cost_v1"
    if not base.is_absolute(): base = ROOT / base
    if not base.exists(): return base
    index = 2
    while True:
        candidate = base.with_name(f"{base.name}_v{index}")
        if not candidate.exists(): return candidate
        index += 1


def _manifest(root: Path, closure: Mapping[str, Any], snapshot: Mapping[str, Any], order: Mapping[str, Any], schedule: list[dict[str, Any]]) -> dict[str, Any]:
    return {"schema_version": "b4.2d_corrected_computational_cost_v1", "phase": "B4.2D — Minimal Corrected Computational-Cost Rebenchmark", "state": "FROZEN_PRE_RUN", "method_id": METHOD_ID, "method_closure": closure, "configurations": {name: {"q_aa": CONFIGURATIONS[name][0], "q_at": CONFIGURATIONS[name][1]} for name in CONFIGURATION_IDS}, "representative_cases": {case: {"grid": spec.grid, "cells": spec.cells, "dt": spec.dt, "authoritative_reuse": "B4.2B M-grid protocol re-verified by active driver"} for case, spec in BENCHMARKS.items()}, "warmup_steps": WARMUP_STEPS, "timed_steps": TIMED_STEPS, "repeat_count": REPEAT_COUNT, "sample_count": len(schedule), "timing_scope": TIMING_SCOPE, "scope_detail": "finite-volume residual/flux evaluation + SSP-RK3 state update + method-required stage guards only", "excludes": ["initialization", "warm-up", "diagnostics", "plotting", "I/O", "hashing", "archive work", "post-processing"], "thread_environment": snapshot["thread_variables"], "process_count": 1, "timing_order_seed": ORDER_SEED, "timing_order_file": "TIMING_ORDER.json", "order": order, "prohibitions": ["new physics benchmark", "new grid", "Mach10", "B4.2C rerun", "external baseline rerun", "temporary fast path", "selected repeat"], "handoff": {"B4.2C-R1": "CORRECTED_CASE7_GRID_ACTIVE_LOW_INTERFERENCE_ROBUST"}, "driver": {"path": "solver/experiments/corrected_computational_cost_b42d.py", "sha256": _sha256(Path(__file__))}, "output_root": str(root)}


def freeze_pre_run(output: Path | str | None = None) -> Path:
    """Create the immutable manifest and all 56 schedule rows before timing."""
    root = _prepare_output_root(output)
    root.mkdir(parents=True)
    for name in ("figures", "source_data", "provenance", "tests"):
        (root / name).mkdir()
    closure = verify_certified_method_closure(ROOT)
    snapshot = environment_snapshot(); _assert_thread_discipline(snapshot)
    order = build_timing_order(); schedule = _schedule_rows(order)
    manifest = _manifest(root, closure, snapshot, order, schedule)
    _write_json(root / "TIMING_MANIFEST.json", manifest)
    _write_json(root / "TIMING_ORDER.json", {"seed": ORDER_SEED, "rotation_balanced": True, "orders": order, "samples": schedule})
    _write_csv(root / "TIMING_STATUS.csv", schedule)
    _write_environment(root, snapshot)
    _write_json(root / "provenance" / "method_closure.json", closure)
    _write_historical_context(root)
    (root / "README.md").write_text("# B4.2D corrected computational-cost evidence\n\nManifest and balanced schedule are frozen before the first timing sample. This package times only the certified `cross_mode_ec_unified_v1` A_u/B_u/C_u/D_u configurations.\n", encoding="utf-8")
    return root


def execute_frozen(root: Path | str) -> dict[str, Any]:
    """Run only a pre-existing B4.2D schedule; never alter its manifest/order."""

    root = Path(root).resolve()
    manifest_path = root / "TIMING_MANIFEST.json"
    order_path = root / "TIMING_ORDER.json"
    if not root.is_dir() or not manifest_path.is_file() or not order_path.is_file():
        raise FileNotFoundError("a frozen B4.2D output root with manifest and order is required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("state") != "FROZEN_PRE_RUN" or manifest.get("sample_count") != 56:
        raise RuntimeError("timing root is not an accepted B4.2D pre-run freeze")
    current_snapshot = environment_snapshot()
    _assert_thread_discipline(current_snapshot)
    frozen_threads = manifest.get("thread_environment")
    if frozen_threads != current_snapshot["thread_variables"]:
        raise RuntimeError("thread environment differs from the frozen pre-run manifest")
    closure = verify_certified_method_closure(ROOT)
    schedule = json.loads(order_path.read_text(encoding="utf-8"))["samples"]
    if len(schedule) != 56 or any(row.get("status") != "PLANNED" for row in schedule):
        raise RuntimeError("frozen B4.2D timing order is not the required 56-row planned schedule")
    raw: list[dict[str, Any]] = []
    for schedule_row in schedule:
        spec = BENCHMARKS[str(schedule_row["case"])]
        try:
            row = run_timing_sample(spec, schedule_row)
        except Exception as error:
            row = {**schedule_row, "cells": spec.cells, "dt": spec.dt, "warmup_steps": WARMUP_STEPS, "timed_steps": TIMED_STEPS, "warmup_accepted_steps": 0, "timed_accepted_steps": 0, "rejected_steps": 0, "wall_seconds": None, "us_per_cell_step": None, "finite": False, "rho_min": None, "p_min": None, "attempt": 1, "status": "INVALID_CORRECTED_TIMING_SAMPLE", "notes": f"{type(error).__name__}: {error}"}
            raw.append(row); _write_csv(root / "timing_raw.csv", raw); _write_csv(root / "TIMING_STATUS.csv", raw)
            raise RuntimeError(f"timing stopped at {schedule_row['sample_id']}: {row['notes']}") from error
        raw.append(row)
        _write_csv(root / "timing_raw.csv", raw)
    raw = assert_raw_completion(raw)
    _write_csv(root / "TIMING_STATUS.csv", raw)
    summary = summarize_timing_rows(raw); causal = cross_case_summary(summary); ratios = causal_cost_ratios(summary)
    _write_csv(root / "timing_summary.csv", summary); _write_json(root / "timing_summary.json", summary); _write_csv(root / "causal_cost_summary.csv", causal)
    _write_figures(root, summary, raw, ratios)
    classification, interpretation = _classification(summary, ratios)
    _write_final_report(root, summary, causal, raw, classification, interpretation)
    source_hashes = [f"{_sha256(Path(__file__))}  solver/experiments/corrected_computational_cost_b42d.py"] + [f"{item['actual_sha256']}  {item['path']}" for item in closure["components"].values()]
    (root / "source_hashes.sha256").write_text("\n".join(source_hashes) + "\n", encoding="utf-8")
    (root / "tests" / "TEST_EVIDENCE.md").write_text("# Test evidence\n\nContract tests are retained in `solver/tests/test_corrected_computational_cost_b42d.py`; production sample closure is recorded per timing row.\n", encoding="utf-8")
    result = {"status": "CORRECTED_COMPUTATIONAL_COST_REBENCHMARK_COMPLETE", "root": str(root), "sample_count": len(raw), "classification": classification, "causal_ratios": ratios}
    _write_json(root / "execution_result.json", result)
    return result


def finalize_existing(root: Path | str) -> dict[str, Any]:
    """Recover only post-timing artifacts from an already complete raw CSV.

    This function does not create a state, resolve a flux, or call a stepping
    routine.  It is intentionally limited to deterministic statistics,
    figures, report, and provenance artifacts.
    """

    root = Path(root).resolve()
    manifest_path = root / "TIMING_MANIFEST.json"
    raw_path = root / "timing_raw.csv"
    if not manifest_path.is_file() or not raw_path.is_file():
        raise FileNotFoundError("frozen manifest and retained timing_raw.csv are required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with raw_path.open(encoding="utf-8") as stream:
        raw = assert_raw_completion(csv.DictReader(stream))
    closure = verify_certified_method_closure(ROOT)
    summary = summarize_timing_rows(raw); causal = cross_case_summary(summary); ratios = causal_cost_ratios(summary)
    _write_csv(root / "TIMING_STATUS.csv", raw); _write_csv(root / "timing_summary.csv", summary); _write_json(root / "timing_summary.json", summary); _write_csv(root / "causal_cost_summary.csv", causal)
    _write_figures(root, summary, raw, ratios)
    classification, interpretation = _classification(summary, ratios)
    _write_final_report(root, summary, causal, raw, classification, interpretation)
    frozen_driver = manifest["driver"]["sha256"]
    source_hashes = [f"{frozen_driver}  frozen_timing_driver::solver/experiments/corrected_computational_cost_b42d.py"] + [f"{item['actual_sha256']}  {item['path']}" for item in closure["components"].values()] + [f"{_sha256(Path(__file__))}  post_timing_finalizer::solver/experiments/corrected_computational_cost_b42d.py"]
    (root / "source_hashes.sha256").write_text("\n".join(source_hashes) + "\n", encoding="utf-8")
    (root / "tests" / "TEST_EVIDENCE.md").write_text("# Test evidence\n\nContract tests are retained in `solver/tests/test_corrected_computational_cost_b42d.py`; production sample closure is recorded per timing row.\n", encoding="utf-8")
    (root / "provenance" / "POST_TIMING_ARTIFACT_RECOVERY.md").write_text("# Post-timing artifact recovery\n\nAll 56 timing rows were complete before final artifact emission. The original process stopped after report rendering because the final metadata writer referenced an unbound local closure. No timing sample is rerun here: this deterministic recovery reads `timing_raw.csv`, re-verifies the five B4.2A method-closure hashes, and writes only statistics, figures, report, and provenance metadata. The frozen timing-driver SHA256 is retained from `TIMING_MANIFEST.json`; the post-timing finalizer SHA256 is separately listed in `source_hashes.sha256`.\n", encoding="utf-8")
    result = {"status": "CORRECTED_COMPUTATIONAL_COST_REBENCHMARK_COMPLETE", "root": str(root), "sample_count": len(raw), "classification": classification, "causal_ratios": ratios, "post_timing_artifact_recovery": "NO_STEPPING_RERUN"}
    _write_json(root / "execution_result.json", result)
    return result


def execute(output: Path | str | None = None) -> dict[str, Any]:
    """Convenience entry point retaining the mandatory freeze-before-timing order."""

    return execute_frozen(freeze_pre_run(output))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--execute-frozen", action="store_true")
    parser.add_argument("--finalize-existing", action="store_true")
    arguments = parser.parse_args(argv)
    if sum(bool(value) for value in (arguments.freeze_only, arguments.execute_frozen, arguments.finalize_existing)) > 1:
        parser.error("choose at most one execution mode")
    if arguments.freeze_only:
        print(json.dumps({"status": "FROZEN_PRE_RUN", "root": str(freeze_pre_run(arguments.output))}, sort_keys=True))
    elif arguments.execute_frozen:
        if arguments.output is None:
            parser.error("--execute-frozen requires --output")
        print(json.dumps(execute_frozen(arguments.output), sort_keys=True))
    elif arguments.finalize_existing:
        if arguments.output is None:
            parser.error("--finalize-existing requires --output")
        print(json.dumps(finalize_existing(arguments.output), sort_keys=True))
    else:
        print(json.dumps(execute(arguments.output), sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
