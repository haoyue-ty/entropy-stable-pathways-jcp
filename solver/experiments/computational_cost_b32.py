"""Step-22 timing-only benchmark for the eight frozen production methods.

This module deliberately reuses the sealed Case-8 and Cylinder method
resolvers.  It is not a physics-production driver: every sample starts from
the authoritative initial condition, warms up outside the timer, and measures
only the repeated SSP-RK3 stepping loop.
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
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.curvilinear_fv import curvilinear_initial_timestep, curvilinear_rhs
from solver.core.curvilinear_mesh import OGridMesh
from solver.core.euler import IdealGas, pressure, primitive_to_conservative
from solver.core.explicit_ssprk import advance_ssprk3_step
from solver.core.finite_volume import finite_volume_rhs
from solver.core.time_integrator import advance_ssp_rk3_fixed_dt
from solver.experiments import baseline_case8_production as case8_production
from solver.experiments import mach3_cylinder_causal as cylinder_causal
from solver.fluxes import registry as flux_registry
from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig


METHOD_IDS = (
    "original", "proposed", "roe_hh", "hlle", "hllc", "hllemcc",
    "ausm_plus_up", "chandrashekar_ec_ev_llf",
)
DISPLAY_NAMES = {
    "original": "Original",
    "proposed": "Proposed",
    "roe_hh": "Roe-HH",
    "hlle": "HLLE",
    "hllc": "HLLC",
    "hllemcc": "HLLEMCC",
    "ausm_plus_up": "AUSM+-up",
    "chandrashekar_ec_ev_llf": "Chandrashekar KEP-ES(Rus)",
}
WARMUP_STEPS = 30
TIMED_STEPS = 200
REPEAT_COUNT = 5
ORDER_SEED = 20260903
TIMING_SCOPE = "STEPPING_LOOP"


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    case_id: str
    display_name: str
    cells: int
    dt: float
    warmup_steps: int
    timed_steps: int
    setup: Callable[[], tuple[Any, ...]]
    resolve_flux: Callable[[str], Callable[..., np.ndarray]]
    advance: Callable[[np.ndarray, tuple[Any, ...], Callable[..., np.ndarray], int], np.ndarray]


def _case8_setup() -> tuple[Any, ...]:
    setup = case8_production.initial_setup()
    return setup, float(case8_production.CASE8_PROTOCOL.dt)


def _case8_flux(method_id: str) -> Callable[..., np.ndarray]:
    return case8_production.resolve_method(method_id).flux


def _case8_advance(
    state: np.ndarray, context: tuple[Any, ...], flux: Callable[..., np.ndarray], steps: int
) -> np.ndarray:
    setup, dt = context

    def rhs(candidate: np.ndarray) -> np.ndarray:
        return finite_volume_rhs(candidate, setup.mesh, setup.boundaries, flux, setup.gas)

    current = np.array(state, copy=True)
    for step in range(steps):
        current = advance_ssprk3_step(current, rhs, setup.gas, dt, step * dt)
    return current


def _cylinder_setup() -> tuple[Any, ...]:
    protocol = cylinder_causal.frozen_protocol()
    gas = IdealGas()
    mesh = OGridMesh(nr=32, ntheta=128, stretch=float(protocol["mesh"]["stretch"]))
    farfield = np.array([1.0, 3.0 * np.sqrt(gas.gamma), 0.0, 1.0])
    initial_state = np.broadcast_to(primitive_to_conservative(farfield, gas), mesh.shape + (4,)).copy()
    initial_dt = curvilinear_initial_timestep(initial_state, mesh, gas, cfl=0.1)
    full_steps = int(np.ceil(2.0 / initial_dt))
    return gas, mesh, farfield, initial_state, 2.0 / full_steps


def _cylinder_flux(method_id: str) -> Callable[..., np.ndarray]:
    if method_id in {"original", "proposed"}:
        q_aa, q_at = (13.2, 0.0) if method_id == "original" else (3.96, 0.396)
        return cylinder_causal.variant_flux(q_aa, q_at)[0]
    config = AUSMPlusUpConfig(reference_mach=3.0, mode="all_speed_reference_mach") if method_id == "ausm_plus_up" else None
    return flux_registry.get_flux(method_id, config=config)


def _cylinder_advance(
    state: np.ndarray, context: tuple[Any, ...], flux: Callable[..., np.ndarray], steps: int
) -> np.ndarray:
    """Use the production SSP-RK3 stage rule without history retention.

    ``advance_ssprk3_step`` is algebraically and guard-equivalent to the
    frozen `advance_ssp_rk3_fixed_dt` inner loop.  The timing protocol omits
    its diagnostic/history allocation so the measured interval is the solver
    advancement work, not trace storage.
    """

    gas, mesh, farfield, _initial_state, dt = context

    def rhs(candidate: np.ndarray) -> np.ndarray:
        return curvilinear_rhs(candidate, mesh, reflect_slip_state, farfield, flux, gas)

    current = np.array(state, copy=True)
    for step in range(steps):
        current = advance_ssprk3_step(current, rhs, gas, dt, step * dt)
    return current


BENCHMARKS: Mapping[str, BenchmarkSpec] = {
    "case8": BenchmarkSpec(
        "case8", "Case 8 (128 x 32 Cartesian)", 128 * 32,
        float(case8_production.CASE8_PROTOCOL.dt), WARMUP_STEPS, TIMED_STEPS,
        _case8_setup, _case8_flux, _case8_advance,
    ),
    "cylinder": BenchmarkSpec(
        "cylinder", "Mach-3 Cylinder (32 x 128 O-grid)", 32 * 128,
        float(_cylinder_setup()[-1]), WARMUP_STEPS, TIMED_STEPS,
        _cylinder_setup, _cylinder_flux, _cylinder_advance,
    ),
}


def build_timing_order(seed: int = ORDER_SEED) -> dict[str, list[list[str]]]:
    """Return pre-run deterministic, rotation-balanced method orders."""

    rng = np.random.default_rng(seed)
    output: dict[str, list[list[str]]] = {}
    for case_id in BENCHMARKS:
        base = list(rng.permutation(METHOD_IDS))
        output[case_id] = [base[shift:] + base[:shift] for shift in range(REPEAT_COUNT)]
    return output


def summarize_timing_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute required repeat statistics using the median as the main value."""

    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        grouped.setdefault((str(row["benchmark_case"]), str(row["method"])), []).append(
            float(row["us_per_cell_step"])
        )
    medians = {key: float(np.median(values)) for key, values in grouped.items()}
    summary: list[dict[str, Any]] = []
    for (case_id, method), values in sorted(grouped.items()):
        value_array = np.asarray(values, dtype=float)
        original = medians[(case_id, "original")]
        hlle = medians[(case_id, "hlle")]
        median = medians[(case_id, method)]
        std = float(np.std(value_array, ddof=1)) if len(value_array) > 1 else 0.0
        summary.append({
            "benchmark_case": case_id,
            "method": method,
            "display_name": DISPLAY_NAMES.get(method, method),
            "n_repeats": int(len(value_array)),
            "median_us_per_cell_step": median,
            "mean_us_per_cell_step": float(np.mean(value_array)),
            "std_us_per_cell_step": std,
            "cv_percent": 100.0 * std / float(np.mean(value_array)) if float(np.mean(value_array)) else float("nan"),
            "min_us_per_cell_step": float(np.min(value_array)),
            "max_us_per_cell_step": float(np.max(value_array)),
            "relative_to_original": median / original,
            "relative_to_hlle": median / hlle,
            "cells": BENCHMARKS[case_id].cells,
            "timed_steps": TIMED_STEPS,
            "implementation_hash": None,
            "status": "COMPLETED_FINITE",
        })
    return summary


def cross_case_cost_summary(summary: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    ratios = {(str(row["method"]), str(row["benchmark_case"])): float(row["relative_to_original"]) for row in summary}
    result: list[dict[str, Any]] = []
    for method in METHOD_IDS:
        if (method, "case8") not in ratios or (method, "cylinder") not in ratios:
            continue
        result.append({
            "method": method,
            "display_name": DISPLAY_NAMES[method],
            "case8_ratio_to_original": ratios[(method, "case8")],
            "cylinder_ratio_to_original": ratios[(method, "cylinder")],
            "geometric_mean_ratio_to_original": math.sqrt(ratios[(method, "case8")] * ratios[(method, "cylinder")]),
        })
    return result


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


def _powershell_text(command: str) -> str:
    try:
        completed = subprocess.run(
            ["pwsh", "-NoProfile", "-Command", command], check=False, capture_output=True, text=True, timeout=15
        )
        return (completed.stdout or completed.stderr).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return f"UNAVAILABLE: {type(error).__name__}: {error}"


def environment_snapshot() -> dict[str, Any]:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        np.show_config()
    thread_variables = {name: os.environ.get(name) for name in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    )}
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "blas_backend": buffer.getvalue().strip(),
        "logical_cpu_count": os.cpu_count(),
        "cpu": _powershell_text("Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json -Compress"),
        "memory": _powershell_text("Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory | ConvertTo-Json -Compress"),
        "gpu": _powershell_text("Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json -Compress"),
        "power_mode": _powershell_text("powercfg /getactivescheme"),
        "thread_variables": thread_variables,
        "thread_count_policy": "one thread per numerical library variable; process count = 1",
        "process_count": 1,
        "cpu_affinity": "not constrained by this protocol; the observed process affinity is inherited from Windows",
        "compiler_jit_status": "CPython + NumPy vectorized kernels; no user JIT/compiler stage",
    }


def _write_environment(root: Path, snapshot: Mapping[str, Any]) -> None:
    (root / "hardware_snapshot.txt").write_text(
        "\n".join((
            f"CPU: {snapshot['cpu']}", f"GPU: {snapshot['gpu']}", f"RAM: {snapshot['memory']}",
            f"OS: {snapshot['os']}", f"Power mode: {snapshot['power_mode']}",
            f"CPU affinity: {snapshot['cpu_affinity']}",
        )) + "\n", encoding="utf-8")
    (root / "software_environment.txt").write_text(
        "\n".join((
            f"Python: {snapshot['python']}", f"Python executable: {snapshot['python_executable']}",
            f"NumPy: {snapshot['numpy']}", f"Matplotlib: {snapshot['matplotlib']}",
            f"Thread settings: {json.dumps(snapshot['thread_variables'], sort_keys=True)}",
            f"Process count: {snapshot['process_count']}", f"Compiler/JIT: {snapshot['compiler_jit_status']}",
            "BLAS backend:", str(snapshot["blas_backend"]),
        )) + "\n", encoding="utf-8")


def verify_frozen_implementation_hashes(workspace: Path) -> dict[str, Any]:
    """Fail closed unless every used frozen implementation matches B3.1."""

    grid_manifest = json.loads((workspace / "selected_grid_refinement_v2" / "MASTER_GRID_MANIFEST.json").read_text(encoding="utf-8"))
    expected_by_case = {
        "case8": grid_manifest["cases"]["case8"]["authoritative_m"]["authoritative_source_hashes"],
        "cylinder": grid_manifest["cases"]["cylinder"]["authoritative_m"]["authoritative_source_hashes"],
    }
    cylinder_b24_hashes = json.loads(
        (workspace / "baseline_production_cylinder_v1" / "production_manifest.json").read_text(encoding="utf-8")
    )["source_hashes"]
    baseline_hashes = json.loads((workspace / "baseline_implementation_v1" / "FILE_HASHES.json").read_text(encoding="utf-8"))["files"]
    required = {
        "case8": (
            "solver/cases/flagship_cross_modal_case8.py", "solver/core/boundary.py", "solver/core/euler.py",
            "solver/core/explicit_ssprk.py", "solver/core/finite_volume.py", "solver/experiments/baseline_case8_production.py",
            "solver/experiments/unbounded_variants.py", "solver/fluxes/unbounded_cross_mode.py", "solver/fluxes/registry.py",
            "solver/fluxes/roe.py", "solver/fluxes/hlle.py", "solver/fluxes/hllc.py", "solver/fluxes/hllemcc.py",
            "solver/fluxes/ausm_plus_up.py", "solver/fluxes/chandrashekar_es.py",
        ),
        "cylinder": (
            "solver/experiments/mach3_cylinder_causal.py",
            "solver/cases/sos_mach3_cylinder.py", "solver/core/curvilinear_fv.py", "solver/core/curvilinear_mesh.py",
            "solver/core/time_integrator.py",
            "solver/fluxes/proposed_cross_mode.py", "solver/fluxes/registry.py", "solver/fluxes/roe.py",
            "solver/fluxes/hlle.py", "solver/fluxes/hllc.py", "solver/fluxes/hllemcc.py", "solver/fluxes/ausm_plus_up.py",
            "solver/fluxes/chandrashekar_es.py",
        ),
    }
    records: list[dict[str, Any]] = []
    for case_id, paths in required.items():
        for relative in paths:
            source = workspace / relative
            actual = _sha256(source)
            b3_expected = expected_by_case[case_id].get(relative)
            b24_expected = cylinder_b24_hashes.get(relative) if case_id == "cylinder" else None
            expected = b3_expected if b3_expected is not None else b24_expected
            b21_expected = baseline_hashes.get(relative)
            verified = actual == expected and (b21_expected is None or actual == b21_expected)
            records.append({
                "benchmark_case": case_id, "path": relative, "actual_sha256": actual,
                "b3_1_expected_sha256": b3_expected, "b2_4_expected_sha256": b24_expected,
                "b2_1_expected_sha256": b21_expected, "verified": verified,
            })
    all_verified = all(record["verified"] for record in records)
    return {"all_verified": all_verified, "records": records}


def _verify_cylinder_step_equivalence() -> None:
    """Confirm the history-free timing step has the frozen Cylinder update."""

    gas, mesh, farfield, initial_state, dt = _cylinder_setup()
    flux = _cylinder_flux("hlle")
    expected, _ = advance_ssp_rk3_fixed_dt(
        initial_state, dt, dt,
        lambda state: curvilinear_rhs(state, mesh, reflect_slip_state, farfield, flux, gas), gas,
    )
    actual = _cylinder_advance(initial_state, (gas, mesh, farfield, initial_state, dt), flux, 1)
    scale = max(1.0, float(np.max(np.abs(expected))))
    tolerance = 16.0 * np.finfo(float).eps * scale
    if actual.shape != expected.shape or not np.all(np.isfinite(actual)) or not np.allclose(actual, expected, rtol=0.0, atol=tolerance):
        raise RuntimeError("history-free Cylinder timing step differs from the frozen SSP-RK3 driver")


def _initial_state(spec: BenchmarkSpec, context: tuple[Any, ...]) -> np.ndarray:
    if spec.case_id == "case8":
        return np.array(context[0].state, copy=True)
    return np.array(context[3], copy=True)


def run_timing_sample(spec: BenchmarkSpec, method: str, repeat: int, order_index: int) -> dict[str, Any]:
    """Run one fresh warm-up plus a single measured stepping interval."""

    context = spec.setup()
    state = _initial_state(spec, context)
    flux = spec.resolve_flux(method)
    warm_state = spec.advance(state, context, flux, spec.warmup_steps)
    started = perf_counter()
    final_state = spec.advance(warm_state, context, flux, spec.timed_steps)
    elapsed = perf_counter() - started
    gas = context[0].gas if spec.case_id == "case8" else context[0]
    finite = bool(np.all(np.isfinite(final_state)))
    rho_min = float(np.min(final_state[..., 0]))
    p_min = float(np.min(pressure(final_state, gas))) if finite and rho_min > 0.0 else float("nan")
    if not finite or rho_min <= 0.0 or not math.isfinite(p_min) or p_min <= 0.0:
        raise RuntimeError(f"{spec.case_id}/{method}/repeat-{repeat} became nonphysical in its timed window")
    return {
        "benchmark_case": spec.case_id, "method": method, "display_name": DISPLAY_NAMES[method],
        "repeat": repeat, "order_index": order_index, "cells": spec.cells,
        "warmup_steps": spec.warmup_steps, "timed_steps": spec.timed_steps, "dt": spec.dt,
        "wall_time_seconds": elapsed, "us_per_cell_step": 1.0e6 * elapsed / (spec.cells * spec.timed_steps),
        "finite": finite, "rho_min": rho_min, "p_min": p_min,
        "accepted_steps": spec.timed_steps, "rejected_steps": 0, "notes": "no retries; diagnostics and I/O excluded from timed interval",
    }


def _manifest(root: Path, snapshot: Mapping[str, Any], hashes: Mapping[str, Any], order: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "b3.2_computational_cost_timing_v1",
        "phase": "B3.2 — Computational Cost Benchmark",
        "frozen_before_timing": True,
        "timing_scope": TIMING_SCOPE,
        "scope_detail": "finite-volume residual/flux evaluation plus SSP-RK3 stage update and stage guards; excludes startup, setup, diagnostics, plotting, file I/O, hashing, post-processing, archive copying, and final reporting",
        "methods": [{"method_id": method, "display_name": DISPLAY_NAMES[method]} for method in METHOD_IDS],
        "original": {"q_aa": 13.2, "q_at": 0.0},
        "proposed": {"q_aa": 3.96, "q_at": 0.396},
        "benchmarks": {case_id: {
            "display_name": spec.display_name, "cells": spec.cells, "grid": "128 x 32 Cartesian" if case_id == "case8" else "32 x 128 radial/angular O-grid, stretch 3.0",
            "dt": spec.dt, "warmup_steps": spec.warmup_steps, "timed_steps": spec.timed_steps,
            "time_integrator": "SSP-RK3 with physical-state stage guards", "initial_state": "authoritative frozen initial condition",
        } for case_id, spec in BENCHMARKS.items()},
        "repeat_count": REPEAT_COUNT, "timing_order_seed": ORDER_SEED, "timing_order_file": "timing_order.json",
        "environment": snapshot, "implementation_hash_validation": hashes,
        "driver": {"path": "solver/experiments/computational_cost_b32.py", "sha256": _sha256(Path(__file__))},
        "output_root": str(root),
        "prohibitions": ["no physics final-time production", "no grid refinement", "no additional methods", "no baseline implementation", "no q_aa/q_at retuning", "no method-specific thread count", "no diagnostic changes that alter numerical state", "no retry inside timed sample"],
    }


def _write_manifest_markdown(root: Path, manifest: Mapping[str, Any]) -> None:
    lines = ["# B3.2 timing manifest", "", "This contract was written before every timing sample.", "", "## Frozen protocol", "", f"- Scope: `{manifest['timing_scope']}`", f"- Repeat count: {manifest['repeat_count']}", f"- Order seed: {manifest['timing_order_seed']}", f"- Methods: {', '.join(METHOD_IDS)}", "", "| Benchmark | Cells | Warm-up | Timed steps | dt |", "|---|---:|---:|---:|---:|"]
    for case_id, value in manifest["benchmarks"].items():
        lines.append(f"| {case_id} | {value['cells']} | {value['warmup_steps']} | {value['timed_steps']} | {value['dt']:.12g} |")
    lines.extend(("", "## Hash gate", "", f"- Frozen implementation hashes verified: `{manifest['implementation_hash_validation']['all_verified']}`", "- Thread policy: one thread for OpenMP, MKL, OpenBLAS, and NumExpr; one process.", "- CPU affinity: recorded but not constrained.", ""))
    (root / "timing_manifest.md").write_text("\n".join(lines), encoding="utf-8")


def _implementation_hash(method: str, hashes: Mapping[str, Any]) -> str:
    matching = [record["actual_sha256"] for record in hashes["records"] if record["path"].endswith({
        "original": "unbounded_cross_mode.py", "proposed": "proposed_cross_mode.py", "roe_hh": "roe.py", "hlle": "hlle.py", "hllc": "hllc.py", "hllemcc": "hllemcc.py", "ausm_plus_up": "ausm_plus_up.py", "chandrashekar_ec_ev_llf": "chandrashekar_es.py",
    }[method])]
    return ";".join(sorted(set(matching)))


def _historical_runtime_sanity(workspace: Path, root: Path, summary: Iterable[Mapping[str, Any]]) -> None:
    new_by_method = {str(row["method"]): row for row in summary if row["benchmark_case"] == "case8"}
    historical_rows = []
    for method in METHOD_IDS:
        path = workspace / "baseline_production_case8_v2" / "raw" / method / "case_row.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        loop_seconds = float(data["numerical_loop_seconds"])
        historical_rows.append({
            "method": method, "historical_numerical_loop_seconds": loop_seconds,
            "historical_us_per_cell_step": 1.0e6 * loop_seconds / (128 * 32 * int(data["accepted_steps"])),
            "new_median_us_per_cell_step": new_by_method[method]["median_us_per_cell_step"],
        })
    original_old = next(row["historical_us_per_cell_step"] for row in historical_rows if row["method"] == "original")
    original_new = float(new_by_method["original"]["median_us_per_cell_step"])
    lines = ["# Historical runtime sanity check", "", "Historical B2.3 wall-clock metadata are reference-only, not an authoritative benchmark.  The B3.2 timing protocol excludes its diagnostic/artifact overhead and uses short fixed windows.", "", "| Method | Historical us/(cell step) | New median us/(cell step) | Historical / Original | New / Original |", "|---|---:|---:|---:|---:|"]
    for row in historical_rows:
        method = row["method"]
        lines.append(f"| {DISPLAY_NAMES[method]} | {row['historical_us_per_cell_step']:.6g} | {row['new_median_us_per_cell_step']:.6g} | {row['historical_us_per_cell_step'] / original_old:.6g} | {new_by_method[method]['relative_to_original']:.6g} |")
    lines.extend(("", "The comparison is a scale/order-of-magnitude sanity check only.  Differences can arise from full-duration evolution, diagnostics, checkpointing, filesystem activity, process state, and machine load.  B3.2 remains the authoritative cost record.", ""))
    (root / "historical_runtime_sanity.md").write_text("\n".join(lines), encoding="utf-8")


def _write_figures(root: Path, summary: list[dict[str, Any]], raw_rows: list[dict[str, Any]]) -> None:
    figures = root / "figures"
    source = root / "source_data"
    _write_csv(source / "FIG_COST_01_us_per_cell_step.csv", summary)
    _write_csv(source / "FIG_COST_02_relative_to_original.csv", summary)
    _write_csv(source / "FIG_COST_03_repeat_distribution.csv", raw_rows)
    methods = list(METHOD_IDS)
    labels = [DISPLAY_NAMES[method] for method in methods]
    x = np.arange(len(methods))
    by_case = {case_id: {row["method"]: row for row in summary if row["benchmark_case"] == case_id} for case_id in BENCHMARKS}

    figure, axis = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    width = 0.38
    for shift, case_id in ((-width / 2, "case8"), (width / 2, "cylinder")):
        values = [by_case[case_id][method]["median_us_per_cell_step"] for method in methods]
        errors = [by_case[case_id][method]["std_us_per_cell_step"] for method in methods]
        axis.bar(x + shift, values, width, yerr=errors, capsize=3, label=BENCHMARKS[case_id].display_name)
    axis.set(xticks=x, xticklabels=labels, ylabel="median us / (cell step)", title="FIG_COST_01 — Core numerical advancement cost")
    axis.tick_params(axis="x", rotation=24)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    for extension in ("png", "svg"):
        figure.savefig(figures / f"FIG_COST_01_us_per_cell_step.{extension}", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    for shift, case_id in ((-width / 2, "case8"), (width / 2, "cylinder")):
        values = [by_case[case_id][method]["relative_to_original"] for method in methods]
        axis.bar(x + shift, values, width, label=BENCHMARKS[case_id].display_name)
    axis.axhline(1.0, color="black", linewidth=1, linestyle="--", label="Original reference")
    axis.set(xticks=x, xticklabels=labels, ylabel="median time / Original median time", title="FIG_COST_02 — Relative core cost")
    axis.tick_params(axis="x", rotation=24)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    for extension in ("png", "svg"):
        figure.savefig(figures / f"FIG_COST_02_relative_to_original.{extension}", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for axis, case_id in zip(axes, BENCHMARKS):
        values = [[float(row["us_per_cell_step"]) for row in raw_rows if row["benchmark_case"] == case_id and row["method"] == method] for method in methods]
        axis.boxplot(values, tick_labels=labels, showmeans=True)
        axis.set(ylabel="us / (cell step)", title=f"FIG_COST_03 — {BENCHMARKS[case_id].display_name}")
        axis.tick_params(axis="x", rotation=35)
        axis.grid(axis="y", alpha=0.25)
    for extension in ("png", "svg"):
        figure.savefig(figures / f"FIG_COST_03_repeat_distribution.{extension}", dpi=180)
    plt.close(figure)


def execute(root: Path | str) -> dict[str, Any]:
    """Execute the complete pre-frozen B3.2 benchmark once into a new folder."""

    root = Path(root).resolve()
    workspace = Path(__file__).resolve().parents[2]
    if not root.is_dir():
        raise FileNotFoundError(f"output directory must be created before timing: {root}")
    if any(root.iterdir()):
        allowed = {"B3_1_HANDOFF.md", "figures", "source_data", "provenance"}
        if {path.name for path in root.iterdir()} - allowed:
            raise FileExistsError(f"timing output directory is not fresh: {root}")
    (root / "figures").mkdir(exist_ok=True)
    (root / "source_data").mkdir(exist_ok=True)
    (root / "provenance").mkdir(exist_ok=True)
    if not (root / "B3_1_HANDOFF.md").is_file():
        raise FileNotFoundError("B3_1_HANDOFF.md must exist before timing")
    hashes = verify_frozen_implementation_hashes(workspace)
    if not hashes["all_verified"]:
        raise RuntimeError("frozen B2.1/B3.1 implementation hash verification failed; timing is invalid")
    _verify_cylinder_step_equivalence()
    snapshot = environment_snapshot()
    expected_thread_variables = {name: "1" for name in snapshot["thread_variables"]}
    if snapshot["thread_variables"] != expected_thread_variables:
        raise RuntimeError(f"thread environment must be frozen to one thread: {snapshot['thread_variables']}")
    order = build_timing_order()
    manifest = _manifest(root, snapshot, hashes, order)
    _write_json(root / "timing_manifest.json", manifest)
    _write_manifest_markdown(root, manifest)
    _write_json(root / "timing_order.json", {"seed": ORDER_SEED, "orders": order})
    _write_environment(root, snapshot)
    _write_json(root / "provenance" / "implementation_hash_verification.json", hashes)

    raw_rows: list[dict[str, Any]] = []
    for case_id, repeat_orders in order.items():
        spec = BENCHMARKS[case_id]
        for repeat, method_order in enumerate(repeat_orders, start=1):
            for order_index, method in enumerate(method_order, start=1):
                raw_rows.append(run_timing_sample(spec, method, repeat, order_index))
    _write_csv(root / "timing_raw.csv", raw_rows)
    summary = summarize_timing_rows(raw_rows)
    for row in summary:
        row["implementation_hash"] = _implementation_hash(str(row["method"]), hashes)
    _write_csv(root / "timing_summary.csv", summary)
    _write_json(root / "timing_summary.json", summary)
    cross_case = cross_case_cost_summary(summary)
    _write_csv(root / "cross_case_cost_summary.csv", cross_case)
    _historical_runtime_sanity(workspace, root, summary)
    _write_figures(root, summary, raw_rows)
    source_hash_lines = [f"{_sha256(Path(__file__))}  solver/experiments/computational_cost_b32.py"]
    source_hash_lines.extend(f"{record['actual_sha256']}  {record['benchmark_case']}::{record['path']}" for record in hashes["records"])
    (root / "source_hashes.sha256").write_text("\n".join(source_hash_lines) + "\n", encoding="utf-8")
    result = {"status": "TIMING_DATA_COMPLETE_PENDING_INTERPRETATION", "raw_rows": len(raw_rows), "summary": summary, "cross_case": cross_case}
    _write_json(root / "execution_result.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the frozen B3.2 computational-cost benchmark")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = execute(args.output)
    print(json.dumps({"status": result["status"], "raw_rows": result["raw_rows"]}, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
