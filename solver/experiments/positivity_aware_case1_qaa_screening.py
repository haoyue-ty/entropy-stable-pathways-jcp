"""Positivity-aware SSP-RK3 Case 1 normal-shock q_aa screening.

``SETTLED`` is the prescribed checkpoint-profile result, not a claim that the
discrete residual is an exact root.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
    sound_speed,
)
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.positivity_ssprk import backtrack_ssprk3_step
from solver.diagnostics.steady_normal_shock import (
    dimensionless_shock_metrics,
    entropy_psd_margins,
    normal_shock_reference_scales,
)
from solver.experiments.fast_case1_qaa_screening import profile_settlement_qualifies
from solver.experiments.unbounded_variants import make_unbounded_method


NX = 200
Q_AT = 0.0
NOMINAL_CFL = 0.05
BACKTRACK_FACTOR = 0.5
ACCEPTED_STEP_GROWTH = 1.25
REJECTION_LIMIT = 20
CHECKPOINT_INTERVAL = 100
R_AA_VALUES = (1.0, 0.6, 0.3, 0.1, 0.0)
RESULT_ROOT = Path("results/normal_shock/fast_physics_ssprk3_positivity_aware")


def _reset_pre_run_outputs(root: Path) -> None:
    """Remove only screening artifacts owned by this experiment before rerun."""

    for path in (
        root / "screening",
        root / "plots",
        root / "case1_positivity_aware_screening.csv",
        root / "case1_positivity_aware_screening.md",
        root / "case1_positivity_aware_summary.md",
        root / "reference_gate.json",
    ):
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _slug(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def _case_directory(output_directory: Path, mach: float, q_aa: float) -> Path:
    directory = Path(output_directory) / f"mach_{_slug(mach)}_qaa_{_slug(q_aa)}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _state_audit(state: np.ndarray, gas: IdealGas) -> tuple[bool, float, float]:
    candidate = np.asarray(state, dtype=float)
    finite = bool(np.all(np.isfinite(candidate)))
    rho_min = float(np.min(candidate[..., 0])) if candidate.size else float("nan")
    p_min = float("nan")
    if finite and np.isfinite(rho_min) and rho_min > 0.0:
        try:
            p_min = float(np.min(pressure(candidate, gas)))
        except (ValueError, FloatingPointError):
            pass
    return finite, rho_min, p_min


def _entropy_audit(state: np.ndarray, gas: IdealGas, method: Any) -> dict[str, object]:
    left = state[0, :-1]
    right = state[0, 1:]
    dissipation, diagnostics = method.dissipation(left, right, np.array([1.0, 0.0]), gas)
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    production = 0.5 * np.einsum("...i,...ij,...j->...", entropy_jump, dissipation, entropy_jump)
    entropy_scale = 0.5 * np.sum(entropy_jump * entropy_jump, axis=-1) * np.linalg.norm(dissipation, ord=2, axis=(-2, -1))
    audit = entropy_psd_margins(
        entropy_production=production,
        entropy_scale=entropy_scale,
        psd_eigenvalue=np.asarray(diagnostics["acoustic_min_eigenvalue"]),
        psd_norm=np.asarray(diagnostics["acoustic_norm"]),
        interface_indices=np.arange(left.shape[0]),
    )
    return {
        "entropy_production": float(np.sum(production)),
        "minimum_scaled_entropy_margin": audit.minimum_scaled_entropy_margin,
        "minimum_scaled_psd_margin": audit.minimum_scaled_psd_margin,
        "entropy_psd_passed": audit.passed,
    }


def _checkpoint(
    state: np.ndarray,
    *,
    x: np.ndarray,
    upstream: np.ndarray,
    downstream: np.ndarray,
    dx: float,
    gas: IdealGas,
    method: Any,
    rhs: Callable[[np.ndarray], np.ndarray],
    scales: Any,
    steps: int,
    pseudo_time: float,
) -> dict[str, object]:
    finite, rho_min, p_min = _state_audit(state, gas)
    checkpoint: dict[str, object] = {
        "steps": int(steps), "pseudo_time": float(pseudo_time), "finite": finite,
        "rho_min": rho_min, "p_min": p_min, "r_abs": float("nan"),
        "scaled_state_rms_change": None,
    }
    if finite and rho_min > 0.0 and p_min > 0.0:
        primitive = conservative_to_primitive(state, gas)[0]
        try:
            checkpoint.update(dimensionless_shock_metrics(
                x, primitive[:, 0], primitive[:, 3], upstream=upstream,
                downstream=downstream, dx=dx,
            ))
        except ValueError:
            checkpoint["diagnostics_available"] = False
        else:
            checkpoint["diagnostics_available"] = True
        residual = rhs(state)
        checkpoint["r_abs"] = float(np.linalg.norm((scales.dimensionless_factor * residual) / scales.state_scale) / np.sqrt(4 * NX))
        checkpoint.update(_entropy_audit(state, gas, method))
    return checkpoint


def _write_checkpoint_record(case_directory: Path, checkpoint: dict[str, object]) -> None:
    with (case_directory / "checkpoints.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_json_safe(checkpoint), allow_nan=False) + "\n")


def _write_profile(
    case_directory: Path, x: np.ndarray, state: np.ndarray, gas: IdealGas,
    upstream: np.ndarray, downstream: np.ndarray,
) -> None:
    finite, rho_min, p_min = _state_audit(state, gas)
    if not (finite and rho_min > 0.0 and p_min > 0.0):
        return
    primitive = conservative_to_primitive(state, gas)[0]
    normalized_density = (primitive[:, 0] - upstream[0]) / (downstream[0] - upstream[0])
    normalized_pressure = (primitive[:, 3] - upstream[3]) / (downstream[3] - upstream[3])
    with (case_directory / "final_profile.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("x", "density", "pressure", "normalized_density", "normalized_pressure"))
        writer.writeheader()
        for values in zip(x, primitive[:, 0], primitive[:, 3], normalized_density, normalized_pressure):
            writer.writerow(dict(zip(writer.fieldnames, values)))


def _write_cfl_history(case_directory: Path, rows: list[dict[str, object]]) -> None:
    fields = ("accepted_step", "dt_cap", "dt_tried", "accepted_dt", "effective_cfl", "rejections_before_acceptance")
    with (case_directory / "cfl_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_json_safe(rows))


def _write_state_artifact(path: Path, state: np.ndarray, x: np.ndarray) -> None:
    np.savez(path, state=np.asarray(state), x=np.asarray(x))


def run_case(
    mach: float,
    q_aa: float,
    output_directory: Path,
    *,
    max_steps: int = 100000,
    checkpoint_interval: int = CHECKPOINT_INTERVAL,
    rhs_override: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, object]:
    """Run one frozen-q_at Case 1 instance with common positivity control."""

    if max_steps < 0 or checkpoint_interval <= 0:
        raise ValueError("max_steps must be non-negative and checkpoint_interval must be positive")
    gas = IdealGas()
    mesh = CartesianMesh(nx=NX, ny=1)
    upstream, downstream = normal_shock_states(mach, gas)
    x = mesh.xlim[0] + (np.arange(NX) + 0.5) * mesh.dx
    primitive = np.where((x < 0.5)[:, None], upstream, downstream)[None, ...]
    state = primitive_to_conservative(primitive, gas)
    initial_state = state.copy()
    boundaries = BoundarySet(
        Boundary("inflow", upstream), Boundary("inflow", downstream),
        Boundary("periodic"), Boundary("periodic"),
    )
    method = make_unbounded_method(f"case1_m{mach:g}_qaa{q_aa:g}", q_aa=q_aa, q_at=Q_AT)

    def physical_rhs(candidate: np.ndarray) -> np.ndarray:
        flux = lambda left, right, normal, local_gas: method.flux_with_diagnostics(left, right, normal, local_gas)[0]
        return finite_volume_rhs(candidate, mesh, boundaries, flux, gas)

    rhs = physical_rhs if rhs_override is None else rhs_override
    scales = normal_shock_reference_scales(
        upstream, downstream, nx=NX, x_min=mesh.xlim[0], x_max=mesh.xlim[1], gas=gas,
    )
    case_directory = _case_directory(Path(output_directory), mach, q_aa)
    (case_directory / "checkpoints.jsonl").write_text("", encoding="utf-8")
    _write_state_artifact(case_directory / "initial_state.npz", initial_state, x)

    checkpoints: list[dict[str, object]] = []
    checkpoint_states: list[np.ndarray] = []
    cfl_history: list[dict[str, object]] = []
    pseudo_time = 0.0
    steps = 0
    status = "NOT_SETTLED"
    qualifying_streak = 0
    provisional_next_dt: float | None = None
    rejected_trials = 0
    effective_cfl_values: list[float] = []

    initial_checkpoint = _checkpoint(
        state, x=x, upstream=upstream, downstream=downstream, dx=mesh.dx, gas=gas,
        method=method, rhs=rhs, scales=scales, steps=steps, pseudo_time=pseudo_time,
    )
    checkpoints.append(initial_checkpoint)
    checkpoint_states.append(state.copy())
    _write_checkpoint_record(case_directory, initial_checkpoint)

    while steps < max_steps:
        current_primitive = conservative_to_primitive(state, gas)
        lambda_max = float(np.max(np.abs(current_primitive[..., 1]) + sound_speed(state, gas)))
        dt_cap = NOMINAL_CFL * mesh.dx / lambda_max
        dt_try = dt_cap if provisional_next_dt is None else min(dt_cap, provisional_next_dt)
        result = backtrack_ssprk3_step(state, rhs, gas, dt_cap, initial_dt_try=dt_try)
        rejected_trials += result.rejected_trials
        if not result.accepted:
            status = result.status
            break
        assert result.state is not None and result.accepted_dt is not None
        assert result.provisional_next_dt is not None
        state = result.state
        steps += 1
        pseudo_time += result.accepted_dt
        provisional_next_dt = result.provisional_next_dt
        effective_cfl = result.accepted_dt * lambda_max / mesh.dx
        effective_cfl_values.append(effective_cfl)
        if steps <= 20 or steps % 100 == 0:
            cfl_history.append({
                "accepted_step": steps, "dt_cap": dt_cap, "dt_tried": dt_try,
                "accepted_dt": result.accepted_dt, "effective_cfl": effective_cfl,
                "rejections_before_acceptance": result.rejected_trials,
            })
        if steps % checkpoint_interval != 0:
            continue
        checkpoint = _checkpoint(
            state, x=x, upstream=upstream, downstream=downstream, dx=mesh.dx, gas=gas,
            method=method, rhs=rhs, scales=scales, steps=steps, pseudo_time=pseudo_time,
        )
        if len(checkpoints) >= 10:
            old_checkpoint = checkpoints[-10]
            old_state = checkpoint_states[-10]
            qualifies = steps >= 2000 and profile_settlement_qualifies(
                checkpoint, old_checkpoint, state, old_state, dx=mesh.dx, state_scale=scales.state_scale,
            )
            qualifying_streak = qualifying_streak + 1 if qualifies else 0
        checkpoints.append(checkpoint)
        checkpoint_states.append(state.copy())
        _write_checkpoint_record(case_directory, checkpoint)
        if qualifying_streak >= 3:
            status = "SETTLED"
            break

    final_checkpoint = _checkpoint(
        state, x=x, upstream=upstream, downstream=downstream, dx=mesh.dx, gas=gas,
        method=method, rhs=rhs, scales=scales, steps=steps, pseudo_time=pseudo_time,
    )
    if not checkpoints or int(checkpoints[-1]["steps"]) != steps:
        _write_checkpoint_record(case_directory, final_checkpoint)
    _write_cfl_history(case_directory, cfl_history)
    _write_profile(case_directory, x, state, gas, upstream, downstream)
    _write_state_artifact(case_directory / "final_state.npz", state, x)
    cfl_min = min(effective_cfl_values, default=float("nan"))
    cfl_mean = float(np.mean(effective_cfl_values)) if effective_cfl_values else float("nan")
    cfl_max = max(effective_cfl_values, default=float("nan"))
    row: dict[str, object] = {
        "mach": float(mach), "q_aa": float(q_aa), "q_at": Q_AT, "nominal_cfl": NOMINAL_CFL,
        "nx": NX, "profile_status": status, "settled": status == "SETTLED", "steps": steps,
        "accepted_steps": steps, "rejected_trials": rejected_trials, "minimum_effective_cfl": cfl_min,
        "mean_effective_cfl": cfl_mean, "maximum_effective_cfl": cfl_max,
        "pseudo_time": pseudo_time, "case_directory": str(case_directory), **final_checkpoint,
    }
    with (case_directory / "case_row.json").open("w", encoding="utf-8") as stream:
        json.dump(_json_safe(row), stream, indent=2, allow_nan=False)
    return row


def _screening_rows(root: Path) -> list[dict[str, object]]:
    return [
        run_case(mach, 13.2 * ratio, root / "screening")
        for mach in (3.0, 10.0)
        for ratio in R_AA_VALUES
    ]


def _row_for_table(row: dict[str, object], references: dict[float, float]) -> dict[str, object]:
    width = float(row.get("shock_width_cells", float("nan")))
    reference = references[float(row["mach"])]
    width_ratio = width / reference if np.isfinite(width) and np.isfinite(reference) and reference != 0.0 else float("nan")
    return {
        "Mach": row["mach"], "r_aa": float(row["q_aa"]) / 13.2, "q_aa": row["q_aa"],
        "settled": row["settled"], "W10-90": width, "W/Wref": width_ratio,
        "reduction": 1.0 - width_ratio, "TV_p": row.get("pressure_tv"),
        "TV_rho": row.get("density_tv"), "O_p+": row.get("pressure_overshoot"),
        "O_p-": row.get("pressure_undershoot"), "rho_min": row.get("rho_min"),
        "p_min": row.get("p_min"), "final_r_abs": row.get("r_abs"), "steps": row["steps"],
        "accepted_steps": row["accepted_steps"], "rejected_trials": row["rejected_trials"],
        "minimum_effective_cfl": row["minimum_effective_cfl"],
        "mean_effective_cfl": row["mean_effective_cfl"],
        "maximum_effective_cfl": row["maximum_effective_cfl"],
        "profile_status": row["profile_status"], "pseudo_time": row["pseudo_time"],
        "entropy_production": row.get("entropy_production"),
        "minimum_scaled_entropy_margin": row.get("minimum_scaled_entropy_margin"),
        "minimum_scaled_psd_margin": row.get("minimum_scaled_psd_margin"),
        "entropy_psd_passed": row.get("entropy_psd_passed"),
    }


def _write_tables(root: Path, rows: list[dict[str, object]], references: list[dict[str, object]]) -> list[dict[str, object]]:
    reference_widths = {float(row["mach"]): float(row["shock_width_cells"]) for row in references}
    table_rows = [_row_for_table(row, reference_widths) for row in rows]
    fields = list(table_rows[0])
    with (root / "case1_positivity_aware_screening.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_json_safe(table_rows))

    def rendered(value: object) -> str:
        return "" if value is None else (f"{value:.8g}" if isinstance(value, float) else str(value))

    lines = ["# Case 1 positivity-aware screening", "", "| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    lines.extend("| " + " | ".join(rendered(row[field]) for field in fields) + " |" for row in table_rows)
    (root / "case1_positivity_aware_screening.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table_rows


def _write_summary(root: Path, table_rows: list[dict[str, object]]) -> None:
    lines = [
        "# Case 1 positivity-aware screening", "",
        "Frozen normal-shock Case 1 used nx=200, q_at=0, and a common positivity-aware SSP-RK3 controller.",
        "Controller: nominal CFL=0.05, rejected-trial factor=0.5, accepted-step growth=1.25, rejection limit=20.",
        "`SETTLED` records the checkpoint-profile criterion only; it is not formal root convergence.", "",
        "## Cases", "",
    ]
    lines.extend(
        f"M{row['Mach']:g}, r={row['r_aa']:g}: status={row['profile_status']}, W/Wref={row['W/Wref']}, TV_p={row['TV_p']}, O_p+={row['O_p+']}, O_p-={row['O_p-']}, accepted={row['accepted_steps']}, rejected={row['rejected_trials']}."
        for row in table_rows
    )
    (root / "case1_positivity_aware_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_manifest(root: Path, references: list[dict[str, object]], rows: list[dict[str, object]], *, gate_passed: bool) -> None:
    manifest = {
        "case": "one-dimensional stationary ideal-gas normal shock", "nx": NX, "q_at": Q_AT,
        "ratios": list(R_AA_VALUES), "max_steps": 100000, "checkpoint_interval": CHECKPOINT_INTERVAL,
        "controller": {"nominal_cfl": NOMINAL_CFL, "backtrack_factor": BACKTRACK_FACTOR, "accepted_step_growth": ACCEPTED_STEP_GROWTH, "rejection_limit": REJECTION_LIMIT},
        "profile_settlement_is_not_exact_root_convergence": True, "reference_gate_passed": gate_passed,
        "references": references, "screening_cases": rows,
    }
    with (root / "case1_positivity_aware_manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(_json_safe(manifest), stream, indent=2, allow_nan=False)


def _write_plots(root: Path, rows: list[dict[str, object]], table_rows: list[dict[str, object]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_directory = root / "plots"
    plot_directory.mkdir(parents=True, exist_ok=True)
    by_mach = {mach: [row for row in table_rows if row["Mach"] == mach] for mach in (3.0, 10.0)}
    figure, axis = plt.subplots()
    for mach, subset in by_mach.items():
        axis.plot([row["r_aa"] for row in subset], [row["W/Wref"] for row in subset], marker="o", label=f"M{mach:g}")
    axis.set(xlabel="r_aa", ylabel="W10-90/W_reference")
    axis.legend(); figure.tight_layout(); figure.savefig(plot_directory / "width_ratio_vs_raa.png", dpi=180); plt.close(figure)
    for mach in (3.0, 10.0):
        figure, axes = plt.subplots(2, 1, sharex=True, constrained_layout=True)
        for row in rows:
            if row["mach"] != mach:
                continue
            path = Path(str(row["case_directory"])) / "final_profile.csv"
            if path.exists():
                data = np.genfromtxt(path, delimiter=",", names=True)
                label = f"r={float(row['q_aa']) / 13.2:g}"
                axes[0].plot(data["x"], data["normalized_density"], label=label)
                axes[1].plot(data["x"], data["normalized_pressure"], label=label)
        axes[0].set_ylabel("normalized density"); axes[1].set(xlabel="x", ylabel="normalized pressure")
        axes[0].legend(); axes[1].legend(); figure.savefig(plot_directory / f"mach{mach:g}_normalized_profiles.png", dpi=180); plt.close(figure)
    figure, axis = plt.subplots()
    for mach, subset in by_mach.items():
        axis.plot([row["r_aa"] for row in subset], [row["TV_p"] for row in subset], marker="o", label=f"M{mach:g} pressure")
        axis.plot([row["r_aa"] for row in subset], [row["TV_rho"] for row in subset], marker="x", label=f"M{mach:g} density")
    axis.set(xlabel="r_aa", ylabel="normalized TV"); axis.legend(); figure.tight_layout(); figure.savefig(plot_directory / "tv_vs_raa.png", dpi=180); plt.close(figure)
    figure, axis = plt.subplots()
    for mach, subset in by_mach.items():
        axis.plot([row["r_aa"] for row in subset], [row["O_p+"] for row in subset], marker="o", label=f"M{mach:g} overshoot")
        axis.plot([row["r_aa"] for row in subset], [row["O_p-"] for row in subset], marker="x", label=f"M{mach:g} undershoot")
    axis.set(xlabel="r_aa", ylabel="normalized pressure extrema"); axis.legend(); figure.tight_layout(); figure.savefig(plot_directory / "pressure_extrema_vs_raa.png", dpi=180); plt.close(figure)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    root = RESULT_ROOT
    root.mkdir(parents=True, exist_ok=True)
    _reset_pre_run_outputs(root)
    (root / "references").mkdir(exist_ok=True)
    reference_rows = [run_case(mach, 13.2, root / "references") for mach in (3.0, 10.0)]
    gate_passed = all(row["profile_status"] == "SETTLED" for row in reference_rows)
    if not gate_passed:
        gate = {"reference_gate_passed": False, "references": reference_rows, "reason": "Both saturated M3/M10 references must be SETTLED before screening."}
        with (root / "reference_gate.json").open("w", encoding="utf-8") as stream:
            json.dump(_json_safe(gate), stream, indent=2, allow_nan=False)
        _write_manifest(root, reference_rows, [], gate_passed=False)
        return 1
    rows = _screening_rows(root)
    table_rows = _write_tables(root, rows, reference_rows)
    _write_summary(root, table_rows)
    _write_plots(root, rows, table_rows)
    _write_manifest(root, reference_rows, rows, gate_passed=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
