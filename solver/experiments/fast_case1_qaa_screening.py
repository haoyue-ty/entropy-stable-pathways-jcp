"""Exploratory explicit SSP-RK3 Case 1 normal-shock q_aa screening.

``SETTLED`` in this driver denotes repeatable checkpoint profile diagnostics;
it is deliberately not a claim that the discrete residual is an exact root.
"""

from __future__ import annotations

import argparse
import csv
import json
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
from solver.core.explicit_ssprk import Ssprk3StepFailure, advance_ssprk3_step
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.diagnostics.steady_normal_shock import (
    dimensionless_shock_metrics,
    entropy_psd_margins,
    normal_shock_reference_scales,
)
from solver.experiments.unbounded_variants import make_unbounded_method


NX = 200
Q_AT = 0.0
CHECKPOINT_INTERVAL = 100
R_AA_VALUES = (1.0, 0.6, 0.3, 0.1, 0.0)
RESULT_ROOT = Path("results/normal_shock/fast_physics_ssprk3")


def _json_safe(value: Any) -> Any:
    """Convert numpy values and nonfinite floats for strict JSON output."""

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
    production = 0.5 * np.einsum(
        "...i,...ij,...j->...", entropy_jump, dissipation, entropy_jump
    )
    entropy_scale = (
        0.5
        * np.sum(entropy_jump * entropy_jump, axis=-1)
        * np.linalg.norm(dissipation, ord=2, axis=(-2, -1))
    )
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
        "steps": int(steps),
        "pseudo_time": float(pseudo_time),
        "finite": finite,
        "rho_min": rho_min,
        "p_min": p_min,
        "r_abs": float("nan"),
        "scaled_state_rms_change": None,
    }
    if finite and rho_min > 0.0 and p_min > 0.0:
        primitive = conservative_to_primitive(state, gas)[0]
        checkpoint.update(
            dimensionless_shock_metrics(
                x,
                primitive[:, 0],
                primitive[:, 3],
                upstream=upstream,
                downstream=downstream,
                dx=dx,
            )
        )
        residual = rhs(state)
        checkpoint["r_abs"] = float(
            np.linalg.norm((scales.dimensionless_factor * residual) / scales.state_scale)
            / np.sqrt(4 * NX)
        )
        checkpoint.update(_entropy_audit(state, gas, method))
    return checkpoint


def profile_settlement_qualifies(
    checkpoint_now: dict[str, object],
    checkpoint_old: dict[str, object],
    state_now: np.ndarray,
    state_old: np.ndarray,
    *,
    dx: float,
    state_scale: np.ndarray,
) -> bool:
    """Return whether the prescribed ten-checkpoint profile comparison passes."""

    try:
        tiny = np.finfo(float).tiny
        width_change = abs(float(checkpoint_now["shock_width_cells"]) - float(checkpoint_old["shock_width_cells"])) / max(abs(float(checkpoint_old["shock_width_cells"])), tiny)
        pressure_tv_change = abs(float(checkpoint_now["pressure_tv"]) - float(checkpoint_old["pressure_tv"])) / max(abs(float(checkpoint_old["pressure_tv"])), tiny)
        density_tv_change = abs(float(checkpoint_now["density_tv"]) - float(checkpoint_old["density_tv"])) / max(abs(float(checkpoint_old["density_tv"])), tiny)
        overshoot_change = abs(float(checkpoint_now["pressure_overshoot"]) - float(checkpoint_old["pressure_overshoot"]))
        undershoot_change = abs(float(checkpoint_now["pressure_undershoot"]) - float(checkpoint_old["pressure_undershoot"]))
        position_change = abs(float(checkpoint_now["shock_position_x"]) - float(checkpoint_old["shock_position_x"])) / float(dx)
        scaled_rms = float(np.sqrt(np.mean(((state_now - state_old) / state_scale) ** 2)))
        checkpoint_now["scaled_state_rms_change"] = scaled_rms
        return bool(
            width_change <= 1.0e-3
            and pressure_tv_change <= 1.0e-3
            and density_tv_change <= 1.0e-3
            and overshoot_change <= 1.0e-3
            and undershoot_change <= 1.0e-3
            and position_change <= 0.05
            and scaled_rms <= 1.0e-6
            and bool(checkpoint_now["finite"])
            and float(checkpoint_now["rho_min"]) > 0.0
            and float(checkpoint_now["p_min"]) > 0.0
        )
    except (KeyError, TypeError, ValueError, FloatingPointError):
        return False


def _scaled_state_rms_change(state_now: np.ndarray, state_old: np.ndarray, state_scale: np.ndarray) -> float:
    return float(np.sqrt(np.mean(((state_now - state_old) / state_scale) ** 2)))


def _write_checkpoint_record(case_directory: Path, checkpoint: dict[str, object]) -> None:
    with (case_directory / "checkpoints.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_json_safe(checkpoint), allow_nan=False) + "\n")


def _write_profile(case_directory: Path, x: np.ndarray, state: np.ndarray, gas: IdealGas, upstream: np.ndarray, downstream: np.ndarray) -> None:
    finite, rho_min, p_min = _state_audit(state, gas)
    if not (finite and rho_min > 0.0 and p_min > 0.0):
        return
    primitive = conservative_to_primitive(state, gas)[0]
    normalized_density = (primitive[:, 0] - upstream[0]) / (downstream[0] - upstream[0])
    with (case_directory / "final_profile.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("x", "density", "pressure", "normalized_density"))
        writer.writeheader()
        for coordinate, density, pressure_value, normalized in zip(x, primitive[:, 0], primitive[:, 3], normalized_density):
            writer.writerow({"x": coordinate, "density": density, "pressure": pressure_value, "normalized_density": normalized})


def run_case(
    mach: float,
    q_aa: float,
    cfl: float,
    output_directory: Path,
    *,
    max_steps: int = 100000,
    checkpoint_interval: int = CHECKPOINT_INTERVAL,
    rhs_override: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, object]:
    """Run one frozen-q_at explicit normal-shock case, returning a complete row."""

    if max_steps < 0 or checkpoint_interval <= 0:
        raise ValueError("max_steps must be non-negative and checkpoint_interval must be positive")
    gas = IdealGas()
    mesh = CartesianMesh(nx=NX, ny=1)
    upstream, downstream = normal_shock_states(mach, gas)
    x = mesh.xlim[0] + (np.arange(NX) + 0.5) * mesh.dx
    primitive = np.where((x < 0.5)[:, None], upstream, downstream)[None, ...]
    state = primitive_to_conservative(primitive, gas)
    boundaries = BoundarySet(
        Boundary("inflow", upstream), Boundary("inflow", downstream), Boundary("periodic"), Boundary("periodic")
    )
    method = make_unbounded_method(f"case1_m{mach:g}_qaa{q_aa:g}", q_aa=q_aa, q_at=Q_AT)

    def physical_rhs(candidate: np.ndarray) -> np.ndarray:
        flux = lambda left, right, normal, local_gas: method.flux_with_diagnostics(left, right, normal, local_gas)[0]
        return finite_volume_rhs(candidate, mesh, boundaries, flux, gas)

    rhs = physical_rhs if rhs_override is None else rhs_override
    scales = normal_shock_reference_scales(upstream, downstream, nx=NX, x_min=mesh.xlim[0], x_max=mesh.xlim[1], gas=gas)
    case_directory = _case_directory(Path(output_directory), mach, q_aa)
    checkpoints_path = case_directory / "checkpoints.jsonl"
    checkpoints_path.write_text("", encoding="utf-8")
    checkpoint_states: list[np.ndarray] = []
    checkpoints: list[dict[str, object]] = []
    pseudo_time = 0.0
    steps = 0
    status = "NOT_SETTLED"
    qualifying_streak = 0

    initial_checkpoint = _checkpoint(state, x=x, upstream=upstream, downstream=downstream, dx=mesh.dx, gas=gas, method=method, rhs=rhs, scales=scales, steps=steps, pseudo_time=pseudo_time)
    checkpoints.append(initial_checkpoint)
    checkpoint_states.append(state.copy())
    _write_checkpoint_record(case_directory, initial_checkpoint)

    while steps < max_steps:
        current_primitive = conservative_to_primitive(state, gas)
        lambda_max = float(np.max(np.abs(current_primitive[..., 1]) + sound_speed(state, gas)))
        dt = float(cfl) * mesh.dx / lambda_max
        try:
            state = advance_ssprk3_step(state, rhs, gas, dt, pseudo_time)
        except Ssprk3StepFailure:
            status = "FAILED_NONPHYSICAL"
            break
        steps += 1
        pseudo_time += dt
        if steps % checkpoint_interval != 0:
            continue
        checkpoint = _checkpoint(state, x=x, upstream=upstream, downstream=downstream, dx=mesh.dx, gas=gas, method=method, rhs=rhs, scales=scales, steps=steps, pseudo_time=pseudo_time)
        if len(checkpoints) >= 10:
            old_checkpoint = checkpoints[-10]
            old_state = checkpoint_states[-10]
            checkpoint["scaled_state_rms_change"] = _scaled_state_rms_change(state, old_state, scales.state_scale)
            qualifies = steps >= 2000 and profile_settlement_qualifies(checkpoint, old_checkpoint, state, old_state, dx=mesh.dx, state_scale=scales.state_scale)
            qualifying_streak = qualifying_streak + 1 if qualifies else 0
        checkpoints.append(checkpoint)
        checkpoint_states.append(state.copy())
        _write_checkpoint_record(case_directory, checkpoint)
        if qualifying_streak >= 3:
            status = "SETTLED"
            break

    final_checkpoint = _checkpoint(state, x=x, upstream=upstream, downstream=downstream, dx=mesh.dx, gas=gas, method=method, rhs=rhs, scales=scales, steps=steps, pseudo_time=pseudo_time)
    if not checkpoints or int(checkpoints[-1]["steps"]) != steps:
        _write_checkpoint_record(case_directory, final_checkpoint)
    _write_profile(case_directory, x, state, gas, upstream, downstream)
    np.savez(case_directory / "final_state.npz", state=state, x=x)
    row: dict[str, object] = {
        "mach": float(mach), "q_aa": float(q_aa), "q_at": Q_AT, "cfl": float(cfl), "nx": NX,
        "profile_status": status, "settled": status == "SETTLED", "steps": steps, "pseudo_time": pseudo_time,
        "case_directory": str(case_directory), **final_checkpoint,
    }
    with (case_directory / "case_row.json").open("w", encoding="utf-8") as stream:
        json.dump(_json_safe(row), stream, indent=2, allow_nan=False)
    return row


def run_cfl_pilot(output_directory: Path) -> tuple[float | None, list[dict[str, object]]]:
    """Run the two saturated pilot cases at CFL 0.1, then 0.05 only if needed."""

    root = Path(output_directory)
    (root / "cfl_pilot").mkdir(parents=True, exist_ok=True)
    (root / "screening").mkdir(parents=True, exist_ok=True)
    (root / "plots").mkdir(parents=True, exist_ok=True)
    first_rows = [run_case(mach, 13.2, 0.1, root / "cfl_pilot" / "cfl_0p1") for mach in (3.0, 10.0)]
    chosen = 0.1
    selected_rows = first_rows
    if any(row["profile_status"] == "FAILED_NONPHYSICAL" for row in first_rows):
        selected_rows = [run_case(mach, 13.2, 0.05, root / "cfl_pilot" / "cfl_0p05") for mach in (3.0, 10.0)]
        chosen = 0.05
    all_rows = [*first_rows, *selected_rows] if chosen == 0.05 else first_rows
    with (root / "cfl_pilot" / "pilot_rows.json").open("w", encoding="utf-8") as stream:
        json.dump(_json_safe({"selected_cfl": chosen, "all_rows": all_rows, "selected_rows": selected_rows}), stream, indent=2, allow_nan=False)
    return chosen, selected_rows


def _screening_rows(root: Path, cfl: float) -> list[dict[str, object]]:
    return [
        run_case(mach, 13.2 * ratio, cfl, root / "screening")
        for mach in (3.0, 10.0)
        for ratio in R_AA_VALUES
    ]


def _row_for_table(row: dict[str, object], references: dict[float, float]) -> dict[str, object]:
    width = float(row.get("shock_width_cells", float("nan")))
    reference = references[float(row["mach"])]
    ratio = width / reference if np.isfinite(width) and np.isfinite(reference) and reference != 0.0 else float("nan")
    return {
        "Mach": row["mach"], "r_aa": float(row["q_aa"]) / 13.2, "q_aa": row["q_aa"], "settled": row["settled"],
        "W10-90": width, "W/Wref": ratio, "reduction": 1.0 - ratio,
        "TV_p": row.get("pressure_tv"), "TV_rho": row.get("density_tv"), "O_p+": row.get("pressure_overshoot"), "O_p-": row.get("pressure_undershoot"),
        "rho_min": row.get("rho_min"), "p_min": row.get("p_min"), "final_r_abs": row.get("r_abs"), "steps": row["steps"],
        "profile_status": row["profile_status"], "pseudo_time": row["pseudo_time"], "density_overshoot": row.get("density_overshoot"), "density_undershoot": row.get("density_undershoot"),
        "entropy_production": row.get("entropy_production"), "minimum_scaled_entropy_margin": row.get("minimum_scaled_entropy_margin"), "minimum_scaled_psd_margin": row.get("minimum_scaled_psd_margin"), "entropy_psd_passed": row.get("entropy_psd_passed"),
    }


def _write_tables(root: Path, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    references = {mach: float(next(row for row in rows if row["mach"] == mach and np.isclose(row["q_aa"], 13.2))["shock_width_cells"]) for mach in (3.0, 10.0)}
    table_rows = [_row_for_table(row, references) for row in rows]
    fields = list(table_rows[0])
    with (root / "case1_fast_screening.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_json_safe(table_rows))
    def rendered(value: object) -> str:
        return "" if value is None else (f"{value:.8g}" if isinstance(value, float) else str(value))
    lines = ["# Case 1 fast screening", "", "| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    lines += ["| " + " | ".join(rendered(row[field]) for field in fields) + " |" for row in table_rows]
    (root / "case1_fast_screening.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table_rows


def _write_summary(root: Path, table_rows: list[dict[str, object]], cfl: float) -> None:
    reductions = [float(row["reduction"]) for row in table_rows if isinstance(row["reduction"], float) and np.isfinite(row["reduction"])]
    supports = all(float(row["W/Wref"]) <= 1.0 for row in table_rows if isinstance(row["W/Wref"], float) and np.isfinite(row["W/Wref"]))
    interval_lines: list[str] = []
    for mach in (3.0, 10.0):
        subset = [row for row in table_rows if row["Mach"] == mach]
        for high, low in zip(subset, subset[1:]):
            if any(float(low[key]) > float(high[key]) for key in ("TV_p", "TV_rho", "O_p+", "O_p-")):
                interval_lines.append(f"M{mach:g}: {low['r_aa']:g} < r_aa < {high['r_aa']:g}")
    state = "support" if supports else "do not support"
    lines = [
        "# Case 1 exploratory screening", "",
        f"This exploratory screening used nx=200, q_at=0, and a fixed CFL={cfl:g}.",
        "`SETTLED` records the checkpoint-profile criterion only; it is not formal root convergence of the discrete residual.", "",
        "## Observed width and reduction", "",
    ]
    for mach in (3.0, 10.0):
        subset = [row for row in table_rows if row["Mach"] == mach]
        lines.append("M" + f"{mach:g}: " + "; ".join(f"r={row['r_aa']:g}, W={row['W10-90']:.6g}, reduction={row['reduction']:.6g}" for row in subset))
    lines += ["", f"Maximum observed width reduction: {max(reductions, default=float('nan')):.6g}.", f"The observed data {state} the directional statement `reduced q_aa -> improved normal-shock sharpness`.", "", "## TV, extrema, positivity, and entropy", ""]
    lines += [f"M{row['Mach']:g}, r={row['r_aa']:g}: TV_p={row['TV_p']}, TV_rho={row['TV_rho']}, O_p+={row['O_p+']}, O_p-={row['O_p-']}, rho_min={row['rho_min']}, p_min={row['p_min']}, entropy={row['entropy_production']}, entropy/PSD passed={row['entropy_psd_passed']}." for row in table_rows]
    lines += ["", "## Suggested interval", ""]
    lines += (interval_lines if interval_lines else ["No refinement interval is inferred."])
    (root / "case1_fast_screening_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_manifest(root: Path, cfl: float, rows: list[dict[str, object]], pilot: dict[str, object]) -> None:
    manifest = {"cfl": cfl, "nx": NX, "q_at": Q_AT, "ratios": list(R_AA_VALUES), "checkpoint_interval": CHECKPOINT_INTERVAL, "max_steps": 100000, "profile_settlement_is_not_exact_root_convergence": True, "pilot": pilot, "cases": rows}
    with (root / "case1_fast_screening_manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(_json_safe(manifest), stream, indent=2, allow_nan=False)


def _write_plots(root: Path, rows: list[dict[str, object]], table_rows: list[dict[str, object]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_directory = root / "plots"
    by_mach = {mach: [row for row in table_rows if row["Mach"] == mach] for mach in (3.0, 10.0)}
    figure, axis = plt.subplots()
    for mach, subset in by_mach.items(): axis.plot([row["r_aa"] for row in subset], [row["W/Wref"] for row in subset], marker="o", label=f"M{mach:g}")
    axis.set(xlabel="r_aa", ylabel="W10-90/W_reference"); axis.legend(); figure.tight_layout(); figure.savefig(plot_directory / "width_ratio_vs_raa.png", dpi=180); plt.close(figure)
    for mach, filename in ((3.0, "mach3_density_profiles.png"), (10.0, "mach10_density_profiles.png")):
        figure, axis = plt.subplots()
        for row in rows:
            if row["mach"] != mach: continue
            path = Path(str(row["case_directory"])) / "final_profile.csv"
            if path.exists():
                data = np.genfromtxt(path, delimiter=",", names=True)
                axis.plot(data["x"], data["normalized_density"], label=f"r={float(row['q_aa']) / 13.2:g}")
        axis.set(xlabel="x", ylabel="normalized density"); axis.legend(); figure.tight_layout(); figure.savefig(plot_directory / filename, dpi=180); plt.close(figure)
    figure, axis = plt.subplots()
    for mach, subset in by_mach.items(): axis.plot([row["q_aa"] for row in subset], [row["TV_p"] for row in subset], marker="o", label=f"M{mach:g}")
    axis.set(xlabel="q_aa", ylabel="normalized pressure TV"); axis.legend(); figure.tight_layout(); figure.savefig(plot_directory / "pressure_tv_vs_qaa.png", dpi=180); plt.close(figure)
    figure, axis = plt.subplots()
    for mach, subset in by_mach.items():
        axis.plot([row["q_aa"] for row in subset], [row["O_p+"] for row in subset], marker="o", label=f"M{mach:g} overshoot")
        axis.plot([row["q_aa"] for row in subset], [row["O_p-"] for row in subset], marker="x", label=f"M{mach:g} undershoot")
    axis.set(xlabel="q_aa", ylabel="pressure extrema"); axis.legend(); figure.tight_layout(); figure.savefig(plot_directory / "pressure_extrema_vs_qaa.png", dpi=180); plt.close(figure)
    figure, axis = plt.subplots()
    labels = [f"M{row['Mach']:g} r={row['r_aa']:g}" for row in table_rows]
    values = [row["final_r_abs"] if row["final_r_abs"] is not None else 0.0 for row in table_rows]
    colours = ["tab:green" if row["profile_status"] == "SETTLED" else "tab:red" for row in table_rows]
    axis.bar(range(len(labels)), values, color=colours); axis.set_yscale("log"); axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right"); axis.set(ylabel="final r_abs", title="Green=SETTLED; red=not settled/failed"); figure.tight_layout(); figure.savefig(plot_directory / "residual_and_status_summary.png", dpi=180); plt.close(figure)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    root = RESULT_ROOT
    for name in ("cfl_pilot", "screening", "plots"): (root / name).mkdir(parents=True, exist_ok=True)
    cfl, pilot_rows = run_cfl_pilot(root)
    pilot = json.loads((root / "cfl_pilot" / "pilot_rows.json").read_text(encoding="utf-8"))
    pilot_ok = cfl is not None and all(row["profile_status"] == "SETTLED" and bool(row["finite"]) and float(row["rho_min"]) > 0.0 and float(row["p_min"]) > 0.0 for row in pilot_rows)
    if not pilot_ok:
        (root / "case1_fast_screening_summary.md").write_text("# Case 1 exploratory screening\n\nScreening did not start because the saturated CFL pilot did not produce two finite, positive, profile-settled cases. `SETTLED` would not have been formal root convergence.\n", encoding="utf-8")
        _write_manifest(root, cfl if cfl is not None else float("nan"), pilot_rows, pilot)
        return 1
    rows = _screening_rows(root, cfl)
    table_rows = _write_tables(root, rows)
    _write_summary(root, table_rows, cfl)
    _write_manifest(root, cfl, rows, pilot)
    _write_plots(root, rows, table_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
