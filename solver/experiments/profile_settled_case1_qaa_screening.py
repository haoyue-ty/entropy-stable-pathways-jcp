"""Isolated Case 1 SSP-RK3 screening using the RMS-free PROFILE_SETTLED gate.

This route owns ``fast_physics_ssprk3_profile_settled`` exclusively.  It
reuses the existing r=1 reference evidence read-only; it never evolves those
reference states.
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
from solver.core.euler import IdealGas, conservative_to_primitive, pressure, primitive_to_conservative, sound_speed
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.positivity_ssprk import backtrack_ssprk3_step
from solver.diagnostics.steady_normal_shock import dimensionless_shock_metrics, normal_shock_reference_scales
from solver.experiments.unbounded_variants import make_unbounded_method


NX = 200
Q_AT = 0.0
NOMINAL_CFL = 0.05
CHECKPOINT_INTERVAL = 100
COMPARISON_LAG_RECORDS = 10
PROFILE_STREAK_REQUIRED = 3
R_AA_REFERENCE = 1.0
CANDIDATE_R_AA_VALUES = (0.6, 0.3, 0.1, 0.0)
TABLE_ROW_COUNT = 10
MAIN_MAX_STEPS = 100_000
RESULT_ROOT = Path("results/normal_shock/fast_physics_ssprk3_profile_settled")
LEGACY_REFERENCE_ROOT = Path("results/normal_shock/fast_physics_ssprk3_positivity_aware")

_D4_CRITERIA = (
    "relative_w10_90_change",
    "relative_pressure_tv_change",
    "relative_density_tv_change",
    "pressure_overshoot_change",
    "pressure_undershoot_change",
    "shock_position_change_cells",
    "scaled_state_rms_change",
    "physicality",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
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


def _case_directory(root: Path, mach: float, q_aa: float) -> Path:
    _assert_owned_root(root)
    directory = Path(root) / "candidates" / f"mach_{_slug(mach)}_qaa_{_slug(q_aa)}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _assert_owned_root(root: Path) -> Path:
    """Reject the legacy result root, including a copied legacy-named target."""

    resolved = Path(root).resolve(strict=False)
    legacy = LEGACY_REFERENCE_ROOT.resolve(strict=False)
    try:
        resolved.relative_to(legacy)
        is_legacy_or_descendant = True
    except ValueError:
        is_legacy_or_descendant = False
    if is_legacy_or_descendant or resolved.name == LEGACY_REFERENCE_ROOT.name:
        raise ValueError("the legacy positivity-aware root is read-only and cannot be an output root")
    return resolved


def candidate_specs() -> tuple[tuple[float, float], ...]:
    """Return the eight new (non-reference) candidates in table order."""

    return tuple((mach, 13.2 * ratio) for mach in (3.0, 10.0) for ratio in CANDIDATE_R_AA_VALUES)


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


def _checkpoint(
    state: np.ndarray,
    *,
    x: np.ndarray,
    upstream: np.ndarray,
    downstream: np.ndarray,
    dx: float,
    gas: IdealGas,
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
        "scaled_state_rms_change": None,
    }
    if finite and rho_min > 0.0 and p_min > 0.0:
        try:
            primitive = conservative_to_primitive(state, gas)[0]
            checkpoint.update(dimensionless_shock_metrics(
                x, primitive[:, 0], primitive[:, 3], upstream=upstream, downstream=downstream, dx=dx,
            ))
            checkpoint["diagnostics_available"] = True
        except (ValueError, FloatingPointError):
            checkpoint["diagnostics_available"] = False
    return checkpoint


def profile_settlement_qualifies(
    now: dict[str, object], old: dict[str, object], *, dx: float, scaled_rms: float,
) -> bool:
    """Apply the physical scalar profile gate, retaining RMS as non-gating evidence."""

    try:
        now["scaled_state_rms_change"] = float(scaled_rms)
        tiny = np.finfo(float).tiny
        relative_width = abs(float(now["shock_width_cells"]) - float(old["shock_width_cells"])) / max(abs(float(old["shock_width_cells"])), tiny)
        relative_p_tv = abs(float(now["pressure_tv"]) - float(old["pressure_tv"])) / max(abs(float(old["pressure_tv"])), tiny)
        relative_rho_tv = abs(float(now["density_tv"]) - float(old["density_tv"])) / max(abs(float(old["density_tv"])), tiny)
        p_over = abs(float(now["pressure_overshoot"]) - float(old["pressure_overshoot"]))
        p_under = abs(float(now["pressure_undershoot"]) - float(old["pressure_undershoot"]))
        x_cells = abs(float(now["shock_position_x"]) - float(old["shock_position_x"])) / float(dx)
        return bool(
            relative_width <= 1.0e-3
            and relative_p_tv <= 1.0e-3
            and relative_rho_tv <= 1.0e-3
            and p_over <= 1.0e-3
            and p_under <= 1.0e-3
            and x_cells <= 0.05
            and bool(now["finite"])
            and float(now["rho_min"]) > 0.0
            and float(now["p_min"]) > 0.0
        )
    except (KeyError, TypeError, ValueError, FloatingPointError):
        return False


def _write_checkpoint_record(case_directory: Path, checkpoint: dict[str, object]) -> None:
    with (case_directory / "checkpoints.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_json_safe(checkpoint), allow_nan=False) + "\n")


def _write_checkpoint_snapshot(case_directory: Path, state: np.ndarray, x: np.ndarray, checkpoint: dict[str, object]) -> None:
    snapshots = case_directory / "checkpoint_states"
    snapshots.mkdir(exist_ok=True)
    step = int(checkpoint["steps"])
    np.savez(
        snapshots / f"step_{step:08d}.npz",
        state=np.asarray(state),
        x=np.asarray(x),
        accepted_step=np.asarray(step),
        pseudo_time=np.asarray(float(checkpoint["pseudo_time"])),
        shock_position_x=np.asarray(float(checkpoint.get("shock_position_x", float("nan")))),
    )


def _write_profile(case_directory: Path, x: np.ndarray, state: np.ndarray, gas: IdealGas, upstream: np.ndarray, downstream: np.ndarray) -> None:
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


def run_candidate(
    mach: float,
    q_aa: float,
    output_directory: Path,
    *,
    max_steps: int = 100_000,
    checkpoint_interval: int = CHECKPOINT_INTERVAL,
    rhs_override: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, object]:
    """Run one new candidate under the unchanged positivity SSP-RK3 controller."""

    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    if checkpoint_interval != CHECKPOINT_INTERVAL:
        raise ValueError("the PROFILE_SETTLED checkpoint interval is fixed at 100 accepted steps")
    gas = IdealGas()
    mesh = CartesianMesh(nx=NX, ny=1)
    upstream, downstream = normal_shock_states(mach, gas)
    x = mesh.xlim[0] + (np.arange(NX) + 0.5) * mesh.dx
    primitive = np.where((x < 0.5)[:, None], upstream, downstream)[None, ...]
    state = primitive_to_conservative(primitive, gas)
    boundaries = BoundarySet(Boundary("inflow", upstream), Boundary("inflow", downstream), Boundary("periodic"), Boundary("periodic"))
    method = make_unbounded_method(f"profile_settled_m{mach:g}_qaa{q_aa:g}", q_aa=q_aa, q_at=Q_AT)

    def physical_rhs(candidate: np.ndarray) -> np.ndarray:
        flux = lambda left, right, normal, local_gas: method.flux_with_diagnostics(left, right, normal, local_gas)[0]
        return finite_volume_rhs(candidate, mesh, boundaries, flux, gas)

    rhs = physical_rhs if rhs_override is None else rhs_override
    scales = normal_shock_reference_scales(upstream, downstream, nx=NX, x_min=mesh.xlim[0], x_max=mesh.xlim[1], gas=gas)
    case_directory = _case_directory(Path(output_directory), mach, q_aa)
    (case_directory / "checkpoints.jsonl").write_text("", encoding="utf-8")

    pseudo_time = 0.0
    steps = 0
    status = "NOT_PROFILE_SETTLED"
    qualifying_streak = 0
    provisional_next_dt: float | None = None
    rejected_trials = 0
    effective_cfl_values: list[float] = []
    checkpoints: list[dict[str, object]] = []
    checkpoint_states: list[np.ndarray] = []

    initial = _checkpoint(state, x=x, upstream=upstream, downstream=downstream, dx=mesh.dx, gas=gas, steps=steps, pseudo_time=pseudo_time)
    checkpoints.append(initial)
    checkpoint_states.append(state.copy())
    _write_checkpoint_record(case_directory, initial)
    _write_checkpoint_snapshot(case_directory, state, x, initial)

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
        assert result.state is not None and result.accepted_dt is not None and result.provisional_next_dt is not None
        state = result.state
        steps += 1
        pseudo_time += result.accepted_dt
        provisional_next_dt = result.provisional_next_dt
        effective_cfl_values.append(result.accepted_dt * lambda_max / mesh.dx)
        if steps % checkpoint_interval:
            continue

        now = _checkpoint(state, x=x, upstream=upstream, downstream=downstream, dx=mesh.dx, gas=gas, steps=steps, pseudo_time=pseudo_time)
        if len(checkpoints) >= COMPARISON_LAG_RECORDS:
            old = checkpoints[-COMPARISON_LAG_RECORDS]
            old_state = checkpoint_states[-COMPARISON_LAG_RECORDS]
            if int(now["steps"]) - int(old["steps"]) != COMPARISON_LAG_RECORDS * checkpoint_interval:
                raise RuntimeError("profile comparison must use the exact ten-record checkpoint lag")
            scaled_rms = float(np.sqrt(np.mean(((state - old_state) / scales.state_scale) ** 2)))
            qualifies = profile_settlement_qualifies(now, old, dx=mesh.dx, scaled_rms=scaled_rms)
            qualifying_streak = qualifying_streak + 1 if qualifies else 0
        checkpoints.append(now)
        checkpoint_states.append(state.copy())
        _write_checkpoint_record(case_directory, now)
        _write_checkpoint_snapshot(case_directory, state, x, now)
        if qualifying_streak >= PROFILE_STREAK_REQUIRED:
            status = "PROFILE_SETTLED"
            break

    final = _checkpoint(state, x=x, upstream=upstream, downstream=downstream, dx=mesh.dx, gas=gas, steps=steps, pseudo_time=pseudo_time)
    terminal_between_checkpoints = status == "FAILED_POSITIVITY_BACKTRACK" and steps % checkpoint_interval != 0
    if checkpoints and int(checkpoints[-1]["steps"]) == steps:
        final["scaled_state_rms_change"] = checkpoints[-1].get("scaled_state_rms_change")
    elif not terminal_between_checkpoints:
        _write_checkpoint_record(case_directory, final)
        _write_checkpoint_snapshot(case_directory, state, x, final)
    if terminal_between_checkpoints:
        (case_directory / "terminal_metadata.json").write_text(json.dumps(_json_safe({
            "profile_status": status, "accepted_steps": steps, "pseudo_time": pseudo_time,
            "last_persisted_checkpoint_step": int(checkpoints[-1]["steps"]),
            "checkpoint_snapshot_written": False,
        }), indent=2), encoding="utf-8")
    else:
        _write_profile(case_directory, x, state, gas, upstream, downstream)
        np.savez(case_directory / "final_state.npz", state=state, x=x)
    row: dict[str, object] = {
        "mach": float(mach), "q_aa": float(q_aa), "r_aa": float(q_aa) / 13.2,
        "q_at": Q_AT, "nominal_cfl": NOMINAL_CFL, "nx": NX,
        "profile_status": status, "settled": status == "PROFILE_SETTLED",
        "accepted_steps": steps, "steps": steps, "pseudo_time": pseudo_time,
        "rejected_trials": rejected_trials,
        "minimum_effective_cfl": min(effective_cfl_values, default=float("nan")),
        "mean_effective_cfl": float(np.mean(effective_cfl_values)) if effective_cfl_values else float("nan"),
        "maximum_effective_cfl": max(effective_cfl_values, default=float("nan")),
        "case_directory": str(case_directory), "terminal_between_checkpoints": terminal_between_checkpoints,
        **final,
    }
    (case_directory / "case_row.json").write_text(json.dumps(_json_safe(row), indent=2, allow_nan=False), encoding="utf-8")
    return row


def retrospective_reference_rows(source_root: Path = LEGACY_REFERENCE_ROOT) -> list[dict[str, object]]:
    """Classify saturated references from persisted D4 evidence without solving."""

    source_root = Path(source_root)
    evidence_path = source_root / "diagnostics_d4" / "d4_settling_bottleneck_audit.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    definitions = tuple(evidence["criterion_definitions"])
    if definitions != _D4_CRITERIA:
        raise ValueError("D4 criterion order does not match the required profile evidence")
    rows: list[dict[str, object]] = []
    for label, mach in (("M3", 3.0), ("M10", 10.0)):
        window = evidence["cases"][label]
        comparisons = window["comparison_rows"]
        if int(window.get("comparison_count", len(comparisons))) < PROFILE_STREAK_REQUIRED or len(comparisons) < PROFILE_STREAK_REQUIRED:
            raise ValueError(f"missing D4 comparison evidence for {label}")
        final_comparisons = comparisons[-PROFILE_STREAK_REQUIRED:]
        now_steps = [int(entry[0]) for entry in final_comparisons]
        if len(set(now_steps)) != PROFILE_STREAK_REQUIRED:
            raise ValueError(f"{label} D4 final-window comparisons must have three distinct now_steps")
        if any(later - earlier != CHECKPOINT_INTERVAL for earlier, later in zip(now_steps, now_steps[1:])):
            raise ValueError(f"{label} D4 final-window comparisons must be adjacent 100-step checkpoints")
        streak = 0
        for now_step, old_step, values in final_comparisons:
            if int(now_step) - int(old_step) != COMPARISON_LAG_RECORDS * CHECKPOINT_INTERVAL:
                raise ValueError(f"{label} lacks an exact 1,000-step D4 comparison")
            scalar_passes = all(bool(values[index][1]) for index in range(6))
            physical_passes = bool(values[7][3])
            streak = streak + 1 if scalar_passes and physical_passes else 0
        now_step, old_step, values = comparisons[-1]
        case_row_path = source_root / "references" / f"mach_{int(mach)}_qaa_13p2" / "case_row.json"
        case_row = json.loads(case_row_path.read_text(encoding="utf-8"))
        rows.append({
            **case_row,
            "mach": mach, "q_aa": 13.2, "r_aa": R_AA_REFERENCE,
            "profile_status": "PROFILE_SETTLED" if streak >= PROFILE_STREAK_REQUIRED else "NOT_PROFILE_SETTLED",
            "settled": streak >= PROFILE_STREAK_REQUIRED,
            "profile_comparison_streak": streak,
            "accepted_steps": int(case_row["accepted_steps"]), "steps": int(case_row["steps"]),
            "comparison_old_step": int(old_step), "scaled_state_rms_change": float(values[6][0]),
            "rms_gate_applied": False, "retrospective": True,
            "reference_evidence_path": str(evidence_path), "reference_case_row_path": str(case_row_path),
        })
    return rows


def _table_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    reference_widths = {float(row["mach"]): row.get("shock_width_cells") for row in rows if float(row["r_aa"]) == R_AA_REFERENCE}
    output = []
    for row in rows:
        width = row.get("shock_width_cells")
        reference = reference_widths.get(float(row["mach"]))
        width_ratio = float(width) / float(reference) if width is not None and reference not in (None, 0.0) else float("nan")
        output.append({
            "Mach": row["mach"], "r_aa": row["r_aa"], "q_aa": row["q_aa"],
            "profile_status": row["profile_status"], "W10-90": width, "W/Wref": width_ratio,
            "TV_p": row.get("pressure_tv"), "TV_rho": row.get("density_tv"),
            "O_p+": row.get("pressure_overshoot"), "O_p-": row.get("pressure_undershoot"),
            "rho_min": row.get("rho_min"), "p_min": row.get("p_min"),
            "final_r_abs": row.get("r_abs"), "rejected_trials": row.get("rejected_trials"),
            "minimum_effective_cfl": row.get("minimum_effective_cfl"),
            "mean_effective_cfl": row.get("mean_effective_cfl"),
            "maximum_effective_cfl": row.get("maximum_effective_cfl"),
            "entropy_production": row.get("entropy_production"),
            "minimum_scaled_entropy_margin": row.get("minimum_scaled_entropy_margin"),
            "minimum_scaled_psd_margin": row.get("minimum_scaled_psd_margin"),
            "entropy_psd_passed": row.get("entropy_psd_passed"),
            "scaled_state_rms_change": row.get("scaled_state_rms_change"),
            "accepted_steps": row["accepted_steps"], "pseudo_time": row.get("pseudo_time"),
        })
    return output


def _render_markdown(table_rows: list[dict[str, object]], unavailable: list[str]) -> str:
    fields = list(table_rows[0])
    def render(value: object) -> str:
        return "" if value is None else (f"{value:.8g}" if isinstance(value, float) else str(value))
    lines = ["# Case 1 PROFILE_SETTLED screening", "", "| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    lines.extend("| " + " | ".join(render(row[field]) for field in fields) + " |" for row in table_rows)
    lines.extend(["", "## Shock alignment", "", *(unavailable or ["All plotted profiles have checkpoint-state alignment."])])
    return "\n".join(lines) + "\n"


def _alignment_available(row: dict[str, object]) -> bool:
    if bool(row.get("retrospective")):
        return False
    try:
        return (Path(str(row["case_directory"])) / "checkpoint_states" / f"step_{int(row['accepted_steps']):08d}.npz").exists()
    except (KeyError, TypeError, ValueError):
        return False


def _write_density_profiles(plots: Path, rows: list[dict[str, object]], plt: Any) -> list[str]:
    unavailable: list[str] = []
    for mach in (3.0, 10.0):
        figure, axis = plt.subplots()
        plotted = False
        for row in (item for item in rows if float(item["mach"]) == mach):
            if not _alignment_available(row):
                unavailable.append(f"M{mach:g}, r={float(row['r_aa']):g}: alignment unavailable (checkpoint state snapshot not available).")
                continue
            profile = Path(str(row["case_directory"])) / "final_profile.csv"
            if not profile.exists():
                unavailable.append(f"M{mach:g}, r={float(row['r_aa']):g}: alignment unavailable (profile artifact not available).")
                continue
            data = np.genfromtxt(profile, delimiter=",", names=True)
            x = np.asarray(data["x"])
            dx = float(np.mean(np.diff(x)))
            axis.plot((x - float(row["shock_position_x"])) / dx, data["normalized_density"], label=f"r={float(row['r_aa']):g}")
            plotted = True
        if plotted:
            axis.legend()
        else:
            axis.text(0.5, 0.5, "alignment unavailable", ha="center", va="center", transform=axis.transAxes)
        axis.set(xlabel="shock-aligned x / dx", ylabel="normalized density")
        figure.tight_layout()
        figure.savefig(plots / f"shock_aligned_density_mach{mach:g}.png", dpi=180)
        plt.close(figure)
    return unavailable


def write_owned_outputs(root: Path, rows: list[dict[str, object]], *, references: list[dict[str, object]]) -> None:
    """Write all owned table, manifest, and profile/metric plotting artifacts."""

    if len(rows) != TABLE_ROW_COUNT:
        raise ValueError(f"the profile-settled design requires {TABLE_ROW_COUNT} rows")
    root = _assert_owned_root(root)
    root.mkdir(parents=True, exist_ok=True)
    table_rows = _table_rows(rows)
    with (root / "case1_profile_settled_screening.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table_rows[0]))
        writer.writeheader()
        writer.writerows(_json_safe(table_rows))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = root / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    for mach in (3.0, 10.0):
        subset = [row for row in table_rows if row["Mach"] == mach]
        axis.plot([row["r_aa"] for row in subset], [row["W/Wref"] for row in subset], marker="o", label=f"M{mach:g}")
    axis.set(xlabel="r_aa", ylabel="W10-90/W_reference")
    axis.legend()
    figure.tight_layout()
    figure.savefig(plots / "width_ratio_vs_raa.png", dpi=180)
    plt.close(figure)
    unavailable = _write_density_profiles(plots, rows, plt)

    figure, axis = plt.subplots()
    for mach in (3.0, 10.0):
        subset = [row for row in table_rows if row["Mach"] == mach]
        axis.plot([row["r_aa"] for row in subset], [row["TV_p"] for row in subset], marker="o", label=f"M{mach:g} pressure")
        axis.plot([row["r_aa"] for row in subset], [row["TV_rho"] for row in subset], marker="x", label=f"M{mach:g} density")
    axis.set(xlabel="r_aa", ylabel="total variation")
    axis.legend()
    figure.tight_layout()
    figure.savefig(plots / "tv_trends_vs_raa.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots()
    for mach in (3.0, 10.0):
        subset = [row for row in table_rows if row["Mach"] == mach]
        x = [row["r_aa"] for row in subset]
        axis.plot(x, [row["O_p+"] for row in subset], marker="o", label=f"M{mach:g} p+")
        axis.plot(x, [row["O_p-"] for row in subset], marker="x", label=f"M{mach:g} p-")
        original = [item for item in rows if float(item["mach"]) == mach]
        axis.plot(x, [item.get("density_overshoot") for item in original], marker="s", label=f"M{mach:g} rho+")
        axis.plot(x, [item.get("density_undershoot") for item in original], marker="^", label=f"M{mach:g} rho-")
    axis.set(xlabel="r_aa", ylabel="overshoot / undershoot")
    axis.legend(ncol=2)
    figure.tight_layout()
    figure.savefig(plots / "overshoot_undershoot_trends_vs_raa.png", dpi=180)
    plt.close(figure)
    (root / "case1_profile_settled_screening.json").write_text(json.dumps(_json_safe({"rows": table_rows}), indent=2, allow_nan=False), encoding="utf-8")
    (root / "case1_profile_settled_screening.md").write_text(_render_markdown(table_rows, unavailable), encoding="utf-8")
    manifest = {
        "result_root": str(root), "table_row_count": TABLE_ROW_COUNT,
        "candidate_specs": candidate_specs(), "references": references,
        "plots": [path.name for path in sorted(plots.glob("*.png"))],
        "historical_reference_alignment": "unavailable unless checkpoint state snapshots exist",
    }
    (root / "case1_profile_settled_manifest.json").write_text(json.dumps(_json_safe(manifest), indent=2, allow_nan=False), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--reference-root", type=Path, default=LEGACY_REFERENCE_ROOT)
    parser.add_argument("--run-candidates", action="store_true", help="execute the eight new candidate runs")
    args = parser.parse_args(argv)
    root = _assert_owned_root(args.root)
    references = retrospective_reference_rows(args.reference_root)
    if not args.run_candidates:
        plan = {"references": references, "candidate_specs": candidate_specs(), "table_row_count": TABLE_ROW_COUNT,
                "candidate_execution": "not invoked without --run-candidates",
                "instruction": "Pass --run-candidates to execute new candidate science runs."}
        root.mkdir(parents=True, exist_ok=True)
        (root / "profile_settled_run_plan.json").write_text(json.dumps(_json_safe(plan), indent=2), encoding="utf-8")
        return 0
    candidates = [run_candidate(mach, q_aa, root, max_steps=MAIN_MAX_STEPS) for mach, q_aa in candidate_specs()]
    write_owned_outputs(root, [*references, *candidates], references=references)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
