"""Frozen Quirk-type periodic odd-even protocol v1.0.

This module owns only the Mach-6 Cartesian A/B comparison.  It binds the
existing flux and positivity controller without changing either one.
"""

from __future__ import annotations

import csv
import json
import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np

from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import IdealGas, conservative_to_primitive, pressure, primitive_to_conservative, sound_speed
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.positivity_ssprk import backtrack_ssprk3_step
from solver.experiments.unbounded_variants import make_unbounded_method


MACH = 6.0
NX = 800
NY = 20
XLIM = (0.0, 800.0)
YLIM = (-10.0, 10.0)
SHOCK_POSITION = 5.0
EPSILON = 1.0e-6
SHOCK_ZONE_HALF_WIDTH = 5.0
NOMINAL_CFL = 0.4
FINAL_TIME = 100.0
CHECKPOINT_TIMES = tuple(float(value) for value in range(0, 101, 5))
OUTLET_GUARD_POSITION = 760.0
VARIANTS = {"A_original": 13.2, "B_reduced_qaa": 3.96}
STABILITY_METRICS = (
    "shock_front_rms",
    "max_abs_transverse_velocity",
    "transverse_kinetic_energy",
    "odd_even_mode_amplitude",
    "high_ky_power",
)
LATE_TIME_DEGRADATION_RATIO = 1.25
LATE_TIME_SHARPNESS_RATIO = 0.95
MIN_DEGRADED_METRICS = 3
SUSTAINED_FRACTION = 0.75


def quirk_states(gas: IdealGas) -> tuple[np.ndarray, np.ndarray, float]:
    """Return lab-frame (pre, post, positive shock speed) from existing RH data."""

    pre_rest, post_rest = normal_shock_states(MACH, gas)
    shock_speed = float(pre_rest[1])
    pre = np.array(pre_rest, copy=True)
    post = np.array(post_rest, copy=True)
    pre[1] = 0.0
    post[1] = shock_speed - post_rest[1]
    return pre, post, shock_speed


def initial_front_positions(*, epsilon: float = EPSILON) -> np.ndarray:
    """Return the deterministic rowwise interfaces `5 + (-1)^j epsilon`."""

    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and non-negative")
    return SHOCK_POSITION + epsilon * ((-1.0) ** np.arange(NY))


def quirk_initial_state(gas: IdealGas, *, epsilon: float = EPSILON) -> np.ndarray:
    """Volume-average the alternating perturbed discontinuity into cell averages."""

    pre, post, _ = quirk_states(gas)
    pre_conservative = primitive_to_conservative(pre, gas)
    post_conservative = primitive_to_conservative(post, gas)
    x_edges = np.linspace(*XLIM, NX + 1)
    fronts = initial_front_positions(epsilon=epsilon)
    post_fraction = np.clip(fronts[:, None] - x_edges[:-1][None, :], 0.0, 1.0)
    primitive_shape = (NY, NX, 4)
    state = (
        post_fraction[..., None] * post_conservative
        + (1.0 - post_fraction[..., None]) * pre_conservative
    )
    assert state.shape == primitive_shape
    return state


def _decreasing_crossing(x: np.ndarray, normalized: np.ndarray, threshold: float) -> float:
    indices = np.flatnonzero(normalized <= threshold)
    if indices.size == 0:
        raise ValueError("density profile has no requested shock crossing")
    upper = int(indices[0])
    if upper == 0:
        return float(x[0])
    lower = upper - 1
    value_lower = float(normalized[lower])
    value_upper = float(normalized[upper])
    if value_lower == value_upper:
        return float(x[upper])
    return float(x[lower] + (threshold - value_lower) * (x[upper] - x[lower]) / (value_upper - value_lower))


def shock_front_diagnostics(
    density: np.ndarray, x: np.ndarray, *, rho_pre: float, rho_post: float
) -> dict[str, float | np.ndarray]:
    """Measure the rowwise density front, corrugation, modes, and thickness."""

    density = np.asarray(density, dtype=float)
    x = np.asarray(x, dtype=float)
    if density.ndim != 2 or density.shape[1] != x.size:
        raise ValueError("density must have shape (ny, len(x))")
    density_jump = float(rho_post) - float(rho_pre)
    if not np.isfinite(density_jump) or density_jump <= 0.0:
        raise ValueError("post-shock density must exceed pre-shock density")
    normalized = (density - float(rho_pre)) / density_jump
    fronts = np.array([_decreasing_crossing(x, row, 0.5) for row in normalized])
    widths = np.array(
        [_decreasing_crossing(x, row, 0.1) - _decreasing_crossing(x, row, 0.9) for row in normalized]
    )
    deviations = fronts - float(np.mean(fronts))
    ny = density.shape[0]
    spectrum = np.fft.rfft(deviations)
    power = np.abs(spectrum) ** 2 / float(ny * ny)
    high_start = max(1, ny // 4)
    return {
        "shock_front_positions": fronts,
        "mean_shock_position": float(np.mean(fronts)),
        "shock_front_rms": float(np.sqrt(np.mean(deviations * deviations))),
        "odd_even_mode_amplitude": float(abs(np.mean(((-1.0) ** np.arange(ny)) * deviations))),
        "high_ky_power": float(np.sum(power[high_start:])),
        "shock_thickness": float(np.mean(widths)),
    }


def transverse_kinetic_energy(
    state: np.ndarray, fronts: np.ndarray, *, dx: float, dy: float
) -> float:
    """Integrate 1/2 rho v^2 in a fixed ±5-unit band about every rowwise front."""

    state = np.asarray(state, dtype=float)
    fronts = np.asarray(fronts, dtype=float)
    if state.shape != (fronts.size, state.shape[1], 4):
        raise ValueError("front count must equal the state row count")
    x = XLIM[0] + (np.arange(state.shape[1]) + 0.5) * float(dx)
    mask = np.abs(x[None, :] - fronts[:, None]) <= SHOCK_ZONE_HALF_WIDTH
    rho = state[..., 0]
    transverse_velocity = state[..., 2] / rho
    return float(np.sum(0.5 * rho * transverse_velocity * transverse_velocity * mask) * dx * dy)


def _json_safe(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _checkpoint(
    state: np.ndarray, *, time: float, x: np.ndarray, mesh: CartesianMesh, pre: np.ndarray, post: np.ndarray, gas: IdealGas
) -> tuple[dict[str, object], np.ndarray]:
    primitive = conservative_to_primitive(state, gas)
    front = shock_front_diagnostics(primitive[..., 0], x, rho_pre=pre[0], rho_post=post[0])
    fronts = np.asarray(front.pop("shock_front_positions"), dtype=float)
    record: dict[str, object] = {
        "time": float(time),
        **front,
        "max_abs_transverse_velocity": float(np.max(np.abs(primitive[..., 2]))),
        "transverse_kinetic_energy": transverse_kinetic_energy(state, fronts, dx=mesh.dx, dy=mesh.dy),
        "rho_min": float(np.min(state[..., 0])),
        "p_min": float(np.min(pressure(state, gas))),
    }
    return record, primitive[..., 0]


def _write_checkpoint(directory: Path, record: dict[str, object], density: np.ndarray, *, x: np.ndarray, y: np.ndarray) -> None:
    with (directory / "checkpoints.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_json_safe(record), allow_nan=False) + "\n")
    time = float(record["time"])
    np.savez(directory / f"density_t{time:07.3f}.npz", density=density, x=x, y=y, time=time)


def _wave_rate(state: np.ndarray, mesh: CartesianMesh, gas: IdealGas) -> float:
    primitive = conservative_to_primitive(state, gas)
    acoustic = sound_speed(state, gas)
    return float(np.max((np.abs(primitive[..., 1]) + acoustic) / mesh.dx + (np.abs(primitive[..., 2]) + acoustic) / mesh.dy))


def run_variant(
    variant: str,
    q_aa: float,
    output_directory: Path,
    *,
    rhs_override: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, object]:
    """Run one of the two frozen v1.0 variants with shared physical-time output."""

    if VARIANTS.get(variant) != float(q_aa):
        raise ValueError("only the frozen A/B q_aa values are permitted")
    if CHECKPOINT_TIMES[0] != 0.0 or CHECKPOINT_TIMES[-1] != FINAL_TIME:
        raise ValueError("physical-time checkpoints must include zero and the frozen final time")
    gas = IdealGas()
    mesh = CartesianMesh(nx=NX, ny=NY, xlim=XLIM, ylim=YLIM)
    pre, post, shock_speed = quirk_states(gas)
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    state = quirk_initial_state(gas)
    if np.array_equal(state, quirk_initial_state(gas, epsilon=0.0)):
        raise RuntimeError("epsilon perturbation did not change the discrete initial state")
    boundaries = BoundarySet(Boundary("inflow", post), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    method = make_unbounded_method(variant, q_aa=q_aa, q_at=0.0)

    def physical_rhs(candidate: np.ndarray) -> np.ndarray:
        def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, local_gas: IdealGas) -> np.ndarray:
            return method.flux_with_diagnostics(left, right, normal, local_gas)[0]

        return finite_volume_rhs(candidate, mesh, boundaries, flux, gas)

    rhs = physical_rhs if rhs_override is None else rhs_override
    directory = Path(output_directory) / variant
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "checkpoints.jsonl").write_text("", encoding="utf-8")
    records: list[dict[str, object]] = []
    pseudo_time = 0.0
    provisional_next_dt: float | None = None
    rejected_trials = 0
    accepted_steps = 0
    effective_cfl: list[float] = []
    status = "COMPLETED"

    for target_time in CHECKPOINT_TIMES:
        while pseudo_time < target_time:
            rate = _wave_rate(state, mesh, gas)
            dt_cap = min(NOMINAL_CFL / rate, target_time - pseudo_time)
            dt_try = dt_cap if provisional_next_dt is None else min(dt_cap, provisional_next_dt)
            result = backtrack_ssprk3_step(state, rhs, gas, dt_cap, initial_dt_try=dt_try)
            rejected_trials += result.rejected_trials
            if not result.accepted:
                status = result.status
                break
            assert result.state is not None and result.accepted_dt is not None and result.provisional_next_dt is not None
            state = result.state
            pseudo_time += result.accepted_dt
            accepted_steps += 1
            provisional_next_dt = result.provisional_next_dt
            effective_cfl.append(result.accepted_dt * rate)
        if status != "COMPLETED":
            break
        pseudo_time = target_time
        try:
            record, density = _checkpoint(state, time=pseudo_time, x=x, mesh=mesh, pre=pre, post=post, gas=gas)
        except (ValueError, FloatingPointError):
            status = "FAILED_DIAGNOSTIC"
            break
        records.append(record)
        _write_checkpoint(directory, record, density, x=x, y=y)
        if float(record["mean_shock_position"]) > OUTLET_GUARD_POSITION:
            status = "STOPPED_OUTLET_GUARD"
            break

    row: dict[str, object] = {
        "variant": variant,
        "q_aa": float(q_aa),
        "q_at": 0.0,
        "status": status,
        "nominal_cfl": NOMINAL_CFL,
        "final_time_requested": FINAL_TIME,
        "final_time_reached": pseudo_time,
        "checkpoint_times": [float(record["time"]) for record in records],
        "accepted_steps": accepted_steps,
        "rejected_trials": rejected_trials,
        "minimum_effective_cfl": min(effective_cfl, default=float("nan")),
        "mean_effective_cfl": float(np.mean(effective_cfl)) if effective_cfl else float("nan"),
        "maximum_effective_cfl": max(effective_cfl, default=float("nan")),
        "initial_perturbation_changes_discrete_state": True,
        "shock_speed": shock_speed,
        "checkpoint_count": len(records),
        "case_directory": str(directory),
    }
    if records:
        row.update({f"final_{key}": value for key, value in records[-1].items() if key != "time"})
    (directory / "case_row.json").write_text(json.dumps(_json_safe(row), indent=2, allow_nan=False), encoding="utf-8")
    with (directory / "checkpoints.csv").open("w", newline="", encoding="utf-8") as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(_json_safe(records))
    return row


def compare_variants(a_records: list[dict[str, float]], b_records: list[dict[str, float]]) -> dict[str, object]:
    """Apply the predeclared paired causal gate; it never authorizes q_at work."""

    if not a_records or not b_records:
        raise ValueError("both variants require at least one diagnostic checkpoint")
    a_times = [float(record["time"]) for record in a_records]
    b_times = [float(record["time"]) for record in b_records]
    if a_times != b_times:
        raise ValueError("A and B must have identical physical-time checkpoints")
    late_start = len(a_records) // 2
    late_a = a_records[late_start:]
    late_b = b_records[late_start:]
    required_count = int(np.ceil(SUSTAINED_FRACTION * len(late_a)))
    a_width = float(np.median([float(record["shock_thickness"]) for record in late_a]))
    b_width = float(np.median([float(record["shock_thickness"]) for record in late_b]))
    sharper = bool(np.isfinite(a_width) and np.isfinite(b_width) and b_width <= LATE_TIME_SHARPNESS_RATIO * a_width)
    degraded: list[str] = []
    evidence: dict[str, dict[str, object]] = {}
    for metric in STABILITY_METRICS:
        a_values = np.asarray([float(record[metric]) for record in late_a])
        b_values = np.asarray([float(record[metric]) for record in late_b])
        threshold = np.maximum(LATE_TIME_DEGRADATION_RATIO * a_values, a_values + 1.0e-12)
        count = int(np.count_nonzero(b_values > threshold))
        sustained = bool(count >= required_count)
        if sustained:
            degraded.append(metric)
        evidence[metric] = {"late_checkpoint_count": len(late_a), "degraded_checkpoint_count": count, "sustained": sustained}
    passed = sharper and len(degraded) >= MIN_DEGRADED_METRICS
    return {
        "causal_gate_status": "CAUSAL_GATE_PASSED" if passed else "NEGATIVE_OR_AMBIGUOUS_STOP",
        "q_at_scan_permitted": False,
        "a_b_identical_checkpoint_times": a_times,
        "late_time_start": a_times[late_start],
        "late_median_shock_thickness_a": a_width,
        "late_median_shock_thickness_b": b_width,
        "sharper_normal_shock": sharper,
        "sustained_degraded_metrics": degraded,
        "stability_metric_evidence": evidence,
        "criteria": {
            "late_time_sharpness_ratio": LATE_TIME_SHARPNESS_RATIO,
            "late_time_degradation_ratio": LATE_TIME_DEGRADATION_RATIO,
            "sustained_fraction": SUSTAINED_FRACTION,
            "minimum_degraded_metrics": MIN_DEGRADED_METRICS,
            "interpretation": "B must be at least 5% thinner and at least three transverse metrics must exceed A by 25% at 75% of latter-half common checkpoints.",
        },
    }


def _load_records(directory: Path) -> list[dict[str, float]]:
    return [json.loads(line) for line in (directory / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()]


def _write_comparison_plots(root: Path, a_records: list[dict[str, float]], b_records: list[dict[str, float]]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = [float(record["time"]) for record in a_records]
    paths: list[str] = []
    figure, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True, constrained_layout=True)
    for axis, metric in zip(axes.flat, STABILITY_METRICS, strict=False):
        axis.plot(times, [record[metric] for record in a_records], label="A: q_aa=13.2")
        axis.plot(times, [record[metric] for record in b_records], label="B: q_aa=3.96")
        axis.set_ylabel(metric)
        axis.grid(alpha=0.25)
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=8)
    axes.flat[-2].set_xlabel("physical time")
    path = root / "transverse_stability_trends.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    paths.append(path.name)

    figure, axis = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    axis.plot(times, [record["shock_thickness"] for record in a_records], label="A: q_aa=13.2")
    axis.plot(times, [record["shock_thickness"] for record in b_records], label="B: q_aa=3.96")
    axis.set(xlabel="physical time", ylabel="mean density 10%-90% width")
    axis.grid(alpha=0.25)
    axis.legend()
    path = root / "shock_thickness_vs_time.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    paths.append(path.name)
    return paths


def run_comparison(output_directory: Path) -> dict[str, object]:
    """Execute only the frozen A/B comparison and persist the mandatory stop decision."""

    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=False)
    rows = [run_variant(name, q_aa, root) for name, q_aa in VARIANTS.items()]
    a_records = _load_records(root / "A_original")
    b_records = _load_records(root / "B_reduced_qaa")
    decision = compare_variants(a_records, b_records)
    plots = _write_comparison_plots(root, a_records, b_records)
    manifest = {
        "protocol": "Quirk-type periodic odd-even v1.0",
        "physics": {"gamma": 1.4, "mach": MACH, "right_going_shock": True},
        "domain": {"x": XLIM, "y": YLIM, "nx": NX, "ny": NY},
        "boundaries": {"x_left": "exact_post_shock_inflow", "x_right": "pre_shock_outflow", "y": "periodic"},
        "perturbation": {"epsilon": EPSILON, "pattern": "(-1)^j", "cartesian_analogue": "volume-fraction interface cell average", "discrete_state_changed": True},
        "time_integration": {"scheme": "SSP-RK3", "nominal_cfl": NOMINAL_CFL, "controller": "existing positivity backtrack: 0.5 rejection, 1.25 accepted growth, max 20 rejections", "final_time": FINAL_TIME, "outlet_guard_mean_shock_position": OUTLET_GUARD_POSITION, "checkpoint_times": CHECKPOINT_TIMES},
        "variants": rows,
        "decision": decision,
        "plots": plots,
        "forbidden_work_not_run": ["q_at activation", "q_at scan", "Double Mach", "Cylinder", "other benchmarks"],
    }
    (root / "manifest.json").write_text(json.dumps(_json_safe(manifest), indent=2, allow_nan=False), encoding="utf-8")
    (root / "causal_decision.json").write_text(json.dumps(_json_safe(decision), indent=2, allow_nan=False), encoding="utf-8")
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(_json_safe(rows))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/quirk_periodic_odd_even_v1"))
    args = parser.parse_args(argv)
    run_comparison(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
