"""Controlled transversely perturbed stationary planar shock q_at screen."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import IdealGas, conservative_to_primitive, pressure, primitive_to_conservative, sound_speed
from solver.core.entropy import entropy_variables
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.positivity_ssprk import backtrack_ssprk3_step
from solver.experiments.unbounded_variants import make_unbounded_method


MACH = 6.0
NX = 400
NY = 64
XLIM = (0.0, 1.0)
YLIM = (0.0, 1.0)
SHOCK_POSITION = 0.5
SHOCK_CELL = NX // 2
Q_AA = 3.96
MODE = 4
EPSILON_FACTOR = 1.0e-4
Q_AT_VALUES = (0.0, 0.396, 1.188, 3.96)
SHOCK_ZONE_HALF_WIDTH = 0.05
NOMINAL_CFL = 0.4
FINAL_TIME = 0.1
CHECKPOINT_TIMES = tuple(float(value) for value in np.arange(0.0, FINAL_TIME + 1.0e-12, 0.005))
EARLY_FIT_END = 0.025


@dataclass(frozen=True)
class InitialSetup:
    mesh: CartesianMesh
    gas: IdealGas
    pre: np.ndarray
    post: np.ndarray
    state: np.ndarray
    boundaries: BoundarySet
    epsilon: float


def initial_setup() -> InitialSetup:
    """Build the frozen pre-left/post-right stationary shock with sinusoidal post v."""

    gas = IdealGas()
    mesh = CartesianMesh(nx=NX, ny=NY, xlim=XLIM, ylim=YLIM)
    pre, post = normal_shock_states(MACH, gas)
    reference_sound_speed = float(np.sqrt(gas.gamma * pre[3] / pre[0]))
    epsilon = EPSILON_FACTOR * reference_sound_speed
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    post_by_y = np.broadcast_to(post, (mesh.ny, 4)).copy()
    post_by_y[:, 2] = epsilon * np.sin(2.0 * np.pi * MODE * y / (mesh.ylim[1] - mesh.ylim[0]))
    primitive = np.empty(mesh.shape + (4,))
    primitive[:, :SHOCK_CELL] = pre
    primitive[:, SHOCK_CELL:] = post_by_y[:, None, :]
    state = primitive_to_conservative(primitive, gas)
    boundaries = BoundarySet(Boundary("inflow", pre), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    return InitialSetup(mesh, gas, pre, post, state, boundaries, epsilon)


def _rhs(state: np.ndarray, setup: InitialSetup, q_at: float) -> np.ndarray:
    method = make_unbounded_method("controlled_transverse", q_aa=Q_AA, q_at=q_at)

    def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
        return method.flux_with_diagnostics(left, right, normal, gas)[0]

    return finite_volume_rhs(state, setup.mesh, setup.boundaries, flux, setup.gas)


def transverse_mode_amplitude(velocity: np.ndarray, y: np.ndarray, *, mode: int = MODE) -> float:
    """Return the absolute Fourier coefficient of the prescribed periodic mode."""

    velocity = np.asarray(velocity, dtype=float)
    y = np.asarray(y, dtype=float)
    if velocity.ndim != 2 or velocity.shape[0] != y.size:
        raise ValueError("velocity must have shape (ny, nx) with matching y")
    phase = np.exp(-2.0j * np.pi * int(mode) * y / (float(y[-1] - y[0]) + 1.0 / y.size))
    return float(abs(np.mean(np.mean(velocity, axis=1) * phase)))


def _crossings(x: np.ndarray, normalized: np.ndarray, threshold: float) -> list[float]:
    values = np.asarray(normalized, dtype=float) - float(threshold)
    crossings: list[float] = []
    for index in range(values.size - 1):
        left, right = values[index], values[index + 1]
        if left == 0.0:
            crossings.append(float(x[index]))
        if left * right < 0.0:
            crossings.append(float(x[index] - left * (x[index + 1] - x[index]) / (right - left)))
    if values.size and values[-1] == 0.0:
        crossings.append(float(x[-1]))
    return crossings


def nearest_local_crossing_pair(x: np.ndarray, normalized: np.ndarray) -> tuple[float, float]:
    """Select a local 10%-90% pair in the physically increasing/decreasing direction."""

    crossings_10 = _crossings(x, normalized, 0.1)
    crossings_90 = _crossings(x, normalized, 0.9)
    if not crossings_10:
        raise ValueError("missing 10% density crossing")
    if normalized[-1] >= normalized[0]:
        downstream = [value for value in crossings_90 if value >= crossings_10[0]]
        if not downstream:
            raise ValueError("missing downstream 90% density crossing")
        return crossings_10[0], downstream[0]
    upstream = [value for value in crossings_90 if value <= crossings_10[0]]
    if not upstream:
        raise ValueError("missing upstream 90% density crossing")
    return upstream[-1], crossings_10[0]


def _shock_zone_x_faces(setup: InitialSetup) -> np.ndarray:
    x_faces = setup.mesh.xlim[0] + np.arange(1, setup.mesh.nx) * setup.mesh.dx
    return np.abs(x_faces - SHOCK_POSITION) <= SHOCK_ZONE_HALF_WIDTH


def _interface_entropy_production(left: np.ndarray, right: np.ndarray, setup: InitialSetup, *, q_aa: float, q_at: float) -> np.ndarray:
    method = make_unbounded_method("budget", q_aa=q_aa, q_at=q_at)
    dissipation, _ = method.dissipation(left, right, np.array([1.0, 0.0]), setup.gas)
    jump = entropy_variables(right, setup.gas) - entropy_variables(left, setup.gas)
    return 0.5 * np.einsum("...i,...ij,...j->...", jump, dissipation, jump)


def modal_dissipation_budgets(state: np.ndarray, setup: InitialSetup, *, q_at: float) -> dict[str, float]:
    """Return shock-zone entropy-production budgets attributable to q_aa and q_at."""

    zone = _shock_zone_x_faces(setup)
    left = np.asarray(state)[:, :-1][:, zone]
    right = np.asarray(state)[:, 1:][:, zone]
    base = _interface_entropy_production(left, right, setup, q_aa=0.0, q_at=0.0)
    aa = _interface_entropy_production(left, right, setup, q_aa=Q_AA, q_at=0.0)
    full = _interface_entropy_production(left, right, setup, q_aa=Q_AA, q_at=q_at)
    return {
        "D_aa": float(np.sum(aa - base) * setup.mesh.dy),
        "D_at": float(np.sum(full - aa) * setup.mesh.dy),
    }


def qat_values() -> tuple[float, ...]:
    """Return exactly the four frozen q_at screen values."""

    return Q_AT_VALUES


def activation_gate() -> dict[str, float | bool]:
    """Verify the q_at channel is directly excited before time integration."""

    setup = initial_setup()
    left = setup.state[:, SHOCK_CELL - 1]
    right = setup.state[:, SHOCK_CELL]
    method = make_unbounded_method("activation", q_aa=Q_AA, q_at=0.0)
    _, diagnostics = method.dissipation(left, right, np.array([1.0, 0.0]), setup.gas)
    primitive_left = conservative_to_primitive(left, setup.gas)
    primitive_right = conservative_to_primitive(right, setup.gas)
    tangent_jump = np.abs(primitive_right[:, 2] - primitive_left[:, 2])
    chi_a = np.asarray(diagnostics["chi_hat"], dtype=float)
    rhs_zero = _rhs(setup.state, setup, 0.0)
    rhs_at = _rhs(setup.state, setup, Q_AA)
    rhs_difference = rhs_at[..., 2] - rhs_zero[..., 2]
    transverse_velocity = conservative_to_primitive(setup.state, setup.gas)[..., 2]
    dissipative_power = -float(np.sum(transverse_velocity * rhs_difference) * setup.mesh.dx * setup.mesh.dy)
    result: dict[str, float | bool] = {
        "max_chi_a": float(np.max(chi_a)),
        "max_pt_delta_v_norm": float(np.max(tangent_jump)),
        "max_chi_a_pt_delta_v_squared": float(np.max(chi_a * tangent_jump * tangent_jump)),
        "max_qat_rhs_transverse_momentum_difference": float(np.max(np.abs(rhs_difference))),
        "isolated_qat_dissipative_power": dissipative_power,
    }
    result["passed"] = bool(
        result["max_chi_a"] > 0.0
        and result["max_pt_delta_v_norm"] > 0.0
        and result["max_chi_a_pt_delta_v_squared"] > 0.0
        and result["max_qat_rhs_transverse_momentum_difference"] > 0.0
        and result["isolated_qat_dissipative_power"] > 0.0
    )
    return result


def _slug(value: float) -> str:
    return f"{value:g}".replace(".", "p")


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


def _shock_zone_cells(setup: InitialSetup) -> np.ndarray:
    x = setup.mesh.xlim[0] + (np.arange(setup.mesh.nx) + 0.5) * setup.mesh.dx
    return np.abs(x - SHOCK_POSITION) <= SHOCK_ZONE_HALF_WIDTH


def _wave_rate(state: np.ndarray, setup: InitialSetup) -> float:
    primitive = conservative_to_primitive(state, setup.gas)
    acoustic = sound_speed(state, setup.gas)
    return float(np.max((np.abs(primitive[..., 1]) + acoustic) / setup.mesh.dx + (np.abs(primitive[..., 2]) + acoustic) / setup.mesh.dy))


def _entropy_psd_metrics(state: np.ndarray, setup: InitialSetup, q_at: float) -> dict[str, float]:
    zone = _shock_zone_x_faces(setup)
    left = state[:, :-1][:, zone]
    right = state[:, 1:][:, zone]
    production = _interface_entropy_production(left, right, setup, q_aa=Q_AA, q_at=q_at)
    method = make_unbounded_method("entropy_psd", q_aa=Q_AA, q_at=q_at)
    _, diagnostics = method.dissipation(left, right, np.array([1.0, 0.0]), setup.gas)
    return {
        "minimum_interface_entropy_production": float(np.min(production)),
        "minimum_acoustic_psd_eigenvalue": float(np.min(np.asarray(diagnostics["acoustic_min_eigenvalue"]))),
    }


def _checkpoint(state: np.ndarray, setup: InitialSetup, *, q_at: float, time: float) -> dict[str, float]:
    primitive = conservative_to_primitive(state, setup.gas)
    x = setup.mesh.xlim[0] + (np.arange(setup.mesh.nx) + 0.5) * setup.mesh.dx
    y = setup.mesh.ylim[0] + (np.arange(setup.mesh.ny) + 0.5) * setup.mesh.dy
    normalized = (primitive[..., 0] - setup.pre[0]) / (setup.post[0] - setup.pre[0])
    pairs = [nearest_local_crossing_pair(x, row) for row in normalized]
    widths = np.asarray([abs(right - left) for left, right in pairs])
    front = np.asarray([0.5 * (left + right) for left, right in pairs])
    zone = _shock_zone_cells(setup)
    velocity = primitive[..., 2]
    budgets = modal_dissipation_budgets(state, setup, q_at=q_at)
    record = {
        "time": float(time),
        "A_t": transverse_mode_amplitude(velocity[:, zone], y),
        "max_abs_v_t": float(np.max(np.abs(velocity))),
        "transverse_kinetic_energy": float(np.sum(0.5 * state[..., 0] * velocity * velocity * zone[None, :]) * setup.mesh.dx * setup.mesh.dy),
        "shock_front_rms": float(np.sqrt(np.mean((front - np.mean(front)) ** 2))),
        "shock_thickness": float(np.mean(widths)),
        "rho_min": float(np.min(state[..., 0])),
        "p_min": float(np.min(pressure(state, setup.gas))),
        **budgets,
        **_entropy_psd_metrics(state, setup, q_at),
    }
    return record


def _fit_sigma(records: list[dict[str, float]]) -> float:
    early = [record for record in records if record["time"] <= EARLY_FIT_END and record["A_t"] > np.finfo(float).tiny]
    if len(early) < 2:
        return float("nan")
    return float(np.polyfit([record["time"] for record in early], np.log([record["A_t"] for record in early]), 1)[0])


def run_case(q_at: float, output_directory: Path) -> dict[str, object]:
    """Run one frozen q_at value with the common physical-time controller."""

    q_at = float(q_at)
    if q_at not in qat_values():
        raise ValueError("q_at must be one of the four frozen screen values")
    if CHECKPOINT_TIMES[0] != 0.0 or CHECKPOINT_TIMES[-1] != FINAL_TIME:
        raise ValueError("common checkpoint times must span the frozen final time")
    setup = initial_setup()
    state = np.array(setup.state, copy=True)
    directory = Path(output_directory) / f"qat_{_slug(q_at)}"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "checkpoints.jsonl").write_text("", encoding="utf-8")
    records: list[dict[str, float]] = []
    physical_time = 0.0
    provisional_next_dt: float | None = None
    rejected_trials = 0
    accepted_steps = 0
    effective_cfl: list[float] = []
    status = "COMPLETED"
    for target in CHECKPOINT_TIMES:
        while physical_time < target:
            rate = _wave_rate(state, setup)
            dt_cap = min(NOMINAL_CFL / rate, target - physical_time)
            dt_try = dt_cap if provisional_next_dt is None else min(dt_cap, provisional_next_dt)
            result = backtrack_ssprk3_step(state, lambda candidate: _rhs(candidate, setup, q_at), setup.gas, dt_cap, initial_dt_try=dt_try)
            rejected_trials += result.rejected_trials
            if not result.accepted:
                status = result.status
                break
            assert result.state is not None and result.accepted_dt is not None and result.provisional_next_dt is not None
            state = result.state
            physical_time += result.accepted_dt
            accepted_steps += 1
            provisional_next_dt = result.provisional_next_dt
            effective_cfl.append(result.accepted_dt * rate)
        if status != "COMPLETED":
            break
        physical_time = target
        try:
            record = _checkpoint(state, setup, q_at=q_at, time=physical_time)
        except (ValueError, FloatingPointError):
            status = "FAILED_DIAGNOSTIC"
            break
        records.append(record)
        with (directory / "checkpoints.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_json_safe(record), allow_nan=False) + "\n")
    sigma = _fit_sigma(records)
    row: dict[str, object] = {
        "q_aa": Q_AA,
        "q_at": q_at,
        "r_at": q_at / Q_AA,
        "status": status,
        "accepted_steps": accepted_steps,
        "rejected_trials": rejected_trials,
        "checkpoint_times": [record["time"] for record in records],
        "sigma": sigma,
        "minimum_effective_cfl": min(effective_cfl, default=float("nan")),
        "mean_effective_cfl": float(np.mean(effective_cfl)) if effective_cfl else float("nan"),
        "maximum_effective_cfl": max(effective_cfl, default=float("nan")),
        "case_directory": str(directory),
    }
    if records:
        row.update({f"final_{key}": value for key, value in records[-1].items() if key != "time"})
        dat_values = [record["D_at"] for record in records if record["A_t"] > 1.0e-14]
        row["D_at_positive_while_mode_present"] = bool(q_at == 0.0 or all(value > 0.0 for value in dat_values))
        row["D_at_decreases_from_initial"] = bool(q_at == 0.0 or records[-1]["D_at"] < records[0]["D_at"])
    (directory / "case_row.json").write_text(json.dumps(_json_safe(row), indent=2, allow_nan=False), encoding="utf-8")
    with (directory / "checkpoints.csv").open("w", newline="", encoding="utf-8") as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(_json_safe(records))
    return row


def assess_primary_success(rows: list[dict[str, object]]) -> dict[str, object]:
    """Evaluate the predeclared sigma/width outcome without selecting q_at."""

    ordered = sorted(rows, key=lambda row: float(row["q_at"]))
    baseline = ordered[0]
    sigma_zero = float(baseline["sigma"])
    width_zero = float(baseline["final_shock_thickness"])
    nonzero = ordered[1:]
    decrease = all(np.isfinite(float(row["sigma"])) and float(row["sigma"]) < sigma_zero for row in nonzero)
    monotonic = all(float(later["sigma"]) <= float(earlier["sigma"]) for earlier, later in zip(ordered, ordered[1:]))
    widths = {str(row["q_at"]): float(row["final_shock_thickness"]) / width_zero for row in ordered}
    width_preserved = all(abs(ratio - 1.0) <= 0.05 for ratio in widths.values())
    return {
        "systematic_sigma_decrease": bool(decrease and monotonic),
        "all_nonzero_sigma_below_sigma_zero": bool(decrease),
        "sigma_monotone_nonincreasing": bool(monotonic),
        "normal_width_preserved": bool(width_preserved),
        "width_ratio_to_qat_zero": widths,
        "selection": "No q_at_star is selected by this exploratory screen.",
    }


def _load_records(directory: Path) -> list[dict[str, float]]:
    return [json.loads(line) for line in (directory / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()]


def _write_plots(root: Path, rows: list[dict[str, object]]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = {float(row["q_at"]): _load_records(Path(str(row["case_directory"]))) for row in rows}
    labels = {0.0: "r_at=0", 0.396: "r_at=0.1", 1.188: "r_at=0.3", 3.96: "r_at=1"}
    paths: list[str] = []
    figure, axis = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    for q_at, series in records.items():
        axis.plot([row["time"] for row in series], [row["A_t"] for row in series], label=labels[q_at])
    axis.set(xlabel="physical time", ylabel="A_t")
    axis.legend()
    axis.grid(alpha=0.25)
    path = root / "transverse_mode_amplitude_vs_time.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    paths.append(path.name)

    figure, axis = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    for q_at, series in records.items():
        axis.plot([row["time"] for row in series], [row["D_aa"] for row in series], label=f"D_aa, {labels[q_at]}")
        if q_at > 0.0:
            axis.plot([row["time"] for row in series], [row["D_at"] for row in series], linestyle="--", label=f"D_at, {labels[q_at]}")
    axis.set(xlabel="physical time", ylabel="modal entropy-production budget")
    axis.legend(fontsize=7, ncol=2)
    axis.grid(alpha=0.25)
    path = root / "modal_dissipation_vs_time.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    paths.append(path.name)

    q_values = [float(row["q_at"]) for row in rows]
    figure, axis = plt.subplots(figsize=(6.0, 3.8), constrained_layout=True)
    axis.plot(q_values, [float(row["sigma"]) for row in rows], marker="o")
    axis.set(xlabel="q_at", ylabel="early-time sigma")
    axis.grid(alpha=0.25)
    path = root / "sigma_vs_qat.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    paths.append(path.name)

    figure, axis = plt.subplots(figsize=(6.0, 3.8), constrained_layout=True)
    axis.plot(q_values, [float(row["final_shock_thickness"]) for row in rows], marker="o")
    axis.set(xlabel="q_at", ylabel="corrected W10-90")
    axis.grid(alpha=0.25)
    path = root / "shock_width_vs_qat.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    paths.append(path.name)
    return paths


def run_screen(output_directory: Path) -> dict[str, object]:
    """Pass the activation gate, then run exactly the four frozen q_at cases."""

    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=False)
    gate = activation_gate()
    (root / "activation_gate.json").write_text(json.dumps(_json_safe(gate), indent=2, allow_nan=False), encoding="utf-8")
    if not bool(gate["passed"]):
        manifest = {"activation_gate": gate, "time_integration_run": False, "q_at_activated": False}
        (root / "manifest.json").write_text(json.dumps(_json_safe(manifest), indent=2), encoding="utf-8")
        return manifest
    rows = [run_case(q_at, root) for q_at in qat_values()]
    assessment = assess_primary_success(rows)
    plots = _write_plots(root, rows)
    with (root / "screen_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(_json_safe(rows))
    (root / "screen_summary.json").write_text(json.dumps(_json_safe({"rows": rows, "primary_success": assessment}), indent=2, allow_nan=False), encoding="utf-8")
    manifest = {
        "experiment": "controlled transversely perturbed stationary Mach-6 planar shock",
        "activation_gate": gate,
        "time_integration_run": True,
        "physics": {"gamma": 1.4, "mach": MACH, "stationary_entropy_increasing_shock": True, "pre_left_post_right": True},
        "mesh": {"nx": NX, "ny": NY, "xlim": XLIM, "ylim": YLIM},
        "boundaries": {"x_left": "exact_pre_shock_inflow", "x_right": "exact_post_shock_outflow", "y": "periodic"},
        "parameters": {"q_aa": Q_AA, "q_at": qat_values(), "r_at": (0.0, 0.1, 0.3, 1.0), "mode": MODE, "epsilon_factor": EPSILON_FACTOR},
        "time_integration": {"scheme": "SSP-RK3", "nominal_cfl": NOMINAL_CFL, "controller": "existing positivity backtrack: 0.5 rejection, 1.25 accepted growth, max 20 rejections", "final_time": FINAL_TIME, "checkpoints": CHECKPOINT_TIMES},
        "primary_success": assessment,
        "plots": plots,
        "forbidden_work_not_run": ["final q_at_star selection", "fine q_at scan", "Quirk continuation", "Double Mach", "later benchmarks"],
    }
    (root / "manifest.json").write_text(json.dumps(_json_safe(manifest), indent=2, allow_nan=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/controlled_transverse_planar_shock_qat"))
    args = parser.parse_args(argv)
    run_screen(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
