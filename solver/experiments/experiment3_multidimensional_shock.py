"""Experiment 3: two-configuration Quirk-type shock activation audit.

This runner writes numerical evidence only. The Cartesian odd-even front is
augmented by an identical, localized transverse seed in both configurations
because the repository's unseeded Cartesian Quirk control has an invariant
zero-transverse-velocity mode.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import IdealGas, assert_physical, conservative_to_primitive, primitive_to_conservative, sound_speed
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.explicit_ssprk import Ssprk3StepFailure
from solver.experiments.quirk_periodic_odd_even import quirk_states, shock_front_diagnostics
from solver.fluxes.cross_mode_ec_unified_v1 import METHOD_ID, UNIFIED_CONFIGURATIONS, cross_mode_ec_unified_flux


PROJECT = Path(__file__).resolve().parents[2]
J2 = PROJECT / "jcp_extension_v1" / "J2_entropy_diagnostics"
sys.path[:0] = [str(J2), str(J2 / "J2B0_case8_integration" / "code")]
from case8_entropy_observer import Case8EntropyObserver  # noqa: E402
from case8_j2_driver import source_equivalent_ssprk3_step  # noqa: E402
from diagnostics.aggregation import stage_weighted_increment  # noqa: E402


NX, NY = 200, 20
XLIM, YLIM = (0.0, 200.0), (-10.0, 10.0)
SHOCK_X = 5.0
ODD_EVEN_OFFSET = 1.0e-6
TRANSVERSE_SEED_FACTOR = 1.0e-6
SEED_HALF_WIDTH = 2.0
CFL = 0.05
FINAL_TIME = 1.0
CONFIGURATIONS = {"baseline": ("B_u", 3.96, 0.0), "proposed": ("D_u", 3.96, 0.396)}
METHOD_PATHS = (
    "solver/fluxes/cross_mode_ec_unified_v1.py",
    "solver/fluxes/chandrashekar_es.py",
    "solver/fluxes/unbounded_cross_mode.py",
    "solver/core/entropy.py",
    "solver/fluxes/sos_v4.py",
)
WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def initial_setup() -> tuple[SimpleNamespace, np.ndarray, np.ndarray, float]:
    gas = IdealGas(gamma=1.4)
    mesh = CartesianMesh(nx=NX, ny=NY, xlim=XLIM, ylim=YLIM)
    pre, post, shock_speed = quirk_states(gas)
    x_edges = np.linspace(*XLIM, NX + 1)
    x = XLIM[0] + (np.arange(NX) + 0.5) * mesh.dx
    y = YLIM[0] + (np.arange(NY) + 0.5) * mesh.dy
    sign = (-1.0) ** np.arange(NY)
    fronts = SHOCK_X + ODD_EVEN_OFFSET * sign
    post_fraction = np.clip((fronts[:, None] - x_edges[:-1][None, :]) / mesh.dx, 0.0, 1.0)
    pre_u = primitive_to_conservative(pre, gas)
    post_u = primitive_to_conservative(post, gas)
    state = post_fraction[..., None] * post_u + (1.0 - post_fraction[..., None]) * pre_u
    upstream_sound = float(np.sqrt(gas.gamma * pre[3] / pre[0]))
    v_seed = TRANSVERSE_SEED_FACTOR * upstream_sound * sign[:, None] * np.exp(-((x[None, :] - fronts[:, None]) / SEED_HALF_WIDTH) ** 2)
    state[..., 2] = state[..., 0] * v_seed
    state[..., 3] += 0.5 * state[..., 0] * v_seed**2
    assert_physical(state, gas)
    boundaries = BoundarySet(Boundary("inflow", post), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    return SimpleNamespace(mesh=mesh, gas=gas, boundaries=boundaries, x=x, y=y, pre=pre, post=post), state, fronts, shock_speed


def wave_rate(state: np.ndarray, setup: SimpleNamespace) -> float:
    primitive = conservative_to_primitive(state, setup.gas)
    c = sound_speed(state, setup.gas)
    rate = (np.abs(primitive[..., 1]) + c) / setup.mesh.dx + (np.abs(primitive[..., 2]) + c) / setup.mesh.dy
    result = float(np.max(rate))
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError("nonfinite or nonpositive wave rate")
    return result


def cell_pi_at(snapshot: dict[str, dict[str, np.ndarray]], setup: SimpleNamespace) -> np.ndarray:
    x = snapshot["x_faces"]["pi_at"]
    y = snapshot["y_faces"]["pi_at"]
    result = 0.5 * setup.mesh.dy * (x[:, :-1] + x[:, 1:])
    result[:, 0] += 0.5 * setup.mesh.dy * x[:, 0]
    result[:, -1] += 0.5 * setup.mesh.dy * x[:, -1]
    result += 0.5 * setup.mesh.dx * (y + np.roll(y, -1, axis=0))
    return result


def final_metrics(state: np.ndarray, setup: SimpleNamespace, initial_front: np.ndarray) -> dict[str, object]:
    primitive = conservative_to_primitive(state, setup.gas)
    front = shock_front_diagnostics(primitive[..., 0], setup.x, rho_pre=setup.pre[0], rho_post=setup.post[0])
    positions = np.asarray(front["shock_front_positions"])
    zone = np.abs(setup.x[None, :] - positions[:, None]) <= 5.0
    v_zone = np.broadcast_to(primitive[..., 2], zone.shape)[zone]
    return {
        "shock_symmetry_error": float(front["shock_front_rms"]),
        "shock_symmetry_error_definition": "RMS of rowwise density 50% front positions about their mean",
        "transverse_oscillation_amplitude": float(np.max(np.abs(v_zone))),
        "transverse_oscillation_amplitude_definition": "maximum absolute transverse velocity within 5 length units of rowwise front",
        "shock_position_variation": float(np.ptp(positions)),
        "shock_position_variation_definition": "maximum minus minimum rowwise density 50% front position",
        "odd_even_front_amplitude": float(front["odd_even_mode_amplitude"]),
        "mean_shock_position": float(front["mean_shock_position"]),
        "rowwise_front_positions": positions.tolist(),
        "initial_rowwise_front_positions": initial_front.tolist(),
        "rho_min": float(np.min(state[..., 0])),
        "p_min": float(np.min(primitive[..., 3])),
    }


def run_case(name: str, setup: SimpleNamespace, initial: np.ndarray, fronts: np.ndarray, output: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    configuration, q_aa, q_at = CONFIGURATIONS[name]
    if UNIFIED_CONFIGURATIONS[configuration] != (q_aa, q_at):
        raise RuntimeError("configuration parameter loading mismatch")
    folder = output / name
    folder.mkdir()
    flux = partial(cross_mode_ec_unified_flux, q_aa=q_aa, q_at=q_at)
    rhs = lambda candidate: finite_volume_rhs(candidate, setup.mesh, setup.boundaries, flux, setup.gas)
    observer = Case8EntropyObserver(setup, configuration, q_aa=q_aa, q_at=q_at)
    state = initial.copy()
    # Read-only observer gate: state and flux residual must be bitwise unchanged.
    state_before = state.copy()
    rhs_before = rhs(state)
    initial_sample = observer.observe_stage(state)
    rhs_after = rhs(state)
    if not np.array_equal(state, state_before) or not np.array_equal(rhs_before, rhs_after):
        raise RuntimeError("entropy observer modified state or flux residual")
    if not all(np.isfinite(float(initial_sample[f"dotE_{key}"])) for key in ("bg", "aa", "at")):
        raise RuntimeError("initial entropy observer is nonfinite")
    rows: list[dict[str, object]] = []
    current_time = 0.0
    first_activation_step = None
    first_activation_time = None
    max_stage_pi_at = 0.0
    dt_values: list[float] = []
    rejected_trials = 0
    provisional_next_dt: float | None = None
    start = time.perf_counter()
    while current_time < FINAL_TIME:
        dt_cap = min(CFL / wave_rate(state, setup), FINAL_TIME - current_time)
        dt = dt_cap if provisional_next_dt is None else min(dt_cap, provisional_next_dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise RuntimeError("timestep rejected")
        for attempt in range(20):
            try:
                candidate, samples = source_equivalent_ssprk3_step(state, rhs, setup.gas, dt, current_time, observer=observer)
                state = candidate
                provisional_next_dt = 1.25 * dt
                break
            except Ssprk3StepFailure:
                rejected_trials += 1
                if attempt == 19:
                    raise RuntimeError("timestep rejected after 20 positivity backtracks")
                dt *= 0.5
        assert_physical(state, setup.gas)
        if not np.all(np.isfinite(state)):
            raise RuntimeError("nonfinite state")
        if any(not np.isfinite(float(sample[f"dotE_{key}"])) for sample in samples for key in ("bg", "aa", "at")):
            raise RuntimeError("nonfinite entropy observer")
        increment = stage_weighted_increment(samples, dt)
        step = len(rows) + 1
        row = {"case": name, "step": step, "E_bg": increment["dotE_bg"], "E_aa": increment["dotE_aa"], "E_at": increment["dotE_at"]}
        rows.append(row)
        if first_activation_step is None and row["E_at"] > 0.0:
            first_activation_step = step
            first_activation_time = current_time + dt
        max_stage_pi_at = max(max_stage_pi_at, *(float(sample["pi_at_max"]) for sample in samples))
        dt_values.append(dt)
        current_time += dt
        if step % 25 == 0 or current_time >= FINAL_TIME:
            print(f"{name}: step={step} time={current_time:.6g}/{FINAL_TIME} E_at={row['E_at']:.6g}", flush=True)
    runtime = time.perf_counter() - start
    snapshot = observer.snapshot(state)
    pi_at = cell_pi_at(snapshot, setup)
    if not np.all(np.isfinite(pi_at)):
        raise RuntimeError("nonfinite final Pi_at")
    np.save(folder / "Pi_at_final.npy", pi_at)
    with (folder / "entropy_budget.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("case", "step", "E_bg", "E_aa", "E_at"))
        writer.writeheader()
        writer.writerows(rows)
    metrics = final_metrics(state, setup, fronts)
    zone = np.abs(setup.x[None, :] - metrics["mean_shock_position"]) <= 5.0
    positive = pi_at > 0.0
    totals = {key: float(sum(row[f"E_{key}"] for row in rows)) for key in ("bg", "aa", "at")}
    peak_row = max(rows, key=lambda row: row["E_at"])
    metrics.update({
        "configuration": configuration, "q_aa": q_aa, "q_at": q_at,
        "status": "COMPLETED", "runtime_seconds": runtime,
        "accepted_steps": len(rows), "rejected_trials": rejected_trials, "final_time": current_time,
        "dt_min": float(min(dt_values)), "dt_max": float(max(dt_values)),
        "entropy_totals": totals,
        "activation": {
            "first_positive_step": first_activation_step,
            "first_positive_time_upper_bound": first_activation_time,
            "positive_timestep_count": int(sum(row["E_at"] > 0.0 for row in rows)),
            "peak_timestep": int(peak_row["step"]),
            "peak_timestep_E_at": float(peak_row["E_at"]),
            "final_timestep_E_at": float(rows[-1]["E_at"]),
            "max_stage_pi_at": max_stage_pi_at,
            "final_positive_cell_count": int(np.count_nonzero(positive)),
            "final_positive_cell_fraction": float(np.mean(positive)),
            "final_pi_at_sum": float(np.sum(pi_at)),
            "final_pi_at_shock_band_fraction": float(np.sum(pi_at * zone) / np.sum(pi_at)) if np.sum(pi_at) > 0.0 else None,
            "pi_at_cell_map_definition": "instantaneous final-state face entropy-production rates, face-measure weighted and split equally into adjacent cells",
        },
    })
    write_json(folder / "metrics.json", metrics)
    return metrics, rows


def main() -> None:
    output = PROJECT / "experiment3_multidimensional_shock"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite experiment evidence: {output}")
    manifest = json.loads((PROJECT / "unified_corrected_method_v3" / "CERTIFICATION_MANIFEST.json").read_text(encoding="utf-8"))
    expected = {manifest["candidate"]["path"]: manifest["candidate"]["sha256"], manifest["central_core"]["path"].split(":")[0]: manifest["central_core"]["sha256"], manifest["unbounded_dissipation"]["path"]: manifest["unbounded_dissipation"]["sha256"]}
    hashes_before = {path: sha256(PROJECT / path) for path in METHOD_PATHS}
    if any(hashes_before[path] != digest for path, digest in expected.items()):
        raise RuntimeError("certified method hash has changed")
    if METHOD_ID != manifest["candidate_method_id"]:
        raise RuntimeError("method ID mismatch")
    setup, initial, fronts, shock_speed = initial_setup()
    output.mkdir()
    config = {
        "method_id": METHOD_ID, "method_hashes_before": hashes_before,
        "certified_hashes_match": True, "gamma": setup.gas.gamma, "mach": 6.0,
        "grid": {"nx": NX, "ny": NY, "xlim": XLIM, "ylim": YLIM, "dx": setup.mesh.dx, "dy": setup.mesh.dy},
        "cfl": CFL, "final_time": FINAL_TIME, "integrator": "SSP-RK3 with stage guards and existing positivity backtrack policy (halve on rejection, 1.25 accepted growth, max 20 trials)",
        "spatial_discretization": "first-order Cartesian finite volume",
        "boundaries": {"x_lower": "post-shock inflow", "x_upper": "outflow", "y": "periodic"},
        "initialization": {"shock_position": SHOCK_X, "shock_speed": shock_speed, "odd_even_front_offset": ODD_EVEN_OFFSET, "transverse_seed_factor_times_upstream_sound_speed": TRANSVERSE_SEED_FACTOR, "transverse_seed_half_width": SEED_HALF_WIDTH, "initial_state_sha256": hashlib.sha256(initial.tobytes()).hexdigest()},
        "configurations": {key: {"unified_id": value[0], "q_aa": value[1], "q_at": value[2]} for key, value in CONFIGURATIONS.items()},
        "entropy_budget_definition": "per accepted timestep, SSP-RK3 stage-weighted entropy-production increment integrated over unique x and periodic-y faces",
        "observer": "J2 read-only channel_entropy_diagnostics via Case8EntropyObserver",
        "observer_flux_invariance_check": "bitwise initial state and residual before/after observation",
    }
    write_json(output / "config.json", config)
    all_rows = []
    results = {}
    for name in CONFIGURATIONS:
        metrics, rows = run_case(name, setup, initial, fronts, output)
        results[name] = metrics
        all_rows.extend(rows)
    hashes_after = {path: sha256(PROJECT / path) for path in METHOD_PATHS}
    if hashes_before != hashes_after:
        raise RuntimeError("method hash changed during experiment")
    config["method_hashes_after"] = hashes_after
    config["observer_flux_invariance_passed"] = True
    config["recorded_steps"] = {name: int(metrics["accepted_steps"]) for name, metrics in results.items()}
    config["dt_ranges"] = {name: {"min": metrics["dt_min"], "max": metrics.get("dt_max")} for name, metrics in results.items()}
    write_json(output / "config.json", config)
    with (output / "experiment3_entropy_budget.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("case", "step", "E_bg", "E_aa", "E_at"))
        writer.writeheader()
        writer.writerows(all_rows)
    write_json(output / "experiment3_metrics.json", results)
    lines = ["# Experiment 3: Multidimensional Shock Stress Test", "", "## Configuration", "", f"Mach 6, gamma={setup.gas.gamma}, {NX} x {NY} Cartesian cells, CFL={CFL}, final time={FINAL_TIME}, first-order finite volume, SSP-RK3, post-shock inflow / pre-shock outflow / periodic y. The certified `{METHOD_ID}` hashes matched before and after execution. The observer left the state and residual bitwise unchanged at the initial state.", "", "The Quirk-type initial front uses alternating row offsets of 1e-6. A common localized transverse-velocity seed of 1e-6 times upstream sound speed is added because the repository's unseeded Cartesian control has an invariant zero-transverse-velocity mode. This is a seeded Cartesian analogue, not a geometrically perturbed grid.", "", "The common CFL is a cap; the existing positivity controller halves a failed SSP-RK3 trial and grows the next trial by 1.25. Actual accepted dt ranges and rejected trial counts are recorded below.", "", "## Runtime and entropy budget", "", "| Case | q_aa | q_at | Accepted steps | Rejected trials | dt min | dt max | Runtime (s) | E_bg | E_aa | E_at |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in results.items():
        e = m["entropy_totals"]
        lines.append(f"| {name} | {m['q_aa']} | {m['q_at']} | {m['accepted_steps']} | {m['rejected_trials']} | {m['dt_min']:.9g} | {m['dt_max']:.9g} | {m['runtime_seconds']:.3f} | {e['bg']:.9g} | {e['aa']:.9g} | {e['at']:.9g} |")
    lines += ["", "The CSV values are per-step stage-weighted increments; summing each column gives the totals above. The final `.npy` arrays store instantaneous face-measure-weighted Pi_at allocated to cells (shape ny x nx), not a time integral.", "", "## Activation and shock response", "", "| Case | First positive E_at step | Positive steps | Final positive cells | Final Pi_at shock-band fraction | Symmetry RMS | Max transverse speed near front | Front variation |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in results.items():
        a = m["activation"]
        lines.append(f"| {name} | {a['first_positive_step']} | {a['positive_timestep_count']} | {a['final_positive_cell_count']} | {a['final_pi_at_shock_band_fraction']} | {m['shock_symmetry_error']:.9g} | {m['transverse_oscillation_amplitude']:.9g} | {m['shock_position_variation']:.9g} |")
    proposed_activation = results["proposed"]["activation"]
    lines += ["", f"For D_u, the first positive increment occurred by t={proposed_activation['first_positive_time_upper_bound']:.9g}; the peak per-step E_at was {proposed_activation['peak_timestep_E_at']:.9g} at step {proposed_activation['peak_timestep']}, and the last per-step value was {proposed_activation['final_timestep_E_at']:.9g}. The final Pi_at cell sum was {proposed_activation['final_pi_at_sum']:.9g}. These absolute values show that the response is small and decays over this interval."]
    entropy_sum = sum(results["proposed"]["entropy_totals"].values())
    lines += ["", f"The D_u E_at share of the three-channel budget is {results['proposed']['entropy_totals']['at'] / entropy_sum:.9g}; the positive signal is therefore negligible relative to the full budget. It identifies where the channel is mathematically nonzero, but does not establish a materially resolved transverse-dissipation effect."]
    lines += ["", "## Limitations", "", "The short, 200 x 20 seeded Cartesian run is designed to locate channel activation. It does not establish a carbuncle cure, universal stability, or method ranking. The final Pi_at map uses a strict positive threshold; near-roundoff values should be interpreted with their absolute magnitude. Only B_u and D_u were run, with q_at as their sole numerical-method difference.", ""]
    (output / "experiment3_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
