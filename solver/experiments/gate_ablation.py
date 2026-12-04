"""Case 8 gate ablation with the frozen J2 stage-weighted entropy budget."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np

from solver.cases.flagship_cross_modal_case8 import initial_setup, locked_protocol
from solver.core.boundary import with_ghost_cells
from solver.core.entropy import entropy_variables
from solver.core.euler import conservative_to_primitive
from solver.core.finite_volume import finite_volume_rhs
from solver.experiments.baseline_case8_production import checkpoint_diagnostics
from solver.fluxes.common import normalised_normal
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux, cross_mode_ec_unified_flux_with_diagnostics
from solver.fluxes.sos_v4 import sos_v4_entropy_metric


PROJECT = Path(__file__).resolve().parents[2]
J2 = PROJECT / "jcp_extension_v1" / "J2_entropy_diagnostics"
sys.path[:0] = [str(J2), str(J2 / "J2B0_case8_integration" / "code")]
from diagnostics.aggregation import stage_weighted_increment  # noqa: E402
from diagnostics.channel_entropy_diagnostics import compute_channel_entropy_diagnostics  # noqa: E402
from case8_j2_driver import source_equivalent_ssprk3_step  # noqa: E402

GATES = ("acoustic", "ungated", "pressure")
SWEEP = (0.05, 0.1, 0.2, 0.4, 0.8)
Q_AA = 3.96
PRESSURE_EPS = 1.0e-14
WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)


def gate_value(gate: str, left: np.ndarray, right: np.ndarray, gas: object, acoustic_j: np.ndarray) -> np.ndarray:
    if gate == "acoustic":
        return np.asarray(acoustic_j)
    if gate == "ungated":
        return np.ones_like(acoustic_j)
    if gate == "pressure":
        p_l = conservative_to_primitive(left, gas)[..., 3]
        p_r = conservative_to_primitive(right, gas)[..., 3]
        return np.abs(p_r - p_l) / (p_r + p_l + PRESSURE_EPS)
    raise ValueError(gate)


def gate_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: object, *, gate: str, q_at: float) -> np.ndarray:
    if gate == "acoustic":
        return cross_mode_ec_unified_flux(left, right, normal, gas, q_aa=Q_AA, q_at=q_at)
    base, diagnostics = cross_mode_ec_unified_flux_with_diagnostics(left, right, normal, gas, q_aa=Q_AA, q_at=0.0)
    unit = normalised_normal(normal)
    primitive_l = conservative_to_primitive(left, gas)
    primitive_r = conservative_to_primitive(right, gas)
    mean = 0.5 * (primitive_l + primitive_r)
    sound = np.sqrt(gas.gamma * mean[..., 3] / mean[..., 0])
    metric = sos_v4_entropy_metric(left, right, gas)
    tangent = np.zeros(np.shape(sound) + (4,), dtype=float)
    tangent[..., 1] = -unit[..., 1]
    tangent[..., 2] = unit[..., 0]
    vector = np.sqrt(sound)[..., None] * np.einsum("...ij,...j->...i", metric, tangent)
    jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    scalar = np.einsum("...i,...i->...", vector, jump)
    gain = q_at * gate_value(gate, left, right, gas, np.asarray(diagnostics["jump_scale"]))
    return base - 0.5 * gain[..., None] * scalar[..., None] * vector


class GateObserver:
    """Same unique-face traversal and RK-stage weights as the J2 Case 8 observer."""

    def __init__(self, setup: object, gate: str, q_at: float, save_map: bool):
        self.setup, self.gate, self.q_at, self.save_map = setup, gate, q_at, save_map
        self.stage_maps: list[np.ndarray] = []

    def _face(self, left: np.ndarray, right: np.ndarray, normal: np.ndarray) -> dict[str, np.ndarray]:
        base = compute_channel_entropy_diagnostics(left, right, normal, self.setup.gas, q_aa=Q_AA, q_at=0.0, lightweight=True)
        gain = gate_value(self.gate, left, right, self.setup.gas, np.asarray(base["J"]))
        pi_at = 0.5 * self.q_at * gain * np.asarray(base["pt_z_norm2"])
        return {"pi_bg": np.asarray(base["pi_bg"]), "pi_aa": np.asarray(base["pi_aa"]), "pi_at": pi_at}

    def observe_stage(self, state: np.ndarray) -> dict[str, float]:
        ghost = with_ghost_cells(state, self.setup.boundaries, self.setup.gas)
        x = self._face(ghost[1:-1, :-1], ghost[1:-1, 1:], np.array([1.0, 0.0]))
        y = self._face(ghost[:-2, 1:-1], ghost[1:-1, 1:-1], np.array([0.0, 1.0]))
        dx, dy = self.setup.mesh.dx, self.setup.mesh.dy
        rates = {f"dotE_{channel}": float(dy * np.sum(x[f"pi_{channel}"]) + dx * np.sum(y[f"pi_{channel}"])) for channel in ("bg", "aa", "at")}
        rates["dotE_total"] = sum(rates.values())
        if self.save_map:
            # Cell allocation retains full x-boundary faces and splits interior faces.
            cell = dy * (0.5 * x["pi_at"][:, :-1] + 0.5 * x["pi_at"][:, 1:])
            cell[:, 0] += 0.5 * dy * x["pi_at"][:, 0]
            cell[:, -1] += 0.5 * dy * x["pi_at"][:, -1]
            cell += 0.5 * dx * (y["pi_at"] + np.roll(y["pi_at"], -1, axis=0))
            self.stage_maps.append(cell)
        return rates


def run_case(gate: str, q_at: float, *, save_map: bool = False, steps: int | None = None) -> dict[str, object]:
    if gate not in GATES or not np.isfinite(q_at) or q_at < 0:
        raise ValueError("invalid gate or q_at")
    setup, protocol = initial_setup(), locked_protocol()
    count = int(protocol["steps"] if steps is None else steps)
    dt = float(protocol["dt"])
    flux = partial(gate_flux, gate=gate, q_at=q_at)
    rhs = lambda state: finite_volume_rhs(state, setup.mesh, setup.boundaries, flux, setup.gas)
    observer = GateObserver(setup, gate, q_at, save_map)
    state = np.array(setup.state, copy=True)
    totals = {f"E_{name}": 0.0 for name in ("bg", "aa", "at", "total")}
    cell_map = np.zeros(state.shape[:2]) if save_map else None
    for step in range(count):
        observer.stage_maps.clear()
        state, samples = source_equivalent_ssprk3_step(state, rhs, setup.gas, dt, step * dt, observer=observer)
        increments = stage_weighted_increment(samples, dt)
        for name in ("bg", "aa", "at", "total"):
            totals[f"E_{name}"] += increments[f"dotE_{name}"]
        if cell_map is not None:
            cell_map += dt * sum(weight * face for weight, face in zip(WEIGHTS, observer.stage_maps))
        if (step + 1) % 100 == 0 or step + 1 == count:
            print(f"{gate} q_at={q_at:.8g} step={step + 1}/{count} E_at={totals['E_at']:.9g}", flush=True)
    if abs(totals["E_total"] - sum(totals[f"E_{x}"] for x in ("bg", "aa", "at"))) > 3e-11:
        raise RuntimeError("channel additivity failed")
    if cell_map is not None and abs(float(cell_map.sum()) - totals["E_at"]) > 3e-11:
        raise RuntimeError("cell map does not integrate to E_at")
    metrics, _ = checkpoint_diagnostics(state, setup, flux, step=count, time=count * dt)
    result = {"gate": gate, "q_at": q_at, **totals, "f_at": totals["E_at"] / totals["E_total"],
              "width": metrics["front_width_mean"], "RMS": metrics["front_rms"], "HF": metrics["front_high_k_energy"],
              "accepted_steps": count, "final_time": count * dt}
    if cell_map is not None:
        result["Pi_at"] = cell_map
    return result


def write_csv(path: Path, rows: list[dict[str, object]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_record(path: Path, result: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: value for key, value in result.items() if key != "Pi_at"}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def cached_run(root: Path, gate: str, q_at: float, *, save_map: bool = False) -> dict[str, object]:
    name = f"{gate}_{q_at:.12g}".replace(".", "p")
    record = root / "calibration" / "cache" / f"{name}.json"
    map_path = record.with_suffix(".npy")
    if record.is_file() and map_path.is_file():
        result = json.loads(record.read_text(encoding="utf-8"))
        if save_map:
            result["Pi_at"] = np.load(map_path)
        return result
    result = run_case(gate, q_at, save_map=True)
    save_record(record, result)
    np.save(map_path, result["Pi_at"])
    if not save_map:
        result.pop("Pi_at")
    return result


def select_match(rows: list[dict[str, object]], target: float) -> float:
    ordered = sorted(rows, key=lambda row: float(row["E_at"]))
    best = min(ordered, key=lambda row: abs(float(row["E_at"]) - target))
    if abs(float(best["E_at"]) / target - 1) <= 0.05:
        return float(best["q_at"])
    low = max((row for row in ordered if float(row["E_at"]) < target), key=lambda row: float(row["E_at"]), default=None)
    high = min((row for row in ordered if float(row["E_at"]) > target), key=lambda row: float(row["E_at"]), default=None)
    if low is None:
        low, high = ordered[0], ordered[1]
    elif high is None:
        low, high = ordered[-2], ordered[-1]
    slope = (float(high["E_at"]) - float(low["E_at"])) / (float(high["q_at"]) - float(low["q_at"]))
    return max(1e-8, float(low["q_at"]) + (target - float(low["E_at"])) / slope)


def prepare(root: Path) -> None:
    protocol = locked_protocol()
    for gate in GATES:
        config = root / "configs" / f"{gate}.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(f"case: Case8\nrun_id: Case8_{gate.capitalize()}\ngate: {gate}\nq_aa: {Q_AA}\nq_at: calibrated\ngrid: [128, 32]\nmach: 6\ncfl: 0.05\nfinal_time: 0.08\nintegrator: SSP-RK3\ndt: {protocol['dt']:.17g}\nsteps: {protocol['steps']}\npressure_epsilon: {PRESSURE_EPS:.17g}\nPi_at: cumulative stage-weighted cell allocation, integral equals E_at\n", encoding="utf-8")


def execute(root: Path) -> None:
    prepare(root)
    sweep_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(cached_run, root, gate, q_at): (gate, q_at) for gate in GATES for q_at in SWEEP}
        for future in as_completed(futures):
            sweep_rows.append(future.result())
            write_csv(root / "calibration" / "qat_sweep.csv", sweep_rows, ("gate", "q_at", "E_bg", "E_aa", "E_at", "E_total"))
    target = float(next(row["E_at"] for row in sweep_rows if row["gate"] == "acoustic" and row["q_at"] == 0.4))
    matched: dict[str, dict[str, float]] = {}
    for gate in GATES:
        rows = [row for row in sweep_rows if row["gate"] == gate]
        for _ in range(5):
            q_at = select_match(rows, target)
            result = cached_run(root, gate, q_at)
            rows.append(result)
            if abs(float(result["E_at"]) / target - 1) <= 0.05:
                matched[gate] = {"qat": float(result["q_at"]), "Eat": float(result["E_at"])}
                break
        else:
            raise RuntimeError(f"{gate} could not match E_at within 5%")
    (root / "calibration" / "matched_qat.json").write_text(json.dumps(matched, indent=2) + "\n", encoding="utf-8")
    for gate in GATES:
        config = root / "configs" / f"{gate}.yaml"
        config.write_text(config.read_text(encoding="utf-8").replace("q_at: calibrated", f"q_at: {matched[gate]['qat']:.17g}"), encoding="utf-8")
    summary = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(run_case, gate, matched[gate]["qat"], save_map=True): gate for gate in GATES}
        formal = {futures[future]: future.result() for future in as_completed(futures)}
    for gate in GATES:
        result = formal[gate]
        if abs(float(result["E_at"]) - matched[gate]["Eat"]) > 1e-11:
            raise RuntimeError(f"formal {gate} run did not reproduce calibration E_at")
        folder = root / "results" / gate
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "Pi_at.npy", result.pop("Pi_at"))
        write_csv(folder / "entropy.csv", [result], ("E_bg", "E_aa", "E_at", "E_total", "f_at"))
        write_csv(folder / "metrics.csv", [result], ("width", "RMS", "HF"))
        summary.append({"Gate": gate, "q_at": result["q_at"], "E_at": result["E_at"], "E_total": result["E_total"], "f_at": result["f_at"], "width": result["width"], "RMS": result["RMS"], "HF": result["HF"]})
    write_csv(root / "summary.csv", summary, ("Gate", "q_at", "E_at", "E_total", "f_at", "width", "RMS", "HF"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT / "experiments" / "gate_ablation")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--single-gate", choices=GATES)
    parser.add_argument("--single-qat", type=float)
    args = parser.parse_args()
    if args.smoke:
        print({key: value for key, value in run_case("acoustic", 0.4, steps=2).items() if key != "Pi_at"})
    elif args.single_gate is not None and args.single_qat is not None:
        print(cached_run(args.root, args.single_gate, args.single_qat))
    else:
        execute(args.root)


if __name__ == "__main__":
    main()
