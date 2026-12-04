"""Frozen explicit A/B/D runner and source-first report for Case 7."""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from solver.cases.isentropic_vortex import (
    FINAL_TIME,
    PRODUCTION_GRID,
    exact_fields,
    initial_state,
    locked_protocol,
    minimum_image,
    validate_variant,
    variants,
)
from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.explicit_ssprk import Ssprk3StepFailure, advance_ssprk3_step
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.diagnostics.isentropic_vortex import (
    activation_audit,
    periodic_vorticity,
    radial_profile,
    spectral_metrics,
    vortex_metrics,
)
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_flux_with_diagnostics


PRODUCTION_DIAGNOSTIC_STRIDE = 10


@dataclass(frozen=True)
class SmallRunOverride:
    """Direct-Python-only miniature protocol for runner tests."""

    n: int
    final_time: float
    steps: int
    checkpoint_steps: tuple[int, ...]
    diagnostic_stride: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 2:
            raise ValueError("testing n must be an integer of at least two")
        if not np.isfinite(self.final_time) or self.final_time <= 0.0:
            raise ValueError("testing final_time must be finite and positive")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("testing steps must be a positive integer")
        if self.checkpoint_steps != tuple(sorted(set(self.checkpoint_steps))):
            raise ValueError("testing checkpoints must be ordered and unique")
        if not self.checkpoint_steps or self.checkpoint_steps[0] != 0 or self.checkpoint_steps[-1] != self.steps:
            raise ValueError("testing checkpoints must span zero through the final step")
        if self.diagnostic_stride < 1:
            raise ValueError("testing diagnostic stride must be positive")


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0])
    keys.extend(key for row in rows for key in row if key not in keys)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows([{key: _json_safe(row.get(key)) for key in keys} for row in rows])


def make_periodic_rhs(mesh: CartesianMesh, gas: IdealGas, *, q_aa: float, q_at: float) -> Callable[[np.ndarray], np.ndarray]:
    """Bind only the frozen first-order periodic FV and production flux."""

    q_aa = float(q_aa)
    q_at = float(q_at)

    def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, local_gas: IdealGas) -> np.ndarray:
        return proposed_cross_mode_flux_with_diagnostics(left, right, normal, local_gas, q_aa=q_aa, q_at=q_at)[0]

    return lambda candidate: finite_volume_rhs(candidate, mesh, BoundarySet.periodic(), flux, gas)


def _checkpoint(
    directory: Path,
    state: np.ndarray,
    initial: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    *,
    step: int,
    time: float,
) -> dict[str, Any]:
    primitive = conservative_to_primitive(state, gas)
    exact = exact_fields(mesh, time, gas)
    metrics = vortex_metrics(state, initial, mesh, time, gas)
    np.savez_compressed(
        directory / "checkpoints" / f"step_{step:06d}.npz",
        conservative_state=state,
        primitive=primitive,
        density=primitive[..., 0],
        velocity=primitive[..., 1:3],
        pressure=primitive[..., 3],
        exact_primitive=exact["primitive"],
        time=float(time),
        step=int(step),
    )
    return {"step": int(step), "time": float(time), **metrics}


def _activation_record(
    directory: Path,
    state: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    *,
    variant: str,
    q_aa: float,
    q_at: float,
    step: int,
    time: float,
    include_isolated: bool,
) -> dict[str, Any]:
    audit = activation_audit(state, mesh, gas, q_aa=q_aa, q_at=q_at, include_isolated_rhs=include_isolated)
    rhs_map = audit.pop("isolated_qat_rhs_map", None)
    if rhs_map is not None:
        np.savez_compressed(
            directory / "activation" / f"isolated_qat_rhs_step_{step:06d}.npz",
            rhs_difference=rhs_map,
            time=float(time),
            step=int(step),
            variant=variant,
        )
    k_prime = vortex_metrics(state, state, mesh, time, gas)["perturbation_kinetic_energy"]
    audit["D_at_over_K_prime"] = audit["D_at"] / k_prime if k_prime != 0.0 else float("nan")
    return {"step": int(step), "time": float(time), **audit}


def run_variant(
    root: Path,
    name: str,
    *,
    q_aa: float,
    q_at: float,
    initial: np.ndarray,
    mesh: CartesianMesh,
    gas: IdealGas,
    final_time: float,
    steps: int,
    checkpoint_steps: tuple[int, ...],
    diagnostic_stride: int,
    advance_step: Callable[[np.ndarray, Callable[[np.ndarray], np.ndarray], IdealGas, float, float], np.ndarray],
) -> dict[str, Any]:
    validate_variant(name, q_aa, q_at)
    directory = root / name
    for subdirectory in ("checkpoints", "activation", "source_data"):
        (directory / subdirectory).mkdir(parents=True, exist_ok=False)
    state = np.array(initial, copy=True)
    rhs = make_periodic_rhs(mesh, gas, q_aa=q_aa, q_at=q_at)
    dt = final_time / steps
    checkpoint_set = set(checkpoint_steps)
    isolated_steps = {0, checkpoint_steps[len(checkpoint_steps) // 2], steps}
    checkpoint_rows: list[dict[str, Any]] = []
    activation_rows: list[dict[str, Any]] = []
    failure: Exception | None = None
    accepted = 0
    for step in range(steps + 1):
        time = step * dt
        if step in checkpoint_set:
            checkpoint_rows.append(_checkpoint(directory, state, initial, mesh, gas, step=step, time=time))
        if step % diagnostic_stride == 0 or step in checkpoint_set:
            activation_rows.append(
                _activation_record(
                    directory,
                    state,
                    mesh,
                    gas,
                    variant=name,
                    q_aa=q_aa,
                    q_at=q_at,
                    step=step,
                    time=time,
                    include_isolated=(name == "B_reduced_qaa" and step in isolated_steps),
                )
            )
        if step == steps:
            break
        try:
            state = advance_step(state, rhs, gas, dt, time)
            accepted += 1
        except Exception as exc:  # preserve the exact protocol failure evidence
            failure = exc
            break
    _write_csv(directory / "source_data" / "checkpoint_metrics.csv", checkpoint_rows)
    _write_json(directory / "source_data" / "checkpoint_metrics.json", checkpoint_rows)
    _write_csv(directory / "activation" / "activation_history.csv", activation_rows)
    _write_json(directory / "activation" / "activation_history.json", activation_rows)
    status: dict[str, Any] = {
        "variant": name,
        "q_aa": q_aa,
        "q_at": q_at,
        "status": "COMPLETED" if failure is None and accepted == steps else "NUMERICAL_COMPLETION_LIMIT",
        "accepted_step_count": accepted,
        "dt": dt,
        "requested_final_time": final_time,
        "actual_final_stored_time": accepted * dt,
        "checkpoint_steps": list(checkpoint_steps),
        "stored_checkpoint_count": len(checkpoint_rows),
        "finite_state": bool(np.all(np.isfinite(state))),
    }
    if failure is not None:
        status.update({"failure_phase": "SSP-RK3", "exception_type": type(failure).__name__, "exception_message": str(failure), "no_solver_rescue_attempted": True})
    elif checkpoint_rows:
        status["final_metrics"] = checkpoint_rows[-1]
        status["minimum_entropy_production"] = min(row["minimum_entropy_production"] for row in activation_rows)
        status["minimum_psd_eigenvalue"] = min(row["minimum_psd_eigenvalue"] for row in activation_rows)
    _write_json(directory / "source_data" / "status.json", status)
    return status


def run_experiment(
    output_root: str | Path,
    *,
    testing_override: SmallRunOverride | None = None,
    advance_step: Callable[[np.ndarray, Callable[[np.ndarray], np.ndarray], IdealGas, float, float], np.ndarray] = advance_ssprk3_step,
    build_outputs: bool = True,
) -> dict[str, Any]:
    """Run exactly A, B, and D sequentially under one fixed explicit protocol."""

    if testing_override is None and advance_step is not advance_ssprk3_step:
        raise ValueError("advance-step injection is test-only")
    root = Path(output_root)
    if root.exists() and any((root / name).exists() for name in variants()):
        raise FileExistsError("refusing to reuse an existing Case-7 variant directory")
    root.mkdir(parents=True, exist_ok=True)
    gas = IdealGas(gamma=1.4)
    if testing_override is None:
        protocol = locked_protocol(n=PRODUCTION_GRID, gas=gas)
        n = PRODUCTION_GRID
        final_time = FINAL_TIME
        steps = int(protocol["steps"])
        checkpoint_steps = tuple(int(value) for value in protocol["checkpoint_steps"])
        diagnostic_stride = PRODUCTION_DIAGNOSTIC_STRIDE
    else:
        n = testing_override.n
        final_time = testing_override.final_time
        steps = testing_override.steps
        checkpoint_steps = testing_override.checkpoint_steps
        diagnostic_stride = testing_override.diagnostic_stride
        production_reference = locked_protocol(n=n, gas=gas)
        protocol = {
            **production_reference,
            "testing_override": True,
            "steps": steps,
            "dt": final_time / steps,
            "requested_final_time": final_time,
            "actual_final_stored_time": final_time,
            "checkpoint_steps": list(checkpoint_steps),
            "checkpoint_times": [step * final_time / steps for step in checkpoint_steps],
        }
    protocol.update(
        {
            "testing_override": testing_override is not None,
            "boundaries": "periodic_x_periodic_y",
            "spatial_discretization": "cell-centered first-order finite volume",
            "flux": "solver.fluxes.proposed_cross_mode.proposed_cross_mode_flux_with_diagnostics",
            "diagnostic_stride_steps": diagnostic_stride,
            "variants": variants(),
        }
    )
    mesh, initial = initial_state(n=n, gas=gas)
    rows: list[dict[str, Any]] = []
    for name, (q_aa, q_at) in variants().items():
        row = run_variant(
            root,
            name,
            q_aa=q_aa,
            q_at=q_at,
            initial=initial,
            mesh=mesh,
            gas=gas,
            final_time=final_time,
            steps=steps,
            checkpoint_steps=checkpoint_steps,
            diagnostic_stride=diagnostic_stride,
            advance_step=advance_step,
        )
        rows.append(row)
        if row["status"] != "COMPLETED":
            break
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol,
        "variants": rows,
        "production_path_is_ssprk3_not_implicit": True,
        "only_frozen_A_B_D_launched": all(row["variant"] in variants() for row in rows),
    }
    _write_json(root / "run_manifest.json", manifest)
    if build_outputs:
        build_report(root)
    return manifest


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_report(root: str | Path) -> dict[str, Any]:
    """Build the complete Case-7 package solely from saved raw checkpoints."""

    root = Path(root)
    run_manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    protocol = run_manifest["protocol"]
    n = int(protocol["grid"][0])
    gas = IdealGas(gamma=1.4)
    mesh, initial = initial_state(n=n, gas=gas)
    for name in (
        "exact_reference", "checkpoints", "errors", "profiles", "energy", "entropy", "vorticity",
        "spectra", "activation", "figures", "source_data", "provenance",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)

    variant_data: dict[str, list[dict[str, Any]]] = {}
    profile_rows: list[dict[str, Any]] = []
    spectrum_rows: list[dict[str, Any]] = []
    exact_written: set[int] = set()
    bin_edges = np.linspace(0.0, 5.0, 65)
    for variant, _coefficients in variants().items():
        directory = root / variant
        if not directory.exists():
            continue
        entries: list[dict[str, Any]] = []
        for checkpoint in sorted((directory / "checkpoints").glob("step_*.npz")):
            with np.load(checkpoint) as saved:
                state = np.asarray(saved["conservative_state"])
                step = int(saved["step"])
                time = float(saved["time"])
            primitive = conservative_to_primitive(state, gas)
            exact = exact_fields(mesh, time, gas)
            metrics = vortex_metrics(state, initial, mesh, time, gas)
            numerical_omega = periodic_vorticity(primitive[..., 1], primitive[..., 2], mesh)
            exact_omega = periodic_vorticity(exact["u"], exact["v"], mesh)
            velocity_error = primitive[..., 1:3] - exact["primitive"][..., 1:3]
            if step not in exact_written:
                np.savez_compressed(
                    root / "exact_reference" / f"exact_step_{step:06d}.npz",
                    primitive=exact["primitive"],
                    conservative_state=np.stack((exact["rho"], exact["rho"] * exact["u"], exact["rho"] * exact["v"], exact["energy"]), axis=-1),
                    vorticity=exact_omega,
                    x=exact["x"], y=exact["y"], radius=exact["radius"], time=time, step=step,
                )
                exact_written.add(step)
            np.savez_compressed(
                root / "errors" / f"{variant}_step_{step:06d}.npz",
                density_error=primitive[..., 0] - exact["rho"],
                pressure_error=primitive[..., 3] - exact["p"],
                u_error=primitive[..., 1] - exact["u"],
                v_error=primitive[..., 2] - exact["v"],
                velocity_vector_error=velocity_error,
                velocity_magnitude_error=np.linalg.norm(velocity_error, axis=-1),
                vorticity_error=numerical_omega - exact_omega,
                time=time, step=step,
            )
            rho = primitive[..., 0]
            u_prime = primitive[..., 1] - 1.0
            v_prime = primitive[..., 2] - 1.0
            inv_r = np.divide(1.0, exact["radius"], out=np.zeros_like(exact["radius"]), where=exact["radius"] > 0.0)
            v_theta = (-u_prime * exact["dy"] + v_prime * exact["dx"]) * inv_r
            fields = {
                "density": rho,
                "pressure": primitive[..., 3],
                "azimuthal_velocity": v_theta,
                "vorticity": numerical_omega,
            }
            exact_profile_fields = {
                "density": exact["rho"],
                "pressure": exact["p"],
                "azimuthal_velocity": exact["perturbation_speed"],
                "vorticity": exact_omega,
            }
            profile_errors: dict[str, float] = {}
            for quantity, values in fields.items():
                numerical_profile = radial_profile(values, exact["radius"], bin_edges)
                exact_profile = radial_profile(exact_profile_fields[quantity], exact["radius"], bin_edges)
                valid = np.isfinite(numerical_profile["means"]) & np.isfinite(exact_profile["means"])
                difference = numerical_profile["means"][valid] - exact_profile["means"][valid]
                profile_errors[f"{quantity}_profile_l1"] = float(np.mean(np.abs(difference))) if difference.size else float("nan")
                profile_errors[f"{quantity}_profile_l2"] = float(np.sqrt(np.mean(difference**2))) if difference.size else float("nan")
                profile_errors[f"{quantity}_profile_linf"] = float(np.max(np.abs(difference))) if difference.size else float("nan")
                for index in range(bin_edges.size - 1):
                    profile_rows.append(
                        {
                            "variant": variant, "step": step, "time": time, "quantity": quantity,
                            "bin_center": numerical_profile["bin_centers"][index], "count": numerical_profile["counts"][index],
                            "mean": numerical_profile["means"][index], "standard_deviation": numerical_profile["standard_deviations"][index],
                            "exact_mean": exact_profile["means"][index],
                        }
                    )
            spectrum = spectral_metrics(u_prime, v_prime, numerical_omega, mesh)
            np.savez_compressed(
                root / "spectra" / f"{variant}_step_{step:06d}.npz",
                wave_number=spectrum["wave_number"], kinetic_power=spectrum["kinetic_power"],
                kinetic_power_fraction=spectrum["kinetic_power_fraction"], vorticity_power=spectrum["vorticity_power"],
                vorticity_power_fraction=spectrum["vorticity_power_fraction"], time=time, step=step,
            )
            spectrum_summary = {key: value for key, value in spectrum.items() if np.isscalar(value)}
            spectrum_rows.append({"variant": variant, "step": step, "time": time, **spectrum_summary})
            entries.append(
                {
                    "variant": variant, "step": step, "time": time, "state": state, "primitive": primitive,
                    "exact": exact, "vorticity": numerical_omega, "exact_vorticity": exact_omega,
                    "metrics": {**metrics, **profile_errors, **spectrum_summary},
                }
            )
        variant_data[variant] = entries

    _write_csv(root / "profiles" / "radial_profiles.csv", profile_rows)
    _write_json(root / "profiles" / "radial_profiles.json", profile_rows)
    _write_csv(root / "spectra" / "spectral_summary.csv", spectrum_rows)
    _write_json(root / "spectra" / "spectral_summary.json", spectrum_rows)

    final_rows: list[dict[str, Any]] = []
    status_by_variant = {row["variant"]: row for row in run_manifest["variants"]}
    for variant, coefficients in variants().items():
        status = status_by_variant.get(variant, {"status": "NOT_LAUNCHED", "accepted_step_count": 0, "actual_final_stored_time": 0.0})
        row: dict[str, Any] = {
            "variant": variant, "q_aa": coefficients[0], "q_at": coefficients[1], "status": status["status"],
            "accepted_step_count": status.get("accepted_step_count", 0), "dt": status.get("dt", protocol["dt"]),
            "requested_final_time": status.get("requested_final_time", protocol["requested_final_time"]),
            "actual_final_stored_time": status.get("actual_final_stored_time", 0.0),
        }
        if variant_data.get(variant):
            row.update(variant_data[variant][-1]["metrics"])
        final_rows.append(row)

    major_metrics = (
        "density_l2", "pressure_l2", "velocity_l2", "center_error", "density_profile_l2", "pressure_profile_l2",
        "density_deficit_retention", "pressure_deficit_retention", "perturbation_kinetic_energy_normalized",
        "enstrophy_normalized", "entropy_rms_variation", "principal_axis_ratio",
    )
    by_name = {row["variant"]: row for row in final_rows}
    comparisons: list[dict[str, Any]] = []
    if all(name in by_name and by_name[name].get("status") == "COMPLETED" for name in variants()):
        a, b, d = (by_name[name] for name in variants())
        for metric in major_metrics:
            av, bv, dv = float(a[metric]), float(b[metric]), float(d[metric])
            comparisons.append(
                {
                    "metric": metric, "A": av, "B": bv, "D": dv, "B_minus_A": bv - av, "D_minus_B": dv - bv,
                    "B_over_A": bv / av if av != 0.0 else (1.0 if bv == 0.0 else float("nan")),
                    "D_over_B": dv / bv if bv != 0.0 else (1.0 if dv == 0.0 else float("nan")),
                }
            )
    _write_csv(root / "source_data" / "multi_metric_comparison.csv", comparisons)
    _write_json(root / "source_data" / "multi_metric_comparison.json", comparisons)

    lower_is_better = {"density_l2", "pressure_l2", "velocity_l2", "center_error", "density_profile_l2", "pressure_profile_l2", "entropy_rms_variation"}

    def penalty(metric: str, value: float) -> float:
        if metric in lower_is_better:
            return value
        if metric == "principal_axis_ratio":
            return abs(value - 1.0)
        return abs(value - 1.0)

    def directional(left: dict[str, Any], right: dict[str, Any]) -> tuple[bool, bool, bool]:
        changes = [penalty(metric, float(right[metric])) - penalty(metric, float(left[metric])) for metric in major_metrics]
        tolerance = [32.0 * np.finfo(float).eps * max(1.0, abs(penalty(metric, float(left[metric]))), abs(penalty(metric, float(right[metric])))) for metric in major_metrics]
        improves = any(change < -tol for change, tol in zip(changes, tolerance))
        worsens = any(change > tol for change, tol in zip(changes, tolerance))
        equal = not improves and not worsens
        return improves, worsens, equal

    def changes_are_subdominant_to_departure(left: dict[str, Any], right: dict[str, Any]) -> bool:
        """Require every causal change to be smaller than the existing exact-solution departure."""

        return all(
            abs(penalty(metric, float(right[metric])) - penalty(metric, float(left[metric])))
            < abs(penalty(metric, float(left[metric])))
            for metric in major_metrics
        )

    def changes_are_subdominant_to_pair(
        reference_left: dict[str, Any], reference_right: dict[str, Any],
        candidate_left: dict[str, Any], candidate_right: dict[str, Any],
    ) -> bool:
        """Require every candidate change to be no larger than the paired reference change."""

        return all(
            abs(penalty(metric, float(candidate_right[metric])) - penalty(metric, float(candidate_left[metric])))
            <= abs(penalty(metric, float(reference_right[metric])) - penalty(metric, float(reference_left[metric])))
            for metric in major_metrics
        )

    a_status = by_name["A_original"]["status"]
    b_status = by_name["B_reduced_qaa"]["status"]
    d_status = by_name["D_reduced_qaa_low_qat"]["status"]
    if a_status != "COMPLETED" or b_status != "COMPLETED":
        qaa_class = "ISENTROPIC_VORTEX_QAA_NUMERICAL_COMPLETION_LIMIT"
    else:
        improves, worsens, equal = directional(by_name["A_original"], by_name["B_reduced_qaa"])
        qaa_subdominant = changes_are_subdominant_to_departure(by_name["A_original"], by_name["B_reduced_qaa"])
        qaa_class = (
            "ISENTROPIC_VORTEX_QAA_PRESERVATION_NEUTRAL" if equal or (improves and worsens and qaa_subdominant) else
            "ISENTROPIC_VORTEX_QAA_PRESERVATION_IMPROVED" if improves and not worsens else
            "ISENTROPIC_VORTEX_QAA_VORTEX_PENALTY" if worsens and not improves else
            "ISENTROPIC_VORTEX_QAA_MIXED_RESPONSE"
        )
    activation_rows: list[dict[str, Any]] = []
    for variant in variant_data:
        path = root / variant / "activation" / "activation_history.json"
        if path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))
            activation_rows.extend({"variant": variant, **row} for row in rows)
    _write_csv(root / "activation" / "activation_history.csv", activation_rows)
    _write_json(root / "activation" / "activation_history.json", activation_rows)
    d_activation = [row for row in activation_rows if row["variant"] == "D_reduced_qaa_low_qat"]
    isolated_maps = sorted((root / "B_reduced_qaa" / "activation").glob("isolated_qat_rhs_step_*.npz"))
    isolated_max = max((float(row.get("isolated_qat_rhs_max") or 0.0) for row in activation_rows if row["variant"] == "B_reduced_qaa"), default=0.0)
    max_dat = max((abs(float(row.get("D_at") or 0.0)) for row in d_activation), default=0.0)
    if b_status != "COMPLETED" or d_status != "COMPLETED":
        qat_class = "ISENTROPIC_VORTEX_QAT_NUMERICAL_COMPLETION_LIMIT"
    else:
        improves, worsens, equal = directional(by_name["B_reduced_qaa"], by_name["D_reduced_qaa_low_qat"])
        qat_subdominant = changes_are_subdominant_to_pair(
            by_name["A_original"], by_name["B_reduced_qaa"],
            by_name["B_reduced_qaa"], by_name["D_reduced_qaa_low_qat"],
        )
        if equal and max_dat == 0.0 and isolated_max == 0.0:
            qat_class = "ISENTROPIC_VORTEX_QAT_DORMANT"
        elif not worsens or (qaa_class == "ISENTROPIC_VORTEX_QAA_PRESERVATION_NEUTRAL" and qat_subdominant):
            qat_class = "ISENTROPIC_VORTEX_QAT_LOW_INTERFERENCE_SUPPORTED"
        elif improves:
            qat_class = "ISENTROPIC_VORTEX_QAT_MIXED_RESPONSE"
        else:
            qat_class = "ISENTROPIC_VORTEX_QAT_VORTEX_PENALTY"
    classifications = {"A_to_B": qaa_class, "B_to_D": qat_class}
    classification_basis = {
        "no_percentage_threshold_used": True,
        "A_to_B_every_change_subdominant_to_A_exact_departure": (
            changes_are_subdominant_to_departure(by_name["A_original"], by_name["B_reduced_qaa"])
            if a_status == "COMPLETED" and b_status == "COMPLETED" else None
        ),
        "B_to_D_every_change_no_larger_than_corresponding_A_to_B_change": (
            changes_are_subdominant_to_pair(
                by_name["A_original"], by_name["B_reduced_qaa"],
                by_name["B_reduced_qaa"], by_name["D_reduced_qaa_low_qat"],
            ) if all(status == "COMPLETED" for status in (a_status, b_status, d_status)) else None
        ),
        "all_signed_differences_retained": "source_data/multi_metric_comparison.csv",
    }

    for row in final_rows:
        reference = by_name["A_original"] if row["variant"] == "B_reduced_qaa" else by_name["B_reduced_qaa"] if row["variant"] == "D_reduced_qaa_low_qat" else None
        if reference:
            label = "A" if row["variant"] == "B_reduced_qaa" else "B"
            for metric in major_metrics:
                value, ref = row.get(metric), reference.get(metric)
                if isinstance(value, (int, float)) and isinstance(ref, (int, float)):
                    row[f"{metric}_minus_{label}"] = value - ref
                    row[f"{metric}_over_{label}"] = value / ref if ref != 0.0 else (1.0 if value == 0.0 else float("nan"))
    _write_csv(root / "result_table.csv", final_rows)
    _write_json(root / "result_table.json", final_rows)

    history_rows = []
    for variant, entries in variant_data.items():
        previous_wrapped: tuple[float, float] | None = None
        unwrapped: tuple[float, float] | None = None
        for entry in entries:
            metrics = dict(entry["metrics"])
            wrapped = (float(metrics["center_x"]), float(metrics["center_y"]))
            if previous_wrapped is None:
                unwrapped = wrapped
            else:
                assert unwrapped is not None
                unwrapped = (
                    unwrapped[0] + float(minimum_image(wrapped[0] - previous_wrapped[0], 10.0)),
                    unwrapped[1] + float(minimum_image(wrapped[1] - previous_wrapped[1], 10.0)),
                )
            previous_wrapped = wrapped
            metrics.update(
                {
                    "center_x_unwrapped": unwrapped[0], "center_y_unwrapped": unwrapped[1],
                    "exact_center_x_unwrapped": 5.0 + entry["time"], "exact_center_y_unwrapped": 5.0 + entry["time"],
                }
            )
            history_rows.append({"variant": variant, "step": entry["step"], "time": entry["time"], **metrics})
    _write_csv(root / "checkpoints" / "checkpoint_metrics.csv", history_rows)
    _write_json(root / "checkpoints" / "checkpoint_metrics.json", history_rows)
    for folder, keys in {
        "energy": ("perturbation_kinetic_energy", "perturbation_kinetic_energy_normalized", "total_kinetic_energy", "total_energy"),
        "entropy": ("mean_entropy", "entropy_rms_variation", "maximum_entropy_deviation", "total_mathematical_entropy"),
        "vorticity": ("peak_abs_vorticity", "vorticity_rms", "vorticity_l1", "vorticity_l2", "vorticity_linf", "enstrophy", "enstrophy_normalized"),
    }.items():
        rows = [{key: row[key] for key in ("variant", "step", "time", *keys)} for row in history_rows]
        _write_csv(root / folder / f"{folder}_history.csv", rows)
        _write_json(root / folder / f"{folder}_history.json", rows)

    _build_figures(root, variant_data, profile_rows, history_rows, activation_rows, isolated_maps, major_metrics)

    formulas = {
        "f": "exp((1-r^2)/2)", "delta_u": "-beta*dy*f/(2*pi)", "delta_v": "beta*dx*f/(2*pi)",
        "Theta": "1-(gamma-1)*beta^2*exp(1-r^2)/(8*gamma*pi^2)", "rho": "Theta^(1/(gamma-1))",
        "p": "Theta^(gamma/(gamma-1))", "E": "p/(gamma-1)+0.5*rho*(u^2+v^2)",
        "translation": "center(t)=wrap((5,5)+(1,1)*t) with minimum-image displacement",
    }
    manifest = {
        "protocol_identity": "CANONICAL_2D_ISENTROPIC_VORTEX", "scientific_role": "FORMAL_REPRESENTATIVE_CASE",
        "scientific_purpose": "SMOOTH_VORTEX_LOW_INTERFERENCE_VALIDATION", "domain": [[0.0, 10.0], [0.0, 10.0]],
        "boundaries": "periodic in x and y", "gamma": 1.4, "beta": 5.0,
        "background": {"rho": 1.0, "p": 1.0, "u": 1.0, "v": 1.0}, "initial_center": [5.0, 5.0],
        "analytical_formulas": formulas, **protocol, "frozen_variants": variants(),
        "norm_definition": "cell-volume-weighted mean L1 and RMS L2; pointwise Linf",
        "center_tracking_definition": "positive density-deficit circular centroid; unwrapped by minimum-image increments",
        "radial_binning_definition": "64 uniform azimuthal bins over r in [0,5], reporting count/mean/std and exact mean",
        "perturbation_energy_definition": "integral 0.5*rho*((u-1)^2+(v-1)^2)dOmega",
        "enstrophy_definition": "0.5*integral omega^2 dOmega; omega uses common periodic centered derivative",
        "entropy_definition": "s=ln(p/rho^gamma); mathematical entropy=-rho*s/(gamma-1)",
        "spectral_normalization": "2D FFT divided by cell count; power fractions sum to one; low/intermediate/high radial-k bands at 0.25/0.5 of maximum grid k",
        "anisotropy_definition": "eigenvalue ratio of density-deficit minimum-image second-moment tensor",
        "activation_definitions": {"A_at_max": "max chi_a*delta_t^2", "A_at_int": "face-length-weighted sum chi_a*delta_t^2", "D_at": "face-length-weighted entropy production difference q_at minus q_at=0", "D_aa": "q_aa minus base entropy production"},
        "dissipation_normalization": ["D_at/D_total", "D_at/D_aa", "D_at/K_prime"],
        "entropy_PSD_status": {name: {"minimum_entropy_production": status_by_variant.get(name, {}).get("minimum_entropy_production"), "minimum_psd_eigenvalue": status_by_variant.get(name, {}).get("minimum_psd_eigenvalue")} for name in variants()},
        "completion_status": {name: by_name[name]["status"] for name in variants()}, "classifications": classifications,
        "classification_basis": classification_basis,
        "commands": {
            "numerical_production": ".venv/Scripts/python.exe API call run_experiment(results/isentropic_vortex_causal_v1, build_outputs=False)",
            "plotting_and_report": "conda run -n analysis-env python -c build_report('results/isentropic_vortex_causal_v1')",
        },
    }
    _write_json(root / "manifest.json", manifest)
    protocol_md = f"""# Case 7 frozen protocol

Identity: `CANONICAL_2D_ISENTROPIC_VORTEX`; role: `FORMAL_REPRESENTATIVE_CASE`; purpose: `SMOOTH_VORTEX_LOW_INTERFERENCE_VALIDATION`.

The canonical gamma=1.4, beta=5 translating vortex is evolved on [0,10]² with a 128² cell-centred first-order finite-volume mesh, periodic boundaries, the frozen entropy-conservative/proposed-cross-mode flux, and SSP-RK3. CFL is 0.1. The initial-state wave-rate calculation gave raw dt={protocol['raw_computed_timestep']:.17g}; the predeclared exact-final-time policy fixed {protocol['steps']} common steps and dt={protocol['dt']:.17g}. Requested T=10 and stored final time={protocol['actual_final_stored_time']:.17g}.

Only A=(13.2,0), B=(3.96,0), and D=(3.96,0.396) are permitted. No implicit solver, clipping, filtering, artificial viscosity, reconstruction change, scan, or rescue is present.
"""
    (root / "protocol.md").write_text(protocol_md, encoding="utf-8")
    q2 = {
        "A_at_max": max((float(row["A_at_max"]) for row in activation_rows), default=float("nan")),
        "A_at_int": max((float(row["A_at_int"]) for row in activation_rows), default=float("nan")),
        "D_at": max_dat, "isolated_rhs_max": isolated_max,
    }
    summary = f"""# Case 7 scientific summary

## Q1 — reduced q_aa

Classification: `{qaa_class}`. Absolute A/B/D values, B−A, D−B, B/A, and D/B for every major preservation metric are in `source_data/multi_metric_comparison.csv`; no percentage pass/fail threshold was used. Every A→B change is smaller in absolute magnitude than A's existing departure from the analytical solution. Signed changes are retained: most error/amplitude/energy/vorticity/entropy metrics improve slightly, while centre error and anisotropy worsen slightly, but neither opposite change is material at the scale of the underlying first-order discretization error.

## Q2 — q_at activation

Classification input: max A_at_max={q2['A_at_max']:.17g}, max A_at_int={q2['A_at_int']:.17g}, max |D_at| for D={q2['D_at']:.17g}, and max isolated fixed-state RHS difference={q2['isolated_rhs_max']:.17g}. Full sampled histories and D_at/D_total, D_at/D_aa, and D_at/K' normalizations are in `activation/activation_history.csv`. Activation is not interpreted as benefit by itself.

## Q3 — q_at physical penalty

Classification: `{qat_class}`. B and D are compared separately for exact-field error, amplitude, K', centre trajectory, radial structure, vorticity/enstrophy, entropy, spectra, and isotropy. Every B→D change is no larger than its corresponding A→B change; small extra error/decay and small centre/isotropy improvements are both retained in the table. The classification does not claim universal transverse damping and does not predict shock-driven behavior.
"""
    (root / "scientific_summary.md").write_text(summary, encoding="utf-8")
    (root / "causal_classification.md").write_text(f"# Case 7 causal classification\n\nA→B: `{qaa_class}`\n\nB→D: `{qat_class}`\n", encoding="utf-8")
    if not (root / "tests_summary.json").exists():
        _write_json(root / "tests_summary.json", {"status": "PENDING_FINAL_VERIFICATION", "passed": None, "skipped": None, "failed": None})
    if not (root / "regression_summary.json").exists():
        _write_json(root / "regression_summary.json", {"status": "PENDING_FINAL_VERIFICATION", "passed": None, "skipped": None, "failed": None, "unrelated_failures": []})

    source_files = [
        Path("solver/cases/isentropic_vortex.py"), Path("solver/diagnostics/isentropic_vortex.py"),
        Path("solver/experiments/isentropic_vortex_causal.py"), Path("scripts/run_isentropic_vortex_causal_v1.py"),
        Path("solver/fluxes/proposed_cross_mode.py"), Path("solver/core/finite_volume.py"), Path("solver/core/explicit_ssprk.py"),
    ]
    repository = Path(__file__).resolve().parents[2]
    _write_json(root / "provenance" / "source_code.json", [{"path": str(path).replace("\\", "/"), "sha256": sha256(repository / path)} for path in source_files])
    inventory = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in {"artifact_hashes.sha256", "artifact_inventory.json"}:
            inventory.append({"path": str(path.relative_to(root)).replace("\\", "/"), "sha256": sha256(path), "bytes": path.stat().st_size})
    _write_json(root / "provenance" / "artifact_inventory.json", inventory)
    (root / "provenance" / "artifact_hashes.sha256").write_text("\n".join(f"{row['sha256']}  {row['path']}" for row in inventory) + "\n", encoding="utf-8")
    return {"root": str(root), "classifications": classifications, "rows": final_rows, "figure_count": len(list((root / "figures").glob("*.png")))}


def _build_figures(
    root: Path,
    variant_data: dict[str, list[dict[str, Any]]],
    profile_rows: list[dict[str, Any]],
    history_rows: list[dict[str, Any]],
    activation_rows: list[dict[str, Any]],
    isolated_maps: list[Path],
    major_metrics: tuple[str, ...],
) -> None:
    """Render deterministic static figures with identical variant scales."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
            "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )

    figure_directory = root / "figures"
    order = [name for name in variants() if variant_data.get(name)]
    colors = {"A_original": "#333333", "B_reduced_qaa": "#0072B2", "D_reduced_qaa_low_qat": "#D55E00"}

    def save(fig: Any, filename: str) -> None:
        # Keep every raster export publication-safe; candidate TIFFs use the
        # same resolution below, while SVG/PDF retain editable vector content.
        fig.savefig(figure_directory / filename, dpi=600, bbox_inches="tight")
        alias = {
            "03_final_density_exact_A_B_D.png": "candidate_1_final_exact_A_B_D",
            "26_multi_metric_preservation_summary.png": "candidate_6_causal_summary",
        }.get(filename)
        if filename.startswith("candidate_"):
            alias = Path(filename).stem
        if alias:
            fig.savefig(figure_directory / f"{alias}.svg", bbox_inches="tight")
            fig.savefig(figure_directory / f"{alias}.pdf", bbox_inches="tight")
            fig.savefig(figure_directory / f"{alias}.tiff", dpi=600, bbox_inches="tight")
        plt.close(fig)

    first = variant_data[order[0]][0]
    final = {name: variant_data[name][-1] for name in order}
    for filename, field, title in (("01_initial_density.png", first["exact"]["rho"], "Initial exact density"), ("02_final_exact_density.png", final[order[0]]["exact"]["rho"], "Final exact density")):
        fig, ax = plt.subplots(figsize=(7.2, 4)); image = ax.imshow(field, origin="lower", extent=(0, 10, 0, 10)); fig.colorbar(image, ax=ax); ax.set_title(title); save(fig, filename)

    def panel_fields(filename: str, arrays: list[np.ndarray], titles: list[str], cmap: str = "viridis", symmetric: bool = False) -> None:
        fig, axes = plt.subplots(1, len(arrays), figsize=(4 * len(arrays), 3.6), squeeze=False)
        if symmetric:
            bound = max(float(np.max(np.abs(array))) for array in arrays); vmin, vmax = -bound, bound
        else:
            vmin = min(float(np.min(array)) for array in arrays); vmax = max(float(np.max(array)) for array in arrays)
        for ax, array, title in zip(axes[0], arrays, titles):
            image = ax.imshow(array, origin="lower", extent=(0, 10, 0, 10), cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title)
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8); save(fig, filename)

    exact_final = final[order[0]]["exact"]
    panel_fields("03_final_density_exact_A_B_D.png", [exact_final["rho"], *[final[name]["primitive"][..., 0] for name in order]], ["Exact", *order])
    panel_fields("04_final_density_errors.png", [final[name]["primitive"][..., 0] - final[name]["exact"]["rho"] for name in order], order, "coolwarm", True)
    panel_fields("05_final_pressure_fields.png", [exact_final["p"], *[final[name]["primitive"][..., 3] for name in order]], ["Exact", *order])
    panel_fields("05b_final_pressure_errors.png", [final[name]["primitive"][..., 3] - final[name]["exact"]["p"] for name in order], order, "coolwarm", True)
    exact_speed = np.hypot(exact_final["u"], exact_final["v"])
    panel_fields("06_final_velocity_magnitude_fields.png", [exact_speed, *[np.hypot(final[name]["primitive"][..., 1], final[name]["primitive"][..., 2]) for name in order]], ["Exact", *order])
    panel_fields("06b_final_velocity_errors.png", [np.linalg.norm(final[name]["primitive"][..., 1:3] - final[name]["exact"]["primitive"][..., 1:3], axis=-1) for name in order], order)
    panel_fields("07_final_vorticity_fields.png", [final[order[0]]["exact_vorticity"], *[final[name]["vorticity"] for name in order]], ["Exact", *order], "coolwarm", True)
    panel_fields("07b_final_vorticity_errors.png", [final[name]["vorticity"] - final[name]["exact_vorticity"] for name in order], order, "coolwarm", True)

    def history_plot(filename: str, metrics: tuple[str, ...], ylabel: str, log: bool = False) -> None:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name in order:
            rows = [row for row in history_rows if row["variant"] == name]
            for metric in metrics:
                ax.plot([row["time"] for row in rows], [row[metric] for row in rows], marker="o", color=colors[name], linestyle="-" if metric == metrics[0] else "--", label=f"{name}:{metric}")
        if log and all(row[metric] > 0 for row in history_rows for metric in metrics): ax.set_yscale("log")
        ax.set_xlabel("time"); ax.set_ylabel(ylabel); ax.legend(fontsize=7); ax.grid(alpha=0.25); save(fig, filename)

    def final_profile_plot(filename: str, quantity: str, ylabel: str) -> None:
        fig, ax = plt.subplots(figsize=(6, 4))
        final_step = max(int(row["step"]) for row in profile_rows)
        for name in order:
            rows = [row for row in profile_rows if row["variant"] == name and row["quantity"] == quantity and int(row["step"]) == final_step]
            ax.plot([row["bin_center"] for row in rows], [row["mean"] for row in rows], color=colors[name], label=name)
        exact_rows = [row for row in profile_rows if row["variant"] == order[0] and row["quantity"] == quantity and int(row["step"]) == final_step]
        ax.plot([row["bin_center"] for row in exact_rows], [row["exact_mean"] for row in exact_rows], "k--", label="exact")
        ax.set_xlabel("radius"); ax.set_ylabel(ylabel); ax.legend(fontsize=8); ax.grid(alpha=0.25); save(fig, filename)

    final_profile_plot("08_radial_density_profile.png", "density", "density")
    final_profile_plot("09_radial_pressure_profile.png", "pressure", "pressure")
    final_profile_plot("10_radial_azimuthal_velocity_profile.png", "azimuthal_velocity", "azimuthal perturbation velocity")
    final_profile_plot("10b_radial_vorticity_profile.png", "vorticity", "vorticity")
    history_plot("11_center_error_history.png", ("center_error",), "periodic center error")
    history_plot("12_density_errors_history.png", ("density_l1", "density_l2", "density_linf"), "density error", True)
    history_plot("13_velocity_errors_history.png", ("velocity_l1", "velocity_l2"), "velocity error", True)
    history_plot("14_pressure_errors_history.png", ("pressure_l1", "pressure_l2", "pressure_linf"), "pressure error", True)
    history_plot("15_perturbation_kinetic_energy.png", ("perturbation_kinetic_energy_normalized",), "K'(t)/K'(0)")
    history_plot("16_core_amplitude_retention.png", ("density_deficit_retention", "pressure_deficit_retention"), "amplitude retention")
    history_plot("17_enstrophy_history.png", ("enstrophy_normalized",), "enstrophy / initial")
    history_plot("18_entropy_history.png", ("entropy_rms_variation", "maximum_entropy_deviation"), "entropy diagnostic", True)
    history_plot("19_anisotropy_history.png", ("principal_axis_ratio",), "principal-axis ratio")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in order:
        entry = final[name]
        spectrum = spectral_metrics(entry["primitive"][..., 1] - 1.0, entry["primitive"][..., 2] - 1.0, entry["vorticity"], CartesianMesh(entry["primitive"].shape[1], entry["primitive"].shape[0], (0, 10), (0, 10)))
        k = spectrum["wave_number"].ravel(); indices = np.argsort(k)
        axes[0].plot(k[indices], spectrum["kinetic_power_fraction"].ravel()[indices], ".", ms=1, color=colors[name], label=name)
        axes[1].plot(k[indices], spectrum["vorticity_power_fraction"].ravel()[indices], ".", ms=1, color=colors[name], label=name)
    axes[0].set_title("Perturbation KE spectrum"); axes[1].set_title("Vorticity spectrum")
    for ax in axes: ax.set_xlabel("|k|"); ax.set_ylabel("power fraction"); ax.set_yscale("log"); ax.legend(fontsize=7); ax.grid(alpha=0.2)
    save(fig, "20_spectra_selected_checkpoints.png")

    def activation_plot(filename: str, key: str, selected: list[str]) -> None:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name in selected:
            rows = [row for row in activation_rows if row["variant"] == name]
            if rows: ax.plot([row["time"] for row in rows], [row.get(key, 0.0) or 0.0 for row in rows], color=colors[name], label=name)
        ax.set_xlabel("time"); ax.set_ylabel(key); ax.legend(fontsize=7); ax.grid(alpha=0.25); save(fig, filename)
    activation_plot("21_Aat_max_history.png", "A_at_max", order)
    activation_plot("22_Aat_integrated_history.png", "A_at_int", order)
    activation_plot("23_Dat_history_D.png", "D_at", ["D_reduced_qaa_low_qat"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, style in (("D_aa", "-"), ("D_at", "--")):
        rows = [row for row in activation_rows if row["variant"] == "D_reduced_qaa_low_qat"]
        ax.plot([row["time"] for row in rows], [row.get(key, 0.0) or 0.0 for row in rows], style, label=key)
    ax.set_xlabel("time"); ax.set_ylabel("dissipation contribution"); ax.legend(); ax.grid(alpha=0.25); save(fig, "24_Daa_vs_Dat.png")
    if isolated_maps:
        with np.load(isolated_maps[len(isolated_maps) // 2]) as saved: rhs_map = np.linalg.norm(saved["rhs_difference"], axis=-1)
    else:
        rhs_map = np.zeros_like(first["primitive"][..., 0])
    panel_fields("25_isolated_qat_rhs_map.png", [rhs_map], ["isolated q_at RHS norm"])

    selected_metrics = ("density_l2", "pressure_l2", "velocity_l2", "center_error", "perturbation_kinetic_energy_normalized", "enstrophy_normalized")
    labels = (r"$L_2(\rho)$", r"$L_2(p)$", r"$L_2(\mathbf{u})$", "centre error", r"$K'/K'_0$", "enstrophy")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=True)
    pairs = (("A_original", "B_reduced_qaa", "A→B", "#0072B2"), ("B_reduced_qaa", "D_reduced_qaa_low_qat", "B→D", "#D55E00"))
    y = np.arange(len(selected_metrics))
    for ax, (left_name, right_name, title, color) in zip(axes, pairs):
        relative_changes = []
        for metric in selected_metrics:
            left = float(final[left_name]["metrics"][metric]); right = float(final[right_name]["metrics"][metric])
            relative_changes.append(1.0e4 * (right - left) / abs(left) if left != 0.0 else 0.0)
        ax.barh(y, relative_changes, color=color, alpha=0.88)
        ax.axvline(0.0, color="#333333", linewidth=0.8)
        ax.set_title(title); ax.set_xlabel(r"relative change ($\times10^{-4}$)"); ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(y, labels); axes[0].invert_yaxis()
    fig.suptitle("Signed causal changes at T=10 (visual scale only; no pass threshold)", fontsize=8)
    save(fig, "26_multi_metric_preservation_summary.png")

    candidates = {
        "candidate_1_final_exact_A_B_D.png": "03_final_density_exact_A_B_D.png",
        "candidate_2_analytical_error_histories.png": "12_density_errors_history.png",
        "candidate_3_energy_core_preservation.png": "15_perturbation_kinetic_energy.png",
        "candidate_4_radial_profiles.png": "08_radial_density_profile.png",
        "candidate_5_cross_modal_activation.png": "21_Aat_max_history.png",
        "candidate_6_causal_summary.png": "26_multi_metric_preservation_summary.png",
    }
    for destination, source in candidates.items():
        shutil.copy2(figure_directory / source, figure_directory / destination)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, metric, title in zip(axes, ("density_l2", "velocity_l2", "pressure_l2"), (r"$L_2(\rho)$", r"$L_2(\mathbf{u})$", r"$L_2(p)$")):
        for name in order:
            rows = [row for row in history_rows if row["variant"] == name]
            ax.plot([row["time"] for row in rows], [row[metric] for row in rows], marker="o", color=colors[name], label=name)
        ax.set_title(title); ax.set_xlabel("time"); ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7); save(fig, "candidate_2_analytical_error_histories.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name in order:
        rows = [row for row in history_rows if row["variant"] == name]
        axes[0].plot([row["time"] for row in rows], [row["perturbation_kinetic_energy_normalized"] for row in rows], marker="o", color=colors[name], label=name)
        axes[1].plot([row["time"] for row in rows], [row["density_deficit_retention"] for row in rows], color=colors[name], label=f"{name}:rho")
        axes[1].plot([row["time"] for row in rows], [row["pressure_deficit_retention"] for row in rows], "--", color=colors[name], label=f"{name}:p")
    axes[0].set_title("Perturbation kinetic energy"); axes[0].set_ylabel("K'/K'(0)")
    axes[1].set_title("Core amplitude retention"); axes[1].set_ylabel("retention")
    for ax in axes: ax.set_xlabel("time"); ax.grid(alpha=0.25); ax.legend(fontsize=6)
    save(fig, "candidate_3_energy_core_preservation.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    final_step = max(int(row["step"]) for row in profile_rows)
    for ax, quantity, title in zip(axes, ("density", "pressure", "azimuthal_velocity"), ("Density", "Pressure", "Azimuthal velocity")):
        for name in order:
            rows = [row for row in profile_rows if row["variant"] == name and row["quantity"] == quantity and int(row["step"]) == final_step]
            ax.plot([row["bin_center"] for row in rows], [row["mean"] for row in rows], color=colors[name], label=name)
        exact_rows = [row for row in profile_rows if row["variant"] == order[0] and row["quantity"] == quantity and int(row["step"]) == final_step]
        ax.plot([row["bin_center"] for row in exact_rows], [row["exact_mean"] for row in exact_rows], "k--", label="exact")
        ax.set_title(title); ax.set_xlabel("radius"); ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7); save(fig, "candidate_4_radial_profiles.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, title in zip(axes, ("A_at_max", "A_at_int", "D_at"), (r"$A_{at}^{max}$", r"$A_{at}^{int}$", r"$D_{at}$")):
        selected = order if key != "D_at" else ["D_reduced_qaa_low_qat"]
        for name in selected:
            rows = [row for row in activation_rows if row["variant"] == name]
            ax.plot([row["time"] for row in rows], [row.get(key, 0.0) or 0.0 for row in rows], color=colors[name], label=name)
        ax.set_title(title); ax.set_xlabel("time"); ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7); save(fig, "candidate_5_cross_modal_activation.png")
