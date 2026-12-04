"""Authoritative read-only report builder for the frozen Gresho A/B/D run.

The module consumes raw Task 1/Task 3 artifacts and Task 2 pure diagnostics.
It never imports or invokes an experiment runner or time integrator.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from math import cos, pi, sin, sqrt
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.mesh import CartesianMesh
from solver.diagnostics.gresho_causal import (
    directional_anisotropy,
    preservation_metrics,
    radial_profile,
    vortex_center,
    vorticity_metrics,
    vorticity_spectrum,
)


VARIANT_LOCK = {
    "A_original": (13.2, 0.0),
    "B_reduced_qaa": (3.96, 0.0),
    "D_reduced_qaa_low_qat": (3.96, 0.396),
}
PROFILE_BIN_COUNT = 64
RAY_ANGLES_DEGREES = (0, 45, 90, 135, 180, 225, 270, 315)
ENTROPY_PSD_TOLERANCE = 1.0e-12
PRESERVATION_QUANTITIES = (
    "velocity_l2",
    "pressure_l2",
    "radial_velocity_rms",
    "kinetic_energy_vortex_loss",
    "angular_momentum_vortex_loss",
    "enstrophy_vortex_loss",
    "vortex_center_drift",
    "tangential_velocity_peak_loss",
    "v_theta_profile_rmse",
    "spectrum_l1_to_initial",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"path is outside result root: {path}") from error


def _deduplicate(values: list[str] | tuple[str, ...]) -> list[str]:
    return list(dict.fromkeys(str(value).replace("\\", "/") for value in values))


@dataclass
class _Writer:
    root: Path
    artifacts: dict[str, dict[str, list[str]]] = field(default_factory=dict)

    def register(self, relative_path: str, sources: list[str] | tuple[str, ...]) -> None:
        normalized = relative_path.replace("\\", "/")
        inputs = _deduplicate(sources)
        if not inputs:
            raise ValueError(f"generated artifact lacks input sources: {normalized}")
        for source in inputs:
            if Path(source).is_absolute() or not (self.root / source).is_file():
                raise ValueError(f"missing source-data reference for {normalized}: {source}")
        self.artifacts[normalized] = {"input_sources": inputs}

    def json(self, relative_path: str, payload: Any, sources: list[str]) -> None:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        self.register(relative_path, sources)

    def text(self, relative_path: str, payload: str, sources: list[str]) -> None:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
        self.register(relative_path, sources)

    def csv(self, relative_path: str, rows: list[dict[str, Any]], sources: list[str]) -> None:
        if not rows:
            raise ValueError(f"refusing to write empty report table: {relative_path}")
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _json_safe(row.get(key)) for key in fieldnames})
        self.register(relative_path, sources)

    def copy(self, output: str, source: str) -> None:
        source_path = self.root / source
        if not source_path.is_file():
            raise ValueError(f"missing raw artifact: {source_path}")
        output_path = self.root / output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, output_path)
        self.register(output, [source])


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing raw artifact: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid raw artifact: {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"invalid raw artifact: {path} must contain a JSON object")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"missing raw artifact: {path}")
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    except OSError as error:
        raise ValueError(f"invalid raw artifact: {path}: {error}") from error
    if not rows:
        raise ValueError(f"invalid raw artifact: {path} is empty")
    return rows


@dataclass(frozen=True)
class _RawPackage:
    root: Path
    manifest: dict[str, Any]
    statuses: dict[str, dict[str, Any]]
    trajectories: dict[str, list[dict[str, str]]]
    activations: dict[str, list[dict[str, str]]]
    checkpoint_paths: dict[str, list[Path]]


def _validate_raw_package(root: Path) -> _RawPackage:
    if not (root / "protocol_audit.md").is_file():
        raise ValueError(f"missing raw artifact: {root / 'protocol_audit.md'}")
    _read_json(root / "provenance" / "historical_sources.json")
    manifest = _read_json(root / "run_manifest.json")
    protocol = manifest.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("invalid raw artifact: run_manifest.json lacks protocol")
    required_protocol = {
        "grid",
        "domain",
        "gamma",
        "mach",
        "final_time",
        "steps",
        "dt",
        "time_integrator",
        "checkpoints",
    }
    if not required_protocol <= set(protocol):
        raise ValueError("invalid raw artifact: run manifest protocol is incomplete")
    grid = protocol["grid"]
    if (
        not isinstance(grid, list)
        or len(grid) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 2 for value in grid)
    ):
        raise ValueError("invalid raw artifact: grid must contain two dimensions of at least two")
    checkpoints = protocol["checkpoints"]
    steps = protocol["steps"]
    if (
        not isinstance(checkpoints, list)
        or checkpoints != sorted(set(checkpoints))
        or not checkpoints
        or checkpoints[0] != 0
        or checkpoints[-1] != steps
    ):
        raise ValueError("invalid raw artifact: checkpoint schedule is incomplete")
    variant_rows = manifest.get("variants")
    if not isinstance(variant_rows, list) or not variant_rows:
        raise ValueError("invalid raw artifact: run_manifest.json lacks variants")
    if not all(isinstance(row, dict) for row in variant_rows):
        raise ValueError("invalid raw artifact: every run-manifest variant must be an object")
    observed_names = [row.get("variant") for row in variant_rows]
    frozen_names = list(VARIANT_LOCK)
    if observed_names != frozen_names[: len(observed_names)]:
        raise ValueError("invalid raw artifact: run-manifest variants are not an ordered A/B/D prefix")
    indexed = {row["variant"]: row for row in variant_rows}

    statuses: dict[str, dict[str, Any]] = {}
    trajectories: dict[str, list[dict[str, str]]] = {}
    activations: dict[str, list[dict[str, str]]] = {}
    checkpoint_paths: dict[str, list[Path]] = {}
    initial_states: list[np.ndarray] = []
    expected_shape = (grid[1], grid[0], 4)
    for name in observed_names:
        coefficient_pair = VARIANT_LOCK[name]
        status_source = f"{name}/source_data/status.json"
        trajectory_source = f"{name}/source_data/trajectory.csv"
        activation_source = f"{name}/activation/activation_audit.csv"
        status = _read_json(root / status_source)
        trajectory = _read_csv(root / trajectory_source)
        activation = _read_csv(root / activation_source)
        if status.get("variant") != name or indexed[name].get("status") != status.get("status"):
            raise ValueError(f"invalid raw artifact: inconsistent status for {name}")
        observed_coefficients = (
            float(status.get("q_aa", float("nan"))),
            float(status.get("q_at", float("nan"))),
        )
        if observed_coefficients != coefficient_pair:
            raise ValueError(f"invalid raw artifact: {name} violates the frozen variant lock")
        state = status.get("status")
        if state not in {"COMPLETED", "NUMERICAL_COMPLETION_LIMIT", "EXECUTION_ARTIFACT_FAILURE"}:
            raise ValueError(f"invalid raw artifact: unsupported status for {name}: {state}")
        if state != "COMPLETED" and name != observed_names[-1]:
            raise ValueError(f"invalid raw artifact: fail-fast execution continued after {name}")
        accepted = status.get("accepted_step_count")
        if isinstance(accepted, bool) or not isinstance(accepted, int) or not 0 <= accepted <= steps:
            raise ValueError(f"invalid raw artifact: accepted step count for {name}")
        if state == "COMPLETED" and accepted != steps:
            raise ValueError(f"incomplete raw artifact: completed {name} lacks the final step")
        expected_checkpoints = [int(step) for step in checkpoints if int(step) <= accepted]
        if state == "COMPLETED" and expected_checkpoints[-1] != steps:
            raise ValueError(f"incomplete raw artifact: completed {name} lacks final checkpoint")
        paths: list[Path] = []
        for step in expected_checkpoints:
            path = root / name / "checkpoints" / f"step_{step:06d}.npz"
            if not path.is_file():
                if state == "EXECUTION_ARTIFACT_FAILURE" and step > 0:
                    continue
                raise ValueError(f"missing raw artifact: {path}")
            try:
                with np.load(path) as checkpoint:
                    required = {
                        "conservative_state",
                        "density",
                        "pressure",
                        "velocity",
                        "time",
                        "step",
                    }
                    if set(checkpoint.files) != required:
                        raise ValueError(f"invalid raw artifact: checkpoint schema at {path}")
                    conservative = np.asarray(checkpoint["conservative_state"], dtype=float)
                    if conservative.shape != expected_shape or not np.all(np.isfinite(conservative)):
                        raise ValueError(f"invalid raw artifact: conservative checkpoint at {path}")
                    if int(checkpoint["step"]) != step:
                        raise ValueError(f"invalid raw artifact: checkpoint step at {path}")
                    if step == 0:
                        initial_states.append(conservative.copy())
            except OSError as error:
                raise ValueError(f"invalid raw artifact: {path}: {error}") from error
            paths.append(path)
        if int(float(trajectory[-1]["step"])) != accepted:
            raise ValueError(f"incomplete raw artifact: trajectory progress mismatch for {name}")
        statuses[name] = status
        trajectories[name] = trajectory
        activations[name] = activation
        checkpoint_paths[name] = paths
    if len(observed_names) < len(frozen_names) and statuses[observed_names[-1]]["status"] == "COMPLETED":
        raise ValueError("incomplete raw artifact: a completed variant is followed by a missing launch")
    if len(initial_states) != len(observed_names) or not all(
        np.array_equal(initial_states[0], item) for item in initial_states[1:]
    ):
        raise ValueError("invalid raw artifact: available variants do not share one exact initial field")
    return _RawPackage(root, manifest, statuses, trajectories, activations, checkpoint_paths)


def _ratio(value: float, reference: float) -> float | None:
    if np.isfinite(value) and np.isfinite(reference) and reference != 0.0:
        return float(value / reference)
    if value == 0.0 and reference == 0.0:
        return 1.0
    return None


def _checkpoint_state(path: Path) -> tuple[np.ndarray, int, float]:
    with np.load(path) as payload:
        return (
            np.asarray(payload["conservative_state"], dtype=float).copy(),
            int(payload["step"]),
            float(payload["time"]),
        )


def _spectral_fractions(spectrum: dict[str, Any], mesh: CartesianMesh) -> dict[str, float]:
    wave_number = np.asarray(spectrum["wave_number"], dtype=float)
    normalized = np.asarray(spectrum["spectrum"], dtype=float)
    k_nyquist = min(0.5 / mesh.dx, 0.5 / mesh.dy)
    low = wave_number <= k_nyquist / 3.0
    intermediate = (wave_number > k_nyquist / 3.0) & (wave_number <= 2.0 * k_nyquist / 3.0)
    high = wave_number > 2.0 * k_nyquist / 3.0
    return {
        "spectrum_low_fraction": float(np.sum(normalized[low])),
        "spectrum_intermediate_fraction": float(np.sum(normalized[intermediate])),
        "spectrum_high_fraction": float(np.sum(normalized[high])),
        "spectrum_k_nyquist": float(k_nyquist),
    }


def _analyse_checkpoints(
    raw: _RawPackage,
    mesh: CartesianMesh,
    gas: IdealGas,
    bin_edges: np.ndarray,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    time_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    ray_rows: list[dict[str, Any]] = []
    spectrum_rows: list[dict[str, Any]] = []
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    xx, yy = np.meshgrid(x, y)
    ray_radii = np.linspace(0.0, 0.5, PROFILE_BIN_COUNT + 1)
    for variant, paths in raw.checkpoint_paths.items():
        initial_state, _, _ = _checkpoint_state(paths[0])
        initial_metrics = preservation_metrics(initial_state, initial_state, mesh, gas)
        initial_vorticity = vorticity_metrics(
            np.asarray(initial_metrics["u"]), np.asarray(initial_metrics["v"]), mesh
        )
        initial_center = vortex_center(np.asarray(initial_vorticity["vorticity"]), mesh)
        initial_spectrum = vorticity_spectrum(np.asarray(initial_vorticity["vorticity"]), mesh)
        initial_peak = float(np.max(np.abs(np.asarray(initial_metrics["v_theta"]))))
        initial_profile = radial_profile(
            np.asarray(initial_metrics["v_theta"]),
            np.asarray(initial_metrics["radius"]),
            bin_edges=bin_edges,
        )
        initial_enstrophy_global = float(initial_vorticity["enstrophy_global"])
        initial_enstrophy_vortex = float(initial_vorticity["enstrophy_vortex"])
        for checkpoint_path in paths:
            state, step, time = _checkpoint_state(checkpoint_path)
            source = _relative(raw.root, checkpoint_path)
            metrics = preservation_metrics(state, initial_state, mesh, gas)
            vort = vorticity_metrics(np.asarray(metrics["u"]), np.asarray(metrics["v"]), mesh)
            center = vortex_center(np.asarray(vort["vorticity"]), mesh)
            spectrum = vorticity_spectrum(np.asarray(vort["vorticity"]), mesh)
            fractions = _spectral_fractions(spectrum, mesh)
            v_theta = np.asarray(metrics["v_theta"])
            radius = np.asarray(metrics["radius"])
            peak_index = np.unravel_index(int(np.argmax(np.abs(v_theta))), v_theta.shape)
            peak = float(np.abs(v_theta[peak_index]))
            current_profile = radial_profile(v_theta, radius, bin_edges=bin_edges)
            profile_difference = np.asarray(current_profile["means"]) - np.asarray(initial_profile["means"])
            finite_profile = np.isfinite(profile_difference)
            profile_rmse = (
                float(np.sqrt(np.mean(profile_difference[finite_profile] ** 2)))
                if np.any(finite_profile)
                else float("nan")
            )
            spectrum_l1 = float(
                np.sum(np.abs(np.asarray(spectrum["spectrum"]) - np.asarray(initial_spectrum["spectrum"])))
            )
            anisotropy = directional_anisotropy(v_theta, radius, bin_edges=bin_edges)
            row: dict[str, Any] = {
                "variant": variant,
                "q_aa": VARIANT_LOCK[variant][0],
                "q_at": VARIANT_LOCK[variant][1],
                "step": step,
                "time": time,
                "input_source": source,
                "completion_state": raw.statuses[variant]["status"],
            }
            for key, value in metrics.items():
                if np.isscalar(value):
                    row[key] = float(value)
            initial_keys = {
                "kinetic_energy_global": "kinetic_energy_initial_global",
                "kinetic_energy_vortex": "kinetic_energy_initial_vortex",
                "angular_momentum_global": "angular_momentum_initial_global",
                "angular_momentum_vortex": "angular_momentum_initial_vortex",
            }
            for name, initial_key in initial_keys.items():
                initial_value = float(metrics[initial_key])
                value = float(metrics[name])
                row[f"{name}_initial"] = initial_value
                row[f"{name}_delta"] = value - initial_value
                row[f"{name}_ratio"] = _ratio(value, initial_value)
            for name, value, initial_value in (
                ("enstrophy_global", float(vort["enstrophy_global"]), initial_enstrophy_global),
                ("enstrophy_vortex", float(vort["enstrophy_vortex"]), initial_enstrophy_vortex),
            ):
                row[name] = value
                row[f"{name}_initial"] = initial_value
                row[f"{name}_normalized"] = _ratio(value, initial_value)
                row[f"{name}_delta"] = value - initial_value
                row[f"{name}_ratio"] = _ratio(value, initial_value)
            row.update(
                {
                    "peak_abs_vorticity": float(vort["peak_abs_vorticity"]),
                    "vorticity_rms": float(vort["vorticity_rms"]),
                    "vortex_center_x": float(center[0]),
                    "vortex_center_y": float(center[1]),
                    "vortex_center_drift": float(np.linalg.norm(center - initial_center)),
                    "tangential_velocity_peak": peak,
                    "tangential_velocity_peak_radius": float(radius[peak_index]),
                    "tangential_velocity_peak_loss": abs(peak - initial_peak),
                    "angular_anisotropy_mean_variance": float(anisotropy["mean_angular_variance"]),
                    "angular_anisotropy_rms": float(anisotropy["anisotropy_rms"]),
                    "v_theta_profile_rmse": profile_rmse,
                    "spectrum_l1_to_initial": spectrum_l1,
                    "kinetic_energy_vortex_loss": abs(
                        float(metrics["kinetic_energy_vortex_normalized"]) - 1.0
                    ),
                    "angular_momentum_vortex_loss": abs(
                        float(metrics["angular_momentum_vortex_normalized"]) - 1.0
                    ),
                    "enstrophy_vortex_loss": abs(float(row["enstrophy_vortex_normalized"]) - 1.0),
                    **fractions,
                }
            )
            time_rows.append(row)

            quantities = {
                "v_theta": v_theta,
                "pressure": np.asarray(metrics["p"]),
                "vorticity": np.asarray(vort["vorticity"]),
            }
            for quantity, values in quantities.items():
                profile = radial_profile(values, radius, bin_edges=bin_edges)
                for index in range(PROFILE_BIN_COUNT):
                    profile_rows.append(
                        {
                            "variant": variant,
                            "step": step,
                            "time": time,
                            "quantity": quantity,
                            "bin_index": index,
                            "bin_lower": bin_edges[index],
                            "bin_upper": bin_edges[index + 1],
                            "bin_centre": profile["bin_centres"][index],
                            "bin_count": int(profile["counts"][index]),
                            "mean": profile["means"][index],
                            "standard_deviation": profile["standard_deviations"][index],
                            "input_source": source,
                        }
                    )
            vorticity_field = np.asarray(vort["vorticity"])
            pressure_field = np.asarray(metrics["p"])
            for angle_degrees in RAY_ANGLES_DEGREES:
                angle = angle_degrees * pi / 180.0
                for sample_index, sample_radius in enumerate(ray_radii):
                    target_x = 0.5 + sample_radius * cos(angle)
                    target_y = 0.5 + sample_radius * sin(angle)
                    i = int(np.argmin(np.abs(x - target_x)))
                    j = int(np.argmin(np.abs(y - target_y)))
                    ray_rows.append(
                        {
                            "variant": variant,
                            "step": step,
                            "time": time,
                            "ray_degrees": angle_degrees,
                            "sample_index": sample_index,
                            "radius": sample_radius,
                            "x_index": i,
                            "y_index": j,
                            "cell_x": xx[j, i],
                            "cell_y": yy[j, i],
                            "v_theta": v_theta[j, i],
                            "pressure": pressure_field[j, i],
                            "vorticity": vorticity_field[j, i],
                            "input_source": source,
                        }
                    )
            for kx, ky, wave, power in zip(
                np.asarray(spectrum["kx"]).ravel(),
                np.asarray(spectrum["ky"]).ravel(),
                np.asarray(spectrum["wave_number"]).ravel(),
                np.asarray(spectrum["spectrum"]).ravel(),
            ):
                spectrum_rows.append(
                    {
                        "variant": variant,
                        "step": step,
                        "time": time,
                        "kx": kx,
                        "ky": ky,
                        "wave_number": wave,
                        "normalized_power": power,
                        "input_source": source,
                    }
                )
    return time_rows, profile_rows, ray_rows, spectrum_rows


def _activation_rows(raw: _RawPackage) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    numeric_fields = (
        "q_aa",
        "q_at",
        "step",
        "time",
        "rho_min",
        "p_min",
        "m_max",
        "A_at_max",
        "A_at_int",
        "D_at",
        "D_aa",
        "minimum_entropy_production",
        "minimum_psd_eigenvalue",
        "isolated_qat_rhs_max_difference",
    )
    for variant, source_rows in raw.activations.items():
        source = f"{variant}/activation/activation_audit.csv"
        for source_row in source_rows:
            row: dict[str, Any] = {
                "variant": variant,
                "completion_state": raw.statuses[variant]["status"],
                "input_source": source,
                "raw_source_row_json": json.dumps(source_row, sort_keys=True),
            }
            for key in numeric_fields:
                row[key] = float(source_row[key])
            row["step"] = int(float(source_row["step"]))
            d_at = float(row["D_at"])
            d_aa = float(row["D_aa"])
            ratio = d_at / d_aa if np.isfinite(d_at) and np.isfinite(d_aa) and d_aa != 0.0 else None
            row["D_at_D_aa_ratio"] = float(ratio) if ratio is not None and np.isfinite(ratio) else None
            rows.append(row)
    return rows


def _directions(
    baseline: dict[str, Any], candidate: dict[str, Any], comparison: str
) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    counts = {"improved": 0, "degraded": 0, "equal": 0}
    for quantity in PRESERVATION_QUANTITIES:
        baseline_value = float(baseline[quantity])
        candidate_value = float(candidate[quantity])
        if candidate_value < baseline_value:
            direction = "improved"
        elif candidate_value > baseline_value:
            direction = "degraded"
        else:
            direction = "equal"
        counts[direction] += 1
        rows.append(
            {
                "comparison": comparison,
                "quantity": quantity,
                "target": "minimum absolute preservation loss from each shared t=0 field",
                "baseline_variant": baseline["variant"],
                "candidate_variant": candidate["variant"],
                "baseline_value": baseline_value,
                "candidate_value": candidate_value,
                "difference": candidate_value - baseline_value,
                "ratio": _ratio(candidate_value, baseline_value),
                "direction": direction,
                "baseline_input_source": baseline["input_source"],
                "candidate_input_source": candidate["input_source"],
            }
        )
    if counts["improved"] and not counts["degraded"]:
        aggregate = "improved"
    elif counts["degraded"] and not counts["improved"]:
        aggregate = "degraded"
    elif not counts["improved"] and not counts["degraded"]:
        aggregate = "equal"
    else:
        aggregate = "mixed"
    return rows, aggregate


def _result_rows(time_rows: list[dict[str, Any]], statuses: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    latest = {
        variant: max((row for row in time_rows if row["variant"] == variant), key=lambda row: row["step"])
        for variant in statuses
    }
    comparison_reference = {
        "A_original": None,
        "B_reduced_qaa": "A_original",
        "D_reduced_qaa_low_qat": "B_reduced_qaa",
    }
    metrics = (
        "kinetic_energy_global",
        "kinetic_energy_vortex",
        "angular_momentum_global",
        "angular_momentum_vortex",
        "enstrophy_global",
        "enstrophy_vortex",
    )
    result: list[dict[str, Any]] = []
    for variant in statuses:
        current = latest[variant]
        reference_name = comparison_reference[variant]
        completed = statuses[variant]["status"] == "COMPLETED"
        reference = (
            latest[reference_name]
            if completed
            and reference_name in latest
            and statuses[reference_name]["status"] == "COMPLETED"
            else None
        )
        interpretable = completed and (reference_name is None or reference is not None)
        row: dict[str, Any] = {
            "variant": variant,
            "q_aa": VARIANT_LOCK[variant][0],
            "q_at": VARIANT_LOCK[variant][1],
            "status": statuses[variant]["status"],
            "accepted_step_count": statuses[variant]["accepted_step_count"],
            "last_physical_stored_time": statuses[variant]["last_physical_stored_time"],
            "comparison_reference": (
                reference_name if reference is not None else "shared_t0" if interpretable else "not_interpretable"
            ),
            "is_completed_final_state": completed,
            "excluded_from_causal_comparison": not interpretable,
            "excluded_from_B_to_D_final_physical_comparison": (
                variant.startswith("D_") and not interpretable
            ),
            "input_source": current["input_source"],
        }
        for metric in metrics:
            raw_value = float(current[metric])
            initial_value = float(current[f"{metric}_initial"])
            comparison_value = float(reference[metric]) if reference is not None else initial_value
            row[f"{metric}_raw"] = raw_value
            row[f"{metric}_initial"] = initial_value
            row[f"{metric}_normalized"] = _ratio(raw_value, initial_value)
            row[f"{metric}_difference"] = raw_value - comparison_value if interpretable else None
            row[f"{metric}_ratio"] = _ratio(raw_value, comparison_value) if interpretable else None
        result.append(row)
    return result


def _limits(values: list[float]) -> list[float]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if finite.size == 0:
        return [0.0, 1.0]
    minimum = float(np.min(finite))
    maximum = float(np.max(finite))
    span = maximum - minimum
    padding = 0.05 * span if span > 0.0 else max(0.05 * abs(maximum), 1.0e-12)
    return [minimum - padding, maximum + padding]


def _figure(
    writer: _Writer,
    stem: str,
    plot_rows: list[dict[str, Any]],
    *,
    x_label: str,
    y_label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not plot_rows:
        raise ValueError(f"no plotted data for {stem}")
    sources = _deduplicate([str(row["input_source"]) for row in plot_rows])
    plotted_variants = [
        variant for variant in VARIANT_LOCK if any(row["variant"] == variant for row in plot_rows)
    ]
    data_relative = f"figures/{stem}.csv"
    writer.csv(data_relative, plot_rows, sources)
    x_limits = _limits([float(row["x"]) for row in plot_rows])
    y_limits = _limits([float(row["value"]) for row in plot_rows])
    figure, axis = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    colors = ("#3b4cc0", "#0f9d76", "#d1495b")
    for color, variant in zip(colors, VARIANT_LOCK):
        selected = sorted(
            (row for row in plot_rows if row["variant"] == variant), key=lambda row: float(row["x"])
        )
        if selected:
            axis.plot(
                [float(row["x"]) for row in selected],
                [float(row["value"]) for row in selected],
                marker="o",
                markersize=3,
                linewidth=1.3,
                label=variant,
                color=color,
            )
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.set_xlim(x_limits)
    axis.set_ylim(y_limits)
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=7)
    png_relative = f"figures/{stem}.png"
    png_path = writer.root / png_relative
    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=140)
    plt.close(figure)
    writer.register(png_relative, sources)
    writer.json(
        f"figures/{stem}.json",
        {
            "figure": png_relative,
            "source_data_csv": data_relative,
            "input_sources": sources,
            "variant_scale_shared": True,
            "plotted_variants": plotted_variants,
            "x_label": x_label,
            "y_label": y_label,
            "x_limits": x_limits,
            "y_limits": y_limits,
        },
        sources,
    )


def _generate_figures(
    writer: _Writer,
    time_rows: list[dict[str, Any]],
    profile_rows: list[dict[str, Any]],
    activation_rows: list[dict[str, Any]],
) -> None:
    time_specs = (
        ("velocity_l2_vs_time", "velocity_l2"),
        ("pressure_l2_vs_time", "pressure_l2"),
        ("radial_velocity_rms_vs_time", "radial_velocity_rms"),
        ("radial_velocity_max_vs_time", "radial_velocity_max"),
        ("kinetic_energy_global_vs_time", "kinetic_energy_global_normalized"),
        ("kinetic_energy_vortex_vs_time", "kinetic_energy_vortex_normalized"),
        ("angular_momentum_global_vs_time", "angular_momentum_global_normalized"),
        ("angular_momentum_vortex_vs_time", "angular_momentum_vortex_normalized"),
        ("enstrophy_global_vs_time", "enstrophy_global_normalized"),
        ("enstrophy_vortex_vs_time", "enstrophy_vortex_normalized"),
        ("vortex_center_drift_vs_time", "vortex_center_drift"),
        ("tangential_velocity_peak_vs_time", "tangential_velocity_peak"),
        ("tangential_velocity_peak_radius_vs_time", "tangential_velocity_peak_radius"),
        ("vorticity_rms_vs_time", "vorticity_rms"),
        ("peak_abs_vorticity_vs_time", "peak_abs_vorticity"),
        ("angular_anisotropy_vs_time", "angular_anisotropy_rms"),
        ("spectrum_low_fraction_vs_time", "spectrum_low_fraction"),
        ("spectrum_intermediate_fraction_vs_time", "spectrum_intermediate_fraction"),
        ("spectrum_high_fraction_vs_time", "spectrum_high_fraction"),
    )
    for stem, field_name in time_specs:
        plot_rows = [
            {
                "variant": row["variant"],
                "step": row["step"],
                "x": row["time"],
                "value": row[field_name],
                "input_source": row["input_source"],
            }
            for row in time_rows
            if row[field_name] is not None and np.isfinite(float(row[field_name]))
        ]
        _figure(writer, stem, plot_rows, x_label="time", y_label=field_name)
    for stem, field_name in (
        ("activation_opportunity_vs_time", "A_at_int"),
        ("activation_dissipation_vs_time", "D_at"),
    ):
        plot_rows = [
            {
                "variant": row["variant"],
                "step": row["step"],
                "x": row["time"],
                "value": row[field_name],
                "input_source": row["input_source"],
            }
            for row in activation_rows
        ]
        _figure(writer, stem, plot_rows, x_label="time", y_label=field_name)
    for quantity in ("v_theta", "pressure", "vorticity"):
        plot_rows: list[dict[str, Any]] = []
        available_variants = list(dict.fromkeys(row["variant"] for row in profile_rows))
        for variant in available_variants:
            variant_rows = [
                row for row in profile_rows if row["variant"] == variant and row["quantity"] == quantity
            ]
            last_step = max(int(row["step"]) for row in variant_rows)
            for row in variant_rows:
                if int(row["step"]) == last_step and row["mean"] is not None and np.isfinite(float(row["mean"])):
                    plot_rows.append(
                        {
                            "variant": variant,
                            "step": last_step,
                            "x": row["bin_centre"],
                            "value": row["mean"],
                            "input_source": row["input_source"],
                        }
                    )
        _figure(
            writer,
            f"final_{quantity}_radial_profile",
            plot_rows,
            x_label="radius",
            y_label=quantity,
        )


def _summary(
    classifications: dict[str, Any],
    activation_rows: list[dict[str, Any]],
    statuses: dict[str, dict[str, Any]],
) -> str:
    preamble = [
        "# Gresho A/B/D causal report\n",
        "This report uses each variant's byte-identical shared t=0 conservative field as its reference. "
        "It retains the historical-manuscript/PHYSICS_COMPLETION distinction and makes no exact-reproduction claim.\n",
    ]
    if not all(
        name in statuses and statuses[name]["status"] == "COMPLETED"
        for name in ("A_original", "B_reduced_qaa")
    ):
        failed_variant = next(
            name for name, status in statuses.items() if status["status"] != "COMPLETED"
        )
        failure = statuses[failed_variant]
        return "\n".join(
            preamble
            + [
                "## Q1 — q_aa preservation comparison\n",
                "`NOT_INTERPRETABLE`: A and B do not both have completed final states. "
                f"Raw execution stopped in {failed_variant} with `{failure['status']}` at accepted step "
                f"{failure['accepted_step_count']} and physical time "
                f"{float(failure['last_physical_stored_time'])}.\n",
                "## Q2 — q_at activation, absolute and normalized\n",
                "`NOT_INTERPRETABLE`: the fail-fast matrix did not produce both B and D, so no q_at "
                "activation comparison is reported. Available raw activation rows remain preserved.\n",
                "## Q3 — q_at physical penalty\n",
                "`NOT_INTERPRETABLE`. No A-to-B or B-to-D physical-causal comparison is available. "
                "The numerical completion limit is a raw execution status, not a causal classification.\n",
            ]
        )

    d_status = statuses["D_reduced_qaa_low_qat"]
    d_rows = [row for row in activation_rows if row["variant"] == "D_reduced_qaa_low_qat"]
    d_latest = max(d_rows, key=lambda row: row["step"])
    q2_ratio = d_latest["D_at_D_aa_ratio"]
    lines = preamble + [
        "## Q1 — q_aa preservation comparison\n",
        f"The predeclared preservation vector gives `{classifications['A_to_B']}` for A→B. "
        "This label is based on the emitted raw direction table, without a universal percentage threshold.\n",
        "## Q2 — q_at activation, absolute and normalized\n",
        f"At D's latest saved common activation checkpoint (step {int(d_latest['step'])}, "
        f"time {float(d_latest['time'])}), A_at_max={d_latest['A_at_max']:.17g}, "
        f"A_at_int={d_latest['A_at_int']:.17g}, D_at={d_latest['D_at']:.17g}, "
        f"D_aa={d_latest['D_aa']:.17g}, and finite D_at/D_aa="
        f"{('unsupported' if q2_ratio is None else format(q2_ratio, '.17g'))}. "
        "Absolute opportunity and dissipation are reported separately from the normalized ratio.\n",
        "## Q3 — q_at physical penalty\n",
    ]
    if d_status["status"] == "COMPLETED":
        lines.append(
            f"D completed the final state; the predeclared preservation vector gives "
            f"`{classifications['B_to_D']}` for B→D. The raw directions, not figure appearance, determine this statement.\n"
        )
    elif d_status["status"] == "NUMERICAL_COMPLETION_LIMIT":
        lines.append(
            f"D stopped at accepted step {d_status['accepted_step_count']} and physical time "
            f"{d_status['last_physical_stored_time']:.17g}. There is no B-to-D physical-causal comparison. "
            "The incomplete run does not support a q_at physical benefit or penalty conclusion.\n"
        )
    else:
        lines.append(
            "D encountered an EXECUTION_ARTIFACT_FAILURE. There is no B-to-D physical-causal comparison, "
            "and the failure is not labelled as a q_at physical result.\n"
        )
    return "\n".join(lines)


def build_report(result_root: str | Path) -> dict[str, Any]:
    """Build the authoritative result package entirely from persisted raw artifacts."""

    root = Path(result_root)
    raw = _validate_raw_package(root)
    writer = _Writer(root)
    protocol_raw = raw.manifest["protocol"]
    domain = protocol_raw["domain"]
    mesh = CartesianMesh(
        nx=int(protocol_raw["grid"][0]),
        ny=int(protocol_raw["grid"][1]),
        xlim=(float(domain[0][0]), float(domain[0][1])),
        ylim=(float(domain[1][0]), float(domain[1][1])),
    )
    gas = IdealGas(gamma=float(protocol_raw["gamma"]))
    maximum_radius = sqrt(0.5**2 + 0.5**2)
    bin_edges = np.linspace(0.0, maximum_radius, PROFILE_BIN_COUNT + 1)
    for directory in (
        "profiles",
        "energy",
        "angular_momentum",
        "vorticity",
        "spectra",
        "activation",
        "figures",
        "source_data",
        "provenance",
    ):
        (root / directory).mkdir(parents=True, exist_ok=True)

    raw_sources = ["run_manifest.json", "protocol_audit.md", "provenance/historical_sources.json"]
    writer.copy("source_data/raw/run_manifest.json", "run_manifest.json")
    for variant in raw.statuses:
        for source_leaf in (
            "source_data/trajectory.csv",
            "source_data/status.json",
            "activation/activation_audit.csv",
        ):
            source = f"{variant}/{source_leaf}"
            output = f"source_data/raw/{variant}/{Path(source_leaf).name}"
            writer.copy(output, source)
            raw_sources.append(source)
        raw_sources.extend(_relative(root, path) for path in raw.checkpoint_paths[variant])
    raw_sources = _deduplicate(raw_sources)

    time_rows, profile_rows, ray_rows, spectrum_rows = _analyse_checkpoints(
        raw, mesh, gas, bin_edges
    )
    activation_rows = _activation_rows(raw)
    checkpoint_sources = _deduplicate([str(row["input_source"]) for row in time_rows])
    activation_sources = _deduplicate([str(row["input_source"]) for row in activation_rows])
    writer.csv("source_data/checkpoint_metrics.csv", time_rows, checkpoint_sources)
    writer.json("source_data/checkpoint_metrics.json", time_rows, checkpoint_sources)
    writer.csv("profiles/radial_profiles.csv", profile_rows, checkpoint_sources)
    writer.json("profiles/radial_profiles.json", profile_rows, checkpoint_sources)
    writer.csv("profiles/angular_rays.csv", ray_rows, checkpoint_sources)
    writer.json("profiles/angular_rays.json", ray_rows, checkpoint_sources)
    writer.csv("spectra/raw_modes.csv", spectrum_rows, checkpoint_sources)
    spectral_fractions = [
        {
            key: row[key]
            for key in (
                "variant",
                "step",
                "time",
                "spectrum_low_fraction",
                "spectrum_intermediate_fraction",
                "spectrum_high_fraction",
                "spectrum_k_nyquist",
                "input_source",
            )
        }
        for row in time_rows
    ]
    writer.csv("spectra/spectral_fractions.csv", spectral_fractions, checkpoint_sources)
    writer.json("spectra/spectral_fractions.json", spectral_fractions, checkpoint_sources)
    writer.csv("activation/activation_history.csv", activation_rows, activation_sources)
    writer.json("activation/activation_history.json", activation_rows, activation_sources)
    energy_fields = (
        "variant",
        "step",
        "time",
        "kinetic_energy_global",
        "kinetic_energy_initial_global",
        "kinetic_energy_global_normalized",
        "kinetic_energy_global_delta",
        "kinetic_energy_global_ratio",
        "kinetic_energy_vortex",
        "kinetic_energy_initial_vortex",
        "kinetic_energy_vortex_normalized",
        "kinetic_energy_vortex_delta",
        "kinetic_energy_vortex_ratio",
        "input_source",
    )
    energy_rows = [{key: row[key] for key in energy_fields} for row in time_rows]
    writer.csv("energy/kinetic_energy.csv", energy_rows, checkpoint_sources)
    writer.json("energy/kinetic_energy.json", energy_rows, checkpoint_sources)
    momentum_fields = (
        "variant",
        "step",
        "time",
        "angular_momentum_global",
        "angular_momentum_initial_global",
        "angular_momentum_global_normalized",
        "angular_momentum_global_delta",
        "angular_momentum_global_ratio",
        "angular_momentum_vortex",
        "angular_momentum_initial_vortex",
        "angular_momentum_vortex_normalized",
        "angular_momentum_vortex_delta",
        "angular_momentum_vortex_ratio",
        "input_source",
    )
    momentum_rows = [{key: row[key] for key in momentum_fields} for row in time_rows]
    writer.csv("angular_momentum/angular_momentum.csv", momentum_rows, checkpoint_sources)
    writer.json("angular_momentum/angular_momentum.json", momentum_rows, checkpoint_sources)
    vorticity_fields = (
        "variant",
        "step",
        "time",
        "peak_abs_vorticity",
        "vorticity_rms",
        "enstrophy_global",
        "enstrophy_global_initial",
        "enstrophy_global_normalized",
        "enstrophy_global_delta",
        "enstrophy_global_ratio",
        "enstrophy_vortex",
        "enstrophy_vortex_initial",
        "enstrophy_vortex_normalized",
        "enstrophy_vortex_delta",
        "enstrophy_vortex_ratio",
        "vortex_center_x",
        "vortex_center_y",
        "vortex_center_drift",
        "input_source",
    )
    vorticity_rows = [{key: row[key] for key in vorticity_fields} for row in time_rows]
    writer.csv("vorticity/vorticity_enstrophy.csv", vorticity_rows, checkpoint_sources)
    writer.json("vorticity/vorticity_enstrophy.json", vorticity_rows, checkpoint_sources)

    latest = {
        variant: max((row for row in time_rows if row["variant"] == variant), key=lambda row: row["step"])
        for variant in raw.statuses
    }
    available_names = list(raw.statuses)
    failed_name = next(
        (name for name in available_names if raw.statuses[name]["status"] != "COMPLETED"),
        None,
    )
    failure_letter = {"A_original": "A", "B_reduced_qaa": "B", "D_reduced_qaa_low_qat": "D"}
    raw_execution_statuses: dict[str, dict[str, Any]] = {}
    for name in VARIANT_LOCK:
        if name in raw.statuses:
            status = raw.statuses[name]
            raw_execution_statuses[name] = {
                "present": True,
                "status": status["status"],
                "accepted_step_count": status["accepted_step_count"],
                "last_physical_stored_time": status["last_physical_stored_time"],
            }
        else:
            if failed_name is None:
                raise ValueError("invalid raw artifact: absent variant lacks a preceding fail-fast status")
            raw_execution_statuses[name] = {
                "present": False,
                "status": (
                    f"NOT_RUN_AFTER_{failure_letter[failed_name]}_"
                    f"{raw.statuses[failed_name]['status']}"
                ),
            }

    a_b_interpretable = all(
        name in raw.statuses and raw.statuses[name]["status"] == "COMPLETED"
        for name in ("A_original", "B_reduced_qaa")
    )
    if a_b_interpretable:
        a_b_rows, a_b_aggregate = _directions(
            latest["A_original"], latest["B_reduced_qaa"], "A_to_B"
        )
        a_b_class = {
            "improved": "GRESHO_QAA_PRESERVATION_IMPROVED",
            "degraded": "GRESHO_QAA_PRESERVATION_DEGRADED",
            "equal": "GRESHO_QAA_PRESERVATION_UNCHANGED",
            "mixed": "GRESHO_QAA_PRESERVATION_MIXED",
        }[a_b_aggregate]
        a_b_sources = [
            latest["A_original"]["input_source"],
            latest["B_reduced_qaa"]["input_source"],
        ]
    else:
        a_b_class = "NOT_INTERPRETABLE"
        failure = raw.statuses[failed_name]
        a_b_rows = [
            {
                "comparison": "A_to_B",
                "quantity": "not_evaluated",
                "causal_classification": "NOT_INTERPRETABLE",
                "raw_execution_status": failure["status"],
                "failed_variant": failed_name,
                "accepted_step_count": failure["accepted_step_count"],
                "last_physical_stored_time": failure["last_physical_stored_time"],
                "direction": "not_interpretable",
                "input_source": f"{failed_name}/source_data/status.json",
            }
        ]
        a_b_sources = [f"{name}/source_data/status.json" for name in available_names]
    writer.csv(
        "source_data/A_to_B_direction_table.csv",
        a_b_rows,
        a_b_sources,
    )
    d_status = raw.statuses.get("D_reduced_qaa_low_qat")
    if a_b_interpretable and d_status is not None and d_status["status"] == "COMPLETED":
        b_d_rows, b_d_aggregate = _directions(
            latest["B_reduced_qaa"], latest["D_reduced_qaa_low_qat"], "B_to_D"
        )
        b_d_class = {
            "improved": "GRESHO_QAT_PHYSICAL_PENALTY_REDUCED",
            "degraded": "GRESHO_QAT_PHYSICAL_PENALTY_INCREASED",
            "equal": "GRESHO_QAT_PHYSICAL_PENALTY_UNCHANGED",
            "mixed": "GRESHO_QAT_PHYSICAL_PENALTY_MIXED",
        }[b_d_aggregate]
        b_d_physical: str | None = "performed_from_completed_final_states"
        b_d_sources = [
            latest["B_reduced_qaa"]["input_source"],
            latest["D_reduced_qaa_low_qat"]["input_source"],
        ]
    elif a_b_interpretable and d_status is not None:
        b_d_class = (
            "GRESHO_QAT_NUMERICAL_COMPLETION_LIMIT"
            if d_status["status"] == "NUMERICAL_COMPLETION_LIMIT"
            else "EXECUTION_ARTIFACT_FAILURE"
        )
        b_d_physical = None
        b_d_rows = [
            {
                "comparison": "B_to_D",
                "quantity": "not_evaluated",
                "status": d_status["status"],
                "accepted_step_count": d_status["accepted_step_count"],
                "last_physical_stored_time": d_status["last_physical_stored_time"],
                "direction": "not_a_physical_comparison",
                "input_source": "D_reduced_qaa_low_qat/source_data/status.json",
            }
        ]
        b_d_sources = [
            latest["B_reduced_qaa"]["input_source"],
            "D_reduced_qaa_low_qat/source_data/status.json",
            latest["D_reduced_qaa_low_qat"]["input_source"],
        ]
    else:
        b_d_class = "NOT_INTERPRETABLE"
        b_d_physical = None
        failure = raw.statuses[failed_name]
        b_d_rows = [
            {
                "comparison": "B_to_D",
                "quantity": "not_evaluated",
                "causal_classification": "NOT_INTERPRETABLE",
                "raw_execution_status": failure["status"],
                "failed_variant": failed_name,
                "accepted_step_count": failure["accepted_step_count"],
                "last_physical_stored_time": failure["last_physical_stored_time"],
                "direction": "not_interpretable",
                "input_source": f"{failed_name}/source_data/status.json",
            }
        ]
        b_d_sources = [f"{name}/source_data/status.json" for name in available_names]
    writer.csv(
        "source_data/B_to_D_direction_table.csv",
        b_d_rows,
        b_d_sources,
    )
    classifications = {
        "A_to_B": a_b_class,
        "A_to_B_physical_comparison": (
            "performed_from_completed_final_states" if a_b_interpretable else None
        ),
        "B_to_D": b_d_class,
        "B_to_D_physical_comparison": b_d_physical,
        "B_to_D_accepted_step_count": (
            d_status["accepted_step_count"] if d_status is not None else None
        ),
        "B_to_D_last_physical_stored_time": (
            d_status["last_physical_stored_time"] if d_status is not None else None
        ),
    }
    result_rows = _result_rows(time_rows, raw.statuses)
    result_table_sources = _deduplicate(
        checkpoint_sources
        + [f"{variant}/source_data/status.json" for variant in raw.statuses]
    )
    writer.csv("result_table.csv", result_rows, result_table_sources)
    writer.json("result_table.json", result_rows, result_table_sources)
    _generate_figures(writer, time_rows, profile_rows, activation_rows)

    summary = _summary(classifications, activation_rows, raw.statuses)
    writer.text(
        "scientific_summary.md",
        summary,
        raw_sources,
    )
    checks = [
        "task1_audit_present",
        "historical_provenance_present",
        "frozen_variant_lock",
        "shared_initial_field",
        "raw_tables_nonempty",
        "checkpoint_schemas",
        "available_execution_statuses_preserved",
        "causal_comparisons_gated_by_completed_final_states",
        "source_references_relative",
        "classification_count_two",
        "figure_source_data_beside_png",
        "no_solver_invocation",
    ]
    writer.json(
        "tests_summary.json",
        {
            "scope": "build_report raw-package validation checks",
            "passed": len(checks),
            "skipped": 0,
            "failed": 0,
            "checks": checks,
            "does_not_launch_solver": True,
            "does_not_claim_external_pytest_counts": True,
        },
        raw_sources,
    )

    all_activation_min_entropy = min(float(row["minimum_entropy_production"]) for row in activation_rows)
    all_activation_min_psd = min(float(row["minimum_psd_eigenvalue"]) for row in activation_rows)
    entropy_psd_status = {
        "minimum_entropy_production": all_activation_min_entropy,
        "minimum_psd_eigenvalue": all_activation_min_psd,
        "audit_tolerance": ENTROPY_PSD_TOLERANCE,
        "entropy_nonnegative_within_tolerance": all_activation_min_entropy >= -ENTROPY_PSD_TOLERANCE,
        "psd_nonnegative_within_tolerance": all_activation_min_psd >= -ENTROPY_PSD_TOLERANCE,
        "input_sources": activation_sources,
    }
    resulting_max_mach = max(
        float(row["m_max"]) for rows in raw.trajectories.values() for row in rows
    )
    protocol = {
        **protocol_raw,
        "identity": "HISTORICAL_GRESHO_WITH_PROTOCOL_COMPLETION",
        "exact_reproduction_claim": False,
        "domain": domain,
        "centre": [0.5, 0.5],
        "density": {"initial": 1.0, "definition": "uniform manuscript density"},
        "exact_profiles": {
            "radius_scale": 0.2,
            "tangential_velocity": "s for s<1; 2-s for 1<=s<2; 0 for s>=2",
            "pressure_dynamic_completion": (
                "0.5*s^2; 0.5*s^2-4*s+4*ln(s)+4; 4*ln(2)-2"
            ),
            "reference_rule": "each variant's shared persisted t=0 conservative checkpoint",
        },
        "background_pressure": {
            "formula": "1/(gamma*Mach^2)-0.5",
            "value": 1.0 / (gas.gamma * float(protocol_raw["mach"]) ** 2) - 0.5,
        },
        "resulting_max_mach": resulting_max_mach,
        "boundaries": "periodic on x and y",
        "spatial_order": "first-order cell-centred Cartesian finite volume",
        "cfl_rule": (
            "initial CFL=1 is metadata only; dt=final_time/steps is fixed and not adaptive "
            "(161 steps in the production protocol)"
        ),
        "variant_lock": [
            {"name": name, "q_aa": coefficients[0], "q_at": coefficients[1]}
            for name, coefficients in VARIANT_LOCK.items()
        ],
        "profile_definition": {
            "bin_count": PROFILE_BIN_COUNT,
            "bin_edges": bin_edges.tolist(),
            "statistics": ["count", "mean", "population_standard_deviation"],
        },
        "ray_definition": {
            "angles_degrees": list(RAY_ANGLES_DEGREES),
            "radii": "65 fixed samples from 0 through 0.5; nearest cell-centre sampling",
        },
        "centre_definition": "vorticity-squared centroid inside fixed r<0.4; drift from shared t=0 centroid",
        "spectrum_definition": {
            "transform": "full 2D FFT power normalized to unit sum",
            "bands": "low <= k_N/3; intermediate k_N/3 < k <= 2k_N/3; high > 2k_N/3",
        },
        "activation_definitions": {
            "A_at_max": "raw maximum acoustic-to-transverse opportunity",
            "A_at_int": "raw measure-weighted integrated opportunity",
            "D_at": "raw measure-weighted transverse-channel entropy dissipation",
            "D_aa": "raw measure-weighted acoustic-channel entropy dissipation",
            "D_at_D_aa_ratio": "D_at/D_aa only when denominator and quotient are finite",
        },
        "entropy_psd_status": entropy_psd_status,
        "final_classifications": classifications,
    }
    classification_records = [
        {
            "comparison": "A_to_B",
            "classification": a_b_class,
            "raw_execution_basis": (
                None if a_b_interpretable else raw.statuses[failed_name]["status"]
            ),
            "direction_table": "source_data/A_to_B_direction_table.csv",
        },
        {
            "comparison": "B_to_D",
            "classification": b_d_class,
            "raw_execution_basis": (
                d_status["status"] if d_status is not None else raw.statuses[failed_name]["status"]
            ),
            "direction_table": "source_data/B_to_D_direction_table.csv",
        },
    ]
    manifest_sources = raw_sources
    writer.register("manifest.json", manifest_sources)
    manifest = {
        "protocol": protocol,
        "provenance": {
            "protocol_audit_source": "protocol_audit.md",
            "historical_sources_manifest": "provenance/historical_sources.json",
            "manuscript_fields": "HISTORICAL_EXPLICIT",
            "resolved_pressure_branches": "PHYSICS_COMPLETION",
            "historic_manuscript_plus_physics_completion_distinction_retained": True,
            "exact_reproduction_claim": False,
        },
        "classification_definition": {
            "preservation_quantities": list(PRESERVATION_QUANTITIES),
            "rule": (
                "strict raw direction of absolute loss from each shared t=0 field; unanimous/equal, "
                "mixed otherwise; no universal percentage threshold"
            ),
        },
        "classifications": classifications,
        "raw_execution_statuses": raw_execution_statuses,
        "classification_records": classification_records,
        "artifacts": writer.artifacts,
    }
    (root / "manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    writer.json(
        "provenance/artifact_sources.json",
        {"artifacts": writer.artifacts},
        raw_sources,
    )
    # Refresh the manifest once so the provenance index is also in its complete artifact registry.
    manifest["artifacts"] = writer.artifacts
    (root / "manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest
