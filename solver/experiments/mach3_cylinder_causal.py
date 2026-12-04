"""Frozen Mach-3 O-grid cylinder causal experiment for q_aa and q_at."""

from __future__ import annotations

from collections.abc import Callable
import csv
import json
from pathlib import Path

import numpy as np

from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.curvilinear_fv import curvilinear_initial_timestep, curvilinear_rhs
from solver.core.curvilinear_mesh import OGridMesh
from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive, pressure, primitive_to_conservative
from solver.core.time_integrator import advance_ssp_rk3_fixed_dt
from solver.diagnostics.cylinder import bow_shock_front_diagnostics, centerline_bow_shock_metrics, local_bow_shock_crossing, upper_lower_symmetry_error
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation, proposed_cross_mode_flux_with_diagnostics


Q_AA_ORIGINAL = 13.2
Q_AA_REDUCED = 3.96
Q_AT_SCREEN = (0.396, 1.188, 3.96)
SHARPNESS_RATIO_LIMIT = 0.95
STABILITY_DEGRADATION_RATIO = 1.25
STABILITY_FIELDS = (
    "final_front_hf_rms",
    "final_symmetry_error",
    "final_front_high_mode_energy",
    "final_max_abs_tangential_velocity",
    "final_transverse_kinetic_energy",
)


def frozen_protocol() -> dict[str, object]:
    """Return the auditable protocol before any expensive state evolution."""

    return {
        "physics": {"equations": "2D inviscid Euler", "gamma": 1.4, "diameter": 1.0, "mach": 3.0},
        "mesh": {
            "nr": 32,
            "ntheta": 128,
            "r_inner": 0.5,
            "r_outer": 8.0,
            "stretch": 3.0,
            "indexing": "(radial, circumferential)",
            "orientation": "radial wall-to-farfield; increasing polar angle; upstream ray nearest theta=pi",
        },
        "boundaries": {"inner": "inviscid slip reflection", "outer": "uniform Mach-3 far field"},
        "discretization": {"space": "first-order curvilinear finite volume", "time": "SSP-RK3", "initial_cfl": 0.1, "final_time": 2.0},
        "flux": {"implementation": "solver.fluxes.proposed_cross_mode.proposed_cross_mode_flux_with_diagnostics"},
        "diagnostics": {
            "corrected_width": "local-p50-anchored-v1",
            "legacy_width": "independent-last-crossing-audit-only-v1",
            "front_hf_rms": "eight-ray-plus-minus-12deg-quadratic-three-point-v1",
        },
        "historical_reference": {
            "status": "NOT_FOUND_READ_ONLY",
            "provenance": "No 64x256 HLLE cylinder field/reference artifact is present in the workspace; it will not be regenerated.",
            "stretch_evidence": {
                "published_source": 3.0,
                "published_source_location": "tmp/pdfs/paper.txt:1362-1367",
                "existing_implementation": 3.0,
                "existing_implementation_location": "solver/core/curvilinear_mesh.py:23",
                "conflicting_frozen_record_claim": 3.3,
                "resolution": "Use published/existing-implementation value 3.0; record 3.3 only as a discrepancy.",
            },
        },
    }


def variant_flux(q_aa: float, q_at: float) -> tuple[Callable[[np.ndarray, np.ndarray, np.ndarray, IdealGas], np.ndarray], dict[str, float]]:
    """Bind coefficients to the sole frozen cross-mode flux implementation."""

    q_aa = float(q_aa)
    q_at = float(q_at)
    if (q_aa, q_at) not in {(Q_AA_ORIGINAL, 0.0), (Q_AA_REDUCED, 0.0), *((Q_AA_REDUCED, value) for value in Q_AT_SCREEN)}:
        raise ValueError("cylinder protocol permits only the predeclared q_aa/q_at points")
    audit = {"m_max": 0.0, "cross_mode_opportunity_max": 0.0, "cross_mode_opportunity_integrated": 0.0}

    def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
        value, diagnostics = proposed_cross_mode_flux_with_diagnostics(left, right, normal, gas, q_aa=q_aa, q_at=q_at)
        m = np.asarray(diagnostics["m"], dtype=float)
        chi_a = np.asarray(diagnostics["chi_a"], dtype=float)
        delta_t = np.asarray(diagnostics["j"][2], dtype=float)
        opportunity = chi_a * delta_t * delta_t
        audit["m_max"] = max(audit["m_max"], float(np.max(m)))
        audit["cross_mode_opportunity_max"] = max(audit["cross_mode_opportunity_max"], float(np.max(opportunity)))
        audit["cross_mode_opportunity_integrated"] += float(np.sum(opportunity))
        return value

    return flux, audit


def assess_ab(original: dict[str, object], reduced: dict[str, object]) -> dict[str, object]:
    """Apply the predeclared A/B causal branch without attempting q_at selection."""

    if str(original.get("status")) != "COMPLETED" or str(reduced.get("status")) != "COMPLETED":
        return {"classification": "CYLINDER_PROTOCOL_FAILURE", "q_at_scan_permitted": False, "reason": "one or both A/B runs did not complete physically"}
    width_fields = ("final_centerline_width", "final_frontal_mean_width")
    ratios = {field: float(reduced[field]) / float(original[field]) for field in width_fields}
    sharper = all(np.isfinite(value) and value <= SHARPNESS_RATIO_LIMIT for value in ratios.values())
    stability_ratios = {field: float(reduced[field]) / float(original[field]) for field in STABILITY_FIELDS}
    degraded = tuple(field for field, value in stability_ratios.items() if np.isfinite(value) and value >= STABILITY_DEGRADATION_RATIO)
    less_stable = len(degraded) >= 2
    if sharper and less_stable:
        classification = "CYLINDER_QAA_SHARPNESS_STABILITY_SEPARATION = PASS"
    elif sharper:
        classification = "CYLINDER_QAA_SHARPENING_ONLY"
    else:
        classification = "CYLINDER_QAA_SHARPENING_NOT_REPRODUCED"
    return {
        "classification": classification,
        "q_at_scan_permitted": classification == "CYLINDER_QAA_SHARPNESS_STABILITY_SEPARATION = PASS",
        "width_ratio_to_A": ratios,
        "stability_ratio_to_A": stability_ratios,
        "degraded_stability_metrics": list(degraded),
        "predeclared_thresholds": {"width_ratio_limit": SHARPNESS_RATIO_LIMIT, "stability_ratio": STABILITY_DEGRADATION_RATIO, "minimum_degraded_metrics": 2},
    }


def _interface_states(state: np.ndarray, mesh: OGridMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return internal radial and periodic angular interfaces with face lengths."""

    radial_vector = mesh.radial_face_vectors_for_left[1:mesh.nr]
    radial_length = np.linalg.norm(radial_vector, axis=-1)
    radial_normal = radial_vector / radial_length[..., None]
    theta_vector = mesh.theta_face_vectors_for_lower
    theta_length = np.linalg.norm(theta_vector, axis=-1)
    theta_normal = theta_vector / theta_length[..., None]
    left = np.concatenate((state[:-1].reshape(-1, 4), state.reshape(-1, 4)), axis=0)
    right = np.concatenate((state[1:].reshape(-1, 4), np.roll(state, 1, axis=1).reshape(-1, 4)), axis=0)
    normal = np.concatenate((radial_normal.reshape(-1, 2), theta_normal.reshape(-1, 2)), axis=0)
    lengths = np.concatenate((radial_length.ravel(), theta_length.ravel()))
    return left, right, normal, lengths


def _interface_entropy_psd_diagnostics(state: np.ndarray, mesh: OGridMesh, gas: IdealGas, q_aa: float, q_at: float) -> dict[str, float]:
    left, right, normal, lengths = _interface_states(state, mesh)
    dissipation, diagnostics = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=q_at)
    entropy_jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    production = np.einsum("ni,nij,nj->n", entropy_jump, dissipation, entropy_jump)
    primitive_left = conservative_to_primitive(left, gas)
    primitive_right = conservative_to_primitive(right, gas)
    rho = 0.5 * (primitive_left[:, 0] + primitive_right[:, 0])
    p = 0.5 * (primitive_left[:, 3] + primitive_right[:, 3])
    sound = np.sqrt(gas.gamma * p / rho)
    delta_t = np.asarray(diagnostics["j"][2])
    opportunity = np.asarray(diagnostics["chi_a"]) * (delta_t * sound) ** 2
    base, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=0.0)
    d_at = np.einsum("ni,nij,nj->n", entropy_jump, dissipation - base, entropy_jump)
    zero, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=0.0, q_at=0.0)
    d_aa = np.einsum("ni,nij,nj->n", entropy_jump, base - zero, entropy_jump)
    return {
        "minimum_interface_entropy_production": float(np.min(production)),
        "minimum_psd_eigenvalue": float(np.min(np.linalg.eigvalsh(dissipation))),
        "cross_mode_opportunity_max_checkpoint": float(np.max(opportunity)),
        "cross_mode_opportunity_integrated_checkpoint": float(np.sum(opportunity * lengths)),
        "D_aa": float(np.sum(d_aa * lengths)),
        "D_at": float(np.sum(d_at * lengths)),
    }


def _state_diagnostics(state: np.ndarray, mesh: OGridMesh, gas: IdealGas, q_aa: float, q_at: float) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    primitive = conservative_to_primitive(state, gas)
    p = pressure(state, gas)
    centerline = centerline_bow_shock_metrics(state, mesh, gas)
    front = bow_shock_front_diagnostics(state, mesh, gas, far_pressure=1.0)
    angle = np.arctan2(mesh.cell_centers[..., 1], mesh.cell_centers[..., 0])
    radius = np.linalg.norm(mesh.cell_centers, axis=-1)
    sector = np.abs(np.angle(np.exp(1j * (angle - np.pi)))) <= np.deg2rad(12.0)
    shock_zone = sector & (radius >= 0.5) & (radius <= 1.5)
    tangential_velocity = -np.sin(angle) * primitive[..., 1] + np.cos(angle) * primitive[..., 2]
    dynamic_pressure = 0.5 * gas.gamma * 3.0**2
    cp = (p[0] - 1.0) / dynamic_pressure
    cp_mismatch = float(np.max(np.abs(cp - cp[::-1])))
    cp_modes = np.fft.rfft(cp - np.mean(cp))
    cp_high_start = max(2, mesh.ntheta // 4)
    radial = np.linalg.norm(mesh.cell_centers[:, 0], axis=-1)
    polar_index = int(np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(mesh.cell_centers[0, :, 1], mesh.cell_centers[0, :, 0]) - np.pi))))))
    profile = p[:, polar_index]
    crossing = local_bow_shock_crossing(radial, profile, far_pressure=1.0)
    front_radii = np.asarray(front["front_radii"])
    row: dict[str, object] = {
        "rho_min": float(np.min(state[..., 0])),
        "p_min": float(np.min(p)),
        "centerline_width": float(centerline["shock_width_10_90"]),
        "centerline_standoff": float(centerline["standoff_distance"]),
        "legacy_centerline_width": float(centerline["legacy_shock_width_10_90"]),
        "legacy_centerline_standoff_radius": float(centerline["legacy_standoff_radius"]),
        "frontal_mean_width": float(np.mean([float(item["width"]) for item in front["crossings"]])),
        "front_hf_rms": float(front["rms_local_radial_cells"]),
        "front_high_mode_energy": float(front["front_high_mode_energy"]),
        "symmetry_error": upper_lower_symmetry_error(state),
        "max_symmetric_front_mismatch": float(np.max(np.abs(front_radii - front_radii[::-1]))),
        "max_abs_tangential_velocity": float(np.max(np.abs(tangential_velocity[shock_zone]))),
        "transverse_kinetic_energy": float(np.sum(0.5 * state[..., 0] * tangential_velocity**2 * shock_zone * mesh.areas)),
        "stagnation_region_pressure": float(p[0, polar_index]),
        "surface_cp_symmetry_error": cp_mismatch,
        "surface_pressure_high_mode_energy": float(np.sum(np.abs(cp_modes[cp_high_start:]) ** 2) / mesh.ntheta**2),
        "cp_l2_error_hlle_64x256": float("nan"),
        "standoff_error_hlle_64x256": float("nan"),
        **_interface_entropy_psd_diagnostics(state, mesh, gas, q_aa, q_at),
    }
    sources = {
        "state": state,
        "pressure": p,
        "density": state[..., 0],
        "centerline_radius": radial,
        "centerline_pressure": profile,
        "centerline_candidates_p10": np.asarray(crossing["candidates"]["p10"]),
        "centerline_candidates_p50": np.asarray(crossing["candidates"]["p50"]),
        "centerline_candidates_p90": np.asarray(crossing["candidates"]["p90"]),
        "surface_cp": cp,
        "surface_angle": angle[0],
        "front_ray_angles": np.asarray(front["ray_angles"]),
        "front_radii": front_radii,
        "front_high_pass": np.asarray(front["high_pass_residual"]),
    }
    return row, sources


def run_variant(
    name: str,
    q_aa: float,
    q_at: float,
    output_directory: object,
    *,
    nr: int = 32,
    ntheta: int = 128,
    final_time: float = 2.0,
) -> dict[str, object]:
    """Run one predeclared point with common initial-CFL fixed SSP-RK3 dt."""

    flux, audit = variant_flux(q_aa, q_at)
    gas = IdealGas()
    mesh = OGridMesh(nr=nr, ntheta=ntheta, stretch=float(frozen_protocol()["mesh"]["stretch"]))
    farfield = np.array([1.0, 3.0 * np.sqrt(gas.gamma), 0.0, 1.0])
    state = np.broadcast_to(primitive_to_conservative(farfield, gas), mesh.shape + (4,)).copy()
    provisional_dt = curvilinear_initial_timestep(state, mesh, gas, cfl=0.1)
    steps = int(np.ceil(final_time / provisional_dt))
    dt = final_time / steps
    checkpoint_steps = tuple(sorted(set(np.rint(np.linspace(steps / 4.0, steps, 4)).astype(int))))
    directory = Path(output_directory) / name
    directory.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, object]] = []
    status = "COMPLETED"
    error: str | None = None
    previous_step = 0
    try:
        for checkpoint_step in checkpoint_steps:
            segment_steps = checkpoint_step - previous_step
            state, _ = advance_ssp_rk3_fixed_dt(
                state, segment_steps * dt, dt,
                lambda current: curvilinear_rhs(current, mesh, reflect_slip_state, farfield, flux, gas), gas,
            )
            previous_step = checkpoint_step
            metrics, sources = _state_diagnostics(state, mesh, gas, q_aa, q_at)
            metrics["time"] = checkpoint_step * dt
            rows.append(metrics)
            np.savez(directory / f"checkpoint_step_{checkpoint_step:05d}.npz", **sources)
    except (ValueError, FloatingPointError) as caught:
        status = "FAILED_NONPHYSICAL" if "nonphysical" in str(caught).lower() else "FAILED_DIAGNOSTIC"
        error = str(caught)
        np.savez(directory / "last_physical_state.npz", state=state, time=previous_step * dt)
    row: dict[str, object] = {
        "variant": name, "q_aa": q_aa, "q_at": q_at, "status": status, "error": error,
        "dt": dt, "initial_cfl_dt": provisional_dt, "steps": steps, "final_time_requested": final_time,
        "completed_time": previous_step * dt, "m_max": audit["m_max"],
        "cross_mode_opportunity_max_flux_calls": audit["cross_mode_opportunity_max"],
        "cross_mode_opportunity_integrated_flux_calls": audit["cross_mode_opportunity_integrated"],
        "checkpoint_times": [item["time"] for item in rows], "case_directory": str(directory), "state": state,
    }
    if rows:
        row.update({f"final_{key}": value for key, value in rows[-1].items() if key != "time"})
    (directory / "checkpoints.json").write_text(json.dumps(_json_safe(rows), indent=2, allow_nan=False), encoding="utf-8")
    (directory / "case_row.json").write_text(json.dumps(_json_safe({key: value for key, value in row.items() if key != "state"}), indent=2, allow_nan=False), encoding="utf-8")
    return row


def _json_safe(value: object) -> object:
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


def _public_row(row: dict[str, object]) -> dict[str, object]:
    """Drop in-memory state retained only for conditional q_at activation."""

    return {key: value for key, value in row.items() if key != "state"}


def _final_source(row: dict[str, object]) -> dict[str, np.ndarray]:
    directory = Path(str(row["case_directory"]))
    paths = sorted(directory.glob("checkpoint_step_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no checkpoint source data found for {row['variant']}")
    with np.load(paths[-1]) as source:
        return {name: np.asarray(source[name]) for name in source.files}


def write_artifacts(root: Path, rows: list[dict[str, object]], decision: dict[str, object]) -> dict[str, object]:
    """Write the required A/B table, source-derived figures, and Chinese summary."""

    root = Path(root)
    public_rows = [_public_row(row) for row in rows]
    fields = sorted({key for row in public_rows for key in row})
    with (root / "result_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: json.dumps(_json_safe(value), ensure_ascii=False) if isinstance(value, (list, dict)) else _json_safe(value) for key, value in row.items()} for row in public_rows])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = {str(row["variant"]): _final_source(row) for row in public_rows}
    meshes = {name: OGridMesh(nr=data["pressure"].shape[0], ntheta=data["pressure"].shape[1], stretch=float(frozen_protocol()["mesh"]["stretch"])) for name, data in source.items()}
    color_limits = {
        field: (min(float(np.min(data[field])) for data in source.values()), max(float(np.max(data[field])) for data in source.values()))
        for field in ("pressure", "density")
    }
    plots: list[str] = []

    figure, axes = plt.subplots(len(public_rows), 2, figsize=(9, 3.6 * len(public_rows)), constrained_layout=True, squeeze=False)
    for row, axis_pair in zip(public_rows, axes):
        name = str(row["variant"]); data = source[name]; mesh = meshes[name]
        for axis, field, label in zip(axis_pair, ("pressure", "density"), ("pressure", "density")):
            image = axis.pcolormesh(mesh.vertices[..., 0], mesh.vertices[..., 1], data[field], shading="flat", vmin=color_limits[field][0], vmax=color_limits[field][1])
            figure.colorbar(image, ax=axis)
            axis.set(title=f"{name}: {label}", aspect="equal", xlabel="x/D", ylabel="y/D")
    path = root / "pressure_density_comparison.png"; figure.savefig(path, dpi=180); plt.close(figure); plots.append(path.name)

    figure, axes = plt.subplots(1, len(public_rows), figsize=(4.5 * len(public_rows), 4), constrained_layout=True, squeeze=False)
    for row, axis in zip(public_rows, axes[0]):
        name = str(row["variant"]); data = source[name]; mesh = meshes[name]
        image = axis.pcolormesh(mesh.vertices[..., 0], mesh.vertices[..., 1], data["pressure"], shading="flat", vmin=color_limits["pressure"][0], vmax=color_limits["pressure"][1])
        figure.colorbar(image, ax=axis); axis.set(xlim=(-1.8, 0.1), ylim=(-0.8, 0.8), aspect="equal", title=name, xlabel="x/D", ylabel="y/D")
    path = root / "bow_shock_front_zoom.png"; figure.savefig(path, dpi=180); plt.close(figure); plots.append(path.name)

    figure, axis = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    for row in public_rows:
        data = source[str(row["variant"])]
        axis.plot(data["centerline_radius"], data["centerline_pressure"], label=str(row["variant"]))
    axis.set(xlabel="radial distance / D", ylabel="pressure", title="centerline radial profiles"); axis.legend(); axis.grid(alpha=0.25)
    path = root / "centerline_pressure_profiles.png"; figure.savefig(path, dpi=180); plt.close(figure); plots.append(path.name)

    figure, axis = plt.subplots(figsize=(5.8, 4.0), constrained_layout=True)
    axis.bar([str(row["variant"]) for row in public_rows], [float(row["final_frontal_mean_width"]) for row in public_rows])
    axis.set(ylabel="corrected frontal mean W10-90 / D", title="local-p50-anchored bow-shock width")
    path = root / "bow_shock_width_comparison.png"; figure.savefig(path, dpi=180); plt.close(figure); plots.append(path.name)

    figure, axis = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    for row in public_rows:
        data = source[str(row["variant"])]
        axis.plot(np.rad2deg(data["front_ray_angles"] - np.pi), data["front_high_pass"], marker="o", label=str(row["variant"]))
    axis.set(xlabel="angle from upstream (degrees)", ylabel="three-point high-pass residual / D", title="front angular residual"); axis.legend(); axis.grid(alpha=0.25)
    path = root / "front_angular_high_pass.png"; figure.savefig(path, dpi=180); plt.close(figure); plots.append(path.name)

    figure, axis = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    for row in public_rows:
        data = source[str(row["variant"])]
        axis.plot(np.rad2deg(data["front_ray_angles"] - np.pi), data["front_radii"], marker="o", label=str(row["variant"]))
    axis.set(xlabel="angle from upstream (degrees)", ylabel="p50 front radius / D", title="bow-shock front position"); axis.legend(); axis.grid(alpha=0.25)
    path = root / "bow_shock_front_position.png"; figure.savefig(path, dpi=180); plt.close(figure); plots.append(path.name)

    figure, axis = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    for row in public_rows:
        data = source[str(row["variant"])]
        axis.plot(np.rad2deg(data["surface_angle"]), data["surface_cp"], label=str(row["variant"]))
    axis.set(xlabel="surface angle (degrees)", ylabel="Cp", title="surface pressure coefficient"); axis.legend(); axis.grid(alpha=0.25)
    path = root / "surface_cp.png"; figure.savefig(path, dpi=180); plt.close(figure); plots.append(path.name)

    figure, axis = plt.subplots(figsize=(5.8, 4.0), constrained_layout=True)
    for row in public_rows:
        axis.scatter(float(row["final_frontal_mean_width"]), float(row["final_front_hf_rms"]), label=str(row["variant"]))
    axis.set(xlabel="corrected bow-shock thickness / D (left is sharper)", ylabel="front HF-RMS (down is steadier)", title="sharpness-stability scatter"); axis.legend(); axis.grid(alpha=0.25)
    path = root / "width_vs_front_rms.png"; figure.savefig(path, dpi=180); plt.close(figure); plots.append(path.name)

    lines = ["# Mach-3 圆柱弓形激波因果实验", "", f"A/B 分类：`{decision['classification']}`。", "", "校正宽度采用局部 p50 锚定；历史独立末交叉宽度仅作审计，不参与因果判定。", "", "64×256 HLLE 历史辅助参考在工作区中不可用，未重新生成。", "", "| 变体 | q_aa | q_at | 中心线 W10-90/D | 前缘均值 W10-90/D | 前沿 HF-RMS |", "|---|---:|---:|---:|---:|---:|"]
    for row in public_rows:
        lines.append(f"| {row['variant']} | {float(row['q_aa']):.3g} | {float(row['q_at']):.3g} | {float(row['final_centerline_width']):.6g} | {float(row['final_frontal_mean_width']):.6g} | {float(row['final_front_hf_rms']):.6g} |")
    (root / "scientific_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"csv": "result_table.csv", "summary": "scientific_summary.md", "plots": plots, "source_data": "A_original/ and B_reduced_qaa/ checkpoint_step_*.npz"}


def postprocess_existing_experiment(root: Path) -> dict[str, object]:
    """Add required read-only-derived artifacts to an already completed run."""

    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = write_artifacts(root, list(manifest["rows"]), dict(manifest["causal_decision"]))
    manifest["artifacts"] = artifacts
    manifest_path.write_text(json.dumps(_json_safe(manifest), indent=2, allow_nan=False), encoding="utf-8")
    return manifest


def assess_stage0(row: dict[str, object]) -> dict[str, object]:
    """Audit reproducibility without treating legacy width as a fitting target."""

    completed = str(row.get("status")) == "COMPLETED"
    checks = {
        "physical_minima": float(row.get("final_rho_min", 1.0)) > 0.0 and float(row.get("final_p_min", 1.0)) > 0.0,
        "domain_audit": float(row.get("m_max", 0.0)) <= 5.0,
        "bow_structure": np.isfinite(float(row.get("final_centerline_width", 1.0))) and np.isfinite(float(row.get("final_frontal_mean_width", 1.0))),
        "front_metric": np.isfinite(float(row.get("final_front_hf_rms", 1.0))),
        "surface_response": np.isfinite(float(row.get("final_stagnation_region_pressure", 1.0))),
        "entropy_psd": float(row.get("final_minimum_interface_entropy_production", 0.0)) >= -1.0e-11 and float(row.get("final_minimum_psd_eigenvalue", 0.0)) >= -1.0e-11,
    }
    passed = completed and all(checks.values())
    return {
        "classification": "STAGE0_REPRODUCTION_AUDIT_PASSED" if passed else "STAGE0_REPRODUCTION_AUDIT_FAILED",
        "passed": passed,
        "checks": checks,
        "legacy_width_is_audit_only": True,
        "reference_limit": "No read-only 64x256 HLLE reference field is available; Cp/stand-off reference errors are reported unavailable and cannot be regenerated.",
    }


def activation_gate(reduced_row: dict[str, object]) -> dict[str, object]:
    """Verify nonzero q_at opportunity and tangential residual change before Stage 2."""

    state = reduced_row.get("state")
    if not isinstance(state, np.ndarray) or state.ndim != 3 or state.shape[-1] != 4:
        return {"passed": False, "reason": "reduced-qaa state is unavailable for activation audit"}
    gas = IdealGas()
    mesh = OGridMesh(nr=state.shape[0], ntheta=state.shape[1], stretch=float(frozen_protocol()["mesh"]["stretch"]))
    try:
        interface = _interface_entropy_psd_diagnostics(state, mesh, gas, Q_AA_REDUCED, Q_AT_SCREEN[0])
        farfield = np.array([1.0, 3.0 * np.sqrt(gas.gamma), 0.0, 1.0])
        zero_flux, _ = variant_flux(Q_AA_REDUCED, 0.0)
        qat_flux, _ = variant_flux(Q_AA_REDUCED, Q_AT_SCREEN[0])
        rhs_zero = curvilinear_rhs(state, mesh, reflect_slip_state, farfield, zero_flux, gas)
        rhs_qat = curvilinear_rhs(state, mesh, reflect_slip_state, farfield, qat_flux, gas)
        residual_change = float(np.max(np.linalg.norm((rhs_qat - rhs_zero)[..., 1:3], axis=-1)))
        passed = bool(
            interface["cross_mode_opportunity_max_checkpoint"] > 0.0
            and interface["cross_mode_opportunity_integrated_checkpoint"] > 0.0
            and residual_change > 0.0
            and interface["minimum_interface_entropy_production"] >= -1.0e-11
            and interface["minimum_psd_eigenvalue"] >= -1.0e-11
        )
        return {"passed": passed, "residual_change_max": residual_change, **interface}
    except (ValueError, FloatingPointError) as error:
        return {"passed": False, "reason": str(error)}


def run_causal_experiment(
    output_directory: Path,
    *,
    runner: Callable[[str, float, float, object], dict[str, object]] | None = None,
    activation_check: Callable[[dict[str, object]], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Run Stage 0/A-B and conditionally the exact three-point q_at screen."""

    if runner is None:
        runner = run_variant
    if activation_check is None:
        activation_check = activation_gate
    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    protocol = frozen_protocol()
    original = runner("A_original", Q_AA_ORIGINAL, 0.0, root)
    stage0 = assess_stage0(original)
    rows = [original]
    if not stage0["passed"]:
        decision = {"classification": "CYLINDER_PROTOCOL_FAILURE", "q_at_scan_permitted": False, "reason": "Stage 0 reproduction audit failed"}
        stage2 = {"executed": False, "reason": "Stage 0 did not pass"}
    else:
        reduced = runner("B_reduced_qaa", Q_AA_REDUCED, 0.0, root)
        rows.append(reduced)
        decision = assess_ab(original, reduced)
        if decision["q_at_scan_permitted"]:
            gate = activation_check(reduced)
            if bool(gate.get("passed")):
                candidates = [runner(f"qat_{value:g}", Q_AA_REDUCED, value, root) for value in Q_AT_SCREEN]
                rows.extend(candidates)
                stage2 = {"executed": True, "q_at_values": list(Q_AT_SCREEN), "activation_gate": gate}
            else:
                stage2 = {"executed": False, "reason": "q_at channel activation gate failed", "activation_gate": gate}
        else:
            stage2 = {"executed": False, "reason": "predeclared A/B stopping rule"}
    public_rows = [_public_row(row) for row in rows]
    try:
        artifacts = write_artifacts(root, public_rows, decision)
    except FileNotFoundError:
        artifacts = {"status": "SOURCE_DATA_UNAVAILABLE_FOR_PLOT_EXPORT"}
    manifest = {"experiment": "Mach-3 inviscid cylinder / bow-shock causal experiment", "protocol": protocol, "stage0_audit": stage0, "causal_decision": decision, "stage2": stage2, "artifacts": artifacts, "rows": public_rows}
    (root / "result_table.json").write_text(json.dumps(_json_safe(public_rows), indent=2, allow_nan=False), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps(_json_safe(manifest), indent=2, allow_nan=False), encoding="utf-8")
    if artifacts.get("status"):
        summary = "# Mach-3 圆柱因果实验\n\n"
        summary += f"Stage 0：`{stage0['classification']}`。\n\n"
        summary += f"A/B 决策：`{decision['classification']}`。\n\n"
        summary += "仅当 A/B 同时满足锐化与前沿稳定性恶化时才执行 q_at 三点筛查。\n"
        (root / "scientific_summary.md").write_text(summary, encoding="utf-8")
    return manifest
