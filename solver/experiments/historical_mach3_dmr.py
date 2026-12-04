"""Frozen A/B/D driver for historical Mach-3 DMR with geometry completion."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from solver.cases import double_mach as dmr
from solver.core.euler import conservative_to_primitive
from solver.diagnostics import double_mach as diagnostics
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_manifest() -> dict[str, object]:
    """Return the provenance-separated, frozen protocol record."""

    paper = Path("tmp/pdfs/cross_mach_flux.txt")
    source_pdf = Path("跨马赫非交换熵稳定通量.pdf")
    return {
        "protocol_identity": dmr.PROTOCOL_ID,
        "exact_historical_reproduction": False,
        "historical_parameters": {"incident_shock_mach": 3.0, "domain": [0.0, 4.0, 0.0, 1.0], "grid": [360, 90], "initial_cfl": 0.1, "timestep": "common fixed dt derived from initial CFL", "integrator": "SSP-RK3", "space": "first-order Cartesian FV", "final_time_requested": 0.2},
        "geometry_state_completion": {"source": "Woodward-Colella 60-degree geometry plus Mach-3 Rankine-Hugoniot completion", "x0": 1.0 / 6.0, "angle_degrees": 60.0, "upstream_primitive": [1.4, 0.0, 0.0, 1.0], "postshock_primitive": [5.4, 10.0 * np.sqrt(3.0) / 9.0, -10.0 / 9.0, 31.0 / 3.0], "moving_shock": "x_s(y,t)=1/6+(y+6t)/sqrt(3)", "boundaries": {"left": "post-shock inflow", "right": "outflow", "lower": "post-shock inflow for x<1/6; slip wall otherwise", "upper": "time-dependent exact moving-shock state"}},
        "newly_implemented_diagnostics": ["local-p50-anchored multi-shock 10-90 crossing", "front detrended HF-RMS", "raw pressure/density TV", "slip-line candidate/continuity proxy", "vorticity spectrum and high-k fraction", "q_at opportunity and entropy-production budget"],
        "historical_evidence": {"source_pdf": str(source_pdf), "source_pdf_sha256": _hash(source_pdf) if source_pdf.exists() else None, "extracted_text": str(paper), "extracted_text_sha256": _hash(paper) if paper.exists() else None, "statement": "Historical manuscript establishes Mach 3, 360x90, CFL 0.1, first-order FV, SSP-RK3, and t=0.2; it does not provide the complete DMR initial/boundary state implementation."},
        "frozen_variants": [{"name": name, "q_aa": qaa, "q_at": qat} for name, qaa, qat in dmr.frozen_variants()],
        "prohibitions": ["no parameter scan", "no q_at selection", "no artificial viscosity", "no positivity clipping", "no per-variant CFL/boundary changes", "no grid refinement", "no flux modification"],
    }


def _write_tables(root: Path, rows: list[dict[str, object]]) -> None:
    public = [{key: value for key, value in row.items() if key not in {"state", "analysis_sources"}} for row in rows]
    (root / "result_table.json").write_text(json.dumps(public, indent=2, default=str), encoding="utf-8")
    fields = sorted({key for row in public for key in row})
    with (root / "result_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()} for row in public])


def _write_protocol_audit(root: Path, manifest: dict[str, object], rows: list[dict[str, object]]) -> None:
    lines = ["# DMR Protocol Audit", "", "Identity: `HISTORICAL_MACH3_DMR_WITH_GEOMETRY_COMPLETION`.", "", "This is not an exact reproduction of a historical DMR field because the historical paper lacks complete executable initial/boundary data.", "", "## Historical parameters", "", "- Mach 3; `[0,4] x [0,1]`; 360 x 90; first-order FV; SSP-RK3; initial CFL 0.1; requested final time 0.2.", "", "## Geometry/state completion", "", "- 60 degrees, x0=1/6, upstream (1.4,0,0,1), Mach-3 RH downstream (5.4, 10sqrt(3)/9, -10/9, 31/3).", "- Moving top boundary: x_s=1/6+(y+6t)/sqrt(3).", "", "## Executed variants", ""]
    for row in rows:
        lines.append(f"- {row['variant']}: q_aa={row['q_aa']}, q_at={row['q_at']}, status={row['status']}.")
    (root / "protocol_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _classify(rows: list[dict[str, object]]) -> dict[str, object]:
    if any(row.get("status") != "COMPLETED" for row in rows):
        return {"classification": "DOUBLE_MACH_PROTOCOL_FAILURE", "reason": "a frozen variant did not complete under the common protocol"}
    a, b, d = rows
    wa, wb, wd = (float(row.get("MachStem_width", np.nan)) for row in (a, b, d))
    ratio = wb / wa if np.isfinite(wa) and wa > 0 else np.nan
    if np.isfinite(ratio) and ratio <= 0.8:
        qaa = "DOUBLE_MACH_QAA_SHARPENING_STRONG"
    elif np.isfinite(ratio) and ratio < 1.0:
        qaa = "DOUBLE_MACH_QAA_SHARPENING_MODERATE"
    else:
        qaa = "DOUBLE_MACH_QAA_SHARPENING_NOT_REPRODUCED"
    hf_b, hf_d = float(b.get("front_hf_rms_cells", np.nan)), float(d.get("front_hf_rms_cells", np.nan))
    if np.isfinite(hf_b) and np.isfinite(hf_d) and hf_d <= hf_b and np.isfinite(wd) and np.isfinite(wb) and wd <= 1.05 * wb:
        qat = "DOUBLE_MACH_QAT_SELECTIVE_CONTROL_SUPPORTED"
    elif np.isfinite(hf_b) and np.isfinite(hf_d) and np.isclose(hf_b, hf_d):
        qat = "DOUBLE_MACH_QAT_NO_MEASURABLE_EFFECT"
    else:
        qat = "DOUBLE_MACH_QAT_MIXED_RESPONSE"
    return {"qaa_classification": qaa, "qat_classification": qat, "mach_stem_width_ratio_B_to_A": ratio}


def _write_summary(root: Path, manifest: dict[str, object]) -> None:
    decision = manifest["causal_classification"]
    rows = manifest["rows"]
    lines = ["# Historical Mach-3 DMR with Geometry Completion", "", "`HISTORICAL_MACH3_DMR_WITH_GEOMETRY_COMPLETION` is not an exact reproduction of the historical DMR.", "", "## Historical parameters", "", "Mach 3, `[0,4]x[0,1]`, 360x90, CFL 0.1, common fixed dt, SSP-RK3, first-order FV and requested t=0.2 came from the historical manuscript.", "", "## Geometry/state completion", "", "The implementation completes missing initial/boundary details with 60-degree Woodward-Colella geometry, x0=1/6, the Mach-3 RH state, and x_s=1/6+(y+6t)/sqrt(3).", "", "## Newly implemented diagnostics", "", "Local multi-shock crossings, front HF, raw TV, slip-line/vorticity diagnostics, and activation/budget diagnostics are new implementation diagnostics rather than historical measurements.", "", "## Causal result", "", f"`{json.dumps(decision)}`", "", "## Runs", ""]
    for row in rows:
        lines.append(f"- `{row['variant']}`: status `{row['status']}`, q_aa={row['q_aa']}, q_at={row['q_at']}.")
    (root / "scientific_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _to_jsonable(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _latest_snapshot(row: dict[str, object]) -> tuple[np.ndarray, float]:
    directory = Path(str(row["case_directory"]))
    paths = sorted(directory.glob("checkpoint_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no checkpoint files for {row['variant']}")
    with np.load(paths[-1]) as source:
        return np.asarray(source["state"]), float(source["time"])


def _segment_crossings(pressure: np.ndarray, density: np.ndarray, x: np.ndarray, y: np.ndarray, *, x_bounds: tuple[float, float], y_bounds: tuple[float, float], identifier: str) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    xmask = (x >= x_bounds[0]) & (x <= x_bounds[1])
    for iy in np.flatnonzero((y >= y_bounds[0]) & (y <= y_bounds[1])):
        profile_p, profile_rho, local_x = pressure[iy, xmask], density[iy, xmask], x[xmask]
        if local_x.size < 4:
            continue
        anchor = float(0.5 * (local_x[np.argmax(np.abs(np.diff(profile_p)))] + local_x[np.argmax(np.abs(np.diff(profile_p))) + 1]))
        try:
            item = diagnostics.select_pressure_shock(local_x, profile_p, profile_rho, anchor_x=anchor, segment_id=identifier)
            item["sampling_y"] = float(y[iy])
            results.append(item)
        except ValueError as error:
            results.append({"segment_id": identifier, "sampling_y": float(y[iy]), "rejection_reason": str(error)})
    return results


def analyze_variant(row: dict[str, object]) -> dict[str, object]:
    """Postprocess a DMR checkpoint and persist all machine-readable source data."""

    state, time = _latest_snapshot(row)
    setup = dmr.initial_setup(nx=state.shape[1], ny=state.shape[0])
    primitive = conservative_to_primitive(state, setup.gas)
    rho, pressure = primitive[..., 0], primitive[..., 3]
    x = setup.mesh.xlim[0] + (np.arange(setup.mesh.nx) + 0.5) * setup.mesh.dx
    y = setup.mesh.ylim[0] + (np.arange(setup.mesh.ny) + 0.5) * setup.mesh.dy
    # Historical incident and near-wall windows are frozen before A/B/D comparisons.
    incident = _segment_crossings(pressure, rho, x, y, x_bounds=(0.85, 1.65), y_bounds=(0.55, 0.90), identifier="incident_shock")
    mach_stem = _segment_crossings(pressure, rho, x, y, x_bounds=(0.35, 1.15), y_bounds=(0.0333, 0.25), identifier="mach_stem")
    selected = [item for item in mach_stem if "width" in item]
    fronts = np.asarray([item["selected_p50"] for item in selected], dtype=float)
    front_y = np.asarray([item["sampling_y"] for item in selected], dtype=float)
    if fronts.size >= 3:
        front = diagnostics.front_metrics(front_y, fronts, cell_size=setup.mesh.dx)
    else:
        front = {"fit_order": 1, "front_position": fronts.tolist(), "residual": [], "high_pass": [], "hf_rms": float("nan"), "hf_rms_cells": float("nan"), "high_mode_energy": float("nan")}
    roi = diagnostics.roi_mask(setup.mesh, (0.4646, 0.8941, 0.0333, 0.1732))
    du_dy, du_dx = np.gradient(primitive[..., 1], setup.mesh.dy, setup.mesh.dx)
    dv_dy, dv_dx = np.gradient(primitive[..., 2], setup.mesh.dy, setup.mesh.dx)
    vorticity = dv_dx - du_dy
    region_vorticity = vorticity[roi]
    window = np.outer(np.hanning(max(2, int(roi.sum(axis=1).max()))), np.hanning(max(2, int(roi.sum(axis=0).max()))))
    roi_box = vorticity[(y >= 0.0333) & (y <= 0.1732)][:, (x >= 0.4646) & (x <= 0.8941)]
    roi_window = np.outer(np.hanning(roi_box.shape[0]), np.hanning(roi_box.shape[1]))
    spectrum = np.abs(np.fft.rfft2((roi_box - np.mean(roi_box)) * roi_window)) ** 2
    ky = np.fft.fftfreq(roi_box.shape[0]); kx = np.fft.rfftfreq(roi_box.shape[1]); high = np.hypot(ky[:, None], kx[None, :]) >= 1.0 / 3.0
    grad_rho_y, grad_rho_x = np.gradient(rho, setup.mesh.dy, setup.mesh.dx)
    grad_p_y, grad_p_x = np.gradient(pressure, setup.mesh.dy, setup.mesh.dx)
    delta = min(setup.mesh.dx, setup.mesh.dy)
    slip = roi & (np.hypot(grad_rho_x, grad_rho_y) * delta / np.maximum(rho, 1e-14) > 0.006) & (np.hypot(grad_p_x, grad_p_y) * delta / np.maximum(pressure, 1e-14) < 0.10)
    activation = diagnostics.activation_budget(state, setup, q_aa=float(row["q_aa"]), q_at=float(row["q_at"]))
    activation_map = np.zeros(setup.mesh.shape)
    for left, right, normal, orientation in ((state[:, :-1], state[:, 1:], np.array([1.0, 0.0]), "x"), (state[:-1, :], state[1:, :], np.array([0.0, 1.0]), "y")):
        _, channel = proposed_cross_mode_dissipation(left, right, normal, setup.gas, q_aa=float(row["q_aa"]), q_at=float(row["q_at"]))
        opportunity = np.asarray(channel["chi_a"]) * np.asarray(channel["j"][2]) ** 2
        if orientation == "x":
            activation_map[:, :-1] += 0.5 * opportunity
            activation_map[:, 1:] += 0.5 * opportunity
        else:
            activation_map[:-1, :] += 0.5 * opportunity
            activation_map[1:, :] += 0.5 * opportunity
    raw_tv_p = [float(np.sum(np.abs(np.diff(pressure[iy])))) for iy in range(pressure.shape[0])]
    raw_tv_rho = [float(np.sum(np.abs(np.diff(rho[iy])))) for iy in range(rho.shape[0])]
    metrics = {"analysis_time": time, "MachStem_width": float(np.mean([item["width"] for item in selected])) if selected else float("nan"), "MachStem_width_samples": len(selected), "incident_width": float(np.mean([item["width"] for item in incident if "width" in item])) if any("width" in item for item in incident) else float("nan"), "front_hf_rms_cells": front["hf_rms_cells"], "front_high_mode_energy": front["high_mode_energy"], "pressure_TV_raw_mean": float(np.mean(raw_tv_p)), "density_TV_raw_mean": float(np.mean(raw_tv_rho)), "pressure_TV_positive_excess": None, "slip_line_candidate_cells": int(slip.sum()), "slip_line_continuous_length_proxy": float(slip.sum() * delta), "slip_line_thickness_proxy": float(0.8 * delta / np.median(np.hypot(grad_rho_x[slip], grad_rho_y[slip]) * delta / np.maximum(rho[slip], 1e-14))) if np.any(slip) else float("nan"), "vorticity_rms": float(np.sqrt(np.mean(region_vorticity**2))) if region_vorticity.size else float("nan"), "enstrophy": float(0.5 * np.sum(region_vorticity**2) * setup.mesh.dx * setup.mesh.dy), "peak_vorticity": float(np.max(np.abs(region_vorticity))) if region_vorticity.size else float("nan"), "vorticity_high_k_fraction": float(np.sum(spectrum[high]) / np.sum(spectrum)) if np.sum(spectrum) else float("nan"), "stage0_topology_passed": bool(row.get("status") == "COMPLETED" and len(selected) >= 2 and len([item for item in incident if "width" in item]) >= 2), **activation}
    directory = Path(str(row["case_directory"]))
    payloads = {"shock_crossing_candidates.json": {"mach_stem": mach_stem, "incident": incident}, "front_residual_source.json": front, "slip_line_diagnostic.json": {"roi": [0.4646, 0.8941, 0.0333, 0.1732], "candidate_cells": int(slip.sum()), "thickness_is_proxy": True}, "vorticity_spectrum_source.json": {"spectrum": spectrum, "high_k_mask": high, "vorticity_rms": metrics["vorticity_rms"]}, "activation_budget.json": {**activation, "activation_map": activation_map}}
    for filename, payload in payloads.items():
        (directory / filename).write_text(json.dumps(_to_jsonable(payload), indent=2), encoding="utf-8")
    return metrics


def cross_modal_activation_gate(row: dict[str, object]) -> dict[str, object]:
    """Audit the fixed low-q_at channel before launching the D production run."""

    state, time = _latest_snapshot(row)
    setup = dmr.initial_setup(nx=state.shape[1], ny=state.shape[0])
    q_aa = float(row["q_aa"])
    zero = dmr.dmr_rhs(state, setup, time=time, q_aa=q_aa, q_at=0.0)
    low = dmr.dmr_rhs(state, setup, time=time, q_aa=q_aa, q_at=0.396)
    budget = diagnostics.activation_budget(state, setup, q_aa=q_aa, q_at=0.396)
    gate = {**budget, "isolated_qat_rhs_change_max": float(np.max(np.abs(low - zero)))}
    gate["passed"] = bool(gate["A_at_max"] > 0.0 and gate["A_at_int"] > 0.0 and gate["D_at"] > 0.0 and gate["isolated_qat_rhs_change_max"] > 0.0 and gate["minimum_entropy_production"] >= -1.0e-11 and gate["minimum_psd_eigenvalue"] >= -1.0e-11)
    (Path(str(row["case_directory"])) / "cross_modal_activation_gate.json").write_text(json.dumps(_to_jsonable(gate), indent=2), encoding="utf-8")
    return gate


def _write_plots(root: Path, rows: list[dict[str, object]]) -> list[str]:
    """Render the predeclared comparison figures with shared axes and scaling."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loaded: dict[str, tuple[np.ndarray, dmr.DMRSetup]] = {}
    for row in rows:
        state, _ = _latest_snapshot(row)
        loaded[str(row["variant"])] = (state, dmr.initial_setup(nx=state.shape[1], ny=state.shape[0]))
    names = list(loaded)
    fields = {name: conservative_to_primitive(state, setup.gas) for name, (state, setup) in loaded.items()}
    paths: list[str] = []
    extent = (0.0, 4.0, 0.0, 1.0)

    def field_grid(filename: str, values: dict[str, np.ndarray], title: str, *, zoom: tuple[float, float, float, float] | None = None) -> None:
        lo, hi = min(float(np.min(value)) for value in values.values()), max(float(np.max(value)) for value in values.values())
        figure, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6), constrained_layout=True, squeeze=False)
        for axis, name in zip(axes[0], names):
            image = axis.imshow(values[name], origin="lower", extent=extent, aspect="auto", vmin=lo, vmax=hi, cmap="viridis")
            figure.colorbar(image, ax=axis); axis.set(title=name, xlabel="x", ylabel="y")
            if zoom: axis.set(xlim=zoom[:2], ylim=zoom[2:])
        figure.suptitle(title); figure.savefig(root / filename, dpi=180); plt.close(figure); paths.append(filename)

    density = {name: value[..., 0] for name, value in fields.items()}; pressure = {name: value[..., 3] for name, value in fields.items()}
    schlieren = {name: np.hypot(*np.gradient(value, axis=(0, 1))) for name, value in density.items()}
    vort = {name: np.gradient(value[..., 2], axis=1) - np.gradient(value[..., 1], axis=0) for name, value in fields.items()}
    field_grid("01_density_tfinal.png", density, "density at final common checkpoint")
    field_grid("02_pressure_tfinal.png", pressure, "pressure at final common checkpoint")
    field_grid("03_schlieren_tfinal.png", schlieren, "numerical schlieren (common density-gradient scale)")
    field_grid("04_mach_stem_zoom.png", density, "Mach-stem / lower triple-point zoom", zoom=(0.35, 1.15, 0.0, 0.28))
    field_grid("05_slip_vortex_zoom.png", vort, "slip-line / vortical-region zoom", zoom=(0.46, 0.90, 0.03, 0.25))
    field_grid("11_vorticity_field.png", vort, "vorticity comparison")

    figure, axis = plt.subplots(figsize=(6.4, 4), constrained_layout=True)
    for name, value in pressure.items(): axis.plot(np.linspace(0, 4, value.shape[1]), value[max(0, value.shape[0] // 8)], label=name)
    axis.set(xlabel="x", ylabel="pressure", title="Mach-stem aligned pressure profiles"); axis.legend(); figure.savefig(root / "06_mach_stem_profiles.png", dpi=180); plt.close(figure); paths.append("06_mach_stem_profiles.png")
    metrics = {key: [float(row.get(key, np.nan)) for row in rows] for key in ("MachStem_width", "front_hf_rms_cells", "pressure_TV_raw_mean", "slip_line_thickness_proxy", "vorticity_rms", "vorticity_high_k_fraction", "A_at_max", "D_aa", "D_at")}
    for filename, key, title in (("07_mach_stem_thickness.png", "MachStem_width", "Mach-stem thickness"), ("08_front_hf_rms.png", "front_hf_rms_cells", "front HF-RMS"), ("09_pressure_tv.png", "pressure_TV_raw_mean", "raw pressure TV (TV+ unavailable)"), ("10_slip_line_metrics.png", "slip_line_thickness_proxy", "slip-line thickness proxy"), ("14_dissipation_budgets.png", "D_at", "cross-modal dissipation budget")):
        figure, axis = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True); axis.bar(names, metrics[key]); axis.set(title=title, ylabel=key); figure.savefig(root / filename, dpi=180); plt.close(figure); paths.append(filename)
    figure, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for name, value in vort.items(): axis.plot(np.sort(np.abs(np.fft.rfft2(value - value.mean()).ravel()))[-80:], label=name)
    axis.set(yscale="log", title="vorticity spectrum / high-k tail"); axis.legend(); figure.savefig(root / "12_vorticity_spectrum.png", dpi=180); plt.close(figure); paths.append("12_vorticity_spectrum.png")
    activation_maps = {}
    for row in rows:
        source = json.loads((Path(str(row["case_directory"])) / "activation_budget.json").read_text(encoding="utf-8"))
        activation_maps[str(row["variant"])] = np.asarray(source["activation_map"])
    field_grid("13_activation_map.png", activation_maps, "chi_a |P_t Delta v|^2 activation map")
    figure, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    axis.scatter(metrics["MachStem_width"], metrics["front_hf_rms_cells"], s=80)
    for name, width, hf in zip(names, metrics["MachStem_width"], metrics["front_hf_rms_cells"]): axis.annotate(name, (width, hf))
    axis.margins(x=0.16, y=0.12)
    axis.set(xlabel="Mach-stem W10-90", ylabel="front HF-RMS", title="compact sharpness/structure trade-off")
    figure.savefig(root / "15_multimetric_summary.png", dpi=180); plt.close(figure); paths.append("15_multimetric_summary.png")
    return paths


def finalize_existing(output_directory: Path) -> dict[str, object]:
    """Analyze and package an already completed, exactly frozen A/B/D run set."""

    root = Path(output_directory)
    rows: list[dict[str, object]] = []
    for name, q_aa, q_at in dmr.frozen_variants():
        path = root / name / "case_row.json"
        if not path.exists():
            raise FileNotFoundError(f"missing frozen DMR case record: {path}")
        row = json.loads(path.read_text(encoding="utf-8"))
        if (row.get("variant"), float(row.get("q_aa")), float(row.get("q_at"))) != (name, q_aa, q_at):
            raise ValueError("existing case record does not match the frozen A/B/D protocol")
        row.update(analyze_variant(row))
        row["final_time_requested"] = row.get("requested_final_time")
        rows.append(row)
    activation = cross_modal_activation_gate(rows[1])
    manifest = {**protocol_manifest(), "stage0": {"passed": bool(rows[0].get("stage0_topology_passed")), "classification": "STAGE0_AUDIT_PASSED" if rows[0].get("stage0_topology_passed") else "DOUBLE_MACH_ORIGINAL_REPRODUCTION_FAILURE"}, "activation_gate": activation, "launched_variants": [row["variant"] for row in rows], "rows": rows, "causal_classification": _classify(rows)}
    _write_tables(root, rows)
    _write_protocol_audit(root, manifest, rows)
    _write_summary(root, manifest)
    manifest["plots"] = _write_plots(root, rows)
    (root / "manifest.json").write_text(json.dumps(_to_jsonable(manifest), indent=2), encoding="utf-8")
    return manifest


def run_experiment(output_directory: Path, *, runner: Callable[..., dict[str, object]] | None = None, analyze: Callable[[dict[str, object]], dict[str, object]] | None = None) -> dict[str, object]:
    """Run A gate then the exact B/D causal comparison, never a parameter scan."""

    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    runner = dmr.run_variant if runner is None else runner
    analyze = analyze_variant if analyze is None else analyze
    rows: list[dict[str, object]] = []
    name, qaa, qat = dmr.frozen_variants()[0]
    a = runner(name, qaa, qat, root)
    a.update(analyze(a)); rows.append(a)
    stage0_passed = bool(a.get("status") == "COMPLETED" and a.get("stage0_topology_passed"))
    if stage0_passed:
        for name, qaa, qat in dmr.frozen_variants()[1:]:
            row = runner(name, qaa, qat, root)
            row.update(analyze(row)); rows.append(row)
    manifest = {**protocol_manifest(), "stage0": {"passed": stage0_passed, "classification": "STAGE0_AUDIT_PASSED" if stage0_passed else "DOUBLE_MACH_ORIGINAL_REPRODUCTION_FAILURE"}, "launched_variants": [row["variant"] for row in rows], "rows": rows}
    manifest["causal_classification"] = _classify(rows) if len(rows) == 3 else {"classification": "DOUBLE_MACH_ORIGINAL_REPRODUCTION_FAILURE"}
    _write_tables(root, rows)
    _write_protocol_audit(root, manifest, rows)
    _write_summary(root, manifest)
    if all(row.get("status") == "COMPLETED" and Path(str(row.get("case_directory", ""))).exists() for row in rows):
        manifest["plots"] = _write_plots(root, rows)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest
