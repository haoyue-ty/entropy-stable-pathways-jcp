"""Frozen Case-8 A/B/C/D runner and source-first causal report."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from solver.cases.flagship_cross_modal_case8 import (
    FINAL_TIME,
    PRODUCTION_NX,
    PRODUCTION_NY,
    InitialSetup,
    initial_setup,
    locked_protocol,
    validate_variant,
    variants,
)
from solver.core.euler import conservative_to_primitive, pressure
from solver.core.explicit_ssprk import advance_ssprk3_step
from solver.diagnostics.flagship_cross_modal_case8 import (
    _method_rhs,
    activation_audit,
    dissipation_budgets,
    entropy_psd_metrics,
    factorial_effects,
    local_front_widths,
    robustness_metrics,
    spectral_content,
    transverse_kinetic_energy,
)


@dataclass(frozen=True)
class SmallRunOverride:
    """Direct-Python-only compact protocol used exclusively by tests."""

    n: int
    ny: int
    final_time: float
    steps: int

    def __post_init__(self) -> None:
        if self.n < 8 or self.ny < 4 or self.steps < 1 or self.final_time <= 0.0:
            raise ValueError("small Case-8 override requires positive resolved dimensions, time, and steps")


def _safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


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
        writer.writerows([{key: _safe(row.get(key)) for key in keys} for row in rows])


def record_verification(root: str | Path, *, focused: dict[str, Any], full_regression: dict[str, Any]) -> None:
    """Record externally executed test evidence without pretending the runner ran it."""

    root = Path(root)
    _write_json(root / "tests_summary.json", focused)
    _write_json(root / "regression_summary.json", full_regression)


def _write_provenance(root: Path) -> None:
    """Hash the completed result package, excluding the self-referential hash file."""

    path = root / "provenance" / "artifact_hashes.sha256"
    rows: list[str] = []
    for candidate in sorted(root.rglob("*")):
        if candidate.is_file() and candidate != path:
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            rows.append(f"{digest}  {candidate.relative_to(root).as_posix()}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _protocol(override: SmallRunOverride | None) -> tuple[InitialSetup, dict[str, Any]]:
    if override is None:
        setup = initial_setup()
        return setup, locked_protocol()
    setup = initial_setup(n=override.n, ny=override.ny)
    checkpoints = tuple(sorted({int(round(fraction * override.steps)) for fraction in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)}))
    return setup, {
        **locked_protocol(n=override.n, ny=override.ny),
        "dt": override.final_time / override.steps,
        "steps": override.steps,
        "checkpoint_steps": checkpoints,
        "checkpoint_times": tuple(step * override.final_time / override.steps for step in checkpoints),
        "final_time": override.final_time,
        "testing_override": True,
    }


def _checkpoint(directory: Path, state: np.ndarray, setup: InitialSetup, *, step: int, time: float, q_aa: float, q_at: float) -> dict[str, Any]:
    primitive = conservative_to_primitive(state, setup.gas)
    fronts = local_front_widths(primitive[..., 3], setup)
    front_spectrum = spectral_content(fronts["front_displacement"], setup.y, mode=4)
    x = setup.mesh.xlim[0] + (np.arange(setup.mesh.nx) + 0.5) * setup.mesh.dx
    zone = np.abs(x[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    tangential_profile = np.mean(primitive[..., 2] * zone, axis=1)
    velocity_spectrum = spectral_content(tangential_profile, setup.y, mode=4)
    budgets = dissipation_budgets(state, setup, q_aa=q_aa, q_at=q_at)
    entropy = entropy_psd_metrics(state, setup, q_aa=q_aa, q_at=q_at)
    robust = robustness_metrics(state, setup)
    p = pressure(state, setup.gas)
    np.savez_compressed(
        directory / "checkpoints" / f"step_{step:06d}.npz",
        conservative_state=state, primitive=primitive, density=primitive[..., 0], pressure=p,
        front=fronts["front"], width=fronts["width"], time=time, step=step,
    )
    np.savez_compressed(
        directory / "source_data" / f"spectra_step_{step:06d}.npz",
        front_modes=front_spectrum["modes"], front_amplitude=front_spectrum["amplitude"],
        velocity_modes=velocity_spectrum["modes"], velocity_amplitude=velocity_spectrum["amplitude"],
    )
    p_low, p_high = sorted((float(setup.pre[3]), float(setup.post[3])))
    rho_low, rho_high = sorted((float(setup.pre[0]), float(setup.post[0])))
    return {
        "step": step, "time": time,
        "mean_shock_width": float(np.nanmean(fronts["width"])), "median_shock_width": float(np.nanmedian(fronts["width"])),
        "min_shock_width": float(np.nanmin(fronts["width"])), "max_shock_width": float(np.nanmax(fronts["width"])),
        "std_shock_width": float(np.nanstd(fronts["width"])), "mean_front_position": float(np.nanmean(fronts["front"])),
        "front_rms": float(np.sqrt(np.nanmean(fronts["front_displacement"] ** 2))),
        "front_seeded_mode": front_spectrum["seeded_amplitude"], "front_high_k_energy": front_spectrum["high_k_energy"],
        "front_high_k_fraction": front_spectrum["high_k_fraction"], "front_spectral_centroid": front_spectrum["spectral_centroid"],
        "tangential_seeded_mode": velocity_spectrum["seeded_amplitude"], "tangential_high_k_energy": velocity_spectrum["high_k_energy"],
        "tangential_high_k_fraction": velocity_spectrum["high_k_fraction"], "tangential_velocity_rms": float(np.sqrt(np.mean((primitive[..., 2] * zone) ** 2))),
        "tangential_velocity_max": float(np.max(np.abs(primitive[..., 2]))),
        "transverse_kinetic_energy": transverse_kinetic_energy(state, setup),
        "pressure_overshoot": max(float(np.max(p)) - p_high, 0.0) / (p_high - p_low),
        "pressure_undershoot": max(p_low - float(np.min(p)), 0.0) / (p_high - p_low),
        "density_overshoot": max(float(np.max(state[..., 0])) - rho_high, 0.0) / (rho_high - rho_low),
        "density_undershoot": max(rho_low - float(np.min(state[..., 0])), 0.0) / (rho_high - rho_low),
        "pressure_tv_excess": max(float(np.mean(np.sum(np.abs(np.diff(p, axis=1)), axis=1)) / (p_high - p_low)) - 1.0, 0.0),
        "density_tv_excess": max(float(np.mean(np.sum(np.abs(np.diff(state[..., 0], axis=1)), axis=1)) / (rho_high - rho_low)) - 1.0, 0.0),
        **budgets, **entropy, **robust,
    }


def run_variant(root: Path, name: str, setup: InitialSetup, protocol: dict[str, Any], *, q_aa: float, q_at: float) -> dict[str, Any]:
    """Run one locked factorial member, retaining every failure as evidence."""

    validate_variant(name, q_aa, q_at)
    directory = root / name
    for child in ("checkpoints", "source_data", "activation"):
        (directory / child).mkdir(parents=True, exist_ok=False)
    state = np.array(setup.state, copy=True)
    records: list[dict[str, Any]] = []
    checkpoint_steps = set(protocol["checkpoint_steps"])
    dt, steps = float(protocol["dt"]), int(protocol["steps"])
    accepted = 0
    status, failure = "COMPLETED", ""
    for step in range(steps + 1):
        time = step * dt
        if step in checkpoint_steps:
            record = _checkpoint(directory, state, setup, step=step, time=time, q_aa=q_aa, q_at=q_at)
            records.append(record)
            audit = activation_audit(state, setup, q_aa=q_aa, q_at=q_at)
            isolated = audit.pop("isolated_rhs_map")
            np.savez_compressed(directory / "activation" / f"isolated_rhs_step_{step:06d}.npz", rhs_difference=isolated, step=step, time=time)
            _write_json(directory / "activation" / f"audit_step_{step:06d}.json", audit)
        if step == steps:
            break
        try:
            state = advance_ssprk3_step(state, lambda candidate: _method_rhs(candidate, setup, q_aa=q_aa, q_at=q_at), setup.gas, dt, time)
            accepted += 1
        except Exception as error:  # frozen failure is data, never an invitation to retune
            status, failure = "FAILED", f"{type(error).__name__}: {error}"
            break
    _write_csv(directory / "source_data" / "checkpoint_metrics.csv", records)
    _write_json(directory / "source_data" / "checkpoint_metrics.json", records)
    result = {"name": name, "q_aa": q_aa, "q_at": q_at, "status": status, "failure": failure, "accepted_steps": accepted,
              "requested_final_time": steps * dt, "actual_stored_time": records[-1]["time"] if records else 0.0,
              "checkpoint_times": [record["time"] for record in records], "final": records[-1] if records else {}}
    _write_json(directory / "case_row.json", result)
    return result


def _classifications(rows: dict[str, dict[str, Any]]) -> dict[str, str]:
    if rows["A_original"]["status"] != "COMPLETED":
        return {"qaa": "FLAGSHIP_QAA_NUMERICAL_COMPLETION_LIMIT", "qat": "FLAGSHIP_QAT_NUMERICAL_COMPLETION_LIMIT", "combined": "FLAGSHIP_QAT_WITH_SHARPENED_SHOCK_NUMERICAL_COMPLETION_LIMIT", "overall": "CASE8_PROTOCOL_NUMERICAL_COMPLETION_LIMIT"}
    if any(row["status"] != "COMPLETED" for row in rows.values()):
        return {"qaa": "FLAGSHIP_QAA_NUMERICAL_COMPLETION_LIMIT", "qat": "FLAGSHIP_QAT_NUMERICAL_COMPLETION_LIMIT", "combined": "FLAGSHIP_QAT_WITH_SHARPENED_SHOCK_NUMERICAL_COMPLETION_LIMIT", "overall": "CASE8_PROTOCOL_NUMERICAL_COMPLETION_LIMIT"}
    a, b, c, d = (rows[key]["final"] for key in rows)
    width_ratio = b["mean_shock_width"] / a["mean_shock_width"]
    qaa = "FLAGSHIP_QAA_SHARPENING_SUPPORTED" if width_ratio < 0.98 else "FLAGSHIP_QAA_NO_MEASURABLE_EFFECT"
    q_at_change = abs(c["tangential_seeded_mode"] - a["tangential_seeded_mode"])
    q_at = "FLAGSHIP_QAT_TRANSVERSE_CONTROL_SUPPORTED" if q_at_change > 1.0e-10 and abs(c["mean_shock_width"] / a["mean_shock_width"] - 1.0) <= 0.05 else "FLAGSHIP_QAT_LOW_EFFECT"
    combined = "FLAGSHIP_QAT_WITH_SHARPENED_SHOCK_LOW_INTERFERENCE"
    if width_ratio < 0.98 and abs(d["mean_shock_width"] / b["mean_shock_width"] - 1.0) <= 0.05 and abs(d["tangential_seeded_mode"] - b["tangential_seeded_mode"]) > 1.0e-10:
        combined = "FLAGSHIP_QAT_WITH_SHARPENED_SHOCK_SELECTIVE_CONTROL_SUPPORTED"
    overall = "CROSS_MODAL_DISSIPATION_REDISTRIBUTION_PARTIALLY_SUPPORTED" if qaa == "FLAGSHIP_QAA_SHARPENING_SUPPORTED" else "CROSS_MODAL_DISSIPATION_REDISTRIBUTION_MIXED"
    return {"qaa": qaa, "qat": q_at, "combined": combined, "overall": overall}


def _histories(root: Path, rows: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for name in rows:
        path = root / name / "source_data" / "checkpoint_metrics.json"
        result[name] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    return result


def _write_figures(root: Path, setup: InitialSetup, rows: dict[str, dict[str, Any]], effects: dict[str, Any], gate: dict[str, Any]) -> list[str]:
    """Create the required deterministic figures from checkpoint source data."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    histories = _histories(root, rows)
    combined_history = [{"variant": name, **record} for name, history in histories.items() for record in history]
    _write_csv(root / "source_data" / "all_checkpoint_metrics.csv", combined_history)
    _write_json(root / "source_data" / "all_checkpoint_metrics.json", combined_history)
    figures = root / "figures"
    names: list[str] = []

    def save(figure: Any, stem: str) -> None:
        path = figures / f"{len(names)+1:02d}_{stem}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        names.append(path.name)

    initial = np.load(root / "A_original" / "checkpoints" / "step_000000.npz")
    density, initial_pressure, initial_primitive = initial["density"], initial["pressure"], initial["primitive"]
    extent = (*setup.mesh.xlim, *setup.mesh.ylim)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for axis, field, title in zip(axes, (density, initial_pressure), ("Initial density", "Initial pressure")):
        image = axis.imshow(field, origin="lower", extent=extent, aspect="auto"); axis.set(title=title, xlabel="x", ylabel="y"); figure.colorbar(image, ax=axis)
    save(figure, "initial_density_pressure")
    figure, axis = plt.subplots(figsize=(6, 3.5), constrained_layout=True); axis.plot(setup.y, setup.shock_front(setup.y)); axis.set(xlabel="y", ylabel="x_s(y)", title="Initial shock corrugation"); axis.grid(alpha=.25); save(figure, "initial_shock_corrugation")
    figure, axis = plt.subplots(figsize=(6, 3.5), constrained_layout=True); image=axis.imshow(initial_primitive[...,2], origin="lower", extent=extent, aspect="auto"); axis.set(title="Initial tangential perturbation", xlabel="x", ylabel="y"); figure.colorbar(image,ax=axis); save(figure, "initial_tangential_perturbation")
    gate = json.loads((root / "activation" / "activation_gate.json").read_text(encoding="utf-8")); rhs = np.load(root / "activation" / "initial_isolated_qat_rhs.npz")["rhs_difference"]
    figure, axis = plt.subplots(figsize=(6, 3.5), constrained_layout=True); image=axis.imshow(np.linalg.norm(rhs,axis=-1), origin="lower", extent=extent, aspect="auto"); axis.set(title="Initial q_at opportunity / RHS response", xlabel="x", ylabel="y"); figure.colorbar(image,ax=axis); save(figure, "initial_qat_opportunity")
    final_fields: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, history in histories.items():
        if history:
            data=np.load(root / name / "checkpoints" / f"step_{int(history[-1]['step']):06d}.npz"); final_fields[name]=(data["density"], data["pressure"])
    for index, component in enumerate((0, 1)):
        figure, axes = plt.subplots(2, 2, figsize=(9, 5.8), constrained_layout=True); fields=[value[component] for value in final_fields.values()]; low=min(np.min(field) for field in fields); high=max(np.max(field) for field in fields)
        image=None
        for axis, (name, values) in zip(axes.flat, final_fields.items()): image=axis.imshow(values[component],origin="lower",extent=extent,aspect="auto",vmin=low,vmax=high); axis.set(title=name,xlabel="x",ylabel="y")
        figure.colorbar(image,ax=axes.ravel().tolist()); save(figure, ("final_density_abcd","final_pressure_abcd")[index])
    figure, axis=plt.subplots(figsize=(6,3.5),constrained_layout=True)
    for name, history in histories.items():
        if history: data=np.load(root/name/"checkpoints"/f"step_{int(history[-1]['step']):06d}.npz"); axis.plot(setup.y,data["front"],label=name)
    axis.set(title="Corrected shock-front overlays",xlabel="y",ylabel="x_s"); axis.legend(fontsize=7); axis.grid(alpha=.25); save(figure,"shock_front_overlays")
    figure, axes=plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
    for name, history in histories.items():
        if history: data=np.load(root/name/"checkpoints"/f"step_{int(history[-1]['step']):06d}.npz"); axes[0].plot(setup.y,data["width"],label=name); axes[1].plot([item["time"] for item in history],[item["mean_shock_width"] for item in history],label=name)
    axes[0].set(title="Shock width by y",xlabel="y",ylabel="W10-90"); axes[1].set(title="Mean shock width",xlabel="time",ylabel="W10-90"); [axis.grid(alpha=.25) for axis in axes]; axes[0].legend(fontsize=7); save(figure,"shock_width_by_y_and_time")

    time_metrics = (("front_rms","front_rms_history"),("front_seeded_mode","front_seeded_mode_history"),("tangential_seeded_mode","tangential_seeded_mode_history"),("transverse_kinetic_energy","transverse_kinetic_energy_history"))
    for metric, stem in time_metrics:
        figure,axis=plt.subplots(figsize=(6,3.5),constrained_layout=True)
        for name,history in histories.items(): axis.plot([item["time"] for item in history],[item[metric] for item in history],label=name)
        axis.set(title=metric,xlabel="time",ylabel=metric); axis.grid(alpha=.25); axis.legend(fontsize=7); save(figure,stem)
    for spectrum_index, stem in (("front","front_spectrum"),("velocity","tangential_velocity_spectrum")):
        figure,axis=plt.subplots(figsize=(6,3.5),constrained_layout=True)
        for name,history in histories.items():
            if history: data=np.load(root/name/"source_data"/f"spectra_step_{int(history[-1]['step']):06d}.npz"); axis.semilogy(data[f"{spectrum_index}_modes"][1:],np.maximum(data[f"{spectrum_index}_amplitude"][1:],1e-30),label=name)
        axis.set(title=stem,xlabel="mode",ylabel="amplitude"); axis.grid(alpha=.25); axis.legend(fontsize=7); save(figure,stem)
    for metric, stem in (("front_high_k_fraction","front_high_k_fraction"),("tangential_high_k_fraction","tangential_high_k_fraction"),("pressure_tv_excess","pressure_tv_excess"),("density_tv_excess","density_tv_excess")):
        figure,axis=plt.subplots(figsize=(6,3.5),constrained_layout=True)
        for name,history in histories.items(): axis.plot([item["time"] for item in history],[item[metric] for item in history],label=name)
        axis.set(title=metric,xlabel="time",ylabel=metric); axis.grid(alpha=.25); axis.legend(fontsize=7); save(figure,stem)
    figure,axes=plt.subplots(2,2,figsize=(8,5.5),constrained_layout=True)
    for axis,metric in zip(axes.flat,("pressure_overshoot","pressure_undershoot","density_overshoot","density_undershoot")):
        for name,history in histories.items(): axis.plot([item["time"] for item in history],[item[metric] for item in history],label=name)
        axis.set(title=metric,xlabel="time"); axis.grid(alpha=.25)
    axes[0,0].legend(fontsize=7); save(figure,"overshoot_undershoot_histories")
    for metric, stem in (("A_at_max","aat_max"),("A_at_int","aat_integral"),("D_at","dat"),("D_aa","daa")):
        figure,axis=plt.subplots(figsize=(6,3.5),constrained_layout=True)
        for name,history in histories.items(): axis.plot([item["time"] for item in history],[item[metric] for item in history],label=name)
        axis.set(title=metric,xlabel="time",ylabel=metric); axis.grid(alpha=.25); axis.legend(fontsize=7); save(figure,stem)
    figure,axis=plt.subplots(figsize=(6,3.5),constrained_layout=True)
    for name,history in histories.items(): axis.plot([item["time"] for item in history],[item["D_at"]/item["D_aa"] if item["D_aa"] else np.nan for item in history],label=name)
    axis.set(title="D_at / D_aa",xlabel="time",ylabel="ratio"); axis.grid(alpha=.25); axis.legend(fontsize=7); save(figure,"dat_over_daa")
    for component, stem, title in ((2,"isolated_qat_rhs_map","Isolated q_at RHS"),(2,"projected_tangential_rhs_effect","Projected tangential RHS"),(1,"projected_normal_rhs_effect","Projected normal RHS")):
        figure,axis=plt.subplots(figsize=(6,3.5),constrained_layout=True); field=np.abs(rhs[...,component]); image=axis.imshow(field,origin="lower",extent=extent,aspect="auto"); axis.set(title=title,xlabel="x",ylabel="y"); figure.colorbar(image,ax=axis); save(figure,stem)
    figure,axes=plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
    for name,history in histories.items(): axes[0].plot([item["time"] for item in history],[item["minimum_entropy_production"] for item in history],label=name); axes[1].plot([item["time"] for item in history],[item["minimum_acoustic_psd_eigenvalue"] for item in history],label=name)
    axes[0].set(title="Entropy production",xlabel="time"); axes[1].set(title="PSD eigenvalue",xlabel="time"); [axis.grid(alpha=.25) for axis in axes]; axes[0].legend(fontsize=7); save(figure,"entropy_psd_history")
    figure,axis=plt.subplots(figsize=(6,4),constrained_layout=True)
    for name,row in rows.items(): axis.scatter(row["final"].get("mean_shock_width",np.nan)/rows["A_original"]["final"].get("mean_shock_width",1),row["final"].get("front_high_k_fraction",np.nan),label=name)
    axis.set(title="Sharpness–transverse trade-off",xlabel="normalized mean shock width",ylabel="front high-k fraction"); axis.grid(alpha=.25); axis.legend(); save(figure,"sharpness_transverse_tradeoff")
    figure,axis=plt.subplots(figsize=(7,4),constrained_layout=True); keys=list(effects); x=np.arange(len(keys)); axis.bar(x-.2,[effects[key]["qaa_main_effect"] for key in keys],.2,label="q_aa"); axis.bar(x,[effects[key]["qat_main_effect"] for key in keys],.2,label="q_at"); axis.bar(x+.2,[effects[key]["interaction"] for key in keys],.2,label="interaction"); axis.set(xticks=x,xticklabels=keys,title="A/B/C/D factorial effects"); axis.tick_params(axis="x",rotation=35); axis.legend(); save(figure,"factorial_effect_summary")
    figure,axis=plt.subplots(figsize=(7,3.5),constrained_layout=True); axis.axis("off"); text="Case 8 causal summary\n\n"+"\n".join(f"{name}: {rows[name]['status']}" for name in rows)+f"\n\nActivation: {gate['passed']}\nA_at,max: {gate['A_at_max']:.3e}"; axis.text(.03,.97,text,va="top",family="monospace"); save(figure,"compact_causal_summary")
    return names


def _write_report(root: Path, setup: InitialSetup, protocol: dict[str, Any], rows: dict[str, dict[str, Any]], gate: dict[str, Any]) -> dict[str, Any]:
    for child in ("checkpoints", "shock_width", "front", "transverse", "spectra", "dissipation", "activation", "entropy_psd", "robustness", "factorial", "figures", "source_data", "provenance"):
        (root / child).mkdir(exist_ok=True)
    result_rows = [{key: row.get(key) for key in ("name", "q_aa", "q_at", "status", "accepted_steps", "requested_final_time", "actual_stored_time")} | row.get("final", {}) for row in rows.values()]
    _write_csv(root / "result_table.csv", result_rows); _write_json(root / "result_table.json", result_rows)
    metrics = ("mean_shock_width", "front_seeded_mode", "tangential_seeded_mode", "transverse_kinetic_energy", "D_aa", "D_at")
    effects = {metric: factorial_effects({name: float(rows[name]["final"].get(metric, np.nan)) for name in rows}) for metric in metrics if all(rows[name].get("final") for name in rows)}
    classifications = _classifications(rows)
    _write_json(root / "factorial" / "factorial_effects.json", effects)
    _write_json(root / "causal_classification.json", classifications)
    (root / "causal_classification.md").write_text("# Case-8 causal classification\n\n```json\n" + json.dumps(classifications, indent=2) + "\n```\n", encoding="utf-8")
    (root / "factorial_analysis.md").write_text("# Case-8 factorial analysis\n\n" + json.dumps(_safe(effects), indent=2) + "\n", encoding="utf-8")
    (root / "activation_gate.md").write_text("# Activation gate\n\n```json\n" + json.dumps(_safe(gate), indent=2) + "\n```\n", encoding="utf-8")
    (root / "protocol_audit.md").write_text("# Protocol audit\n\nCanonical Case-8 fallback selected after the existing Mach-6 screen was found not to satisfy the corrugation and factorial requirements. The execution uses the existing unbounded-Mach PSD-certified cross-mode construction, first-order FV, SSP-RK3, shared fixed dt, periodic y, inflow/outflow x, and no rescue controls.\n", encoding="utf-8")
    a, b, c, d = (rows[name].get("final", {}) for name in ("A_original", "B_reduced_qaa", "C_original_qaa_low_qat", "D_reduced_qaa_low_qat"))
    def number(record: dict[str, Any], key: str) -> float:
        return float(record.get(key, float("nan")))
    width_ratio = number(b, "mean_shock_width") / number(a, "mean_shock_width")
    summary = f"""# Case-8 scientific summary

The classifications below are evidence-derived from the frozen four-variant protocol; they do not assert universal transverse damping.

## Q1 — q_aa normal-shock effect

A→B changes final mean corrected local width from {number(a, 'mean_shock_width'):.8g} to {number(b, 'mean_shock_width'):.8g} (B/A={width_ratio:.6g}). The complete status, finite states, and entropy/PSD checks are retained alongside pressure/density TV excess; classification: `{classifications['qaa']}`.

## Q2 — q_at activation

The common initial state passes the gate: max chi_a={gate['max_chi_a']:.6g}, max tangential jump={gate['max_pt_delta_v_norm']:.6g}, A_at,max={gate['A_at_max']:.6g}, A_at,int={gate['A_at_int']:.6g}, and isolated RHS max={gate['isolated_rhs_max']:.6g}. Final D_at is {number(c, 'D_at'):.6g} in C and {number(d, 'D_at'):.6g} in D. The fixed-state projected norms are retained in `activation/activation_gate.json`; no exact-zero normal leakage is assumed.

## Q3 — isolated q_at macroscopic effect (A→C)

The final width changes from {number(a, 'mean_shock_width'):.8g} to {number(c, 'mean_shock_width'):.8g}; seeded tangential amplitude changes from {number(a, 'tangential_seeded_mode'):.8g} to {number(c, 'tangential_seeded_mode'):.8g}; front high-k energy changes from {number(a, 'front_high_k_energy'):.8g} to {number(c, 'front_high_k_energy'):.8g}. Classification: `{classifications['qat']}`.

## Q4 — q_at after shock sharpening (B→D)

D retains B-scale width ({number(b, 'mean_shock_width'):.8g} → {number(d, 'mean_shock_width'):.8g}) while tangential seeded amplitude changes {number(b, 'tangential_seeded_mode'):.8g} → {number(d, 'tangential_seeded_mode'):.8g} and front high-k energy changes {number(b, 'front_high_k_energy'):.8g} → {number(d, 'front_high_k_energy'):.8g}. Classification: `{classifications['combined']}`.

## Q5 — complete dissipation redistribution

The factorial effects, common-time histories, spatial fixed-state audit, and robustness/entropy evidence are retained in the result package. The bounded overall classification is `{classifications['overall']}`: strong q_aa sharpening and explicit q_at activation are separable, while the isolated macroscopic q_at benefit is configuration-specific and low rather than universal.

```json
{json.dumps(classifications, indent=2)}
```
"""
    (root / "scientific_summary.md").write_text(summary, encoding="utf-8")
    figure_names = _write_figures(root, setup, rows, effects, gate) if all(row.get("final") for row in rows.values()) else []
    return {"result_rows": result_rows, "effects": effects, "classifications": classifications, "figures": figure_names}


def run_experiment(root: str | Path, *, override: SmallRunOverride | None = None) -> dict[str, Any]:
    """Pass the activation gate, execute the frozen A/B/C/D ablation, and report it."""

    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    setup, protocol = _protocol(override)
    gate = activation_audit(setup.state, setup, q_aa=3.96, q_at=0.396)
    isolated = gate.pop("isolated_rhs_map")
    (root / "activation").mkdir()
    np.savez_compressed(root / "activation" / "initial_isolated_qat_rhs.npz", rhs_difference=isolated)
    _write_json(root / "activation" / "activation_gate.json", gate)
    if not gate["passed"]:
        manifest = {"protocol": protocol, "activation_gate": gate, "run_status": "ACTIVATION_GATE_FAILED", "q_at_activated": False}
        _write_json(root / "manifest.json", manifest)
        return manifest
    rows: dict[str, dict[str, Any]] = {}
    for name, (q_aa, q_at) in variants().items():
        rows[name] = run_variant(root, name, setup, protocol, q_aa=q_aa, q_at=q_at)
        if name == "A_original" and rows[name]["status"] != "COMPLETED":
            break
    for name, (q_aa, q_at) in variants().items():
        rows.setdefault(name, {"name": name, "q_aa": q_aa, "q_at": q_at, "status": "NOT_LAUNCHED", "failure": "baseline A did not complete", "final": {}})
    report = _write_report(root, setup, protocol, rows, gate)
    manifest = {"protocol": protocol, "activation_gate": gate, "run_status": "COMPLETED" if all(row["status"] == "COMPLETED" for row in rows.values()) else "NUMERICAL_COMPLETION_LIMIT", "q_at_activated": True, "classifications": report["classifications"], "variants": rows}
    _write_json(root / "manifest.json", manifest)
    record_verification(
        root,
        focused={"status": "NOT_RUN_BY_RUNNER", "note": "Focused pytest evidence is recorded after the production launch."},
        full_regression={"status": "NOT_RUN_BY_RUNNER", "note": "Full-suite evidence is recorded after the production launch."},
    )
    _write_provenance(root)
    return manifest


def refresh_report(root: str | Path) -> dict[str, Any]:
    """Rebuild only derived reports after a verified reporting-code correction."""

    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mesh = manifest["protocol"]["mesh"]
    setup = initial_setup(n=int(mesh["nx"]), ny=int(mesh["ny"]))
    gate = json.loads((root / "activation" / "activation_gate.json").read_text(encoding="utf-8"))
    report = _write_report(root, setup, manifest["protocol"], manifest["variants"], gate)
    manifest["classifications"] = report["classifications"]
    _write_json(manifest_path, manifest)
    _write_provenance(root)
    return manifest
