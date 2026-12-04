"""Frozen causal driver for the historical Shock-Vortex protocol completion."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from solver.cases import shock_vortex as sv
from solver.core.entropy import entropy_variables
from solver.core.euler import conservative_to_primitive
from solver.diagnostics import shock_vortex as diagnostics
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation


ALLOWED_PROVENANCE = sv.ALLOWED_PROVENANCE
OUTPUT_DIRECTORY = Path("results/shock_vortex_causal_v1")


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_manifest() -> dict[str, object]:
    """Return the immutable historical/completion protocol record."""

    manifest = sv.historical_protocol()
    source_pdf = Path("跨马赫非交换熵稳定通量.pdf")
    extracted = Path("tmp/pdfs/page_extract/p26.txt")
    manifest.update(
        {
            "historical_evidence": {
                "source_pdf": str(source_pdf),
                "source_pdf_sha256": _sha256(source_pdf),
                "recovered_page_text": str(extracted),
                "recovered_page_text_sha256": _sha256(extracted),
                "statement": "The manuscript explicitly supplies the physical Shock-Vortex setup and first-five-case Backward-Euler protocol, but not executable boundaries, downstream primitives, or a target-solver fixed-step count.",
            },
            "numerical_protocol": {
                "space": "cell-centred first-order finite volume, piecewise constant reconstruction",
                "integrator": "Backward Euler",
                "initial_cfl": sv.HISTORICAL_INITIAL_CFL,
                "common_timestep_rule": "initial CFL-1 state determines an integer fixed partition of requested final time",
                "repair": "none",
            },
            "frozen_variants": [
                {"name": name, "q_aa": qaa, "q_at": qat}
                for name, qaa, qat in sv.frozen_variants()
            ],
            "prohibitions": [
                "no parameter scan", "no q_aa or q_at selection", "no positivity clipping",
                "no timestep retry", "no variant-specific boundaries", "no grid refinement",
                "no new high-resolution reference", "no flux modification",
            ],
        }
    )
    return manifest


def _jsonable(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _latest_state(row: dict[str, object], field: str) -> tuple[np.ndarray, float]:
    directory = Path(str(row["case_directory"])) / field
    candidates = sorted(directory.glob("checkpoint_*.npz"))
    if not candidates:
        candidates = sorted(directory.glob("last_physical_state.npz"))
    if not candidates:
        raise FileNotFoundError(f"missing saved {field} state")
    with np.load(candidates[-1]) as source:
        return np.asarray(source["state"]), float(source["time"])


def _activation_budget(state: np.ndarray, setup: sv.ShockVortexSetup, *, q_aa: float, q_at: float) -> dict[str, float]:
    totals = {"A_at_max": 0.0, "A_at_int": 0.0, "D_at": 0.0, "D_aa": 0.0, "minimum_entropy_production": float("inf"), "minimum_psd_eigenvalue": float("inf")}
    interfaces = (
        (state[:, :-1], state[:, 1:], np.array([1.0, 0.0]), setup.mesh.dy),
        (state[:-1, :], state[1:, :], np.array([0.0, 1.0]), setup.mesh.dx),
    )
    for left, right, normal, measure in interfaces:
        dissipation, info = proposed_cross_mode_dissipation(left, right, normal, setup.gas, q_aa=q_aa, q_at=q_at)
        zero, _ = proposed_cross_mode_dissipation(left, right, normal, setup.gas, q_aa=0.0, q_at=0.0)
        acoustic, _ = proposed_cross_mode_dissipation(left, right, normal, setup.gas, q_aa=q_aa, q_at=0.0)
        jump = entropy_variables(right, setup.gas) - entropy_variables(left, setup.gas)
        production = np.einsum("...i,...ij,...j->...", jump, dissipation, jump)
        p_zero = np.einsum("...i,...ij,...j->...", jump, zero, jump)
        p_acoustic = np.einsum("...i,...ij,...j->...", jump, acoustic, jump)
        opportunity = np.asarray(info["chi_a"]) * np.asarray(info["j"][2]) ** 2
        totals["A_at_max"] = max(totals["A_at_max"], float(np.max(opportunity)))
        totals["A_at_int"] += float(np.sum(opportunity) * measure)
        totals["D_at"] += float(np.sum(production - p_acoustic) * measure)
        totals["D_aa"] += float(np.sum(p_acoustic - p_zero) * measure)
        totals["minimum_entropy_production"] = min(totals["minimum_entropy_production"], float(np.min(production)))
        totals["minimum_psd_eigenvalue"] = min(totals["minimum_psd_eigenvalue"], float(np.min(np.linalg.eigvalsh(dissipation))))
    return totals


def _front_and_width(state: np.ndarray, setup: sv.ShockVortexSetup) -> tuple[dict[str, object], list[dict[str, object]]]:
    primitive = conservative_to_primitive(state, setup.gas)
    pressure = primitive[..., 3]
    x = setup.mesh.xlim[0] + (np.arange(setup.mesh.nx) + 0.5) * setup.mesh.dx
    y = setup.mesh.ylim[0] + (np.arange(setup.mesh.ny) + 0.5) * setup.mesh.dy
    crossings: list[dict[str, object]] = []
    fronts: list[float] = []
    for index, row in enumerate(pressure):
        span = float(np.ptp(row))
        if span <= 1.0e-12:
            continue
        anchor_index = int(np.argmax(np.abs(np.diff(row))))
        anchor = float(0.5 * (x[anchor_index] + x[anchor_index + 1]))
        try:
            result = diagnostics.select_local_crossings(x, (row - np.min(row)) / span, anchor_x=anchor, increasing=True)
        except ValueError as error:
            crossings.append({"sampling_y": float(y[index]), "rejection_reason": str(error)})
            continue
        result["sampling_y"] = float(y[index])
        crossings.append(result)
        fronts.append(float(result["selected_p50"]))
    if len(fronts) < 3:
        return {"front_hf_rms_cells": float("nan"), "shock_width": float("nan")}, crossings
    selected = [item for item in crossings if "width" in item]
    metrics = diagnostics.front_metrics(y[: len(fronts)], np.asarray(fronts), cell_size=setup.mesh.dx)
    metrics["shock_width"] = float(np.mean([float(item["width"]) for item in selected]))
    metrics["shock_width_min"] = float(np.min([float(item["width"]) for item in selected]))
    metrics["shock_width_max"] = float(np.max([float(item["width"]) for item in selected]))
    metrics["front_hf_rms_cells"] = metrics["hf_rms_cells"]
    return metrics, crossings


def analyze_variant(row: dict[str, object]) -> dict[str, object]:
    """Create pure final-state sources and scalar diagnostics for one saved variant."""

    interaction, time = _latest_state(row, "interaction")
    control, control_time = _latest_state(row, "matched_control")
    if not np.isclose(time, control_time):
        raise ValueError("interaction and matched-control diagnostics require the same time")
    setup = sv.initial_setup(nx=interaction.shape[1], ny=interaction.shape[0])
    front, crossings = _front_and_width(interaction, setup)
    vortex = diagnostics.tracked_vortex_metrics(interaction, control, setup.mesh)
    spectrum = diagnostics.vorticity_spectrum(np.asarray(vortex["physical_vorticity"]))
    activation = _activation_budget(interaction, setup, q_aa=float(row["q_aa"]), q_at=float(row["q_at"]))
    primitive = conservative_to_primitive(interaction, setup.gas)
    metrics: dict[str, object] = {
        "analysis_time": time,
        **{key: value for key, value in front.items() if key not in {"front_position", "smooth_front", "residual", "high_pass", "coefficients"}},
        **{key: value for key, value in vortex.items() if key != "physical_vorticity"},
        "vorticity_high_k_fraction": spectrum["high_k_fraction"],
        "pressure_tv": float(np.mean([np.sum(np.abs(np.diff(values))) for values in primitive[..., 3]])),
        "density_tv": float(np.mean([np.sum(np.abs(np.diff(values))) for values in primitive[..., 0]])),
        **activation,
    }
    directory = Path(str(row["case_directory"]))
    payloads = {
        "shock_crossings.json": {"crossings": crossings},
        "shock_front.json": front,
        "vortex_tracking.json": {key: value for key, value in vortex.items() if key != "physical_vorticity"},
        "vortex_spectrum.json": spectrum,
        "activation.json": activation,
    }
    for filename, payload in payloads.items():
        (directory / filename).write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")
    return metrics


def cross_modal_activation_gate(row: dict[str, object]) -> dict[str, object]:
    """Test the predeclared B-state opportunity before D is eligible to launch."""

    state, _ = _latest_state(row, "interaction")
    setup = sv.initial_setup(nx=state.shape[1], ny=state.shape[0])
    q_aa = float(row["q_aa"])
    low = sv.shock_vortex_rhs(state, setup, q_aa=q_aa, q_at=0.396)
    zero = sv.shock_vortex_rhs(state, setup, q_aa=q_aa, q_at=0.0)
    budget = _activation_budget(state, setup, q_aa=q_aa, q_at=0.396)
    gate = {**budget, "isolated_qat_rhs_change_max": float(np.max(np.abs(low - zero)))}
    gate["passed"] = bool(
        gate["A_at_max"] > 0.0 and gate["A_at_int"] > 0.0 and gate["D_at"] > 0.0
        and gate["isolated_qat_rhs_change_max"] > 0.0
        and gate["minimum_entropy_production"] >= -1.0e-11
        and gate["minimum_psd_eigenvalue"] >= -1.0e-11
    )
    return gate


def _classification(rows: list[dict[str, object]], activation_passed: bool | None) -> dict[str, object]:
    if any(row.get("status") != "COMPLETED" for row in rows):
        return {"qaa_classification": "SHOCK_VORTEX_PROTOCOL_FAILURE", "qat_classification": "SHOCK_VORTEX_PROTOCOL_FAILURE"}
    if len(rows) < 2:
        return {"qaa_classification": "SHOCK_VORTEX_PROTOCOL_FAILURE", "qat_classification": "SHOCK_VORTEX_PROTOCOL_FAILURE"}
    a, b = rows[:2]
    ratio = float(b.get("shock_width", np.nan)) / float(a.get("shock_width", np.nan))
    qaa = "SHOCK_VORTEX_QAA_NO_MEASURABLE_SHARPENING" if not np.isfinite(ratio) or ratio >= 0.99 else "SHOCK_VORTEX_QAA_SHARPENING_WITH_VORTEX_PRESERVATION"
    if not activation_passed:
        qat = "SHOCK_VORTEX_QAT_CHANNEL_NOT_ACTIVATED"
    elif len(rows) < 3:
        qat = "SHOCK_VORTEX_PROTOCOL_FAILURE"
    else:
        d = rows[2]
        width_ok = float(d.get("shock_width", np.inf)) <= 1.05 * float(b.get("shock_width", np.nan))
        hf_ok = float(d.get("front_hf_rms_cells", np.inf)) <= float(b.get("front_hf_rms_cells", np.nan))
        vortex_ok = float(d.get("absolute_circulation", 0.0)) >= 0.95 * float(b.get("absolute_circulation", np.inf))
        qat = "SHOCK_VORTEX_QAT_SELECTIVE_CONTROL_WITH_VORTEX_PRESERVATION" if width_ok and hf_ok and vortex_ok else "SHOCK_VORTEX_QAT_MIXED_RESPONSE"
    return {"qaa_classification": qaa, "qat_classification": qat, "shock_width_ratio_B_to_A": ratio}


def numerical_completion_limit_record(
    *,
    accepted_steps: int,
    completed_time: float,
    requested_final_time: float,
    dt: float,
    observed_os_process_cpu_seconds_before_termination: float | None = None,
) -> dict[str, object]:
    """Describe a user-authorized D stop without assigning a physical q_at outcome."""

    return {
        "classification": "SHOCK_VORTEX_QAT_NUMERICAL_COMPLETION_LIMIT",
        "predefined_classification": "SHOCK_VORTEX_PROTOCOL_FAILURE",
        "termination_type": "USER_AUTHORIZED_RESOURCE_STOP",
        "accepted_step": int(accepted_steps),
        "completed_time": float(completed_time),
        "requested_final_time": float(requested_final_time),
        "dt": float(dt),
        "completed_requested_time": bool(np.isclose(completed_time, requested_final_time)),
        "no_final_D_solution_for_B_to_D_causal_comparison": True,
        "constitutes_evidence_against_q_at_physical_mechanism": False,
        "interpretation": (
            "protocol failure occurred before completion to the requested final time and therefore "
            "does not constitute evidence against the q_at physical mechanism."
        ),
        "prohibited_remediations_not_attempted": [
            "no A/B rerun", "no smaller CFL", "no JFNK/GMRES/preconditioner/Newton modification",
            "no timestep retry", "no integrator change from Backward Euler", "no q_aa or q_at scan",
        ],
        "observed_os_process_cpu_seconds_before_termination": observed_os_process_cpu_seconds_before_termination,
    }


def _write_tables(root: Path, rows: list[dict[str, object]]) -> None:
    public = [{key: _jsonable(value) for key, value in row.items()} for row in rows]
    (root / "result_table.json").write_text(json.dumps(public, indent=2), encoding="utf-8")
    fields = sorted({key for row in public for key in row})
    with (root / "result_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()} for row in public])


def _write_audit_and_summary(root: Path, manifest: dict[str, object]) -> None:
    components = manifest["protocol_components"]
    audit = ["# Shock-Vortex Protocol Audit", "", "Identity: `HISTORICAL_SHOCK_VORTEX_WITH_PROTOCOL_COMPLETION`.", "", "This is a historical Shock-Vortex protocol with physics/numerical completion of undocumented details, not an exact historical reproduction.", "", "## Component provenance", ""]
    audit.extend(f"- `{item['name']}`: `{item['provenance']}` -- {json.dumps(item['value'])}." for item in components)
    audit.extend(["", "## Executed variants", ""])
    audit.extend(f"- `{row['variant']}`: status `{row['status']}`, q_aa={row['q_aa']}, q_at={row['q_at']}." for row in manifest["rows"])
    if "failure_record" in manifest:
        failure = manifest["failure_record"]
        audit.extend(["", "## D numerical-completion limit", "", f"- `{failure['interpretation']}`", f"- Last durable paired checkpoint: step `{failure['accepted_step']}`, time `{failure['completed_time']}`; requested time `{failure['requested_final_time']}`."])
    (root / "protocol_audit.md").write_text("\n".join(audit) + "\n", encoding="utf-8")
    summary = ["# Historical Shock-Vortex Causal Experiment", "", "The causal interpretation separately reports shock sharpness, shock-front numerical HF content, and physical-vortex preservation.", "", "## Causal classifications", "", f"`{json.dumps(manifest['causal_classification'])}`", "", "## Runs", ""]
    summary.extend(f"- `{row['variant']}`: `{row['status']}`." for row in manifest["rows"])
    if "failure_record" in manifest:
        summary.extend(["", "## D interpretation", "", manifest["failure_record"]["interpretation"], "The B activation evidence is preserved as a nonzero opportunity for the channel, but no B→D macroscopic causal conclusion is reported."])
    (root / "scientific_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _completed_row_with_saved_diagnostics(root: Path, variant: str) -> dict[str, object]:
    """Load an already completed A/B run; never advances its numerical state."""

    directory = root / variant
    row = _load_json(directory / "case_row.json")
    front = _load_json(directory / "shock_front.json")
    vortex = _load_json(directory / "vortex_tracking.json")
    spectrum = _load_json(directory / "vortex_spectrum.json")
    row.update({
        key: front[key]
        for key in ("shock_width", "shock_width_min", "shock_width_max", "front_hf_rms_cells", "hf_rms_cells", "high_mode_fraction")
        if key in front
    })
    row.update({key: vortex[key] for key in ("absolute_circulation", "enstrophy", "vorticity_rms", "peak_vorticity", "core_radius") if key in vortex})
    row["vorticity_high_k_fraction"] = spectrum.get("high_k_fraction")
    return row


def _paired_last_checkpoint(directory: Path) -> tuple[int, float]:
    interaction = {path.stem.split("_")[-1]: path for path in (directory / "interaction").glob("checkpoint_*.npz")}
    control = {path.stem.split("_")[-1]: path for path in (directory / "matched_control").glob("checkpoint_*.npz")}
    common = sorted(set(interaction) & set(control), key=int)
    if not common:
        raise FileNotFoundError("D has no common durable interaction/control checkpoint")
    step = int(common[-1])
    with np.load(interaction[common[-1]]) as source:
        time = float(source["time"])
    with np.load(control[common[-1]]) as source:
        if not np.isclose(time, float(source["time"])):
            raise ValueError("D interaction/control durable checkpoints are not time matched")
    return step, time


def finalize_numerical_completion_limit(
    output_directory: Path,
    *,
    observed_os_process_cpu_seconds_before_termination: float | None = None,
) -> dict[str, object]:
    """Archive completed A/B and an interrupted D without interpreting D physically."""

    root = Path(output_directory)
    a = _completed_row_with_saved_diagnostics(root, "A_original")
    b = _completed_row_with_saved_diagnostics(root, "B_reduced_qaa")
    activation = cross_modal_activation_gate(b)
    (root / "B_reduced_qaa" / "activation_gate.json").write_text(json.dumps(_jsonable(activation), indent=2), encoding="utf-8")

    d_directory = root / "D_reduced_qaa_low_qat"
    d_metadata = _load_json(d_directory / "run_metadata.json")
    step, time = _paired_last_checkpoint(d_directory)
    failure = numerical_completion_limit_record(
        accepted_steps=step,
        completed_time=time,
        requested_final_time=float(d_metadata["requested_final_time"]),
        dt=float(d_metadata["dt"]),
        observed_os_process_cpu_seconds_before_termination=observed_os_process_cpu_seconds_before_termination,
    )
    failure.update({
        "saved_step_zero_state": str(d_directory / "interaction" / "checkpoint_00000.npz"),
        "saved_paired_checkpoint": str(d_directory / "interaction" / f"checkpoint_{step:05d}.npz"),
        "activation_evidence": str(root / "B_reduced_qaa" / "activation_gate.json"),
        "solver_diagnostics": str(d_directory / "run_metadata.json"),
        "run_cost_evidence": "observed OS process CPU seconds captured before termination; durable checkpoint timestamps preserved",
    })
    (d_directory / "failure_record.json").write_text(json.dumps(_jsonable(failure), indent=2), encoding="utf-8")
    d_row = {
        "variant": "D_reduced_qaa_low_qat", "q_aa": 3.96, "q_at": 0.396,
        "status": "NUMERICAL_COMPLETION_LIMIT", "case_directory": str(d_directory),
        "accepted_steps": step, "completed_time": time,
        "requested_final_time": float(d_metadata["requested_final_time"]), "interaction_dt": float(d_metadata["dt"]),
        "failure_record": str(d_directory / "failure_record.json"),
        "excluded_from_B_to_D_final_physical_comparison": True,
    }
    (d_directory / "case_row.json").write_text(json.dumps(_jsonable(d_row), indent=2), encoding="utf-8")

    qaa = _classification([a, b], bool(activation["passed"]))
    classification = {
        "qaa_classification": qaa["qaa_classification"],
        "shock_width_ratio_B_to_A": qaa["shock_width_ratio_B_to_A"],
        "qat_classification": "SHOCK_VORTEX_QAT_NUMERICAL_COMPLETION_LIMIT",
        "qat_predefined_classification": "SHOCK_VORTEX_PROTOCOL_FAILURE",
        "qat_interpretation": failure["interpretation"],
    }
    rows = [a, b, d_row]
    manifest = {
        **protocol_manifest(), "rows": rows, "activation_gate": activation,
        "launched_variants": [row["variant"] for row in rows],
        "causal_classification": classification, "failure_record": failure,
        "execution_status": "STOPPED_AFTER_USER_AUTHORIZED_D_TERMINATION",
    }
    _write_tables(root, rows)
    _write_audit_and_summary(root, manifest)
    (root / "manifest.json").write_text(json.dumps(_jsonable(manifest), indent=2), encoding="utf-8")
    return manifest


def run_experiment(
    output_directory: Path,
    *,
    runner: Callable[..., dict[str, object]] | None = None,
    analyze: Callable[[dict[str, object]], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Run A, then B, then D only after B's immutable activation gate passes."""

    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    runner = sv.run_variant if runner is None else runner
    analyze = analyze_variant if analyze is None else analyze
    rows: list[dict[str, object]] = []
    for name, qaa, qat in sv.frozen_variants()[:2]:
        row = runner(name, qaa, qat, root)
        row.update(analyze(row))
        rows.append(row)
    activation = cross_modal_activation_gate(rows[1]) if analyze is analyze_variant else {"passed": bool(rows[1].get("activation_gate_passed", False))}
    if rows[0].get("status") == "COMPLETED" and rows[1].get("status") == "COMPLETED" and activation["passed"]:
        name, qaa, qat = sv.frozen_variants()[2]
        row = runner(name, qaa, qat, root)
        row.update(analyze(row))
        rows.append(row)
    manifest = {**protocol_manifest(), "rows": rows, "activation_gate": activation, "launched_variants": [row["variant"] for row in rows]}
    manifest["causal_classification"] = _classification(rows, bool(activation["passed"]))
    _write_tables(root, rows)
    _write_audit_and_summary(root, manifest)
    (root / "manifest.json").write_text(json.dumps(_jsonable(manifest), indent=2), encoding="utf-8")
    return manifest
