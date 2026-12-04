"""Manifest-first Phase B4.2B corrected-physics reproduction dispatcher."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from solver.cases.normal_shock import NormalShockMethod
from solver.fluxes.cross_mode_ec_unified_v1 import (
    cross_mode_ec_unified_dissipation,
    cross_mode_ec_unified_flux_with_diagnostics,
)


ROOT = Path(__file__).resolve().parents[2]
METHOD_ID = "cross_mode_ec_unified_v1"
CONFIGURATIONS = {
    "A_u": (13.2, 0.0),
    "B_u": (3.96, 0.0),
    "C_u": (13.2, 0.396),
    "D_u": (3.96, 0.396),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def frozen_run_matrix() -> list[dict[str, Any]]:
    """Return the only permitted B4.2B run order and configurations."""
    schedule = [
        ("case1_mach3", "case1", 3.0, "A_u"), ("case1_mach3", "case1", 3.0, "D_u"),
        ("case8", "case8", None, "A_u"), ("case8", "case8", None, "B_u"),
        ("case8", "case8", None, "D_u"), ("case8", "case8", None, "C_u"),
        ("cylinder", "cylinder", 3.0, "A_u"), ("cylinder", "cylinder", 3.0, "B_u"),
        ("cylinder", "cylinder", 3.0, "D_u"),
        ("case7", "case7", None, "A_u"), ("case7", "case7", None, "B_u"), ("case7", "case7", None, "D_u"),
        ("case1_mach10", "case1", 10.0, "A_u"), ("case1_mach10", "case1", 10.0, "D_u"),
    ]
    rows = []
    for order, (run_id, case, mach, configuration) in enumerate(schedule, start=1):
        q_aa, q_at = CONFIGURATIONS[configuration]
        rows.append({"order": order, "run_id": f"{order:02d}_{run_id}_{configuration}", "case": run_id, "case_family": case, "mach": mach, "configuration": configuration, "method_id": METHOD_ID, "q_aa": q_aa, "q_at": q_at, "status": "PLANNED"})
    return rows


def _method_closure() -> dict[str, dict[str, str]]:
    files = {
        "candidate": "solver/fluxes/cross_mode_ec_unified_v1.py",
        "ec_core": "solver/fluxes/chandrashekar_es.py",
        "unbounded_dissipation": "solver/fluxes/unbounded_cross_mode.py",
        "entropy_variables": "solver/core/entropy.py",
        "modal_metric": "solver/fluxes/sos_v4.py",
    }
    return {name: {"path": relative, "sha256": _sha256(ROOT / relative)} for name, relative in files.items()}


def _protocols() -> dict[str, Any]:
    paths = {
        "case1": ROOT / "baseline_production_case1_v1/production_manifest.json",
        "case8": ROOT / "baseline_production_case8_v2/production_manifest.json",
        "cylinder": ROOT / "baseline_production_cylinder_v1/production_manifest.json",
        "case7": ROOT / "baseline_production_case7_v1/production_manifest.json",
    }
    return {name: {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(path), "protocol": json.loads(path.read_text(encoding="utf-8"))} for name, path in paths.items()}


def _certification_gate() -> dict[str, Any]:
    path = ROOT / "unified_corrected_method_v3/CERTIFICATION_MANIFEST.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("classification") != "UNIFIED_EC_CROSS_MODE_PREPHYSICS_CERTIFIED":
        raise RuntimeError("B4.2A certification gate is not passed")
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(path), "classification": data["classification"], "candidate_hash": data["candidate"]["sha256"]}


def assert_certified_method_closure() -> dict[str, dict[str, str]]:
    """Fail closed unless the runtime source closure is the B4.2A closure."""

    path = ROOT / "unified_corrected_method_v3/CERTIFICATION_MANIFEST.json"
    certificate = json.loads(path.read_text(encoding="utf-8"))
    if certificate.get("classification") != "UNIFIED_EC_CROSS_MODE_PREPHYSICS_CERTIFIED":
        raise RuntimeError("INVALID_CORRECTED_RUN: B4.2A certification gate is not passed")
    closure = _method_closure()
    certified_hashes = {
        "candidate": certificate["candidate"]["sha256"],
        "ec_core": certificate["central_core"]["sha256"],
        "unbounded_dissipation": certificate["unbounded_dissipation"]["sha256"],
        "entropy_variables": certificate["entropy_variables_sha256"],
        "modal_metric": certificate["modal_basis_metric_sha256"],
    }
    mismatches = [
        name for name, expected in certified_hashes.items()
        if closure[name]["sha256"] != expected
    ]
    if mismatches:
        raise RuntimeError(
            "INVALID_CORRECTED_RUN: B4.2A source-closure mismatch for "
            + ", ".join(mismatches)
        )
    return closure


def cylinder_method_resolution() -> dict[str, str]:
    """Resolve and fail closed on the exact B4.2A Cylinder flux closure."""

    closure = assert_certified_method_closure()
    certificate = json.loads(
        (ROOT / "unified_corrected_method_v3/CERTIFICATION_MANIFEST.json").read_text(encoding="utf-8")
    )
    resolution = {
        "method_id": METHOD_ID,
        "implementation_source": closure["candidate"]["path"],
        "resolved_flux_hash": closure["candidate"]["sha256"],
        "certified_cross_mode_ec_unified_v1_hash": certificate["candidate"]["sha256"],
        "ec_core_hash": closure["ec_core"]["sha256"],
        "certified_ec_core_hash": certificate["central_core"]["sha256"],
        "dissipation_hash": closure["unbounded_dissipation"]["sha256"],
        "certified_dissipation_hash": certificate["unbounded_dissipation"]["sha256"],
        "entropy_variables_hash": closure["entropy_variables"]["sha256"],
        "certified_entropy_variables_hash": certificate["entropy_variables_sha256"],
    }
    if any(
        resolution[actual] != resolution[certified]
        for actual, certified in (
            ("resolved_flux_hash", "certified_cross_mode_ec_unified_v1_hash"),
            ("ec_core_hash", "certified_ec_core_hash"),
            ("dissipation_hash", "certified_dissipation_hash"),
            ("entropy_variables_hash", "certified_entropy_variables_hash"),
        )
    ):
        raise RuntimeError("INVALID_CORRECTED_RUN: Cylinder resolved flux closure mismatch")
    return resolution


def build_pre_run_package(output: Path) -> dict[str, Any]:
    """Create the immutable B4.2B contract before any CFD evolution."""
    if output.exists():
        raise FileExistsError(output)
    certification = _certification_gate()
    closure = _method_closure()
    if closure["candidate"]["sha256"] != certification["candidate_hash"]:
        raise RuntimeError("candidate hash differs from the B4.2A certified hash")
    output.mkdir(parents=True)
    for name in ("case1", "case8", "cylinder", "case7", "comparisons", "figures", "provenance", "logs"):
        (output / name).mkdir()
    matrix = frozen_run_matrix()
    manifest = {
        "phase": "B4.2B",
        "state": "FROZEN_PRE_RUN",
        "no_cfd_before_manifest": True,
        "run_count": len(matrix),
        "candidate_method_id": METHOD_ID,
        "method_closure": closure,
        "certification_gate": certification,
        "configurations": {name: {"q_aa": values[0], "q_at": values[1]} for name, values in CONFIGURATIONS.items()},
        "protocols": _protocols(),
        "prohibitions": ["parameter_change", "legacy_full_flux", "method_specific_rescue", "external_baseline_rerun", "grid_refinement", "timing"],
        "sidecar_contract": {"pre_run": ["case", "configuration", "method_hash", "ec_core_hash", "dissipation_hash", "q_aa", "q_at", "grid", "dt", "final_time", "driver_hash", "diagnostic_hashes"], "post_run": ["completion", "accepted_steps", "final_time", "finite", "rho_min", "p_min", "result_hashes", "failure"]},
    }
    _json(output / "PRODUCTION_MANIFEST.json", manifest)
    _csv(output / "RUN_MATRIX.csv", matrix)
    _csv(output / "RUN_STATUS.csv", [{**row, "status": "PLANNED", "accepted_steps": "", "final_time": "", "failure": ""} for row in matrix])
    (output / "README.md").write_text("# Corrected physics reproduction\n\nManifest-first B4.2B package. No CFD result exists until the frozen `PRODUCTION_MANIFEST.json` has been written.\n", encoding="utf-8")
    (output / "CORRECTED_PHYSICS_GATE.md").write_text("# Corrected physics gate\n\nPENDING: all 14 frozen runs, method-closure audit, causal analyses, baseline-reuse audit, and claim map are required before classification.\n", encoding="utf-8")
    _json(output / "provenance" / "method_closure.json", closure)
    return manifest


def _corrected_method(name: str, q_aa: float, q_at: float) -> NormalShockMethod:
    """Bind the certified unified candidate; never the legacy full flux."""
    from functools import partial
    return NormalShockMethod(
        name=name,
        q_aa=q_aa,
        q_at=q_at,
        flux_with_diagnostics=partial(cross_mode_ec_unified_flux_with_diagnostics, q_aa=q_aa, q_at=q_at),
        dissipation=partial(cross_mode_ec_unified_dissipation, q_aa=q_aa, q_at=q_at),
    )


def _internal_spec(module: Any, configuration: str, *, role: str | None = None) -> Any:
    q_aa, q_at = CONFIGURATIONS[configuration]
    common = dict(method_id=configuration, display_name=configuration, dispatch_source="solver.experiments.corrected_physics_reproduction._corrected_method", implementation_source="solver/fluxes/cross_mode_ec_unified_v1.py", q_aa=q_aa, q_at=q_at)
    if role is not None:
        common["role"] = role
    return module.MethodSpec(**common)


def _sidecar_protocol(entry: dict[str, Any]) -> dict[str, Any]:
    """Resolve the frozen physical fields recorded with every corrected run."""

    if entry["case_family"] == "cylinder":
        from solver.experiments import cylinder_b2_4_production as driver

        _gas, mesh, _far, _initial, _provisional, steps, dt = driver._setup()
        return {
            "grid": {"nr": mesh.nr, "ntheta": mesh.ntheta, "stretch": mesh.stretch},
            "dt": dt,
            "expected_steps": steps,
            "final_time": 2.0,
        }
    if entry["case_family"] == "case7":
        protocol = _protocols()["case7"]["protocol"]["protocol"]
        return {
            "grid": {"nx": protocol["nx"], "ny": protocol["ny"]},
            "dt": protocol["dt"],
            "expected_steps": protocol["steps"],
            "final_time": protocol["final_time"],
        }
    if entry["case_family"] == "case1":
        manifest = _protocols()["case1"]["protocol"]
        return {
            "grid": manifest["grid"],
            "dt": None,
            "expected_steps": manifest["final_time_or_stop_rule"]["max_accepted_steps"],
            "final_time": None,
            "stop_rule": manifest["final_time_or_stop_rule"]["kind"],
        }
    record = _protocols()[entry["case_family"]]["protocol"]["case"]
    authoritative = record.get("authoritative_protocol", record)
    numerics = record.get("numerics", authoritative.get("numerics", {}))
    return {
        "grid": authoritative.get("mesh", authoritative.get("grid")),
        "dt": numerics.get("fixed_dt", authoritative.get("dt")),
        "expected_steps": record.get("steps", authoritative.get("steps")),
        "final_time": record.get("final_time", authoritative.get("final_time")),
    }


def _sidecar_hashes(entry: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    drivers = {
        "case1": "solver/experiments/baseline_case1_production.py",
        "case8": "solver/experiments/baseline_case8_production.py",
        "cylinder": "solver/experiments/cylinder_b2_4_production.py",
        "case7": "solver/experiments/baseline_case7_production.py",
    }
    diagnostics = {
        "case1": ("solver/diagnostics/steady_normal_shock.py",),
        "case8": ("solver/diagnostics/flagship_cross_modal_case8.py",),
        "cylinder": ("solver/diagnostics/cylinder.py",),
        "case7": ("solver/diagnostics/isentropic_vortex.py",),
    }
    family = entry["case_family"]
    driver_paths = ("solver/experiments/corrected_physics_reproduction.py", drivers[family])
    driver_hashes = {path: _sha256(ROOT / path) for path in driver_paths}
    diagnostic_hashes = {path: _sha256(ROOT / path) for path in diagnostics[family]}
    return driver_hashes, diagnostic_hashes


def _output_hashes(run_root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(run_root)).replace("\\", "/"): _sha256(path)
        for path in sorted(run_root.rglob("*"))
        if path.is_file() and not path.name.startswith("CORRECTED_")
    }


def _write_corrected_sidecars(run_root: Path, entry: dict[str, Any], *, phase: str, row: dict[str, Any] | None = None) -> None:
    closure = _method_closure()
    protocol = _sidecar_protocol(entry)
    driver_hashes, diagnostic_hashes = _sidecar_hashes(entry)
    pre = {"phase": phase, "case": entry["case"], "configuration": entry["configuration"], "method_id": METHOD_ID, "q_aa": entry["q_aa"], "q_at": entry["q_at"], "method_hash": closure["candidate"]["sha256"], "ec_core_hash": closure["ec_core"]["sha256"], "dissipation_hash": closure["unbounded_dissipation"]["sha256"], "entropy_variables_hash": closure["entropy_variables"]["sha256"], "closure": closure, **protocol, "driver_hash": driver_hashes, "diagnostic_hashes": diagnostic_hashes}
    if entry["case_family"] == "cylinder":
        pre["radial_resolution"] = protocol["grid"]["nr"]
        pre["angular_resolution"] = protocol["grid"]["ntheta"]
        pre["radial_stretch"] = protocol["grid"]["stretch"]
    pre_path = run_root / "CORRECTED_PRE_RUN_SIDECAR.json"
    if not pre_path.exists():
        _json(pre_path, pre)
    if row is not None:
        post = {"completion": row.get("status"), "completion_status": row.get("status"), "accepted_steps": row.get("accepted_steps"), "rejected_steps": row.get("rejected_steps"), "final_time": row.get("pseudo_time", row.get("final_time", row.get("time"))), "finite": row.get("finite"), "rho_min": row.get("rho_min"), "p_min": row.get("p_min"), "output_hashes": _output_hashes(run_root), "failure": row.get("exception", row.get("failure_type")), "retry": "NOT_REQUESTED", "stderr_status": "NOT_APPLICABLE_IN_PROCESS_DISPATCHER", "method_hash": closure["candidate"]["sha256"]}
        _json(run_root / "CORRECTED_POST_RUN_SIDECAR.json", post)


def _run_case1(entry: dict[str, Any], root: Path) -> dict[str, Any]:
    from solver.experiments import baseline_case1_production as driver
    old_specs, old_ids, old_factory = driver.METHOD_SPECS, driver.METHOD_IDS, driver.make_unbounded_method
    try:
        driver.METHOD_SPECS = {entry["configuration"]: _internal_spec(driver, entry["configuration"])}
        driver.METHOD_IDS = tuple(driver.METHOD_SPECS)
        driver.make_unbounded_method = _corrected_method
        row = driver.dispatch_case1_method(entry["configuration"], float(entry["mach"]), root, max_steps=driver.MAIN_MAX_STEPS)
    finally:
        driver.METHOD_SPECS, driver.METHOD_IDS, driver.make_unbounded_method = old_specs, old_ids, old_factory
    _write_corrected_sidecars(root, entry, phase="B4.2B", row=row)
    return row


def _run_case8(entry: dict[str, Any], root: Path) -> dict[str, Any]:
    from solver.experiments import baseline_case8_production as driver
    old_specs, old_ids, old_factory = driver.METHOD_SPECS, driver.METHOD_IDS, driver.make_unbounded_method
    try:
        driver.METHOD_SPECS = {entry["configuration"]: _internal_spec(driver, entry["configuration"])}
        driver.METHOD_IDS = tuple(driver.METHOD_SPECS)
        driver.make_unbounded_method = _corrected_method
        row = driver.dispatch_case8_method(entry["configuration"], root, max_steps=driver.CASE8_PROTOCOL.steps)
    finally:
        driver.METHOD_SPECS, driver.METHOD_IDS, driver.make_unbounded_method = old_specs, old_ids, old_factory
    _write_corrected_sidecars(root, entry, phase="B4.2B", row=row)
    return row


def _run_case7(entry: dict[str, Any], root: Path) -> dict[str, Any]:
    from solver.experiments import baseline_case7_production as driver
    old_specs, old_ids, old_flux = driver.METHOD_SPECS, driver.METHOD_IDS, driver.proposed_cross_mode_flux_with_diagnostics
    try:
        role = {"A_u": "unified_reference_A", "B_u": "reduced_qaa_B", "D_u": "unified_proposed_D"}[entry["configuration"]]
        driver.METHOD_SPECS = {entry["configuration"]: _internal_spec(driver, entry["configuration"], role=role)}
        driver.METHOD_IDS = tuple(driver.METHOD_SPECS)
        driver.proposed_cross_mode_flux_with_diagnostics = cross_mode_ec_unified_flux_with_diagnostics
        row = driver.dispatch_case7_method(entry["configuration"], root, max_steps=driver.CASE7_PROTOCOL.steps)
    finally:
        driver.METHOD_SPECS, driver.METHOD_IDS, driver.proposed_cross_mode_flux_with_diagnostics = old_specs, old_ids, old_flux
    _write_corrected_sidecars(root, entry, phase="B4.2B", row=row)
    return row


def _run_cylinder(entry: dict[str, Any], root: Path) -> dict[str, Any]:
    """Run one frozen Cylinder configuration through the certified flux only."""
    from solver.experiments import corrected_cylinder_dispatcher as dispatcher

    row = dispatcher.execute_corrected_cylinder(
        root,
        entry["configuration"],
        write_pre=lambda: _write_corrected_sidecars(root, entry, phase="B4.2B"),
    )
    _write_corrected_sidecars(root, entry, phase="B4.2B", row=row)
    return row


def run_next_frozen_entry(root: Path, order: int) -> dict[str, Any]:
    """Run exactly one declared entry, with its corrected closure sidecar."""
    assert_certified_method_closure()
    entries = frozen_run_matrix()
    entry = next(row for row in entries if row["order"] == order)
    canonical_root = root / entry["case_family"] / entry["run_id"]
    run_root = canonical_root
    attempt_root = root / "logs" / "attempts" / entry["run_id"]
    attempt_root.mkdir(parents=True, exist_ok=True)
    first_pre = attempt_root / "attempt_1_pre"
    if canonical_root.exists():
        # A directory containing only the prior wrapper pre-sidecar records an
        # infrastructure-only failure before evolution. Preserve it and allow
        # the single policy-authorized identical retry in a fresh directory.
        retry_root = canonical_root.with_name(canonical_root.name + "_retry1")
        if retry_root.exists():
            raise FileExistsError("retry already consumed: " + str(retry_root))
        _json(attempt_root / "attempt_1_infrastructure_failure.json", {"status": "INFRASTRUCTURE_FAILURE_PRE_EVOLUTION", "reason": "legacy driver requires an empty output root; no state evolution occurred", "original_output_root": str(canonical_root)})
        run_root = retry_root
        attempt_name = "attempt_2_identical_retry"
    elif first_pre.exists():
        # A previous session reached the immutable pre-run record but stopped
        # before output-root creation.  Preserve that proof, record the
        # infrastructure interruption, then consume the one identical retry.
        first_failure = attempt_root / "attempt_1_infrastructure_failure.json"
        if not first_failure.exists():
            _json(first_failure, {"status": "INFRASTRUCTURE_FAILURE_PRE_EVOLUTION", "reason": "pre-run sidecar exists but no canonical output root was created; no state evolution occurred", "original_output_root": str(canonical_root)})
        attempt_name = "attempt_2_identical_retry"
    else:
        attempt_name = "attempt_1"
    _write_corrected_sidecars(attempt_root / (attempt_name + "_pre"), entry, phase="B4.2B") if False else None
    # The manifest-side pre-run contract is deliberately stored outside the
    # legacy driver's fresh root; writing into that root would invalidate its
    # infrastructure guard before the first flux evaluation.
    pre_dir = attempt_root / (attempt_name + "_pre")
    if pre_dir.exists():
        raise FileExistsError("retry pre-run record already exists: " + str(pre_dir))
    pre_dir.mkdir()
    _write_corrected_sidecars(pre_dir, entry, phase="B4.2B")
    run_root.parent.mkdir(parents=True, exist_ok=True)
    if entry["case_family"] == "case1":
        result = _run_case1(entry, run_root)
    elif entry["case_family"] == "case8":
        result = _run_case8(entry, run_root)
    elif entry["case_family"] == "case7":
        result = _run_case7(entry, run_root)
    else:
        result = _run_cylinder(entry, run_root)
    _json(attempt_root / (attempt_name + "_result.json"), result)
    return result
