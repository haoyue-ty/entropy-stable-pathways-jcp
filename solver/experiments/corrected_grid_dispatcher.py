"""The sole B4.2C dispatcher for the frozen corrected C/F matrix.

This module deliberately treats ``MASTER_GRID_MANIFEST.json`` and
``RUN_MATRIX.csv`` as data, never as templates.  It does not modify either
file, does not contain an alternative grid or coefficient table, and records
every evolution attempt outside the raw driver output roots.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from solver.experiments.corrected_grid_robustness import assert_b42c_source_closure


ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = "MASTER_GRID_MANIFEST.json"
_MATRIX = "RUN_MATRIX.csv"
_STATUS = "RUN_STATUS.csv"
_GATE = "GRID_ROBUSTNESS_GATE.md"
_INVALID = "INVALID_CORRECTED_GRID_RUN"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale atomic-write temporary: {temporary}")
    temporary.write_text(text, encoding="utf-8", newline="")
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_text(path, json.dumps(_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def _immutable_json(path: Path, value: Mapping[str, Any]) -> Path:
    if path.exists():
        raise FileExistsError(f"immutable provenance already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(path, value)
    return path


def _read_manifest(root: Path) -> dict[str, Any]:
    try:
        value = json.loads((root / _MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{_INVALID}: unreadable frozen manifest") from error
    if value.get("phase") != "B4.2C" or value.get("state") != "FROZEN_PRE_RUN":
        raise ValueError(f"{_INVALID}: not a frozen B4.2C manifest")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    except OSError as error:
        raise ValueError(f"{_INVALID}: unreadable frozen run matrix") from error


def _row_key(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "order": int(row["order"]), "run_id": str(row["run_id"]), "case": str(row["case"]),
        "grid_level": str(row["grid_level"]), "configuration": str(row["configuration"]),
        "method_id": str(row["method_id"]), "q_aa": float(row["q_aa"]), "q_at": float(row["q_at"]),
    }


def _validate_manifest_matrix(manifest: Mapping[str, Any], matrix: list[dict[str, str]]) -> list[dict[str, Any]]:
    planned = list(manifest.get("planned_matrix", []))
    if len(planned) != int(manifest.get("planned_new_run_count", -1)) or len(matrix) != len(planned):
        raise ValueError(f"{_INVALID}: manifest/matrix cardinality mismatch")
    normalized_matrix = [_row_key(row) for row in matrix]
    normalized_manifest = [_row_key(row) for row in planned]
    if normalized_matrix != normalized_manifest:
        raise ValueError(f"{_INVALID}: manifest/matrix row mismatch")
    if any(row["grid_level"] not in {"C", "F"} or "mach10" in row["case"].lower() for row in normalized_matrix):
        raise ValueError(f"{_INVALID}: forbidden non-C/F or Mach10 row")
    return normalized_matrix


def _require_common_case8_band(manifest: Mapping[str, Any]) -> None:
    if manifest.get("common_resolved_high_k", {}).get("case8") != {"minimum_k": 5, "maximum_k": 8}:
        raise ValueError(f"{_INVALID}: Case8 common-resolved high-k band must be 5 <= k <= 8")


def resolve_frozen_entry(root: Path, supplied: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve exactly one C/F row solely from the authoritative pair."""

    root = Path(root)
    manifest = _read_manifest(root)
    _require_common_case8_band(manifest)
    matrix = _validate_manifest_matrix(manifest, _read_csv(root / _MATRIX))
    try:
        requested = _row_key(supplied)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{_INVALID}: malformed requested row") from error
    matches = [row for row in matrix if row["run_id"] == requested["run_id"]]
    if len(matches) != 1 or matches[0] != requested:
        raise ValueError(f"{_INVALID}: requested row is not the frozen matrix row")
    entry = matches[0]
    if entry["method_id"] != manifest.get("candidate_method_id"):
        raise ValueError(f"{_INVALID}: external baseline method is prohibited")
    config = manifest.get("configurations", {}).get(entry["configuration"])
    grid = manifest.get("grid_definitions", {}).get(entry["case"], {}).get(entry["grid_level"])
    protocol = manifest.get("grid_protocols", {}).get(entry["case"], {}).get(entry["grid_level"])
    if not isinstance(config, Mapping) or not isinstance(grid, Mapping) or not isinstance(protocol, Mapping):
        raise ValueError(f"{_INVALID}: frozen configuration, grid, or protocol missing")
    if float(config.get("q_aa", float("nan"))) != entry["q_aa"] or float(config.get("q_at", float("nan"))) != entry["q_at"]:
        raise ValueError(f"{_INVALID}: frozen q parameters do not match configuration")
    if entry["case"] == "case1_mach3":
        required = {"initial_dt", "maximum_accepted_steps", "maximum_physical_time_allowance", "cfl"}
        if not required <= set(protocol):
            raise ValueError(f"{_INVALID}: Case1 physical-time-equivalent cap missing")
        if float(protocol["initial_dt"]) * int(protocol["maximum_accepted_steps"]) > float(protocol["maximum_physical_time_allowance"]) * (1.0 + 1e-13):
            raise ValueError(f"{_INVALID}: Case1 safety cap inconsistent")
    return {**entry, "grid": dict(grid), "protocol": dict(protocol), "method_hash": manifest.get("candidate_method_hash"), "common_resolved_high_k": manifest["common_resolved_high_k"]["case8"]}


def _dispatcher_hashes() -> dict[str, str]:
    paths = (
        "solver/experiments/corrected_grid_dispatcher.py",
        "solver/experiments/corrected_grid_robustness.py",
        "solver/experiments/corrected_physics_reproduction.py",
    )
    return {path: _sha256(ROOT / path) for path in paths}


def _attempt_directory(root: Path, run_id: str) -> Path:
    return root / "logs" / "attempts" / run_id


def _attempt_number(attempt_dir: Path) -> int:
    first = attempt_dir / "attempt_1.json"
    second = attempt_dir / "attempt_2.json"
    if not first.exists():
        return 1
    retry_authorized = (attempt_dir / "attempt_1_infrastructure_failure.json").exists() or (attempt_dir / "attempt_1_dispatcher_preflight_reclassification.json").exists()
    if not retry_authorized:
        raise FileExistsError("prior attempt is not an authorized pre-evolution infrastructure retry")
    if second.exists():
        raise FileExistsError("retry already consumed")
    return 2


def prepare_run_attempt(root: Path, order: int) -> dict[str, Any]:
    """Pass closure, create immutable provenance, and return a non-evolved attempt."""

    manifest = _read_manifest(Path(root))
    rows = _validate_manifest_matrix(manifest, _read_csv(Path(root) / _MATRIX))
    entry = next((row for row in rows if row["order"] == int(order)), None)
    if entry is None:
        raise ValueError(f"{_INVALID}: order is absent from frozen matrix")
    status_by_order = {int(row["order"]): row["status"] for row in _read_csv(Path(root) / _STATUS)}
    incomplete = {"PLANNED", "INFRASTRUCTURE_FAILURE_PRE_EVOLUTION"}
    if any(status_by_order.get(previous) in incomplete for previous in range(1, entry["order"])):
        raise ValueError(f"{_INVALID}: frozen matrix order forbids dispatch before prior conclusion")
    if status_by_order.get(entry["order"]) not in incomplete:
        raise ValueError(f"{_INVALID}: requested ledger row is already concluded")
    contract = resolve_frozen_entry(Path(root), entry)
    closure = assert_b42c_source_closure()  # mandatory immediately before any CFD path
    attempt_dir = _attempt_directory(Path(root), contract["run_id"])
    attempt_dir.mkdir(parents=True, exist_ok=True)
    number = _attempt_number(attempt_dir)
    common = {
        "phase": "B4.2C", "attempt_number": number, "retry_policy": "one_identical_retry_for_pre_evolution_infrastructure_failure_only",
        "source_closure": closure, "dispatcher_hashes": _dispatcher_hashes(), "contract": contract,
    }
    pre = _immutable_json(attempt_dir / f"attempt_{number}_pre_run.json", {"record_kind": "immutable_pre_run_sidecar", **common})
    attempt = _immutable_json(attempt_dir / f"attempt_{number}.json", {"record_kind": "immutable_attempt_sidecar", "state": "STARTED_PRE_EVOLUTION", **common})
    return {"root": Path(root), "contract": contract, "closure": closure, "attempt_number": number, "attempt_dir": attempt_dir, "pre_sidecar": pre, "attempt_sidecar": attempt}


def record_pre_evolution_infrastructure_failure(root: Path, attempt: Mapping[str, Any], reason: str) -> Path:
    """Record the sole retry-eligible interruption; never marks a CFD result."""

    if int(attempt["attempt_number"]) != 1:
        raise ValueError("only first attempt may receive the retry-eligible infrastructure record")
    record = _immutable_json(Path(attempt["attempt_dir"]) / "attempt_1_infrastructure_failure.json", {
        "record_kind": "pre_evolution_infrastructure_failure", "state": "INFRASTRUCTURE_FAILURE_PRE_EVOLUTION",
        "reason": str(reason), "original_attempt_sidecar_sha256": _sha256(Path(attempt["attempt_sidecar"])),
    })
    status_path = Path(root) / _STATUS
    with status_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)
    for row in rows:
        if row["run_id"] == attempt["contract"]["run_id"]:
            if row["status"] != "PLANNED":
                raise ValueError(f"{_INVALID}: only a planned ledger row may become retry-eligible")
            row.update({"status": "INFRASTRUCTURE_FAILURE_PRE_EVOLUTION", "failure": str(reason)})
            _write_ledger_and_gate(Path(root), fields, rows)
            return record
    raise ValueError(f"{_INVALID}: missing retry-eligible ledger row")


def reclassify_pre_evolution_dispatcher_failure(root: Path, run_id: str, reason: str) -> Path:
    """Correct a launcher-only preflight record without erasing its first attempt.

    This narrow recovery is intentionally unavailable once a raw output root,
    accepted step, or non-first attempt exists.  It is the audit-preserving
    path for a defect in the dispatcher itself, not a numerical rescue.
    """

    root = Path(root); attempt_dir = _attempt_directory(root, run_id)
    result_path = attempt_dir / "attempt_1_result.json"
    raw_root = root / "runs" / run_id
    if raw_root.exists() or (attempt_dir / "attempt_2.json").exists() or not result_path.exists():
        raise ValueError(f"{_INVALID}: attempted reclassification is not pre-evolution")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("accepted_steps") != 0 or result.get("completion_state") not in {"FAILED_PROTOCOL", "FAILED_NUMERICAL"}:
        raise ValueError(f"{_INVALID}: attempted reclassification has numerical evolution evidence")
    record = _immutable_json(attempt_dir / "attempt_1_dispatcher_preflight_reclassification.json", {
        "record_kind": "dispatcher_preflight_reclassification", "state": "INFRASTRUCTURE_FAILURE_PRE_EVOLUTION",
        "reason": str(reason), "preserved_result_sidecar_sha256": _sha256(result_path),
    })
    status_path = root / _STATUS
    with status_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle); fields = reader.fieldnames or []; rows = list(reader)
    for row in rows:
        if row["run_id"] == run_id:
            if row["status"] not in {"FAILED_PROTOCOL", "FAILED_NUMERICAL"}:
                raise ValueError(f"{_INVALID}: ledger row is not an eligible preflight failure")
            row.update({"status": "INFRASTRUCTURE_FAILURE_PRE_EVOLUTION", "failure": str(reason), "accepted_steps": "", "final_time": "", "finite": ""})
            _write_ledger_and_gate(root, fields, rows)
            return record
    raise ValueError(f"{_INVALID}: run is absent from ledger")


def _artifact_hashes(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): _sha256(path) for path in sorted(root.rglob("*")) if path.is_file()}


def _result_value(result: Mapping[str, Any], primary: str, *aliases: str) -> Any:
    for key in (primary, *aliases):
        if key in result and result[key] is not None:
            return result[key]
    return None


def _write_ledger_and_gate(root: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    _atomic_text(root / _STATUS, buffer.getvalue())
    retry_pending = {"PLANNED", "INFRASTRUCTURE_FAILURE_PRE_EVOLUTION"}
    concluded = sum(row["status"] not in retry_pending for row in rows)
    state = "PENDING" if concluded < len(rows) else "ALL_EXECUTIONS_CONCLUDED_AUDITS_REQUIRED"
    _atomic_text(root / _GATE, f"# Grid robustness production gate\n\n{state}: {concluded}/{len(rows)} C/F runs concluded. No global scientific classification is permitted before the required post-run audits.\n")


def _update_ledger(root: Path, contract: Mapping[str, Any], result: Mapping[str, Any]) -> None:
    path = root / _STATUS
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)
    found = False
    for row in rows:
        if row["run_id"] == contract["run_id"]:
            if row["status"] not in {"PLANNED", "INFRASTRUCTURE_FAILURE_PRE_EVOLUTION"}:
                raise ValueError(f"{_INVALID}: ledger row already concluded")
            row.update({
                "status": str(result.get("status", "FAILED_PROTOCOL")),
                "accepted_steps": str(result.get("accepted_steps", "")),
                "final_time": str(_result_value(result, "final_time", "pseudo_time", "time") or ""),
                "finite": str(result.get("finite", "")),
                "failure": str(result.get("exception", result.get("failure_type", "")) or ""),
            })
            found = True
            break
    if not found:
        raise ValueError(f"{_INVALID}: ledger has no matching frozen run")
    _write_ledger_and_gate(root, fields, rows)


def finalize_run_attempt(root: Path, attempt: Mapping[str, Any], result: Mapping[str, Any], *, output_root: Path | None = None) -> Path:
    """Persist an immutable terminal result then atomically update the mutable ledger."""

    artifacts = {} if output_root is None or not output_root.exists() else _artifact_hashes(output_root)
    result_path = _immutable_json(Path(attempt["attempt_dir"]) / f"attempt_{attempt['attempt_number']}_result.json", {
        "record_kind": "immutable_result_post_run_sidecar", "completion_state": result.get("status"),
        "accepted_steps": result.get("accepted_steps"), "rejected_steps": _result_value(result, "rejected_steps", "rejected_trials"),
        "final_physical_time": _result_value(result, "final_time", "pseudo_time", "time"), "finite": result.get("finite"),
        "rho_min": result.get("rho_min"), "p_min": result.get("p_min"),
        "failure": result.get("exception", result.get("failure_type")), "artifact_hashes": artifacts,
        "attempt_sidecar_sha256": _sha256(Path(attempt["attempt_sidecar"])), "pre_run_sidecar_sha256": _sha256(Path(attempt["pre_sidecar"])),
        "result": dict(result),
    })
    _update_ledger(Path(root), attempt["contract"], result)
    return result_path


def supplement_terminal_result(root: Path, run_id: str) -> Path:
    """Append missing normalized completion fields without changing a result sidecar."""

    root = Path(root); attempt_dir = _attempt_directory(root, run_id)
    result_paths = sorted(attempt_dir.glob("attempt_*_result.json"))
    if not result_paths:
        raise ValueError(f"{_INVALID}: no immutable terminal result to supplement")
    result_path = result_paths[-1]
    terminal = json.loads(result_path.read_text(encoding="utf-8"))
    raw = terminal.get("result", {})
    if not isinstance(raw, Mapping) or not terminal.get("completion_state"):
        raise ValueError(f"{_INVALID}: malformed terminal result sidecar")
    number = result_path.name.split("_")[1]
    output = root / "runs" / run_id
    supplement = _immutable_json(attempt_dir / f"attempt_{number}_post_run_completion_supplement.json", {
        "record_kind": "immutable_post_run_completion_supplement", "completion_state": terminal["completion_state"],
        "accepted_steps": _result_value(raw, "accepted_steps"), "rejected_steps": _result_value(raw, "rejected_steps", "rejected_trials"),
        "final_physical_time": _result_value(raw, "final_time", "pseudo_time", "time"), "finite": _result_value(raw, "finite"),
        "rho_min": _result_value(raw, "rho_min"), "p_min": _result_value(raw, "p_min"),
        "result_sidecar_sha256": _sha256(result_path), "artifact_hashes": {} if not output.exists() else _artifact_hashes(output),
    })
    status_path = root / _STATUS
    with status_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle); fields = reader.fieldnames or []; rows = list(reader)
    for row in rows:
        if row["run_id"] == run_id:
            if row["status"] != terminal["completion_state"]:
                raise ValueError(f"{_INVALID}: terminal result and ledger status disagree")
            row.update({
                "accepted_steps": str(_result_value(raw, "accepted_steps") or ""),
                "final_time": str(_result_value(raw, "final_time", "pseudo_time", "time") or ""),
                "finite": str(_result_value(raw, "finite") if _result_value(raw, "finite") is not None else ""),
                "failure": str(_result_value(raw, "exception", "failure_type") or ""),
            })
            _write_ledger_and_gate(root, fields, rows)
            return supplement
    raise ValueError(f"{_INVALID}: terminal result is absent from ledger")


def _corrected_case1(contract: Mapping[str, Any], output: Path) -> dict[str, Any]:
    """Use the B4.2B Case1 driver with only manifest-resolved temporary bindings."""

    from solver.experiments import baseline_case1_production as driver
    from solver.experiments.corrected_physics_reproduction import _corrected_method

    protocol, grid = contract["protocol"], contract["grid"]
    saved = {name: getattr(driver, name) for name in ("CASE1_PROTOCOL", "GAMMA", "NX", "NY", "NOMINAL_CFL", "CHECKPOINT_INTERVAL", "COMPARISON_LAG_RECORDS", "PROFILE_STREAK_REQUIRED", "MAIN_MAX_STEPS", "METHOD_SPECS", "METHOD_IDS", "make_unbounded_method")}
    try:
        driver.CASE1_PROTOCOL = replace(driver.CASE1_PROTOCOL, nx=int(grid["nx"]), ny=int(grid["ny"]), nominal_cfl=float(protocol["cfl"]), checkpoint_interval=int(protocol["checkpoint_interval_accepted_steps"]), comparison_lag_checkpoints=int(protocol["comparison_lag_checkpoints"]), profile_streak_required=int(protocol["qualifying_streak"]), max_steps=int(protocol["maximum_accepted_steps"]))
        driver.GAMMA = driver.CASE1_PROTOCOL.gamma; driver.NX = driver.CASE1_PROTOCOL.nx; driver.NY = driver.CASE1_PROTOCOL.ny
        driver.NOMINAL_CFL = driver.CASE1_PROTOCOL.nominal_cfl; driver.CHECKPOINT_INTERVAL = driver.CASE1_PROTOCOL.checkpoint_interval
        driver.COMPARISON_LAG_RECORDS = driver.CASE1_PROTOCOL.comparison_lag_checkpoints; driver.PROFILE_STREAK_REQUIRED = driver.CASE1_PROTOCOL.profile_streak_required; driver.MAIN_MAX_STEPS = driver.CASE1_PROTOCOL.max_steps
        setup = driver.build_initial_case(3.0)
        primitive = driver.conservative_to_primitive(setup.state, setup.gas)
        speed = float(np.max(np.abs(primitive[..., 1]) + driver.sound_speed(setup.state, setup.gas)))
        if not np.isclose(float(protocol["initial_dt"]), float(protocol["cfl"]) * setup.mesh.dx / speed, rtol=1e-13, atol=0.0):
            raise RuntimeError(f"{_INVALID}: Case1 initial dt differs from manifest")
        spec = driver.MethodSpec(contract["configuration"], contract["configuration"], "solver.experiments.corrected_grid_dispatcher", "solver/fluxes/cross_mode_ec_unified_v1.py", q_aa=float(contract["q_aa"]), q_at=float(contract["q_at"]))
        driver.METHOD_SPECS = {contract["configuration"]: spec}; driver.METHOD_IDS = (contract["configuration"],); driver.make_unbounded_method = _corrected_method
        return dict(driver.dispatch_case1_method(contract["configuration"], 3.0, output, max_steps=int(protocol["maximum_accepted_steps"])))
    finally:
        for name, value in saved.items(): setattr(driver, name, value)


def _corrected_case8(contract: Mapping[str, Any], output: Path) -> dict[str, Any]:
    """Run Case8 through the B4.2B driver with manifest-only grid/time bindings."""

    from solver.cases.flagship_cross_modal_case8 import initial_setup
    from solver.experiments import baseline_case8_production as driver
    from solver.experiments.corrected_physics_reproduction import _corrected_method

    protocol, grid = contract["protocol"], contract["grid"]
    saved = {name: getattr(driver, name) for name in ("CASE8_PROTOCOL", "METHOD_SPECS", "METHOD_IDS", "make_unbounded_method", "initial_setup", "_frozen_protocol")}
    try:
        driver.CASE8_PROTOCOL = replace(driver.CASE8_PROTOCOL, nx=int(grid["nx"]), ny=int(grid["ny"]), dt=float(protocol["dt"]), steps=int(protocol["steps"]), final_time=float(protocol["final_time"]), checkpoint_steps=tuple(int(value) for value in protocol["checkpoint_steps"]))
        driver.initial_setup = partial(initial_setup, n=int(grid["nx"]), ny=int(grid["ny"]))
        driver._frozen_protocol = lambda: {"grid": (int(grid["nx"]), int(grid["ny"])), **dict(protocol), "common_resolved_high_k": dict(contract["common_resolved_high_k"])}
        spec = driver.MethodSpec(contract["configuration"], contract["configuration"], "solver.experiments.corrected_grid_dispatcher", "solver/fluxes/cross_mode_ec_unified_v1.py", q_aa=float(contract["q_aa"]), q_at=float(contract["q_at"]))
        driver.METHOD_SPECS = {contract["configuration"]: spec}; driver.METHOD_IDS = (contract["configuration"],); driver.make_unbounded_method = _corrected_method
        return dict(driver.dispatch_case8_method(contract["configuration"], output, max_steps=int(protocol["steps"])))
    finally:
        for name, value in saved.items(): setattr(driver, name, value)


def _corrected_case7(contract: Mapping[str, Any], output: Path) -> dict[str, Any]:
    """Run Case7 through the B4.2B driver with the unified certified flux only."""

    from solver.cases.isentropic_vortex import initial_state
    from solver.experiments import baseline_case7_production as driver
    from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux_with_diagnostics

    protocol, grid = contract["protocol"], contract["grid"]
    saved = {name: getattr(driver, name) for name in ("CASE7_PROTOCOL", "METHOD_SPECS", "METHOD_IDS", "initial_state", "proposed_cross_mode_flux_with_diagnostics", "_frozen_protocol")}
    try:
        driver.CASE7_PROTOCOL = replace(driver.CASE7_PROTOCOL, nx=int(grid["nx"]), ny=int(grid["ny"]), cfl=float(protocol["cfl"]), dt=float(protocol["dt"]), steps=int(protocol["steps"]), final_time=float(protocol["final_time"]), checkpoint_steps=tuple(int(value) for value in protocol["checkpoint_steps"]))
        driver.initial_state = partial(initial_state, n=int(grid["nx"]))
        driver._frozen_protocol = lambda: {"grid": (int(grid["nx"]), int(grid["ny"])), **dict(protocol)}
        spec = driver.MethodSpec(contract["configuration"], contract["configuration"], contract["configuration"], "solver.experiments.corrected_grid_dispatcher", "solver/fluxes/cross_mode_ec_unified_v1.py", q_aa=float(contract["q_aa"]), q_at=float(contract["q_at"]))
        driver.METHOD_SPECS = {contract["configuration"]: spec}; driver.METHOD_IDS = (contract["configuration"],); driver.proposed_cross_mode_flux_with_diagnostics = cross_mode_ec_unified_flux_with_diagnostics
        return dict(driver.dispatch_case7_method(contract["configuration"], output, max_steps=int(protocol["steps"])))
    finally:
        for name, value in saved.items(): setattr(driver, name, value)


def _corrected_cylinder(contract: Mapping[str, Any], output: Path) -> dict[str, Any]:
    """Evolve a single manifest-resolved Cylinder grid without any rescue path."""

    from solver.core.curvilinear_boundary import reflect_slip_state
    from solver.core.curvilinear_fv import curvilinear_rhs
    from solver.core.curvilinear_mesh import OGridMesh
    from solver.core.time_integrator import advance_ssp_rk3_fixed_dt
    from solver.experiments import cylinder_b2_4_production as base
    from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux_with_diagnostics

    protocol, grid = contract["protocol"], contract["grid"]
    gas, _base_mesh, far, _base_initial, _base_raw_dt, _base_steps, _base_dt = base._setup()
    mesh = OGridMesh(nr=int(grid["nr"]), ntheta=int(grid["ntheta"]), stretch=float(grid["stretch"]))
    initial = np.broadcast_to(base.primitive_to_conservative(far, gas), mesh.shape + (4,)).copy()
    output.mkdir(parents=True, exist_ok=False)
    initial_hash = hashlib.sha256(np.ascontiguousarray(initial).tobytes()).hexdigest()
    _immutable_json(output / "PRE_RUN_RESOLVED_RECORD.json", {
        "record_kind": "pre_run_resolved_case", "method_id": contract["method_id"], "configuration": contract["configuration"],
        "grid": dict(grid), "protocol": dict(protocol), "initial_state_sha256": initial_hash,
    })
    flux = lambda left, right, normal, gas_value: cross_mode_ec_unified_flux_with_diagnostics(left, right, normal, gas_value, q_aa=float(contract["q_aa"]), q_at=float(contract["q_at"]))[0]
    state = initial.copy(); previous = 0; metrics: dict[str, Any] = {}; sources: dict[str, Any] = {}; status = "COMPLETED"; error: str | None = None
    try:
        for step in tuple(int(value) for value in protocol["checkpoint_steps"]):
            state, _ = advance_ssp_rk3_fixed_dt(state, (step - previous) * float(protocol["dt"]), float(protocol["dt"]), lambda candidate: curvilinear_rhs(candidate, mesh, reflect_slip_state, far, flux, gas), gas)
            previous = step; metrics, sources = base._metrics(state, mesh, gas)
            np.savez_compressed(output / f"checkpoint_{step:05d}.npz", **sources, time=np.asarray(step * float(protocol["dt"])))
        np.savez_compressed(output / "checkpoint_final.npz", **sources, time=np.asarray(previous * float(protocol["dt"])))
    except Exception as caught:
        status = "FAILED_NUMERICAL"; error = f"{type(caught).__name__}: {caught}"
        np.savez_compressed(output / "last_state.npz", state=state, time=np.asarray(previous * float(protocol["dt"])))
    row = {"method_id": contract["method_id"], "configuration": contract["configuration"], "status": status, "time": previous * float(protocol["dt"]), "accepted_steps": previous, "rejected_steps": 0, "finite": bool(np.all(np.isfinite(state))), "rho_min": float(state[..., 0].min()), "p_min": float(base.pressure(state, gas).min()) if np.all(state[..., 0] > 0.0) else None, "exception": error, **metrics}
    _atomic_json(output / "case_row.json", row)
    return row


def run_next_frozen_entry(root: Path, order: int) -> dict[str, Any]:
    """Run exactly one frozen row; no automatic numerical/protocol retry exists."""

    attempt = prepare_run_attempt(Path(root), int(order))
    contract = attempt["contract"]
    output = Path(root) / "runs" / contract["run_id"]
    try:
        if contract["case"] == "case1_mach3":
            row = _corrected_case1(contract, output)
        elif contract["case"] == "case8":
            row = _corrected_case8(contract, output)
        elif contract["case"] == "cylinder":
            row = _corrected_cylinder(contract, output)
        elif contract["case"] == "case7":
            row = _corrected_case7(contract, output)
        else:
            raise ValueError(f"{_INVALID}: unsupported frozen case")
    except OSError as error:
        if not output.exists():
            record_pre_evolution_infrastructure_failure(Path(root), attempt, f"{type(error).__name__}: {error}")
            raise
        row = {"status": "FAILED_NUMERICAL", "accepted_steps": 0, "rejected_steps": 0, "final_time": 0.0, "finite": False, "rho_min": None, "p_min": None, "exception": f"{type(error).__name__}: {error}"}
    except Exception as error:
        row = {"status": "FAILED_PROTOCOL", "accepted_steps": 0, "rejected_steps": 0, "final_time": 0.0, "finite": False, "rho_min": None, "p_min": None, "exception": f"{type(error).__name__}: {error}"}
    finalize_run_attempt(Path(root), attempt, row, output_root=output)
    return row
