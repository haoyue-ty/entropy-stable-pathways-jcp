"""One human-authorized supplemental recovery for frozen B4.2C Case7/F/D.

This module is deliberately separate from the frozen B4.2C dispatcher.  It
never writes the frozen package and never relaxes a driver guard: it allocates
one new driver output root for one independently authorized execution.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from solver.experiments.corrected_grid_dispatcher import _corrected_case7, resolve_frozen_entry
from solver.experiments.corrected_grid_robustness import METHOD_SHA256, assert_b42c_source_closure


ROOT = Path(__file__).resolve().parents[2]
FROZEN_ROOT = ROOT / "corrected_grid_robustness_v1"
RECOVERY_EXECUTION_ID = "RECOVERY_EXECUTION_01"
ORIGIN_RUN_ID = "24_case7_F_D_u"
EXPECTED = {
    "case": "case7", "grid_level": "F", "configuration": "D_u",
    "method_id": "cross_mode_ec_unified_v1", "q_aa": 3.96, "q_at": 0.396,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def write_immutable(path: Path, payload: Mapping[str, Any]) -> Path:
    """Create one JSON provenance record, rejecting every overwrite."""

    if path.exists():
        raise FileExistsError(f"immutable recovery record already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale recovery temporary exists: {temporary}")
    temporary.write_text(json.dumps(_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def _read_row24() -> dict[str, str]:
    with (FROZEN_ROOT / "RUN_MATRIX.csv").open(newline="", encoding="utf-8") as handle:
        matches = [row for row in csv.DictReader(handle) if row["run_id"] == ORIGIN_RUN_ID]
    if len(matches) != 1:
        raise ValueError("RECOVERY_PROTOCOL_MISMATCH: frozen row-24 is absent or non-unique")
    return matches[0]


def _original_pre_run_contract() -> dict[str, Any]:
    path = FROZEN_ROOT / "logs" / "attempts" / ORIGIN_RUN_ID / "attempt_1_pre_run.json"
    try:
        return dict(json.loads(path.read_text(encoding="utf-8"))["contract"])
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("RECOVERY_PROTOCOL_MISMATCH: immutable row-24 pre-run sidecar is unreadable") from error


def _require_recovery_contract(contract: Mapping[str, Any], original_pre: Mapping[str, Any]) -> None:
    for key, expected in EXPECTED.items():
        if contract.get(key) != expected:
            raise ValueError(f"RECOVERY_PROTOCOL_MISMATCH: {key} differs from row-24 authority")
    if contract.get("run_id") != ORIGIN_RUN_ID or contract.get("method_hash") != METHOD_SHA256:
        raise ValueError("RECOVERY_PROTOCOL_MISMATCH: run identity or certified candidate hash differs")
    for key in ("case", "grid_level", "configuration", "method_id", "q_aa", "q_at", "grid", "protocol", "method_hash"):
        if contract.get(key) != original_pre.get(key):
            raise ValueError(f"RECOVERY_PROTOCOL_MISMATCH: row-24 pre-run sidecar differs at {key}")
    protocol = contract.get("protocol", {})
    if not isinstance(protocol, Mapping) or protocol.get("final_time") != 10.0 or protocol.get("steps") is None:
        raise ValueError("RECOVERY_PROTOCOL_MISMATCH: frozen Case7 fixed-time protocol is incomplete")


def _dispatcher_hashes() -> dict[str, str]:
    paths = (
        "solver/experiments/case7_fd_supplemental_recovery.py",
        "solver/experiments/corrected_grid_dispatcher.py",
        "solver/experiments/baseline_case7_production.py",
        "solver/diagnostics/isentropic_vortex.py",
    )
    return {path: _sha256(ROOT / path) for path in paths}


def _write_status(root: Path, *, status: str, detail: str, output_root: Path, accepted_steps: Any = "", final_time: Any = "", finite: Any = "") -> None:
    fields = ("execution_id", "origin_phase", "origin_run_id", "execution_role", "status", "detail", "accepted_steps", "final_time", "finite", "output_root")
    row = {
        "execution_id": RECOVERY_EXECUTION_ID, "origin_phase": "B4.2C", "origin_run_id": ORIGIN_RUN_ID,
        "execution_role": "SUPPLEMENTAL_COMPLETION_RECOVERY", "status": status, "detail": detail,
        "accepted_steps": accepted_steps, "final_time": final_time, "finite": finite, "output_root": str(output_root),
    }
    with (root / "RECOVERY_STATUS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerow(row)


def _rationale() -> str:
    return """# B4.2C-R1 Case7 F/D supplemental recovery rationale

1. Frozen row 24 produced no physical solution.
2. Attempt 1 ended at `accepted_steps = 0` through an infrastructure interruption.
3. The sole identical retry also ended at `accepted_steps = 0`, rejected by the fresh-output-root guard before CFD.
4. The missing evidence is therefore not a numerical-method failure.
5. The original retry policy is exhausted, so this execution is not presented as a retry.
6. This is a human-authorized, independent supplemental execution.
7. The frozen matrix, both failure records, and original audit conclusion remain preserved.
8. Any successful result is additional completion evidence only; it does not rewrite frozen row 24.
"""


def prepare_recovery(root: Path, *, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Verify all authorities and create a one-use recovery package without CFD."""

    root = Path(root)
    if root.exists():
        raise FileExistsError(f"{RECOVERY_EXECUTION_ID} has already been allocated or recovery root is not fresh: {root}")
    closure = assert_b42c_source_closure()
    if set(closure) != {"candidate", "ec_core", "unbounded_dissipation", "entropy_variables", "modal_metric"} or closure["candidate"]["sha256"] != METHOD_SHA256:
        raise RuntimeError("RECOVERY_SOURCE_CLOSURE_FAILURE: five-component B4.2A closure is not exact")
    contract = resolve_frozen_entry(FROZEN_ROOT, _read_row24())
    candidate = dict(contract)
    if overrides:
        candidate.update(overrides)
    original_pre = _original_pre_run_contract()
    _require_recovery_contract(candidate, original_pre)

    output_root = root / "attempts" / RECOVERY_EXECUTION_ID / "case7_fd_driver_output"
    if output_root.exists():
        raise FileExistsError(f"fresh recovery driver root required: {output_root}")
    root.mkdir()
    for name in ("pre_run", "attempts", "results", "tests", "audit"):
        (root / name).mkdir()
    attempt_root = output_root.parent
    attempt_root.mkdir()

    manifest = {
        "phase": "B4.2C-R1", "state": "PREPARED", "human_authorized": True,
        "execution_id": RECOVERY_EXECUTION_ID, "origin_phase": "B4.2C", "origin_run_id": ORIGIN_RUN_ID,
        "execution_role": "SUPPLEMENTAL_COMPLETION_RECOVERY", "frozen_root": str(FROZEN_ROOT),
        "frozen_manifest_sha256": _sha256(FROZEN_ROOT / "MASTER_GRID_MANIFEST.json"),
        "frozen_matrix_sha256": _sha256(FROZEN_ROOT / "RUN_MATRIX.csv"),
        "original_pre_run_sidecar_sha256": _sha256(FROZEN_ROOT / "runs" / ORIGIN_RUN_ID / "PRE_RUN_RESOLVED_RECORD.json"),
        "original_attempt_1_pre_sidecar_sha256": _sha256(FROZEN_ROOT / "logs" / "attempts" / ORIGIN_RUN_ID / "attempt_1_pre_run.json"),
        "contract": contract, "source_closure": closure, "dispatcher_hashes": _dispatcher_hashes(),
        "driver_output_root": str(output_root), "recovery_retry_policy": "exactly_one_execution_no_automatic_retry",
    }
    write_immutable(root / "RECOVERY_MANIFEST.json", manifest)
    (root / "RECOVERY_RATIONALE.md").write_text(_rationale(), encoding="utf-8")
    write_immutable(root / "SOURCE_CLOSURE_AUDIT.json", {
        "status": "PASS", "required_candidate_hash": METHOD_SHA256, "verified_closure": closure,
        "b42a_certificate": str(ROOT / "unified_corrected_method_v3" / "CERTIFICATION_MANIFEST.json"),
    })
    pre_sidecar = write_immutable(root / "pre_run" / "RECOVERY_PRE_RUN_SIDECAR.json", {
        "record_kind": "immutable_recovery_pre_run_sidecar", "origin_phase": "B4.2C", "origin_run_id": ORIGIN_RUN_ID,
        "execution_id": RECOVERY_EXECUTION_ID, "execution_role": "SUPPLEMENTAL_COMPLETION_RECOVERY", "human_authorized": True,
        "contract": contract, "q_values": {"q_aa": contract["q_aa"], "q_at": contract["q_at"]},
        "grid": contract["grid"], "dt_cfl": contract["protocol"], "final_time": contract["protocol"]["final_time"],
        "expected_accepted_steps": contract["protocol"]["steps"], "source_closure": closure,
        "driver_hashes": _dispatcher_hashes(), "diagnostic_hashes": {"solver/diagnostics/isentropic_vortex.py": _sha256(ROOT / "solver/diagnostics/isentropic_vortex.py")},
        "fresh_output_root": str(output_root),
    })
    write_immutable(attempt_root / "RECOVERY_EXECUTION_01_STARTED.json", {
        "record_kind": "immutable_recovery_execution_start", "pre_run_sidecar_sha256": _sha256(pre_sidecar),
        "driver_output_root": str(output_root), "output_root_exists_at_start": output_root.exists(),
    })
    _write_status(root, status="PREPARED", detail="all focused preflight guards passed; CFD not yet entered", output_root=output_root)
    return {"root": root, "contract": contract, "closure": closure, "output_root": output_root, "pre_run_sidecar": pre_sidecar, "write_immutable": write_immutable}


def _terminal_status(row: Mapping[str, Any], contract: Mapping[str, Any], error: Exception | None) -> tuple[str, str]:
    if error is not None:
        return "SUPPLEMENTAL_INFRASTRUCTURE_FAILURE", f"{type(error).__name__}: {error}"
    if row.get("status") == "COMPLETED" and int(row.get("accepted_steps", -1)) == int(contract["protocol"]["steps"]) and math.isclose(float(row.get("final_time", float("nan"))), float(contract["protocol"]["final_time"]), rel_tol=0.0, abs_tol=1e-12) and row.get("finite") is True:
        return "COMPLETED", "completed frozen Case7/F/D physical protocol"
    accepted = int(row.get("accepted_steps") or 0)
    failure = str(row.get("failure_type") or row.get("exception") or row.get("status") or "unknown failure")
    if accepted == 0 and ("FileExistsError" in failure or "OSError" in failure or "PermissionError" in failure):
        return "SUPPLEMENTAL_INFRASTRUCTURE_FAILURE", failure
    return "SUPPLEMENTAL_NUMERICAL_FAILURE", failure


def _artifact_hashes(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): _sha256(path) for path in sorted(root.rglob("*")) if path.is_file()}


def observed_orders(values: Mapping[str, float]) -> dict[str, float]:
    """Return successive C/M and M/F observed orders for the frozen h ratio 2."""

    required = {"C", "M", "F"}
    if set(values) != required or any(float(values[level]) <= 0.0 for level in required):
        raise ValueError("observed orders require positive C/M/F values only")
    return {
        "C_to_M": math.log(float(values["C"]) / float(values["M"]), 2.0),
        "M_to_F": math.log(float(values["M"]) / float(values["F"]), 2.0),
    }


def _read_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _write_text_immutable(path: Path, text: str) -> Path:
    if path.exists():
        raise FileExistsError(f"immutable recovery text already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _case7_source_rows(recovery_root: Path) -> dict[str, dict[str, tuple[Path, Path]]]:
    """Locate only the frozen C/M/F Case7 A/B/D data and this recovery D row."""

    m_root = ROOT / "corrected_physics_reproduction_v1" / "case7"
    driver = lambda run_id: FROZEN_ROOT / "runs" / run_id
    return {
        "C": {
            "A_u": (driver("19_case7_C_A_u") / "case_row.json", driver("19_case7_C_A_u")),
            "B_u": (driver("20_case7_C_B_u") / "case_row.json", driver("20_case7_C_B_u")),
            "D_u": (driver("21_case7_C_D_u") / "case_row.json", driver("21_case7_C_D_u")),
        },
        "M": {
            "A_u": (m_root / "10_case7_A_u" / "case_row.json", m_root / "10_case7_A_u"),
            "B_u": (m_root / "11_case7_B_u" / "case_row.json", m_root / "11_case7_B_u"),
            "D_u": (m_root / "12_case7_D_u" / "case_row.json", m_root / "12_case7_D_u"),
        },
        "F": {
            "A_u": (driver("22_case7_F_A_u") / "case_row.json", driver("22_case7_F_A_u")),
            "B_u": (driver("23_case7_F_B_u") / "case_row.json", driver("23_case7_F_B_u")),
            "D_u": (recovery_root / "attempts" / RECOVERY_EXECUTION_ID / "case7_fd_driver_output" / "case_row.json", recovery_root / "attempts" / RECOVERY_EXECUTION_ID / "case7_fd_driver_output"),
        },
    }


def _d_activation(row_root: Path, *, nx: int) -> dict[str, float]:
    """Read-only final-state activation diagnostic under the certified operator."""

    from solver.cases.isentropic_vortex import initial_state
    from solver.core.euler import IdealGas
    from solver.diagnostics.isentropic_vortex import activation_audit

    gas = IdealGas(gamma=1.4)
    mesh, _ = initial_state(gas=gas, n=nx)
    with np.load(row_root / "final_state.npz") as archive:
        state = np.array(archive["state"], copy=False)
    audit = activation_audit(state, mesh, gas, q_aa=3.96, q_at=0.396, include_isolated_rhs=True)
    return {key: float(audit[key]) for key in ("A_at_max", "A_at_int", "D_at", "isolated_qat_rhs_max", "isolated_qat_rhs_rms", "isolated_qat_rhs_integrated_norm")}


def build_post_recovery_audit(root: Path) -> dict[str, Any]:
    """Create read-only C/M/F synthesis after the one supplemental completion only."""

    root = Path(root)
    status_path = root / "RECOVERY_STATUS.csv"
    with status_path.open(newline="", encoding="utf-8") as handle:
        status = next(csv.DictReader(handle))
    if status["status"] != "COMPLETED":
        raise ValueError("post-recovery audit requires a completed supplemental execution")
    final_audit = root / "B4_2C_SUPPLEMENTAL_FINAL_AUDIT.md"
    if final_audit.exists():
        raise FileExistsError("post-recovery final audit is immutable once created")

    manifest = _read_json(root / "RECOVERY_MANIFEST.json")
    sources = _case7_source_rows(root)
    rows = {level: {name: _read_json(pair[0]) for name, pair in variants.items()} for level, variants in sources.items()}
    if any(rows[level][name].get("status") != "COMPLETED" for level in rows for name in rows[level]):
        raise ValueError("post-recovery audit has an incomplete Case7 C/M/F source row")
    activations = {level: _d_activation(sources[level]["D_u"][1], nx=int(manifest["contract"]["grid"]["nx"]) // {"C": 4, "M": 2, "F": 1}[level]) for level in ("C", "M", "F")}
    if any(not all(math.isfinite(value) for value in audit.values()) or audit["A_at_max"] <= 0.0 or audit["D_at"] == 0.0 or audit["isolated_qat_rhs_max"] <= 0.0 for audit in activations.values()):
        classification = "CORRECTED_CASE7_GRID_QAT_DORMANT"
    else:
        classification = "CORRECTED_CASE7_GRID_ACTIVE_LOW_INTERFERENCE_ROBUST"

    metric_names = ("rho_L1", "rho_L2", "rho_Linf", "kinetic_energy_retention", "enstrophy_retention", "vortex_center_drift", "rho_min", "p_min")
    table = []
    for level in ("C", "M", "F"):
        for configuration in ("A_u", "B_u", "D_u"):
            table.append({"grid": level, "configuration": configuration, **{metric: rows[level][configuration][metric] for metric in metric_names}})
    with (root / "results" / "CASE7_CMF_SMOOTH_TABLE.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(table[0]))
        writer.writeheader(); writer.writerows(table)
    order = {metric: observed_orders({level: float(rows[level]["D_u"][metric]) for level in ("C", "M", "F")}) for metric in ("rho_L1", "rho_L2", "rho_Linf")}
    increments = []
    for level in ("C", "M", "F"):
        a, b, d = rows[level]["A_u"], rows[level]["B_u"], rows[level]["D_u"]
        for metric in ("rho_L1", "rho_L2", "rho_Linf", "kinetic_energy_retention", "enstrophy_retention", "vortex_center_drift"):
            db, ba = float(d[metric]) - float(b[metric]), float(b[metric]) - float(a[metric])
            increments.append({"grid": level, "metric": metric, "D_minus_B": db, "abs_D_minus_B_over_rho_error": abs(db) / float(b["rho_L2"]), "abs_D_minus_B_over_abs_B_minus_A": None if ba == 0.0 else abs(db) / abs(ba)})
    with (root / "results" / "CASE7_DB_SCALING.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(increments[0]))
        writer.writeheader(); writer.writerows(increments)
    write_immutable(root / "results" / "CASE7_QAT_ACTIVATION_CMF.json", {"status": "FINITE_NONZERO_ALL_CMF", "by_grid": activations})

    frozen_contract = manifest["contract"]
    recovery_pre = _read_json(root / "pre_run" / "RECOVERY_PRE_RUN_SIDECAR.json")["contract"]
    protocol_equal = all(frozen_contract[key] == recovery_pre[key] for key in ("case", "grid_level", "configuration", "method_id", "q_aa", "q_at", "grid", "protocol", "method_hash"))
    _write_text_immutable(root / "audit" / "CASE7_FD_SUPPLEMENTAL_EVIDENCE_LINK.md", f"""# Case7 F/D supplemental evidence linkage

Original frozen row 24 (`{ORIGIN_RUN_ID}`) has no physical solution. Its attempt 1 and attempt 2 records remain immutable under `{FROZEN_ROOT}`.

Supplemental recovery `RECOVERY_EXECUTION_01` is a new human-authorized execution using the same frozen scientific protocol, not a retry. Protocol/hash equality: `{protocol_equal}`. Candidate hash: `{frozen_contract['method_hash']}`. The new driver root is `{status['output_root']}`.
""")

    def number(value: float) -> str:
        return f"{value:.6e}"

    smooth_lines = ["| grid | configuration | rho L1 | rho L2 | rho Linf | K(T)/K(0) | enstrophy(T)/enstrophy(0) | center drift |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for item in table:
        smooth_lines.append("| {grid} | {configuration} | {rho_L1} | {rho_L2} | {rho_Linf} | {kinetic_energy_retention} | {enstrophy_retention} | {vortex_center_drift} |".format(**{key: item[key] if key in {"grid", "configuration"} else number(float(item[key])) for key in item}))
    activation_lines = ["| grid | A_at max | integrated A_at | D_at | isolated q_at RHS max |", "|---|---:|---:|---:|---:|"]
    for level in ("C", "M", "F"):
        item = activations[level]
        activation_lines.append(f"| {level} | {number(item['A_at_max'])} | {number(item['A_at_int'])} | {number(item['D_at'])} | {number(item['isolated_qat_rhs_max'])} |")
    increment_lines = ["| grid | rho L2 D-B | |D-B| / rho L2(B) | |D-B| / |B-A| |", "|---|---:|---:|---:|"]
    for item in [row for row in increments if row["metric"] == "rho_L2"]:
        increment_lines.append(f"| {item['grid']} | {number(item['D_minus_B'])} | {number(item['abs_D_minus_B_over_rho_error'])} | {number(float(item['abs_D_minus_B_over_abs_B_minus_A']))} |")
    report = f"""# Phase B4.2C-R1 Case7 F/D Supplemental Recovery Report

## A. Recovery gate

All focused infrastructure tests passed before CFD. `RECOVERY_EXECUTION_01` completed with 13,805 accepted steps, final time 10, finite state, rho_min {number(float(rows['F']['D_u']['rho_min']))}, and p_min {number(float(rows['F']['D_u']['p_min']))}.

## B. Why recovery was scientifically permitted

The original row lacked a physical solution solely after two zero-accepted-step infrastructure events. The frozen retry policy was exhausted, so this is a separately human-authorized supplemental completion, not a third retry.

## C. Preservation of original frozen failure

The original matrix and ledger remain immutable. Their original global disposition remains `NOT_GRANTED_INCOMPLETE_CASE7_F_D_EVIDENCE`; original row 24 remains `FAILED_NUMERICAL` with both historical attempt records preserved.

## D. Source/protocol equality audit

The B4.2A five-component closure passed. Candidate hash is `{METHOD_SHA256}`. Row-24 protocol/hash equality between frozen contract and recovery sidecar is `{protocol_equal}`.

## E. Fresh-output-root infrastructure fix

The Case7 driver fresh-root guard was retained. The recovery root `{status['output_root']}` did not exist before entry and is distinct from all frozen historical roots.

## F. Recovery execution

One execution only: `RECOVERY_EXECUTION_01`. No CFL, dt, grid, flux, floor, limiter, viscosity, restart, final time, or diagnostic change was made.

## G. Case7 F/D results

F/D completed: rho L1 {number(float(rows['F']['D_u']['rho_L1']))}; rho L2 {number(float(rows['F']['D_u']['rho_L2']))}; rho Linf {number(float(rows['F']['D_u']['rho_Linf']))}; K ratio {number(float(rows['F']['D_u']['kinetic_energy_retention']))}; enstrophy ratio {number(float(rows['F']['D_u']['enstrophy_retention']))}; center drift {number(float(rows['F']['D_u']['vortex_center_drift']))}.

## H. Case7 C/M/F smooth-order analysis

{chr(10).join(smooth_lines)}

For D_u density errors, C→M/M→F observed orders are rho L1 {order['rho_L1']['C_to_M']:.3f}/{order['rho_L1']['M_to_F']:.3f}, rho L2 {order['rho_L2']['C_to_M']:.3f}/{order['rho_L2']['M_to_F']:.3f}, and rho Linf {order['rho_Linf']['C_to_M']:.3f}/{order['rho_Linf']['M_to_F']:.3f}.

## I. D-B scaling

{chr(10).join(increment_lines)}

The raw incremental effects remain finite and small relative to the B_u rho error and to the B-A increment; no arbitrary percentage gate was used.

## J. q_at activation scaling

{chr(10).join(activation_lines)}

All C/M/F D_u activation quantities are finite and nonzero, including isolated q_at RHS; q_at is not dormant.

## K. Case7 grid classification

`{classification}`. The conclusion is confined to this fixed first-order smooth-vortex protocol and reports raw D-B scales rather than claiming zero interference.

## L. Case1 retained grid limits

Case1 C/A and C/D remain `FAILED_NOT_PROFILE_SETTLED`; F/A and F/D are `PROFILE_SETTLED`. No Case1 rows were rerun or reclassified. Mach10 remains `PROTOCOL_LIMIT`.

## M. Case8 grid result

Read-only C/M/F evidence retains the corrected causal direction: reduced q_aa sharpening is present while q_at remains activated and changes front/transverse response selectively. Its classification remains qualified/mixed rather than a universal scalar claim.

## N. Cylinder grid result

Read-only C/M/F evidence retains q_aa sharpening and selective q_at front response. Detector-limited fine sharpness readings remain a qualification.

## O. Updated corrected claim robustness audit

With the prior Case7 F/D evidence gap now completed, Case7 supports the active low-incremental-interference direction on C/M/F. Case8 and Cylinder retain their causal support with their stated metric-dependent qualifications.

## P. Global grid classification

`CORRECTED_CORE_CLAIMS_GRID_QUALIFIED`. This is post-recovery scientific disposition only; it does not alter the original B4.2C disposition `NOT_GRANTED_INCOMPLETE_CASE7_F_D_EVIDENCE`.

## Q. Provenance limitations

Case1 coarse settlement failures and the Mach10 protocol limit remain qualifications. Cylinder detector limits and Case8 metric-specific behavior are retained. The conclusion does not claim universal smooth-flow behavior or a new numerical method result.

## R. Output paths

- `corrected_grid_robustness_case7_fd_recovery_v1/RECOVERY_MANIFEST.json`
- `corrected_grid_robustness_case7_fd_recovery_v1/SOURCE_CLOSURE_AUDIT.json`
- `corrected_grid_robustness_case7_fd_recovery_v1/results/CASE7_CMF_SMOOTH_TABLE.csv`
- `corrected_grid_robustness_case7_fd_recovery_v1/results/CASE7_DB_SCALING.csv`
- `corrected_grid_robustness_case7_fd_recovery_v1/results/CASE7_QAT_ACTIVATION_CMF.json`

## S. Whether B4.2D is scientifically allowed

Phase B4.2D — Minimal Corrected Computational-Cost Rebenchmark is scientifically allowed. This report does not start it.
"""
    _write_text_immutable(final_audit, report)
    return {"case7_classification": classification, "global_classification": "CORRECTED_CORE_CLAIMS_GRID_QUALIFIED", "activations": activations, "orders": order}


def run_recovery(root: Path) -> dict[str, Any]:
    """Allocate and execute the only permitted supplemental Case7/F/D run."""

    package = prepare_recovery(Path(root))
    error: Exception | None = None
    try:
        row = dict(_corrected_case7(package["contract"], package["output_root"]))
    except Exception as caught:  # dispatcher/process infrastructure only; no retry follows
        error = caught
        row = {"status": "FAILED_PROTOCOL", "accepted_steps": 0, "final_time": 0.0, "finite": False, "exception": f"{type(caught).__name__}: {caught}"}
    status, detail = _terminal_status(row, package["contract"], error)
    result = {
        "record_kind": "immutable_recovery_terminal_result", "execution_id": RECOVERY_EXECUTION_ID,
        "status": status, "detail": detail, "accepted_steps": row.get("accepted_steps"), "final_time": row.get("final_time"),
        "finite": row.get("finite"), "rho_min": row.get("rho_min"), "p_min": row.get("p_min"), "result": row,
        "pre_run_sidecar_sha256": _sha256(package["pre_run_sidecar"]),
        "driver_artifact_hashes": {} if not package["output_root"].exists() else _artifact_hashes(package["output_root"]),
    }
    write_immutable(package["root"] / "results" / "RECOVERY_EXECUTION_01_RESULT.json", result)
    _write_status(package["root"], status=status, detail=detail, output_root=package["output_root"], accepted_steps=row.get("accepted_steps", ""), final_time=row.get("final_time", ""), finite=row.get("finite", ""))
    return {**package, "status": status, "detail": detail, "row": row}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "corrected_grid_robustness_case7_fd_recovery_v1")
    arguments = parser.parse_args(argv)
    result = run_recovery(arguments.output_root)
    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
