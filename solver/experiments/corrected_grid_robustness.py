"""Manifest-first Phase B4.2C corrected C/F grid-robustness contract.

This module deliberately has no import-time CFD side effect.  It freezes the
only authorized C/F matrix before an evolution driver may be added or called.
M-grid evidence remains in ``corrected_physics_reproduction_v1`` and Mach10 is
excluded by construction.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
METHOD_ID = "cross_mode_ec_unified_v1"
METHOD_SHA256 = "98776078f19fa4b31826e88e8851222f217210c3c2ae341d68aeb60aad3a27e0"
CONFIGURATIONS = {
    "A_u": {"q_aa": 13.2, "q_at": 0.0},
    "B_u": {"q_aa": 3.96, "q_at": 0.0},
    "C_u": {"q_aa": 13.2, "q_at": 0.396},
    "D_u": {"q_aa": 3.96, "q_at": 0.396},
}
CASE_CONFIGURATIONS = {
    "case1_mach3": ("A_u", "D_u"),
    "case8": ("A_u", "B_u", "C_u", "D_u"),
    "cylinder": ("A_u", "B_u", "D_u"),
    "case7": ("A_u", "B_u", "D_u"),
}
GRID_DEFINITIONS = {
    "case1_mach3": {
        "C": {"nx": 100, "ny": 1}, "M": {"nx": 200, "ny": 1}, "F": {"nx": 400, "ny": 1},
    },
    "case8": {
        "C": {"nx": 64, "ny": 16}, "M": {"nx": 128, "ny": 32}, "F": {"nx": 256, "ny": 64},
    },
    "cylinder": {
        "C": {"nr": 16, "ntheta": 64, "stretch": 3.0},
        "M": {"nr": 32, "ntheta": 128, "stretch": 3.0},
        "F": {"nr": 64, "ntheta": 256, "stretch": 3.0},
    },
    "case7": {
        "C": {"nx": 64, "ny": 64}, "M": {"nx": 128, "ny": 128}, "F": {"nx": 256, "ny": 256},
    },
}
COMMON_RESOLVED_HIGH_K = {"case8": {"minimum_k": 5, "maximum_k": 8}}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    names = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def grid_definitions() -> dict[str, dict[str, dict[str, float | int]]]:
    """Return a fresh copy of the pre-frozen C/M/F topology declarations."""

    return json.loads(json.dumps(GRID_DEFINITIONS))


def _method_closure() -> dict[str, dict[str, str]]:
    files = {
        "candidate": "solver/fluxes/cross_mode_ec_unified_v1.py",
        "ec_core": "solver/fluxes/chandrashekar_es.py",
        "unbounded_dissipation": "solver/fluxes/unbounded_cross_mode.py",
        "entropy_variables": "solver/core/entropy.py",
        "modal_metric": "solver/fluxes/sos_v4.py",
    }
    return {name: {"path": path, "sha256": _sha256(ROOT / path)} for name, path in files.items()}


def assert_b42c_source_closure() -> dict[str, dict[str, str]]:
    """Fail before CFD unless all B4.2A certified source components match."""

    certificate_path = ROOT / "unified_corrected_method_v3" / "CERTIFICATION_MANIFEST.json"
    certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
    if certificate.get("classification") != "UNIFIED_EC_CROSS_MODE_PREPHYSICS_CERTIFIED":
        raise RuntimeError("INVALID_CORRECTED_GRID_RUN: B4.2A certificate is not certified")
    if certificate.get("candidate_method_id") != METHOD_ID:
        raise RuntimeError("INVALID_CORRECTED_GRID_RUN: method identifier mismatch")
    closure = _method_closure()
    expected = {
        "candidate": certificate["candidate"]["sha256"],
        "ec_core": certificate["central_core"]["sha256"],
        "unbounded_dissipation": certificate["unbounded_dissipation"]["sha256"],
        "entropy_variables": certificate["entropy_variables_sha256"],
        "modal_metric": certificate["modal_basis_metric_sha256"],
    }
    mismatches = [name for name, value in expected.items() if closure[name]["sha256"] != value]
    if closure["candidate"]["sha256"] != METHOD_SHA256:
        mismatches.append("candidate_required_phase_hash")
    if mismatches:
        raise RuntimeError("INVALID_CORRECTED_GRID_RUN: B4.2A source-closure mismatch for " + ", ".join(mismatches))
    return closure


def _cartesian_h(grid: dict[str, int]) -> float:
    return 1.0 / int(grid["nx"])


def _cylinder_h(grid: dict[str, float | int]) -> dict[str, float]:
    from solver.core.curvilinear_mesh import OGridMesh

    mesh = OGridMesh(nr=int(grid["nr"]), ntheta=int(grid["ntheta"]), stretch=float(grid["stretch"]))
    radii = np.linalg.norm(mesh.vertices[:, 0, :], axis=1)
    radial = np.diff(radii)
    angular_inner = 2.0 * np.pi * mesh.r_inner / mesh.ntheta
    return {
        "radial_min": float(radial.min()), "radial_max": float(radial.max()),
        "angular_inner_arc": float(angular_inner), "nominal_radial": float((mesh.r_outer - mesh.r_inner) / mesh.nr),
    }


def _fixed_time_protocol_case8(level: str) -> dict[str, Any]:
    from solver.cases.flagship_cross_modal_case8 import locked_protocol

    grid = GRID_DEFINITIONS["case8"][level]
    record = locked_protocol(n=int(grid["nx"]), ny=int(grid["ny"]))
    return {
        "cfl_rule": "frozen Case8 initial acoustic+directional wave-rate rule",
        "cfl": float(record["cfl"]), "initial_wave_rate": float(record["initial_wave_rate"]),
        "raw_dt": float(record["raw_dt"]), "dt": float(record["dt"]), "steps": int(record["steps"]),
        "final_time": float(record["final_time"]), "checkpoint_steps": list(record["checkpoint_steps"]),
    }


def _fixed_time_protocol_case7(level: str) -> dict[str, Any]:
    from solver.cases.isentropic_vortex import locked_protocol

    grid = GRID_DEFINITIONS["case7"][level]
    record = locked_protocol(n=int(grid["nx"]))
    return {
        "cfl_rule": "frozen Case7 initial directional acoustic wave-rate rule",
        "cfl": float(record["cfl"]), "initial_wave_rate": float(record["initial_maximum_wave_rate"]),
        "raw_dt": float(record["raw_computed_timestep"]), "dt": float(record["dt"]), "steps": int(record["steps"]),
        "final_time": float(record["requested_final_time"]), "checkpoint_steps": list(record["checkpoint_steps"]),
    }


def _fixed_time_protocol_cylinder(level: str) -> dict[str, Any]:
    from solver.core.curvilinear_fv import curvilinear_initial_timestep
    from solver.core.euler import IdealGas, primitive_to_conservative
    from solver.core.curvilinear_mesh import OGridMesh

    grid = GRID_DEFINITIONS["cylinder"][level]
    gas = IdealGas()
    mesh = OGridMesh(nr=int(grid["nr"]), ntheta=int(grid["ntheta"]), stretch=float(grid["stretch"]))
    far = np.array([1.0, 3.0 * np.sqrt(gas.gamma), 0.0, 1.0])
    initial = np.broadcast_to(primitive_to_conservative(far, gas), mesh.shape + (4,)).copy()
    raw_dt = curvilinear_initial_timestep(initial, mesh, gas, cfl=0.1)
    steps = int(np.ceil(2.0 / raw_dt))
    return {
        "cfl_rule": "frozen Cylinder curvilinear initial local-cell-scale wave-rate rule",
        "cfl": 0.1, "raw_dt": float(raw_dt), "dt": float(2.0 / steps), "steps": steps,
        "final_time": 2.0, "checkpoint_steps": [int(round(fraction * steps)) for fraction in (0.25, 0.5, 0.75, 1.0)],
    }


def _case1_initial_dt(level: str) -> float:
    from solver.cases.normal_shock import normal_shock_states
    from solver.core.euler import IdealGas

    nx = int(GRID_DEFINITIONS["case1_mach3"][level]["nx"])
    gas = IdealGas()
    upstream, downstream = normal_shock_states(3.0, gas)
    # The stationary far states fix the initial acoustic spectral radius.
    speed = max(abs(upstream[1]) + np.sqrt(gas.gamma * upstream[3] / upstream[0]), abs(downstream[1]) + np.sqrt(gas.gamma * downstream[3] / downstream[0]))
    return float(0.05 * (1.0 / nx) / speed)


def _case1_protocols() -> dict[str, dict[str, Any]]:
    base_allowance = 100_000 * _case1_initial_dt("M")
    result: dict[str, dict[str, Any]] = {}
    for level in ("C", "M", "F"):
        dt = _case1_initial_dt(level)
        result[level] = {
            "cfl_rule": "frozen Case1 acoustic spectral-radius rule with generic SSP-RK3 backtracking",
            "cfl": 0.05, "initial_dt": dt, "stop_rule": "PROFILE_SETTLED_or_physical_time_cap",
            "base_grid_step_ceiling": 100000, "maximum_physical_time_allowance": base_allowance,
            "maximum_accepted_steps": int(np.ceil(base_allowance / dt)), "checkpoint_interval_accepted_steps": 100,
            "comparison_lag_checkpoints": 10, "qualifying_streak": 3,
        }
    return result


def frozen_grid_protocols() -> dict[str, dict[str, dict[str, Any]]]:
    """Calculate and freeze grid-specific timesteps from common physical rules."""

    return {
        "case1_mach3": _case1_protocols(),
        "case8": {level: _fixed_time_protocol_case8(level) for level in ("C", "M", "F")},
        "cylinder": {level: _fixed_time_protocol_cylinder(level) for level in ("C", "M", "F")},
        "case7": {level: _fixed_time_protocol_case7(level) for level in ("C", "M", "F")},
    }


def _h_records() -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for case in ("case1_mach3", "case8", "case7"):
        h = {level: _cartesian_h(grid) for level, grid in GRID_DEFINITIONS[case].items()}
        records[case] = {"h": h, "h_C_over_h_M": h["C"] / h["M"], "h_M_over_h_F": h["M"] / h["F"]}
    h_cylinder = {level: _cylinder_h(grid) for level, grid in GRID_DEFINITIONS["cylinder"].items()}
    records["cylinder"] = {
        "h": h_cylinder,
        "h_C_over_h_M": {key: h_cylinder["C"][key] / h_cylinder["M"][key] for key in h_cylinder["C"]},
        "h_M_over_h_F": {key: h_cylinder["M"][key] / h_cylinder["F"][key] for key in h_cylinder["M"]},
    }
    return records


def frozen_grid_matrix() -> list[dict[str, Any]]:
    """Return only the 24 C/F rows authorized for B4.2C evolution."""

    rows: list[dict[str, Any]] = []
    for case in ("case1_mach3", "case8", "cylinder", "case7"):
        for level in ("C", "F"):
            for configuration in CASE_CONFIGURATIONS[case]:
                rows.append({
                    "order": len(rows) + 1, "run_id": f"{len(rows) + 1:02d}_{case}_{level}_{configuration}",
                    "case": case, "grid_level": level, "configuration": configuration, "method_id": METHOD_ID,
                    **CONFIGURATIONS[configuration], "status": "PLANNED",
                })
    return rows


def resolve_run_contract(entry: dict[str, Any]) -> dict[str, Any]:
    """Resolve one authorized C/F entry without performing state evolution.

    This is the per-run hard gate.  The matrix membership check prevents a
    caller from smuggling M, Mach10, a new configuration, or an external flux
    through a direct-Python entry point.
    """

    allowed = {row["run_id"]: row for row in frozen_grid_matrix()}
    run_id = str(entry.get("run_id", ""))
    if run_id not in allowed or any(entry.get(key) != value for key, value in allowed.get(run_id, {}).items() if key != "status"):
        raise ValueError("INVALID_CORRECTED_GRID_RUN: entry is not a frozen B4.2C matrix member")
    closure = assert_b42c_source_closure()
    protocol = frozen_grid_protocols()[entry["case"]][entry["grid_level"]]
    drivers = {
        "case1_mach3": "solver/experiments/corrected_grid_robustness.py",
        "case8": "solver/experiments/corrected_grid_robustness.py",
        "cylinder": "solver/experiments/corrected_grid_robustness.py",
        "case7": "solver/experiments/corrected_grid_robustness.py",
    }
    diagnostics = {
        "case1_mach3": "solver/diagnostics/steady_normal_shock.py",
        "case8": "solver/diagnostics/flagship_cross_modal_case8.py",
        "cylinder": "solver/diagnostics/cylinder.py",
        "case7": "solver/diagnostics/isentropic_vortex.py",
    }
    return {
        "phase": "B4.2C", "run_id": run_id, "case": entry["case"], "grid_level": entry["grid_level"],
        "configuration": entry["configuration"], "q_aa": entry["q_aa"], "q_at": entry["q_at"],
        "method_id": METHOD_ID, "method_hash": METHOD_SHA256, "closure": closure,
        "grid": GRID_DEFINITIONS[entry["case"]][entry["grid_level"]], "protocol": protocol,
        "driver_hashes": {drivers[entry["case"]]: _sha256(ROOT / drivers[entry["case"]])},
        "diagnostic_hashes": {diagnostics[entry["case"]]: _sha256(ROOT / diagnostics[entry["case"]])},
        "retry_policy": "one_identical_retry_for_pre_evolution_infrastructure_failure_only",
        "no_rescue": True,
    }


def build_pre_run_package(output: Path) -> dict[str, Any]:
    """Write the immutable B4.2C manifest, matrix, status ledger, and skeleton."""

    if output.exists():
        raise FileExistsError(f"fresh B4.2C production directory required: {output}")
    closure = assert_b42c_source_closure()
    protocols = frozen_grid_protocols()
    matrix = frozen_grid_matrix()
    certificate_path = ROOT / "unified_corrected_method_v3" / "CERTIFICATION_MANIFEST.json"
    manifest = {
        "phase": "B4.2C", "state": "FROZEN_PRE_RUN", "no_cfd_before_manifest": True,
        "candidate_method_id": METHOD_ID, "candidate_method_hash": METHOD_SHA256,
        "b42a_certificate": {"path": certificate_path.relative_to(ROOT).as_posix(), "sha256": _sha256(certificate_path), "classification": "UNIFIED_EC_CROSS_MODE_PREPHYSICS_CERTIFIED"},
        "method_closure": closure, "configurations": CONFIGURATIONS, "grid_definitions": GRID_DEFINITIONS,
        "actual_h_ratios": _h_records(), "grid_protocols": protocols,
        "common_resolved_high_k": COMMON_RESOLVED_HIGH_K, "authoritative_high_k": {"case8": "k > 4"},
        "planned_new_run_count": len(matrix), "planned_matrix": matrix,
        "base_grid_reuse": "B4.2B authoritative M records only; M CFD is prohibited",
        "mach10": "CASE1_MACH10_CORRECTED_GRID_REFINEMENT_NOT_AUTHORIZED",
        "prohibitions": ["mach10_rerun", "base_grid_rerun", "external_baseline_rerun", "parameter_retuning", "method_specific_CFL", "positivity_clipping", "rho_or_p_floor", "fallback_flux", "artificial_viscosity", "limiter_or_reconstruction_change", "settlement_threshold_change", "timing"],
        "source_hashes": {path: _sha256(ROOT / path) for path in (
            "solver/experiments/corrected_grid_robustness.py", "solver/experiments/corrected_physics_reproduction.py",
            "solver/diagnostics/steady_normal_shock.py", "solver/diagnostics/flagship_cross_modal_case8.py",
            "solver/diagnostics/cylinder.py", "solver/diagnostics/isentropic_vortex.py",
        )},
    }
    output.mkdir(parents=True)
    for name in ("case1_m3", "case8", "cylinder", "case7", "claim_audit", "figures", "source_data", "provenance", "logs"):
        (output / name).mkdir()
    _write_json(output / "MASTER_GRID_MANIFEST.json", manifest)
    _write_csv(output / "RUN_MATRIX.csv", matrix)
    _write_csv(output / "RUN_STATUS.csv", [{**row, "accepted_steps": "", "final_time": "", "finite": "", "failure": ""} for row in matrix])
    (output / "README.md").write_text("# Phase B4.2C corrected grid robustness\n\nPre-run manifest is immutable. Only the declared C/F runs are authorized after closure verification.\n", encoding="utf-8")
    (output / "GRID_ROBUSTNESS_GATE.md").write_text("# Grid robustness production gate\n\nPENDING: 0/24 C/F runs concluded. No global scientific classification is permitted.\n", encoding="utf-8")
    _write_json(output / "provenance" / "method_closure.json", closure)
    return manifest
