"""Frozen contracts for Phase B3.1 selected grid-refinement validation.

This module intentionally admits only the preselected internal configurations.
It contains no baseline selection or parameter-search interface.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np


_VARIANTS: dict[str, tuple[tuple[str, float, float], ...]] = {
    "case1": (("original", 13.2, 0.0), ("proposed", 3.96, 0.396)),
    "case8": (
        ("A_original", 13.2, 0.0),
        ("B_reduced_qaa", 3.96, 0.0),
        ("C_original_qaa_low_qat", 13.2, 0.396),
        ("D_reduced_qaa_low_qat", 3.96, 0.396),
    ),
    "cylinder": (("A_original", 13.2, 0.0), ("B_reduced_qaa", 3.96, 0.0), ("D_proposed", 3.96, 0.396)),
    "case7": (("A_original", 13.2, 0.0), ("B_reduced_qaa", 3.96, 0.0), ("D_proposed", 3.96, 0.396)),
}

_WORKSPACE = Path(__file__).resolve().parents[2]
_DISPATCHER_PATH = "solver/experiments/selected_grid_refinement_b31.py"
_AUDIT_SOURCES = {
    "case1": "tmp/b31_case1_case8_audit.md",
    "case8": "tmp/b31_case1_case8_audit.md",
    "cylinder": "tmp/b31_cylinder_case7_audit.md",
    "case7": "tmp/b31_cylinder_case7_audit.md",
}

# These hashes are the admission anchors reviewed before B3.1 was opened.  A
# path being present is insufficient: replacing any designated authority must
# stop C/F dispatch before a run directory is created.
_AUTHORITATIVE_M_ARTIFACTS: dict[str, dict[str, str]] = {
    "case1": {
        "baseline_production_case1_v1/PRODUCTION_MANIFEST.json": "f0d2c210758530e2c22b285de5661b00d52deff9f6c99ee44ed23c518dbdf090",
    },
    "case8": {
        "paper_experiment_archive_v10/10_flagship_cross_modal_case8/manifest.json": "bf99e8db3fb60919b85a738514dd37aae21b7d7311f711d4fc54e8ed5af21474",
        "paper_experiment_archive_v10/provenance/archive_hashes.sha256": "4a0a96db64d31890f69dc3c5df811f3d6a0d99485190597d3e482f8318a36574",
        "baseline_production_case8_v2/production_manifest.json": "5fea70912f2e1ce679b7eb80f0f0be11264e315217cd6f13f3280468cc3e5e66",
    },
    "cylinder": {
        "paper_experiment_archive_v10/04_mach3_cylinder/manifest.json": "601f09a6fe29803d8c2502507057fe0cc02dabcbe13497566aede2b1e1cca87d",
        "baseline_production_cylinder_v1/production_manifest.json": "69561d9a0b3a529b65f5926f55ca4b26b1a2492841c01d5cdd53472e4acf6c05",
    },
    "case7": {
        "baseline_production_case7_v1/production_manifest.json": "fcbe070d5f4d53d7a0834728ef5fac413825f329bc857776637390d1d673cf4f",
        "baseline_production_case7_v1/SOURCE_HASH_AUDIT.json": "5436ecddc5c5a46309839990351ae773a90a45c433f764cbab12a6422fde3e0e",
        "baseline_production_case7_v1/PROVENANCE_RECONCILIATION.md": "5cabb5cecb4c35906017cdc351c9521ad6d602fda5aae14166dc8ea5d2b0d35d",
        "baseline_production_case7_v1/RAW/original/PRE_RUN_RESOLVED_RECORD.json": "13b7ae2e7c21567334b2c70f319d62a07812665028357316d1e89e9117e66fc8",
    },
}

_CYLINDER_EXECUTION_SOURCES = {
    "solver/cases/sos_mach3_cylinder.py",
    "solver/core/boundary.py",
    "solver/core/curvilinear_boundary.py",
    "solver/core/curvilinear_fv.py",
    "solver/core/curvilinear_mesh.py",
    "solver/core/entropy.py",
    "solver/core/euler.py",
    "solver/core/finite_volume.py",
    "solver/core/mesh.py",
    "solver/core/time_integrator.py",
    "solver/diagnostics/cylinder.py",
    "solver/experiments/mach3_cylinder_causal.py",
    "solver/fluxes/common.py",
    "solver/fluxes/proposed_cross_mode.py",
    "solver/fluxes/sos_v4.py",
}

# B2.4 did not list these transitive imports although they were loaded by the
# causal runner.  Their hashes are anchored by the sealed B2 source records;
# curvilinear_boundary is additionally frozen here because no B2.4 manifest
# field carried it.
_CYLINDER_TRANSITIVE_SOURCE_HASHES = {
    "solver/core/boundary.py": "0e2ca2f48efa4df619899da6fa8694ad25297d7e74754291196f1288fab39b86",
    "solver/core/curvilinear_boundary.py": "2f6c1e937e830311d51fa8fb851bd5511e7b7e9b842ae61862cd71ce0b6616e8",
    "solver/core/entropy.py": "340814d2e30e58526f53aeee6dd2988964c917fcfd6d280e08217d5fbc7e10cc",
    "solver/core/euler.py": "e3713c8b332db78cf8909f0733ea21c1bfc6e7fb764b21b3b1044673b4fecf7b",
    "solver/core/finite_volume.py": "895114f50ab054d9c104f68b330af2bae7cc4f9a20d636767c529be62b949c46",
    "solver/core/mesh.py": "7889d2e23b18ed1d10b992727a116e20fa793bb6b1677be458baf2c6f31dc159",
    "solver/fluxes/common.py": "69e4712b8e8bf625695d11241e63d3ccbb1b6ba4cda2c3ec806d2120a0290be0",
    "solver/fluxes/sos_v4.py": "642333709f435a6d26fe02b0934b2ee6d66d468f47033bec4c0f02187804952b",
}


class GridRefinementProtocolLimit(RuntimeError):
    """Raised when immutable M provenance cannot admit a C/F evolution."""


def admissible_grid_levels(case: str, base_grid: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the prescribed C/M/F grids from an authoritative M-grid record."""

    if case in {"case1", "case8", "case7"}:
        nx, ny = int(base_grid["nx"]), int(base_grid["ny"])
        if nx < 2 or ny < 1:
            raise ValueError(f"{case} requires positive authoritative Cartesian dimensions")
        coarse_ny = 1 if ny == 1 else ny // 2
        fine_ny = 1 if ny == 1 else ny * 2
        return {
            "C": {"nx": max(1, nx // 2), "ny": coarse_ny},
            "M": {"nx": nx, "ny": ny},
            "F": {"nx": nx * 2, "ny": fine_ny},
        }
    if case == "cylinder":
        stretch = float(base_grid["stretch"])
        if stretch != 3.0:
            raise ValueError("Cylinder grid refinement requires frozen radial stretch=3.0")
        nr, ntheta = int(base_grid["nr"]), int(base_grid["ntheta"])
        if nr < 2 or ntheta < 2:
            raise ValueError("cylinder requires at least two radial and angular cells")
        return {
            "C": {"nr": nr // 2, "ntheta": ntheta // 2, "stretch": 3.0},
            "M": {"nr": nr, "ntheta": ntheta, "stretch": 3.0},
            "F": {"nr": nr * 2, "ntheta": ntheta * 2, "stretch": 3.0},
        }
    raise ValueError(f"unsupported B3.1 case: {case}")


def case_contract(case: str, base_grid: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze the B3.1 grid levels and solely authorized internal variants."""

    try:
        variants = _VARIANTS[case]
    except KeyError as error:
        raise ValueError(f"unsupported B3.1 case: {case}") from error
    return {
        "case": case,
        "levels": admissible_grid_levels(case, base_grid),
        "variants": [{"id": name, "q_aa": q_aa, "q_at": q_at} for name, q_aa, q_at in variants],
    }


def persist_pre_run_sidecar(root: str | Path, payload: Mapping[str, Any]) -> None:
    """Persist an immutable pre-run record and hash the exact bytes written."""

    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "PRE_RUN_RESOLVED_RECORD.json"
    digest = directory / "PRE_RUN_RESOLVED_RECORD.sha256"
    if record.exists() or digest.exists():
        raise FileExistsError(f"immutable B3.1 pre-run sidecar already exists: {directory}")
    encoded = (json.dumps(dict(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    record.write_bytes(encoded)
    digest.write_text(hashlib.sha256(encoded).hexdigest() + "\n", encoding="utf-8")


def persist_post_run_sidecar(root: str | Path, payload: Mapping[str, Any]) -> None:
    """Persist an immutable post-run completion record and exact-byte hash."""

    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "POST_RUN_COMPLETION_RECORD.json"
    digest = directory / "POST_RUN_COMPLETION_RECORD.sha256"
    if record.exists() or digest.exists():
        raise FileExistsError(f"immutable B3.1 post-run sidecar already exists: {directory}")
    encoded = (json.dumps(dict(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    record.write_bytes(encoded)
    digest.write_text(hashlib.sha256(encoded).hexdigest() + "\n", encoding="utf-8")


def dispatch_case1() -> dict[str, object]:
    """Return the frozen Case-1 refinement limit without launching a run."""

    try:
        authority = resolve_authoritative_case("case1")
    except GridRefinementProtocolLimit as error:
        return _protocol_limit("case1", str(error), classification="CASE1_GRID_PROTOCOL_LIMIT")
    record = _protocol_limit(
        "case1",
        "authoritative Case-1 M rows use configuration-dependent profile-settled time sequences, so no common fixed C/M/F time sequence is scientifically compatible",
        classification="CASE1_GRID_PROTOCOL_LIMIT",
    )
    record["authoritative_m_artifacts"] = authority["artifacts"]
    return record


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _workspace_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else _WORKSPACE / candidate


def _source_hashes(paths: tuple[str, ...]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in paths:
        source = _workspace_path(path)
        if not source.is_file():
            raise GridRefinementProtocolLimit(f"designated execution source is missing: {path}")
        hashes[path] = _sha256_file(source)
    return hashes


def _read_json(path: str) -> dict[str, Any]:
    try:
        payload = json.loads(_workspace_path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise GridRefinementProtocolLimit(f"cannot read authoritative M JSON {path}: {error}") from error
    if not isinstance(payload, dict):
        raise GridRefinementProtocolLimit(f"authoritative M JSON must contain an object: {path}")
    return payload


def _verified_artifacts(case: str) -> dict[str, dict[str, object]]:
    try:
        designated = _AUTHORITATIVE_M_ARTIFACTS[case]
    except KeyError as error:
        raise ValueError(f"unsupported B3.1 case: {case}") from error
    verified: dict[str, dict[str, object]] = {}
    for path, expected in designated.items():
        artifact = _workspace_path(path)
        if not artifact.is_file():
            raise GridRefinementProtocolLimit(f"designated authoritative M artifact is missing: {path}")
        actual = _sha256_file(artifact)
        if actual != expected:
            raise GridRefinementProtocolLimit(
                f"authoritative M artifact hash mismatch: {path} expected {expected}, observed {actual}"
            )
        verified[path] = {"expected_sha256": expected, "actual_sha256": actual, "verified": True}
    return verified


def _verified_source_closure(expected: Mapping[str, str]) -> dict[str, str]:
    actual = _source_hashes(tuple(sorted(expected)))
    mismatches = [
        f"{path} expected {expected[path]}, observed {actual[path]}"
        for path in sorted(expected)
        if actual[path] != expected[path]
    ]
    if mismatches:
        raise GridRefinementProtocolLimit("authoritative execution-source mismatch: " + "; ".join(mismatches))
    return actual


def resolve_authoritative_case(case: str) -> dict[str, object]:
    """Read and verify the sealed M authority used to admit one B3.1 case."""

    artifacts = _verified_artifacts(case)
    if case == "case1":
        manifest = _read_json("baseline_production_case1_v1/PRODUCTION_MANIFEST.json")
        grid = manifest.get("grid", {})
        base_grid = {"nx": int(grid["nx"]), "ny": int(grid["ny"])}
        expected_sources: dict[str, str] = {}
    elif case == "case8":
        sealed = _read_json("paper_experiment_archive_v10/10_flagship_cross_modal_case8/manifest.json")
        source_manifest = _read_json("baseline_production_case8_v2/production_manifest.json")
        mesh = sealed["protocol"]["mesh"]
        base_grid = {"nx": int(mesh["nx"]), "ny": int(mesh["ny"])}
        expected_sources = {str(path): str(digest) for path, digest in source_manifest["source_hashes"].items()}
    elif case == "cylinder":
        sealed = _read_json("paper_experiment_archive_v10/04_mach3_cylinder/manifest.json")
        source_manifest = _read_json("baseline_production_cylinder_v1/production_manifest.json")
        mesh = sealed["protocol"]["mesh"]
        base_grid = {"nr": int(mesh["nr"]), "ntheta": int(mesh["ntheta"]), "stretch": float(mesh["stretch"])}
        b24_sources = {str(path): str(digest) for path, digest in source_manifest["source_hashes"].items()}
        expected_sources = {path: b24_sources[path] for path in sorted(_CYLINDER_EXECUTION_SOURCES & set(b24_sources))}
        expected_sources.update(_CYLINDER_TRANSITIVE_SOURCE_HASHES)
        missing_designations = _CYLINDER_EXECUTION_SOURCES - set(expected_sources)
        if missing_designations:
            raise GridRefinementProtocolLimit(
                "Cylinder execution closure lacks authoritative hashes: " + ", ".join(sorted(missing_designations))
            )
    elif case == "case7":
        record = _read_json("baseline_production_case7_v1/RAW/original/PRE_RUN_RESOLVED_RECORD.json")
        source_audit = _read_json("baseline_production_case7_v1/SOURCE_HASH_AUDIT.json")
        if source_audit.get("all_pre_run_sidecars_verified") is not True or source_audit.get("all_methods_share_actual_source_hashes") is not True:
            raise GridRefinementProtocolLimit("Case-7 actual pre-run source authority is not reconciled")
        protocol = record["protocol"]
        base_grid = {"nx": int(protocol["nx"]), "ny": int(protocol["ny"])}
        expected_sources = {str(path): str(digest) for path, digest in source_audit["actual_source_hashes"].items()}
        if record.get("source_hashes") != expected_sources:
            raise GridRefinementProtocolLimit("Case-7 authoritative pre-run record disagrees with SOURCE_HASH_AUDIT.json")
    else:
        raise ValueError(f"unsupported B3.1 case: {case}")

    verified_sources = _verified_source_closure(expected_sources) if expected_sources else {}
    execution_sources = dict(verified_sources)
    execution_sources[_DISPATCHER_PATH] = _sha256_file(_workspace_path(_DISPATCHER_PATH))
    return {
        "case": case,
        "base_grid": base_grid,
        "audit_source": _AUDIT_SOURCES[case],
        "artifacts": artifacts,
        "authoritative_source_hashes": dict(expected_sources),
        "source_hashes": execution_sources,
        "source_closure_verified": True,
        "admission_status": "ADMITTED",
    }


def _protocol_limit(case: str, reason: str, *, classification: str | None = None) -> dict[str, object]:
    return {
        "case": case,
        "status": "GRID_REFINEMENT_PROTOCOL_LIMIT",
        "classification": classification or f"{case.upper()}_PROVENANCE_PROTOCOL_LIMIT",
        "new_runs_launched": 0,
        "reason": reason,
        "audit_source": _AUDIT_SOURCES[case],
    }


def verify_pre_run_sidecar(root: str | Path) -> bool:
    """Re-read a pre-run record and fail closed on any authority/source drift."""

    directory = Path(root)
    record_path = directory / "PRE_RUN_RESOLVED_RECORD.json"
    digest_path = directory / "PRE_RUN_RESOLVED_RECORD.sha256"
    if not record_path.is_file() or not digest_path.is_file():
        raise GridRefinementProtocolLimit(f"pre-run sidecar is incomplete: {directory}")
    observed_record_hash = _sha256_file(record_path)
    recorded_hash = digest_path.read_text(encoding="utf-8").strip()
    if observed_record_hash != recorded_hash:
        raise GridRefinementProtocolLimit(f"pre-run sidecar hash mismatch: {record_path}")
    payload = _read_json(str(record_path))
    admission = payload.get("authoritative_m_admission")
    if not isinstance(admission, dict) or admission.get("admission_status") != "ADMITTED":
        raise GridRefinementProtocolLimit(f"pre-run sidecar lacks an admitted authoritative M record: {record_path}")
    for path, item in admission.get("artifacts", {}).items():
        expected = item.get("expected_sha256") if isinstance(item, dict) else None
        artifact = _workspace_path(str(path))
        if not artifact.is_file():
            raise GridRefinementProtocolLimit(f"designated authoritative M artifact is missing: {path}")
        if _sha256_file(artifact) != expected:
            raise GridRefinementProtocolLimit(f"authoritative M artifact hash mismatch before evolution: {path}")
    authoritative_sources = admission.get("authoritative_source_hashes", {})
    if not isinstance(authoritative_sources, dict):
        raise GridRefinementProtocolLimit("pre-run authoritative source closure is invalid")
    _verified_source_closure({str(path): str(digest) for path, digest in authoritative_sources.items()})
    recorded_sources = payload.get("source_hashes", {})
    if not isinstance(recorded_sources, dict):
        raise GridRefinementProtocolLimit("pre-run execution source closure is invalid")
    current_sources = _source_hashes(tuple(sorted(str(path) for path in recorded_sources)))
    if current_sources != recorded_sources:
        raise GridRefinementProtocolLimit("execution source closure changed after pre-run resolution")
    return True


def _output_hashes(root: Path) -> dict[str, str]:
    excluded = {"POST_RUN_COMPLETION_RECORD.json", "POST_RUN_COMPLETION_RECORD.sha256"}
    return {
        path.relative_to(root).as_posix(): _sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in excluded
    }


def _fixed_timestep_protocol(*, dt: float, full_steps: int, max_steps: int | None) -> dict[str, object]:
    if max_steps is None:
        expected_steps = int(full_steps)
        run_kind = "production"
    else:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 0 <= max_steps <= int(full_steps):
            raise ValueError(f"max_steps must be an integer in [0, {full_steps}]")
        expected_steps = max_steps
        run_kind = "smoke"
    descriptor = {"kind": "fixed", "dt": float(dt), "count": expected_steps}
    encoded = json.dumps(descriptor, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {
        "dt": float(dt),
        "full_steps": int(full_steps),
        "expected_steps": expected_steps,
        "expected_final_time": expected_steps * float(dt),
        "run_kind": run_kind,
        "timestep_sequence": descriptor,
        "timestep_sequence_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _prepare_run_root(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"B3.1 run root must be fresh and empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _pre_run_payload(
    *, case: str, grid: Mapping[str, object], variant: Mapping[str, object], time_protocol: Mapping[str, object],
    source_hashes: Mapping[str, str], authority: Mapping[str, object]
) -> dict[str, object]:
    configuration = dict(variant)
    configuration_hash = hashlib.sha256(
        json.dumps(configuration, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    driver_path = {
        "case8": "solver/experiments/flagship_cross_modal_case8.py",
        "cylinder": "solver/experiments/mach3_cylinder_causal.py",
        "case7": "solver/experiments/baseline_case7_production.py",
    }[case]
    operator_hashes = {path: digest for path, digest in source_hashes.items() if path.startswith("solver/core/")}
    diagnostic_hashes = {path: digest for path, digest in source_hashes.items() if path.startswith("solver/diagnostics/")}
    return {
        "schema_version": "b3.1_selected_grid_run_v1",
        "record_kind": "pre_run_resolved_case",
        "case": case,
        "grid_level": grid["level"],
        "grid": {key: value for key, value in grid.items() if key != "level"},
        "dt": time_protocol["dt"],
        "nsteps_expected": time_protocol["expected_steps"],
        "full_steps": time_protocol["full_steps"],
        "run_kind": time_protocol["run_kind"],
        "production_result": False,
        "timestep_sequence_sha256": time_protocol["timestep_sequence_sha256"],
        "configuration": configuration,
        "q_aa": configuration["q_aa"],
        "q_at": configuration["q_at"],
        "configuration_sha256": configuration_hash,
        "source_hashes": dict(source_hashes),
        "dispatcher_sha256": source_hashes[_DISPATCHER_PATH],
        "driver_sha256": source_hashes[driver_path],
        "operator_hashes": operator_hashes,
        "diagnostic_hashes": diagnostic_hashes,
        "authoritative_m_admission": {
            "case": authority["case"],
            "base_grid": authority["base_grid"],
            "audit_source": authority["audit_source"],
            "artifacts": authority["artifacts"],
            "authoritative_source_hashes": authority["authoritative_source_hashes"],
            "source_closure_verified": authority["source_closure_verified"],
            "admission_status": authority["admission_status"],
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _complete_run(
    *, case: str, run_root: Path, grid: Mapping[str, object], variant: Mapping[str, object], time_protocol: Mapping[str, object], result: Mapping[str, object]
) -> dict[str, object]:
    normalized_result = dict(result)
    completion = normalized_result.get("status")
    if time_protocol["run_kind"] == "smoke" and completion == "COMPLETED":
        completion = "SMOKE_COMPLETED"
        normalized_result["status"] = completion
    final_metrics = normalized_result.get("final")
    if not isinstance(final_metrics, Mapping):
        final_metrics = {}
    finite = normalized_result.get("finite", final_metrics.get("finite"))
    rho_min = normalized_result.get("rho_min", final_metrics.get("rho_min"))
    p_min = normalized_result.get("p_min", final_metrics.get("p_min"))
    accepted_steps = int(normalized_result.get("accepted_steps", 0))
    final_time = float(normalized_result.get("actual_stored_time", normalized_result.get("completed_time", normalized_result.get("final_time", 0.0))))
    authoritative_final_time = float(time_protocol.get("authoritative_final_time", int(time_protocol["full_steps"]) * float(time_protocol["dt"])))
    production_result = bool(
        time_protocol["run_kind"] == "production"
        and completion == "COMPLETED"
        and accepted_steps == int(time_protocol["full_steps"])
        and np.isclose(final_time, authoritative_final_time, rtol=0.0, atol=1.0e-12)
        and finite is True
    )
    payload: dict[str, object] = {
        "schema_version": "b3.1_selected_grid_completion_v1",
        "record_kind": "post_run_completion",
        "case": case,
        "grid_level": grid["level"],
        "grid": {key: value for key, value in grid.items() if key != "level"},
        "configuration": dict(variant),
        "timestep_sequence_sha256": time_protocol["timestep_sequence_sha256"],
        "run_kind": time_protocol["run_kind"],
        "full_steps": time_protocol["full_steps"],
        "production_result": production_result,
        "completion": completion,
        "accepted_steps": accepted_steps,
        "final_time": final_time,
        "finite": finite,
        "rho_min": rho_min,
        "p_min": p_min,
        "failure": normalized_result.get("failure", normalized_result.get("error", normalized_result.get("failure_type"))),
        "result": _json_safe(normalized_result),
        "output_hashes": _output_hashes(run_root),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    persist_post_run_sidecar(run_root, payload)
    return payload


def _run_case8_variant(
    run_root: Path, *, variant: dict[str, object], grid: dict[str, object], time_protocol: dict[str, object]
) -> dict[str, object]:
    """Execute one Case-8 member through the frozen A/B/C/D runner."""

    from solver.cases.flagship_cross_modal_case8 import initial_setup, locked_protocol
    from solver.experiments.flagship_cross_modal_case8 import run_variant

    nx, ny = int(grid["nx"]), int(grid["ny"])
    setup = initial_setup(n=nx, ny=ny)
    protocol = locked_protocol(n=nx, ny=ny)
    expected_steps = int(time_protocol["expected_steps"])
    checkpoints = tuple(sorted({0, expected_steps, *(int(step) for step in protocol["checkpoint_steps"] if int(step) <= expected_steps)}))
    execution_protocol = {
        **protocol,
        "steps": expected_steps,
        "final_time": expected_steps * float(time_protocol["dt"]),
        "checkpoint_steps": checkpoints,
        "checkpoint_times": tuple(step * float(time_protocol["dt"]) for step in checkpoints),
        "b3_smoke_cap": expected_steps != int(protocol["steps"]),
    }
    result = dict(run_variant(
        run_root / "legacy_raw",
        str(variant["id"]),
        setup,
        execution_protocol,
        q_aa=float(variant["q_aa"]),
        q_at=float(variant["q_at"]),
    ))
    if time_protocol["run_kind"] == "smoke" and result.get("status") == "COMPLETED":
        result["status"] = "SMOKE_COMPLETED"
    return result


def _case8_time_protocol(grid: Mapping[str, object], max_steps: int | None) -> dict[str, object]:
    from solver.cases.flagship_cross_modal_case8 import locked_protocol

    protocol = locked_protocol(n=int(grid["nx"]), ny=int(grid["ny"]))
    result = _fixed_timestep_protocol(dt=float(protocol["dt"]), full_steps=int(protocol["steps"]), max_steps=max_steps)
    result["authoritative_final_time"] = float(protocol["final_time"])
    return result


def dispatch_case8(output_root: str | Path, *, max_steps: int | None = None) -> dict[str, Any]:
    """Dispatch only the frozen Case-8 C/F x A/B/C/D refinement matrix."""

    root = Path(output_root)
    try:
        authority = resolve_authoritative_case("case8")
    except GridRefinementProtocolLimit as error:
        return _protocol_limit("case8", str(error))
    contract = case_contract("case8", authority["base_grid"])
    sources = authority["source_hashes"]
    rows: dict[str, dict[str, object]] = {}
    for level in ("C", "F"):
        grid = {"level": level, **contract["levels"][level]}
        time_protocol = _case8_time_protocol(grid, max_steps)
        for raw_variant in contract["variants"]:
            variant = dict(raw_variant)
            run_root = root / level / str(variant["id"])
            _prepare_run_root(run_root)
            persist_pre_run_sidecar(run_root, _pre_run_payload(case="case8", grid=grid, variant=variant, time_protocol=time_protocol, source_hashes=sources, authority=authority))
            try:
                verify_pre_run_sidecar(run_root)
                result = _run_case8_variant(run_root, variant=variant, grid=grid, time_protocol=time_protocol)
            except GridRefinementProtocolLimit as error:
                return _protocol_limit("case8", str(error))
            except Exception as error:
                result = {"name": variant["id"], "status": "FAILED_NUMERICAL", "accepted_steps": 0, "actual_stored_time": 0.0, "failure": f"{type(error).__name__}: {error}"}
            rows[f"{level}/{variant['id']}"] = _complete_run(case="case8", run_root=run_root, grid=grid, variant=variant, time_protocol=time_protocol, result=result)
    return rows


def _cylinder_time_protocol(grid: Mapping[str, object], max_steps: int | None) -> dict[str, object]:
    from solver.core.curvilinear_fv import curvilinear_initial_timestep
    from solver.core.curvilinear_mesh import OGridMesh
    from solver.core.euler import IdealGas, primitive_to_conservative

    gas = IdealGas()
    mesh = OGridMesh(nr=int(grid["nr"]), ntheta=int(grid["ntheta"]), stretch=float(grid["stretch"]))
    farfield = np.array([1.0, 3.0 * np.sqrt(gas.gamma), 0.0, 1.0])
    initial = np.broadcast_to(primitive_to_conservative(farfield, gas), mesh.shape + (4,)).copy()
    provisional_dt = curvilinear_initial_timestep(initial, mesh, gas, cfl=0.1)
    full_steps = int(np.ceil(2.0 / provisional_dt))
    protocol = _fixed_timestep_protocol(dt=2.0 / full_steps, full_steps=full_steps, max_steps=max_steps)
    protocol["initial_cfl_dt"] = float(provisional_dt)
    protocol["authoritative_final_time"] = 2.0
    return protocol


def _run_cylinder_variant(
    run_root: Path, *, variant: dict[str, object], grid: dict[str, object], time_protocol: dict[str, object]
) -> dict[str, object]:
    """Run one cylinder point with the sealed causal flux and frozen diagnostics."""

    from solver.core.curvilinear_boundary import reflect_slip_state
    from solver.core.curvilinear_fv import curvilinear_rhs
    from solver.core.curvilinear_mesh import OGridMesh
    from solver.core.euler import IdealGas, pressure, primitive_to_conservative
    from solver.core.time_integrator import advance_ssp_rk3_fixed_dt
    from solver.experiments.mach3_cylinder_causal import _state_diagnostics, variant_flux

    legacy = run_root / "legacy_raw"
    legacy.mkdir()
    gas = IdealGas()
    mesh = OGridMesh(nr=int(grid["nr"]), ntheta=int(grid["ntheta"]), stretch=float(grid["stretch"]))
    farfield = np.array([1.0, 3.0 * np.sqrt(gas.gamma), 0.0, 1.0])
    state = np.broadcast_to(primitive_to_conservative(farfield, gas), mesh.shape + (4,)).copy()
    np.savez_compressed(legacy / "checkpoint_step_00000.npz", state=state, time=np.asarray(0.0))
    flux, audit = variant_flux(float(variant["q_aa"]), float(variant["q_at"]))
    expected_steps = int(time_protocol["expected_steps"])
    dt = float(time_protocol["dt"])
    checkpoint_steps = tuple(sorted({expected_steps, *(int(round(fraction * expected_steps)) for fraction in (0.25, 0.5, 0.75))})) if expected_steps else ()
    accepted = 0
    latest: dict[str, object] = {}
    try:
        previous = 0
        for checkpoint in checkpoint_steps:
            segment = checkpoint - previous
            if segment:
                state, _ = advance_ssp_rk3_fixed_dt(
                    state,
                    segment * dt,
                    dt,
                    lambda candidate: curvilinear_rhs(candidate, mesh, reflect_slip_state, farfield, flux, gas),
                    gas,
                )
            accepted = checkpoint
            previous = checkpoint
            metrics, sources = _state_diagnostics(state, mesh, gas, float(variant["q_aa"]), float(variant["q_at"]))
            latest = {f"final_{key}": value for key, value in metrics.items()}
            np.savez_compressed(legacy / f"checkpoint_step_{checkpoint:05d}.npz", **sources, time=np.asarray(checkpoint * dt))
        row: dict[str, object] = {
            "variant": variant["id"], "q_aa": variant["q_aa"], "q_at": variant["q_at"],
            "status": "COMPLETED" if time_protocol["run_kind"] == "production" else "SMOKE_COMPLETED",
            "accepted_steps": accepted, "completed_time": accepted * dt,
            "finite": bool(np.all(np.isfinite(state))), "rho_min": float(np.min(state[..., 0])),
            "p_min": float(np.min(pressure(state, gas))), "error": None,
            "m_max": audit["m_max"], **latest,
        }
    except Exception as error:
        row = {
            "variant": variant["id"], "q_aa": variant["q_aa"], "q_at": variant["q_at"],
            "status": "FAILED_NUMERICAL", "accepted_steps": accepted, "completed_time": accepted * dt,
            "finite": bool(np.all(np.isfinite(state))), "rho_min": float(np.min(state[..., 0])),
            "p_min": None, "error": f"{type(error).__name__}: {error}", **latest,
        }
        np.savez_compressed(legacy / "last_physical_state.npz", state=state, time=np.asarray(accepted * dt))
    (legacy / "case_row.json").write_text(json.dumps(_json_safe(row), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return row


def dispatch_cylinder(output_root: str | Path, *, max_steps: int | None = None) -> dict[str, Any]:
    """Dispatch only Cylinder C/F x A/B/D with stretch=3.0."""

    root = Path(output_root)
    try:
        authority = resolve_authoritative_case("cylinder")
    except GridRefinementProtocolLimit as error:
        return _protocol_limit("cylinder", str(error))
    contract = case_contract("cylinder", authority["base_grid"])
    sources = authority["source_hashes"]
    rows: dict[str, dict[str, object]] = {}
    for level in ("C", "F"):
        grid = {"level": level, **contract["levels"][level]}
        time_protocol = _cylinder_time_protocol(grid, max_steps)
        for raw_variant in contract["variants"]:
            variant = dict(raw_variant)
            run_root = root / level / str(variant["id"])
            _prepare_run_root(run_root)
            persist_pre_run_sidecar(run_root, _pre_run_payload(case="cylinder", grid=grid, variant=variant, time_protocol=time_protocol, source_hashes=sources, authority=authority))
            try:
                verify_pre_run_sidecar(run_root)
                result = _run_cylinder_variant(run_root, variant=variant, grid=grid, time_protocol=time_protocol)
            except GridRefinementProtocolLimit as error:
                return _protocol_limit("cylinder", str(error))
            except Exception as error:
                result = {"variant": variant["id"], "status": "FAILED_NUMERICAL", "accepted_steps": 0, "completed_time": 0.0, "failure": f"{type(error).__name__}: {error}"}
            rows[f"{level}/{variant['id']}"] = _complete_run(case="cylinder", run_root=run_root, grid=grid, variant=variant, time_protocol=time_protocol, result=result)
    return rows


_CASE7_METHOD_IDS = {
    "A_original": "original",
    "B_reduced_qaa": "reduced_qaa",
    "D_proposed": "proposed",
}


def _run_case7_variant(
    run_root: Path, *, variant: dict[str, object], grid: dict[str, object], time_protocol: dict[str, object]
) -> dict[str, object]:
    """Run one dynamic-n Case-7 member with the frozen B2 diagnostics."""

    from solver.cases.isentropic_vortex import initial_state
    from solver.core.boundary import BoundarySet
    from solver.core.euler import IdealGas
    from solver.core.explicit_ssprk import advance_ssprk3_step
    from solver.core.finite_volume import finite_volume_rhs
    from solver.experiments.baseline_case7_production import (
        _checkpoint_diagnostics,
        _metric_row,
        _write_checkpoint,
        resolve_method,
    )

    legacy = run_root / "legacy_raw"
    legacy.mkdir()
    for child in ("checkpoints", "source_data", "activation"):
        (legacy / child).mkdir()
    method_id = _CASE7_METHOD_IDS[str(variant["id"])]
    gas = IdealGas()
    mesh, initial = initial_state(n=int(grid["nx"]), gas=gas)
    state = np.array(initial, copy=True)
    np.savez_compressed(legacy / "initial_state.npz", state=state)
    expected_steps = int(time_protocol["expected_steps"])
    dt = float(time_protocol["dt"])
    accepted = 0
    latest: dict[str, object] | None = None
    try:
        if expected_steps:
            resolved = resolve_method(method_id)
            rhs = lambda candidate: finite_volume_rhs(candidate, mesh, BoundarySet.periodic(), resolved.flux, gas)
            checkpoint_steps = set(int(step) for step in time_protocol["checkpoint_steps"] if int(step) <= expected_steps)
            checkpoint_steps.add(expected_steps)
            for step in range(expected_steps + 1):
                if step in checkpoint_steps:
                    latest, arrays = _checkpoint_diagnostics(state, initial, mesh, gas, method_id=method_id, step=step, time=step * dt)
                    _write_checkpoint(legacy, latest, arrays)
                if step == expected_steps:
                    break
                state = advance_ssprk3_step(state, rhs, gas, dt, step * dt)
                accepted = step + 1
        row: dict[str, object] = {
            "variant": variant["id"], "method_id": method_id, "q_aa": variant["q_aa"], "q_at": variant["q_at"],
            "status": "COMPLETED" if time_protocol["run_kind"] == "production" else "SMOKE_COMPLETED",
            "accepted_steps": accepted, "final_time": accepted * dt,
            "finite": bool(np.all(np.isfinite(state))), **_metric_row(latest),
        }
        if latest is None:
            row.update({"activation_max": None, "activation_integral": None, "D_at": None, "isolated_qat_rhs": None, "entropy_status": None, "PSD_status": None})
        else:
            row.update({
                "activation_max": latest.get("A_at_max"), "activation_integral": latest.get("A_at_int"),
                "D_at": latest.get("D_at"), "isolated_qat_rhs": latest.get("isolated_qat_rhs_max"),
                "entropy_status": "RECORDED_INTERNAL", "PSD_status": "RECORDED_INTERNAL",
            })
    except Exception as error:
        row = {
            "variant": variant["id"], "method_id": method_id, "q_aa": variant["q_aa"], "q_at": variant["q_at"],
            "status": "FAILED_NUMERICAL", "accepted_steps": accepted, "final_time": accepted * dt,
            "finite": bool(np.all(np.isfinite(state))), "failure_type": f"{type(error).__name__}: {error}",
            **_metric_row(None), "activation_max": None, "activation_integral": None, "D_at": None,
            "isolated_qat_rhs": None, "entropy_status": None, "PSD_status": None,
        }
    np.savez_compressed(legacy / "final_state.npz", state=state, accepted_steps=accepted, method_id=method_id)
    (legacy / "case_row.json").write_text(json.dumps(_json_safe(row), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return row


def _case7_time_protocol(grid: Mapping[str, object], max_steps: int | None) -> dict[str, object]:
    from solver.cases.isentropic_vortex import locked_protocol

    protocol = locked_protocol(n=int(grid["nx"]))
    result = _fixed_timestep_protocol(dt=float(protocol["dt"]), full_steps=int(protocol["steps"]), max_steps=max_steps)
    result["checkpoint_steps"] = tuple(int(step) for step in protocol["checkpoint_steps"])
    result["authoritative_final_time"] = float(protocol["requested_final_time"])
    return result


def dispatch_case7(output_root: str | Path, *, max_steps: int | None = None) -> dict[str, Any]:
    """Dispatch only Case-7 C/F x A/B/D with dynamic n and common grid dt."""

    root = Path(output_root)
    try:
        authority = resolve_authoritative_case("case7")
    except GridRefinementProtocolLimit as error:
        return _protocol_limit("case7", str(error))
    contract = case_contract("case7", authority["base_grid"])
    sources = authority["source_hashes"]
    rows: dict[str, dict[str, object]] = {}
    for level in ("C", "F"):
        grid = {"level": level, **contract["levels"][level]}
        time_protocol = _case7_time_protocol(grid, max_steps)
        for raw_variant in contract["variants"]:
            variant = dict(raw_variant)
            run_root = root / level / str(variant["id"])
            _prepare_run_root(run_root)
            persist_pre_run_sidecar(run_root, _pre_run_payload(case="case7", grid=grid, variant=variant, time_protocol=time_protocol, source_hashes=sources, authority=authority))
            try:
                verify_pre_run_sidecar(run_root)
                result = _run_case7_variant(run_root, variant=variant, grid=grid, time_protocol=time_protocol)
            except GridRefinementProtocolLimit as error:
                return _protocol_limit("case7", str(error))
            except Exception as error:
                result = {"variant": variant["id"], "status": "FAILED_NUMERICAL", "accepted_steps": 0, "final_time": 0.0, "failure": f"{type(error).__name__}: {error}"}
            rows[f"{level}/{variant['id']}"] = _complete_run(case="case7", run_root=run_root, grid=grid, variant=variant, time_protocol=time_protocol, result=result)
    return rows


def dispatch_all_b31(output_root: str | Path, *, max_steps: int | None = None) -> dict[str, object]:
    """Route the frozen B3.1 scope without adding cases or rerunning M grids."""

    root = Path(output_root)
    return {
        "case1": dispatch_case1(),
        "case8": dispatch_case8(root / "case8", max_steps=max_steps),
        "cylinder": dispatch_cylinder(root / "cylinder", max_steps=max_steps),
        "case7": dispatch_case7(root / "case7", max_steps=max_steps),
    }


def _write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"immutable B3.1 manifest already exists: {path}")
    path.write_text(json.dumps(_json_safe(dict(payload)), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def freeze_b31_manifest(output_root: str | Path) -> dict[str, object]:
    """Freeze the B3.1 master/case manifests before any C/F state evolution."""

    root = Path(output_root)
    if root.exists():
        raise FileExistsError(f"B3.1 formal output root must be new: {root}")
    authorities = {case: resolve_authoritative_case(case) for case in ("case1", "case8", "cylinder", "case7")}
    case1 = dispatch_case1()
    case_specs: dict[str, dict[str, object]] = {"case1": case1}
    for case in ("case8", "cylinder", "case7"):
        authority = authorities[case]
        contract = case_contract(case, authority["base_grid"])
        time_protocols: dict[str, dict[str, object]] = {}
        for level in ("C", "F"):
            grid = contract["levels"][level]
            if case == "case8":
                time_protocols[level] = _case8_time_protocol(grid, None)
            elif case == "cylinder":
                time_protocols[level] = _cylinder_time_protocol(grid, None)
            else:
                time_protocols[level] = _case7_time_protocol(grid, None)
        case_specs[case] = {
            "case": case,
            "status": "ADMITTED_FOR_C_F_PRODUCTION",
            "authoritative_m": authority,
            "contract": contract,
            "c_f_time_protocols": time_protocols,
        }
    manifest: dict[str, object] = {
        "schema_version": "b3.1_selected_grid_master_manifest_v1",
        "manifest_role": "immutable_pre_run_fairness_contract",
        "phase": "B3.1 — Selected Grid-Refinement Validation",
        "frozen_before_any_new_state_evolution": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "planned_new_runs": {"case1": 0, "case8": 8, "cylinder": 6, "case7": 6},
        "prohibitions": [
            "no_case_9", "no_baseline_reselection", "no_q_aa_or_q_at_retuning", "no_external_baseline_refinement",
            "no_method_or_grid_specific_cfl", "no_positivity_floor_or_clipping", "no_fallback_flux", "no_artificial_viscosity",
            "no_iterative_tuning", "no_base_grid_rerun",
        ],
        "cases": case_specs,
    }
    root.mkdir(parents=True)
    for directory in ("case1", "case8", "cylinder", "case7", "figures", "source_data", "logs", "provenance"):
        (root / directory).mkdir()
    _write_json_new(root / "MASTER_GRID_MANIFEST.json", manifest)
    for case, spec in case_specs.items():
        _write_json_new(root / case / "grid_manifest.json", spec)
    (root / "README.md").write_text(
        "# Phase B3.1 — Selected Grid-Refinement Validation\n\n"
        "External baselines were already evaluated under common authoritative base-grid production in B2.2-B2.5.\n\n"
        "The selected refinement phase targets grid robustness of the paper's internal causal claims rather than constructing a second full external-baseline matrix.\n\n"
        "M records are read-only authorities. Only admitted C/F configurations may be newly evolved. Case 1 is retained as a protocol limit because its authoritative M profile-settled runs do not provide a common fixed physical-time/timestep sequence.\n",
        encoding="utf-8",
    )
    return manifest
