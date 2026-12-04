"""Manifest-first dispatcher for Phase B2.5 Case-7 external context runs.

The production entry point accepts only the complete frozen Case-7 protocol.
Shorter direct-Python runs are test smoke runs and cannot be scientific data.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from solver.cases.isentropic_vortex import DOMAIN, exact_fields, initial_state, locked_protocol
from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.explicit_ssprk import advance_ssprk3_step
from solver.core.finite_volume import NumericalFlux, finite_volume_rhs
from solver.diagnostics.isentropic_vortex import activation_audit, periodic_vorticity, spectral_metrics, vortex_metrics
from solver.fluxes import registry as flux_registry
from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_flux_with_diagnostics


@dataclass(frozen=True, slots=True)
class Case7Protocol:
    gamma: float = 1.4
    nx: int = 128
    ny: int = 128
    xlim: tuple[float, float] = (0.0, 10.0)
    ylim: tuple[float, float] = (0.0, 10.0)
    cfl: float = 0.1
    dt: float = 0.0014490653528474134
    steps: int = 6901
    final_time: float = 10.0
    checkpoint_steps: tuple[int, ...] = (0, 1725, 3450, 5176, 6901)
    spatial_order: int = 1
    time_integrator: str = "SSP-RK3"
    reference_mach: float = 1.973191282300403


CASE7_PROTOCOL: Final = Case7Protocol()
METHOD_IDS: Final = (
    "original", "reduced_qaa", "proposed", "roe_hh", "hlle", "hllc", "hllemcc", "ausm_plus_up", "chandrashekar_ec_ev_llf",
)
EXTERNAL_METHOD_IDS: Final = METHOD_IDS[3:]
_WORKSPACE_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_PRODUCTION_ROOT: Final = _WORKSPACE_ROOT / "baseline_production_case7_v1"
_PRE_RUN_ARTIFACTS: Final = ("PRE_RUN_RESOLVED_RECORD.json", "PRE_RUN_RESOLVED_RECORD.sha256")


@dataclass(frozen=True, slots=True)
class MethodSpec:
    method_id: str
    display_name: str
    role: str
    dispatch_source: str
    implementation_source: str
    registry_id: str | None = None
    q_aa: float | None = None
    q_at: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _external_spec(method_id: str, display_name: str) -> MethodSpec:
    metadata = flux_registry.get_metadata(method_id)
    return MethodSpec(method_id, display_name, "external_baseline", "solver.fluxes.registry.get_flux", metadata.implementation_source, registry_id=method_id)


METHOD_SPECS: Final[Mapping[str, MethodSpec]] = MappingProxyType(
    {
        "original": MethodSpec("original", "A Original", "internal_causal_A", "solver.fluxes.proposed_cross_mode.proposed_cross_mode_flux_with_diagnostics", "solver/fluxes/proposed_cross_mode.py", q_aa=13.2, q_at=0.0),
        "reduced_qaa": MethodSpec("reduced_qaa", "B Reduced-q_aa", "internal_causal_B", "solver.fluxes.proposed_cross_mode.proposed_cross_mode_flux_with_diagnostics", "solver/fluxes/proposed_cross_mode.py", q_aa=3.96, q_at=0.0),
        "proposed": MethodSpec("proposed", "D Proposed", "internal_causal_D", "solver.fluxes.proposed_cross_mode.proposed_cross_mode_flux_with_diagnostics", "solver/fluxes/proposed_cross_mode.py", q_aa=3.96, q_at=0.396),
        "roe_hh": _external_spec("roe_hh", "Roe-HH"),
        "hlle": _external_spec("hlle", "HLLE"),
        "hllc": _external_spec("hllc", "HLLC"),
        "hllemcc": _external_spec("hllemcc", "HLLEMCC"),
        "ausm_plus_up": _external_spec("ausm_plus_up", "AUSM+-up"),
        "chandrashekar_ec_ev_llf": _external_spec("chandrashekar_ec_ev_llf", "Chandrashekar KEP-ES(Rus)"),
    }
)


@dataclass(frozen=True, slots=True)
class ResolvedMethod:
    spec: MethodSpec
    flux: NumericalFlux
    config: AUSMPlusUpConfig | None
    f_a: float | None


def _frozen_protocol() -> dict[str, Any]:
    resolved = locked_protocol()
    expected = CASE7_PROTOCOL
    actual = (
        int(resolved["grid"][0]), int(resolved["grid"][1]), float(resolved["cfl"]), float(resolved["dt"]),
        int(resolved["steps"]), float(resolved["requested_final_time"]), tuple(resolved["checkpoint_steps"]),
        str(resolved["time_integrator"]), int(resolved["spatial_order"]), float(resolved["initial_maximum_mach_number"]),
    )
    required = (expected.nx, expected.ny, expected.cfl, expected.dt, expected.steps, expected.final_time, expected.checkpoint_steps, expected.time_integrator, expected.spatial_order, expected.reference_mach)
    if actual != required:
        raise RuntimeError("frozen Case-7 source no longer matches the B2.5 protocol lock")
    return resolved


def resolve_method(method_id: str) -> ResolvedMethod:
    try:
        spec = METHOD_SPECS[method_id]
    except KeyError as error:
        raise KeyError(f"unknown Case-7 method {method_id!r}; use one of {METHOD_IDS}") from error
    if spec.registry_id is None:
        assert spec.q_aa is not None and spec.q_at is not None

        def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
            return proposed_cross_mode_flux_with_diagnostics(left, right, normal, gas, q_aa=spec.q_aa, q_at=spec.q_at)[0]

        return ResolvedMethod(spec, flux, None, None)
    config = AUSMPlusUpConfig(reference_mach=CASE7_PROTOCOL.reference_mach, mode="all_speed_reference_mach") if spec.registry_id == "ausm_plus_up" else None
    return ResolvedMethod(spec, flux_registry.get_flux(spec.registry_id, config=config), config, 1.0 if config is not None else None)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    header = json.dumps({"dtype": array.dtype.str, "shape": array.shape}, separators=(",", ":")).encode()
    return _sha256_bytes(header + b"\0" + array.tobytes())


def _module_source_path(module_name: str) -> str | None:
    relative = module_name.replace(".", "/")
    for candidate in (_WORKSPACE_ROOT / f"{relative}.py", _WORKSPACE_ROOT / relative / "__init__.py"):
        if candidate.is_file():
            return candidate.relative_to(_WORKSPACE_ROOT).as_posix()
    return None


def _direct_solver_imports(relative_path: str) -> set[str]:
    tree = ast.parse((_WORKSPACE_ROOT / relative_path).read_text(encoding="utf-8"), filename=relative_path)
    dependencies: set[str] = set()
    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        for module in modules:
            if module.startswith("solver"):
                source = _module_source_path(module)
                if source is not None:
                    dependencies.add(source)
    return dependencies


def source_hash_closure() -> dict[str, str]:
    seeds = {
        "solver/experiments/baseline_case7_production.py", "solver/cases/isentropic_vortex.py", "solver/diagnostics/isentropic_vortex.py",
        "solver/core/explicit_ssprk.py", "solver/core/finite_volume.py", "solver/fluxes/registry.py",
        *(spec.implementation_source for spec in METHOD_SPECS.values()),
    }
    closure, pending = set(seeds), list(seeds)
    while pending:
        source = pending.pop()
        for dependency in _direct_solver_imports(source):
            if dependency not in closure:
                closure.add(dependency)
                pending.append(dependency)
    return {path: _sha256_bytes((_WORKSPACE_ROOT / path).read_bytes()) for path in sorted(closure)}


def _safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    return value


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _deep_freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_deep_freeze(item) for item in value)
    return value


def resolved_record_to_dict(record: Mapping[str, object]) -> dict[str, object]:
    result = _safe(record)
    assert isinstance(result, dict)
    return result


def resolve_case_record(method_id: str, output_root: str | Path) -> Mapping[str, object]:
    resolved_protocol = _frozen_protocol()
    spec = METHOD_SPECS[method_id]
    mesh, state = initial_state(gas=IdealGas(gamma=CASE7_PROTOCOL.gamma))
    hashes = source_hash_closure()
    metadata = flux_registry.get_metadata(spec.registry_id).to_dict() if spec.registry_id else None
    record: dict[str, object] = {
        "schema_version": "b2.5_case7_external_resolved_v1", "record_kind": "pre_run_resolved_case", "protocol_status": "PASS",
        "case_id": "CANONICAL_2D_ISENTROPIC_VORTEX", "method_id": method_id, "all_method_ids": METHOD_IDS,
        "protocol": asdict(CASE7_PROTOCOL), "authoritative_protocol": resolved_protocol,
        "initial_condition": {"source": "solver.cases.isentropic_vortex.initial_state", "state_shape": state.shape, "state_sha256": _sha256_array(state), "domain": DOMAIN},
        "boundaries": "periodic_x_periodic_y", "numerics": {"spatial_operator": "solver.core.finite_volume.finite_volume_rhs", "spatial_order": 1, "reconstruction": "none", "time_integrator": "solver.core.explicit_ssprk.advance_ssprk3_step", "fixed_dt": CASE7_PROTOCOL.dt, "common_timestep_protocol": "exact common dt=T/6901"},
        "method": spec.to_dict(), "external_registry_metadata": metadata,
        "ausm_plus_up": {"applicable": method_id == "ausm_plus_up", "reference_mach": CASE7_PROTOCOL.reference_mach if method_id == "ausm_plus_up" else None, "mode": "all_speed_reference_mach" if method_id == "ausm_plus_up" else None, "f_a": 1.0 if method_id == "ausm_plus_up" else None},
        "source_hashes": hashes, "method_source_hashes": {candidate: hashes[entry.implementation_source] for candidate, entry in METHOD_SPECS.items()},
        "diagnostics": {"error": "solver.diagnostics.isentropic_vortex.vortex_metrics", "vorticity_energy": "solver.diagnostics.isentropic_vortex.vortex_metrics", "spectra": "solver.diagnostics.isentropic_vortex.spectral_metrics", "activation": "solver.diagnostics.isentropic_vortex.activation_audit (A/B/D only)"},
        "prohibitions": ("fallback_flux", "state_floor_or_clipping", "adaptive_or_method_specific_cfl", "artificial_viscosity", "limiter_or_reconstruction", "parameter_scan", "method_specific_recovery"),
        "output": {"root": str(Path(output_root)), "artifacts": (*_PRE_RUN_ARTIFACTS, "checkpoints/", "source_data/", "activation/", "case_row.json")},
        "retry_policy": "no automatic retry; only an identical infrastructure retry is permitted and both records must be retained",
    }
    payload = json.dumps(_safe(record), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    record["semantic_resolved_record_sha256"] = _sha256_bytes(payload)
    return _deep_freeze(record)


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _persist_pre_run_record(root: Path, record: Mapping[str, object]) -> dict[str, str]:
    payload = (json.dumps(resolved_record_to_dict(record), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    file_sha256 = _sha256_bytes(payload)
    (root / _PRE_RUN_ARTIFACTS[0]).write_bytes(payload)
    (root / _PRE_RUN_ARTIFACTS[1]).write_text(file_sha256 + "\n", encoding="utf-8")
    return {"pre_run_resolved_record_file_sha256": file_sha256, "pre_run_resolved_record_sidecar_sha256": file_sha256}


def _prepare_output(root: str | Path) -> Path:
    path = Path(root)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Case-7 output root must be fresh and empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoints", "source_data", "activation"):
        (path / name).mkdir()
    return path


def _checkpoint_diagnostics(state: np.ndarray, initial: np.ndarray, mesh: Any, gas: IdealGas, *, method_id: str, step: int, time: float) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    metrics = vortex_metrics(state, initial, mesh, time, gas)
    primitive = conservative_to_primitive(state, gas)
    omega = periodic_vorticity(primitive[..., 1], primitive[..., 2], mesh)
    spectrum = spectral_metrics(primitive[..., 1] - 1.0, primitive[..., 2] - 1.0, omega, mesh)
    result: dict[str, object] = {"method_id": method_id, "step": step, "time": time, **metrics, **{key: value for key, value in spectrum.items() if np.isscalar(value)}}
    if method_id in ("original", "reduced_qaa", "proposed"):
        spec = METHOD_SPECS[method_id]
        assert spec.q_aa is not None and spec.q_at is not None
        activation = activation_audit(state, mesh, gas, q_aa=spec.q_aa, q_at=spec.q_at, include_isolated_rhs=(method_id == "proposed"))
        isolated = activation.pop("isolated_qat_rhs_map", None)
        result.update(activation)
        if isolated is not None:
            result["isolated_qat_rhs"] = isolated
    return result, {"state": state, "primitive": primitive, "vorticity": omega, "exact_primitive": exact_fields(mesh, time, gas)["primitive"], "wave_number": spectrum["wave_number"], "kinetic_power": spectrum["kinetic_power"], "vorticity_power": spectrum["vorticity_power"]}


def _write_checkpoint(root: Path, diagnostics: Mapping[str, object], arrays: Mapping[str, np.ndarray]) -> None:
    step = int(diagnostics["step"])
    np.savez_compressed(root / "checkpoints" / f"step_{step:06d}.npz", **arrays, step=step, time=float(diagnostics["time"]))
    reduced = {key: value for key, value in diagnostics.items() if key != "isolated_qat_rhs"}
    _write_json(root / "source_data" / f"checkpoint_{step:06d}.json", reduced)
    if "isolated_qat_rhs" in diagnostics:
        np.savez_compressed(root / "activation" / f"isolated_qat_rhs_step_{step:06d}.npz", rhs_difference=np.asarray(diagnostics["isolated_qat_rhs"]), step=step, time=float(diagnostics["time"]))


def _metric_row(metrics: Mapping[str, object] | None) -> dict[str, object]:
    metric_map = {
        "rho_L1": "density_l1", "rho_L2": "density_l2", "rho_Linf": "density_linf", "pressure_L1": "pressure_l1", "pressure_L2": "pressure_l2", "pressure_Linf": "pressure_linf", "velocity_L1": "velocity_l1", "velocity_L2": "velocity_l2", "velocity_Linf": "velocity_linf", "kinetic_energy_initial": "perturbation_kinetic_energy_initial", "kinetic_energy_final": "perturbation_kinetic_energy", "kinetic_energy_retention": "perturbation_kinetic_energy_normalized", "vorticity_initial": "exact_peak_abs_vorticity", "vorticity_final": "peak_abs_vorticity", "vorticity_retention": "peak_abs_vorticity_retention", "enstrophy_initial": "enstrophy_initial", "enstrophy_final": "enstrophy", "enstrophy_retention": "enstrophy_normalized", "vortex_center_drift": "center_error",
    }
    row = {key: None if metrics is None else metrics.get(source) for key, source in metric_map.items()}
    row.update({"rho_min": None if metrics is None else metrics.get("rho_min"), "p_min": None if metrics is None else metrics.get("p_min"), "low_k_energy": None if metrics is None else metrics.get("kinetic_low_fraction"), "mid_k_energy": None if metrics is None else metrics.get("kinetic_intermediate_fraction"), "high_k_energy": None if metrics is None else metrics.get("kinetic_high_fraction")})
    return row


def classify_run_kind(max_steps: int) -> str:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 0 <= max_steps <= CASE7_PROTOCOL.steps:
        raise ValueError(f"max_steps must be an integer in [0, {CASE7_PROTOCOL.steps}]")
    return "production" if max_steps == CASE7_PROTOCOL.steps else "smoke"


def dispatch_case7_method(method_id: str, output_root: str | Path, *, max_steps: int = CASE7_PROTOCOL.steps) -> dict[str, object]:
    run_kind = classify_run_kind(max_steps)
    prepared: Path | None = None
    row: dict[str, object] = {"method_id": method_id, "display_name": METHOD_SPECS[method_id].display_name, "role": METHOD_SPECS[method_id].role, "run_kind": run_kind, "production_result": run_kind == "production", "status": "FAILED_PROTOCOL", "protocol_status": "NOT_RESOLVED", "accepted_steps": 0, "final_time": 0.0, "failure_type": None, "retry_status": "NOT_RETRIED"}
    try:
        prepared = _prepare_output(output_root)
        gas = IdealGas(gamma=CASE7_PROTOCOL.gamma)
        mesh, initial = initial_state(gas=gas)
        record = resolve_case_record(method_id, prepared)
        row.update(_persist_pre_run_record(prepared, record))
        row["protocol_status"] = "PASS"
        np.savez_compressed(prepared / "initial_state.npz", state=initial, state_sha256=_sha256_array(initial))
        resolved = resolve_method(method_id)
        rhs: Callable[[np.ndarray], np.ndarray] = lambda candidate: finite_volume_rhs(candidate, mesh, BoundarySet.periodic(), resolved.flux, gas)
        state = np.array(initial, copy=True)
        checkpoint_steps = {step for step in CASE7_PROTOCOL.checkpoint_steps if step <= max_steps}
        latest: dict[str, object] | None = None
        for step in range(max_steps + 1):
            time = step * CASE7_PROTOCOL.dt
            if step in checkpoint_steps:
                latest, arrays = _checkpoint_diagnostics(state, initial, mesh, gas, method_id=method_id, step=step, time=time)
                _write_checkpoint(prepared, latest, arrays)
            if step == max_steps:
                break
            state = advance_ssprk3_step(state, rhs, gas, CASE7_PROTOCOL.dt, time)
            row["accepted_steps"] = step + 1
        np.savez_compressed(prepared / "final_state.npz", state=state, accepted_steps=row["accepted_steps"], method_id=method_id)
        row.update(_metric_row(latest))
        if latest is not None:
            row.update({"activation_max": latest.get("A_at_max"), "activation_integral": latest.get("A_at_int"), "D_at": latest.get("D_at"), "isolated_qat_rhs": latest.get("isolated_qat_rhs_max"), "entropy_status": "RECORDED_INTERNAL" if method_id in METHOD_IDS[:3] else "NOT_APPLICABLE_EXTERNAL", "PSD_status": "RECORDED_INTERNAL" if method_id in METHOD_IDS[:3] else None})
        else:
            row.update({"activation_max": None, "activation_integral": None, "D_at": None, "isolated_qat_rhs": None, "entropy_status": None, "PSD_status": None})
        row.update({"finite": bool(np.all(np.isfinite(state))), "status": "COMPLETED" if run_kind == "production" else "SMOKE_COMPLETED", "final_time": float(max_steps * CASE7_PROTOCOL.dt)})
    except Exception as error:
        row.update({"status": "FAILED_NUMERICAL", "failure_type": f"{type(error).__name__}: {error}", "finite": None, **_metric_row(None), "activation_max": None, "activation_integral": None, "D_at": None, "isolated_qat_rhs": None, "entropy_status": None, "PSD_status": None})
    if prepared is not None:
        _write_json(prepared / "case_row.json", row)
    return _safe(row)


def dispatch_all_case7_methods(output_root: str | Path = DEFAULT_PRODUCTION_ROOT) -> dict[str, dict[str, object]]:
    root = Path(output_root)
    allowed_pre_run = {"production_manifest.json", "production_manifest.md", "LOGS", "RAW_INFRASTRUCTURE_ATTEMPT", "RAW"}
    if root.exists() and {path.name for path in root.iterdir()} - allowed_pre_run:
        raise FileExistsError(f"Case-7 production root may contain only frozen manifests before dispatch: {root}")
    root.mkdir(parents=True, exist_ok=True)
    raw = root / "RAW"
    if raw.exists() and any(raw.iterdir()):
        raise FileExistsError(f"Case-7 RAW directory must be empty before dispatch: {raw}")
    raw.mkdir(exist_ok=True)
    return {method_id: dispatch_case7_method(method_id, raw / method_id) for method_id in METHOD_IDS}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PRODUCTION_ROOT)
    arguments = parser.parse_args(argv)
    rows = dispatch_all_case7_methods(arguments.output_root)
    return 0 if all(row["status"] == "COMPLETED" for row in rows.values()) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
