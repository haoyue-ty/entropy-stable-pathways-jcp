"""Manifest-first dispatcher for the sealed external eight-method Case-8 run.

The command-line entry point can launch only the complete frozen protocol.  The
``max_steps`` argument is intentionally a direct-Python test hook: every value
below the sealed 1912-step ceiling is labelled ``smoke`` and is never a
scientific production result.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from solver.cases.flagship_cross_modal_case8 import (
    MACH,
    MODE,
    InitialSetup,
    initial_setup,
    locked_protocol,
)
from solver.core.entropy import entropy_variables
from solver.core.euler import conservative_to_primitive, pressure
from solver.core.explicit_ssprk import advance_ssprk3_step
from solver.core.finite_volume import NumericalFlux, finite_volume_rhs
from solver.diagnostics.flagship_cross_modal_case8 import (
    fourier_amplitude,
    local_front_widths,
    spectral_content,
    transverse_kinetic_energy,
)
from solver.experiments.unbounded_variants import make_unbounded_method
from solver.fluxes import registry as flux_registry
from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig


@dataclass(frozen=True, slots=True)
class Case8Protocol:
    """Exact resolved physical protocol copied from the frozen Case-8 source."""

    gamma: float = 1.4
    mach: float = 6.0
    nx: int = 128
    ny: int = 32
    xlim: tuple[float, float] = (0.0, 1.0)
    ylim: tuple[float, float] = (0.0, 1.0)
    dt: float = 4.184100418410042e-05
    steps: int = 1912
    final_time: float = 0.08
    checkpoint_steps: tuple[int, ...] = (0, 382, 765, 1147, 1530, 1912)
    spatial_order: int = 1
    time_integrator: str = "SSP-RK3 with stage guards"


CASE8_PROTOCOL: Final = Case8Protocol()
METHOD_IDS: Final = (
    "original",
    "proposed",
    "roe_hh",
    "hlle",
    "hllc",
    "hllemcc",
    "ausm_plus_up",
    "chandrashekar_ec_ev_llf",
)
EXTERNAL_METHOD_IDS: Final = METHOD_IDS[2:]
_WORKSPACE_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_PRODUCTION_ROOT: Final = _WORKSPACE_ROOT / "baseline_production_case8_v1"
_PRE_RUN_ARTIFACTS: Final = (
    "PRE_RUN_RESOLVED_RECORD.json",
    "PRE_RUN_RESOLVED_RECORD.sha256",
)


@dataclass(frozen=True, slots=True)
class MethodSpec:
    method_id: str
    display_name: str
    dispatch_source: str
    implementation_source: str
    registry_id: str | None = None
    q_aa: float | None = None
    q_at: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _external_spec(method_id: str, display_name: str) -> MethodSpec:
    metadata = flux_registry.get_metadata(method_id)  # authoritative registry metadata
    return MethodSpec(
        method_id=method_id,
        display_name=display_name,
        dispatch_source="solver.fluxes.registry.get_flux",
        implementation_source=metadata.implementation_source,
        registry_id=method_id,
    )


METHOD_SPECS: Final[Mapping[str, MethodSpec]] = MappingProxyType(
    {
        "original": MethodSpec(
            "original", "Original", "solver.experiments.unbounded_variants.make_unbounded_method",
            "solver/fluxes/unbounded_cross_mode.py", q_aa=13.2, q_at=0.0,
        ),
        "proposed": MethodSpec(
            "proposed", "Proposed", "solver.experiments.unbounded_variants.make_unbounded_method",
            "solver/fluxes/unbounded_cross_mode.py", q_aa=3.96, q_at=0.396,
        ),
        "roe_hh": _external_spec("roe_hh", "Roe-HH"),
        "hlle": _external_spec("hlle", "HLLE"),
        "hllc": _external_spec("hllc", "HLLC"),
        "hllemcc": _external_spec("hllemcc", "HLLEMCC"),
        "ausm_plus_up": _external_spec("ausm_plus_up", "AUSM+-up"),
        "chandrashekar_ec_ev_llf": _external_spec("chandrashekar_ec_ev_llf", "Chandrashekar EC+EV-LLF"),
    }
)


@dataclass(frozen=True, slots=True)
class ResolvedMethod:
    spec: MethodSpec
    flux: NumericalFlux
    config: AUSMPlusUpConfig | None
    f_a: float | None


def _frozen_protocol() -> dict[str, Any]:
    """Read the authoritative source and fail closed if its lock changes."""

    resolved = locked_protocol()
    expected = CASE8_PROTOCOL
    actual = (
        float(resolved["physics"]["gamma"]), float(resolved["physics"]["mach"]),
        int(resolved["mesh"]["nx"]), int(resolved["mesh"]["ny"]),
        tuple(resolved["mesh"]["xlim"]), tuple(resolved["mesh"]["ylim"]),
        float(resolved["dt"]), int(resolved["steps"]), float(resolved["final_time"]),
        tuple(resolved["checkpoint_steps"]),
    )
    required = (
        expected.gamma, expected.mach, expected.nx, expected.ny, expected.xlim,
        expected.ylim, expected.dt, expected.steps, expected.final_time,
        expected.checkpoint_steps,
    )
    if actual != required:
        raise RuntimeError("frozen Case-8 source no longer matches the dispatcher protocol lock")
    return resolved


def resolve_method(method_id: str) -> ResolvedMethod:
    """Resolve only the declared internal pair or the frozen flux registry."""

    try:
        spec = METHOD_SPECS[method_id]
    except KeyError as error:
        raise KeyError(f"unknown Case-8 method {method_id!r}; use one of {METHOD_IDS}") from error
    if spec.registry_id is None:
        assert spec.q_aa is not None and spec.q_at is not None
        method = make_unbounded_method(method_id, q_aa=spec.q_aa, q_at=spec.q_at)

        def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: Any) -> np.ndarray:
            return method.flux_with_diagnostics(left, right, normal, gas)[0]

        return ResolvedMethod(spec, flux, None, None)
    config = None
    f_a = None
    if spec.registry_id == "ausm_plus_up":
        config = AUSMPlusUpConfig(reference_mach=MACH, mode="all_speed_reference_mach")
        f_a = 1.0
    return ResolvedMethod(spec, flux_registry.get_flux(spec.registry_id, config=config), config, f_a)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    header = json.dumps({"dtype": array.dtype.str, "shape": array.shape}, separators=(",", ":")).encode()
    return _sha256_bytes(header + b"\0" + array.tobytes())


def _module_source_path(module_name: str) -> str | None:
    relative = module_name.replace(".", "/")
    candidate = _WORKSPACE_ROOT / f"{relative}.py"
    if candidate.is_file():
        return candidate.relative_to(_WORKSPACE_ROOT).as_posix()
    candidate = _WORKSPACE_ROOT / relative / "__init__.py"
    return candidate.relative_to(_WORKSPACE_ROOT).as_posix() if candidate.is_file() else None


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
    """Recursively hash all local sources reached by this resolver and diagnostics."""

    seeds = {
        "solver/experiments/baseline_case8_production.py",
        "solver/cases/flagship_cross_modal_case8.py",
        "solver/diagnostics/flagship_cross_modal_case8.py",
        "solver/experiments/flagship_cross_modal_case8.py",
        "solver/core/explicit_ssprk.py",
        "solver/core/finite_volume.py",
        "solver/experiments/unbounded_variants.py",
        "solver/fluxes/registry.py",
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
    """Create a manifest-ready immutable record without evolving the state."""

    _frozen_protocol()
    spec = METHOD_SPECS[method_id]
    setup = initial_setup()
    hashes = source_hash_closure()
    metadata = flux_registry.get_metadata(spec.registry_id).to_dict() if spec.registry_id else None
    record: dict[str, object] = {
        "schema_version": "b2.3_case8_external_resolved_v1",
        "record_kind": "pre_run_resolved_case",
        "protocol_status": "PASS",
        "case_id": "case8_strong_shock_transverse_perturbation",
        "method_id": method_id,
        "all_method_ids": METHOD_IDS,
        "protocol": asdict(CASE8_PROTOCOL),
        "initial_condition": {
            "source": "solver.cases.flagship_cross_modal_case8.initial_setup",
            "sealed_corrugated_seeded_perturbation": True,
            "state_shape": setup.state.shape,
            "state_sha256": _sha256_array(setup.state),
            "rh_residual": setup.rh_residual,
        },
        "boundaries": {"x_lower": "pre-shock inflow", "x_upper": "outflow", "y": "periodic"},
        "numerics": {"spatial_operator": "solver.core.finite_volume.finite_volume_rhs", "spatial_order": 1, "reconstruction": "none", "time_integrator": "solver.core.explicit_ssprk.advance_ssprk3_step", "stage_guard": True, "fixed_dt": CASE8_PROTOCOL.dt},
        "method": spec.to_dict(),
        "external_registry_metadata": metadata,
        "ausm_plus_up": {"applicable": method_id == "ausm_plus_up", "reference_mach": MACH, "mode": "all_speed_reference_mach", "f_a": 1.0},
        "source_hashes": hashes,
        "method_source_hashes": {candidate: hashes[entry.implementation_source] for candidate, entry in METHOD_SPECS.items()},
        "diagnostics": {"front_detector": "solver.diagnostics.flagship_cross_modal_case8.local_front_widths", "seeded_harmonic_high_k": "frozen Case-8 MODE=4 spectral_content definitions", "entropy_scope": "common realized-state Tadmor residual when finite and computable; not a formal entropy-stability proof"},
        "prohibitions": ("fallback_flux", "rusanov_comparator", "state_floor_or_clipping", "adaptive_or_method_specific_cfl", "artificial_viscosity", "reconstruction", "sensor_tuning", "method_specific_recovery"),
        "output": {"root": str(Path(output_root)), "layout": "baseline_production_case8_v1/RAW/<method_id>/", "artifacts": (*_PRE_RUN_ARTIFACTS, "checkpoints/", "source_data/", "case_row.json")},
        "retry_policy": "no automatic retry; infrastructure retries require the unchanged pre-run record hash",
    }
    payload = json.dumps(_safe(record), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    record["semantic_resolved_record_sha256"] = _sha256_bytes(payload)
    return _deep_freeze(record)


def _persist_pre_run_record(root: Path, record: Mapping[str, object]) -> dict[str, str]:
    """Persist the record and return the SHA-256 of its serialized bytes."""

    payload = (json.dumps(resolved_record_to_dict(record), indent=2, allow_nan=False) + "\n").encode("utf-8")
    file_sha256 = _sha256_bytes(payload)
    (root / _PRE_RUN_ARTIFACTS[0]).write_bytes(payload)
    (root / _PRE_RUN_ARTIFACTS[1]).write_text(file_sha256 + "\n", encoding="utf-8")
    return {
        "pre_run_resolved_record_file_sha256": file_sha256,
        "pre_run_resolved_record_sidecar_sha256": file_sha256,
    }


def _prepare_output(root: str | Path) -> Path:
    path = Path(root)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Case-8 output root must be fresh and empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    (path / "checkpoints").mkdir()
    (path / "source_data").mkdir()
    return path


_UNAVAILABLE_DIAGNOSTICS: Final = {
    "diagnostics_available": False,
    "front_width_mean": None,
    "front_width_median": None,
    "front_width_min": None,
    "front_width_max": None,
    "front_width_std": None,
    "front_position_mean": None,
    "front_rms": None,
    "front_seeded_amplitude": None,
    "front_generated_harmonic_2": None,
    "front_generated_harmonic_3": None,
    "front_high_k_energy": None,
    "front_high_k_fraction": None,
    "transverse_seeded_amplitude": None,
    "transverse_generated_harmonic_2": None,
    "transverse_high_k_energy": None,
    "transverse_high_k_fraction": None,
    "transverse_kinetic_energy": None,
    "pressure_tv_excess": None,
    "density_tv_excess": None,
    "pressure_overshoot": None,
    "pressure_undershoot": None,
    "density_overshoot": None,
    "density_undershoot": None,
    "entropy_status": "NOT_EVALUATED",
    "common_entropy_residual": None,
    "entropy_interface_count": 0,
    "entropy_violation_count": None,
    "formal_entropy_stability_claim": "NONE_FROM_THIS_DIAGNOSTIC",
}


def _error_text(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _failure_category(phase: str, error: Exception) -> tuple[str, str]:
    """Return an explicit status/category without confusing failed phases."""

    if phase == "pre_run_resolution":
        return "FAILED_PROTOCOL", "protocol"
    if phase in {"method_resolution", "initial_setup"}:
        return "FAILED_IMPLEMENTATION", "implementation"
    if phase in {"output_preparation", "pre_run_sidecar", "initial_evidence", "checkpoint_artifact", "final_state_artifact"} or isinstance(error, OSError):
        return "FAILED_INFRASTRUCTURE", "infrastructure"
    return "FAILED_NUMERICAL", "numerical"


def _failure_root(requested_root: str | Path, prepared_root: Path | None) -> Path | None:
    """Choose a writable fallback without touching a nonempty requested root."""

    target = prepared_root if prepared_root is not None else Path(requested_root)
    candidate = target.parent / f"{target.name}.case8_failure"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except OSError:
        return None


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.write_text(json.dumps(_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _persist_case_row(
    *,
    requested_root: str | Path,
    prepared_root: Path | None,
    row: dict[str, object],
    artifact_failures: list[str],
) -> dict[str, object]:
    """Best-effort ordered row persistence that never hides write failures."""

    candidates: list[Path] = []
    if prepared_root is not None:
        candidates.append(prepared_root)
    else:
        fallback = _failure_root(requested_root, prepared_root)
        if fallback is not None:
            candidates.append(fallback)
    for index, directory in enumerate(candidates):
        try:
            row["artifact_failures"] = list(artifact_failures)
            row["case_row_path"] = str(directory / "case_row.json")
            row["case_row_persistence"] = "PERSISTED"
            _write_json(directory / "case_row.json", row)
            return _safe(row)
        except Exception as error:
            artifact_failures.append(_error_text(error))
            if index == 0:
                fallback = _failure_root(requested_root, prepared_root)
                if fallback is not None and fallback not in candidates:
                    candidates.append(fallback)
    row["artifact_failures"] = list(artifact_failures)
    row["case_row_path"] = None
    row["case_row_persistence"] = "FAILED_NO_WRITABLE_LOCATION"
    return _safe(row)


def _write_initial_evidence(root: Path, state: np.ndarray, setup: InitialSetup) -> None:
    """Write flux-independent raw evidence before method resolution."""

    np.savez_compressed(
        root / "initial_state.npz",
        state=state,
        y=setup.y,
        state_sha256=np.asarray(_sha256_array(state)),
    )
    np.savez_compressed(
        root / "checkpoints" / "step_000000.npz",
        conservative_state=state,
        step=np.asarray(0),
        time=np.asarray(0.0),
        evidence_kind=np.asarray("raw_initial_state_before_method_resolution"),
    )
    _write_json(
        root / "source_data" / "initial_state.json",
        {
            "state_sha256": _sha256_array(state),
            "state_shape": state.shape,
            "time": 0.0,
            "diagnostics_status": "UNAVAILABLE_METHOD_RESOLUTION",
            "source": "solver.cases.flagship_cross_modal_case8.initial_setup",
        },
    )


def _write_final_state(root: Path, state: np.ndarray, *, accepted_steps: int, method_id: str) -> None:
    np.savez_compressed(
        root / "final_state.npz",
        state=state,
        accepted_steps=np.asarray(accepted_steps),
        time=np.asarray(accepted_steps * CASE8_PROTOCOL.dt),
        method_id=np.asarray(method_id),
    )


def _state_audit(state: np.ndarray, setup: InitialSetup) -> tuple[bool, float, float]:
    finite = bool(np.all(np.isfinite(state)))
    rho_min = float(np.min(state[..., 0])) if state.size else float("nan")
    p_min = float("nan")
    if finite and rho_min > 0.0:
        try:
            p_min = float(np.min(pressure(state, setup.gas)))
        except (ValueError, FloatingPointError):
            pass
    return finite, rho_min, p_min


def _nan_stat(values: np.ndarray, operation: Callable[[np.ndarray], float]) -> float:
    valid = np.asarray(values, dtype=float)
    valid = valid[np.isfinite(valid)]
    return float(operation(valid)) if valid.size else float("nan")


def common_entropy_residual(state: np.ndarray, setup: InitialSetup, flux: NumericalFlux) -> dict[str, object]:
    """Apply the same realized-state Tadmor residual to every selected flux.

    It is a diagnostic only.  A numerical residual cannot establish formal
    entropy stability for a flux family.
    """

    finite, rho_min, p_min = _state_audit(state, setup)
    if not (finite and rho_min > 0.0 and p_min > 0.0):
        return {"entropy_status": "NOT_EVALUATED_NONPHYSICAL_STATE", "common_entropy_residual": None, "entropy_interface_count": 0, "entropy_violation_count": None, "formal_entropy_stability_claim": "NONE_FROM_THIS_DIAGNOSTIC"}
    try:
        total: list[np.ndarray] = []
        for left, right, normal, component in (
            (state[:, :-1], state[:, 1:], np.array([1.0, 0.0]), 1),
            (state[:-1, :], state[1:, :], np.array([0.0, 1.0]), 2),
        ):
            numerical_flux = np.asarray(flux(left, right, normal, setup.gas), dtype=float)
            jump = entropy_variables(right, setup.gas) - entropy_variables(left, setup.gas)
            primitive_left = conservative_to_primitive(left, setup.gas)
            primitive_right = conservative_to_primitive(right, setup.gas)
            potential_jump = primitive_right[..., 0] * primitive_right[..., component] - primitive_left[..., 0] * primitive_left[..., component]
            total.append(-np.einsum("...i,...i->...", jump, numerical_flux) + potential_jump)
        residual = np.concatenate([item.ravel() for item in total])
        if not np.all(np.isfinite(residual)):
            raise ValueError("nonfinite common entropy residual")
        violations = int(np.count_nonzero(residual < -1.0e-12))
        return {"entropy_status": "COMMON_TADMOR_PASS" if violations == 0 else "COMMON_TADMOR_VIOLATION", "common_entropy_residual": float(np.sum(residual)), "minimum_common_entropy_residual": float(np.min(residual)), "entropy_interface_count": int(residual.size), "entropy_violation_count": violations, "formal_entropy_stability_claim": "NONE_FROM_THIS_DIAGNOSTIC"}
    except Exception as error:
        return {"entropy_status": "NOT_COMPUTABLE", "common_entropy_residual": None, "entropy_unavailable_reason": f"{type(error).__name__}: {error}", "entropy_interface_count": 0, "entropy_violation_count": None, "formal_entropy_stability_claim": "NONE_FROM_THIS_DIAGNOSTIC"}


def checkpoint_diagnostics(state: np.ndarray, setup: InitialSetup, flux: NumericalFlux, *, step: int, time: float) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Persistable common Case-8 fields, using the corrected local front detector."""

    finite, rho_min, p_min = _state_audit(state, setup)
    base: dict[str, object] = {"step": int(step), "time": float(time), "finite": finite, "rho_min": rho_min, "p_min": p_min}
    if not (finite and rho_min > 0.0 and p_min > 0.0):
        return ({**base, "diagnostics_available": False, **common_entropy_residual(state, setup, flux)}, {})
    primitive = conservative_to_primitive(state, setup.gas)
    p = pressure(state, setup.gas)
    fronts = local_front_widths(p, setup)
    front_spectrum = spectral_content(fronts["front_displacement"], setup.y, mode=MODE)
    x = setup.mesh.xlim[0] + (np.arange(setup.mesh.nx) + 0.5) * setup.mesh.dx
    zone = np.abs(x[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08
    transverse = np.mean(primitive[..., 2] * zone, axis=1)
    transverse_spectrum = spectral_content(transverse, setup.y, mode=MODE)
    p_low, p_high = sorted((float(setup.pre[3]), float(setup.post[3])))
    rho_low, rho_high = sorted((float(setup.pre[0]), float(setup.post[0])))
    metrics = {
        **base, "diagnostics_available": True,
        "front_width_mean": _nan_stat(fronts["width"], np.mean), "front_width_median": _nan_stat(fronts["width"], np.median),
        "front_width_min": _nan_stat(fronts["width"], np.min), "front_width_max": _nan_stat(fronts["width"], np.max), "front_width_std": _nan_stat(fronts["width"], np.std),
        "front_position_mean": _nan_stat(fronts["front"], np.mean), "front_rms": _nan_stat(fronts["front_displacement"], lambda values: np.sqrt(np.mean(values * values))),
        "front_seeded_amplitude": front_spectrum["seeded_amplitude"], "front_generated_harmonic_2": fourier_amplitude(fronts["front_displacement"], setup.y, 2 * MODE), "front_generated_harmonic_3": fourier_amplitude(fronts["front_displacement"], setup.y, 3 * MODE), "front_high_k_energy": front_spectrum["high_k_energy"], "front_high_k_fraction": front_spectrum["high_k_fraction"],
        "transverse_seeded_amplitude": transverse_spectrum["seeded_amplitude"], "transverse_generated_harmonic_2": fourier_amplitude(transverse, setup.y, 2 * MODE), "transverse_high_k_energy": transverse_spectrum["high_k_energy"], "transverse_high_k_fraction": transverse_spectrum["high_k_fraction"], "transverse_kinetic_energy": transverse_kinetic_energy(state, setup),
        "pressure_tv_excess": max(float(np.mean(np.sum(np.abs(np.diff(p, axis=1)), axis=1)) / (p_high - p_low)) - 1.0, 0.0), "density_tv_excess": max(float(np.mean(np.sum(np.abs(np.diff(state[..., 0], axis=1)), axis=1)) / (rho_high - rho_low)) - 1.0, 0.0),
        "pressure_overshoot": max(float(np.max(p)) - p_high, 0.0) / (p_high - p_low), "pressure_undershoot": max(p_low - float(np.min(p)), 0.0) / (p_high - p_low), "density_overshoot": max(float(np.max(state[..., 0])) - rho_high, 0.0) / (rho_high - rho_low), "density_undershoot": max(rho_low - float(np.min(state[..., 0])), 0.0) / (rho_high - rho_low),
        **common_entropy_residual(state, setup, flux),
    }
    arrays = {"conservative_state": state, "primitive": primitive, "density": primitive[..., 0], "pressure": p, "front": fronts["front"], "width": fronts["width"], "front_displacement": fronts["front_displacement"], "front_modes": front_spectrum["modes"], "front_amplitude": front_spectrum["amplitude"], "front_energy": front_spectrum["energy"], "transverse_modes": transverse_spectrum["modes"], "transverse_amplitude": transverse_spectrum["amplitude"], "transverse_energy": transverse_spectrum["energy"]}
    return metrics, arrays


def _write_checkpoint(root: Path, state: np.ndarray, diagnostics: Mapping[str, object], arrays: Mapping[str, np.ndarray]) -> None:
    step = int(diagnostics["step"])
    np.savez_compressed(root / "checkpoints" / f"step_{step:06d}.npz", **arrays, step=np.asarray(step), time=np.asarray(diagnostics["time"]))
    spectrum = {key: value for key, value in arrays.items() if key.endswith(("modes", "amplitude", "energy"))}
    np.savez_compressed(root / "source_data" / f"spectra_step_{step:06d}.npz", **spectrum, step=np.asarray(step), time=np.asarray(diagnostics["time"]))
    with (root / "source_data" / "checkpoint_metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_safe(diagnostics), allow_nan=False) + "\n")


def _validated_step_limit(max_steps: int) -> int:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 0 <= max_steps <= CASE8_PROTOCOL.steps:
        raise ValueError(f"max_steps must be an integer between 0 and {CASE8_PROTOCOL.steps}")
    return max_steps


def classify_run_kind(max_steps: int) -> str:
    return "production" if _validated_step_limit(max_steps) == CASE8_PROTOCOL.steps else "smoke"


def dispatch_case8_method(method_id: str, output_root: str | Path, *, max_steps: int = CASE8_PROTOCOL.steps) -> dict[str, object]:
    """Run one method, retaining the manifest and a row for every outcome."""

    root: Path | None = None
    setup: InitialSetup | None = None
    state: np.ndarray | None = None
    record: Mapping[str, object] | None = None
    resolved: ResolvedMethod | None = None
    artifact_failures: list[str] = []
    accepted_steps = rejected_steps = rhs_calls = flux_calls = 0
    rhs_seconds = loop_seconds = 0.0
    requested_steps: int | None = None
    run_kind = "unresolved"
    last_metrics: dict[str, object] = {}
    pre_run_hashes: dict[str, str | None] = {
        "pre_run_resolved_record_file_sha256": None,
        "pre_run_resolved_record_sidecar_sha256": None,
    }

    def finish(
        *,
        status: str,
        category: str,
        exception: str | None,
        diagnostics_status: str,
    ) -> dict[str, object]:
        nonlocal artifact_failures
        finite, rho_min, p_min = (False, None, None)
        if setup is not None and state is not None:
            finite_value, rho_value, p_value = _state_audit(state, setup)
            finite, rho_min, p_min = finite_value, rho_value, p_value
            if root is not None:
                try:
                    _write_final_state(root, state, accepted_steps=accepted_steps, method_id=method_id)
                except Exception as error:
                    artifact_failures.append(_error_text(error))
                    if status in {"SMOKE_COMPLETED", "COMPLETED"}:
                        status, category = _failure_category("final_state_artifact", error)
                        exception = _error_text(error)
        method_spec = METHOD_SPECS.get(method_id)
        row: dict[str, object] = {
            "schema_version": "b2.3_case8_external_row_v1",
            "case_id": "case8_strong_shock_transverse_perturbation",
            "method_id": method_id,
            "run_kind": run_kind,
            "requested_max_steps": requested_steps,
            "production_result": run_kind == "production",
            "status": status,
            "failure_category": category if status.startswith("FAILED") else None,
            "protocol_status": record["protocol_status"] if record is not None else ("FAIL" if category == "protocol" else "NOT_RESOLVED"),
            "semantic_resolved_record_sha256": record.get("semantic_resolved_record_sha256") if record is not None else None,
            **pre_run_hashes,
            "exception": exception,
            "accepted_steps": accepted_steps,
            "rejected_steps": rejected_steps,
            "rhs_calls": rhs_calls,
            "flux_calls": flux_calls,
            "rhs_flux_seconds": rhs_seconds,
            "numerical_loop_seconds": loop_seconds,
            "fixed_dt": CASE8_PROTOCOL.dt,
            "fixed_protocol_steps": CASE8_PROTOCOL.steps,
            "method_spec": method_spec.to_dict() if method_spec is not None else None,
            "method_config": None if resolved is None or resolved.config is None else {"reference_mach": resolved.config.reference_mach, "mode": resolved.config.mode, "f_a": resolved.f_a},
            "recovery_policy": "none: no fallback, clipping, floors, adaptive CFL, viscosity, reconstruction, sensor tuning, or method-specific recovery",
            "retry_policy": "no automatic retry; infrastructure retries require unchanged pre-run record hash",
            "finite": finite,
            "rho_min": rho_min,
            "p_min": p_min,
            "diagnostics_status": diagnostics_status,
            **_UNAVAILABLE_DIAGNOSTICS,
            **last_metrics,
        }
        return _persist_case_row(
            requested_root=output_root,
            prepared_root=root,
            row=row,
            artifact_failures=artifact_failures,
        )

    try:
        requested_steps = _validated_step_limit(max_steps)
        run_kind = classify_run_kind(requested_steps)
    except Exception as error:
        status, category = _failure_category("protocol_validation", error)
        return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="UNAVAILABLE_PROTOCOL_VALIDATION")
    try:
        root = _prepare_output(output_root)
    except Exception as error:
        status, category = _failure_category("output_preparation", error)
        return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="UNAVAILABLE_OUTPUT_PREPARATION")
    try:
        setup = initial_setup()
        state = np.array(setup.state, copy=True)
    except Exception as error:
        status, category = _failure_category("initial_setup", error)
        return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="UNAVAILABLE_INITIAL_SETUP")
    try:
        _write_initial_evidence(root, state, setup)
    except Exception as error:
        artifact_failures.append(_error_text(error))
        status, category = _failure_category("initial_evidence", error)
        return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="UNAVAILABLE_INITIAL_EVIDENCE")
    try:
        record = resolve_case_record(method_id, root)
    except Exception as error:
        status, category = _failure_category("pre_run_resolution", error)
        return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="UNAVAILABLE_PRE_RUN_RESOLUTION")
    try:
        pre_run_hashes = _persist_pre_run_record(root, record)  # before method resolution/evolution
    except Exception as error:
        artifact_failures.append(_error_text(error))
        status, category = _failure_category("pre_run_sidecar", error)
        return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="UNAVAILABLE_PRE_RUN_SIDECAR")
    try:
        resolved = resolve_method(method_id)
    except Exception as error:
        status, category = _failure_category("method_resolution", error)
        return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="UNAVAILABLE_METHOD_RESOLUTION")

    def counted_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: Any) -> np.ndarray:
        nonlocal flux_calls
        flux_calls += 1
        return resolved.flux(left, right, normal, gas)

    def rhs(candidate: np.ndarray) -> np.ndarray:
        nonlocal rhs_calls, rhs_seconds
        rhs_calls += 1
        started = perf_counter()
        try:
            return finite_volume_rhs(candidate, setup.mesh, setup.boundaries, counted_flux, setup.gas)
        finally:
            rhs_seconds += perf_counter() - started

    checkpoint_steps = set(CASE8_PROTOCOL.checkpoint_steps)
    for step in range(requested_steps + 1):
        if step in checkpoint_steps or step == requested_steps:
            try:
                metrics, arrays = checkpoint_diagnostics(
                    state,
                    setup,
                    resolved.flux,
                    step=step,
                    time=step * CASE8_PROTOCOL.dt,
                )
            except Exception as error:
                status, category = _failure_category("checkpoint_diagnostics", error)
                return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="FAILED_CHECKPOINT_DIAGNOSTICS")
            try:
                _write_checkpoint(root, state, metrics, arrays)
            except Exception as error:
                artifact_failures.append(_error_text(error))
                status, category = _failure_category("checkpoint_artifact", error)
                return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="FAILED_INITIAL_CHECKPOINT" if step == 0 else "FAILED_CHECKPOINT_ARTIFACT")
            last_metrics = metrics
        if step == requested_steps:
            break
        started = perf_counter()
        try:
            state = advance_ssprk3_step(state, rhs, setup.gas, CASE8_PROTOCOL.dt, step * CASE8_PROTOCOL.dt)
            accepted_steps += 1
        except Exception as error:
            status, category = _failure_category("evolution", error)
            return finish(status=status, category=category, exception=_error_text(error), diagnostics_status="AVAILABLE" if last_metrics else "FAILED_INITIAL_EVOLUTION")
        finally:
            loop_seconds += perf_counter() - started
    return finish(
        status="SMOKE_COMPLETED" if run_kind == "smoke" else "COMPLETED",
        category="none",
        exception=None,
        diagnostics_status="AVAILABLE",
    )


run_case8_method = dispatch_case8_method


def dispatch_all_case8_methods(output_root: str | Path = DEFAULT_PRODUCTION_ROOT) -> dict[str, dict[str, object]]:
    """Launch all eight full physical cases in the required RAW layout."""

    root = Path(output_root) / "RAW"
    root.mkdir(parents=True, exist_ok=True)
    return {method_id: dispatch_case8_method(method_id, root / method_id) for method_id in METHOD_IDS}


def case_exit_code(row: Mapping[str, object]) -> int:
    return 1 if str(row.get("status", "")).startswith("FAILED") or row.get("finite") is not True or row.get("protocol_status") != "PASS" else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Execute only the full fixed protocol; no CLI option changes scientific constants."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_PRODUCTION_ROOT)
    parser.add_argument("--method", choices=METHOD_IDS)
    arguments = parser.parse_args(argv)
    if not arguments.execute:
        parser.error("production execution requires explicit --execute")
    if arguments.method is None:
        parser.error("production execution requires explicit --method")
    row = dispatch_case8_method(arguments.method, arguments.output / "RAW" / arguments.method)
    return case_exit_code(row)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
