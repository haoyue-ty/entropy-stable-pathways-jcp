"""Reviewed-only production dispatcher for the sealed B2.2 Case-1 runs.

The production default is the complete 100,000 accepted-step ceiling.  A
smaller ``max_steps`` is accepted only so tests and pre-production reviews can
perform zero/one-step smoke runs without launching the production workload.

For AUSM+-up, ``reference_mach`` is the Case-1 upstream Mach and the mode is
``all_speed_reference_mach``.  At both sealed Mach numbers (3 and 10),
``M_o^2=min(1,max(Mbar^2,M_inf^2))=1`` and therefore ``f_a=M_o(2-M_o)=1``.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    pressure,
    primitive_to_conservative,
    sound_speed,
)
from solver.core.entropy import entropy_variables
from solver.core.finite_volume import NumericalFlux, finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.positivity_ssprk import backtrack_ssprk3_step
from solver.diagnostics.steady_normal_shock import (
    dimensionless_shock_metrics,
    normal_shock_reference_scales,
)
from solver.experiments.profile_settled_case1_qaa_screening import (
    profile_settlement_qualifies,
)
from solver.experiments.unbounded_variants import make_unbounded_method
from solver.fluxes import registry as flux_registry
from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig


@dataclass(frozen=True, slots=True)
class Case1Protocol:
    """Manifest-ready declaration of the sealed Case-1 run protocol."""

    gamma: float = 1.4
    xlim: tuple[float, float] = (0.0, 1.0)
    nx: int = 200
    ny: int = 1
    shock_location: float = 0.5
    x_lower_boundary: str = "inflow"
    x_upper_boundary: str = "inflow"
    y_lower_boundary: str = "periodic"
    y_upper_boundary: str = "periodic"
    spatial_operator: str = "first_order_finite_volume_rhs"
    time_integrator: str = "SSP-RK3 with generic positivity backtracking"
    nominal_cfl: float = 0.05
    checkpoint_interval: int = 100
    comparison_lag_checkpoints: int = 10
    profile_streak_required: int = 3
    max_steps: int = 100_000


CASE1_PROTOCOL: Final = Case1Protocol()
GAMMA: Final = CASE1_PROTOCOL.gamma
NX: Final = CASE1_PROTOCOL.nx
NY: Final = CASE1_PROTOCOL.ny
NOMINAL_CFL: Final = CASE1_PROTOCOL.nominal_cfl
CHECKPOINT_INTERVAL: Final = CASE1_PROTOCOL.checkpoint_interval
COMPARISON_LAG_RECORDS: Final = CASE1_PROTOCOL.comparison_lag_checkpoints
PROFILE_STREAK_REQUIRED: Final = CASE1_PROTOCOL.profile_streak_required
MAIN_MAX_STEPS: Final = CASE1_PROTOCOL.max_steps
MACH_VALUES: Final = (3.0, 10.0)


@dataclass(frozen=True, slots=True)
class MethodSpec:
    """One immutable dispatch entry shared by inspection and execution."""

    method_id: str
    display_name: str
    dispatch_source: str
    implementation_source: str
    registry_id: str | None = None
    q_aa: float | None = None
    q_at: float | None = None
    ausm_mode: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_UNBOUNDED_DISPATCH = "solver.experiments.unbounded_variants.make_unbounded_method"
_UNBOUNDED_IMPLEMENTATION = "solver/fluxes/unbounded_cross_mode.py"
_REGISTRY_DISPATCH = "solver.fluxes.registry.get_flux"


def _external_spec(method_id: str, display_name: str, source: str) -> MethodSpec:
    return MethodSpec(
        method_id=method_id,
        display_name=display_name,
        dispatch_source=_REGISTRY_DISPATCH,
        implementation_source=source,
        registry_id=method_id,
        ausm_mode="all_speed_reference_mach" if method_id == "ausm_plus_up" else None,
    )


METHOD_SPECS: Final[Mapping[str, MethodSpec]] = MappingProxyType(
    {
        "original": MethodSpec(
            method_id="original",
            display_name="Original",
            dispatch_source=_UNBOUNDED_DISPATCH,
            implementation_source=_UNBOUNDED_IMPLEMENTATION,
            q_aa=13.2,
            q_at=0.0,
        ),
        "proposed": MethodSpec(
            method_id="proposed",
            display_name="Proposed",
            dispatch_source=_UNBOUNDED_DISPATCH,
            implementation_source=_UNBOUNDED_IMPLEMENTATION,
            q_aa=3.96,
            q_at=0.396,
        ),
        "roe_hh": _external_spec("roe_hh", "Roe-HH", "solver/fluxes/roe.py"),
        "hlle": _external_spec("hlle", "HLLE", "solver/fluxes/hlle.py"),
        "hllc": _external_spec("hllc", "HLLC", "solver/fluxes/hllc.py"),
        "hllemcc": _external_spec("hllemcc", "HLLEMCC", "solver/fluxes/hllemcc.py"),
        "ausm_plus_up": _external_spec(
            "ausm_plus_up", "AUSM+-up", "solver/fluxes/ausm_plus_up.py"
        ),
        "chandrashekar_ec_ev_llf": _external_spec(
            "chandrashekar_ec_ev_llf",
            "Chandrashekar EC+EV-LLF",
            "solver/fluxes/chandrashekar_es.py",
        ),
    }
)
METHOD_IDS: Final = tuple(METHOD_SPECS)
_WORKSPACE_ROOT: Final = Path(__file__).resolve().parents[2]
_PRE_RUN_ARTIFACTS: Final = (
    "PRE_RUN_RESOLVED_RECORD.json",
    "PRE_RUN_RESOLVED_RECORD.sha256",
)
_RAW_ARTIFACTS: Final = (
    *_PRE_RUN_ARTIFACTS,
    "final_state.npz",
    "final_profile.csv",
    "checkpoints.jsonl",
    "case_row.json",
)
_COST_FIELDS: Final = (
    "rhs_flux_seconds",
    "accepted_steps",
    "numerical_loop_seconds",
    "flux_calls",
)


@dataclass(frozen=True, slots=True)
class ResolvedMethod:
    """A method specification bound to its numerical flux for one Mach."""

    spec: MethodSpec
    flux: NumericalFlux
    config: AUSMPlusUpConfig | None
    high_mach_f_a: float | None


@dataclass(frozen=True, slots=True)
class Case1Setup:
    """The method-independent stationary Rankine--Hugoniot initial state."""

    mach: float
    gas: IdealGas
    mesh: CartesianMesh
    boundaries: BoundarySet
    upstream: np.ndarray
    downstream: np.ndarray
    x: np.ndarray
    state: np.ndarray


def _validated_mach(mach: float) -> float:
    value = float(mach)
    if value not in MACH_VALUES:
        raise ValueError(f"Case-1 production Mach must be one of {MACH_VALUES}")
    return value


def resolve_method(method_id: str, mach: float) -> ResolvedMethod:
    """Resolve exactly one of the eight method IDs through its declared path."""

    try:
        spec = METHOD_SPECS[method_id]
    except KeyError as error:
        raise KeyError(f"unknown Case-1 method {method_id!r}; use one of {METHOD_IDS}") from error
    mach = _validated_mach(mach)
    if spec.registry_id is None:
        assert spec.q_aa is not None and spec.q_at is not None
        method = make_unbounded_method(spec.method_id, q_aa=spec.q_aa, q_at=spec.q_at)

        def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
            return method.flux_with_diagnostics(left, right, normal, gas)[0]

        return ResolvedMethod(spec=spec, flux=flux, config=None, high_mach_f_a=None)

    config = None
    high_mach_f_a = None
    if spec.registry_id == "ausm_plus_up":
        config = AUSMPlusUpConfig(
            reference_mach=mach,
            mode="all_speed_reference_mach",
        )
        high_mach_f_a = 1.0
    flux = flux_registry.get_flux(spec.registry_id, config=config)
    return ResolvedMethod(
        spec=spec,
        flux=flux,
        config=config,
        high_mach_f_a=high_mach_f_a,
    )


def build_initial_case(mach: float) -> Case1Setup:
    """Construct the sealed Cartesian initial state independently of method."""

    mach = _validated_mach(mach)
    gas = IdealGas(gamma=GAMMA)
    mesh = CartesianMesh(nx=NX, ny=NY)
    upstream, downstream = normal_shock_states(mach, gas)
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    primitive = np.where(
        (x < CASE1_PROTOCOL.shock_location)[:, None], upstream, downstream
    )[None, ...]
    state = primitive_to_conservative(primitive, gas)
    boundaries = BoundarySet(
        Boundary("inflow", upstream),
        Boundary("inflow", downstream),
        Boundary("periodic"),
        Boundary("periodic"),
    )
    return Case1Setup(
        mach=mach,
        gas=gas,
        mesh=mesh,
        boundaries=boundaries,
        upstream=upstream,
        downstream=downstream,
        x=x,
        state=state,
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(relative_path: str) -> str:
    return _sha256_bytes((_WORKSPACE_ROOT / relative_path).read_bytes())


def _sha256_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    header = json.dumps(
        {"dtype": array.dtype.str, "shape": array.shape},
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256_bytes(header + b"\0" + array.tobytes())


def _sha256_function(function: Callable[..., object]) -> str:
    return _sha256_bytes(inspect.getsource(function).encode("utf-8"))


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _deep_freeze(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(item) for item in value)
    return value


def resolved_record_to_dict(record: Mapping[str, object]) -> dict[str, object]:
    """Return a mutable, JSON-ready copy of an immutable resolved record."""

    converted = _json_safe(record)
    assert isinstance(converted, dict)
    return converted


def _module_source_path(module_name: str) -> str | None:
    relative = module_name.replace(".", "/")
    module_path = _WORKSPACE_ROOT / f"{relative}.py"
    if module_path.is_file():
        return module_path.relative_to(_WORKSPACE_ROOT).as_posix()
    package_path = _WORKSPACE_ROOT / relative / "__init__.py"
    if package_path.is_file():
        return package_path.relative_to(_WORKSPACE_ROOT).as_posix()
    return None


def _direct_solver_imports(relative_path: str) -> set[str]:
    """Return local Python sources directly imported by ``relative_path``."""

    source_path = _WORKSPACE_ROOT / relative_path
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=relative_path)
    dependencies: set[str] = set()
    for node in ast.walk(tree):
        module_names: list[str] = []
        if isinstance(node, ast.Import):
            module_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            module_names.append(node.module)
            module_names.extend(f"{node.module}.{alias.name}" for alias in node.names)
        for module_name in module_names:
            if not module_name.startswith("solver"):
                continue
            dependency = _module_source_path(module_name)
            if dependency is not None:
                dependencies.add(dependency)
    return dependencies


def _source_hashes() -> dict[str, str]:
    seed_paths = (
        "solver/experiments/baseline_case1_production.py",
        "solver/cases/normal_shock.py",
        "solver/core/boundary.py",
        "solver/core/entropy.py",
        "solver/core/euler.py",
        "solver/core/finite_volume.py",
        "solver/core/mesh.py",
        "solver/core/positivity_ssprk.py",
        "solver/diagnostics/steady_normal_shock.py",
        "solver/experiments/profile_settled_case1_qaa_screening.py",
        "solver/experiments/unbounded_variants.py",
        "solver/fluxes/common.py",
        "solver/fluxes/proposed_cross_mode.py",
        "solver/fluxes/registry.py",
        "solver/fluxes/rusanov.py",
        "solver/fluxes/sos_v4.py",
    )
    method_paths = tuple(
        dict.fromkeys(spec.implementation_source for spec in METHOD_SPECS.values())
    )
    closure = set((*seed_paths, *method_paths))
    pending = list(closure)
    while pending:
        source = pending.pop()
        for dependency in _direct_solver_imports(source):
            if dependency not in closure:
                closure.add(dependency)
                pending.append(dependency)
    return {path: _sha256_file(path) for path in sorted(closure)}


def resolve_case_record(
    method_id: str,
    mach: float,
    output_root: str | Path,
) -> Mapping[str, object]:
    """Return the complete, deeply immutable B2.2 pre-run record.

    This function performs no time integration and creates no files.  A caller
    can serialize :func:`resolved_record_to_dict` before authorizing a run.
    """

    mach = _validated_mach(mach)
    try:
        spec = METHOD_SPECS[method_id]
    except KeyError as error:
        raise KeyError(f"unknown Case-1 method {method_id!r}; use one of {METHOD_IDS}") from error
    setup = build_initial_case(mach)
    source_hashes = _source_hashes()
    method_source_hashes = {
        candidate_id: source_hashes[candidate.implementation_source]
        for candidate_id, candidate in METHOD_SPECS.items()
    }
    boundary_payload = {
        "kinds": ("inflow", "inflow", "periodic", "periodic"),
        "x_lower_primitive": setup.upstream.tolist(),
        "x_upper_primitive": setup.downstream.tolist(),
    }
    boundary_sha256 = _sha256_bytes(
        json.dumps(boundary_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    record: dict[str, object] = {
        "schema_version": "b2.2_case1_resolved_v1",
        "record_kind": "pre_run_resolved_case",
        "protocol_status": "PASS",
        "case_id": "case1_stationary_normal_shock",
        "method_id": method_id,
        "all_method_ids": METHOD_IDS,
        "mach": mach,
        "gas": {"gamma": GAMMA},
        "domain": {"x": (0.0, 1.0), "y": (0.0, 1.0)},
        "grid": {"kind": "uniform_cartesian", "nx": NX, "ny": NY},
        "initial_condition": {
            "definition": "stationary exact Rankine-Hugoniot discontinuity",
            "shock_location": CASE1_PROTOCOL.shock_location,
            "left_primitive": setup.upstream.tolist(),
            "right_primitive": setup.downstream.tolist(),
            "state_shape": setup.state.shape,
            "state_sha256": _sha256_array(setup.state),
        },
        "boundary_conditions": {
            **boundary_payload,
            "boundary_sha256": boundary_sha256,
        },
        "stopping_condition": {
            "kind": "PROFILE_SETTLED_or_max_steps",
            "max_steps": MAIN_MAX_STEPS,
            "checkpoint_interval_accepted_steps": CHECKPOINT_INTERVAL,
            "comparison_lag_checkpoints": COMPARISON_LAG_RECORDS,
            "qualifying_streak": PROFILE_STREAK_REQUIRED,
            "relative_width_tv_tolerance": 1.0e-3,
            "absolute_pressure_extrema_tolerance": 1.0e-3,
            "shock_position_tolerance_cells": 0.05,
            "scaled_state_rms_is_gating": False,
        },
        "time_integration": {
            "method": "SSP-RK3",
            "backtracking": "solver.core.positivity_ssprk.backtrack_ssprk3_step",
            "maximum_trials": 20,
            "rejection_dt_factor": 0.5,
            "accepted_provisional_dt_factor": 1.25,
        },
        "spatial_operator": {
            "name": "solver.core.finite_volume.finite_volume_rhs",
            "order": 1,
            "reconstruction": "none",
        },
        "common_cfl": {"kind": "acoustic_spectral_radius", "value": NOMINAL_CFL},
        "method": spec.to_dict(),
        "method_source_hashes": method_source_hashes,
        "source_hashes": source_hashes,
        "diagnostics": {
            "profile_metrics_source": "solver.diagnostics.steady_normal_shock.dimensionless_shock_metrics",
            "profile_metrics_sha256": _sha256_function(dimensionless_shock_metrics),
            "settlement_predicate_source": "solver.experiments.profile_settled_case1_qaa_screening.profile_settlement_qualifies",
            "settlement_predicate_sha256": _sha256_function(profile_settlement_qualifies),
            "shock_detector": "density 10%-50%-90% local linear crossings",
            "shock_detector_sha256": _sha256_function(dimensionless_shock_metrics),
            "entropy": "Tadmor interface numerical entropy dissipation for every method",
            "entropy_diagnostic_scope": _ENTROPY_DIAGNOSTIC_SCOPE,
            "formal_entropy_stability_claim": (
                "B2.1 Chandrashekar KEP-ES(Rus)"
                if method_id == "chandrashekar_ec_ev_llf"
                else "NONE_FROM_THIS_DIAGNOSTIC"
            ),
            "admissibility": "finite conservative state with rho>0 and p>0",
        },
        "ausm_plus_up": {
            "applicable": method_id == "ausm_plus_up",
            "mode": "all_speed_reference_mach",
            "reference_mach": mach,
            "high_mach_f_a": 1.0,
        },
        "output": {"root": str(Path(output_root)), "artifacts": _RAW_ARTIFACTS},
        "cost": {
            "fields": _COST_FIELDS,
            "numerical_loop_scope": (
                "spectral-radius/CFL calculation, generic backtracking trials, and accepted state/time/counter updates only"
            ),
            "rhs_scope": "finite_volume_rhs including numerical-flux evaluations",
            "excluded": (
                "checkpoint diagnostics",
                "checkpoint state copies",
                "JSONL/NPZ/CSV I/O",
                "final diagnostics",
            ),
        },
        "prohibitions": (
            "method_specific_CFL",
            "state_floor_or_clipping",
            "fallback_flux",
            "method_specific_recovery",
        ),
    }
    hash_payload = json.dumps(
        _json_safe(record),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    record["resolved_record_sha256"] = _sha256_bytes(hash_payload)
    return _deep_freeze(record)


def _failed_resolved_record(
    *,
    method_id: str,
    mach: float,
    output_root: Path,
    setup: Case1Setup,
    error: Exception,
) -> Mapping[str, object]:
    """Build an immutable pre-run failure record when hash closure fails."""

    record: dict[str, object] = {
        "schema_version": "b2.2_case1_resolved_v1",
        "record_kind": "pre_run_resolution_failure",
        "protocol_status": "FAIL",
        "case_id": "case1_stationary_normal_shock",
        "method_id": method_id,
        "all_method_ids": METHOD_IDS,
        "mach": mach,
        "gas": {"gamma": GAMMA},
        "domain": {"x": (0.0, 1.0), "y": (0.0, 1.0)},
        "grid": {"kind": "uniform_cartesian", "nx": NX, "ny": NY},
        "initial_condition": {
            "shock_location": CASE1_PROTOCOL.shock_location,
            "state_sha256": _sha256_array(setup.state),
        },
        "status": "FAILED_PROTOCOL",
        "exception": f"{type(error).__name__}: {error}",
        "source_hashes": {},
        "output": {"root": str(output_root), "artifacts": _RAW_ARTIFACTS},
    }
    payload = json.dumps(
        _json_safe(record),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    record["resolved_record_sha256"] = _sha256_bytes(payload)
    return _deep_freeze(record)


def _persist_pre_run_record(root: Path, record: Mapping[str, object]) -> None:
    """Persist the immutable resolved record and exact file SHA before solving."""

    payload = (
        json.dumps(
            resolved_record_to_dict(record),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    (root / _PRE_RUN_ARTIFACTS[0]).write_bytes(payload)
    (root / _PRE_RUN_ARTIFACTS[1]).write_text(
        _sha256_bytes(payload) + "\n",
        encoding="utf-8",
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _state_audit(state: np.ndarray, gas: IdealGas) -> tuple[bool, float, float]:
    candidate = np.asarray(state, dtype=float)
    finite = bool(np.all(np.isfinite(candidate)))
    rho_min = float(np.min(candidate[..., 0])) if candidate.size else float("nan")
    p_min = float("nan")
    if finite and np.isfinite(rho_min) and rho_min > 0.0:
        try:
            p_min = float(np.min(pressure(candidate, gas)))
        except (ValueError, FloatingPointError):
            pass
    return finite, rho_min, p_min


def checkpoint_diagnostics(
    state: np.ndarray,
    setup: Case1Setup,
    *,
    steps: int,
    pseudo_time: float,
) -> dict[str, object]:
    """Return the historical Case-1 diagnostic names for one checkpoint."""

    finite, rho_min, p_min = _state_audit(state, setup.gas)
    checkpoint: dict[str, object] = {
        "steps": int(steps),
        "pseudo_time": float(pseudo_time),
        "finite": finite,
        "rho_min": rho_min,
        "p_min": p_min,
        "scaled_state_rms_change": None,
        "diagnostics_available": False,
    }
    if finite and rho_min > 0.0 and p_min > 0.0:
        try:
            primitive = conservative_to_primitive(state, setup.gas)[0]
            checkpoint.update(
                dimensionless_shock_metrics(
                    setup.x,
                    primitive[:, 0],
                    primitive[:, 3],
                    upstream=setup.upstream,
                    downstream=setup.downstream,
                    dx=setup.mesh.dx,
                )
            )
            checkpoint["diagnostics_available"] = True
        except (ValueError, FloatingPointError):
            pass
    return checkpoint


def _prepare_fresh_output_root(output_root: str | Path) -> Path:
    root = Path(output_root)
    if root.exists():
        if not root.is_dir() or any(root.iterdir()):
            raise FileExistsError(f"Case-1 output root must be fresh and empty: {root}")
    else:
        root.mkdir(parents=True)
    return root


def _write_checkpoint(root: Path, checkpoint: dict[str, object]) -> None:
    with (root / "checkpoints.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_json_safe(checkpoint), allow_nan=False) + "\n")


def _write_final_profile(root: Path, setup: Case1Setup, state: np.ndarray) -> None:
    primitive = conservative_to_primitive(state, setup.gas)[0]
    normalized_density = (primitive[:, 0] - setup.upstream[0]) / (
        setup.downstream[0] - setup.upstream[0]
    )
    normalized_pressure = (primitive[:, 3] - setup.upstream[3]) / (
        setup.downstream[3] - setup.upstream[3]
    )
    fieldnames = (
        "x",
        "density",
        "pressure",
        "normalized_density",
        "normalized_pressure",
    )
    with (root / "final_profile.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for values in zip(
            setup.x,
            primitive[:, 0],
            primitive[:, 3],
            normalized_density,
            normalized_pressure,
        ):
            writer.writerow(dict(zip(fieldnames, values)))


def _config_record(resolved: ResolvedMethod) -> dict[str, object] | None:
    if resolved.config is None:
        return None
    return {
        "reference_mach": resolved.config.reference_mach,
        "mode": resolved.config.mode,
        "high_mach_f_a": resolved.high_mach_f_a,
        "high_mach_f_a_derivation": (
            "M_o^2=min(1,max(Mbar^2,M_inf^2))=1; f_a=M_o*(2-M_o)=1"
        ),
    }


def _validated_step_limit(max_steps: int) -> int:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise ValueError("max_steps must be an integer")
    if max_steps < 0 or max_steps > MAIN_MAX_STEPS:
        raise ValueError(f"max_steps must be between 0 and {MAIN_MAX_STEPS}")
    return max_steps


def classify_run_kind(max_steps: int) -> str:
    """Classify only the exact sealed ceiling as production."""

    return "production" if _validated_step_limit(max_steps) == MAIN_MAX_STEPS else "smoke"


_ENTROPY_DEFINITION = (
    "Tadmor interface numerical entropy dissipation: "
    "-[v]^T f_num + [rho*u_n], summed over final interior x interfaces"
)
_ENTROPY_DIAGNOSTIC_SCOPE = (
    "uniform realized-state Tadmor residual and physical-admissibility diagnostic; "
    "not a formal entropy-stability proof"
)
_ADMISSIBILITY_DEFINITION = (
    "all conservative entries finite with strictly positive density and pressure"
)


def entropy_admissibility_diagnostics(
    state: np.ndarray,
    setup: Case1Setup,
    flux: NumericalFlux,
    *,
    method_id: str,
) -> dict[str, object]:
    """Apply one method-compatible entropy/admissibility audit to every flux."""

    finite, rho_min, p_min = _state_audit(state, setup.gas)
    admissible = bool(finite and rho_min > 0.0 and p_min > 0.0)
    base: dict[str, object] = {
        "admissibility_status": (
            "REALIZED_STATE_ADMISSIBLE"
            if admissible
            else "REALIZED_STATE_NONADMISSIBLE"
        ),
        "admissibility_definition": _ADMISSIBILITY_DEFINITION,
        "entropy_definition": _ENTROPY_DEFINITION,
        "entropy_diagnostic_scope": _ENTROPY_DIAGNOSTIC_SCOPE,
        "formal_entropy_stability_claim": (
            "B2.1 Chandrashekar KEP-ES(Rus)"
            if method_id == "chandrashekar_ec_ev_llf"
            else "NONE_FROM_THIS_DIAGNOSTIC"
        ),
    }
    if not admissible:
        return {
            **base,
            "entropy_status": "NOT_EVALUATED_NONPHYSICAL_STATE",
            "entropy_unavailable_reason": "final state failed the common admissibility audit",
            "entropy_interface_count": 0,
            "entropy_production": None,
            "minimum_interface_entropy_production": None,
            "minimum_scaled_entropy_margin": None,
            "entropy_violation_count": None,
        }

    left = np.asarray(state[0, :-1], dtype=float)
    right = np.asarray(state[0, 1:], dtype=float)
    normal = np.array([1.0, 0.0])
    numerical_flux = np.asarray(flux(left, right, normal, setup.gas), dtype=float)
    if numerical_flux.shape != left.shape or not np.all(np.isfinite(numerical_flux)):
        raise ValueError("entropy audit numerical flux must be finite and state-shaped")
    entropy_jump = entropy_variables(right, setup.gas) - entropy_variables(
        left, setup.gas
    )
    left_primitive = conservative_to_primitive(left, setup.gas)
    right_primitive = conservative_to_primitive(right, setup.gas)
    left_potential = left_primitive[..., 0] * left_primitive[..., 1]
    right_potential = right_primitive[..., 0] * right_primitive[..., 1]
    flux_contraction = np.einsum(
        "...i,...i->...", entropy_jump, numerical_flux
    )
    potential_jump = right_potential - left_potential
    production = -flux_contraction + potential_jump
    scale = np.maximum(
        1.0,
        np.maximum(np.abs(flux_contraction), np.abs(potential_jump)),
    )
    scaled = production / scale
    tolerance = 1.0e-12
    violation_count = int(np.count_nonzero(scaled < -tolerance))
    return {
        **base,
        "entropy_status": (
            "REALIZED_STATE_TADMOR_PASS"
            if violation_count == 0
            else "REALIZED_STATE_TADMOR_VIOLATION"
        ),
        "entropy_unavailable_reason": None,
        "entropy_interface_count": int(production.size),
        "entropy_production": float(np.sum(production)),
        "minimum_interface_entropy_production": float(np.min(production)),
        "minimum_scaled_entropy_margin": float(np.min(scaled)),
        "entropy_violation_count": violation_count,
    }


def _persist_protocol_failure(
    *,
    root: Path,
    setup: Case1Setup,
    resolved: ResolvedMethod | None,
    resolved_record: Mapping[str, object],
    method_id: str,
    mach: float,
    max_steps: int,
    run_kind: str,
    error: Exception,
    failure_status: str = "FAILED_PROTOCOL",
) -> dict[str, object]:
    """Persist a zero-step bundle when pre-solve preparation cannot complete."""

    state = setup.state.copy()
    (root / "checkpoints.jsonl").write_text("", encoding="utf-8")
    initial = checkpoint_diagnostics(state, setup, steps=0, pseudo_time=0.0)
    _write_checkpoint(root, initial)
    np.savez(
        root / "final_state.npz",
        state=state,
        x=setup.x,
        accepted_steps=np.asarray(0),
        pseudo_time=np.asarray(0.0),
        mach=np.asarray(mach),
        method_id=np.asarray(method_id),
    )
    _write_final_profile(root, setup, state)
    try:
        if resolved is None:
            raise RuntimeError("numerical method did not resolve")
        entropy_metrics = entropy_admissibility_diagnostics(
            state,
            setup,
            resolved.flux,
            method_id=method_id,
        )
    except Exception as diagnostic_error:
        entropy_metrics = {
            "admissibility_status": "REALIZED_STATE_ADMISSIBLE",
            "admissibility_definition": _ADMISSIBILITY_DEFINITION,
            "entropy_status": "FAILED_DIAGNOSTIC",
            "entropy_definition": _ENTROPY_DEFINITION,
            "entropy_diagnostic_scope": _ENTROPY_DIAGNOSTIC_SCOPE,
            "formal_entropy_stability_claim": (
                "B2.1 Chandrashekar KEP-ES(Rus)"
                if method_id == "chandrashekar_ec_ev_llf"
                else "NONE_FROM_THIS_DIAGNOSTIC"
            ),
            "entropy_unavailable_reason": (
                f"{type(diagnostic_error).__name__}: {diagnostic_error}"
            ),
            "entropy_interface_count": 0,
            "entropy_production": None,
            "minimum_interface_entropy_production": None,
            "minimum_scaled_entropy_margin": None,
            "entropy_violation_count": None,
        }
    exception = f"{type(error).__name__}: {error}"
    row: dict[str, object] = {
        "method_id": method_id,
        "mach": mach,
        "run_kind": run_kind,
        "requested_max_steps": max_steps,
        "production_result": False,
        "method_spec": METHOD_SPECS[method_id].to_dict(),
        "method_config": _config_record(resolved) if resolved is not None else None,
        "protocol": asdict(CASE1_PROTOCOL),
        "protocol_status": resolved_record["protocol_status"],
        "resolved_case_record": resolved_record,
        "status": failure_status,
        "profile_status": failure_status,
        "settled": False,
        "exception": exception,
        "exception_type": type(error).__name__,
        "exception_message": str(error),
        "accepted_steps": 0,
        "steps": 0,
        "pseudo_time": 0.0,
        "rejected_trials": 0,
        "effective_cfl_sample_count": 0,
        "minimum_effective_cfl": None,
        "mean_effective_cfl": None,
        "maximum_effective_cfl": None,
        "loop_time_seconds": 0.0,
        "rhs_time_seconds": 0.0,
        "numerical_loop_seconds": 0.0,
        "rhs_flux_seconds": 0.0,
        "flux_calls": 0,
        "flux_call_count": 0,
        "flux_face_evaluation_count": 0,
        "rhs_call_count": 0,
        "profile_qualifying_streak": 0,
        "backtracking_source": (
            "solver.core.positivity_ssprk.backtrack_ssprk3_step"
        ),
        "recovery_policy": (
            "none: no floors, clipping, fallback, or method-specific recovery"
        ),
        "case_directory": str(root),
        **initial,
        **entropy_metrics,
    }
    safe_row = _json_safe(row)
    (root / "case_row.json").write_text(
        json.dumps(safe_row, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return safe_row


def dispatch_case1_method(
    method_id: str,
    mach: float,
    output_root: str | Path,
    *,
    max_steps: int = MAIN_MAX_STEPS,
) -> dict[str, object]:
    """Run one method/Mach pair and persist a fail-closed raw result bundle.

    All eight methods pass through the same first-order RHS and the same
    :func:`backtrack_ssprk3_step` loop.  No state floors, clipping, flux
    fallback, or method-specific recovery is performed.
    """

    max_steps = _validated_step_limit(max_steps)
    run_kind = classify_run_kind(max_steps)
    mach = _validated_mach(mach)
    if method_id not in METHOD_SPECS:
        raise KeyError(f"unknown Case-1 method {method_id!r}; use one of {METHOD_IDS}")
    root = _prepare_fresh_output_root(output_root)
    setup = build_initial_case(mach)
    try:
        resolved_record = resolve_case_record(method_id, mach, root)
    except Exception as error:
        resolved_record = _failed_resolved_record(
            method_id=method_id,
            mach=mach,
            output_root=root,
            setup=setup,
            error=error,
        )
        _persist_pre_run_record(root, resolved_record)
        return _persist_protocol_failure(
            root=root,
            setup=setup,
            resolved=None,
            resolved_record=resolved_record,
            method_id=method_id,
            mach=mach,
            max_steps=max_steps,
            run_kind=run_kind,
            error=error,
        )
    _persist_pre_run_record(root, resolved_record)
    try:
        resolved = resolve_method(method_id, mach)
    except Exception as error:
        return _persist_protocol_failure(
            root=root,
            setup=setup,
            resolved=None,
            resolved_record=resolved_record,
            method_id=method_id,
            mach=mach,
            max_steps=max_steps,
            run_kind=run_kind,
            error=error,
            failure_status="FAILED_METHOD_RESOLUTION",
        )
    state = setup.state.copy()
    (root / "checkpoints.jsonl").write_text("", encoding="utf-8")

    counters = {
        "flux_call_count": 0,
        "flux_face_evaluation_count": 0,
        "rhs_call_count": 0,
    }
    rhs_time_seconds = 0.0

    def counted_flux(
        left: np.ndarray,
        right: np.ndarray,
        normal: np.ndarray,
        gas: IdealGas,
    ) -> np.ndarray:
        counters["flux_call_count"] += 1
        counters["flux_face_evaluation_count"] += int(np.prod(np.asarray(left).shape[:-1]))
        return resolved.flux(left, right, normal, gas)

    def rhs(candidate: np.ndarray) -> np.ndarray:
        nonlocal rhs_time_seconds
        counters["rhs_call_count"] += 1
        started = perf_counter()
        try:
            return finite_volume_rhs(
                candidate,
                setup.mesh,
                setup.boundaries,
                counted_flux,
                setup.gas,
            )
        finally:
            rhs_time_seconds += perf_counter() - started

    scales = normal_shock_reference_scales(
        setup.upstream,
        setup.downstream,
        nx=setup.mesh.nx,
        x_min=setup.mesh.xlim[0],
        x_max=setup.mesh.xlim[1],
        gas=setup.gas,
    )
    pseudo_time = 0.0
    accepted_steps = 0
    rejected_trials = 0
    provisional_next_dt: float | None = None
    effective_cfl_values: list[float] = []
    checkpoints: list[dict[str, object]] = []
    checkpoint_states: list[np.ndarray] = []
    qualifying_streak = 0
    profile_status = "NOT_PROFILE_SETTLED"
    exception: str | None = None
    exception_type: str | None = None
    exception_message: str | None = None

    initial = checkpoint_diagnostics(
        state,
        setup,
        steps=accepted_steps,
        pseudo_time=pseudo_time,
    )
    checkpoints.append(initial)
    checkpoint_states.append(state.copy())
    _write_checkpoint(root, initial)

    numerical_loop_seconds = 0.0
    try:
        while accepted_steps < max_steps:
            numerical_started = perf_counter()
            try:
                primitive = conservative_to_primitive(state, setup.gas)
                lambda_max = float(
                    np.max(
                        np.abs(primitive[..., 1]) + sound_speed(state, setup.gas)
                    )
                )
                dt_cap = NOMINAL_CFL * setup.mesh.dx / lambda_max
                dt_try = dt_cap if provisional_next_dt is None else min(
                    dt_cap, provisional_next_dt
                )
                result = backtrack_ssprk3_step(
                    state,
                    rhs,
                    setup.gas,
                    dt_cap,
                    initial_dt_try=dt_try,
                )
                rejected_trials += result.rejected_trials
                if result.accepted:
                    assert result.state is not None
                    assert result.accepted_dt is not None
                    assert result.provisional_next_dt is not None
                    state = result.state
                    accepted_steps += 1
                    pseudo_time += result.accepted_dt
                    provisional_next_dt = result.provisional_next_dt
                    effective_cfl_values.append(
                        result.accepted_dt * lambda_max / setup.mesh.dx
                    )
            finally:
                numerical_loop_seconds += perf_counter() - numerical_started
            if not result.accepted:
                profile_status = result.status
                break
            if accepted_steps % CHECKPOINT_INTERVAL:
                continue

            now = checkpoint_diagnostics(
                state,
                setup,
                steps=accepted_steps,
                pseudo_time=pseudo_time,
            )
            if len(checkpoints) >= COMPARISON_LAG_RECORDS:
                old = checkpoints[-COMPARISON_LAG_RECORDS]
                old_state = checkpoint_states[-COMPARISON_LAG_RECORDS]
                expected_lag = COMPARISON_LAG_RECORDS * CHECKPOINT_INTERVAL
                if int(now["steps"]) - int(old["steps"]) != expected_lag:
                    raise RuntimeError(
                        "profile comparison must use the exact ten-record checkpoint lag"
                    )
                scaled_rms = float(
                    np.sqrt(np.mean(((state - old_state) / scales.state_scale) ** 2))
                )
                qualifies = profile_settlement_qualifies(
                    now,
                    old,
                    dx=setup.mesh.dx,
                    scaled_rms=scaled_rms,
                )
                qualifying_streak = qualifying_streak + 1 if qualifies else 0
            checkpoints.append(now)
            checkpoint_states.append(state.copy())
            _write_checkpoint(root, now)
            if qualifying_streak >= PROFILE_STREAK_REQUIRED:
                profile_status = "PROFILE_SETTLED"
                break
    except Exception as error:  # production failures remain explicit in case_row.json
        exception_type = type(error).__name__
        exception_message = str(error)
        exception = f"{exception_type}: {exception_message}"
        profile_status = "FAILED_EXCEPTION"

    final = checkpoint_diagnostics(
        state,
        setup,
        steps=accepted_steps,
        pseudo_time=pseudo_time,
    )
    if checkpoints and int(checkpoints[-1]["steps"]) == accepted_steps:
        final["scaled_state_rms_change"] = checkpoints[-1].get(
            "scaled_state_rms_change"
        )

    try:
        entropy_metrics = entropy_admissibility_diagnostics(
            state,
            setup,
            resolved.flux,
            method_id=method_id,
        )
    except Exception as error:
        entropy_metrics = {
            "admissibility_status": "REALIZED_STATE_ADMISSIBLE"
            if _state_audit(state, setup.gas)[0]
            else "REALIZED_STATE_NONADMISSIBLE",
            "admissibility_definition": _ADMISSIBILITY_DEFINITION,
            "entropy_status": "FAILED_DIAGNOSTIC",
            "entropy_definition": _ENTROPY_DEFINITION,
            "entropy_diagnostic_scope": _ENTROPY_DIAGNOSTIC_SCOPE,
            "formal_entropy_stability_claim": (
                "B2.1 Chandrashekar KEP-ES(Rus)"
                if method_id == "chandrashekar_ec_ev_llf"
                else "NONE_FROM_THIS_DIAGNOSTIC"
            ),
            "entropy_unavailable_reason": f"{type(error).__name__}: {error}",
            "entropy_interface_count": 0,
            "entropy_production": None,
            "minimum_interface_entropy_production": None,
            "minimum_scaled_entropy_margin": None,
            "entropy_violation_count": None,
        }
        if exception is None:
            exception_type = type(error).__name__
            exception_message = str(error)
            exception = f"{exception_type}: {exception_message}"
            profile_status = "FAILED_DIAGNOSTIC"

    np.savez(
        root / "final_state.npz",
        state=state,
        x=setup.x,
        accepted_steps=np.asarray(accepted_steps),
        pseudo_time=np.asarray(pseudo_time),
        mach=np.asarray(mach),
        method_id=np.asarray(method_id),
    )
    _write_final_profile(root, setup, state)

    ordinary_smoke_completion = profile_status in {
        "NOT_PROFILE_SETTLED",
        "PROFILE_SETTLED",
    }
    status = (
        "SMOKE_COMPLETED"
        if run_kind == "smoke" and ordinary_smoke_completion
        else (
            "FAILED_NOT_PROFILE_SETTLED"
            if run_kind == "production"
            and profile_status == "NOT_PROFILE_SETTLED"
            else profile_status
        )
    )
    row: dict[str, object] = {
        "method_id": method_id,
        "mach": mach,
        "run_kind": run_kind,
        "requested_max_steps": max_steps,
        "production_result": run_kind == "production",
        "method_spec": resolved.spec.to_dict(),
        "method_config": _config_record(resolved),
        "protocol": asdict(CASE1_PROTOCOL),
        "protocol_status": resolved_record["protocol_status"],
        "resolved_case_record": resolved_record,
        "status": status,
        "profile_status": profile_status,
        "settled": profile_status == "PROFILE_SETTLED",
        "exception": exception,
        "exception_type": exception_type,
        "exception_message": exception_message,
        "accepted_steps": accepted_steps,
        "steps": accepted_steps,
        "pseudo_time": pseudo_time,
        "rejected_trials": rejected_trials,
        "effective_cfl_sample_count": len(effective_cfl_values),
        "minimum_effective_cfl": min(effective_cfl_values, default=float("nan")),
        "mean_effective_cfl": (
            float(np.mean(effective_cfl_values))
            if effective_cfl_values
            else float("nan")
        ),
        "maximum_effective_cfl": max(effective_cfl_values, default=float("nan")),
        "loop_time_seconds": numerical_loop_seconds,
        "rhs_time_seconds": rhs_time_seconds,
        "numerical_loop_seconds": numerical_loop_seconds,
        "rhs_flux_seconds": rhs_time_seconds,
        "flux_calls": counters["flux_call_count"],
        **counters,
        "profile_qualifying_streak": qualifying_streak,
        "backtracking_source": (
            "solver.core.positivity_ssprk.backtrack_ssprk3_step"
        ),
        "recovery_policy": (
            "none: no floors, clipping, fallback, or method-specific recovery"
        ),
        "case_directory": str(root),
        **final,
        **entropy_metrics,
    }
    safe_row = _json_safe(row)
    (root / "case_row.json").write_text(
        json.dumps(safe_row, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return safe_row


run_case1_method = dispatch_case1_method


def case_exit_code(row: Mapping[str, object]) -> int:
    """Return a process failure code for explicit, nonfinite, or protocol failures."""

    status = str(row.get("status", ""))
    failed = bool(
        status.startswith("FAILED")
        or row.get("exception") is not None
        or row.get("finite") is not True
        or row.get("protocol_status") != "PASS"
        or (
            row.get("run_kind") == "production"
            and row.get("profile_status") == "NOT_PROFILE_SETTLED"
        )
    )
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one production case only behind an explicit CLI gate."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--method", choices=METHOD_IDS)
    parser.add_argument("--mach", type=float, choices=MACH_VALUES)
    arguments = parser.parse_args(argv)
    if not arguments.execute:
        parser.error("production execution requires explicit --execute")
    if arguments.output is None:
        parser.error("production execution requires explicit --output")
    if arguments.method is None:
        parser.error("production execution requires explicit --method")
    if arguments.mach is None:
        parser.error("production execution requires explicit --mach")
    row = dispatch_case1_method(arguments.method, arguments.mach, arguments.output)
    return case_exit_code(row)


if __name__ == "__main__":  # pragma: no cover - guarded manual entry point
    raise SystemExit(main())
