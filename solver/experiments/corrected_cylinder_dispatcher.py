"""Corrected-only Mach-3 Cylinder dispatcher for B4.2B.

This module is intentionally limited to production plumbing: it binds the
certified unified flux, verifies the B4.2A source closure before any state
evolution, and drives the sealed B2.4 physical protocol unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from solver.fluxes.cross_mode_ec_unified_v1 import (
    METHOD_ID,
    cross_mode_ec_unified_flux_with_diagnostics,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIGURATIONS = {
    "A_u": {"q_aa": 13.2, "q_at": 0.0},
    "B_u": {"q_aa": 3.96, "q_at": 0.0},
    "D_u": {"q_aa": 3.96, "q_at": 0.396},
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _certificate() -> dict[str, Any]:
    path = ROOT / "unified_corrected_method_v3" / "CERTIFICATION_MANIFEST.json"
    certificate = json.loads(path.read_text(encoding="utf-8"))
    if certificate.get("classification") != "UNIFIED_EC_CROSS_MODE_PREPHYSICS_CERTIFIED":
        raise RuntimeError("INVALID_CORRECTED_RUN: B4.2A certification gate is not passed")
    if certificate.get("candidate_method_id") != METHOD_ID:
        raise RuntimeError("INVALID_CORRECTED_RUN: certified method identifier mismatch")
    return certificate


def resolve_certified_cylinder_method() -> dict[str, str]:
    """Return the exact certified closure or fail before Cylinder CFD begins."""

    certificate = _certificate()
    paths = {
        "resolved_corrected_method_hash": ROOT / "solver/fluxes/cross_mode_ec_unified_v1.py",
        "EC_core_hash": ROOT / "solver/fluxes/chandrashekar_es.py",
        "cross_modal_operator_hash": ROOT / "solver/fluxes/unbounded_cross_mode.py",
        "entropy_variable_hash": ROOT / "solver/core/entropy.py",
        "modal_operator_hash": ROOT / "solver/fluxes/sos_v4.py",
    }
    certified = {
        "certified_corrected_method_hash": certificate["candidate"]["sha256"],
        "certified_EC_core_hash": certificate["central_core"]["sha256"],
        "certified_cross_modal_operator_hash": certificate["unbounded_dissipation"]["sha256"],
        "certified_entropy_variable_hash": certificate["entropy_variables_sha256"],
        "certified_modal_operator_hash": certificate["modal_basis_metric_sha256"],
    }
    resolved = {name: _sha256(path) for name, path in paths.items()}
    comparisons = (
        ("resolved_corrected_method_hash", "certified_corrected_method_hash"),
        ("EC_core_hash", "certified_EC_core_hash"),
        ("cross_modal_operator_hash", "certified_cross_modal_operator_hash"),
        ("entropy_variable_hash", "certified_entropy_variable_hash"),
        ("modal_operator_hash", "certified_modal_operator_hash"),
    )
    mismatches = [actual for actual, expected in comparisons if resolved[actual] != certified[expected]]
    if mismatches:
        raise RuntimeError("INVALID_CORRECTED_RUN: B4.2A source-closure mismatch for " + ", ".join(mismatches))
    return {
        "method_id": METHOD_ID,
        "implementation_source": "solver/fluxes/cross_mode_ec_unified_v1.py",
        **resolved,
        **certified,
    }


def resolve_configuration(configuration: str) -> dict[str, float]:
    """Resolve one and only one of the frozen corrected Cylinder configurations."""

    try:
        return dict(CONFIGURATIONS[configuration])
    except KeyError as error:
        raise ValueError(f"INVALID_CORRECTED_RUN: unsupported Cylinder configuration {configuration!r}") from error


def frozen_cylinder_protocol() -> dict[str, Any]:
    """Read the sealed B2.4 protocol and admit only its authoritative fields."""

    from solver.experiments import cylinder_b2_4_production as driver

    manifest = driver.production_manifest()["case"]
    grid = manifest["mesh"]
    gas, mesh, _far, _initial, _provisional, steps, dt = driver._setup()
    expected = {
        "mach": 3.0,
        "grid": {"nr": 32, "ntheta": 128, "stretch": 3.0},
        "final_time": 2.0,
        "space": "first-order curvilinear finite volume",
        "time": "SSP-RK3",
    }
    actual = {
        "mach": manifest["mach"],
        "grid": {"nr": grid["nr"], "ntheta": grid["ntheta"], "stretch": grid["stretch"]},
        "final_time": manifest["time"]["final_time"],
        "space": manifest["discretization"]["space"],
        "time": manifest["discretization"]["time"],
    }
    if actual != expected or mesh.stretch != 3.0 or not np.isclose(steps * dt, 2.0):
        raise RuntimeError("INVALID_CORRECTED_RUN: sealed Cylinder protocol mismatch")
    return {**actual, "radial_resolution": mesh.nr, "angular_resolution": mesh.ntheta, "dt": dt, "expected_steps": steps, "gamma": gas.gamma}


def _flux(q_aa: float, q_at: float) -> Callable[..., np.ndarray]:
    def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: Any) -> np.ndarray:
        return cross_mode_ec_unified_flux_with_diagnostics(left, right, normal, gas, q_aa=q_aa, q_at=q_at)[0]
    return flux


def execute_corrected_cylinder(
    output: Path,
    configuration: str,
    *,
    write_pre: Callable[[], None],
) -> dict[str, Any]:
    """Evolve one sealed Cylinder case after the hard closure and protocol gates."""

    from solver.core.curvilinear_boundary import reflect_slip_state
    from solver.core.curvilinear_fv import curvilinear_rhs
    from solver.core.time_integrator import advance_ssp_rk3_fixed_dt
    from solver.experiments import cylinder_b2_4_production as driver

    resolution = resolve_certified_cylinder_method()
    coefficients = resolve_configuration(configuration)
    protocol = frozen_cylinder_protocol()
    output.mkdir(parents=True, exist_ok=False)
    write_pre()
    (output / "CYLINDER_CORRECTED_METHOD_RESOLUTION.json").write_text(
        json.dumps(resolution, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    gas, mesh, far, initial, _provisional, steps, dt = driver._setup()
    checkpoints = tuple(int(round(fraction * steps)) for fraction in (0.25, 0.5, 0.75, 1.0))
    state = initial.copy()
    previous = 0
    metrics: dict[str, Any] = {}
    error: str | None = None
    status = "COMPLETED"
    try:
        flux = _flux(**coefficients)
        for step in checkpoints:
            state, _ = advance_ssp_rk3_fixed_dt(
                state, (step - previous) * dt, dt,
                lambda candidate: curvilinear_rhs(candidate, mesh, reflect_slip_state, far, flux, gas), gas,
            )
            previous = step
            metrics, sources = driver._metrics(state, mesh, gas)
            np.savez_compressed(output / f"checkpoint_{step:05d}.npz", **sources, time=np.asarray(step * dt))
        np.savez_compressed(output / "checkpoint_final.npz", **sources, time=np.asarray(previous * dt))
    except Exception as caught:
        status = "FAILED_NUMERICAL"
        error = f"{type(caught).__name__}: {caught}"
        np.savez_compressed(output / "last_state.npz", state=state, time=np.asarray(previous * dt))
    row = {
        "method_id": METHOD_ID,
        "configuration": configuration,
        "status": status,
        "time": previous * dt,
        "accepted_steps": previous,
        "rejected_steps": 0,
        "finite": bool(np.all(np.isfinite(state))),
        "rho_min": float(state[..., 0].min()),
        "p_min": float(driver.pressure(state, gas).min()) if np.all(state[..., 0] > 0.0) else None,
        "exception": error,
        "method_resolution": resolution,
        "protocol": protocol,
        **coefficients,
        **metrics,
    }
    (output / "case_row.json").write_text(json.dumps(driver._safe(row), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return row
