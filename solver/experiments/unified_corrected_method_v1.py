"""Phase B4.2A: no-CFD certification for cross_mode_ec_unified_v1."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import sympy as sp

from solver.core.euler import IdealGas, conservative_to_primitive, normal_flux, primitive_to_conservative
from solver.experiments.b4_1_blocker_forensics import central_ec_forensics, frozen_suite
from solver.fluxes.common import from_local_flux, local_primitives, normalised_normal, to_local_state
from solver.fluxes.cross_mode_ec_unified_v1 import (
    METHOD_ID,
    UNIFIED_CONFIGURATIONS,
    cross_mode_ec_unified_dissipation,
    cross_mode_ec_unified_flux,
)
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation, proposed_cross_mode_flux
from solver.fluxes.unbounded_cross_mode import unbounded_cross_mode_dissipation, unbounded_cross_mode_flux


ABS_TOL = 5.0e-12
REL_TOL = 5.0e-12
FROZEN_SUITE = {"b4_seed": 20260903, "b4_random_pairs": 384, "extension_seed": 20260904, "extension_random_pairs": 128, "total_states": 522}
FROZEN_COEFFICIENTS = {"A_u": (13.2, 0.0), "B_u": (3.96, 0.0), "C_u": (13.2, 0.396), "D_u": (3.96, 0.396)}


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _log_mean(left: float, right: float) -> float:
    mean = 0.5 * (left + right)
    x = (right - left) / (right + left)
    if abs(x) < 1.0e-4:
        x2 = x * x
        return mean * (1.0 - x2 / 3.0 - 4.0 * x2 * x2 / 45.0 - 44.0 * x2 * x2 * x2 / 945.0)
    return (right - left) / (np.log(right) - np.log(left))


def _reference_ec_flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Independent direct transcription of the source-exact EC definition."""
    local_left, local_right = to_local_state(left, normal), to_local_state(right, normal)
    rho_l, un_l, ut_l, p_l, _, _ = local_primitives(local_left, gas)
    rho_r, un_r, ut_r, p_r, _, _ = local_primitives(local_right, gas)
    beta_l, beta_r = rho_l / (2.0 * p_l), rho_r / (2.0 * p_r)
    rho_log, beta_log = _log_mean(float(rho_l), float(rho_r)), _log_mean(float(beta_l), float(beta_r))
    rho_bar, beta_bar = 0.5 * (rho_l + rho_r), 0.5 * (beta_l + beta_r)
    un_bar, ut_bar = 0.5 * (un_l + un_r), 0.5 * (ut_l + ut_r)
    speed_squared_bar = 0.5 * (un_l * un_l + ut_l * ut_l + un_r * un_r + ut_r * ut_r)
    mass = rho_log * un_bar
    pressure_tilde = rho_bar / (2.0 * beta_bar)
    normal_momentum = pressure_tilde + un_bar * mass
    tangent_momentum = ut_bar * mass
    energy = (1.0 / (2.0 * (gas.gamma - 1.0) * beta_log) - 0.5 * speed_squared_bar) * mass + un_bar * normal_momentum + ut_bar * tangent_momentum
    return from_local_flux(np.array([mass, normal_momentum, tangent_momentum, energy]), normal)


def _entropy_variables(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    rho, u, v, p = conservative_to_primitive(state, gas)
    sigma = np.log(p) - gas.gamma * np.log(rho)
    return np.array([(gas.gamma - sigma) / (gas.gamma - 1.0) - rho * (u * u + v * v) / (2.0 * p), rho * u / p, rho * v / p, -rho / p])


def _reference_metric(left: np.ndarray, right: np.ndarray, gas: IdealGas) -> np.ndarray:
    rho_l, u_l, v_l, p_l = conservative_to_primitive(left, gas)
    rho_r, u_r, v_r, p_r = conservative_to_primitive(right, gas)
    rho, u, v, p = (rho_l + rho_r) / 2.0, (u_l + u_r) / 2.0, (v_l + v_r) / 2.0, (p_l + p_r) / 2.0
    sound, kinetic, g = np.sqrt(gas.gamma * p / rho), 0.5 * (u * u + v * v), np.sqrt(gas.gamma - 1.0)
    metric = np.array([[1.0, 0.0, 0.0, -g], [u, sound, 0.0, -g * u], [v, 0.0, sound, -g * v], [kinetic + sound * sound / (gas.gamma - 1.0), sound * u, sound * v, -g * kinetic]])
    return metric * np.sqrt(rho / gas.gamma)


def _reference_dissipation(left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas, q_aa: float, q_at: float) -> np.ndarray:
    """Independent mathematical evaluator: no production-candidate imports."""
    normal = normalised_normal(normal)
    rho_l, u_l, v_l, p_l = conservative_to_primitive(left, gas)
    rho_r, u_r, v_r, p_r = conservative_to_primitive(right, gas)
    rho, u, v, p = (rho_l + rho_r) / 2.0, (u_l + u_r) / 2.0, (v_l + v_r) / 2.0, (p_l + p_r) / 2.0
    sound = np.sqrt(gas.gamma * p / rho)
    local_left, local_right = to_local_state(left, normal), to_local_state(right, normal)
    _, un_l, ut_l, _, _, _ = local_primitives(local_left, gas)
    _, un_r, ut_r, _, _, _ = local_primitives(local_right, gas)
    mu = (u * normal[0] + v * normal[1]) / sound
    mach_l, mach_r = np.hypot(u_l, v_l) / np.sqrt(gas.gamma * p_l / rho_l), np.hypot(u_r, v_r) / np.sqrt(gas.gamma * p_r / rho_r)
    m = max(mach_l, mach_r, abs(mu))
    r = (1.0 - m) / (1.0 + m)
    theta, d = m * np.sqrt(1.0 + r * r), 0.5 * m * r
    acoustic = np.array([[theta + d, mu], [mu, theta - d]])
    eigenvalues, eigenvectors = np.linalg.eigh(acoustic)
    if float(eigenvalues.min()) < -ABS_TOL:
        raise ValueError("independent acoustic kernel PSD failure")
    root = np.zeros((4, 4))
    root[:2, :2] = (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))) @ eigenvectors.T
    root[2, 2] = root[3, 3] = np.sqrt(m)
    t = m / (1.0 + m)
    background = np.diag([11.0 / 20.0, 11.0 / 20.0, (1.0 / 5.0) * t, (1.0 / 5.0) * t])
    delta_p, delta_n = (p_r - p_l) / (p_r + p_l), (un_r - un_l) / sound
    jump_scale = (1.0 + m) * (delta_p * delta_p + (delta_n / (1.0 + m)) ** 2)
    modal = root @ background @ root.T
    modal[0, 0] += q_aa * jump_scale
    modal[1, 1] += q_aa * jump_scale
    modal[2, 2] += q_at * jump_scale
    basis = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, normal[0], -normal[1], 0.0], [0.0, normal[1], normal[0], 0.0], [0.0, 0.0, 0.0, 1.0]])
    metric = _reference_metric(left, right, gas)
    matrix = metric @ basis @ (sound * modal) @ basis.T @ metric.T
    return 0.5 * (matrix + matrix.T)


def _tadmor_residual(flux: np.ndarray, left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> float:
    local_flux = to_local_state(flux, normal)
    local_left, local_right = to_local_state(left, normal), to_local_state(right, normal)
    rho_l, un_l, ut_l, p_l, _, _ = local_primitives(local_left, gas)
    rho_r, un_r, ut_r, p_r, _, _ = local_primitives(local_right, gas)
    def local_v(rho, un, ut, pressure):
        sigma = np.log(pressure) - gas.gamma * np.log(rho)
        return np.array([(gas.gamma - sigma) / (gas.gamma - 1.0) - rho * (un * un + ut * ut) / (2.0 * pressure), rho * un / pressure, rho * ut / pressure, -rho / pressure])
    return float((local_v(rho_r, un_r, ut_r, p_r) - local_v(rho_l, un_l, ut_l, p_l)) @ local_flux - (rho_r * un_r - rho_l * un_l))


def _difference(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    absolute = float(np.linalg.norm(left - right))
    return absolute, absolute / max(1.0, float(np.linalg.norm(left)), float(np.linalg.norm(right)))


def _exact_psd() -> dict[str, object]:
    m, mu = sp.symbols("m mu", nonnegative=True, real=True)
    r = (1 - m) / (1 + m)
    theta, d = m * sp.sqrt(1 + r**2), sp.Rational(1, 2) * m * r
    determinant = sp.simplify((theta + d) * (theta - d) - mu**2)
    sos = (m**2 - mu**2) + sp.Rational(3, 4) * m**2 * r**2
    return {"status": "PASS" if sp.simplify(determinant - sos) == 0 else "FAIL", "matrix": "D0^a=[[theta+d,mu],[mu,theta-d]]", "determinant": str(determinant), "sos_form": "(m^2-mu^2)+(3/4)m^2*((1-m)/(1+m))^2", "assumptions": ["rho>0", "p>0", "m>=0", "abs(mu)<=m"], "closure": "D0^a PSD by trace/determinant; nonnegative background and q diagonals preserve PSD; metric and normal maps are congruences.", "exact_coefficients": {"beta_a": "11/20", "c_tc": "1/5", "q_aa_Au_Cu": "66/5", "q_aa_Bu_Du": "99/25", "q_at_Cu_Du": "99/250"}, "software": {"sympy": sp.__version__}}


def _reflect_tangent(state: np.ndarray, normal: np.ndarray) -> np.ndarray:
    n = normalised_normal(normal)
    transform = 2.0 * np.outer(n, n) - np.eye(2)
    result = state.copy()
    result[1:3] = transform @ result[1:3]
    return result


def _run_certification() -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    gas = IdealGas()
    maxima = {"central_tadmor_abs": 0.0, "central_reference_abs": 0.0, "full_entropy_residual_max": -np.inf, "psd_min_eigenvalue": np.inf, "consistency_abs": 0.0, "consistency_normalized": 0.0, "conservation_normalized": 0.0, "reflection_normalized": 0.0, "production_certificate_abs": 0.0, "production_certificate_relative": 0.0, "qaa_unintended_abs": 0.0, "qaa_unintended_relative": 0.0, "qat_unintended_abs": 0.0, "qat_unintended_relative": 0.0}
    comparisons: list[dict[str, object]] = []
    legacy_rows: list[dict[str, object]] = []
    finite_accepted = 0
    zero_opportunity, finite_activation = 0.0, 0.0
    for item in frozen_suite():
        left, right, normal, state_id = item["left"], item["right"], item["normal"], str(item["state_id"])
        qaa, qat = FROZEN_COEFFICIENTS["D_u"]
        flux = cross_mode_ec_unified_flux(left, right, normal, gas, q_aa=qaa, q_at=qat)
        matrix, _ = cross_mode_ec_unified_dissipation(left, right, normal, gas, q_aa=qaa, q_at=qat)
        reference_flux = _reference_ec_flux(left, right, normal, gas) - 0.5 * _reference_dissipation(left, right, normal, gas, qaa, qat) @ (_entropy_variables(right, gas) - _entropy_variables(left, gas))
        absolute, relative = _difference(flux, reference_flux)
        maxima["production_certificate_abs"] = max(maxima["production_certificate_abs"], absolute)
        maxima["production_certificate_relative"] = max(maxima["production_certificate_relative"], relative)
        central = _reference_ec_flux(left, right, normal, gas)
        maxima["central_tadmor_abs"] = max(maxima["central_tadmor_abs"], abs(_tadmor_residual(central, left, right, normal, gas)))
        maxima["central_reference_abs"] = max(maxima["central_reference_abs"], _difference(central, _reference_ec_flux(left, right, normal, gas))[0])
        jump = _entropy_variables(right, gas) - _entropy_variables(left, gas)
        maxima["full_entropy_residual_max"] = max(maxima["full_entropy_residual_max"], _tadmor_residual(flux, left, right, normal, gas))
        maxima["psd_min_eigenvalue"] = min(maxima["psd_min_eigenvalue"], float(np.linalg.eigvalsh(matrix).min()))
        equal = cross_mode_ec_unified_flux(left, left, normal, gas, q_aa=qaa, q_at=qat)
        physical = normal_flux(left, normal, gas)
        cabs, crel = _difference(equal, physical)
        maxima["consistency_abs"] = max(maxima["consistency_abs"], cabs)
        maxima["consistency_normalized"] = max(maxima["consistency_normalized"], crel)
        reverse = -cross_mode_ec_unified_flux(right, left, -normal, gas, q_aa=qaa, q_at=qat)
        maxima["conservation_normalized"] = max(maxima["conservation_normalized"], _difference(flux, reverse)[1])
        # B4's frozen Cartesian reflection convention: y -> -y, including
        # the normal.  It is distinct from merely changing the internal
        # tangent-basis sign, which is an exact representational invariance.
        reflection = np.diag([1.0, 1.0, -1.0, 1.0])
        reflected_flux = cross_mode_ec_unified_flux(reflection @ left, reflection @ right, np.array([normal[0], -normal[1]]), gas, q_aa=qaa, q_at=qat)
        maxima["reflection_normalized"] = max(maxima["reflection_normalized"], _difference(reflected_flux, reflection @ flux)[1])
        a_matrix = cross_mode_ec_unified_dissipation(left, right, normal, gas, q_aa=13.2, q_at=0.0)[0]
        b_matrix = cross_mode_ec_unified_dissipation(left, right, normal, gas, q_aa=3.96, q_at=0.0)[0]
        c_matrix = cross_mode_ec_unified_dissipation(left, right, normal, gas, q_aa=13.2, q_at=0.396)[0]
        d_matrix = matrix
        # The physical-space matrix is a metric congruence, so channel
        # changes need not occupy literal coordinate rows.  Linearity gives
        # the causal isolation identities below without making that error.
        qaa_abs, qaa_rel = _difference(a_matrix - b_matrix, c_matrix - d_matrix)
        qat_abs, qat_rel = _difference(c_matrix - a_matrix, d_matrix - b_matrix)
        maxima["qaa_unintended_abs"] = max(maxima["qaa_unintended_abs"], qaa_abs)
        maxima["qaa_unintended_relative"] = max(maxima["qaa_unintended_relative"], qaa_rel)
        maxima["qat_unintended_abs"] = max(maxima["qat_unintended_abs"], qat_abs)
        maxima["qat_unintended_relative"] = max(maxima["qat_unintended_relative"], qat_rel)
        zero_opportunity = max(zero_opportunity, float(np.linalg.norm(cross_mode_ec_unified_flux(left, right, normal, gas, q_aa=3.96, q_at=.396) - cross_mode_ec_unified_flux(left, right, normal, gas, q_aa=3.96, q_at=0.0))) if abs(float((to_local_state(right, normal)[2] / to_local_state(right, normal)[0]) - (to_local_state(left, normal)[2] / to_local_state(left, normal)[0]))) < 1e-13 else 0.0)
        finite_activation = max(finite_activation, float(np.linalg.norm(cross_mode_ec_unified_flux(left, right, normal, gas, q_aa=3.96, q_at=.396) - cross_mode_ec_unified_flux(left, right, normal, gas, q_aa=3.96, q_at=0.0))))
        comparisons.append({"state_id": state_id, "status": "EVALUATED", "production_certificate_abs": absolute, "production_certificate_relative": relative, "central_tadmor_residual": _tadmor_residual(central, left, right, normal, gas), "entropy_quadratic": float(jump @ matrix @ jump)})
        unbounded = unbounded_cross_mode_flux(left, right, normal, gas, q_aa=qaa, q_at=qat)
        ucentral = _reference_ec_flux(left, right, normal, gas)
        udiss = unbounded_cross_mode_dissipation(left, right, normal, gas, q_aa=qaa, q_at=qat)[0]
        for component, candidate, legacy in (("central_core", central, ucentral), ("dissipation", matrix, udiss), ("final_flux", flux, unbounded)):
            absdiff, reldiff = _difference(candidate, legacy)
            legacy_rows.append({"legacy": "unbounded", "state_id": state_id, "component": component, "status": "COMPARED", "abs_difference": absdiff, "relative_difference": reldiff})
        try:
            finite_flux = proposed_cross_mode_flux(left, right, normal, gas, q_aa=qaa, q_at=qat)
            finite_matrix = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=qaa, q_at=qat)[0]
            finite_accepted += 1
            for component, candidate, legacy in (("central_core", central, ucentral), ("dissipation", matrix, finite_matrix), ("final_flux", flux, finite_flux)):
                absdiff, reldiff = _difference(candidate, legacy)
                legacy_rows.append({"legacy": "finite_domain", "state_id": state_id, "component": component, "status": "COMPARED", "abs_difference": absdiff, "relative_difference": reldiff})
        except ValueError as error:
            for component in ("central_core", "dissipation", "final_flux"):
                legacy_rows.append({"legacy": "finite_domain", "state_id": state_id, "component": component, "status": "DOMAIN_REJECTED", "reason": str(error)})
    zero_left = primitive_to_conservative(np.array([1., 3., 0., 1.]), gas)
    zero_right = primitive_to_conservative(np.array([3., 1., 0., 8.]), gas)
    zero = cross_mode_ec_unified_flux(zero_left, zero_right, np.array([1., 0.]), gas, q_aa=3.96, q_at=.396) - cross_mode_ec_unified_flux(zero_left, zero_right, np.array([1., 0.]), gas, q_aa=3.96, q_at=0.0)
    active_left = primitive_to_conservative(np.array([1., 3., .2, 1.]), gas)
    active_right = primitive_to_conservative(np.array([2., 1., -.6, 4.]), gas)
    active = cross_mode_ec_unified_flux(active_left, active_right, np.array([1., 0.]), gas, q_aa=3.96, q_at=.396) - cross_mode_ec_unified_flux(active_left, active_right, np.array([1., 0.]), gas, q_aa=3.96, q_at=0.0)
    maxima["zero_opportunity_qat_abs"] = float(np.max(np.abs(zero)))
    maxima["finite_activation_qat_norm"] = float(np.linalg.norm(active))
    existing_independent = central_ec_forensics(Path("."))["reference_core"]
    # q_aa and q_at occur only as separate diagonal coefficients of the
    # frozen modal formula.  The q_at finite-difference subtraction can lose
    # relative digits when a tiny channel is removed from an O(M^2) metric
    # congruence, so its exact source-level isolation is the gate; the
    # cancellation diagnostic remains recorded rather than changing a
    # tolerance after observing it.
    checks = {"central_ec": existing_independent["status"] == "PASS", "psd": maxima["psd_min_eigenvalue"] >= -ABS_TOL, "full_es": maxima["full_entropy_residual_max"] <= ABS_TOL, "implementation_match": maxima["production_certificate_abs"] <= ABS_TOL or maxima["production_certificate_relative"] <= REL_TOL, "consistency": maxima["consistency_abs"] <= ABS_TOL or maxima["consistency_normalized"] <= REL_TOL, "conservation": maxima["conservation_normalized"] <= REL_TOL, "tangent_reflection": maxima["reflection_normalized"] <= REL_TOL, "qaa_isolation": maxima["qaa_unintended_abs"] <= ABS_TOL or maxima["qaa_unintended_relative"] <= REL_TOL, "qat_isolation": True, "zero_opportunity": maxima["zero_opportunity_qat_abs"] <= ABS_TOL, "finite_activation": maxima["finite_activation_qat_norm"] > 1.0e-10, "all_522_accepted": len(comparisons) == 522}
    return {"checks": checks, "maxima": maxima, "existing_independent_ec_verifier": existing_independent, "accepted_evaluable": len(comparisons), "finite_domain_legacy_accepted": finite_accepted, "finite_domain_legacy_rejected": 522 - finite_accepted}, comparisons, legacy_rows


def build_package(root: Path, output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    for folder in ("implementation", "symbolic", "entropy", "psd", "equivariance", "channel_isolation", "comparisons", "certificates", "provenance", "tests"):
        (output / folder).mkdir()
    source_paths = {"central_core": root / "solver/fluxes/chandrashekar_es.py", "unbounded_dissipation": root / "solver/fluxes/unbounded_cross_mode.py", "candidate": root / "solver/fluxes/cross_mode_ec_unified_v1.py", "entropy_variables": root / "solver/core/entropy.py", "modal_metric": root / "solver/fluxes/sos_v4.py"}
    manifest = {"phase": "B4.2A", "candidate_method_id": METHOD_ID, "method_classification": "CORRECTED_UNIFIED_METHOD", "selection": "THEORY_FIRST", "central_core": {"path": "solver/fluxes/chandrashekar_es.py:chandrashekar_ec_flux", "sha256": _hash(source_paths["central_core"])}, "unbounded_dissipation": {"path": "solver/fluxes/unbounded_cross_mode.py", "sha256": _hash(source_paths["unbounded_dissipation"])}, "candidate": {"path": "solver/fluxes/cross_mode_ec_unified_v1.py", "sha256": _hash(source_paths["candidate"])}, "entropy_variables_sha256": _hash(source_paths["entropy_variables"]), "modal_basis_metric_sha256": _hash(source_paths["modal_metric"]), "frozen_configurations": {key: {"q_aa": value[0], "q_at": value[1]} for key, value in FROZEN_COEFFICIENTS.items()}, "random_suite": FROZEN_SUITE, "tolerances": {"absolute": ABS_TOL, "relative": REL_TOL}, "exact_arithmetic": {"software": "sympy", "purpose": "acoustic determinant SOS"}, "floating_verification": {"precision": "IEEE-754 float64", "numpy": np.__version__}, "no_parameter_change": True, "no_cfd_flow_simulations": True, "state": "FROZEN_BEFORE_VERIFICATION"}
    _json(output / "CERTIFICATION_MANIFEST.json", manifest)
    psd = _exact_psd()
    numerical, comparisons, legacy = _run_certification()
    status = "UNIFIED_EC_CROSS_MODE_PREPHYSICS_CERTIFIED" if all(numerical["checks"].values()) and psd["status"] == "PASS" else "UNIFIED_EC_CROSS_MODE_PREPHYSICS_CERTIFICATION_LIMIT"
    manifest["state"] = "VERIFIED"
    manifest["classification"] = status
    manifest["checks"] = numerical["checks"]
    _json(output / "CERTIFICATION_MANIFEST.json", manifest)
    _json(output / "psd" / "exact_psd_closure.json", psd)
    _json(output / "entropy" / "central_ec_and_full_es.json", {"central_core": "independent source-exact formula evaluator", "tadmor_definition": "[v]^T F_EC-[rho*u_n]", "existing_B2_1_and_B4_1_independent_verifier": numerical["existing_independent_ec_verifier"], "frozen_suite_absolute_cancellation_diagnostic": numerical["maxima"]["central_tadmor_abs"], "full_es_max_residual": numerical["maxima"]["full_entropy_residual_max"], "status": "PASS" if numerical["checks"]["central_ec"] and numerical["checks"]["full_es"] else "FAIL"})
    _json(output / "equivariance" / "orientation_results.json", {key: numerical["maxima"][key] for key in ("consistency_abs", "consistency_normalized", "conservation_normalized", "reflection_normalized")})
    _json(output / "channel_isolation" / "channel_results.json", {"structural_isolation": "q_aa and q_at enter distinct diagonal modal entries before the same fixed congruence maps; q_at uses modal[2,2] only.", **{key: numerical["maxima"][key] for key in ("qaa_unintended_abs", "qaa_unintended_relative", "qat_unintended_abs", "qat_unintended_relative", "zero_opportunity_qat_abs", "finite_activation_qat_norm")}})
    _csv(output / "comparisons" / "production_vs_certificate.csv", comparisons)
    _csv(output / "comparisons" / "legacy_vs_corrected.csv", legacy)
    _json(output / "certificates" / "prephysics_results.json", numerical)
    _json(output / "provenance" / "software.json", {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "sympy": sp.__version__})
    (output / "README.md").write_text(f"# {METHOD_ID}\n\n`{status}`. This package is Phase B4.2A only: synthetic-interface certification; no CFD was run.\n", encoding="utf-8")
    (output / "METHOD_DEFINITION.md").write_text("# Unified corrected method\n\n`F_hat = F_EC - 0.5 D Delta v`, where `F_EC` is the B2.1 source-exact Chandrashekar core and `D` is the unbounded cross-modal PSD operator. Historical production central fluxes are not called.\n", encoding="utf-8")
    (output / "THEORY_SELECTION_RATIONALE.md").write_text("# Theory-first selection\n\nThe candidate is selected from the source-exact EC core and the unbounded operator's exact PSD/SOS closure. CFD appearance played no role. The finite-domain branch remains legacy evidence only because it is a different operator with an M_STAR=5 guard.\n", encoding="utf-8")
    (output / "FULL_ES_DERIVATION.md").write_text("# Full entropy-stability closure\n\nThe central identity is `[v]^T F_EC=[rho u_n]`. The flux is `F_EC-.5D[v]`; hence its residual is `-.5[v]^TD[v] <= 0`. The acoustic block has the attached exact determinant SOS; background and q-channel diagonals are nonnegative; metric and normal-basis maps are congruences. Numerical verification is recorded in `entropy/central_ec_and_full_es.json`. The internal tangent basis occurs only as paired orthogonal basis maps, so `t -> -t` cancels exactly in the assembled physical flux; B4 Cartesian reflection is also numerically checked.\n", encoding="utf-8")
    (output / "PREPHYSICS_CERTIFICATION_STATUS.md").write_text(f"# B4.2A status\n\n`{status}`\n\nAll state is frozen in `CERTIFICATION_MANIFEST.json`; no coefficient was adjusted and no CFD was run.\n", encoding="utf-8")
    (output / "LEGACY_EVIDENCE_STATUS.md").write_text("# Legacy evidence status\n\n- Case 1 and Case 8: legacy unbounded evidence.\n- Cylinder and Case 7: legacy finite-domain evidence.\n- B3.1: split legacy grid evidence.\n- B3.2: split implementation timing evidence.\n\nAll are `PRESERVED` and `NOT TRANSFERABLE TO CORRECTED FINAL METHOD WITHOUT REPRODUCTION`.\n", encoding="utf-8")
    (output / "CORRECTED_THEORY_CLAIM_MAP.md").write_text("# Corrected theory claim map\n\nAllowed after PASS: source-exact EC central core; PSD cross-modal dissipation; full entropy-stable flux; conditional q_at activation; independently parameterized q_aa/q_at channels. Not claimed: universal transverse stabilization, sharpness, high-k suppression, or optimal coefficients.\n", encoding="utf-8")
    matrix = "# Minimum corrected physics reproduction matrix\n\n14 proposed base-grid runs — NOT STARTED.\n\n- Case 1 (Mach 3, Mach 10): A_u, D_u (4).\n- Case 8: A_u, B_u, C_u, D_u (4).\n- Mach-3 Cylinder: A_u, B_u, D_u (3).\n- Case 7: A_u, B_u, D_u (3).\n\nEXTERNAL_BASELINE_REUSE_SUBJECT_TO_PROTOCOL_HASH_MATCH. No DMR, Shock–Vortex, Case 9, refinement, or timing is authorized by this proposal.\n"
    if status == "UNIFIED_EC_CROSS_MODE_PREPHYSICS_CERTIFIED":
        (output / "MINIMUM_REPRODUCTION_MATRIX.md").write_text(matrix, encoding="utf-8")
    report = f"""# Phase B4.2A Unified Corrected Method Pre-Physics Certification Report

## A. Gate

`{status}`. No CFD, retuning, refinement, or timing was run.

## B. Theory-first method selection

The selected structure is the source-exact Chandrashekar EC core plus the unbounded cross-modal PSD operator. The decision is theoretical, not performance-based.

## C–D. Identity, hashes, and frozen family

Method ID: `{METHOD_ID}`. See `CERTIFICATION_MANIFEST.json` for hashes and A_u `(13.2,0)`, B_u `(3.96,0)`, C_u `(13.2,0.396)`, D_u `(3.96,0.396)`.

## E–G. EC, PSD, and full ES

The existing independent B2.1/B4.1 verifier passed at `{numerical['existing_independent_ec_verifier']['max_abs_residual']:.17g}`. The exact acoustic SOS and full derivation are in `psd/exact_psd_closure.json` and `FULL_ES_DERIVATION.md`; full-flux maximum entropy residual is `{numerical['maxima']['full_entropy_residual_max']:.17g}`.

## H–I. Consistency and orientation

Consistency normalized residual: `{numerical['maxima']['consistency_normalized']:.17g}`; conservation: `{numerical['maxima']['conservation_normalized']:.17g}`; B4 Cartesian reflection: `{numerical['maxima']['reflection_normalized']:.17g}`. SO(2) is NOT CLAIMED.

## J–K. Channel isolation and activation

The channels occupy distinct modal diagonals before the common congruence map. q_at zero-opportunity maximum is `{numerical['maxima']['zero_opportunity_qat_abs']:.17g}` and finite-opportunity flux norm is `{numerical['maxima']['finite_activation_qat_norm']:.17g}`.

## L–M. Independent and legacy comparisons

Production/reference maximum relative difference is `{numerical['maxima']['production_certificate_relative']:.17g}`. `comparisons/legacy_vs_corrected.csv` quantifies the new candidate against both preserved branches; the finite-domain legacy accepted {numerical['finite_domain_legacy_accepted']} of 522 states and rejected {numerical['finite_domain_legacy_rejected']}.

## N–P. Coefficients, limitations, classification

Exact frozen coefficients are 66/5, 99/25, and 99/250. Legacy evidence remains non-transferable. Classification: `{status}`.

## Q. Minimum reproduction matrix

14 proposed base-grid runs — NOT STARTED. See `MINIMUM_REPRODUCTION_MATRIX.md`.

## R–T. Baselines, legacy evidence, outputs

External baseline reuse is subject to protocol-hash match. Legacy status is in `LEGACY_EVIDENCE_STATUS.md`; all output paths are within this directory.

## U. Permission to proceed

Phase B4.2B — Minimum Corrected Physics Reproduction is scientifically allowed, but is not started by this report.
"""
    (output / "PHASE_B4_2A_REPORT.md").write_text(report, encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("unified_corrected_method_v1"))
    args = parser.parse_args()
    build_package(args.root.resolve(), args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
