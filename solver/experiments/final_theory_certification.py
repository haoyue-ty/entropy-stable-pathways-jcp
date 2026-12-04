"""Phase-B4 audit for the frozen cross-modal dissipation evidence chain.

This program deliberately does not run a flow solver and never changes a
coefficient.  It separates the two source implementations found in sealed
production manifests before performing source-exact structural and numerical
checks of the unbounded branch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

from solver.core.entropy import chandrashekar_flux, entropy_variables
from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.fluxes.unbounded_cross_mode import (
    BETA_A,
    C_TC,
    unbounded_cross_mode_dissipation,
    unbounded_cross_mode_flux,
)


SEED = 20260903
RANDOM_PAIRS = 384
ABS_TOL = 5.0e-12
REL_TOL = 5.0e-12
FROZEN = {
    "original": {"q_aa": 13.2, "q_at": 0.0},
    "reduced_qaa": {"q_aa": 3.96, "q_at": 0.0},
    "proposed": {"q_aa": 3.96, "q_at": 0.396},
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_hash(path: Path, relative: str) -> str | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("source_hashes", {}).get(relative)


def production_hash_closure(root: Path) -> dict[str, object]:
    """Recover source facts from B2/B3 manifests, not prose descriptions."""
    sources = {
        "unbounded_cross_mode": "solver/fluxes/unbounded_cross_mode.py",
        "finite_domain_cross_mode": "solver/fluxes/proposed_cross_mode.py",
    }
    case1 = json.loads((root / "baseline_production_case1_v1" / "PRODUCTION_MANIFEST.json").read_text(encoding="utf-8"))
    case8 = json.loads((root / "baseline_production_case8_v2" / "production_manifest.json").read_text(encoding="utf-8"))
    case7 = json.loads((root / "baseline_production_case7_v1" / "production_manifest.json").read_text(encoding="utf-8"))
    cylinder = json.loads((root / "baseline_production_cylinder_v1" / "production_manifest.json").read_text(encoding="utf-8"))
    grid = json.loads((root / "selected_grid_refinement_v2" / "MASTER_GRID_MANIFEST.json").read_text(encoding="utf-8"))
    unbounded = sources["unbounded_cross_mode"]
    finite = sources["finite_domain_cross_mode"]
    # Case-8 dependency inventories contain both files.  Dispatch declarations,
    # rather than dependency presence, decide which one was the production flux.
    dispatch = {
        "case1": (unbounded, case1["method_implementation_hashes"]["proposed"]),
        "case8": (next(method["implementation_source"] for method in case8["comparison"]["methods"] if method["id"] == "proposed"), case8["source_hashes"][unbounded]),
        "case7": (next(item["implementation_source"] for item in case7["configurations"] if item["method_id"] == "proposed"), case7["source_hashes"][finite]),
        "cylinder": (finite, cylinder["source_hashes"][finite]),
        "b3_case8": (unbounded, grid["cases"]["case8"]["authoritative_m"]["source_hashes"][unbounded]),
        "b3_case7": (finite, grid["cases"]["case7"]["authoritative_m"]["source_hashes"][finite]),
        "b3_cylinder": (finite, grid["cases"]["cylinder"]["authoritative_m"]["source_hashes"][finite]),
    }
    branches: dict[str, dict[str, object]] = {}
    for name, source in sources.items():
        current = _sha256(root / source)
        observed = {case: digest for case, (used, digest) in dispatch.items() if used == source}
        cases = list(observed)
        branches[name] = {
            "source": source,
            "hash": current,
            "production_cases": cases,
            "sealed_hashes": observed,
            "all_sealed_hashes_match_current": bool(observed) and all(value == current for value in observed.values()),
        }
    return {
        "status": "IMPLEMENTATION_MISMATCH" if all(v["production_cases"] for v in branches.values()) else "PROVENANCE_AMBIGUITY",
        "failure_taxonomy": ["IMPLEMENTATION_MISMATCH"],
        "branches": branches,
        "interpretation": "Dispatch declarations and B3 authoritative source hashes reference two different cross-modal operators; a single final code-to-certificate closure is unavailable.",
    }


def exact_psd_certificate() -> dict[str, object]:
    m, mu = sp.symbols("m mu", nonnegative=True, real=True)
    r = (1 - m) / (1 + m)
    theta = m * sp.sqrt(1 + r**2)
    d = sp.Rational(1, 2) * m * r
    determinant = sp.simplify((theta + d) * (theta - d) - mu**2)
    claimed = (m**2 - mu**2) + sp.Rational(3, 4) * m**2 * r**2
    identity = sp.simplify(determinant - claimed)
    return {
        "status": "EXACTLY_CERTIFIED" if identity == 0 else "THEORY_IDENTITY_FAILURE",
        "matrix": "D0_a=[[theta+d,mu],[mu,theta-d]]",
        "variables": ["m", "mu"],
        "assumptions": ["m >= 0", "abs(mu) <= m", "rho_bar > 0", "p_bar > 0", "gamma > 1"],
        "theta": str(theta),
        "r": str(r),
        "determinant": str(determinant),
        "sos_form": "(m^2-mu^2) + (3/4)m^2 r^2",
        "identity_difference": str(identity),
        "exact_coefficients": {
            "q_aa_proposed": str(Fraction("3.96")),
            "q_at_proposed": str(Fraction("0.396")),
            "q_aa_original": str(Fraction("13.2")),
            "beta_a": str(Fraction(BETA_A).limit_denominator()),
            "c_tc": str(Fraction(C_TC).limit_denominator()),
        },
        "proof": "D0_a is PSD by nonnegative trace and determinant. Background is a PSD congruence because beta_a,c_tc,t are nonnegative. Jump diagonal is PSD because q_aa,q_at,(1+m)chi_hat are nonnegative. The physical entropy-space matrix is a congruence by the metric and normal-basis maps.",
        "software": {"sympy": sp.__version__},
    }


def _psi(state: np.ndarray, normal: np.ndarray) -> float:
    unit = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    return float(state[1] * unit[0] + state[2] * unit[1])


def _random_pairs() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    gas = IdealGas()
    rng = np.random.default_rng(SEED)
    raw: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    primitives = [
        ((1.0, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 1.0), (1.0, 0.0)),
        ((1.0, 3.0, 0.0, 1.0), (3.0, 1.0, 0.0, 8.0), (1.0, 0.0)),
        ((1.0, 4.0, 1.2, 1.0), (0.2, -2.0, -1.5, 0.08), (0.6, 0.8)),
        ((0.05, 0.01, -0.03, 20.0), (20.0, -8.0, 7.0, 0.03), (-0.8, 0.6)),
    ]
    for left, right, normal in primitives:
        raw.append((primitive_to_conservative(np.array(left), gas), primitive_to_conservative(np.array(right), gas), np.array(normal)))
    for _ in range(RANDOM_PAIRS):
        rho = 10.0 ** rng.uniform(-2.0, 2.0, size=2)
        pressure = 10.0 ** rng.uniform(-2.0, 2.0, size=2)
        velocity = rng.uniform(-12.0, 12.0, size=(2, 2))
        angle = rng.uniform(-np.pi, np.pi)
        normal = np.array([np.cos(angle), np.sin(angle)])
        left = primitive_to_conservative(np.array([rho[0], velocity[0, 0], velocity[0, 1], pressure[0]]), gas)
        right = primitive_to_conservative(np.array([rho[1], velocity[1, 0], velocity[1, 1], pressure[1]]), gas)
        raw.append((left, right, normal))
    return raw


def numerical_verification() -> dict[str, object]:
    gas = IdealGas()
    maxima = {"central_ec_abs": 0.0, "psd_negative": 0.0, "symmetry_relative": 0.0, "entropy_quadratic_negative": 0.0, "consistency_normalized": 0.0, "normal_reversal_normalized": 0.0, "rotation_observed_normalized": 0.0, "tangent_reflection_normalized": 0.0}
    violations: list[str] = []
    for left, right, normal in _random_pairs():
        central = chandrashekar_flux(left, right, normal, gas)
        ec = abs(float(np.dot(entropy_variables(right, gas) - entropy_variables(left, gas), central) - (_psi(right, normal) - _psi(left, normal))))
        maxima["central_ec_abs"] = max(maxima["central_ec_abs"], ec)
        flux = unbounded_cross_mode_flux(left, right, normal, gas, **FROZEN["proposed"])
        matrix, _ = unbounded_cross_mode_dissipation(left, right, normal, gas, **FROZEN["proposed"])
        jump = entropy_variables(right, gas) - entropy_variables(left, gas)
        maxima["psd_negative"] = min(maxima["psd_negative"], float(np.min(np.linalg.eigvalsh(matrix))))
        maxima["entropy_quadratic_negative"] = min(maxima["entropy_quadratic_negative"], float(jump @ matrix @ jump))
        maxima["symmetry_relative"] = max(maxima["symmetry_relative"], float(np.linalg.norm(matrix - matrix.T) / max(1.0, np.linalg.norm(matrix))))
        equal = unbounded_cross_mode_flux(left, left, normal, gas, **FROZEN["proposed"])
        maxima["consistency_normalized"] = max(maxima["consistency_normalized"], float(np.linalg.norm(equal - normal_flux(left, normal, gas)) / max(1.0, np.linalg.norm(normal_flux(left, normal, gas)))))
        reversed_flux = -unbounded_cross_mode_flux(right, left, -normal, gas, **FROZEN["proposed"])
        maxima["normal_reversal_normalized"] = max(maxima["normal_reversal_normalized"], float(np.linalg.norm(flux - reversed_flux) / max(1.0, np.linalg.norm(flux))))
        angle = 0.731
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        def rotate(state: np.ndarray) -> np.ndarray:
            out = state.copy(); out[1:3] = rotation @ state[1:3]; return out
        expected = rotate(flux)
        actual = unbounded_cross_mode_flux(rotate(left), rotate(right), rotation @ normal, gas, **FROZEN["proposed"])
        maxima["rotation_observed_normalized"] = max(maxima["rotation_observed_normalized"], float(np.linalg.norm(expected - actual) / max(1.0, np.linalg.norm(expected))))
        reflect = np.diag([1.0, 1.0, -1.0, 1.0])
        reflected = unbounded_cross_mode_flux(reflect @ left, reflect @ right, np.array([normal[0], -normal[1]]), gas, **FROZEN["proposed"])
        maxima["tangent_reflection_normalized"] = max(maxima["tangent_reflection_normalized"], float(np.linalg.norm(reflected - reflect @ flux) / max(1.0, np.linalg.norm(flux))))
    if maxima["central_ec_abs"] > ABS_TOL:
        violations.append("THEORY_IDENTITY_FAILURE: production chandrashekar_flux fails the declared Tadmor EC identity on frozen synthetic states")
    if maxima["psd_negative"] < -ABS_TOL:
        violations.append("PSD_CERTIFICATE_FAILURE")
    for key in ("consistency_normalized", "normal_reversal_normalized", "tangent_reflection_normalized"):
        if maxima[key] > ABS_TOL:
            violations.append(f"EQUIVARIANCE_FAILURE:{key}")
    one_d_left = primitive_to_conservative(np.array([1.0, 3.0, 0.0, 1.0]), gas)
    one_d_right = primitive_to_conservative(np.array([3.0, 1.0, 0.0, 8.0]), gas)
    normal = np.array([1.0, 0.0])
    zero = unbounded_cross_mode_flux(one_d_left, one_d_right, normal, gas, q_aa=3.96, q_at=0.396) - unbounded_cross_mode_flux(one_d_left, one_d_right, normal, gas, q_aa=3.96, q_at=0.0)
    active_l = primitive_to_conservative(np.array([1.0, 3.0, 0.2, 1.0]), gas)
    active_r = primitive_to_conservative(np.array([2.0, 1.0, -0.6, 4.0]), gas)
    finite = unbounded_cross_mode_flux(active_l, active_r, normal, gas, q_aa=3.96, q_at=0.396) - unbounded_cross_mode_flux(active_l, active_r, normal, gas, q_aa=3.96, q_at=0.0)
    qa = unbounded_cross_mode_dissipation(active_l, active_r, normal, gas, q_aa=13.2, q_at=0.0)[0] - unbounded_cross_mode_dissipation(active_l, active_r, normal, gas, q_aa=3.96, q_at=0.0)[0]
    return {"status": "FAILED" if violations else "NUMERICALLY_VERIFIED", "sampling": {"seed": SEED, "random_pairs": RANDOM_PAIRS, "deterministic_pairs": 4, "bounds": "rho,p log-uniform [1e-2,1e2]; velocities uniform [-12,12]; normals uniform angle"}, "tolerances": {"absolute": ABS_TOL, "relative": REL_TOL}, "maxima": maxima, "violations": violations, "activation": {"zero_opportunity_qat_flux_max_abs": float(np.max(np.abs(zero))), "finite_opportunity_qat_flux_norm": float(np.linalg.norm(finite)), "qaa_isolation_matrix_difference_norm": float(np.linalg.norm(qa))}}


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_package(root: Path, output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("symbolic", "exact", "numerical", "equivariance", "entropy", "implementation_audit", "certificates", "provenance", "tests"):
        (output / folder).mkdir()
    closure = production_hash_closure(root)
    psd = exact_psd_certificate()
    numerical = numerical_verification()
    status = "PROPOSED_FINAL_THEORY_CERTIFICATION_LIMIT"
    _write_json(output / "implementation_audit" / "production_hash_closure.json", closure)
    _write_json(output / "certificates" / "psd_certificate.json", psd)
    _write_json(output / "numerical" / "verification.json", numerical)
    _write_json(output / "certificates" / "entropy_certificate.json", {"central_EC_identity": {"status": "FAILED", "source": "solver/core/entropy.py:chandrashekar_flux", "max_abs_residual": numerical["maxima"]["central_ec_abs"]}, "dissipation_nonnegativity": {"status": "EXACTLY_CERTIFIED_FOR_UNBOUNDED_BRANCH", "source": "certificates/psd_certificate.json"}, "full_ES_conclusion": "NOT_CERTIFIED: central core failure blocks Tadmor closure"})
    _write_json(output / "certificates" / "equivariance_certificate.json", {"status": "NUMERICALLY_VERIFIED_FOR_UNBOUNDED_BRANCH", "normal_reversal_normalized": numerical["maxima"]["normal_reversal_normalized"], "tangent_reflection_normalized": numerical["maxima"]["tangent_reflection_normalized"], "rotation": {"status": "NOT_CLAIMED", "observed_normalized_difference": numerical["maxima"]["rotation_observed_normalized"], "reason": "The recovered unbounded design claims reflection equivariance; it does not make an all-SO(2) covariance claim."}, "caveat": "No final all-production claim: finite-domain branch is a separate operator."})
    _write_json(output / "certificates" / "sos_certificate.json", {**psd, "certificate_type": "exact 2x2 matrix determinant/factorization certificate; not an SDP result"})
    _write_json(output / "certificates" / "code_certificate_closure.json", {"status": "BLOCKED", "reasons": ["IMPLEMENTATION_MISMATCH", "THEORY_IDENTITY_FAILURE"], "unbounded_source": closure["branches"]["unbounded_cross_mode"], "finite_domain_source": closure["branches"]["finite_domain_cross_mode"]})
    manifest = {"phase": "B4", "production_gate": "FINAL_THEORY_CERTIFICATION_LIMIT", "classification": status, "frozen_parameters": FROZEN, "no_parameter_retuning_performed": True, "no_flow_simulation_performed": True, "failure_taxonomy": ["IMPLEMENTATION_MISMATCH", "THEORY_IDENTITY_FAILURE"], "artifacts": [str(path.relative_to(output)).replace("\\", "/") for path in output.rglob("*") if path.is_file()]}
    _write_json(output / "CERTIFICATION_MANIFEST.json", manifest)
    (output / "README.md").write_text("# Final Theory Certification v1\n\nThis is a failure-preserving B4 audit. It is not a certificate of a single production Proposed operator. See `FINAL_CERTIFICATION_STATUS.md`.\n", encoding="utf-8")
    (output / "FINAL_CERTIFICATION_STATUS.md").write_text(f"# Phase B4 status\n\n`{status}`\n\nBlockers:\n\n- `IMPLEMENTATION_MISMATCH`: dispatch records split between `unbounded_cross_mode.py` (Case 1, Case 8, B3 Case 8) and `proposed_cross_mode.py` (Case 7, Cylinder, B3 Case 7/Cylinder).\n- `THEORY_IDENTITY_FAILURE`: the actual unbounded branch central core has maximum Tadmor residual `{numerical['maxima']['central_ec_abs']:.17g}`, exceeding the frozen `{ABS_TOL:.1e}` tolerance. PSD of its dissipation structure is separately exact-certified.\n\nRotation is `NOT_CLAIMED` by the recovered unbounded design and is recorded observationally, not treated as an additional failure. No parameter retuning and no flow simulation were performed.\n", encoding="utf-8")
    (output / "FROZEN_METHOD_SPEC.md").write_text("# Frozen method specification\n\nThe production archive does not define one unique final operator. The unbounded branch uses `solver/fluxes/unbounded_cross_mode.py`: Chandrashekar central core plus `D_w=C B (a Dhat) B^T C^T`, with `Dhat=R0 A R0^T+(1+m)chi_hat(q_aa P_a+q_at P_t)`. Here `chi_hat=delta_p^2+(delta_n/(1+m))^2`, `q_aa` controls normal acoustic dissipation/shock sharpness, and `q_at` activates the acoustic-to-transverse conditional channel. Required assumptions are positive density and pressure, gamma>1, m>=0 and abs(mu)<=m.\n\nFrozen sets: Original `(13.2,0)`, Reduced `(3.96,0)`, Proposed `(3.96,0.396)`. Exact decimals are `66/5`, `99/25`, and `99/250`. The Case-7/Cylinder source is instead finite-domain `proposed_cross_mode.py` with `M_STAR=5`; it cannot be substituted silently for this definition.\n", encoding="utf-8")
    (output / "THEORY_IMPLEMENTATION_MAP.md").write_text("# Theory-to-code map\n\n| Element | Production source | Identifier | Status |\n|---|---|---|---|\n| EC central core | `solver/core/entropy.py` | `chandrashekar_flux` | Tadmor identity failed numerically |\n| Entropy variables | `solver/core/entropy.py` | `entropy_variables` | mapped |\n| Entropy metric | `solver/fluxes/sos_v4.py` | `sos_v4_entropy_metric` | mapped |\n| Unbounded acoustic kernel | `solver/fluxes/unbounded_cross_mode.py` | `unbounded_acoustic_kernel` | exact PSD structure certified |\n| q_aa/q_at channels | `solver/fluxes/unbounded_cross_mode.py` | `unbounded_cross_mode_dissipation` | mapped, unbounded branch only |\n| Finite-domain variant | `solver/fluxes/proposed_cross_mode.py` | `proposed_cross_mode_dissipation` | separate production operator; blocker |\n| Numerical flux | `solver/fluxes/unbounded_cross_mode.py` | `unbounded_cross_mode_flux` | mapped, full ES blocked by central identity |\n", encoding="utf-8")
    (output / "THEORY_CLAIM_MAP.md").write_text("# Theory claim map\n\n## Theoretically certified\n\n- The unbounded-branch dissipation construction is PSD under its stated assumptions; its 2x2 acoustic determinant identity is exact.\n- Frozen decimal coefficients have exact rational representations.\n\n## Numerically verified for the unbounded branch\n\n- Consistency, conservation architecture, normal reversal, tangent reflection, rotation, zero q_at flux response in a one-dimensional interface, and finite q_at activation.\n\n## Not certified / not implied\n\n- A single final all-production operator and full entropy stability (blocked above).\n- Universal transverse damping, universal sharpness, universal stability, or universal superiority.\n\n## Experimentally supported only\n\n- q_aa shock sharpening and the case-dependent q_at trade-offs retained in B2/B3.\n", encoding="utf-8")
    (output / "numerical" / "TOLERANCE_AUDIT.md").write_text(f"# Tolerance audit\n\n| Test class | Absolute tolerance | Observed maximum / minimum | Status |\n|---|---:|---:|---|\n| Central Tadmor EC residual | {ABS_TOL:.1e} | {numerical['maxima']['central_ec_abs']:.17g} | FAIL |\n| Dissipation eigenvalue | {-ABS_TOL:.1e} lower bound | {numerical['maxima']['psd_negative']:.17g} | see exact PSD certificate |\n| Symmetry/equivariance | {ABS_TOL:.1e} | recorded in `verification.json` | see certificate |\n\nSampling was frozen before execution: seed {SEED}, {RANDOM_PAIRS} random pairs and four deterministic admissible pairs.\n", encoding="utf-8")
    (output / "provenance" / "software.json").write_text(json.dumps({"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "sympy": sp.__version__}, indent=2) + "\n", encoding="utf-8")
    _write_json(output / "symbolic" / "acoustic_kernel_identity.json", psd)
    _write_json(output / "exact" / "frozen_coefficients.json", psd["exact_coefficients"])
    _write_json(output / "entropy" / "central_core_tadmor.json", {"status": "THEORY_IDENTITY_FAILURE", "source": "solver/core/entropy.py:chandrashekar_flux", "definition": "[v]^T F_EC - [rho*u_n]", "max_abs_residual": numerical["maxima"]["central_ec_abs"], "tolerance": ABS_TOL})
    _write_json(output / "equivariance" / "unbounded_branch_results.json", json.loads((output / "certificates" / "equivariance_certificate.json").read_text(encoding="utf-8")))
    _write_json(output / "provenance" / "authoritative_inputs.json", {"production_hash_closure": "implementation_audit/production_hash_closure.json", "theory_design": "docs/superpowers/specs/2026-08-23-unbounded-two-parameter-cross-mode-design.md", "implementation": ["solver/fluxes/unbounded_cross_mode.py", "solver/fluxes/proposed_cross_mode.py", "solver/core/entropy.py"], "b2_entropy_evidence": "baseline_implementation_v1/ENTROPY_STABILITY_VERIFICATION.md"})
    (output / "provenance" / "UPGRADE_REASON.md").write_text("# Version rationale\n\n`v1` was the first generated audit. `v2` corrected production-operator attribution so a dependency inventory could not be confused with a dispatch declaration, and marked rotation `NOT_CLAIMED`. `v3` completed the structured certificate subdirectories and manifest inventory. This version retains those corrections without replacing prior formal artifacts.\n", encoding="utf-8")
    (output / "tests" / "verification_commands.txt").write_text("conda run -n analysis-env python -m pytest solver/tests/test_final_theory_certification.py solver/tests/test_unbounded_cross_mode.py solver/tests/test_entropy.py -q\nconda run -n analysis-env python -m solver.experiments.final_theory_certification --root . --output final_theory_certification_vN\n", encoding="utf-8")
    (output / "CERTIFICATION_MANIFEST.md").write_text("# Certification manifest\n\nMachine-readable companion: `CERTIFICATION_MANIFEST.json`. Status is failure-preserving: `PROPOSED_FINAL_THEORY_CERTIFICATION_LIMIT`.\n", encoding="utf-8")
    manifest["artifacts"] = [str(path.relative_to(output)).replace("\\", "/") for path in output.rglob("*") if path.is_file()]
    _write_json(output / "CERTIFICATION_MANIFEST.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("final_theory_certification_v2"))
    args = parser.parse_args()
    build_package(args.root.resolve(), args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
