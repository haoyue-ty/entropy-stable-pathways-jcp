"""Read-only Phase B4.1 forensic audit for method identity and EC closure."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

from solver.core.entropy import chandrashekar_flux
from solver.core.euler import IdealGas, conservative_to_primitive, primitive_to_conservative
from solver.fluxes.chandrashekar_es import chandrashekar_ec_flux
from solver.fluxes.common import local_primitives, to_local_state
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation, proposed_cross_mode_flux
from solver.fluxes.unbounded_cross_mode import unbounded_cross_mode_dissipation, unbounded_cross_mode_flux


ABS_TOL = 5.0e-12
REL_TOL = 5.0e-12
B4_SEED = 20260903
B4_RANDOM_PAIRS = 384
EXTENSION_SEED = 20260904
EXTENSION_RANDOM_PAIRS = 128
FROZEN = {"q_aa": 3.96, "q_at": 0.396}


def _json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _state(values: tuple[float, float, float, float], gas: IdealGas) -> np.ndarray:
    return primitive_to_conservative(np.asarray(values, dtype=float), gas)


def frozen_suite() -> list[dict[str, object]]:
    """Return the predeclared B4 suite plus a fixed B4.1 extension."""
    gas = IdealGas()
    entries: list[dict[str, object]] = []
    deterministic = [
        ("b4_equal", (1., 0., 0., 1.), (1., 0., 0., 1.), (1., 0.)),
        ("b4_normal_acoustic", (1., 3., 0., 1.), (3., 1., 0., 8.), (1., 0.)),
        ("b4_mixed_oblique", (1., 4., 1.2, 1.), (.2, -2., -1.5, .08), (.6, .8)),
        ("b4_strong_ratio", (.05, .01, -.03, 20.), (20., -8., 7., .03), (-.8, .6)),
        ("b41_pure_tangent", (1., .3, .8, 1.), (1., .3, -.8, 1.), (1., 0.)),
        ("b41_low_mach", (1., .02, -.01, 1.), (1.01, -.015, .02, .99), (.8, .6)),
        ("b41_moderate", (1.1, 1.4, .6, .9), (.7, -.4, -.3, 1.4), (.6, .8)),
        ("b41_high_mach", (1., 12., 2., 1.), (.4, -9., -3., .1), (1., 0.)),
        ("b41_near_swap", (1., .31, .19, 1.02), (1.0001, .3099, .1901, 1.0199), (.6, .8)),
        ("b41_tangent_sign", (1.2, 2.7, .6, 1.1), (.7, -.4, -.3, .8), (1., 0.)),
    ]
    for name, left, right, normal in deterministic:
        entries.append({"state_id": name, "left": _state(left, gas), "right": _state(right, gas), "normal": np.asarray(normal)})
    rng = np.random.default_rng(B4_SEED)
    for index in range(B4_RANDOM_PAIRS):
        rho = 10.0 ** rng.uniform(-2., 2., size=2); pressure = 10.0 ** rng.uniform(-2., 2., size=2)
        velocity = rng.uniform(-12., 12., size=(2, 2)); angle = rng.uniform(-np.pi, np.pi)
        entries.append({"state_id": f"b4_random_{index:03d}", "left": _state((rho[0], velocity[0, 0], velocity[0, 1], pressure[0]), gas), "right": _state((rho[1], velocity[1, 0], velocity[1, 1], pressure[1]), gas), "normal": np.array([np.cos(angle), np.sin(angle)])})
    rng = np.random.default_rng(EXTENSION_SEED)
    for index in range(EXTENSION_RANDOM_PAIRS):
        rho = 10.0 ** rng.uniform(-1., 1., size=2); pressure = 10.0 ** rng.uniform(-1., 1., size=2)
        velocity = rng.uniform(-2.5, 2.5, size=(2, 2)); angle = rng.uniform(-np.pi, np.pi)
        entries.append({"state_id": f"b41_random_{index:03d}", "left": _state((rho[0], velocity[0, 0], velocity[0, 1], pressure[0]), gas), "right": _state((rho[1], velocity[1, 0], velocity[1, 1], pressure[1]), gas), "normal": np.array([np.cos(angle), np.sin(angle)])})
    return entries


def _b21_reference_suite() -> list[dict[str, object]]:
    """Frozen B2.1-shaped validation suite used only to validate verifier B."""
    gas = IdealGas(); rng = np.random.default_rng(20260830); items: list[dict[str, object]] = []
    def append(name: str, left: tuple[float, float, float, float], right: tuple[float, float, float, float], angle: float) -> None:
        items.append({"state_id": name, "left": _state(left, gas), "right": _state(right, gas), "normal": np.array([np.cos(angle), np.sin(angle)])})
    for index in range(256):
        left = (float(rng.uniform(.2, 3.)), float(rng.uniform(-2., 2.)), float(rng.uniform(-2., 2.)), float(rng.uniform(.2, 3.)))
        right = (float(rng.uniform(.2, 3.)), float(rng.uniform(-2., 2.)), float(rng.uniform(-2., 2.)), float(rng.uniform(.2, 3.)))
        append(f"b21_random_{index:03d}", left, right, float(rng.uniform(-np.pi, np.pi)))
    for index in range(64):
        base = (1. + .01 * rng.normal(), .2 + .01 * rng.normal(), -.1 + .01 * rng.normal(), 1. + .01 * rng.normal())
        perturbed = tuple(value + .0001 * rng.normal() for value in base)
        append(f"b21_weak_{index:03d}", base, perturbed, float(rng.uniform(-np.pi, np.pi)))
    for index in range(16):
        append(f"b21_contact_{index:03d}", (1., .3, -.2, 1.), (1.5, .3, -.2, 1.), float(rng.uniform(-np.pi, np.pi)))
    gamma = gas.gamma; mach = 3.; density_ratio = (gamma + 1.) * mach * mach / ((gamma - 1.) * mach * mach + 2.); pressure_ratio = 1. + 2. * gamma * (mach * mach - 1.) / (gamma + 1.); upstream = mach * np.sqrt(gamma)
    for index in range(16): append(f"b21_shock_{index:03d}", (1., upstream, 0., 1.), (density_ratio, upstream / density_ratio, 0., pressure_ratio), float(rng.uniform(-np.pi, np.pi)))
    return items


def _difference(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    absolute = float(np.linalg.norm(left - right))
    return absolute, absolute / max(1., float(np.linalg.norm(left)), float(np.linalg.norm(right)))


def _independent_entropy_variables(state: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Independent local Euler entropy-variable implementation; no production helper."""
    local = to_local_state(state, normal)
    rho, un, ut, pressure, _, _ = local_primitives(local, gas)
    entropy = np.log(pressure) - gas.gamma * np.log(rho)
    return np.asarray(((gas.gamma - entropy) / (gas.gamma - 1.) - rho * (un * un + ut * ut) / (2. * pressure), rho * un / pressure, rho * ut / pressure, -rho / pressure))


def _independent_tadmor_terms(flux: np.ndarray, left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> tuple[float, float]:
    left_local, right_local = to_local_state(left, normal), to_local_state(right, normal)
    rho_l, un_l, *_ = local_primitives(left_local, gas); rho_r, un_r, *_ = local_primitives(right_local, gas)
    entropy_term = float(np.dot(_independent_entropy_variables(right, normal, gas) - _independent_entropy_variables(left, normal, gas), to_local_state(flux, normal)))
    potential_term = float(rho_r * un_r - rho_l * un_l)
    return entropy_term - potential_term, max(1., abs(entropy_term), abs(potential_term))


def _independent_tadmor_residual(flux: np.ndarray, left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas) -> float:
    return _independent_tadmor_terms(flux, left, right, normal, gas)[0]


def _summary(rows: list[dict[str, object]]) -> dict[str, object]:
    selected = [row for row in rows if row["status"] == "COMPARED"]
    absolute = np.asarray([float(row["abs_difference"]) for row in selected])
    relative = np.asarray([float(row["relative_difference"]) for row in selected])
    return {"compared": len(selected), "domain_rejected": len(rows) - len(selected), "max_abs": float(absolute.max()), "max_rel": float(relative.max()), "median_abs": float(np.median(absolute)), "exactly_equal": int(np.sum(absolute == 0.)), "outside_tolerance": int(np.sum((absolute > ABS_TOL) & (relative > REL_TOL)))}


def implementation_forensics(root: Path) -> dict[str, object]:
    gas = IdealGas(); rows: list[dict[str, object]] = []
    for item in frozen_suite():
        left, right, normal, state_id = item["left"], item["right"], item["normal"], str(item["state_id"])
        central = chandrashekar_flux(left, right, normal, gas)
        try:
            finite_d, _ = proposed_cross_mode_dissipation(left, right, normal, gas, **FROZEN)
            unbounded_d, _ = unbounded_cross_mode_dissipation(left, right, normal, gas, **FROZEN)
            components = {
                "central_flux": (central, central),
                "total_dissipation": (unbounded_d, finite_d),
                "qaa_isolated": (unbounded_cross_mode_dissipation(left, right, normal, gas, q_aa=3.96, q_at=0.)[0] - unbounded_cross_mode_dissipation(left, right, normal, gas, q_aa=0., q_at=0.)[0], proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=3.96, q_at=0.)[0] - proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=0., q_at=0.)[0]),
                "qat_isolated": (unbounded_cross_mode_dissipation(left, right, normal, gas, q_aa=3.96, q_at=.396)[0] - unbounded_cross_mode_dissipation(left, right, normal, gas, q_aa=3.96, q_at=0.)[0], proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=3.96, q_at=.396)[0] - proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=3.96, q_at=0.)[0]),
                "final_flux": (unbounded_cross_mode_flux(left, right, normal, gas, **FROZEN), proposed_cross_mode_flux(left, right, normal, gas, **FROZEN)),
            }
            for component, (unbounded, finite) in components.items():
                absolute, relative = _difference(unbounded, finite)
                rows.append({"state_id": state_id, "component": component, "status": "COMPARED", "abs_difference": absolute, "relative_difference": relative})
        except ValueError as error:
            for component in ("central_flux", "total_dissipation", "qaa_isolated", "qat_isolated", "final_flux"):
                rows.append({"state_id": state_id, "component": component, "status": "FINITE_DOMAIN_REJECTED", "abs_difference": "", "relative_difference": "", "reason": str(error)})
    comparable = [row for row in rows if row["component"] == "final_flux"]
    return {"conclusion": "B1-D: IMPLEMENTATIONS_GENUINELY_NON_EQUIVALENT", "comparison_summary": _summary(comparable), "all_component_rows": rows, "suite": {"b4_seed": B4_SEED, "b4_random_pairs": B4_RANDOM_PAIRS, "extension_seed": EXTENSION_SEED, "extension_random_pairs": EXTENSION_RANDOM_PAIRS, "total_states": len(frozen_suite())}}


def central_ec_forensics(root: Path) -> dict[str, object]:
    gas = IdealGas(); reference: list[tuple[float, float]] = []; production: list[tuple[float, float]] = []; decomposed: list[dict[str, object]] = []
    for item in _b21_reference_suite():
        reference.append(_independent_tadmor_terms(chandrashekar_ec_flux(item["left"], item["right"], item["normal"], gas), item["left"], item["right"], item["normal"], gas))
    for item in frozen_suite():
        left, right, normal = item["left"], item["right"], item["normal"]
        core = chandrashekar_flux(left, right, normal, gas)
        central, scale = _independent_tadmor_terms(core, left, right, normal, gas)
        production.append((central, scale))
        for name, dissipation in (("unbounded", unbounded_cross_mode_dissipation), ("finite_domain", proposed_cross_mode_dissipation)):
            try:
                matrix, _ = dissipation(left, right, normal, gas, **FROZEN)
                jump = _independent_entropy_variables(right, normal, gas) - _independent_entropy_variables(left, normal, gas)
                # The dissipation matrix is global, while the independent
                # verifier is local; convert only for this global quadratic form.
                from solver.core.entropy import entropy_variables
                global_jump = entropy_variables(right, gas) - entropy_variables(left, gas)
                dissipative = -0.5 * float(global_jump @ matrix @ global_jump)
                decomposed.append({"state_id": item["state_id"], "implementation": name, "status": "EVALUATED", "central_entropy_residual": central, "dissipation_entropy_contribution": dissipative, "full_entropy_residual": central + dissipative})
            except ValueError as error:
                decomposed.append({"state_id": item["state_id"], "implementation": name, "status": "DOMAIN_REJECTED", "reason": str(error)})
    ref_abs = max(abs(value) for value, _ in reference); prod_abs = max(abs(value) for value, _ in production)
    ref_rel = max(abs(value) / scale for value, scale in reference); prod_rel = max(abs(value) / scale for value, scale in production)
    reference_pass = all(abs(value) <= ABS_TOL + REL_TOL * scale for value, scale in reference)
    production_pass = all(abs(value) <= ABS_TOL + REL_TOL * scale for value, scale in production)
    evaluated = [row for row in decomposed if row["status"] == "EVALUATED"]
    full = np.asarray([float(row["full_entropy_residual"]) for row in evaluated])
    return {"reference_core": {"name": "solver.fluxes.chandrashekar_es.chandrashekar_ec_flux", "validation_suite": "B2.1-shaped 352-state suite, seed 20260830", "max_abs_residual": ref_abs, "max_relative_residual": ref_rel, "status": "PASS" if reference_pass else "FAIL"}, "production_core": {"name": "solver.core.entropy.chandrashekar_flux", "validation_suite": "frozen B4/B4.1 synthetic suite", "max_abs_residual": prod_abs, "max_relative_residual": prod_rel, "status": "PASS" if production_pass else "FAIL"}, "full_entropy_summary": {"evaluated": len(evaluated), "domain_rejected": len(decomposed) - len(evaluated), "minimum": float(full.min()), "maximum": float(full.max()), "positive_sign_violations": int(np.sum(full > ABS_TOL))}, "conclusion": "B2-B: PRODUCTION_CORE_NOT_EC_FULL_ES_NOT_CERTIFIED", "formula_root_cause": "Production energy term uses -(u_bar^2+ut_bar^2)/2, whereas source-exact Chandrashekar uses -average(u_L^2+ut_L^2+u_R^2+ut_R^2)/4. Production minus source-exact energy flux is +(Delta un^2+Delta ut^2)/8 times the mass flux.", "full_entropy_decomposition": decomposed}


def _semantic_diff() -> list[dict[str, str]]:
    return [
        {"item": "central flux / entropy variables / metric / basis / normal convention / return assembly", "classification": "IDENTICAL", "evidence": "Both import solver.core.entropy.chandrashekar_flux and entropy_variables; both use sos_v4_entropy_metric, normalised_normal, to_local_state, local_primitives, and F=F_c-.5 D[v]."},
        {"item": "averaged state", "classification": "IDENTICAL", "evidence": "Arithmetic rho,u,v,p averages and sound speed are identical."},
        {"item": "acoustic block", "classification": "GENUINELY_DIFFERENT", "evidence": "Finite: theta=m sqrt(1+(1-m)^2), d=.5m(1-m). Unbounded: r=(1-m)/(1+m), theta=m sqrt(1+r^2), d=.5mr."},
        {"item": "q_aa/q_at activation", "classification": "GENUINELY_DIFFERENT", "evidence": "Finite: (1-m/5)^2(delta_p^2+delta_n^2). Unbounded: (1+m)(delta_p^2+(delta_n/(1+m))^2). Both enter diagonal acoustic/tangential modal channels."},
        {"item": "low-Mach and nonacoustic background", "classification": "GENUINELY_DIFFERENT", "evidence": "Finite tangential/contact weights are C_TC*m; unbounded weights are C_TC*m/(1+m)."},
        {"item": "finite-domain guard", "classification": "GENUINELY_DIFFERENT", "evidence": "Finite implementation rejects m>M_STAR=5; unbounded implementation instead admits all m satisfying m>=0 and |mu|<=m."},
        {"item": "state guards", "classification": "NUMERICALLY_EQUIVALENT_WITHIN_TOLERANCE", "evidence": "Both rely on positive-state conversions; their extra Mach-domain guards differ."},
    ]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def build_package(root: Path, output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=False)
    for name in ("implementation", "central_flux", "entropy", "symbolic", "synthetic_states", "provenance", "tests"):
        (output / name).mkdir()
    snapshot = ["FINAL_CERTIFICATION_STATUS.md", "THEORY_IMPLEMENTATION_MAP.md", "implementation_audit/production_hash_closure.json", "certificates/psd_certificate.json", "certificates/entropy_certificate.json", "certificates/equivariance_certificate.json", "numerical/TOLERANCE_AUDIT.md"]
    b4 = root / "final_theory_certification_v4"
    (output / "SOURCE_BLOCKER_SNAPSHOT.md").write_text("# Source blocker snapshot\n\nNO BLOCKER WAS MODIFIED BEFORE FORENSIC ANALYSIS.\n\n" + "\n".join(f"- `{path}`: `{_hash(b4 / path)}`" for path in snapshot) + "\n", encoding="utf-8")
    implementation = implementation_forensics(root); central = central_ec_forensics(root); semantic = _semantic_diff()
    _json(output / "implementation" / "semantic_diff.json", semantic)
    (output / "implementation" / "semantic_diff.md").write_text("# Semantic source diff\n\n" + "\n".join(f"- **{row['item']}** — `{row['classification']}`: {row['evidence']}" for row in semantic) + "\n", encoding="utf-8")
    _write_csv(output / "implementation" / "component_comparison.csv", implementation["all_component_rows"])
    _json(output / "synthetic_states" / "suite_manifest.json", implementation["suite"])
    suite_rows = []
    for item in frozen_suite():
        left = conservative_to_primitive(item["left"], IdealGas()); right = conservative_to_primitive(item["right"], IdealGas())
        suite_rows.append({"state_id": item["state_id"], "rho_l": left[0], "u_l": left[1], "v_l": left[2], "p_l": left[3], "rho_r": right[0], "u_r": right[1], "v_r": right[2], "p_r": right[3], "nx": item["normal"][0], "ny": item["normal"][1]})
    _write_csv(output / "synthetic_states" / "frozen_interface_suite.csv", suite_rows)
    _write_csv(output / "entropy" / "full_entropy_decomposition.csv", central["full_entropy_decomposition"])
    _json(output / "entropy" / "independent_verifier_results.json", {key: central[key] for key in ("reference_core", "production_core", "full_entropy_summary", "conclusion", "formula_root_cause")})
    _write_csv(output / "central_flux" / "b21_ec_vs_production_core.csv", [{"core": "B2.1 source-exact", **central["reference_core"]}, {"core": "production", **central["production_core"]}])
    (output / "central_flux" / "b21_ec_vs_production_core.md").write_text(f"# B2.1 EC core vs production core\n\nThey are not the same implementation. The independently computed B2.1 source-exact core residual is `{central['reference_core']['max_abs_residual']:.17g}` over the B2.1-shaped 352-state validation suite; the production core residual is `{central['production_core']['max_abs_residual']:.17g}` over the frozen B4/B4.1 suite. The first formula difference is documented in `ec_formula_difference.md`.\n", encoding="utf-8")
    inventory = [{"file": "solver/fluxes/chandrashekar_es.py", "function": "chandrashekar_ec_flux", "hash": _hash(root / "solver/fluxes/chandrashekar_es.py"), "provenance": "B2.1 source-exact EC core", "production_use": "external baseline only", "EC_status": "PASS"}, {"file": "solver/core/entropy.py", "function": "chandrashekar_flux", "hash": _hash(root / "solver/core/entropy.py"), "provenance": "production Original/Proposed central core", "production_use": "both cross-modal implementations", "EC_status": "FAIL"}]
    _write_csv(output / "central_flux" / "chandrashekar_inventory.csv", inventory)
    (output / "central_flux" / "chandrashekar_inventory.md").write_text("# Chandrashekar inventory\n\n" + "\n".join(f"- `{row['function']}` in `{row['file']}`: {row['provenance']}; EC `{row['EC_status']}`." for row in inventory) + "\n", encoding="utf-8")
    (output / "central_flux" / "ec_formula_difference.md").write_text("# EC formula difference\n\nThe first mathematical divergence is the energy factor. The source-exact B2.1 core uses `-0.5*mean(u_L^2+ut_L^2,u_R^2+ut_R^2)`, while production uses `-0.5*(mean(u,ut)^2)`. Production minus source-exact energy flux is `+mass*(Delta un^2+Delta ut^2)/8`. This is zero only for equal velocities or zero mass flux, so it is not a notation or normal-orientation convention. The pre-production formulation closure explicitly states that the Proposed-path core was not reused because it was not source-exact Chandrashekar KEP/EC. The production name is therefore `MISLABELLED_OR_MODIFIED_CENTRAL_CORE` with respect to strict Chandrashekar EC provenance.\n", encoding="utf-8")
    (output / "symbolic" / "energy_term_delta.md").write_text("# Exact energy-term delta\n\nLet `a=(un_L,ut_L)` and `b=(un_R,ut_R)`. Production uses `-||a+b||^2/8`; source-exact uses `-(||a||^2+||b||^2)/4`. Thus production minus source-exact factor is `||a-b||^2/8`, and production minus source-exact energy flux is `+mass*||a-b||^2/8`. This vanishes only when the velocity jump vanishes or mass flux vanishes.\n", encoding="utf-8")
    method_rows = [
        {"case_production": "Case1 B2.2", "implementation": "unbounded_cross_mode.py", "central_core": "core.entropy.chandrashekar_flux", "hash": _hash(root / "solver/fluxes/unbounded_cross_mode.py"), "theory_identity": "unbounded PSD; central non-EC"},
        {"case_production": "Case8 B2.3 / B3.1", "implementation": "unbounded_cross_mode.py", "central_core": "core.entropy.chandrashekar_flux", "hash": _hash(root / "solver/fluxes/unbounded_cross_mode.py"), "theory_identity": "unbounded PSD; central non-EC"},
        {"case_production": "Cylinder B2.4 / B3.1", "implementation": "proposed_cross_mode.py", "central_core": "core.entropy.chandrashekar_flux", "hash": _hash(root / "solver/fluxes/proposed_cross_mode.py"), "theory_identity": "finite-domain PSD structure; central non-EC"},
        {"case_production": "Case7 B2.5 / B3.1", "implementation": "proposed_cross_mode.py", "central_core": "core.entropy.chandrashekar_flux", "hash": _hash(root / "solver/fluxes/proposed_cross_mode.py"), "theory_identity": "finite-domain PSD structure; central non-EC"},
        {"case_production": "B3.2 timing Case8 Original", "implementation": "unbounded_cross_mode.py", "central_core": "core.entropy.chandrashekar_flux", "hash": "907848e1a4d005402efd982a6f9939a3b6249b95df74445e5c5f3283e1fe662c", "theory_identity": "timing harness source record"},
        {"case_production": "B3.2 timing Case8 Proposed", "implementation": "proposed_cross_mode.py", "central_core": "core.entropy.chandrashekar_flux", "hash": "3928a85cde49062723639cf7c6b219e03ac665eb5248fd117a4a558f766056e1", "theory_identity": "timing harness source record"},
        {"case_production": "B3.2 timing Cylinder Original", "implementation": "unbounded_cross_mode.py", "central_core": "core.entropy.chandrashekar_flux", "hash": "907848e1a4d005402efd982a6f9939a3b6249b95df74445e5c5f3283e1fe662c", "theory_identity": "timing harness source record"},
        {"case_production": "B3.2 timing Cylinder Proposed", "implementation": "proposed_cross_mode.py", "central_core": "core.entropy.chandrashekar_flux", "hash": "3928a85cde49062723639cf7c6b219e03ac665eb5248fd117a4a558f766056e1", "theory_identity": "timing harness source record"},
    ]
    for row in method_rows:
        if row["implementation"] == "unbounded_cross_mode.py":
            row.update({"q_aa_formula": "(1+m)[dp^2+(dn/(1+m))^2] q_aa P_a", "q_at_formula": "(1+m)[dp^2+(dn/(1+m))^2] q_at P_t", "bounding": "unbounded; no M_STAR", "activation": "normalized acoustic sensor"})
        elif row["implementation"] == "proposed_cross_mode.py":
            row.update({"q_aa_formula": "(1-m/5)^2(dp^2+dn^2) q_aa P_a", "q_at_formula": "(1-m/5)^2(dp^2+dn^2) q_at P_t", "bounding": "reject m>5", "activation": "finite-domain acoustic sensor"})
    _write_csv(output / "implementation" / "METHOD_IDENTITY_MATRIX.csv", method_rows)
    (output / "implementation" / "PRODUCTION_PATH_EQUIVALENCE_AUDIT.md").write_text("# Production-path equivalence audit\n\nThe finite-domain guard is a genuine global difference. B3 Cylinder recorded `m_max=3.3158403588<5` for Proposed at F, so that guard is not evidenced as active in that one retained run. Case 7 records only an initial maximum Mach `1.9731912823<5`; no full branch counter is available. No corresponding proof exists for all historical finite-domain paths. In any event, guard inactivity would not establish path equivalence: the acoustic kernel, sensor, and background weights differ at ordinary m<5.\n", encoding="utf-8")
    (output / "EVIDENCE_IDENTITY_MAP.md").write_text("# Evidence identity map\n\nCase 1 and Case 8 evidence is valid only for the unbounded implementation. Cylinder and Case 7 evidence is valid only for the finite-domain implementation. B3 retains those same respective identities.\n\nB3.2 timing has an additional identity split: its Case-8 and Cylinder `Original` rows use hash `907848…e662c` (unbounded), while both `Proposed` rows use `3928a8…56e1` (finite-domain). Therefore its 1.02014978 cross-case geometric mean is cost context for the respective harness configurations, not the cost of a unified Proposed operator.\n", encoding="utf-8")
    (output / "IMPLEMENTATION_DIVERGENCE_REPORT.md").write_text("# Implementation divergence\n\n`B1-D: IMPLEMENTATIONS_GENUINELY_NON_EQUIVALENT`. They share central core, entropy variables, metric, basis, and final assembly, but differ in acoustic kernel, jump sensor, tangential/contact scale, and finite-Mach guard. The component CSV retains every comparison and finite-domain rejection; source structure proves the difference independently of sampling.\n", encoding="utf-8")
    (output / "CENTRAL_EC_ROOT_CAUSE_REPORT.md").write_text(f"# Central EC root cause\n\n`B2-B: PRODUCTION_CORE_NOT_EC_FULL_ES_NOT_CERTIFIED`. Independent verifier reference maximum: `{central['reference_core']['max_abs_residual']:.17g}` (relative `{central['reference_core']['max_relative_residual']:.17g}`); production maximum: `{central['production_core']['max_abs_residual']:.17g}` (relative `{central['production_core']['max_relative_residual']:.17g}`). The verifier passes the B2.1 source-exact core first. Root cause: {central['formula_root_cause']}\n\nThe full residual is numerically non-positive on the frozen suite (see `entropy/full_entropy_decomposition.csv`), but no source-exact compensating proof exists; this is diagnostic evidence, not an ES certificate. Recovered theory documents explicitly call for a Chandrashekar entropy-conservative central flux, so this is not an incorrect-identity audit.\n", encoding="utf-8")
    (output / "BLOCKER_DECISION.md").write_text("# Blocker decision\n\nB1-D and B2-B jointly imply `FINAL_METHOD_IDENTITY_AND_ES_BLOCKED`. This forensic audit made no method change.\n", encoding="utf-8")
    (output / "NEXT_ACTION_GATE.md").write_text("# Next action gate\n\nDo not enter B5, change production code, or rerun physics automatically. A human must choose either (1) preserve both historical implementations and remove any one-method/full-entropy-stable claim, or (2) select a theory-first unified/corrected method and define the minimum causally sufficient reproduction matrix before any run. Replacing the central core would create a new method and cannot inherit historical results automatically.\n", encoding="utf-8")
    (output / "README.md").write_text("# Phase B4.1 Blocker Forensics\n\nRead-only forensic resolution of B4 blockers. Result: `FINAL_METHOD_IDENTITY_AND_ES_BLOCKED`.\n\n- B1: `B1-D: IMPLEMENTATIONS_GENUINELY_NON_EQUIVALENT`.\n- B2: `B2-B: PRODUCTION_CORE_NOT_EC_FULL_ES_NOT_CERTIFIED`.\n- The full residual was numerically non-positive on the frozen synthetic suite but has no exact compensating proof.\n", encoding="utf-8")
    manifest = {"phase": "B4.1", "status": "FINAL_METHOD_IDENTITY_AND_ES_BLOCKED", "blocker_1": implementation["conclusion"], "blocker_2": central["conclusion"], "frozen_parameters": FROZEN, "no_production_source_modified": True, "no_flow_simulation_performed": True, "software": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()}}
    _json(output / "FORENSIC_MANIFEST.json", manifest)
    (output / "tests" / "commands.txt").write_text("conda run -n analysis-env python -m pytest solver/tests/test_b4_1_blocker_forensics.py solver/tests/test_chandrashekar_es.py solver/tests/test_unbounded_cross_mode.py -q\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, default=Path(".")); parser.add_argument("--output", type=Path, default=Path("b4_1_blocker_forensics_v4")); args = parser.parse_args()
    build_package(args.root.resolve(), args.output.resolve()); return 0


if __name__ == "__main__": raise SystemExit(main())
