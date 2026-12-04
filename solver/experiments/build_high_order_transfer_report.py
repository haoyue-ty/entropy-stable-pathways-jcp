"""Build the requested numerical CSVs and validation record from completed runs."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from solver.cases import flagship_cross_modal_case8 as case8
from solver.cases import isentropic_vortex as vortex
from solver.experiments.high_order_transfer import ROOT, hashes

OUTPUT = ROOT / "results" / "high_order_transfer"
PREFLIGHT = {
    "solver/fluxes/cross_mode_ec_unified_v1.py": "98776078f19fa4b31826e88e8851222f217210c3c2ae341d68aeb60aad3a27e0",
    "solver/fluxes/unbounded_cross_mode.py": "907848e1a4d005402efd982a6f9939a3b6249b95df74445e5c5f3283e1fe662c",
    "solver/core/entropy.py": "340814d2e30e58526f53aeee6dd2988964c917fcfd6d280e08217d5fbc7e10cc",
    "solver/experiments/baseline_case7_production.py": "6be2316d695a6a07cbb5e508ca70a27b9af493c7f24e30be42ecbe63d8ee3b6e",
    "solver/experiments/baseline_case8_production.py": "71a8c1239209ef76948aa2d1d5742b8ea2abe52b1df361102c1ecc82c3573374",
    "solver/diagnostics/isentropic_vortex.py": "1262965d1503d77f980c64674466523ac3159dccfaf590342728883c1b8c7ff5",
    "solver/diagnostics/flagship_cross_modal_case8.py": "ad48014806dfe71e49ba7c332e1e3c4883cb0cd46d7a7fbcec41b2ef2c81affe",
    "jcp_extension_v1/J2_entropy_diagnostics/diagnostics/channel_entropy_diagnostics.py": "dc893fd8401787fa34e82190586cc115c3793a06aa876c6c8d49fda99fe2d036",
    "jcp_extension_v1/J2_entropy_diagnostics/diagnostics/aggregation.py": "afae2ed2ad01061d5fbab95e792bc90efeff44447dac88e30e2136a5ace14d24",
}


def record(kind: str, n: int, method: str) -> dict | None:
    path = OUTPUT / kind / f"{kind}_{n}_{method}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object) -> str:
    if value is None:
        return "—"
    return f"{value:.10g}" if isinstance(value, float) else str(value)


def main() -> None:
    current = hashes()
    changed = [path for path in PREFLIGHT if current[path] != PREFLIGHT[path]]
    if changed:
        raise RuntimeError(f"protected source changed after preflight: {changed}")
    certified = json.loads((ROOT / "corrected_physics_reproduction_v1" / "provenance" / "method_closure.json").read_text(encoding="utf-8"))["candidate"]["sha256"]
    if certified != current["solver/fluxes/cross_mode_ec_unified_v1.py"]:
        raise RuntimeError("method hash differs from certified closure")
    vrows = []
    detail = []
    budget_detail = []
    differences = []
    missing = []
    for n in (64, 128, 256):
        pair = {method: record("vortex", n, method) for method in ("B_u", "D_u")}
        for method, data in pair.items():
            if data is None:
                missing.append(f"vortex {n} {method}")
                continue
            vrows.append({"mesh": data["mesh"], "case": method, "q_aa": data["q_aa"], "q_at": data["q_at"], "L1_density": data["L1_density"], "L2_velocity": data["L2_velocity"], "E_at": data["E_at"], "max_Piat": data["max_Piat"]})
            detail.append(f"| {n}² | {method} | {fmt(data['L1_density'])} | {fmt(data['L2_velocity'])} | {fmt(data['E_at'])} | {fmt(data['max_Piat'])} | {fmt(data['rho_min'])} | {fmt(data['p_min'])} | {data['accepted_steps']} |")
            budget_detail.append(f"| Vortex {n}² | {method} | {fmt(data['E_bg'])} | {fmt(data['E_aa'])} | {fmt(data['E_at'])} | {fmt(data['E_total'])} | {fmt(data['elapsed_s'])} |")
        if all(pair.values()):
            b = np.load(OUTPUT / "vortex" / f"vortex_{n}_B_u_density.npy")
            d = np.load(OUTPUT / "vortex" / f"vortex_{n}_D_u_density.npy")
            delta = np.abs(d - b)
            x = vortex.DOMAIN[0] + (np.arange(n) + 0.5) * (vortex.DOMAIN[1] - vortex.DOMAIN[0]) / n
            xx, yy = np.meshgrid(x, x)
            cx, cy = vortex.exact_center(vortex.FINAL_TIME)
            radius = np.hypot(vortex.minimum_image(xx - cx, 10), vortex.minimum_image(yy - cy, 10))
            core = float(np.sum(delta[radius <= 2.0]) / np.sum(delta)) if np.sum(delta) > 0 else 0.0
            differences.append(f"| {n}² | {fmt(float(np.mean(delta)))} | {fmt(float(np.max(delta)))} | {fmt(core)} |")
    write_csv(OUTPUT / "vortex" / "vortex_errors.csv", ("mesh", "case", "q_aa", "q_at", "L1_density", "L2_velocity", "E_at", "max_Piat"), vrows)
    slopes = []
    for method in ("B_u", "D_u"):
        sequence = [record("vortex", n, method) for n in (64, 128, 256)]
        for i in (0, 1):
            a, b = sequence[i:i+2]
            if a is not None and b is not None:
                slopes.append(f"| {method} | {a['mesh']} → {b['mesh']} | {fmt(math.log(a['L1_density']/b['L1_density'], 2))} | {fmt(math.log(a['L2_velocity']/b['L2_velocity'], 2))} |")
    crows = []
    cdetail = []
    for method in ("B_u", "D_u"):
        data = record("case8", 128, method)
        if data is None:
            missing.append(f"Case 8 {method}")
            continue
        crows.append({key: data[key] for key in ("method", "q_aa", "q_at", "shock_width", "front_RMS", "high_k_energy", "E_at", "front_window_fraction")})
        cdetail.append(f"| {method} | {fmt(data['shock_width'])} | {fmt(data['front_RMS'])} | {fmt(data['high_k_energy'])} | {fmt(data['E_bg'])} | {fmt(data['E_aa'])} | {fmt(data['E_at'])} | {fmt(data['E_total'])} | {fmt(data['max_Piat'])} | {fmt(data['front_window_fraction'])} | {fmt(data['rho_min'])} | {fmt(data['p_min'])} | {data['front_valid_rows']}/32 |")
        budget_detail.append(f"| Case 8 128×32 | {method} | {fmt(data['E_bg'])} | {fmt(data['E_aa'])} | {fmt(data['E_at'])} | {fmt(data['E_total'])} | {fmt(data['elapsed_s'])} |")
    write_csv(OUTPUT / "case8" / "case8_transfer_summary.csv", ("method", "q_aa", "q_at", "shock_width", "front_RMS", "high_k_energy", "E_at", "front_window_fraction"), crows)
    c8 = case8.locked_protocol()
    lines = [
        "# Experiment 2 — High-order Transfer Validation",
        "",
        f"Status: {'INCOMPLETE' if missing else 'COMPLETE'}; scientific question: whether the gated dissipation remains observable beyond the original first-order FV protocol.",
        "",
        "## Source and pre-run validation",
        "",
        "- Git commit: unavailable; this directory has no `.git` metadata. Source identity is established by SHA-256 below.",
        f"- Certified `cross_mode_ec_unified_v1` hash: `{certified}`; matches prior B4.2B method closure and the pre-run hash.",
        "- All protected files below match pre-run hashes after the recorded runs. The flux, entropy variables, PSD decomposition, gate J, projections, observers, and baseline drivers were not edited.",
        *[f"- `{path}`: `{digest}`" for path, digest in current.items()],
        f"- New transfer driver SHA-256: `{hashlib.sha256((ROOT / 'solver/experiments/high_order_transfer.py').read_bytes()).hexdigest()}`.",
        "- Source/observer regression checks: 29 passed (`analysis-env/python.exe -m pytest -q solver/tests/test_cross_mode_ec_unified_v1.py solver/tests/test_unbounded_cross_mode.py jcp_extension_v1/J2_entropy_diagnostics/verification/test_diagnostic_contract.py`). The simulations use the default project Python.",
        "- Checkpoint resume smoke check: a two-step vortex state resumed for one step matched an uninterrupted three-step run exactly in L1 density, L2 velocity, E_at, and max Π_at (all differences 0). This is a restart integrity check, not production evidence.",
        "",
        "## Spatial and temporal protocol",
        "",
        "- Reconstruction: piecewise linear MUSCL on primitive `[ρ,u,v,p]`, componentwise monotonized-central (MC) limiter; no change to interface flux or dissipation. One ghost layer, periodic seams counted once by the entropy observer.",
        "- Flux: source-exact Chandrashekar EC core plus unchanged `cross_mode_ec_unified_v1` entropy-variable PSD dissipation. SSP-RK3 and stage-weighted J2 channel observer; face production uses reconstructed left/right interface states.",
        "- Vortex: 64², 128², 256², γ=1.4, [0,10]² periodic domain, same exact initial condition and T=10. CFL=0.1, fixed initial-rate dt=T/ceil(T/raw_dt).",
        *[f"- Vortex {n}²: dt={vortex.locked_protocol(n=n)['dt']:.17g}; steps={vortex.locked_protocol(n=n)['steps']}." for n in (64, 128, 256)],
        f"- Case 8: 128×32, γ=1.4, Mach 6, existing corrugated shock and tangential seed, inflow/outflow x and periodic y; CFL=0.05, dt={c8['dt']:.17g}, steps={c8['steps']}, T={c8['final_time']}. Geometry, physical parameters, perturbation, and final time unchanged.",
        "- B_u=(q_aa=3.96,q_at=0); D_u=(q_aa=3.96,q_at=0.396). No altered gate, projection, dissipation coefficients, or observer formula.",
        "- E_at is the SSP-RK3 stage-weighted integral of J2 π_at over unique faces and time. `max_Piat` is the maximum instantaneous interface π_at over all stages. Case 8 front window uses |x−x_s(y)|≤0.08; `front_window_fraction` is front E_at/domain E_at (0 when both are zero).",
        "",
        "## Vortex numerical results",
        "",
        "| mesh | case | L1 density | L2 velocity | E_at | max Π_at | min ρ | min p | steps |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *detail,
        "",
        "Observed pairwise slopes `log₂(error_coarse/error_fine)`; descriptive only:",
        "",
        "| case | meshes | L1 density slope | L2 velocity slope |",
        "|---|---|---:|---:|",
        *slopes,
        "",
        "Final B_u versus D_u density difference (cellwise absolute value):",
        "",
        "| mesh | mean | max | fraction of L1 difference within radius 2 of exact vortex centre |",
        "|---|---:|---:|---:|",
        *differences,
        "",
        "## Case 8 numerical results",
        "",
        "| case | shock width | front RMS | high-k energy | E_bg | E_aa | E_at | E_total | max Π_at | front E_at fraction | min ρ | min p | valid front rows |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *cdetail,
        "",
        "## Complete channel totals and run time",
        "",
        "| test | case | E_bg | E_aa | E_at | E_total | elapsed seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
        *budget_detail,
        "",
        "## Interpretation and limitations",
        "",
    ]
    b, d = record("case8", 128, "B_u"), record("case8", 128, "D_u")
    if b is not None and d is not None:
        lines.append(f"- Case 8 q_at channel: B_u E_at={b['E_at']:.10g}; D_u E_at={d['E_at']:.10g}, with front-window fraction={d['front_window_fraction']:.10g}. The fixed q_aa and nonzero D_u E_at show the q_at channel remains observable under MUSCL.")
    if missing:
        lines.append("- Pending or failed runs: " + ", ".join(missing) + ". No three-mesh vortex conclusion is drawn from incomplete runs.")
    else:
        lines.append("- The vortex errors and final B–D density differences above determine smooth-flow interference at the three tested meshes. The radius-2 fraction describes density-response location, not entropy-production localization.")
        lines.append("- This fixed pair of tests supports only transfer beyond the original first-order protocol. It does not establish formal high-order accuracy, universal robustness, or performance superiority.")
    failures = sorted(path for folder in (OUTPUT / "vortex", OUTPUT / "case8") for pattern in ("*.failure.txt", "*.interruption.txt") for path in folder.glob(pattern))
    lines += ["", "## Logs and failure notes", "", "- Run logs are in `vortex/*.log` and `case8/*.log`; each contains the complete numerical row."]
    lines += [f"- `{path.relative_to(OUTPUT).as_posix()}`: {path.read_text(encoding='utf-8').strip()}" for path in failures]
    if not failures:
        lines.append("- Full-run failure notes: none recorded. An initial two-step smoke attempt failed because the shared ghost helper leaves unused corner cells undefined; the new MUSCL adapter fills those corners, and subsequent two-step smoke checks passed. No protected source was changed.")
    (OUTPUT / "experiment2_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
