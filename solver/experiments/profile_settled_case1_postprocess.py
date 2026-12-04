"""Read-only v2 diagnostics for completed Case 1 PROFILE_SETTLED artifacts.

This program never evolves a candidate, changes a controller, or writes below
the historical result roots.  Each candidate terminal state receives exactly
one frozen-RHS evaluation and one entropy/PSD diagnostic evaluation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet
from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.diagnostics.steady_normal_shock import entropy_psd_margins, normal_shock_reference_scales
from solver.experiments.unbounded_variants import make_unbounded_method


SOURCE_ROOT = Path("results/normal_shock/fast_physics_ssprk3_profile_settled")
DERIVED_ROOT = SOURCE_ROOT / "derived_v2"
NX = 200
Q_AT = 0.0
MAX_STEPS = 100_000
CHECKPOINT_INTERVAL = 100
PROFILE_STREAK_REQUIRED = 3
CANDIDATE_RATIOS = (0.6, 0.3, 0.1, 0.0)
ENTROPY_FLOAT_FIELDS = (
    "entropy_production",
    "minimum_scaled_entropy_margin",
    "minimum_scaled_psd_margin",
)
REQUIRED_PLOTS = (
    "width_ratio_vs_raa.png",
    "shock_aligned_density_mach3.png",
    "shock_aligned_density_mach10.png",
    "tv_trends_vs_raa.png",
    "overshoot_undershoot_trends_vs_raa.png",
)
EXTREMA_PLOT_SERIES = ("O_p+", "O_p-", "density_overshoot", "density_undershoot")
REQUIRED_TABLE_FIELDS = (
    "Mach", "r_aa", "q_aa", "profile_status", "settled", "W10-90", "W/Wref",
    "width_reduction", "TV_p", "TV_rho", "O_p+", "O_p-", "density_overshoot",
    "density_undershoot", "rho_min", "p_min", "final_r_abs",
    "entropy_production", "minimum_scaled_entropy_margin", "minimum_scaled_psd_margin",
    "entropy_psd_passed", "accepted_steps", "pseudo_time", "rejected_trials",
    "minimum_effective_cfl", "mean_effective_cfl", "maximum_effective_cfl",
)


@dataclass
class FrozenDiagnostic:
    """Frozen method, residual, and normalization needed for one terminal audit."""

    gas: IdealGas
    method: Any
    rhs: Callable[[np.ndarray], np.ndarray]
    state_scale: np.ndarray
    dimensionless_factor: float


def slug(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def candidate_specs() -> tuple[tuple[float, float], ...]:
    """The completed, fixed eight-point grid; this function does not run it."""

    return tuple((mach, 13.2 * ratio) for mach in (3.0, 10.0) for ratio in CANDIDATE_RATIOS)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def build_frozen_diagnostic(mach: float, q_aa: float) -> FrozenDiagnostic:
    """Recreate the saved candidate's frozen spatial operator without stepping it."""

    gas = IdealGas()
    mesh = CartesianMesh(nx=NX, ny=1)
    upstream, downstream = normal_shock_states(mach, gas)
    boundaries = BoundarySet(
        Boundary("inflow", upstream), Boundary("inflow", downstream),
        Boundary("periodic"), Boundary("periodic"),
    )
    method = make_unbounded_method(f"profile_settled_postprocess_m{mach:g}_qaa{q_aa:g}", q_aa=q_aa, q_at=Q_AT)

    def rhs(state: np.ndarray) -> np.ndarray:
        flux = lambda left, right, normal, local_gas: method.flux_with_diagnostics(left, right, normal, local_gas)[0]
        return finite_volume_rhs(state, mesh, boundaries, flux, gas)

    scales = normal_shock_reference_scales(
        upstream, downstream, nx=NX, x_min=mesh.xlim[0], x_max=mesh.xlim[1], gas=gas,
    )
    return FrozenDiagnostic(gas, method, rhs, scales.state_scale, scales.dimensionless_factor)


def _entropy_diagnostics(state: np.ndarray, diagnostic: FrozenDiagnostic) -> dict[str, object]:
    left, right = state[0, :-1], state[0, 1:]
    dissipation, details = diagnostic.method.dissipation(left, right, np.array([1.0, 0.0]), diagnostic.gas)
    entropy_jump = entropy_variables(right, diagnostic.gas) - entropy_variables(left, diagnostic.gas)
    production = 0.5 * np.einsum("...i,...ij,...j->...", entropy_jump, dissipation, entropy_jump)
    scale = 0.5 * np.sum(entropy_jump * entropy_jump, axis=-1) * np.linalg.norm(dissipation, ord=2, axis=(-2, -1))
    audit = entropy_psd_margins(
        entropy_production=production,
        entropy_scale=scale,
        psd_eigenvalue=np.asarray(details["acoustic_min_eigenvalue"]),
        psd_norm=np.asarray(details["acoustic_norm"]),
        interface_indices=np.arange(left.shape[0]),
    )
    return {
        "entropy_production": float(np.sum(production)),
        "minimum_scaled_entropy_margin": float(audit.minimum_scaled_entropy_margin),
        "minimum_scaled_psd_margin": float(audit.minimum_scaled_psd_margin),
        "entropy_psd_passed": bool(audit.passed),
    }


def diagnose_saved_final_state(
    state: np.ndarray, *, mach: float, q_aa: float, rhs_override: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, object]:
    """Evaluate a saved final state once; it deliberately performs no time step."""

    diagnostic = build_frozen_diagnostic(mach, q_aa)
    saved = np.asarray(state, dtype=float)
    if saved.shape != (1, NX, 4) or not np.all(np.isfinite(saved)):
        raise ValueError("saved terminal state must be a finite (1, 200, 4) conservative state")
    rhs = diagnostic.rhs if rhs_override is None else rhs_override
    residual = np.asarray(rhs(saved), dtype=float)  # exactly one RHS call in this postprocess.
    if residual.shape != saved.shape or not np.all(np.isfinite(residual)):
        raise ValueError("frozen terminal residual must be finite and state-shaped")
    result = {
        "final_r_abs": float(np.linalg.norm((diagnostic.dimensionless_factor * residual) / diagnostic.state_scale) / np.sqrt(4 * NX)),
        "diagnostic_rhs_evaluations": 1,
    }
    result.update(_entropy_diagnostics(saved, diagnostic))
    if not all(np.isfinite(float(result[field])) for field in ("final_r_abs", *ENTROPY_FLOAT_FIELDS)):
        raise ValueError("terminal residual and entropy diagnostics must be finite")
    return result


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_inventory(path: Path) -> dict[str, object]:
    """Record immutable source-file identity without changing the source."""

    stat = path.stat()
    return {
        "path": str(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _state_sha256(state: np.ndarray) -> str:
    """Hash the numerical state payload, including shape and dtype metadata."""

    array = np.ascontiguousarray(state)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _load_references(source_root: Path) -> list[dict[str, object]]:
    manifest_path = source_root / "case1_profile_settled_manifest.json"
    source_manifest = _read_json(manifest_path)
    references = list(source_manifest.get("references", []))
    if len(references) != 2 or {float(row["mach"]) for row in references} != {3.0, 10.0}:
        raise ValueError("the v1 manifest must provide exactly the two existing r=1 reference rows")
    for row in references:
        if float(row.get("r_aa", float("nan"))) != 1.0:
            raise ValueError("historical references must be r=1 rows")
        row["source_kind"] = "historical_r1_reference"
        row["historical_alignment_snapshot_available"] = False
    return references


def _load_completed_candidates(source_root: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows, inventories = [], []
    for mach, q_aa in candidate_specs():
        case = source_root / "candidates" / f"mach_{int(mach)}_qaa_{slug(q_aa)}"
        row_path, state_path = case / "case_row.json", case / "final_state.npz"
        if not row_path.is_file() or not state_path.is_file():
            raise FileNotFoundError(f"completed candidate artifacts are incomplete: {case}")
        row = _read_json(row_path)
        if not (np.isclose(float(row["mach"]), mach) and np.isclose(float(row["q_aa"]), q_aa)):
            raise ValueError(f"candidate row does not match frozen spec {(mach, q_aa)}")
        with np.load(state_path) as payload:
            state = np.array(payload["state"], copy=True)
        terminal_step = int(row["accepted_steps"])
        terminal_snapshot = case / "checkpoint_states" / f"step_{terminal_step:08d}.npz"
        checkpoints_path = case / "checkpoints.jsonl"
        if not terminal_snapshot.is_file() or not checkpoints_path.is_file():
            raise FileNotFoundError(f"completed candidate provenance is incomplete: {case}")
        with np.load(terminal_snapshot) as payload:
            snapshot_state = np.array(payload["state"], copy=True)
        terminal_state_hash = _state_sha256(state)
        snapshot_state_hash = _state_sha256(snapshot_state)
        state_equal = bool(np.array_equal(state, snapshot_state))
        if not state_equal or terminal_state_hash != snapshot_state_hash:
            raise ValueError(f"terminal state and terminal checkpoint snapshot disagree: {case}")
        row.update(diagnose_saved_final_state(state, mach=mach, q_aa=q_aa))
        row["source_kind"] = "completed_candidate_terminal_state"
        row["source_case_directory"] = str(case)
        row["source_final_state"] = str(state_path)
        snapshots = sorted((case / "checkpoint_states").glob("*.npz"))
        inventories.append({
            "mach": mach, "q_aa": q_aa, "case_directory": str(case),
            "terminal_state": str(state_path), "checkpoint_snapshot_count": len(snapshots),
            "checkpoint_snapshots_directory": str(case / "checkpoint_states"),
            "source_case_row": str(row_path), "source_checkpoints_jsonl": str(checkpoints_path),
            "terminal_checkpoint_snapshot": str(terminal_snapshot), "terminal_accepted_step": terminal_step,
            "terminal_state_sha256": terminal_state_hash, "terminal_snapshot_state_sha256": snapshot_state_hash,
            "terminal_state_equals_checkpoint_snapshot": state_equal,
            "source_file_inventory": {
                "case_row": _file_inventory(row_path), "final_state": _file_inventory(state_path),
                "checkpoints_jsonl": _file_inventory(checkpoints_path), "terminal_checkpoint_snapshot": _file_inventory(terminal_snapshot),
            },
        })
        rows.append(row)
    return rows, inventories


def _table_rows(references: list[dict[str, object]], candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    widths = {float(row["mach"]): float(row["shock_width_cells"]) for row in references}
    all_rows = []
    for mach in (3.0, 10.0):
        all_rows.extend(row for row in references if float(row["mach"]) == mach)
        all_rows.extend(row for row in candidates if float(row["mach"]) == mach)
    output = []
    for row in all_rows:
        width = float(row["shock_width_cells"])
        output.append({
            "Mach": float(row["mach"]), "r_aa": float(row["r_aa"]), "q_aa": float(row["q_aa"]),
            "profile_status": row["profile_status"], "settled": bool(row["settled"]),
            "W10-90": width, "W/Wref": width / widths[float(row["mach"])],
            "width_reduction": 1.0 - width / widths[float(row["mach"])],
            "TV_p": row.get("pressure_tv"), "TV_rho": row.get("density_tv"),
            "O_p+": row.get("pressure_overshoot"), "O_p-": row.get("pressure_undershoot"),
            "density_overshoot": row.get("density_overshoot"), "density_undershoot": row.get("density_undershoot"),
            "rho_min": row.get("rho_min"), "p_min": row.get("p_min"),
            "final_r_abs": row.get("final_r_abs", row.get("r_abs")),
            "entropy_production": row.get("entropy_production"),
            "minimum_scaled_entropy_margin": row.get("minimum_scaled_entropy_margin"),
            "minimum_scaled_psd_margin": row.get("minimum_scaled_psd_margin"),
            "entropy_psd_passed": row.get("entropy_psd_passed"),
            "accepted_steps": row.get("accepted_steps"), "pseudo_time": row.get("pseudo_time"),
            "rejected_trials": row.get("rejected_trials"),
            "minimum_effective_cfl": row.get("minimum_effective_cfl"),
            "mean_effective_cfl": row.get("mean_effective_cfl"),
            "maximum_effective_cfl": row.get("maximum_effective_cfl"),
        })
    return output


def _write_tables(root: Path, rows: list[dict[str, object]]) -> None:
    fields = list(REQUIRED_TABLE_FIELDS)
    with (root / "profile_settled_table_v2.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_json_safe(rows))
    (root / "profile_settled_table_v2.json").write_text(json.dumps(_json_safe({"rows": rows}), indent=2, allow_nan=False), encoding="utf-8")
    def display(value: object) -> str:
        return "" if value is None else (f"{value:.8g}" if isinstance(value, float) else str(value))
    lines = ["# PROFILE_SETTLED postprocess v2", "", "| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    lines.extend("| " + " | ".join(display(row[field]) for field in fields) + " |" for row in rows)
    lines.extend(["", "historical references have no alignment snapshots; their r=1 curves are explicitly omitted from aligned-density plots."])
    (root / "profile_settled_table_v2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_plots(root: Path, table: list[dict[str, object]], candidates: list[dict[str, object]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = root / "plots"
    plots.mkdir()
    fig, axis = plt.subplots()
    for mach in (3.0, 10.0):
        subset = [row for row in table if row["Mach"] == mach]
        axis.plot([row["r_aa"] for row in subset], [row["W/Wref"] for row in subset], marker="o", label=f"M{mach:g}")
    axis.set(xlabel="r_aa", ylabel="W10-90/W_reference"); axis.legend(); fig.tight_layout(); fig.savefig(plots / REQUIRED_PLOTS[0], dpi=180); plt.close(fig)
    for mach in (3.0, 10.0):
        fig, axis = plt.subplots()
        plotted = False
        for row in candidates:
            if float(row["mach"]) != mach:
                continue
            profile = Path(str(row["source_case_directory"])) / "final_profile.csv"
            if profile.is_file():
                data = np.genfromtxt(profile, delimiter=",", names=True)
                if data.size:
                    x = np.atleast_1d(data["x"])
                    density = np.atleast_1d(data["normalized_density"])
                    axis.plot((x - float(row.get("shock_position_x", 0.5))) * NX, density, label=f"r={float(row['r_aa']):g}")
                    plotted = True
        if plotted:
            axis.legend()
        axis.text(0.01, 0.02, "historical r=1 alignment unavailable", transform=axis.transAxes, va="bottom")
        axis.set(xlabel="shock-aligned x / dx", ylabel="normalized density"); fig.tight_layout()
        fig.savefig(plots / f"shock_aligned_density_mach{mach:g}.png", dpi=180); plt.close(fig)
    fig, axis = plt.subplots()
    for mach in (3.0, 10.0):
        subset = [row for row in table if row["Mach"] == mach]
        axis.plot([row["r_aa"] for row in subset], [row["TV_p"] for row in subset], marker="o", label=f"M{mach:g} pressure")
        axis.plot([row["r_aa"] for row in subset], [row["TV_rho"] for row in subset], marker="x", label=f"M{mach:g} density")
    axis.set(xlabel="r_aa", ylabel="total variation"); axis.legend(); fig.tight_layout(); fig.savefig(plots / REQUIRED_PLOTS[3], dpi=180); plt.close(fig)
    fig, axis = plt.subplots()
    for mach in (3.0, 10.0):
        subset = [row for row in table if row["Mach"] == mach]
        x = [row["r_aa"] for row in subset]
        axis.plot(x, [row["O_p+"] for row in subset], marker="o", label=f"M{mach:g} p+")
        axis.plot(x, [row["O_p-"] for row in subset], marker="x", label=f"M{mach:g} p-")
        axis.plot(x, [row["density_overshoot"] for row in subset], marker="s", label=f"M{mach:g} rho+")
        axis.plot(x, [row["density_undershoot"] for row in subset], marker="^", label=f"M{mach:g} rho-")
    axis.set(xlabel="r_aa", ylabel="pressure / density overshoot / undershoot"); axis.legend(ncol=2); fig.tight_layout(); fig.savefig(plots / REQUIRED_PLOTS[4], dpi=180); plt.close(fig)


def postprocess(*, source_root: Path = SOURCE_ROOT, derived_root: Path = DERIVED_ROOT) -> dict[str, object]:
    """Create a new, immutable v2 derived artifact bundle from saved results."""

    source_root, derived_root = Path(source_root), Path(derived_root)
    owned_derived_root = source_root.resolve() / "derived_v2"
    if derived_root.resolve() != owned_derived_root:
        raise ValueError("postprocess output must be exactly the owned derived_v2 root beneath source_root")
    if derived_root.exists():
        # `derived_v2` is the sole postprocessor-owned output and may be regenerated.
        shutil.rmtree(derived_root)
    derived_root.mkdir(parents=True, exist_ok=True)
    references = _load_references(source_root)
    candidates, snapshot_inventory = _load_completed_candidates(source_root)
    table = _table_rows(references, candidates)
    if len(table) != 10:
        raise AssertionError("the v2 postprocess requires exactly ten realized rows")
    _write_tables(derived_root, table)
    _write_plots(derived_root, table, candidates)
    manifest = {
        "version": "derived_v2", "read_only_postprocess": True, "candidate_runner_invoked": False,
        "candidate_evolution": "not performed", "source_root": str(source_root), "derived_root": str(derived_root),
        "candidate_specs": [[mach, round(q_aa, 12)] for mach, q_aa in candidate_specs()],
        "max_steps": MAX_STEPS, "checkpoint_interval": CHECKPOINT_INTERVAL,
        "profile_gate": {"relative_width": 1.0e-3, "relative_pressure_tv": 1.0e-3, "relative_density_tv": 1.0e-3, "pressure_overshoot": 1.0e-3, "pressure_undershoot": 1.0e-3, "shock_position_cells": 0.05, "finite": True, "rho_min": "> 0", "p_min": "> 0", "comparison_lag_records": 10, "streak_required": PROFILE_STREAK_REQUIRED, "scaled_state_rms_is_non_gate": True},
        "controller": {"nominal_cfl": 0.05, "backtrack_factor": 0.5, "accepted_step_growth": 1.25, "rejection_limit": 20},
        "source_paths": {"v1_manifest": str(source_root / "case1_profile_settled_manifest.json"), "v1_csv": str(source_root / "case1_profile_settled_screening.csv"), "candidate_directory": str(source_root / "candidates")},
        "snapshot_inventory": snapshot_inventory,
        "historical_reference_alignment": "unavailable: historical r=1 references lack alignment snapshots",
        "v1_staleness_clarification": "v1 candidate rows predate the saved-final-state residual and entropy/PSD postprocess; v2 derives those fields without rerunning or changing candidates.",
        "references": references, "candidates": candidates, "realized_rows": table,
        "plots": [str(derived_root / "plots" / name) for name in REQUIRED_PLOTS],
    }
    (derived_root / "manifest_v2.json").write_text(json.dumps(_json_safe(manifest), indent=2, allow_nan=False), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--derived-root", type=Path, default=DERIVED_ROOT)
    args = parser.parse_args(argv)
    postprocess(source_root=args.source_root, derived_root=args.derived_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
