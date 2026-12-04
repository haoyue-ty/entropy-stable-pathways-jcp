"""Read-only D5 audit for Quirk v1.0 transverse excitation and width crossings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from solver.core.boundary import Boundary, BoundarySet, with_ghost_cells
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.experiments import quirk_periodic_odd_even as quirk
from solver.experiments.unbounded_variants import make_unbounded_method


def threshold_crossings(x: np.ndarray, normalized: np.ndarray, threshold: float) -> list[float]:
    """Return every linearly interpolated crossing of a density threshold."""

    x = np.asarray(x, dtype=float)
    values = np.asarray(normalized, dtype=float)
    if x.ndim != 1 or values.shape != x.shape:
        raise ValueError("x and normalized must be matching one-dimensional arrays")
    shifted = values - float(threshold)
    crossings: list[float] = []
    for index in range(x.size - 1):
        left, right = float(shifted[index]), float(shifted[index + 1])
        if left == 0.0:
            crossings.append(float(x[index]))
        if left * right < 0.0:
            fraction = -left / (right - left)
            crossings.append(float(x[index] + fraction * (x[index + 1] - x[index])))
    if x.size and shifted[-1] == 0.0:
        crossings.append(float(x[-1]))
    return crossings


def select_first_crossing_pair(crossings_90: list[float], crossings_10: list[float]) -> tuple[float, float] | None:
    """Match the implementation's first threshold crossings, if both exist."""

    if not crossings_90 or not crossings_10:
        return None
    return float(crossings_90[0]), float(crossings_10[0])


def classify_excitation(*, geometric_change: bool, state_change: bool, max_y_momentum_rhs: float) -> str:
    """Classify the frozen perturbation without prescribing a redesign."""

    if geometric_change:
        return "GEOMETRIC_QUIRK_ACTIVE"
    if state_change and float(max_y_momentum_rhs) != 0.0:
        return "CARTESIAN_STATE_PERTURBATION_ONLY"
    return "TRANSVERSE_MODE_NOT_EXCITED"


def audit_density_crossings(
    density: np.ndarray, x: np.ndarray, *, rho_pre: float, rho_post: float
) -> dict[str, object]:
    """Audit all 10%/90% rowwise crossings and the runner's first-pair choice."""

    density = np.asarray(density, dtype=float)
    normalized = (density - float(rho_pre)) / (float(rho_post) - float(rho_pre))
    rows: list[dict[str, object]] = []
    for index, profile in enumerate(normalized):
        crossings_10 = threshold_crossings(x, profile, 0.1)
        crossings_90 = threshold_crossings(x, profile, 0.9)
        selected = select_first_crossing_pair(crossings_90, crossings_10)
        nearest_local_pair = None
        if crossings_10:
            upstream_90 = [value for value in crossings_90 if value <= crossings_10[0]]
            if upstream_90:
                nearest_local_pair = (upstream_90[-1], crossings_10[0])
        rows.append(
            {
                "row": index,
                "crossings_10": crossings_10,
                "crossings_90": crossings_90,
                "crossing_count_10": len(crossings_10),
                "crossing_count_90": len(crossings_90),
                "selected_pair_90_10": None if selected is None else list(selected),
                "selected_width": None if selected is None else selected[1] - selected[0],
                "nearest_upstream_90_pair_90_10": None if nearest_local_pair is None else list(nearest_local_pair),
                "nearest_upstream_90_width": None if nearest_local_pair is None else nearest_local_pair[1] - nearest_local_pair[0],
            }
        )
    artifact = any(
        int(row["crossing_count_10"]) != 1 or int(row["crossing_count_90"]) != 1
        for row in rows
    )
    return {
        "row_count": len(rows),
        "rows": rows,
        "crossing_selection_artifact": artifact,
        "artifact_reason": "multiple_or_missing_threshold_crossings" if artifact else "unique_first_pair_each_row",
    }


def _initial_geometry() -> tuple[CartesianMesh, IdealGas, np.ndarray, np.ndarray, np.ndarray, BoundarySet]:
    gas = IdealGas()
    mesh = CartesianMesh(nx=quirk.NX, ny=quirk.NY, xlim=quirk.XLIM, ylim=quirk.YLIM)
    pre, post, _ = quirk.quirk_states(gas)
    state = quirk.quirk_initial_state(gas)
    boundaries = BoundarySet(Boundary("inflow", post), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    return mesh, gas, pre, post, state, boundaries


def _shock_zone_columns(mesh: CartesianMesh) -> np.ndarray:
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    return np.abs(x - quirk.SHOCK_POSITION) <= quirk.SHOCK_ZONE_HALF_WIDTH


def _tangential_jump_measure(
    left: np.ndarray, right: np.ndarray, normal: np.ndarray, gas: IdealGas, q_aa: float
) -> tuple[float, float]:
    primitive_left = conservative_to_primitive(left, gas)
    primitive_right = conservative_to_primitive(right, gas)
    delta_velocity = primitive_right[..., 1:3] - primitive_left[..., 1:3]
    normal_vector = np.asarray(normal, dtype=float)
    tangent_component = delta_velocity - np.sum(delta_velocity * normal_vector, axis=-1, keepdims=True) * normal_vector
    tangent_norm = np.linalg.norm(tangent_component, axis=-1)
    method = make_unbounded_method("d5", q_aa=q_aa, q_at=0.0)
    _, diagnostics = method.dissipation(left, right, normal_vector, gas)
    chi_a = np.asarray(diagnostics["chi_hat"], dtype=float)
    return float(np.max(tangent_norm)), float(np.max(chi_a * tangent_norm * tangent_norm))


def audit_initial_variant(q_aa: float) -> dict[str, object]:
    """Recompute only initial-state quantities for one frozen q_aa method."""

    mesh, gas, pre, post, state, boundaries = _initial_geometry()
    zero_state = quirk.quirk_initial_state(gas, epsilon=0.0)
    primitive = conservative_to_primitive(state, gas)
    zone = _shock_zone_columns(mesh)
    variation = {
        name: float(np.max(np.ptp(primitive[:, zone, component], axis=0)))
        for name, component in (("rho", 0), ("u", 1), ("v", 2), ("p", 3))
    }
    method = make_unbounded_method("d5", q_aa=q_aa, q_at=0.0)

    def flux(left: np.ndarray, right: np.ndarray, normal: np.ndarray, local_gas: IdealGas) -> np.ndarray:
        return method.flux_with_diagnostics(left, right, normal, local_gas)[0]

    rhs = finite_volume_rhs(state, mesh, boundaries, flux, gas)
    ghosted = with_ghost_cells(state, boundaries, gas)
    y_left = ghosted[:-1, 1:-1]
    y_right = ghosted[1:, 1:-1]
    y_flux = flux(y_left, y_right, np.array([0.0, 1.0]), gas)
    y_flux_zero = flux(
        with_ghost_cells(zero_state, boundaries, gas)[:-1, 1:-1],
        with_ghost_cells(zero_state, boundaries, gas)[1:, 1:-1],
        np.array([0.0, 1.0]),
        gas,
    )
    x_left = state[:, :-1]
    x_right = state[:, 1:]
    x_jump = _tangential_jump_measure(x_left, x_right, np.array([1.0, 0.0]), gas, q_aa)
    y_jump = _tangential_jump_measure(y_left, y_right, np.array([0.0, 1.0]), gas, q_aa)
    y_face_zone = zone
    max_face_flux = float(np.max(np.abs(y_flux[:, y_face_zone, 2])))
    max_face_flux_delta = float(np.max(np.abs((y_flux - y_flux_zero)[:, y_face_zone, 2])))
    max_rhs = float(np.max(np.abs(rhs[:, zone, 2])))
    state_change = not np.array_equal(state, zero_state)
    geometric_change = False
    return {
        "q_aa": float(q_aa),
        "q_at": 0.0,
        "initial_perturbation": {
            "conservative_cell_states_modified": state_change,
            "mesh_node_coordinates_modified": False,
            "face_normals_modified": False,
            "face_areas_modified": False,
            "explanation": "CartesianMesh has fixed xlim/ylim and finite_volume_rhs supplies constant axis normals; epsilon only changes volume fractions in cell states.",
        },
        "max_transverse_variation_in_shock_zone": variation,
        "max_abs_y_momentum_rhs": max_rhs,
        "transverse_numerical_y_momentum_flux": {
            "max_abs_flux": max_face_flux,
            "max_abs_epsilon_induced_delta_from_epsilon_zero": max_face_flux_delta,
            "face_normal": [0.0, 1.0],
            "shock_zone_x_cell_indices": np.flatnonzero(zone).tolist(),
            "note": "absolute y-momentum flux includes the pressure flux; the epsilon-induced delta isolates the transverse excitation source.",
        },
        "acoustic_to_transverse_channel_measure": {
            "x_faces": {"max_pt_delta_v_norm": x_jump[0], "max_chi_a_times_pt_delta_v_norm_squared": x_jump[1]},
            "y_faces": {"max_pt_delta_v_norm": y_jump[0], "max_chi_a_times_pt_delta_v_norm_squared": y_jump[1]},
            "maximum_over_orientations": {
                "max_pt_delta_v_norm": max(x_jump[0], y_jump[0]),
                "max_chi_a_times_pt_delta_v_norm_squared": max(x_jump[1], y_jump[1]),
            },
            "chi_a_definition": "implementation chi_hat = delta_p^2 + (delta_n/(1+m))^2",
        },
        "v_zero_exact_discrete_invariant": bool(max_rhs == 0.0),
        "classification": classify_excitation(geometric_change=geometric_change, state_change=state_change, max_y_momentum_rhs=max_rhs),
    }


def audit_a_widths(root: Path) -> dict[str, object]:
    """Read existing A density snapshots at the four requested physical times."""

    gas = IdealGas()
    pre, post, _ = quirk.quirk_states(gas)
    times = (20.0, 25.0, 30.0, 35.0)
    reports: list[dict[str, object]] = []
    for time in times:
        path = root / "A_original" / f"density_t{time:07.3f}.npz"
        with np.load(path) as payload:
            density = np.asarray(payload["density"], dtype=float)
            x = np.asarray(payload["x"], dtype=float)
        report = audit_density_crossings(density, x, rho_pre=pre[0], rho_post=post[0])
        selected_widths = [row["selected_width"] for row in report["rows"] if row["selected_width"] is not None]
        report.update({"time": time, "mean_selected_width": float(np.mean(selected_widths)) if selected_widths else None})
        reports.append(report)
    at_25 = next(report for report in reports if report["time"] == 25.0)
    return {
        "variant": "A_original",
        "times": reports,
        "t25_conclusion": (
            "CROSSING_SELECTION_ARTIFACT" if bool(at_25["crossing_selection_artifact"])
            else "UNIQUE_CROSSINGS_NO_SELECTION_ARTIFACT"
        ),
        "t25_interpretation": "The reported width is a crossing-selection artifact when any row has multiple or missing 10%/90% crossings; otherwise the selected first pair is uniquely defined by the stored density field.",
    }


def _markdown(summary: dict[str, object]) -> str:
    lines = ["# D5 Quirk Transverse-Excitation Audit", "", "## Initial-state classification", "", "| Variant | q_aa | max |R_(rho v)| | v=0 invariant | Classification |", "|---|---:|---:|---|---|"]
    for row in summary["initial_variants"]:
        lines.append(f"| {row['variant']} | {row['q_aa']:.3g} | {row['max_abs_y_momentum_rhs']:.6e} | {row['v_zero_exact_discrete_invariant']} | {row['classification']} |")
    lines.extend(["", "The mesh nodes, face normals, and face areas are fixed for both variants; only conservative cell averages change.", "", "## A_original crossing audit", "", "| Time | 10% crossings (row 0) | 90% crossings (row 0) | selected 90%-10% pair | nearest local pair | artifact |", "|---:|---|---|---|---|---|"])
    for report in summary["shock_thickness_crossing_audit"]["times"]:
        row = report["rows"][0]
        format_values = lambda values: ", ".join(f"{value:.6g}" for value in values)
        selected = row["selected_pair_90_10"]
        local = row["nearest_upstream_90_pair_90_10"]
        lines.append(f"| {report['time']:.0f} | {format_values(row['crossings_10'])} | {format_values(row['crossings_90'])} | {selected} (W={row['selected_width']:.6g}) | {local} (W={row['nearest_upstream_90_width']:.6g}) | {report['crossing_selection_artifact']} |")
    lines.extend(["", f"t=25 conclusion: `{summary['shock_thickness_crossing_audit']['t25_conclusion']}`. The ~118-cell value uses the first 90% crossing, rather than the nearest upstream 90% crossing of the same local front.", "", "Detailed per-row crossing locations, fluxes, RHS values, and channel measures are in the companion JSON."])
    return "\n".join(lines) + "\n"


def run_audit(root: Path) -> dict[str, object]:
    """Generate the only two D5 outputs by reading existing states/snapshots."""

    root = Path(root)
    initial = []
    for variant, q_aa in quirk.VARIANTS.items():
        data = audit_initial_variant(q_aa)
        data["variant"] = variant
        initial.append(data)
    summary = {
        "audit": "D5 Quirk Transverse-Excitation Audit",
        "read_only_evolution": True,
        "simulations_rerun": False,
        "q_at_activated": False,
        "initial_variants": initial,
        "shock_thickness_crossing_audit": audit_a_widths(root),
    }
    (root / "d5_quirk_transverse_excitation_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (root / "d5_quirk_transverse_excitation_audit.md").write_text(_markdown(summary), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/quirk_periodic_odd_even_v1"))
    args = parser.parse_args(argv)
    run_audit(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
