"""General structured 2-D curvilinear finite-volume solver with exact GCL.

Designed for geometrically perturbed structured grids such as the authentic
Quirk (1994) odd-even centerline-perturbed shock duct, while reducing identically
to Cartesian finite volumes when grid perturbation vanishes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from solver.core.boundary import Boundary, BoundarySet
from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.entropy import entropy_variables
from solver.core.euler import (
    IdealGas,
    conservative_to_primitive,
    primitive_to_conservative,
    sound_speed,
)
from solver.core.finite_volume import NumericalFlux
from solver.fluxes.baselines_tangential import tangential_baseline_flux_with_entropy


def _outward_edge_vector(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Return outward length-weighted normal vector for CCW edge start -> end."""
    edge = end - start
    return np.stack((edge[..., 1], -edge[..., 0]), axis=-1)


@dataclass(frozen=True)
class StructuredQuadMesh:
    """General structured 2-D quadrilateral mesh indexed as ``(ny, nx)`` cells.

    ``vertices`` has shape ``(ny + 1, nx + 1, 2)`` with ``(x, y)`` coordinates
    increasing along axis 1 (``i``) and axis 0 (``j``), respectively.
    """

    vertices: np.ndarray
    ny: int = field(init=False)
    nx: int = field(init=False)
    areas: np.ndarray = field(init=False, repr=False)
    cell_centers: np.ndarray = field(init=False, repr=False)
    # xi-faces (vertical-like): shape (ny, nx + 1, 2), pointing from left (i-1) to right (i).
    xi_face_vectors: np.ndarray = field(init=False, repr=False)
    xi_face_lengths: np.ndarray = field(init=False, repr=False)
    xi_face_normals: np.ndarray = field(init=False, repr=False)
    xi_face_centers: np.ndarray = field(init=False, repr=False)
    # eta-faces (horizontal-like): shape (ny + 1, nx, 2), pointing from lower (j-1) to upper (j).
    eta_face_vectors: np.ndarray = field(init=False, repr=False)
    eta_face_lengths: np.ndarray = field(init=False, repr=False)
    eta_face_normals: np.ndarray = field(init=False, repr=False)
    eta_face_centers: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        verts = np.asarray(self.vertices, dtype=float)
        if verts.ndim != 3 or verts.shape[-1] != 2 or verts.shape[0] < 2 or verts.shape[1] < 2:
            raise ValueError("vertices must have shape (ny + 1, nx + 1, 2) with ny, nx >= 1")
        ny = verts.shape[0] - 1
        nx = verts.shape[1] - 1

        a = verts[:-1, :-1]  # (j, i)
        b = verts[:-1, 1:]   # (j, i+1)
        c = verts[1:, 1:]    # (j+1, i+1)
        d = verts[1:, :-1]   # (j+1, i)

        # Translation-invariant exact quadrilateral area: 0.5 * (C - A) x (D - B).
        d1 = c - a
        d2 = d - b
        areas = 0.5 * (d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0])
        if np.any(areas <= 0.0) or not np.all(np.isfinite(areas)):
            raise ValueError("structured quad mesh has non-positive or non-finite cell area")

        # xi-face (j, i): edge from (j, i) to (j+1, i), outward for left cell (j, i-1).
        xi_vec = _outward_edge_vector(verts[:-1, :], verts[1:, :])
        xi_len = np.linalg.norm(xi_vec, axis=-1)
        if np.any(xi_len <= 0.0):
            raise ValueError("degenerate xi-face length")
        xi_norm = xi_vec / xi_len[..., None]
        xi_mid = 0.5 * (verts[:-1, :] + verts[1:, :])

        # eta-face (j, i): CCW top edge of cell (j-1, i) runs from (j, i+1) to (j, i).
        eta_vec = _outward_edge_vector(verts[:, 1:], verts[:, :-1])
        eta_len = np.linalg.norm(eta_vec, axis=-1)
        if np.any(eta_len <= 0.0):
            raise ValueError("degenerate eta-face length")
        eta_norm = eta_vec / eta_len[..., None]
        eta_mid = 0.5 * (verts[:, :-1] + verts[:, 1:])

        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "ny", ny)
        object.__setattr__(self, "nx", nx)
        object.__setattr__(self, "areas", areas)
        object.__setattr__(self, "cell_centers", 0.25 * (a + b + c + d))
        object.__setattr__(self, "xi_face_vectors", xi_vec)
        object.__setattr__(self, "xi_face_lengths", xi_len)
        object.__setattr__(self, "xi_face_normals", xi_norm)
        object.__setattr__(self, "xi_face_centers", xi_mid)
        object.__setattr__(self, "eta_face_vectors", eta_vec)
        object.__setattr__(self, "eta_face_lengths", eta_len)
        object.__setattr__(self, "eta_face_normals", eta_norm)
        object.__setattr__(self, "eta_face_centers", eta_mid)

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    def max_gcl_error(self) -> float:
        """Return max norm of outward face-vector closure sum per cell (analytic zero)."""
        closure = (
            self.xi_face_vectors[:, 1:]
            - self.xi_face_vectors[:, :-1]
            + self.eta_face_vectors[1:, :]
            - self.eta_face_vectors[:-1, :]
        )
        return float(np.max(np.linalg.norm(closure, axis=-1)))


def quirk_1994_mesh(
    *,
    nx: int = 400,
    ny: int = 20,
    xlim: tuple[float, float] = (0.0, 400.0),
    ylim: tuple[float, float] = (0.0, 20.0),
    delta_y: float = 1.0e-6,
    mid_row: int | None = None,
) -> StructuredQuadMesh:
    """Build the authentic Quirk (1994) odd-even centerline-perturbed shock duct mesh.

    Perturbs the centerline grid vertices ``Y[j_mid, i] += (-1)^i * delta_y`` while
    keeping the top and bottom duct walls strictly flat.
    """
    if ny < 2 or nx < 2:
        raise ValueError("Quirk mesh requires nx >= 2 and ny >= 2")
    x_nodes = np.linspace(float(xlim[0]), float(xlim[1]), nx + 1)
    y_nodes = np.linspace(float(ylim[0]), float(ylim[1]), ny + 1)
    dy = (float(ylim[1]) - float(ylim[0])) / ny
    if abs(float(delta_y)) >= 0.45 * dy:
        raise ValueError(f"|delta_y|={abs(delta_y)} must stay below 0.45*dy={0.45 * dy}")
    x_grid, y_grid = np.meshgrid(x_nodes, y_nodes, indexing="xy")
    j_mid = ny // 2 if mid_row is None else int(mid_row)
    if not (0 < j_mid < ny):
        raise ValueError(f"mid_row={j_mid} must be an interior horizontal grid line")
    signs = (-1.0) ** np.arange(nx + 1)
    y_grid[j_mid, :] += float(delta_y) * signs
    vertices = np.stack((x_grid, y_grid), axis=-1)
    return StructuredQuadMesh(vertices=vertices)


def _boundary_ghost_state(
    interior: np.ndarray,
    opposite: np.ndarray,
    outward_normal: np.ndarray,
    boundary: Boundary,
    gas: IdealGas,
) -> np.ndarray:
    """Construct ghost states along a curvilinear boundary face."""
    if boundary.kind == "periodic":
        return opposite.copy()
    if boundary.kind == "outflow":
        return interior.copy()
    if boundary.kind == "inflow":
        assert boundary.primitive is not None
        cons = primitive_to_conservative(np.asarray(boundary.primitive, dtype=float), gas)
        return np.broadcast_to(cons, interior.shape).copy()
    if boundary.kind == "slip_wall":
        return reflect_slip_state(interior, outward_normal, gas)
    raise ValueError(f"Unsupported boundary kind: {boundary.kind!r}")


def _assemble_face_pairs(
    state: np.ndarray,
    mesh: StructuredQuadMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build left/right states for all xi-faces (ny, nx+1, 4) and eta-faces (ny+1, nx, 4)."""
    ny, nx, _ = state.shape

    # xi-faces: normal points from left (i-1) to right (i).
    # For x_lower face i=0, outward from interior cell 0 is -xi_face_normals[:, 0].
    x_lo_ghost = _boundary_ghost_state(
        state[:, 0], state[:, -1], -mesh.xi_face_normals[:, 0], boundaries.x_lower, gas
    )
    x_hi_ghost = _boundary_ghost_state(
        state[:, -1], state[:, 0], mesh.xi_face_normals[:, -1], boundaries.x_upper, gas
    )
    xi_left = np.concatenate((x_lo_ghost[:, None, :], state), axis=1)
    xi_right = np.concatenate((state, x_hi_ghost[:, None, :]), axis=1)

    # eta-faces: normal points from lower (j-1) to upper (j).
    # For y_lower face j=0, outward from interior cell 0 is -eta_face_normals[0, :].
    y_lo_ghost = _boundary_ghost_state(
        state[0, :], state[-1, :], -mesh.eta_face_normals[0, :], boundaries.y_lower, gas
    )
    y_hi_ghost = _boundary_ghost_state(
        state[-1, :], state[0, :], mesh.eta_face_normals[-1, :], boundaries.y_upper, gas
    )
    eta_left = np.concatenate((y_lo_ghost[None, :, :], state), axis=0)
    eta_right = np.concatenate((state, y_hi_ghost[None, :, :]), axis=0)
    return xi_left, xi_right, eta_left, eta_right


def structured_curvilinear_rhs(
    state: np.ndarray,
    mesh: StructuredQuadMesh,
    boundaries: BoundarySet,
    flux: NumericalFlux,
    gas: IdealGas,
) -> np.ndarray:
    """Compute conservative first-order finite-volume RHS on a StructuredQuadMesh."""
    state = np.asarray(state, dtype=float)
    if state.shape != mesh.shape + (4,):
        raise ValueError(f"state must have shape {mesh.shape + (4,)}, got {state.shape}")
    xi_l, xi_r, eta_l, eta_r = _assemble_face_pairs(state, mesh, boundaries, gas)
    xi_flux = flux(xi_l, xi_r, mesh.xi_face_normals, gas) * mesh.xi_face_lengths[..., None]
    eta_flux = flux(eta_l, eta_r, mesh.eta_face_normals, gas) * mesh.eta_face_lengths[..., None]
    areas = mesh.areas[..., None]
    return -(xi_flux[:, 1:] - xi_flux[:, :-1] + eta_flux[1:, :] - eta_flux[:-1, :]) / areas


def structured_curvilinear_timestep(
    state: np.ndarray,
    mesh: StructuredQuadMesh,
    gas: IdealGas,
    cfl: float,
) -> float:
    """Return geometry-aware explicit CFL time step on a StructuredQuadMesh."""
    if not (0.0 < cfl <= 1.0):
        raise ValueError("cfl must lie in (0, 1]")
    prim = conservative_to_primitive(state, gas)
    a = sound_speed(state, gas)
    u, v = prim[..., 1], prim[..., 2]

    def _face_rate(vec: np.ndarray) -> np.ndarray:
        length = np.linalg.norm(vec, axis=-1)
        nx = vec[..., 0] / length
        ny = vec[..., 1] / length
        return length * (np.abs(u * nx + v * ny) + a)

    rate = (
        0.5 * (_face_rate(mesh.xi_face_vectors[:, :-1]) + _face_rate(mesh.xi_face_vectors[:, 1:]))
        + 0.5 * (_face_rate(mesh.eta_face_vectors[:-1, :]) + _face_rate(mesh.eta_face_vectors[1:, :]))
    )
    if np.any(rate <= 0.0) or not np.all(np.isfinite(rate)):
        raise ValueError("curvilinear wave rate must be positive and finite")
    return float(cfl * np.min(mesh.areas / rate))


def observe_structured_curvilinear_entropy(
    state: np.ndarray,
    mesh: StructuredQuadMesh,
    boundaries: BoundarySet,
    gas: IdealGas,
    *,
    method: str = "acoustic_es",
    q_aa: float = 3.96,
    strength: float = 0.396,
    include_cell_map: bool = False,
) -> dict[str, object]:
    """Read-only channel entropy observer on a StructuredQuadMesh."""
    xi_l, xi_r, eta_l, eta_r = _assemble_face_pairs(state, mesh, boundaries, gas)
    xi_f, xi_info = tangential_baseline_flux_with_entropy(
        xi_l, xi_r, mesh.xi_face_normals, gas, method=method, q_aa=q_aa, strength=strength
    )
    eta_f, eta_info = tangential_baseline_flux_with_entropy(
        eta_l, eta_r, mesh.eta_face_normals, gas, method=method, q_aa=q_aa, strength=strength
    )

    rhs = -(
        (xi_f * mesh.xi_face_lengths[..., None])[:, 1:]
        - (xi_f * mesh.xi_face_lengths[..., None])[:, :-1]
        + (eta_f * mesh.eta_face_lengths[..., None])[1:, :]
        - (eta_f * mesh.eta_face_lengths[..., None])[:-1, :]
    ) / mesh.areas[..., None]
    w = entropy_variables(state, gas)
    g_val = float(np.sum(mesh.areas[..., None] * w * rhs))

    xs = slice(0, -1) if boundaries.x_lower.kind == "periodic" else slice(None)
    ys = slice(0, -1) if boundaries.y_lower.kind == "periodic" else slice(None)
    xi_len = mesh.xi_face_lengths[:, xs]
    eta_len = mesh.eta_face_lengths[ys, :]

    rates = {
        f"dotE_{k}": float(
            np.sum(xi_len * xi_info[f"pi_{k}"][:, xs]) + np.sum(eta_len * eta_info[f"pi_{k}"][ys, :])
        )
        for k in ("bg", "aa", "tan", "total")
    }
    min_pi_tan = min(float(np.min(xi_info["pi_tan"])), float(np.min(eta_info["pi_tan"])))
    neg_faces = int(
        np.count_nonzero(xi_info["negative_tan_mask"][:, xs])
        + np.count_nonzero(eta_info["negative_tan_mask"][ys, :])
    )
    result: dict[str, object] = {
        "G_residual": g_val,
        **rates,
        "min_pi_tan": min_pi_tan,
        "negative_tan_faces": neg_faces,
    }
    if include_cell_map:
        x_w = mesh.xi_face_lengths * xi_info["pi_tan"]
        y_w = mesh.eta_face_lengths * eta_info["pi_tan"]
        if boundaries.x_lower.kind == "periodic":
            cell = 0.5 * (x_w[:, :-1] + np.roll(x_w[:, :-1], -1, axis=1))
        else:
            cell = 0.5 * (x_w[:, :-1] + x_w[:, 1:])
            cell[:, 0] += 0.5 * x_w[:, 0]
            cell[:, -1] += 0.5 * x_w[:, -1]
        if boundaries.y_lower.kind == "periodic":
            cell += 0.5 * (y_w[:-1, :] + np.roll(y_w[:-1, :], -1, axis=0))
        else:
            cell += 0.5 * (y_w[:-1, :] + y_w[1:, :])
            cell[0, :] += 0.5 * y_w[0, :]
            cell[-1, :] += 0.5 * y_w[-1, :]
        result["cell_pi_tan"] = cell
    return result
