"""Conservative face-flux assembly on a structured O-grid."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from solver.core.curvilinear_mesh import OGridMesh
from solver.core.euler import IdealGas, conservative_to_primitive, primitive_to_conservative, sound_speed
from solver.core.finite_volume import NumericalFlux


InnerGhost = Callable[[np.ndarray, np.ndarray, IdealGas], np.ndarray]


def _face_flux(left: np.ndarray, right: np.ndarray, vector: np.ndarray, flux: NumericalFlux, gas: IdealGas) -> np.ndarray:
    length = np.linalg.norm(vector, axis=-1)
    if np.any(length <= 0.0):
        raise ValueError("curvilinear face length must be positive")
    return flux(left, right, vector / length[..., None], gas) * length[..., None]


def curvilinear_rhs(
    state: np.ndarray,
    mesh: OGridMesh,
    inner_ghost: InnerGhost,
    outer_primitive: np.ndarray,
    flux: NumericalFlux,
    gas: IdealGas,
) -> np.ndarray:
    """Return the conservative Euler RHS with periodic polar faces."""

    state = np.asarray(state, dtype=float)
    if state.shape != mesh.shape + (4,):
        raise ValueError(f"state must have shape {mesh.shape + (4,)}, got {state.shape}")
    outer = primitive_to_conservative(np.asarray(outer_primitive, dtype=float), gas)
    rhs = np.zeros_like(state)
    areas = mesh.areas[..., None]

    inner_vector = mesh.radial_face_vectors_for_right[0]
    inner_flux = _face_flux(state[0], inner_ghost(state[0], inner_vector, gas), inner_vector, flux, gas)
    rhs[0] -= inner_flux / areas[0]

    if mesh.nr > 1:
        radial_flux = _face_flux(
            state[:-1], state[1:], mesh.radial_face_vectors_for_left[1:mesh.nr], flux, gas
        )
        rhs[:-1] -= radial_flux / areas[:-1]
        rhs[1:] += radial_flux / areas[1:]

    outer_vector = mesh.radial_face_vectors_for_left[mesh.nr]
    outer_state = np.broadcast_to(outer, state[-1].shape)
    outer_flux = _face_flux(state[-1], outer_state, outer_vector, flux, gas)
    rhs[-1] -= outer_flux / areas[-1]

    vector = mesh.theta_face_vectors_for_lower
    polar_flux = _face_flux(state, np.roll(state, 1, axis=1), vector, flux, gas)
    rhs -= polar_flux / areas
    rhs += np.roll(polar_flux, -1, axis=1) / areas
    return rhs


def curvilinear_initial_timestep(state: np.ndarray, mesh: OGridMesh, gas: IdealGas, cfl: float) -> float:
    """Return an initial geometry-aware explicit CFL time step."""

    if not 0.0 < cfl <= 1.0:
        raise ValueError("cfl must lie in (0, 1]")
    primitive = conservative_to_primitive(state, gas)
    sound = sound_speed(state, gas)

    def face_rate(vector: np.ndarray) -> np.ndarray:
        length = np.linalg.norm(vector, axis=-1)
        normal = vector / length[..., None]
        velocity = np.abs(primitive[..., 1] * normal[..., 0] + primitive[..., 2] * normal[..., 1]) + sound
        return length * velocity

    radial_inner = face_rate(mesh.radial_face_vectors_for_right[:-1])
    radial_outer = face_rate(mesh.radial_face_vectors_for_left[1:])
    theta_lower = face_rate(mesh.theta_face_vectors_for_lower)
    theta_upper = face_rate(np.roll(mesh.theta_face_vectors_for_upper, -1, axis=1))
    rate = radial_inner + radial_outer + theta_lower + theta_upper
    if np.any(rate <= 0.0) or not np.all(np.isfinite(rate)):
        raise ValueError("curvilinear CFL rate must be positive and finite")
    return float(cfl * np.min(mesh.areas / rate))
