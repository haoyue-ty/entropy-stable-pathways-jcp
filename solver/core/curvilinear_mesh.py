"""Structured body-fitted O-grid geometry for the cylinder case."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _outward_edge_vector(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    edge = end - start
    return np.stack((edge[..., 1], -edge[..., 0]), axis=-1)


@dataclass(frozen=True)
class OGridMesh:
    """Annular structured mesh, indexed as ``(radial, polar)`` cells."""

    nr: int = 32
    ntheta: int = 128
    r_inner: float = 0.5
    r_outer: float = 8.0
    stretch: float = 3.0
    vertices: np.ndarray = field(init=False, repr=False)
    areas: np.ndarray = field(init=False, repr=False)
    cell_centers: np.ndarray = field(init=False, repr=False)
    radial_face_vectors_for_left: np.ndarray = field(init=False, repr=False)
    radial_face_vectors_for_right: np.ndarray = field(init=False, repr=False)
    theta_face_vectors_for_lower: np.ndarray = field(init=False, repr=False)
    theta_face_vectors_for_upper: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.nr < 1 or self.ntheta < 3:
            raise ValueError("nr must be positive and ntheta must be at least three")
        if not 0.0 < self.r_inner < self.r_outer or self.stretch <= 0.0:
            raise ValueError("radii and stretch must be positive with r_inner < r_outer")
        eta = np.linspace(0.0, 1.0, self.nr + 1)
        radii = self.r_inner + (self.r_outer - self.r_inner) * np.expm1(self.stretch * eta) / np.expm1(self.stretch)
        angles = np.linspace(0.0, 2.0 * np.pi, self.ntheta + 1)
        radius_grid, angle_grid = np.meshgrid(radii, angles, indexing="ij")
        vertices = np.stack((radius_grid * np.cos(angle_grid), radius_grid * np.sin(angle_grid)), axis=-1)
        lower_inner = vertices[:-1, :-1]
        lower_outer = vertices[1:, :-1]
        upper_outer = vertices[1:, 1:]
        upper_inner = vertices[:-1, 1:]
        signed_double_area = (
            lower_inner[..., 0] * lower_outer[..., 1] - lower_inner[..., 1] * lower_outer[..., 0]
            + lower_outer[..., 0] * upper_outer[..., 1] - lower_outer[..., 1] * upper_outer[..., 0]
            + upper_outer[..., 0] * upper_inner[..., 1] - upper_outer[..., 1] * upper_inner[..., 0]
            + upper_inner[..., 0] * lower_inner[..., 1] - upper_inner[..., 1] * lower_inner[..., 0]
        )
        areas = 0.5 * signed_double_area
        if np.any(areas <= 0.0):
            raise ValueError("O-grid construction produced non-positive cell areas")
        radial_left = _outward_edge_vector(vertices[:, :-1], vertices[:, 1:])
        theta_lower = _outward_edge_vector(vertices[:-1, :-1], vertices[1:, :-1])
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "areas", areas)
        object.__setattr__(self, "cell_centers", 0.25 * (lower_inner + lower_outer + upper_outer + upper_inner))
        object.__setattr__(self, "radial_face_vectors_for_left", radial_left)
        object.__setattr__(self, "radial_face_vectors_for_right", -radial_left)
        object.__setattr__(self, "theta_face_vectors_for_lower", theta_lower)
        object.__setattr__(self, "theta_face_vectors_for_upper", -theta_lower)

    @property
    def shape(self) -> tuple[int, int]:
        return self.nr, self.ntheta
