"""Uniform cell-centered Cartesian mesh definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CartesianMesh:
    """A uniform Cartesian mesh stored as ``(ny, nx)`` cell arrays."""

    nx: int
    ny: int = 1
    xlim: tuple[float, float] = (0.0, 1.0)
    ylim: tuple[float, float] = (0.0, 1.0)

    def __post_init__(self) -> None:
        if self.nx < 1 or self.ny < 1:
            raise ValueError("nx and ny must both be positive")
        if self.xlim[1] <= self.xlim[0] or self.ylim[1] <= self.ylim[0]:
            raise ValueError("mesh limits must have positive extent")

    @property
    def dx(self) -> float:
        return (self.xlim[1] - self.xlim[0]) / self.nx

    @property
    def dy(self) -> float:
        return (self.ylim[1] - self.ylim[0]) / self.ny

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)
