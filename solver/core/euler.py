"""Thermodynamic and flux utilities for the two-dimensional ideal-gas Euler equations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IdealGas:
    """Ideal-gas equation-of-state parameters."""

    gamma: float = 1.4

    def __post_init__(self) -> None:
        if self.gamma <= 1.0:
            raise ValueError("gamma must be greater than one")


def _states(values: np.ndarray) -> np.ndarray:
    states = np.asarray(values, dtype=float)
    if states.shape[-1] != 4:
        raise ValueError("states must have final axis [rho, rho*u, rho*v, rho*E]")
    return states


def _format_indices(mask: np.ndarray) -> list[list[int]]:
    return np.argwhere(mask).tolist()


def primitive_to_conservative(primitive: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Convert ``[rho, u, v, p]`` primitive values to conservative values."""

    primitive = _states(primitive)
    rho, u, v, p = np.moveaxis(primitive, -1, 0)
    if np.any(rho <= 0.0):
        raise ValueError(f"density must be positive; invalid indices {_format_indices(rho <= 0.0)}")
    if np.any(p <= 0.0):
        raise ValueError(f"pressure must be positive; invalid indices {_format_indices(p <= 0.0)}")
    energy = p / (gas.gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.stack((rho, rho * u, rho * v, energy), axis=-1)


def pressure(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return the ideal-gas pressure represented by conservative state values."""

    state = _states(state)
    rho, rho_u, rho_v, rho_e = np.moveaxis(state, -1, 0)
    if np.any(rho <= 0.0):
        raise ValueError(f"density must be positive; invalid indices {_format_indices(rho <= 0.0)}")
    kinetic = 0.5 * (rho_u * rho_u + rho_v * rho_v) / rho
    return (gas.gamma - 1.0) * (rho_e - kinetic)


def assert_physical(state: np.ndarray, gas: IdealGas) -> None:
    """Raise ``ValueError`` unless density and pressure are strictly positive."""

    state = _states(state)
    rho = state[..., 0]
    if np.any(rho <= 0.0):
        raise ValueError(f"density must be positive; invalid indices {_format_indices(rho <= 0.0)}")
    p = pressure(state, gas)
    if np.any(p <= 0.0):
        raise ValueError(f"pressure must be positive; invalid indices {_format_indices(p <= 0.0)}")


def conservative_to_primitive(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Convert conservative values to ``[rho, u, v, p]`` primitive values."""

    state = _states(state)
    assert_physical(state, gas)
    rho, rho_u, rho_v, _ = np.moveaxis(state, -1, 0)
    return np.stack((rho, rho_u / rho, rho_v / rho, pressure(state, gas)), axis=-1)


def sound_speed(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return the local ideal-gas sound speed."""

    state = _states(state)
    assert_physical(state, gas)
    return np.sqrt(gas.gamma * pressure(state, gas) / state[..., 0])


def mach_number(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return the magnitude of the velocity divided by sound speed."""

    state = _states(state)
    primitive = conservative_to_primitive(state, gas)
    return np.hypot(primitive[..., 1], primitive[..., 2]) / sound_speed(state, gas)


def physical_flux(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return Cartesian Euler fluxes with shape ``state.shape[:-1] + (2, 4)``."""

    state = _states(state)
    assert_physical(state, gas)
    rho, rho_u, rho_v, rho_e = np.moveaxis(state, -1, 0)
    u = rho_u / rho
    v = rho_v / rho
    p = pressure(state, gas)
    flux_x = np.stack((rho_u, rho_u * u + p, rho_u * v, u * (rho_e + p)), axis=-1)
    flux_y = np.stack((rho_v, rho_v * u, rho_v * v + p, v * (rho_e + p)), axis=-1)
    return np.stack((flux_x, flux_y), axis=-2)


def normal_flux(state: np.ndarray, normal: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return physical Euler flux through the supplied two-component normal."""

    normal = np.asarray(normal, dtype=float)
    state = _states(state)
    if normal.shape[-1:] != (2,):
        raise ValueError("normal must have final axis of length two")
    normal = np.broadcast_to(normal, state.shape[:-1] + (2,))
    return np.sum(physical_flux(state, gas) * normal[..., :, None], axis=-2)
