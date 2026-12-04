"""Shared normal-tangential utilities for Euler Riemann fluxes."""

from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas


def normalised_normal(normal: np.ndarray) -> np.ndarray:
    """Return a unit two-dimensional interface normal."""

    normal = np.asarray(normal, dtype=float)
    if normal.shape[-1:] != (2,):
        raise ValueError("normal must have final axis of length two")
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(length == 0.0):
        raise ValueError("normal must be non-zero")
    return normal / length


def to_local_state(state: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Rotate global momentum into normal-tangential local momentum."""

    state = np.asarray(state, dtype=float)
    if state.shape[-1] != 4:
        raise ValueError("state must have final axis of length four")
    normal = np.broadcast_to(normalised_normal(normal), state.shape[:-1] + (2,))
    nx, ny = normal[..., 0], normal[..., 1]
    rho, mx, my, energy = np.moveaxis(state, -1, 0)
    mn = nx * mx + ny * my
    mt = -ny * mx + nx * my
    return np.stack((rho, mn, mt, energy), axis=-1)


def from_local_flux(local_flux: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Rotate a normal-tangential flux back to global momentum components."""

    local_flux = np.asarray(local_flux, dtype=float)
    if local_flux.shape[-1] != 4:
        raise ValueError("local_flux must have final axis of length four")
    normal = np.broadcast_to(normalised_normal(normal), local_flux.shape[:-1] + (2,))
    nx, ny = normal[..., 0], normal[..., 1]
    mass, normal_momentum, tangential_momentum, energy = np.moveaxis(local_flux, -1, 0)
    mx = nx * normal_momentum - ny * tangential_momentum
    my = ny * normal_momentum + nx * tangential_momentum
    return np.stack((mass, mx, my, energy), axis=-1)


def local_primitives(local_state: np.ndarray, gas: IdealGas) -> tuple[np.ndarray, ...]:
    """Return density, velocities, pressure, sound speed, and enthalpy in local coordinates."""

    local_state = np.asarray(local_state, dtype=float)
    rho, mn, mt, energy = np.moveaxis(local_state, -1, 0)
    if np.any(rho <= 0.0):
        raise ValueError("density must be positive")
    un = mn / rho
    ut = mt / rho
    pressure = (gas.gamma - 1.0) * (energy - 0.5 * rho * (un * un + ut * ut))
    if np.any(pressure <= 0.0):
        raise ValueError("pressure must be positive")
    sound = np.sqrt(gas.gamma * pressure / rho)
    enthalpy = (energy + pressure) / rho
    return rho, un, ut, pressure, sound, enthalpy


def local_physical_flux(local_state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return the one-dimensional normal physical flux of local Euler state data."""

    rho, un, ut, pressure, _, _ = local_primitives(local_state, gas)
    energy = np.asarray(local_state, dtype=float)[..., 3]
    return np.stack((rho * un, rho * un * un + pressure, rho * un * ut, un * (energy + pressure)), axis=-1)
