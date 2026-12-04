"""Diagnostics used by the low-Mach Gresho-vortex gate."""

from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas, conservative_to_primitive


def kinetic_energy(state: np.ndarray, gas: IdealGas) -> float:
    primitive = conservative_to_primitive(state, gas)
    return float(np.sum(0.5 * primitive[..., 0] * (primitive[..., 1] ** 2 + primitive[..., 2] ** 2)))


def dynamic_pressure_amplitude(state: np.ndarray, gas: IdealGas) -> float:
    primitive = conservative_to_primitive(state, gas)
    return float(np.max(np.abs(primitive[..., 3] - np.mean(primitive[..., 3]))))


def fit_pressure_mach_slope(samples: dict[float, float]) -> float:
    mach = np.asarray(tuple(samples), dtype=float)
    amplitude = np.asarray(tuple(samples.values()), dtype=float)
    if mach.size < 2 or np.any(mach <= 0.0) or np.any(amplitude <= 0.0):
        raise ValueError("pressure/Mach samples must contain at least two positive values")
    return float(np.polyfit(np.log(mach), np.log(amplitude), 1)[0])
