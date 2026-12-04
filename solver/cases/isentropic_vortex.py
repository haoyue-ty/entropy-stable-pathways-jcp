"""Canonical translating two-dimensional isentropic-vortex Case 7."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from solver.core.euler import IdealGas, primitive_to_conservative
from solver.core.mesh import CartesianMesh


PROTOCOL_ID = "CANONICAL_2D_ISENTROPIC_VORTEX"
SCIENTIFIC_ROLE = "FORMAL_REPRESENTATIVE_CASE"
SCIENTIFIC_PURPOSE = "SMOOTH_VORTEX_LOW_INTERFERENCE_VALIDATION"
DOMAIN = (0.0, 10.0)
INITIAL_CENTER = (5.0, 5.0)
BACKGROUND = (1.0, 1.0, 1.0, 1.0)  # rho, p, u, v
BETA = 5.0
PRODUCTION_GRID = 128
CFL = 0.1
FINAL_TIME = 10.0
REQUESTED_CHECKPOINT_TIMES = (0.0, 2.5, 5.0, 7.5, 10.0)
_VARIANTS = {
    "A_original": (13.2, 0.0),
    "B_reduced_qaa": (3.96, 0.0),
    "D_reduced_qaa_low_qat": (3.96, 0.396),
}


def coordinates(mesh: CartesianMesh) -> tuple[np.ndarray, np.ndarray]:
    """Return cell-centre coordinate arrays."""

    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    return np.meshgrid(x, y)


def minimum_image(displacement: np.ndarray | float, length: float) -> np.ndarray:
    """Wrap displacement into the deterministic half-open minimum-image interval."""

    value = np.asarray(displacement, dtype=float)
    length = float(length)
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("period length must be finite and positive")
    return (value + 0.5 * length) % length - 0.5 * length


def exact_center(time: float) -> tuple[float, float]:
    """Return the periodically wrapped analytical vortex centre."""

    time = float(time)
    if not np.isfinite(time):
        raise ValueError("time must be finite")
    length = DOMAIN[1] - DOMAIN[0]
    x = DOMAIN[0] + (INITIAL_CENTER[0] + BACKGROUND[2] * time - DOMAIN[0]) % length
    y = DOMAIN[0] + (INITIAL_CENTER[1] + BACKGROUND[3] * time - DOMAIN[0]) % length
    return float(x), float(y)


def exact_fields(mesh: CartesianMesh, time: float, gas: IdealGas) -> dict[str, np.ndarray]:
    """Evaluate the exact translating vortex at Cartesian cell centres."""

    if mesh.xlim != DOMAIN or mesh.ylim != DOMAIN:
        raise ValueError("Case 7 requires the frozen [0,10] x [0,10] domain")
    x, y = coordinates(mesh)
    center_x, center_y = exact_center(time)
    dx = minimum_image(x - center_x, DOMAIN[1] - DOMAIN[0])
    dy = minimum_image(y - center_y, DOMAIN[1] - DOMAIN[0])
    radius_squared = dx * dx + dy * dy
    radius = np.sqrt(radius_squared)
    f = np.exp(0.5 * (1.0 - radius_squared))
    perturbation_u = -(BETA / (2.0 * np.pi)) * dy * f
    perturbation_v = (BETA / (2.0 * np.pi)) * dx * f
    u = BACKGROUND[2] + perturbation_u
    v = BACKGROUND[3] + perturbation_v
    theta = 1.0 - ((gas.gamma - 1.0) * BETA * BETA / (8.0 * gas.gamma * np.pi**2)) * np.exp(1.0 - radius_squared)
    if np.any(theta <= 0.0):
        raise ValueError("canonical isentropic-vortex Theta must remain positive")
    rho = theta ** (1.0 / (gas.gamma - 1.0))
    p = theta ** (gas.gamma / (gas.gamma - 1.0))
    energy = p / (gas.gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    primitive = np.stack((rho, u, v, p), axis=-1)
    return {
        "x": x,
        "y": y,
        "dx": dx,
        "dy": dy,
        "radius": radius,
        "radius_squared": radius_squared,
        "f": f,
        "theta": theta,
        "rho": rho,
        "u": u,
        "v": v,
        "p": p,
        "energy": energy,
        "perturbation_u": perturbation_u,
        "perturbation_v": perturbation_v,
        "perturbation_speed": np.hypot(perturbation_u, perturbation_v),
        "primitive": primitive,
    }


def initial_state(*, n: int = PRODUCTION_GRID, gas: IdealGas | None = None) -> tuple[CartesianMesh, np.ndarray]:
    """Return the frozen square mesh and exact initial conservative state."""

    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError("n must be an integer of at least two")
    gas = IdealGas() if gas is None else gas
    mesh = CartesianMesh(n, n, DOMAIN, DOMAIN)
    return mesh, primitive_to_conservative(exact_fields(mesh, 0.0, gas)["primitive"], gas)


def variants() -> dict[str, tuple[float, float]]:
    """Return a copy of the only permitted Case-7 A/B/D launch matrix."""

    return dict(_VARIANTS)


def validate_variant(name: str, q_aa: float, q_at: float) -> None:
    candidate = (float(q_aa), float(q_at))
    if name not in _VARIANTS or candidate != _VARIANTS[name]:
        raise ValueError(f"not a frozen Case-7 variant: {name!r} with {candidate!r}")


def locked_protocol(*, n: int = PRODUCTION_GRID, gas: IdealGas | None = None) -> dict[str, Any]:
    """Compute the once-adjusted common fixed timestep from the exact initial state."""

    gas = IdealGas() if gas is None else gas
    mesh, _ = initial_state(n=n, gas=gas)
    fields = exact_fields(mesh, 0.0, gas)
    sound = np.sqrt(gas.gamma * fields["p"] / fields["rho"])
    directional_x = (np.abs(fields["u"]) + sound) / mesh.dx
    directional_y = (np.abs(fields["v"]) + sound) / mesh.dy
    wave_rate = float(np.max(directional_x + directional_y))
    max_characteristic_speed = float(
        max(np.max(np.abs(fields["u"]) + sound), np.max(np.abs(fields["v"]) + sound))
    )
    raw_dt = CFL / wave_rate
    steps = int(math.ceil(FINAL_TIME / raw_dt))
    dt = FINAL_TIME / steps
    checkpoint_steps = tuple(int(round(t / dt)) for t in REQUESTED_CHECKPOINT_TIMES)
    checkpoint_times = tuple(step * dt for step in checkpoint_steps)
    mach = np.hypot(fields["u"], fields["v"]) / sound
    return {
        "protocol_identity": PROTOCOL_ID,
        "scientific_role": SCIENTIFIC_ROLE,
        "scientific_purpose": SCIENTIFIC_PURPOSE,
        "grid": [n, n],
        "spatial_order": 1,
        "time_integrator": "SSP-RK3",
        "cfl": CFL,
        "initial_maximum_characteristic_speed": max_characteristic_speed,
        "initial_maximum_wave_rate": wave_rate,
        "initial_maximum_mach_number": float(np.max(mach)),
        "raw_computed_timestep": raw_dt,
        "timestep_policy": "ceil step count once, then set dt=T/steps for exact common T",
        "dt": dt,
        "steps": steps,
        "requested_final_time": FINAL_TIME,
        "actual_final_stored_time": steps * dt,
        "requested_checkpoint_times": list(REQUESTED_CHECKPOINT_TIMES),
        "checkpoint_steps": list(checkpoint_steps),
        "checkpoint_times": list(checkpoint_times),
    }
