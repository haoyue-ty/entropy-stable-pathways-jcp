"""Recovered periodic Double Shear Layer initial condition and frozen contract."""

from __future__ import annotations

from typing import Final

import numpy as np

from solver.core.euler import IdealGas, primitive_to_conservative
from solver.core.mesh import CartesianMesh


PRODUCTION_GRID: Final = 128
PRODUCTION_MACH: Final = 1.0e-3
PRODUCTION_FINAL_TIME: Final = 1.0
GAMMA: Final = 1.4
SHEAR_THICKNESS: Final = 0.05
PERTURBATION_AMPLITUDE: Final = 0.05
SHEAR_CENTRES: Final = (0.25, 0.75)

_FROZEN_VARIANTS: Final = (
    ("A_original", 13.2, 0.0),
    ("B_reduced_qaa", 3.96, 0.0),
    ("D_reduced_qaa_low_qat", 3.96, 0.396),
)


def frozen_variants() -> tuple[tuple[str, float, float], ...]:
    """Return the only eligible causal runs in their causal order."""

    return _FROZEN_VARIANTS


def validate_variant_lock(name: str, q_aa: float, q_at: float) -> None:
    """Reject any trial outside the predeclared A/B/D matrix."""

    candidate = (str(name), float(q_aa), float(q_at))
    if candidate not in _FROZEN_VARIANTS:
        raise ValueError(f"not a frozen Double Shear Layer variant: {candidate!r}")


def horizontal_velocity(y: np.ndarray | float) -> np.ndarray:
    """Return the manuscript's smooth two-layer periodic shear profile."""

    y = np.asarray(y, dtype=float)
    wrapped = np.mod(y, 1.0)
    return np.where(
        wrapped <= 0.5,
        np.tanh((wrapped - SHEAR_CENTRES[0]) / SHEAR_THICKNESS),
        np.tanh((SHEAR_CENTRES[1] - wrapped) / SHEAR_THICKNESS),
    )


def primitive_fields(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """Return ``[..., rho, u, v, p]`` for the frozen historical state."""

    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    fields = np.empty(x.shape + (4,), dtype=float)
    fields[..., 0] = 1.0
    fields[..., 1] = horizontal_velocity(y)
    fields[..., 2] = PERTURBATION_AMPLITUDE * np.sin(2.0 * np.pi * np.mod(x, 1.0))
    fields[..., 3] = 1.0 / (GAMMA * PRODUCTION_MACH * PRODUCTION_MACH)
    return fields


def initial_state(*, n: int = PRODUCTION_GRID, gas: IdealGas | None = None) -> tuple[CartesianMesh, np.ndarray]:
    """Construct the 128² periodic conservative state without any filtering."""

    if int(n) != n or n < 4:
        raise ValueError("n must be an integer of at least four cells per direction")
    gas = IdealGas(gamma=GAMMA) if gas is None else gas
    if not np.isclose(gas.gamma, GAMMA):
        raise ValueError("the historical protocol fixes gamma=1.4")
    mesh = CartesianMesh(nx=int(n), ny=int(n), xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    x = (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = (np.arange(mesh.ny) + 0.5) * mesh.dy
    x_grid, y_grid = np.meshgrid(x, y)
    primitive = primitive_fields(x_grid, y_grid)
    return mesh, primitive_to_conservative(primitive, gas)


def protocol_manifest() -> dict[str, object]:
    """Return the resolved physical/numerical identity before production starts."""

    mach_max = np.hypot(1.0, PERTURBATION_AMPLITUDE) * PRODUCTION_MACH
    return {
        "identity": "HISTORICAL_DOUBLE_SHEAR_LAYER_WITH_PROTOCOL_COMPLETION",
        "exact_reproduction_claim": False,
        "domain": [[0.0, 1.0], [0.0, 1.0]],
        "boundaries": "periodic_x_periodic_y",
        "density": 1.0,
        "gamma": GAMMA,
        "background_pressure": 1.0 / (GAMMA * PRODUCTION_MACH * PRODUCTION_MACH),
        "initial_mach_max": mach_max,
        "velocity_profile": "tanh((y-0.25)/0.05) for y<=0.5; tanh((0.75-y)/0.05) for y>0.5",
        "shear_layer_centres": list(SHEAR_CENTRES),
        "shear_layer_thickness": SHEAR_THICKNESS,
        "vertical_perturbation": "0.05*sin(2*pi*x)",
        "perturbation_amplitude": PERTURBATION_AMPLITUDE,
        "perturbation_wavenumber": 1,
        "grid": [PRODUCTION_GRID, PRODUCTION_GRID],
        "spatial_order": 1,
        "time_integrator": "backward_euler_jfnk",
        "initial_cfl": 1.0,
        "requested_final_time": PRODUCTION_FINAL_TIME,
        "frozen_variants": {name: (q_aa, q_at) for name, q_aa, q_at in _FROZEN_VARIANTS},
    }
