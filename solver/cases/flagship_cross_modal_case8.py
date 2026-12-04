"""Frozen canonical Case-8 strong-shock transverse-perturbation contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import IdealGas, primitive_to_conservative, sound_speed
from solver.core.mesh import CartesianMesh


PROTOCOL_ID = "CANONICAL_STRONG_SHOCK_TRANSVERSE_PERTURBATION"
SCIENTIFIC_ROLE = "FORMAL_REPRESENTATIVE_CASE"
SCIENTIFIC_PURPOSE = "FLAGSHIP_CROSS_MODAL_DISSIPATION_CAUSAL_DEMONSTRATION"
MACH = 6.0
PRODUCTION_NX = 128
PRODUCTION_NY = 32
XLIM = (0.0, 1.0)
YLIM = (0.0, 1.0)
SHOCK_POSITION = 0.5
MODE = 4
CORRUGATION_AMPLITUDE = 0.0125
TANGENTIAL_AMPLITUDE_FACTOR = 0.01
TANGENTIAL_ENVELOPE_WIDTH = 0.04
SHOCK_SMOOTHING_CELLS = 1.0
PHASE = 0.0
# Frozen before A/B/C/D production after an initial-state SSP-RK3 stage audit
# with the strongest locked coefficients; the physical-wave-only 0.1 value
# does not bound the explicit jump-dissipation stiffness at this Mach number.
CFL = 0.05
FINAL_TIME = 0.08
REQUESTED_CHECKPOINT_FRACTIONS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
Q_AA_ORIGINAL = 13.2
Q_AA_REDUCED = 3.96
Q_AT_LOW = 0.396


@dataclass(frozen=True)
class InitialSetup:
    mesh: CartesianMesh
    gas: IdealGas
    pre: np.ndarray
    post: np.ndarray
    state: np.ndarray
    boundaries: BoundarySet
    y: np.ndarray
    tangential_amplitude: float
    rh_residual: float

    def shock_front(self, y: np.ndarray) -> np.ndarray:
        length = self.mesh.ylim[1] - self.mesh.ylim[0]
        return SHOCK_POSITION + CORRUGATION_AMPLITUDE * np.sin(
            2.0 * np.pi * MODE * (np.asarray(y, dtype=float) - self.mesh.ylim[0]) / length
        )


def variants() -> dict[str, tuple[float, float]]:
    """Return the complete and only permitted 2x2 Case-8 factorial set."""

    return {
        "A_original": (Q_AA_ORIGINAL, 0.0),
        "B_reduced_qaa": (Q_AA_REDUCED, 0.0),
        "C_original_qaa_low_qat": (Q_AA_ORIGINAL, Q_AT_LOW),
        "D_reduced_qaa_low_qat": (Q_AA_REDUCED, Q_AT_LOW),
    }


def validate_variant(name: str, q_aa: float, q_at: float) -> None:
    """Reject parameter values or names outside the frozen factorial design."""

    expected = variants().get(name)
    if expected is None or (float(q_aa), float(q_at)) != expected:
        raise ValueError("Case 8 accepts only its frozen A/B/C/D parameter lock")


def _rh_residual(pre: np.ndarray, post: np.ndarray, gas: IdealGas) -> float:
    rho_l, u_l, _, p_l = pre
    rho_r, u_r, _, p_r = post
    h_l = gas.gamma * p_l / ((gas.gamma - 1.0) * rho_l) + 0.5 * u_l * u_l
    h_r = gas.gamma * p_r / ((gas.gamma - 1.0) * rho_r) + 0.5 * u_r * u_r
    residuals = (
        rho_l * u_l - rho_r * u_r,
        p_l + rho_l * u_l * u_l - p_r - rho_r * u_r * u_r,
        h_l - h_r,
    )
    return float(np.max(np.abs(residuals)))


def _coordinates(mesh: CartesianMesh) -> tuple[np.ndarray, np.ndarray]:
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    return x, y


def initial_setup(*, n: int = PRODUCTION_NX, ny: int = PRODUCTION_NY, gas: IdealGas | None = None) -> InitialSetup:
    """Construct the frozen corrugated Mach-6 shock and real tangential seed."""

    gas = IdealGas() if gas is None else gas
    mesh = CartesianMesh(nx=n, ny=ny, xlim=XLIM, ylim=YLIM)
    pre, post = normal_shock_states(MACH, gas)
    x, y = _coordinates(mesh)
    length = mesh.ylim[1] - mesh.ylim[0]
    front = SHOCK_POSITION + CORRUGATION_AMPLITUDE * np.sin(2.0 * np.pi * MODE * y / length)
    signed_distance = x[None, :] - front[:, None]
    downstream_weight = 0.5 * (1.0 + np.tanh(signed_distance / (SHOCK_SMOOTHING_CELLS * mesh.dx)))
    primitive = (1.0 - downstream_weight[..., None]) * pre + downstream_weight[..., None] * post
    tangential_amplitude = TANGENTIAL_AMPLITUDE_FACTOR * float(np.sqrt(gas.gamma * pre[3] / pre[0]))
    seed = tangential_amplitude * np.exp(-(signed_distance / TANGENTIAL_ENVELOPE_WIDTH) ** 2)
    seed *= np.sin(2.0 * np.pi * MODE * y[:, None] / length + PHASE)
    primitive[..., 2] = downstream_weight * seed
    state = primitive_to_conservative(primitive, gas)
    boundaries = BoundarySet(
        Boundary("inflow", pre), Boundary("outflow"), Boundary("periodic"), Boundary("periodic")
    )
    return InitialSetup(
        mesh=mesh,
        gas=gas,
        pre=pre,
        post=post,
        state=state,
        boundaries=boundaries,
        y=y,
        tangential_amplitude=tangential_amplitude,
        rh_residual=_rh_residual(pre, post, gas),
    )


def locked_protocol(*, n: int = PRODUCTION_NX, ny: int = PRODUCTION_NY, gas: IdealGas | None = None) -> dict[str, Any]:
    """Return the initial-state-derived fixed-step protocol used by every variant."""

    setup = initial_setup(n=n, ny=ny, gas=gas)
    primitive_speed = np.abs(setup.state[..., 1] / setup.state[..., 0]) / setup.mesh.dx
    transverse_speed = np.abs(setup.state[..., 2] / setup.state[..., 0]) / setup.mesh.dy
    acoustic = sound_speed(setup.state, setup.gas)
    rate = float(np.max(primitive_speed + transverse_speed + acoustic / setup.mesh.dx + acoustic / setup.mesh.dy))
    raw_dt = CFL / rate
    steps = int(np.ceil(FINAL_TIME / raw_dt))
    dt = FINAL_TIME / steps
    checkpoint_steps = tuple(sorted({int(round(fraction * steps)) for fraction in REQUESTED_CHECKPOINT_FRACTIONS}))
    if checkpoint_steps[0] != 0 or checkpoint_steps[-1] != steps:
        raise RuntimeError("Case-8 checkpoints must span the frozen interval")
    return {
        "protocol_id": PROTOCOL_ID,
        "scientific_role": SCIENTIFIC_ROLE,
        "scientific_purpose": SCIENTIFIC_PURPOSE,
        "physics": {"gamma": setup.gas.gamma, "mach": MACH, "upstream_primitive": setup.pre, "downstream_primitive": setup.post, "rh_residual": setup.rh_residual},
        "mode": MODE,
        "mesh": {"nx": n, "ny": ny, "xlim": XLIM, "ylim": YLIM},
        "shock_initialization": {"base": "Rankine-Hugoniot stationary normal shock", "front_formula": "x_s=0.5+0.0125*sin(8*pi*y)", "corrugation_amplitude": CORRUGATION_AMPLITUDE, "wavelength_count": MODE, "transition": "one-cell tanh blend of exact far-field states", "transition_cells": SHOCK_SMOOTHING_CELLS},
        "tangential_perturbation": {"formula": "a_v*H_smooth(x-x_s)*exp(-((x-x_s)/w)^2)*sin(8*pi*y+phi)", "amplitude": setup.tangential_amplitude, "amplitude_factor": TANGENTIAL_AMPLITUDE_FACTOR, "envelope_width": TANGENTIAL_ENVELOPE_WIDTH, "phase": PHASE},
        "boundaries": {"x_lower": "pre-shock inflow", "x_upper": "outflow", "y": "periodic"},
        "numerics": {"spatial_order": 1, "integrator": "SSP-RK3 with stage guards", "flux": "unbounded-Mach PSD-certified frozen cross-mode dissipation", "positivity_clipping": False, "artificial_viscosity": False},
        "cfl": CFL,
        "initial_wave_rate": rate,
        "raw_dt": raw_dt,
        "dt": dt,
        "steps": steps,
        "final_time": FINAL_TIME,
        "checkpoint_steps": checkpoint_steps,
        "checkpoint_times": tuple(step * dt for step in checkpoint_steps),
        "variants": variants(),
    }
